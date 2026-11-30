"""Produce an offline English dialogue draft from the prepared WAV."""

import argparse
import json
import logging
import math
import re
import wave
from pathlib import Path

SAMPLE_RATE = 16_000
SPEECH_PAD = 0.2
ZERO_WORD = 0.01
MIN_CUE = 0.05
TRANSCRIBER = "Qwen/Qwen3-ASR-1.7B-hf"
TRANSCRIBER_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
ALIGNER_REVISION = "c07281df297b9905d24a508279258cccf987a064"
NEMOTRON = "nvidia/Nemotron-3-Diarization"
NEMOTRON_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
# A minute of fast speech is about 250 words; a model stuck in a loop stops here.
MAX_NEW_TOKENS = 768
# Real dialogue repeats ("no, no, no, no"), so only a run this long counts as a loop.
MAX_PHRASE_WORDS = 8
SHORT_PHRASE_WORDS = 2
SHORT_PHRASE_REPEATS = 12
LONG_PHRASE_REPEATS = 4
LOOP_SPLITS = 2
MIN_SPLIT_SECONDS = 4
SHORT_WORD = 0.25
# A word this long usually means the aligner spread it over speech the transcript left out.
STRETCHED_WORD = 1.5
PHRASE_PAUSE = 0.5
# A shorter span holds too little speech to transcribe alone.
MIN_SPAN = 0.3
SPAN_PAD = 0.1
SPAN_EDGE = 0.3


def word_key(text):
    # Ignore surrounding punctuation while keeping apostrophes inside words.
    return re.sub(r"^[\W_]+|[\W_]+$", "", text.strip()).casefold()


def transcript_tokens(transcript):
    """Split a transcript into spoken words that keep their punctuation."""
    # The model can drop the space after a sentence ("past.It").
    spaced = re.sub(r"(?<=[A-Za-z]{2}[.?!,])(?=[A-Za-z])", " ", transcript)
    tokens = []
    for token in spaced.split():
        if any(char.isalnum() for char in token):
            tokens.append(token)
        elif tokens:
            tokens[-1] += token
    return tokens


def timed_words(tokens, aligned):
    """Give each punctuated token the time of its aligned word.

    The aligner drops punctuation, which turn building and translation need.
    """
    def letters(text):
        return "".join(char for char in text.casefold() if char.isalnum())

    if [letters(token) for token in tokens] != [letters(word["text"]) for word in aligned]:
        raise ValueError("Word timing does not match the transcript.")
    words = [{"text": token, "timestamp": (float(word["start_time"]), float(word["end_time"]))}
             for token, word in zip(tokens, aligned)]
    return spread_instant_words(words)


def spread_instant_words(words):
    """Give words the aligner timed at one instant a share of the time beside them."""
    spread = [dict(word) for word in words]
    index = 0
    while index < len(spread):
        start, end = spread[index]["timestamp"]
        if end > start:
            index += 1
            continue
        stop = index
        while stop < len(spread) and spread[stop]["timestamp"] == (start, start):
            stop += 1
        following = spread[stop]["timestamp"] if stop < len(spread) else None
        room = 0 if following is None else following[0] - start
        count, finish = stop - index, start + min(room, SHORT_WORD * (stop - index))
        if following is not None and room <= 0 and following[1] > start:
            # The next word starts at the same instant: divide its time.
            count, finish = count + 1, following[1]
        for offset in range(count if finish > start else 0):
            step = (finish - start) / count
            spread[index + offset]["timestamp"] = (
                start + step * offset, finish if offset == count - 1 else start + step * (offset + 1))
        index = stop
    return spread


def find_loop(keys):
    """Return (start, phrase length, repeats) of the first run only a stuck model writes."""
    for start in range(len(keys)):
        for size in range(1, MAX_PHRASE_WORDS + 1):
            phrase = keys[start:start + size]
            repeats = 1
            while len(phrase) == size and keys[start + repeats * size:start + (repeats + 1) * size] == phrase:
                repeats += 1
            needed = SHORT_PHRASE_REPEATS if size <= SHORT_PHRASE_WORDS else LONG_PHRASE_REPEATS
            if repeats >= needed:
                return start, size, repeats
    return None


def trim_loops(words):
    """Keep one copy of each looping phrase."""
    while (loop := find_loop([word_key(word["text"]) for word in words])) is not None:
        start, size, repeats = loop
        words = words[:start + size] + words[start + size * repeats:]
    return words


def quietest_sample(waveform):
    """Return the quietest place to split, away from both ends."""
    import numpy as np

    frame = SAMPLE_RATE // 10
    first, last = len(waveform) // 3, 2 * len(waveform) // 3
    starts = range(first, max(first + 1, last - frame), frame)
    return min(starts, key=lambda at: float(np.square(waveform[at:at + frame]).mean())) + frame // 2


def shifted(words, seconds):
    return [{**word, "timestamp": tuple(point + seconds for point in word["timestamp"])} for word in words]


def transcribe_without_loops(recognize, waveform, splits=LOOP_SPLITS):
    """Transcribe, and retry in shorter pieces when the model repeats itself endlessly."""
    words = recognize(waveform)
    if find_loop([word_key(word["text"]) for word in words]) is None:
        return words
    if splits == 0 or len(waveform) < 2 * MIN_SPLIT_SECONDS * SAMPLE_RATE:
        logging.warning("The transcript still repeated itself after a retry; kept one copy.")
        return trim_loops(words)
    middle = quietest_sample(waveform)
    return (transcribe_without_loops(recognize, waveform[:middle], splits - 1)
            + shifted(transcribe_without_loops(recognize, waveform[middle:], splits - 1), middle / SAMPLE_RATE))


def stretched_phrases(words):
    """Return (first, last) word indexes of each phrase that holds a stretched word."""
    phrases, first = [], 0
    for index, word in enumerate(words):
        start, end = word["timestamp"]
        if index and start - words[index - 1]["timestamp"][1] >= PHRASE_PAUSE:
            first = index
        if end - start >= STRETCHED_WORD:
            phrases.append((first, index))
            first = index + 1
    return phrases


def keeps_every_word(words, retry):
    """True when the retry says the same words in order, perhaps with more between them."""
    remaining = iter(word_key(word["text"]) for word in retry)
    return all(word_key(word["text"]) in remaining for word in words)


def hear_spans(recognize, waveform, spans):
    """Transcribe each speaker span on its own."""
    heard = []
    for left, right in spans:
        start = max(0, round((left - SPAN_PAD) * SAMPLE_RATE))
        end = min(len(waveform), round((right + SPAN_PAD) * SAMPLE_RATE))
        heard += shifted(transcribe_without_loops(recognize, waveform[start:end], 0), start / SAMPLE_RATE)
    return sorted(heard, key=lambda word: word["timestamp"][0])


def transcribe_words(recognize, waveform, spans):
    """Return timed words, retrying loops and phrases stretched over unheard speech."""
    words = transcribe_without_loops(recognize, waveform)
    for first, last in reversed(stretched_phrases(words)):
        left, right = words[first]["timestamp"][0], words[last]["timestamp"][1]
        inside = [(start, end) for start, end, _ in spans
                  if end - start >= MIN_SPAN and left - SPAN_EDGE <= start and end <= right + SPAN_EDGE]
        heard = hear_spans(recognize, waveform, inside)
        # One missed line shifts its neighbours; a retry that loses a word proves nothing.
        if keeps_every_word(words[first:last + 1], heard) and not stretched_phrases(heard):
            logging.info("Retimed stretched words at %.2f-%.2f s.", left, right)
            words = words[:first] + heard + words[last + 1:]
    return sorted(words, key=lambda word: word["timestamp"][0])


def reconcile_words(words, duration):
    """Collapse overlapping copies in time-ordered word estimates."""
    reconciled = []
    for word in words:
        text = word["text"].strip()
        start, end = word["timestamp"]
        if start is None or end is None or not all(map(math.isfinite, (start, end))):
            raise ValueError("Speech recognition returned a word without valid timing.")
        start = max(0, min(duration, start))
        end = max(start, min(duration, end))
        if not text:
            continue
        key = word_key(text)
        if key and reconciled:
            previous_start, previous_end, _, previous_key = reconciled[-1]
            if key == previous_key and min(end, previous_end) > max(start, previous_start):
                reconciled[-1] = (min(start, previous_start), max(end, previous_end), text, key)
                continue
        reconciled.append((start, end, text, key))
    return reconciled


def make_draft(words, speakers, spans, overlaps, duration):
    """Align word times to speakers, then reconcile short boundary fragments."""
    timed_words = []
    for start, end, text, _ in reconcile_words(words, duration):
        if start == end:
            # A short word can have no duration; keep it as a brief word at that time.
            start, end = max(0, end - ZERO_WORD), min(duration, start + ZERO_WORD)

        coverage = {}
        heard = []
        for left, right, speaker in spans:
            seconds = min(end, right) - max(start, left)
            if seconds > 0:
                coverage[speaker] = coverage.get(speaker, 0) + seconds
                heard.append((left, right))
        cue = (start, end)
        if heard:
            # Trim a word stretched across silence to the speech around it.
            # The cue uses the trimmed time; joining rules keep the word's own spacing.
            cue = (max(start, min(left for left, _ in heard) - SPEECH_PAD),
                   min(end, max(right for _, right in heard) + SPEECH_PAD))
        speaker = max(coverage, key=coverage.get) if coverage else None
        # A word can be stretched across silence; only competing speech makes it ambiguous.
        if speaker is not None and coverage[speaker] <= sum(coverage.values()) / 2:
            speaker = None
        overlap = any(min(end, right) - max(start, left) >= 0.02 for left, right in overlaps)
        timed_words.append((start, end, text, speaker, overlap, coverage, cue, bool(heard)))

    turns = []
    previous_end = previous_cue_end = 0
    previous_heard = False
    for index, (start, end, text, speaker, overlap, coverage, cue, heard) in enumerate(timed_words):
        suggested = False
        if speaker is None and not overlap:
            candidates = set()
            for neighbor in (index - 1, index + 1):
                if not 0 <= neighbor < len(timed_words):
                    continue
                left, right, neighbor_text, label, neighbor_overlap, _, _, _ = timed_words[neighbor]
                if label is None or neighbor_overlap or coverage.keys() - {label}:
                    continue
                if neighbor < index:
                    gap = start - right
                    first, second = neighbor_text, text
                else:
                    gap = left - end
                    first, second = text, neighbor_text
                if (abs(gap) <= (0.12 if coverage else 0.04)
                        and not first.rstrip('”"’\')]}').endswith((".", "?", "!"))
                        and second[0].islower()):
                    candidates.add(label)
            if len(candidates) == 1:
                speaker = candidates.pop()
                suggested = True
        previous = turns[-1] if turns else None
        # Two words with diarized speech are as far apart as that speech; a stretched
        # timestamp must not join lines across a music break.
        gap = cue[0] - previous_cue_end if heard and previous_heard else start - previous_end
        if (previous and previous["speakerId"] == speaker
                and gap <= 0.65 and cue[1] - previous["start"] <= 8):
            previous["text"] += " " + text
            previous["end"] = min(duration, max(previous["end"], cue[1]))
            previous["speakerSuggested"] |= suggested
            # Overlap is a review note; it must not split one speaker's sentence.
            previous["overlap"] |= overlap
        else:
            begin, finish = cue
            if previous and begin < previous["end"]:
                # Leave room for both cues when a handoff falls close to the clip end.
                remaining = duration - previous["start"]
                earliest = previous["start"] + min(MIN_CUE, remaining / 2)
                midpoint = (begin + previous["end"]) / 2
                begin = min(max(earliest, midpoint), math.nextafter(duration, 0))
                previous["end"] = begin
                finish = min(duration, max(finish, begin + MIN_CUE))
            turns.append({
                "id": f"turn-{len(turns) + 1}", "start": begin, "end": finish,
                "text": text, "speakerId": speaker, "overlap": overlap,
                "speakerSuggested": suggested,
            })
        previous_end, previous_cue_end, previous_heard = end, cue[1], heard
    return {"version": 1, "speakers": speakers, "turns": turns}


def load_recognizer(settings):
    """Return a function from 16 kHz samples to punctuated, timed English words."""
    import torch
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration, Qwen3ASRForTokenClassification

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32

    def load(model_class, name, revision):
        processor = AutoProcessor.from_pretrained(name, revision=revision, **settings)
        model = model_class.from_pretrained(name, revision=revision, use_safetensors=True, dtype=dtype, **settings)
        return processor, model.to(device).eval()

    asr_processor, asr = load(Qwen3ASRForConditionalGeneration, TRANSCRIBER, TRANSCRIBER_REVISION)
    align_processor, aligner = load(Qwen3ASRForTokenClassification, ALIGNER, ALIGNER_REVISION)

    def recognize(samples):
        with torch.inference_mode():
            inputs = asr_processor.apply_transcription_request(
                audio=samples, language="English").to(device, dtype)
            output = asr.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            answer = output[:, inputs["input_ids"].shape[1]:]
            tokens = transcript_tokens(asr_processor.decode(answer, return_format="transcription_only")[0])
            if not tokens:
                return []
            inputs, word_lists = align_processor.prepare_forced_aligner_inputs(
                audio=samples, transcript=" ".join(tokens), language="English")
            inputs = inputs.to(device, dtype)
            aligned, = align_processor.decode_forced_alignment(
                logits=aligner(**inputs).logits, input_ids=inputs["input_ids"], word_lists=word_lists,
                timestamp_token_id=aligner.config.timestamp_token_id)
        return timed_words(tokens, aligned)

    return recognize


def diarize(waveform, settings):
    """Return speakers, their speech spans, and the spans where several speak."""
    import numpy as np
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(NEMOTRON, revision=NEMOTRON_REVISION, **settings)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        NEMOTRON, revision=NEMOTRON_REVISION, use_safetensors=True, dtype=torch.float32, **settings,
    ).eval()
    inputs = processor(waveform, sampling_rate=SAMPLE_RATE).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    scores, winners = logits.max(dim=-1, keepdim=True)
    exclusive = torch.full_like(logits, -torch.inf).scatter(-1, winners, scores)
    segments = processor.extract_speaker_dict(exclusive, inputs.attention_mask)[0]

    speakers = []
    labels = {}
    spans = []
    for segment in segments:
        number = segment["Speaker"]
        if number not in labels:
            label = f"speaker-{len(labels) + 1}"
            labels[number] = label
            speakers.append({"id": label, "name": f"Speaker {len(labels)}"})
        spans.append((segment["Start"], segment["End"], labels[number]))

    active = ((logits.sigmoid() > 0.5).sum(dim=-1) > 1) & inputs.attention_mask.bool()
    boundaries = np.flatnonzero(np.diff(active[0].cpu().numpy(), prepend=False, append=False))
    step = processor.feature_extractor.hop_length / SAMPLE_RATE
    overlaps = [(start * step, end * step) for start, end in zip(boundaries[::2], boundaries[1::2])]
    return speakers, spans, overlaps


def analyze(path, cache):
    import numpy as np
    import torch

    torch.set_num_threads(3)
    with wave.open(str(path)) as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, SAMPLE_RATE, 2):
            raise ValueError("Analysis audio must be mono 16 kHz PCM.")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    waveform = samples.astype(np.float32) / 32768
    settings = {"cache_dir": cache, "local_files_only": True}
    speakers, spans, overlaps = diarize(waveform, settings)
    words = transcribe_words(load_recognizer(settings), waveform, spans)
    return make_draft(words, speakers, spans, overlaps, len(waveform) / SAMPLE_RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.audio, args.cache), ensure_ascii=False))


if __name__ == "__main__":
    main()
