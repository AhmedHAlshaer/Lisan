"""Produce an offline English dialogue draft from the prepared WAV."""

import argparse
import json
import logging
import math
import re
import sys
import wave
from pathlib import Path
from typing import NamedTuple

if __package__:
    from . import campplus
    from .hidden_speakers import hidden_candidates, split_hidden_speakers
    from .speaker_check import check_speakers, embed_turns, needs_check
    from .sortformer import SORTFORMER_TIMEOUT_EXIT, SortformerTimeout, diarize, diarize_timeout
else:
    import campplus
    from hidden_speakers import hidden_candidates, split_hidden_speakers
    from speaker_check import check_speakers, embed_turns, needs_check
    from sortformer import SORTFORMER_TIMEOUT_EXIT, SortformerTimeout, diarize, diarize_timeout

SAMPLE_RATE = 16_000
SPEECH_PAD = 0.2
ZERO_WORD = 0.01
MIN_CUE = 0.05
TRANSCRIBER = "Qwen/Qwen3-ASR-1.7B-hf"
TRANSCRIBER_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
ALIGNER_REVISION = "c07281df297b9905d24a508279258cccf987a064"
MIN_ASR_TIMEOUT_SECONDS = 120
ASR_TIMEOUT_PER_AUDIO_SECOND = 4
# Very fast speech is about 10 tokens a second; a model stuck in a loop stops here.
TOKENS_PER_SECOND = 12
MIN_NEW_TOKENS = 64
MAX_CYCLE_WORDS = 128
SHORT_PHRASE_WORDS = 2
SHORT_PHRASE_REPEATS = 12
LONG_PHRASE_REPEATS = 4
# No word repeats one character this often; a stuck model can.
MAX_REPEATED_CHARACTERS = 20
MIN_SPLIT_SECONDS = 4
SHORT_WORD = 0.25
# A word this long usually means the aligner spread it over speech the transcript left out.
STRETCHED_WORD = 1.5
PHRASE_PAUSE = 0.5
# A shorter span holds too little speech to transcribe alone.
MIN_SPAN = 0.3
SPAN_PAD = 0.1
SPAN_EDGE = 0.3
# A repeated run takes at least this long per word when a person says it.
MIN_WORD_SECONDS = 0.08
# One speaker's words join into one turn up to this long.
MAX_TURN_SECONDS = 8
# Characters that may follow a sentence's last punctuation mark.
CLOSING_MARKS = '”"’\')]}'
# A word ending this way was cut off; the next words start someone else's sentence.
CUT_OFF_MARKS = ("-", "–", "—", "…")


UNRELIABLE_TRANSCRIPT_EXIT = 65


class UnreliableTranscript(ValueError):
    pass


class Heard(NamedTuple):
    """One transcription: raw word times, and whether the model ran out of room."""
    words: list
    truncated: bool


def analysis_timeout(duration):
    return max(MIN_ASR_TIMEOUT_SECONDS, duration * ASR_TIMEOUT_PER_AUDIO_SECOND) + diarize_timeout(duration)


def word_key(text):
    # Ignore surrounding punctuation while keeping apostrophes inside words.
    return re.sub(r"^[\W_]+|[\W_]+$", "", text.strip()).casefold()


def transcript_tokens(transcript):
    """Split a transcript into spoken words that keep their punctuation."""
    # The model can drop the space after a sentence ("past.It").
    transcript = re.sub(rf"(\w)\1{{{MAX_REPEATED_CHARACTERS},}}", r"\1", transcript)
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

    The aligner drops punctuation, which turn building and translation need, and
    times each Chinese character apart, so one token can span several aligned words.
    """
    def letters(text):
        return "".join(char for char in text.casefold() if char.isalnum())

    words, remaining = [], list(aligned)
    for token in tokens:
        wanted, used = letters(token), []
        while wanted and remaining and wanted.startswith(letters(remaining[0]["text"])):
            used.append(remaining.pop(0))
            wanted = wanted[len(letters(used[-1]["text"])):]
        if wanted or not used:
            raise ValueError("Word timing does not match the transcript.")
        words.append({"text": token, "timestamp": (float(used[0]["start_time"]), float(used[-1]["end_time"]))})
    if remaining:
        raise ValueError("Word timing does not match the transcript.")
    return words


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


def merged_times(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def repeat_count(keys, start, size, needed):
    if start + size * needed > len(keys) or keys[start] != keys[start + size]:
        return 0
    phrase = keys[start:start + size]
    end = start + size
    while keys[end:end + size] == phrase:
        end += size
    return (end - start) // size


def find_loop(words, spans):
    """Return (start, phrase length, repeats) of the first implausible repeated run."""
    speech_times = merged_times((left, right) for left, right, _ in spans)

    def spoken(run):
        left, right = run[0]["timestamp"][0], run[-1]["timestamp"][1]
        seconds = right - left
        if not MIN_WORD_SECONDS <= seconds / len(run) < STRETCHED_WORD:
            return False
        speech = sum(max(0, min(right, end) - max(left, start)) for start, end in speech_times)
        return speech * 2 >= seconds

    keys = [word_key(word["text"]) for word in words]
    start = 0
    while start < len(keys):
        longest = min(MAX_CYCLE_WORDS, (len(keys) - start) // LONG_PHRASE_REPEATS)
        for size in range(1, longest + 1):
            needed = SHORT_PHRASE_REPEATS if size <= SHORT_PHRASE_WORDS else LONG_PHRASE_REPEATS
            repeats = repeat_count(keys, start, size, needed)
            if repeats < needed:
                continue
            end = start + size * repeats
            if not spoken(words[start:end]):
                return start, size, repeats
            start = end
            break
        else:
            start += 1
    return None


def trim_loops(words, spans):
    """Keep one copy of each looping phrase."""
    while (loop := find_loop(words, spans)) is not None:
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


def within(spans, start):
    return [(left - start, right - start, speaker) for left, right, speaker in spans]


def transcribe_without_loops(recognize, waveform, spans, *, retry=True):
    """Transcribe, and retry once in two shorter pieces when the model gets stuck.

    A transcript that still repeats or ran out of room after both pieces is
    handed back as an error, so a stuck model never becomes an ordinary draft.
    """
    heard = recognize(waveform)
    if not heard.truncated and find_loop(heard.words, spans) is None:
        return heard.words
    if not retry or len(waveform) < 2 * MIN_SPLIT_SECONDS * SAMPLE_RATE:
        if heard.truncated:
            raise UnreliableTranscript("The transcript was truncated and could not be retried.")
        logging.warning("The transcript repeated itself; kept one copy of each loop.")
        return trim_loops(heard.words, spans)
    middle = quietest_sample(waveform)
    start = middle / SAMPLE_RATE
    joined = (transcribe_without_loops(recognize, waveform[:middle], spans, retry=False)
              + shifted(transcribe_without_loops(recognize, waveform[middle:], within(spans, start), retry=False), start))
    if find_loop(joined, spans) is not None:
        raise UnreliableTranscript("The transcript still repeated itself after being split.")
    return joined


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


def time_contains(interval, point):
    left, right = interval
    return left <= point < right or left == right == point


def can_replace(phrase, retry, retained, bounds):
    neighbour_times = {}
    for word in retained:
        neighbour_times.setdefault(word_key(word["text"]), []).append(word["timestamp"])
    pending = iter(word_key(word["text"]) for word in phrase)
    needed = next(pending, None)
    for word, source in retry:
        center = sum(word["timestamp"]) / 2
        if not time_contains(bounds, center):
            return False
        key = word_key(word["text"])
        if key == needed:
            needed = next(pending, None)
        elif any(time_contains(times, center) or time_contains(source, times[0])
                 for times in neighbour_times.get(key, ())):
            return False
    return needed is None


def hear_spans(recognize, waveform, spans):
    """Transcribe each speaker span on its own."""
    heard = []
    for left, right, _ in spans:
        start = max(0, round((left - SPAN_PAD) * SAMPLE_RATE))
        end = min(len(waveform), round((right + SPAN_PAD) * SAMPLE_RATE))
        offset = start / SAMPLE_RATE
        words = transcribe_without_loops(recognize, waveform[start:end], within(spans, offset), retry=False)
        heard.extend((word, (left, right)) for word in shifted(words, offset))
    return sorted(heard, key=lambda item: item[0]["timestamp"][0])


def span_bounds(spans):
    return min(span[0] for span in spans), max(span[1] for span in spans)


def retry_bounds(bounds, before, after):
    left, right = bounds
    if before:
        left = max(left, before[-1]["timestamp"][1])
    if after:
        right = min(right, after[0]["timestamp"][0])
    return left, right


def long_word_gaps(word_times):
    return [(end, start) for (_, end), (start, _) in zip(word_times, word_times[1:])
            if start - end > PHRASE_PAUSE]


def needs_span_retry(span, word_times, gaps):
    left, right, _ = span
    covered = sum(max(0, min(right, end) - max(left, start)) for start, end in word_times)
    return covered * 2 < right - left or any(left <= start and end <= right for start, end in gaps)


def sparse_span_groups(spans, word_times):
    gaps = long_word_gaps(word_times)
    groups = []
    right = -math.inf
    for span in spans:
        left, end, _ = span
        if not needs_span_retry(span, word_times, gaps):
            continue
        shared_gap = left - right <= PHRASE_PAUSE and any(start < right <= left < stop for start, stop in gaps)
        if left <= right or shared_gap:
            groups[-1].append(span)
        else:
            groups.append([span])
        right = max(right, end)
    return groups


def words_in_region(words, left, right):
    inside = [i for i, word in enumerate(words) if time_contains((left, right), sum(word["timestamp"]) / 2)]
    if inside:
        return inside[0], inside[-1] + 1
    insertion = next((i for i, word in enumerate(words) if word["timestamp"][0] >= left), len(words))
    return insertion, insertion


def retry_regions(words, spans, duration):
    eligible = sorted(span for span in spans if 0 <= span[0] and span[1] <= duration
                      and span[1] - span[0] >= MIN_SPAN)
    regions = []
    for first, last in stretched_phrases(words):
        left, right = words[first]["timestamp"][0], words[last]["timestamp"][1]
        inside = {span for span in eligible if left - SPAN_EDGE <= span[0] and span[1] <= right + SPAN_EDGE}
        if inside:
            regions.append((first, last + 1, inside))

    word_times = merged_times(word["timestamp"] for word in words)
    for group in sparse_span_groups(eligible, word_times):
        first, stop = words_in_region(words, *span_bounds(group))
        regions.append((first, stop, set(group)))
    return merge_retry_regions(regions)


def merge_retry_regions(regions):
    merged = []
    for first, stop, spans in sorted(regions, key=lambda region: (region[0], region[1], min(region[2]))):
        while merged and (first < merged[-1][1] or spans & merged[-1][2]):
            earlier_first, earlier_stop, earlier_spans = merged.pop()
            first, stop, spans = earlier_first, max(earlier_stop, stop), earlier_spans | spans
        merged.append((first, stop, spans))
    return merged


def transcribe_words(recognize, waveform, spans):
    """Return timed words, retrying loops and regions with evidence of unheard speech."""
    words = transcribe_without_loops(recognize, waveform, spans)
    for first, stop, region in reversed(retry_regions(words, spans, len(waveform) / SAMPLE_RATE)):
        inside = sorted(region)
        left, right = span_bounds(inside)
        try:
            retry = hear_spans(recognize, waveform, inside)
        except ValueError as error:
            logging.warning("Could not hear %.2f-%.2f s again: %s", left, right, error)
            continue
        heard = [word for word, _ in retry]
        before, after = words[:first], words[stop:]
        bounds = retry_bounds((left, right), before, after)
        if not heard or stretched_phrases(heard) or not can_replace(words[first:stop], retry, before + after, bounds):
            logging.info("Rejected span repair at %.2f-%.2f s.", left, right)
            continue
        proposed = before + heard + after
        if find_loop(proposed, spans) is not None:
            logging.warning("Rejected a repeating span repair at %.2f-%.2f s.", left, right)
            continue
        logging.info("Accepted span repair at %.2f-%.2f s.", left, right)
        words = proposed
    words = sorted(words, key=lambda word: word["timestamp"][0])
    if find_loop(words, spans) is not None:
        raise UnreliableTranscript("The final transcript still repeated itself.")
    return spread_instant_words(words)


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


class TimedWord(NamedTuple):
    """One draft word with the speakers heard during it."""
    start: float
    end: float
    text: str
    speaker: str | None
    overlap: bool
    coverage: dict
    cue: tuple
    heard: bool
    suggested: bool = False


def ends_sentence(text):
    return text.rstrip(CLOSING_MARKS).endswith((".", "?", "!"))


def is_cut_off(text):
    return text.rstrip(CLOSING_MARKS).endswith(CUT_OFF_MARKS)


def continues_sentence(text):
    """A word in lower case carries on the sentence before it."""
    return text[:1].islower()


def word_gap(earlier, later):
    # Two words with diarized speech are as far apart as that speech; a stretched
    # timestamp must not join lines across a music break.
    if earlier.heard and later.heard:
        return later.cue[0] - earlier.cue[1]
    return later.start - earlier.end


def sentences(words):
    """Yield (first, stop) word ranges ended by punctuation, a cut-off word or a pause."""
    first = 0
    for index, word in enumerate(words):
        following = words[index + 1] if index + 1 < len(words) else None
        if (following is None or ends_sentence(word.text) or is_cut_off(word.text)
                or word_gap(word, following) >= PHRASE_PAUSE):
            yield first, index + 1
            first = index + 1


def sentence_speaker(sentence):
    """Return the speaker heard most in a sentence that runs on across speakers, else None.

    Only a sentence that fits one turn and changes speaker only where the next word
    continues it in lower case counts; anything else may be a real exchange.
    """
    if len({word.speaker for word in sentence} - {None}) < 2:
        return None
    if sentence[-1].cue[1] - sentence[0].cue[0] > MAX_TURN_SECONDS:
        return None
    if any(earlier.speaker != later.speaker and not continues_sentence(later.text)
           for earlier, later in zip(sentence, sentence[1:])):
        return None
    heard = {}
    for word in sentence:
        for speaker, seconds in word.coverage.items():
            heard[speaker] = heard.get(speaker, 0) + seconds
    first, second = sorted(heard.values(), reverse=True)[:2]
    return max(heard, key=heard.get) if first > second else None


def one_speaker_sentences(words):
    """Give each sentence split across speakers with no pause to the speaker heard most in it.

    Diarization can switch speaker inside a sentence; the moved words are marked suggested.
    """
    words = list(words)
    for first, stop in sentences(words):
        speaker = sentence_speaker(words[first:stop])
        if speaker is not None:
            words[first:stop] = [word._replace(speaker=speaker, suggested=word.speaker != speaker)
                                 for word in words[first:stop]]
    return words


def make_draft(words, speakers, spans, overlaps, duration, *, recover_speaker=None):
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
        timed_words.append(TimedWord(start, end, text, speaker, overlap, coverage, cue, bool(heard)))
    timed_words = one_speaker_sentences(timed_words)

    turns = []
    for index, (start, end, text, speaker, overlap, coverage, cue, _, suggested) in enumerate(timed_words):
        if speaker is None and not overlap and recover_speaker is None:
            candidates = set()
            for neighbor in (index - 1, index + 1):
                if not 0 <= neighbor < len(timed_words):
                    continue
                left, right, neighbor_text, label, neighbor_overlap, *_ = timed_words[neighbor]
                if label is None or neighbor_overlap or coverage.keys() - {label}:
                    continue
                if neighbor < index:
                    gap = start - right
                    first, second = neighbor_text, text
                else:
                    gap = left - end
                    first, second = text, neighbor_text
                if (abs(gap) <= (0.12 if coverage else 0.04)
                        and not ends_sentence(first)
                        and continues_sentence(second)):
                    candidates.add(label)
            if len(candidates) == 1:
                speaker = candidates.pop()
                suggested = True
        if speaker is None and not coverage and recover_speaker is not None:
            speaker = recover_speaker(start, end)
            suggested = speaker is not None
        previous = turns[-1] if turns else None
        if (previous and previous["speakerId"] == speaker
                and word_gap(timed_words[index - 1], timed_words[index]) <= 0.65
                and cue[1] - previous["start"] <= MAX_TURN_SECONDS):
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
        limit = max(MIN_NEW_TOKENS, math.ceil(len(samples) / SAMPLE_RATE * TOKENS_PER_SECOND))
        with torch.inference_mode():
            inputs = asr_processor.apply_transcription_request(
                audio=samples, language="English").to(device, dtype)
            output = asr.generate(**inputs, max_new_tokens=limit, do_sample=False)
            answer = output[:, inputs["input_ids"].shape[1]:]
            # The parsed formats silently delete repeated speech, so read the raw answer.
            raw = asr_processor.decode(answer, return_format="raw", skip_special_tokens=True)[0]
            tokens = transcript_tokens(raw.rpartition("<asr_text>")[2])
            if not tokens:
                return Heard([], False)
            inputs, word_lists = align_processor.prepare_forced_aligner_inputs(
                audio=samples, transcript=" ".join(tokens), language="English")
            inputs = inputs.to(device, dtype)
            aligned, = align_processor.decode_forced_alignment(
                logits=aligner(**inputs).logits, input_ids=inputs["input_ids"], word_lists=word_lists,
                timestamp_token_id=aligner.config.timestamp_token_id)
        return Heard(timed_words(tokens, aligned), answer.shape[1] >= limit)

    return recognize


def check_voices(draft, waveform, scores, seed_vc):
    """Check speakers by voice with one CAM++ model, loaded only when a check applies."""
    candidates = hidden_candidates(draft["turns"], scores.hidden_channel)
    if not candidates and not needs_check(draft["turns"]):
        return
    embeddings = embed_turns(draft["turns"], waveform, lambda: campplus.load_embedder(seed_vc, SAMPLE_RATE),
                             sample_rate=SAMPLE_RATE)
    if embeddings is not None:
        check_speakers(draft, embeddings)
        split_hidden_speakers(draft, candidates, embeddings)


def analyze(path, cache, seed_vc):
    import numpy as np
    import torch

    torch.set_num_threads(3)
    with wave.open(str(path)) as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, SAMPLE_RATE, 2):
            raise ValueError("Analysis audio must be mono 16 kHz PCM.")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    waveform = samples.astype(np.float32) / 32768
    settings = {"cache_dir": cache, "local_files_only": True}
    duration = len(waveform) / SAMPLE_RATE
    speakers, spans, overlaps, scores = diarize(path, duration)
    words = transcribe_words(load_recognizer(settings), waveform, spans)
    draft = make_draft(words, speakers, spans, overlaps, duration, recover_speaker=scores.recover)
    check_voices(draft, waveform, scores, seed_vc)
    return draft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seed-vc", type=Path, required=True, help="the Seed-VC checkout that holds CAM++")
    args = parser.parse_args()
    try:
        draft = analyze(args.audio, args.cache, args.seed_vc)
    except SortformerTimeout as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(SORTFORMER_TIMEOUT_EXIT) from error
    except UnreliableTranscript as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(UNRELIABLE_TRANSCRIPT_EXIT) from error
    print(json.dumps(draft, ensure_ascii=False))


if __name__ == "__main__":
    main()
