"""Produce an offline English dialogue draft from the prepared WAV."""

import argparse
import json
import math
import re
import wave
from pathlib import Path

SAMPLE_RATE = 16_000
SPEECH_PAD = 0.2
ZERO_WORD = 0.01
MIN_CUE = 0.05
WHISPER = "openai/whisper-small.en"
WHISPER_REVISION = "e8727524f962ee844a7319d92be39ac1bd25655a"
NEMOTRON = "nvidia/Nemotron-3-Diarization"
NEMOTRON_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"


def reconcile_words(words, duration):
    """Collapse overlapping copies in Whisper's time-ordered word estimates."""
    reconciled = []
    for word in words:
        text = word["text"].strip()
        start, end = word["timestamp"]
        if start is None or end is None or not all(map(math.isfinite, (start, end))):
            raise ValueError("Whisper returned a word without valid timing.")
        start = max(0, min(duration, start))
        end = max(start, min(duration, end))
        if not text:
            continue
        # Ignore surrounding punctuation while keeping apostrophes inside words.
        key = re.sub(r"^[\W_]+|[\W_]+$", "", text).casefold()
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
            # Whisper can give a short word no duration; keep it as a brief word at that time.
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
            # Trim a word Whisper stretched across silence to the speech around it.
            # The cue uses the trimmed time; joining rules keep Whisper's own spacing.
            cue = (max(start, min(left for left, _ in heard) - SPEECH_PAD),
                   min(end, max(right for _, right in heard) + SPEECH_PAD))
        speaker = max(coverage, key=coverage.get) if coverage else None
        # Whisper can stretch a word across silence; only competing speech makes it ambiguous.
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


def analyze(path, cache):
    import numpy as np
    import torch
    from transformers import (
        AutoModelForAudioFrameClassification, AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline,
    )

    torch.set_num_threads(3)
    with wave.open(str(path)) as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, SAMPLE_RATE, 2):
            raise ValueError("Analysis audio must be mono 16 kHz PCM.")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    waveform = samples.astype(np.float32) / 32768
    duration = len(waveform) / SAMPLE_RATE

    settings = {"cache_dir": cache, "local_files_only": True}
    processor = AutoProcessor.from_pretrained(WHISPER, revision=WHISPER_REVISION, **settings)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        WHISPER, revision=WHISPER_REVISION, use_safetensors=True, attn_implementation="eager", **settings,
    )
    recognize = pipeline(
        "automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor, device=-1,
        chunk_length_s=30, stride_length_s=(5, 5),
    )
    result = recognize(
        {"raw": waveform, "sampling_rate": SAMPLE_RATE}, return_timestamps="word",
        # Pin the decoder the seam comparison measured (the runtime's own default).
        generate_kwargs={"num_beams": 5, "do_sample": False},
    )
    del recognize, model, processor
    # Overlapping ASR windows can return a few words out of order.
    words = sorted(result["chunks"], key=lambda word: word["timestamp"][0] or 0)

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
    return make_draft(words, speakers, spans, overlaps, duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.audio, args.cache), ensure_ascii=False))


if __name__ == "__main__":
    main()
