"""Extract up to `count` reusable references per reviewed speaker from local source PCM.

The source is the mono PCM16 analysis copy, or a dialogue stem on that same timeline.
Speakers without a usable clean turn are omitted, so generation reports their missing
references.
"""

import math
import wave
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from app.dialect.manifest import line_identity

from .generate import MIN_DECODED_SECONDS, TakeError, decoded_duration
from .manifest import overlaps_other_speech

# A retry clip shorter than this gives the voice models too little of the speaker to clone.
MIN_ALTERNATE_SECONDS = 1.0
# A turn this far below the speaker's loudest turn is mostly silence the voice cannot learn from.
SILENT_BELOW_LOUDEST_DB = 25.0
# Samples at or above this share of full scale mean the turn was shouted or clipped.
CLIPPED_PEAK = 0.98
_FULL_SCALE = 32768.0


def clip_levels(frames):
    """Return (rms, peak) of mono PCM16 frames as shares of full scale."""
    samples = array("h", frames)
    if not samples:
        return 0.0, 0.0
    rms = math.sqrt(sum(value * value for value in samples) / len(samples)) / _FULL_SCALE
    return rms, max(abs(value) for value in samples) / _FULL_SCALE


def is_calm(text, peak):
    """Shouted or clipped turns make the voice model copy the shouting into every line."""
    return "!" not in (text or "") and peak < CLIPPED_PEAK


def rank_candidates(candidates):
    """Drop near-silent turns, then put calm turns first and longer turns first within each group."""
    loudest = {}
    for turn in candidates:
        loudest[turn["speakerId"]] = max(loudest.get(turn["speakerId"], 0.0), turn["rms"])
    floor = 10 ** (-SILENT_BELOW_LOUDEST_DB / 20)
    audible = [turn for turn in candidates
               if turn["rms"] > 0 and turn["rms"] >= loudest[turn["speakerId"]] * floor]
    return sorted(audible, key=lambda turn: (is_calm(turn["text"], turn["peak"]),
                                             turn["end"] - turn["start"]), reverse=True)


def extract_references(job_dir, source_wav, review):
    """Pick the best usable clean source turn per speaker."""
    return extract_reference_sets(job_dir, source_wav, review, count=1)[0]


def extract_reference_sets(job_dir, source_wav, review, *, count):
    """Return `count` ranked sets of clean source turns, at most one per speaker in each set.

    The first set holds each speaker's longest calm turn (no "!" in the English text and
    no clipped samples), else their longest audible one. Later sets hold retry
    alternates of at least MIN_ALTERNATE_SECONDS. Near-silent turns are never used.
    """
    turns = [dict(line_identity(turn), text=turn.get("text", "")) for turn in review["turns"]]
    candidates = [
        turn for turn in turns
        if not overlaps_other_speech(turns, turn["speakerId"], turn["start"], turn["end"])
    ]
    root = Path(job_dir).resolve(strict=True)
    found = {}
    result = [[] for _ in range(count)]
    with wave.open(str(source_wav), "rb") as source:
        rate = source.getframerate()
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Reference extraction requires the source timeline as mono PCM16 WAV.")
        readable = []
        for index, turn in enumerate(candidates, 1):
            if round(turn["end"] * rate) > source.getnframes():
                continue
            source.setpos(round(turn["start"] * rate))
            sample_count = round(turn["end"] * rate) - source.tell()
            # Too short to decode: it must not set the speaker's loudness floor either.
            if sample_count < rate * MIN_DECODED_SECONDS:
                continue
            frames = source.readframes(sample_count)
            if len(frames) != sample_count * 2:
                continue
            rms, peak = clip_levels(frames)
            readable.append(dict(turn, index=index, frames=frames, rms=rms, peak=peak))
        with TemporaryDirectory(dir=root) as scratch:
            for turn in rank_candidates(readable):
                speaker, start, end = turn["speakerId"], turn["start"], turn["end"]
                index, frames = turn["index"], turn["frames"]
                choices = found.setdefault(speaker, [])
                if len(choices) == count:
                    continue
                if choices and end - start < MIN_ALTERNATE_SECONDS:
                    continue
                path = Path(scratch) / f"reference-{index}.wav"
                with wave.open(str(path), "wb") as output:
                    output.setparams(source.getparams())
                    output.writeframes(frames)
                try:
                    decoded_duration(path)
                except TakeError:
                    continue
                choices.append((start, end, path))
            if not any(found.values()):
                return result
            directory = Path(mkdtemp(prefix="references-", dir=root))
            try:
                for speaker, choices in found.items():
                    for index, (start, end, path) in enumerate(choices):
                        target = directory / path.name
                        path.replace(target)
                        result[index].append({"speakerId": speaker, "start": start, "end": end,
                                              "audioPath": target.relative_to(root).as_posix()})
            except BaseException:
                for path in directory.iterdir():
                    path.unlink()
                directory.rmdir()
                raise
    return result
