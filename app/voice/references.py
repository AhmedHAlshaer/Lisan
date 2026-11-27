"""Extract up to `count` reusable references per reviewed speaker from local source PCM.

The source is the mono PCM16 analysis copy, or a dialogue stem on that same timeline.
Speakers without a usable clean turn are omitted, so generation reports their missing
references.
"""

import wave
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from app.dialect.manifest import line_identity

from .generate import TakeError, decoded_duration
from .manifest import overlaps_other_speech

# A retry clip shorter than this gives the voice models too little of the speaker to clone.
MIN_ALTERNATE_SECONDS = 1.0


def extract_references(job_dir, source_wav, review):
    """Pick the longest usable clean source turn per speaker."""
    return extract_reference_sets(job_dir, source_wav, review, count=1)[0]


def extract_reference_sets(job_dir, source_wav, review, *, count):
    """Return `count` ranked sets of clean source turns, at most one per speaker in each set.

    The first set holds each speaker's longest usable turn. Later sets hold retry
    alternates of at least MIN_ALTERNATE_SECONDS.
    """
    turns = [line_identity(turn) for turn in review["turns"]]
    candidates = [
        turn for turn in turns
        if not overlaps_other_speech(turns, turn["speakerId"], turn["start"], turn["end"])
    ]
    candidates.sort(key=lambda turn: turn["end"] - turn["start"], reverse=True)
    root = Path(job_dir).resolve(strict=True)
    found = {}
    result = [[] for _ in range(count)]
    with wave.open(str(source_wav), "rb") as source:
        rate = source.getframerate()
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Reference extraction requires the source timeline as mono PCM16 WAV.")
        with TemporaryDirectory(dir=root) as scratch:
            for index, turn in enumerate(candidates, 1):
                speaker, start, end = turn["speakerId"], turn["start"], turn["end"]
                choices = found.setdefault(speaker, [])
                if len(choices) == count or round(end * rate) > source.getnframes():
                    continue
                if choices and end - start < MIN_ALTERNATE_SECONDS:
                    continue
                source.setpos(round(start * rate))
                sample_count = round(end * rate) - source.tell()
                if sample_count <= 0:
                    continue
                frames = source.readframes(sample_count)
                if len(frames) != sample_count * 2:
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
