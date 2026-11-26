"""Extract one reusable reference per reviewed speaker from local source PCM."""

import wave
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from app.dialect.manifest import line_identity

from .generate import TakeError, decoded_duration
from .manifest import overlaps_other_speech


def extract_references(job_dir, source_wav, review):
    """Pick the longest clean source turn with usable audio for each speaker.

    Use the mono PCM16 analysis copy or a dialogue stem on that same timeline.
    Unusable speakers are omitted so generation can report their missing references.
    """
    turns = [line_identity(turn) for turn in review["turns"]]
    candidates = [
        turn for turn in turns
        if not overlaps_other_speech(turns, turn["speakerId"], turn["start"], turn["end"])
    ]
    candidates.sort(key=lambda turn: turn["end"] - turn["start"], reverse=True)
    root = Path(job_dir).resolve(strict=True)
    found = {}
    with wave.open(str(source_wav), "rb") as source:
        rate = source.getframerate()
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Reference extraction requires the source timeline as mono PCM16 WAV.")
        with TemporaryDirectory(dir=root) as scratch:
            for turn in candidates:
                speaker, start, end = turn["speakerId"], turn["start"], turn["end"]
                if speaker in found or round(end * rate) > source.getnframes():
                    continue
                source.setpos(round(start * rate))
                count = round(end * rate) - source.tell()
                frames = source.readframes(count)
                if len(frames) != count * 2:
                    continue
                path = Path(scratch) / f"speaker-{len(found) + 1}.wav"
                with wave.open(str(path), "wb") as output:
                    output.setparams(source.getparams())
                    output.writeframes(frames)
                try:
                    decoded_duration(path)
                except TakeError:
                    continue
                found[speaker] = (start, end, path)
            if not found:
                return []
            directory = Path(mkdtemp(prefix="references-", dir=root))
            result = []
            try:
                for speaker, (start, end, path) in found.items():
                    target = directory / path.name
                    path.replace(target)
                    result.append({"speakerId": speaker, "start": start, "end": end,
                                   "audioPath": target.relative_to(root).as_posix()})
            except BaseException:
                for path in directory.iterdir():
                    path.unlink()
                directory.rmdir()
                raise
    return result
