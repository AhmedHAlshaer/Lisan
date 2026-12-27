"""Extract up to `count` reusable references per reviewed speaker from local source PCM.

The source is the mono PCM16 analysis copy, or a dialogue stem on that same timeline.
Speakers without a usable clean turn are omitted so the caller can choose a fallback.
`join_references` gives each actor one sample made of several clean turns.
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
# Enough of a speaker for a stable copy; more only slows every line down.
JOINED_SECONDS = 12.0
JOIN_GAP_SECONDS = 0.25
# Less calm, clean speech than this is too little to copy an actor from.
MIN_ACTOR_SECONDS = 3.0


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


def speakers_with_readable_references(*reference_path_sets):
    """Find speakers with a decodable WAV among the validated primary and alternate paths."""
    speakers = set()
    for paths in reference_path_sets:
        for speaker, path in paths.items():
            if speaker in speakers:
                continue
            try:
                decoded_duration(path)
            except TakeError:
                continue
            speakers.add(speaker)
    return speakers


def extract_reference_sets(job_dir, source_wav, review, *, count):
    """Return `count` ranked sets of clean source turns, at most one per speaker in each set.

    The first set holds each speaker's longest calm turn (no "!" in the English text and
    no clipped samples), else their longest audible one. Later sets hold retry
    alternates of at least MIN_ALTERNATE_SECONDS. Near-silent turns are never used.
    """
    root = Path(job_dir).resolve(strict=True)
    found = {}
    result = [[] for _ in range(count)]
    with wave.open(str(source_wav), "rb") as source:
        readable = _readable_turns(source, review)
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


def _readable_turns(source, review):
    """Return each non-overlapping turn long enough to decode, with its frames and levels."""
    if source.getnchannels() != 1 or source.getsampwidth() != 2:
        raise ValueError("Reference extraction requires the source timeline as mono PCM16 WAV.")
    rate = source.getframerate()
    turns = [dict(line_identity(turn), text=turn.get("text", "")) for turn in review["turns"]]
    candidates = [
        turn for turn in turns
        if not overlaps_other_speech(turns, turn["speakerId"], turn["start"], turn["end"])
    ]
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
    return readable


def join_references(job_dir, source_wav, review, references):
    """Return (references, clean_seconds): each actor's calm turns joined into one sample.

    A single turn can be mostly silence, and a voice copied from one drifts. A speaker
    with two or more calm, audible, non-overlapping turns gets one sample of up to
    JOINED_SECONDS of them, longest first, with short gaps between, unless their longest
    calm turn alone holds more speech. Its window names the first joined turn, so it
    still points at a clean turn of that speaker. Other speakers keep the reference they
    had. `clean_seconds` maps every speaker to the calm speech found for them, so the
    caller can tell who has too little to copy.
    """
    root = Path(job_dir).resolve(strict=True)
    clean_seconds = {turn["speakerId"]: 0.0 for turn in review["turns"]}
    chosen = {}
    longest = {}
    with wave.open(str(source_wav), "rb") as source:
        params = source.getparams()
        rate = source.getframerate()
        for turn in rank_candidates(_readable_turns(source, review)):
            if not is_calm(turn["text"], turn["peak"]):
                continue
            seconds = turn_seconds([turn])
            clean_seconds[turn["speakerId"]] += seconds
            longest.setdefault(turn["speakerId"], seconds)  # ranked longest first
            picked = chosen.setdefault(turn["speakerId"], [])
            if turn_seconds(picked) + seconds <= JOINED_SECONDS:
                picked.append(turn)
    joined = {}
    folder = None
    gap = bytes(2 * round(JOIN_GAP_SECONDS * rate))
    for speaker, turns in chosen.items():
        if len(turns) < 2 or turn_seconds(turns) <= longest[speaker]:
            continue  # the reference they had holds as much calm speech
        folder = folder or Path(mkdtemp(prefix="references-joined-", dir=root))
        path = folder / f"joined-{len(joined) + 1}.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams(params)
            output.writeframes(gap.join(turn["frames"] for turn in turns))
        joined[speaker] = {"speakerId": speaker, "start": turns[0]["start"], "end": turns[0]["end"],
                           "audioPath": path.relative_to(root).as_posix()}
    result = [joined.pop(row["speakerId"], row) for row in references]
    return result + list(joined.values()), clean_seconds


def turn_seconds(turns):
    """Return the seconds of speech the source turns span, gaps between them not counted."""
    return sum(turn["end"] - turn["start"] for turn in turns)
