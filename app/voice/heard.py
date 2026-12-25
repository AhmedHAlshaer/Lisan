"""Hear each reviewed line in the separated dialogue stem with the voice stage's speech recognizer (#166).

Export copies the tone of the English line under a cue only when this pass heard that line's
words there. Recognised words are evidence of the actor speaking that no sound measure gives:
an alarm, hum or other effect the separator kept in the actor's place yields none of them, even
when it repeats under several of the actor's lines and sounds identical each time.
"""

import argparse
import json
import wave
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.take_selection import normalized_words

from .generate import TakeError
from .local import CACHE, load_transcriber
from .manifest import read_json

# Saved next to voice.json in the dub job; export reads it with --heard.
HEARD_NAME = "heard.json"
# The fields of each line's evidence: its English words, and how many of them the recognizer heard.
COUNTS = ("words", "heard")


def identity(review):
    """The review revision a pass heard: an edited or retimed line needs hearing again."""
    return {"sourceId": review["sourceId"], "reviewRevision": review["revision"]}


def evidence(review, lines):
    return {**identity(review), "lines": lines}


def heard_words(text, transcript):
    """How many of `text`'s words `transcript` holds, each counted as often as the line says it."""
    expected, spoken = Counter(normalized_words(text)), Counter(normalized_words(transcript))
    return sum((expected & spoken).values())


def cue_audio(source, turn, path):
    """Write the stem under `turn`'s cue to `path` as a WAV of the same format."""
    rate = source.getframerate()
    begin = min(source.getnframes(), max(0, round(turn["start"] * rate)))
    source.setpos(begin)
    frames = source.readframes(max(0, round(turn["end"] * rate) - begin))
    with wave.open(str(path), "wb") as output:
        output.setparams(source.getparams())
        output.writeframes(frames)


def hear_lines(stem_wav, review, transcribe):
    """By turn ID, the words of each line with any, and how many `transcribe(path)` hears under its cue.

    A line the recognizer fails on is left out: no evidence either way.
    """
    lines = {}
    with wave.open(str(stem_wav), "rb") as source, TemporaryDirectory() as scratch:
        for index, turn in enumerate(review["turns"]):
            words = len(normalized_words(turn["text"]))
            if not words:
                continue
            path = Path(scratch) / f"cue-{index}.wav"
            cue_audio(source, turn, path)
            try:
                transcript = transcribe(path)
            except TakeError:
                continue
            lines[turn["id"]] = {"words": words, "heard": heard_words(turn["text"], transcript)}
    return lines


def valid_counts(row):
    return (isinstance(row, dict) and set(row) == set(COUNTS)
            and all(type(row[key]) is int for key in COUNTS) and 0 <= row["heard"] <= row["words"]
            and row["words"] > 0)


def heard_lines(document, review):
    """The per-line evidence in a saved pass, refused unless it heard this review revision's lines."""
    expected = identity(review)
    turns = {turn["id"] for turn in review["turns"]}
    if (not isinstance(document, dict) or set(document) != {*expected, "lines"}
            or any(document[key] != value for key, value in expected.items())
            or not isinstance(document["lines"], dict)
            or not all(turn in turns and valid_counts(row) for turn, row in document["lines"].items())):
        raise ValueError("The speech evidence does not match this review revision. Rerun voice generation.")
    return document["lines"]


def read_heard(path, review):
    try:
        return heard_lines(read_json(path), review)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("The speech evidence could not be read. Rerun voice generation.") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem_wav", type=Path, help="the separated dialogue stem on the review's timeline")
    parser.add_argument("review", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        recognizer = load_transcriber(args.cache)
        lines = hear_lines(args.stem_wav, review, lambda path: recognizer.transcribe(path, "english"))
    except Exception as error:  # an optional model init or inference failure is reported to the caller
        parser.exit(1, f"{error}\n")
    print(json.dumps(evidence(review, lines)))


if __name__ == "__main__":
    main()
