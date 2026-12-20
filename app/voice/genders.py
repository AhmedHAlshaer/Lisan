"""Classify reviewed speakers from the upload's analysis WAV in the voice runtime."""

import argparse
import json
import wave
from array import array
from pathlib import Path

from .designed import speaker_genders
from .local import CACHE, load_gender_classifier
from .manifest import read_json


def read_mono_pcm16(path):
    """Return (samples as floats in [-1, 1], rate) from the mono PCM16 source timeline."""
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError("Voice checks need mono PCM16 WAV.")
        samples = array("h", stream.readframes(stream.getnframes()))
        return [value / 32768 for value in samples], stream.getframerate()


def classify_speakers(source_wav, review, classify):
    signal, rate = read_mono_pcm16(source_wav)
    return speaker_genders(signal, rate, review["turns"], classify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_wav", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        classify = load_gender_classifier(args.cache)
        if classify is None:
            raise ValueError("Voice gender classifier unavailable.")
        genders = classify_speakers(args.source_wav, review, classify)
    except Exception as error:  # an optional model init or inference failure is reported to the caller
        parser.exit(1, f"{error}\n")
    print(json.dumps(genders))


if __name__ == "__main__":
    main()
