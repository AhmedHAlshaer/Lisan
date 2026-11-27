"""Write a dialogue stem of the 16 kHz analysis WAV so voice references skip music and effects."""

import argparse
import wave
from pathlib import Path

import numpy as np

from .separate import background

ANALYSIS_RATE = 16_000
SEPARATOR_RATE = 48_000
VOCAL_SCALE = 1.021  # background() subtracts this multiple of its vocal estimate


def read_pcm16_mono(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, ANALYSIS_RATE):
            raise ValueError("The analysis audio must be 16 kHz mono PCM16.")
        raw = stream.readframes(stream.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def dialogue_stem(samples, model):
    from scipy.signal import resample_poly

    stereo = np.repeat(resample_poly(samples, 3, 1)[:, None], 2, axis=1).astype(np.float32)
    vocals = (stereo - background(stereo, model)) / VOCAL_SCALE
    mono = resample_poly(vocals.mean(axis=1), 1, 3)[:len(samples)]
    return np.clip(mono, -1, 32767 / 32768)


def write_pcm16_mono(path, samples):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, ANALYSIS_RATE, 0, "NONE", "not compressed"))
        stream.writeframes((samples * 32768).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--separator-model", type=Path, required=True)
    args = parser.parse_args()
    try:
        write_pcm16_mono(args.output, dialogue_stem(read_pcm16_mono(args.source), args.separator_model))
    except (OSError, ValueError, wave.Error, EOFError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
