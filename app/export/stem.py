"""Write the dialogue stem that actor samples are copied from, so they skip music and effects.

With --soundtrack the original media is separated at the separator's own 48 kHz, so the
actor's voice above 8 kHz reaches the samples, and the soundtrack is saved for export to
reuse instead of separating the same original again. Without it the 16 kHz analysis WAV
is separated, the dub job's fallback when the original cannot be.
"""

import argparse
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import render
from .separate import background

ANALYSIS_RATE = 16_000
SEPARATOR_RATE = render.RATE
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
    return resample_poly(vocals.mean(axis=1), 1, 3)[:len(samples)]


def read_original(source):
    """Return (48 kHz stereo decode, the same on the playback timeline, where the decode starts on it)."""
    with TemporaryDirectory(prefix="separate-") as folder:
        work = Path(folder)
        decoded, original, info = render.read_original(render.compile_helper(work), source, work)
    return decoded, original, render.timeline_start(decoded, info)


def analysis_timeline(samples, start, frames):
    """Move playback-timeline `samples` onto the decode's timeline, the one analysis.wav and the review use."""
    part = samples[start:start + frames]
    return np.pad(part, (0, frames - len(part)))


def separate_original(source, stem_path, soundtrack_path, model):
    """Separate the original once at 48 kHz into the dialogue stem and the soundtrack export mixes over."""
    from scipy.io.wavfile import write

    decoded, original, start = read_original(source)
    soundtrack = background(original, model)
    write(soundtrack_path, SEPARATOR_RATE, soundtrack.astype(np.float32))
    vocals = ((original - soundtrack) / VOCAL_SCALE).mean(axis=1)
    write_pcm16_mono(stem_path, analysis_timeline(vocals, start, len(decoded)), SEPARATOR_RATE)


def write_pcm16_mono(path, samples, rate=ANALYSIS_RATE):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the 16 kHz analysis WAV, or the original media with --soundtrack")
    parser.add_argument("output", type=Path)
    parser.add_argument("--separator-model", type=Path, required=True)
    parser.add_argument("--soundtrack", type=Path,
                        help="separate the original media at 48 kHz and save its soundtrack here for export")
    args = parser.parse_args()
    try:
        if args.soundtrack:
            separate_original(args.source, args.output, args.soundtrack, args.separator_model)
        else:
            write_pcm16_mono(args.output, dialogue_stem(read_pcm16_mono(args.source), args.separator_model))
    except (OSError, ValueError, wave.Error, EOFError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
