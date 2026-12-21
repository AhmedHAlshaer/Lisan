"""Remove music and noise from the actors' samples with ClearerVoice, when it is installed.

ClearerVoice runs in its own runtime, so the voice CLI calls it through a subprocess.
If that runtime is missing or fails, the dub copies the uncleaned samples, as before.
"""

import json
import logging
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLEAN_SUFFIX = "-clean"
# Seconds for the whole batch of samples; a stuck runtime must not hold up the dub.
CLEAN_TIMEOUT = 900


def read_mono(source, rate):
    """Return `source` (any rate or channels) as mono float32 samples at `rate`."""
    from math import gcd

    import soundfile
    from scipy.signal import resample_poly

    samples, found = soundfile.read(str(source), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if found != rate:
        divisor = gcd(found, rate)
        samples = resample_poly(samples, rate // divisor, found // divisor).astype("float32")
    return samples


def write_pcm16(samples, target, rate):
    import numpy
    import soundfile

    soundfile.write(str(target), numpy.clip(samples, -1, 1), rate, subtype="PCM_16")


def write_pcm16_mono(source, target, rate):
    """Rewrite `source` (any rate or channels) as mono PCM16 at `rate` in `target`."""
    write_pcm16(read_mono(source, rate), target, rate)


def sample_rate(path):
    import wave

    with wave.open(str(path), "rb") as stream:
        return stream.getframerate()


def clean_references(reference_sets, job_dir, python, models_dir, *, skip=(),
                     run=subprocess.run, convert=write_pcm16_mono):
    """Return the reference sets pointing at cleaned copies, or the originals if cleaning fails.

    Speakers in `skip` (those given a designed voice) keep their rows unchanged. Each cleaned
    copy sits beside its sample, so a row keeps its window on the source timeline.
    """
    root = Path(job_dir).resolve()
    cleaned = {}
    for reference in (ref for refs in reference_sets for ref in refs if ref["speakerId"] not in skip):
        source = (root / reference["audioPath"]).resolve()
        cleaned.setdefault(source, source.with_name(source.stem + CLEAN_SUFFIX + ".wav"))
    if not cleaned:
        return reference_sets
    raw = {source: target.with_suffix(".48k.wav") for source, target in cleaned.items()}
    pairs = [{"input": str(source), "output": str(raw[source])} for source in cleaned]
    try:
        if not Path(python).is_file():
            raise OSError(f"no cleaning runtime at {python}")
        run([str(python), "-B", "-m", "app.voice.enhance", "--models-dir", str(models_dir)],
            input=json.dumps(pairs), text=True, capture_output=True, check=True, cwd=REPO,
            timeout=CLEAN_TIMEOUT)
        for source, target in cleaned.items():
            convert(raw[source], target, sample_rate(source))
    except Exception as error:  # Any failure leaves the dub as it was without cleaning.
        logging.warning("Reference cleaning failed (%s); copying the uncleaned samples.", error)
        for target in cleaned.values():
            target.unlink(missing_ok=True)
        return reference_sets
    finally:
        for path in raw.values():
            path.unlink(missing_ok=True)
    return [[ref if ref["speakerId"] in skip else
             dict(ref, audioPath=cleaned[(root / ref["audioPath"]).resolve()].relative_to(root).as_posix())
             for ref in refs] for refs in reference_sets]
