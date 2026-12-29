"""Convert spoken takes to an actor's voice with Seed-VC; runs in the Seed-VC runtime.

Reads one JSON request per line on stdin: {"source", "target", "output", "seed"}. Converts the
source speech's timbre to the target speaker's (wording, timing and Arabic
pronunciation stay). Writes a 44.1 kHz WAV with F0 conditioning (22.05 kHz without it)
and answers one JSON line per request.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

DIFFUSION_STEPS = 25
CFG_RATE = 0.7


def run_to_end(generator):
    """Seed-VC's convert_voice is a generator even without streaming; its result is the return value."""
    while True:
        try:
            next(generator)
        except StopIteration as finished:
            return finished.value


class OnCpu:
    """Run a module on the CPU while the rest of Seed-VC stays on the GPU."""

    def __init__(self, module, torch):
        self.module, self.torch = module.cpu(), torch

    def __call__(self, features):
        with self.torch.inference_mode():
            return self.module(features.float().cpu())


def configure_mps(model, torch):
    # BigVGAN upsampling exceeds a Metal channel limit.
    model.bigvgan_model = OnCpu(model.bigvgan_model, torch)
    model.bigvgan_44k_model = OnCpu(model.bigvgan_44k_model, torch)
    if hasattr(model, "rmvpe") and hasattr(model.rmvpe, "infer_from_audio"):
        infer = model.rmvpe.infer_from_audio

        def infer_float32(*args, **kwargs):
            # The wrapper compares torch.device("mps") with a string before casting.
            return infer(*args, **kwargs).astype("float32")

        model.rmvpe.infer_from_audio = infer_float32


def median_f0(model, path, minimum_frames, cache, bounds=()):
    import librosa
    import numpy as np

    info = Path(path).stat()
    key = (path, *bounds, info.st_size, info.st_mtime_ns)
    if key not in cache:
        window = {"offset": bounds[0], "duration": bounds[1] - bounds[0]} if bounds else {}
        audio, _ = librosa.load(path, sr=16000, mono=True, dtype=np.float32, **window)
        f0 = model.rmvpe.infer_from_audio(audio)
        voiced = f0[np.isfinite(f0) & (f0 > 50)]
        cache[key] = float(np.median(voiced)) if len(voiced) >= minimum_frames else None
    return cache[key]


def estimate_pitch_shift(model, job, cache):
    try:
        original, start, end = job["original"], float(job["start"]), float(job["end"])
        if not (0 <= start < end and math.isfinite(end)):
            return 0.0
        ref_f0 = median_f0(model, job["target"], 10, cache)
        turn_f0 = median_f0(model, original, 15, cache, (start, end))
        if ref_f0 is not None and turn_f0 is not None:
            return max(-4.0, min(4.0, 12.0 * math.log2(turn_f0 / ref_f0)))
    except Exception:
        # Missing audio or unsuccessful pitch tracking should not reject the take.
        pass
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-vc", type=Path, required=True, help="the Seed-VC source checkout")
    args = parser.parse_args()
    # Seed-VC prints progress to stdout; keep stdout for answers only and send the rest to the log.
    answers = sys.stdout
    sys.stdout = sys.stderr

    def answer(message):
        answers.write(json.dumps(message) + "\n")
        answers.flush()

    os.chdir(args.seed_vc)  # Seed-VC resolves its checkpoints relative to the checkout
    sys.path.insert(0, str(args.seed_vc))
    import soundfile
    import torch
    from seed_vc_wrapper import SeedVCWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model = SeedVCWrapper(device=device)
    if device.type == "mps":
        configure_mps(model, torch)
    pitch_cache = {}
    answer({"ready": True})
    for request in sys.stdin:
        try:
            job = json.loads(request)
            torch.manual_seed(job["seed"])
            f0_condition = job.get("f0_condition", True)
            pitch_shift = job.get("pitch_shift", 0.0)
            if f0_condition and "pitch_shift" not in job:
                with torch.inference_mode():
                    pitch_shift = estimate_pitch_shift(model, job, pitch_cache)
            audio = run_to_end(model.convert_voice(job["source"], job["target"], diffusion_steps=DIFFUSION_STEPS,
                                                   length_adjust=1.0, inference_cfg_rate=CFG_RATE,
                                                   f0_condition=f0_condition,
                                                   auto_f0_adjust=job.get("auto_f0_adjust", True),
                                                   pitch_shift=pitch_shift, stream_output=False))
            soundfile.write(job["output"], audio, 44100 if f0_condition else 22050, subtype="PCM_16")
            answer({"ok": True})
        except Exception as error:  # report and keep serving; the caller keeps the unconverted take
            answer({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
