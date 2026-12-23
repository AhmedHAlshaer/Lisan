"""Convert spoken takes to an actor's voice with Seed-VC; runs in the Seed-VC runtime.

Reads one JSON request per line on stdin: {"source", "target", "output", "seed"}. Converts the
source speech's timbre to the target speaker's (wording, timing and Arabic
pronunciation stay) and writes a 22.05 kHz WAV. Answers one JSON line per request.
"""

import argparse
import json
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
        # The BigVGAN vocoder's upsampling exceeds a Metal channel limit; only it runs on the CPU.
        model.bigvgan_model = OnCpu(model.bigvgan_model, torch)
    answer({"ready": True})
    for request in sys.stdin:
        try:
            job = json.loads(request)
            torch.manual_seed(job["seed"])
            audio = run_to_end(model.convert_voice(job["source"], job["target"], diffusion_steps=DIFFUSION_STEPS,
                                                   length_adjust=1.0, inference_cfg_rate=CFG_RATE,
                                                   f0_condition=False, stream_output=False))
            soundfile.write(job["output"], audio, 22050, subtype="PCM_16")
            answer({"ok": True})
        except Exception as error:  # report and keep serving; the caller keeps the unconverted take
            answer({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
