"""Clean actor reference clips with ClearerVoice; runs in the enhancement runtime.

Reads a JSON list of {"input", "output"} pairs on stdin and writes each cleaned clip
(48 kHz) to its output. The voice CLI converts the result back to mono PCM16.
"""

import argparse
import json
import os
import sys
from pathlib import Path

MODEL = "MossFormer2_SE_48K"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True, help="where ClearerVoice keeps its checkpoints")
    args = parser.parse_args()
    pairs = json.load(sys.stdin)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.models_dir)  # ClearerVoice looks for checkpoints/ in the working directory
    from clearvoice import ClearVoice

    cleaner = ClearVoice(task="speech_enhancement", model_names=[MODEL])
    for pair in pairs:
        cleaned = cleaner(input_path=pair["input"], online_write=False)
        cleaner.write(cleaned, output_path=pair["output"])
    print(json.dumps({"cleaned": len(pairs)}))


if __name__ == "__main__":
    main()
