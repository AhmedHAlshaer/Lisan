"""Run the local export stage with the configured Python and model."""

import argparse
import json
from pathlib import Path

from .manifest import read_json
from .render import export_dub


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("takes", type=Path)
    parser.add_argument("dialect")
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--separator-model", type=Path, required=True)
    parser.add_argument("--speaker-model-cache", type=Path,
                        help="model cache holding the analysis's ECAPA speaker model; tone match needs it")
    args = parser.parse_args()
    try:
        result = export_dub(args.source, read_json(args.review), read_json(args.takes),
                            args.dialect, args.job_dir, separator_model=args.separator_model,
                            inputs=(args.review, args.takes), speaker_model_cache=args.speaker_model_cache)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
