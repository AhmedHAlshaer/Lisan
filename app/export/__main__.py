"""Run the local export stage with the configured Python and model."""

import argparse
import json
from pathlib import Path

from ..voice.heard import read_heard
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
    parser.add_argument("--heard", type=Path,
                        help="the voice stage's speech recognition of each line in the dialogue stem; "
                             "tone match needs it")
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        heard = read_heard(args.heard, review) if args.heard else None
        result = export_dub(args.source, review, read_json(args.takes), args.dialect, args.job_dir,
                            separator_model=args.separator_model,
                            inputs=tuple(path for path in (args.review, args.takes, args.heard) if path),
                            speaker_model_cache=args.speaker_model_cache, heard=heard)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
