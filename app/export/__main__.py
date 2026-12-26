"""Run the local export stage with the configured Python and model."""

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path

from ..voice.heard import heard_lines
from .manifest import read_json
from .render import export_dub


def recognize_lines(python, review_path, review, stem):
    result = subprocess.run([python, "-B", "-m", "app.voice.heard", stem, review_path],
                            capture_output=True, check=True, timeout=600)
    return heard_lines(json.loads(result.stdout), review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("takes", type=Path)
    parser.add_argument("dialect")
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--separator-model", type=Path, required=True)
    parser.add_argument("--soundtrack", type=Path, help="the dub job's saved separation of this original")
    parser.add_argument("--speaker-model-cache", type=Path,
                        help="model cache holding the cached ECAPA speaker model; tone match needs it")
    parser.add_argument("--speech-python", type=Path, help="the local voice runtime for tone-match speech recognition")
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        recognize = partial(recognize_lines, args.speech_python, args.review, review) if args.speech_python else None
        result = export_dub(args.source, review, read_json(args.takes), args.dialect, args.job_dir,
                            separator_model=args.separator_model,
                            inputs=tuple(path for path in (args.review, args.takes, args.soundtrack, args.speech_python) if path),
                            speaker_model_cache=args.speaker_model_cache, recognize=recognize, saved_soundtrack=args.soundtrack)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
