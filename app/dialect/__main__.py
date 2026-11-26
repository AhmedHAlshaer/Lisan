"""Run local dialect adaptation and write an adapted-line manifest."""

import argparse
import json
from functools import partial
from pathlib import Path

from .adapt import adapt, review_line
from .local import DEFAULT_MODEL, MODELS, translate
from .manifest import DIALECTS, read_manifest, write_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("dialect", choices=DIALECTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL, help="local model (default: %(default)s)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--retry", nargs="+", metavar="TURN_ID")
    action.add_argument("--edit", nargs=2, metavar=("TURN_ID", "ARABIC_TEXT"))
    args = parser.parse_args()
    try:
        review = json.loads(args.review.read_text(encoding="utf-8"))
        previous = read_manifest(args.output, review, args.dialect) if args.retry or args.edit else None
        if args.edit:
            manifest = review_line(previous, review, *args.edit)
        else:
            manifest = adapt(review, args.dialect, partial(translate, model=args.model),
                             previous=previous, retry=args.retry)
        write_manifest(args.output, manifest, review, args.dialect)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    flagged = sum(bool(line["issues"]) for line in manifest["lines"])
    print(f"{len(manifest['lines'])} lines saved. {flagged} need review.")


if __name__ == "__main__":
    main()
