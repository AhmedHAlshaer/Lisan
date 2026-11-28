"""Generate screened Arabic takes with the installed local voice runtime."""

import argparse
import wave
from pathlib import Path

from app.dialect.manifest import DIALECTS, read_manifest as read_adapted

from .generate import generate_takes
from .local import CACHE, local_models
from .manifest import confirmed_lines, job_path, read_json, validate_references, write_manifest
from .references import extract_reference_sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("dialect", choices=DIALECTS)
    parser.add_argument("adapted", type=Path)
    references = parser.add_mutually_exclusive_group(required=True)
    references.add_argument("--references", type=Path, help="JSON array of v1 speaker references")
    references.add_argument("--source-wav", type=Path, help="Extract references from this source PCM16 WAV")
    parser.add_argument("--provider", choices=("chatterbox", "omnivoice"), default="chatterbox")
    parser.add_argument("--output", default="voice.json", help="manifest path relative to the job directory")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        adapted = read_adapted(args.adapted, review, args.dialect)
        output = job_path(args.job_dir, args.output)
        confirmed_lines(adapted, review, args.dialect)
        if args.references:
            references, alternates = read_json(args.references), []
        else:
            references, alternates = extract_reference_sets(args.job_dir, args.source_wav, review, count=2)
        paths = validate_references(references, review, args.job_dir)
        alternate_paths = validate_references(alternates, review, args.job_dir)
        inputs = [args.review, args.adapted, args.references, args.source_wav,
                  *paths.values(), *alternate_paths.values()]
        if any(output.resolve() == path.resolve() for path in inputs if path is not None):
            raise ValueError("Choose an output path separate from the voice inputs.")
        try:
            provider, transcribe = local_models(args.cache, args.checkpoint, args.provider)
        except (ImportError, OSError, RuntimeError, ValueError):
            parser.exit(1, "Could not load local Lahgtna and the speech recognizer (Cohere Transcribe Arabic or Whisper). Check the voice runtime and model cache.\n")
        manifest = generate_takes(args.job_dir, review, args.dialect, adapted, references, provider,
                                  transcribe, alternate_references=alternates)
        write_manifest(output, manifest, review, args.dialect, adapted, args.job_dir)
    except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{len(manifest['takes'])} accepted, {len(manifest['failures'])} need attention.")


if __name__ == "__main__":
    main()
