"""Report a finished dub's line timing against the English: python3 -m app.timing <dub folder>."""

import argparse
import wave
from pathlib import Path

from .report import REPORT_NAME, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path, help="the dub job folder (holds review.json and voice.json)")
    parser.add_argument("--output", type=Path, help=f"JSON report path (default: <job_dir>/{REPORT_NAME})")
    args = parser.parse_args()
    try:
        print(write_report(args.job_dir, args.output))
    except (OSError, ValueError, wave.Error, EOFError) as error:
        parser.exit(1, f"Could not measure {args.job_dir}: {error}\n")


if __name__ == "__main__":
    main()
