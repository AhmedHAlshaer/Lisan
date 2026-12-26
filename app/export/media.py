"""Build the AVFoundation media helper that the export and speaker-gender stages share."""

import subprocess
from pathlib import Path

SWIFTC = "/usr/bin/swiftc"
MEDIA_SOURCE = Path(__file__).with_name("media.swift")
COMPILE_TIMEOUT = 90  # seconds; swiftc builds this one file in a few, so longer means broken Swift tools


def compile_media_helper(output):
    """Compile media.swift to `output` and return it; raise ValueError when Swift cannot build it."""
    try:
        subprocess.run([SWIFTC, "-parse-as-library", MEDIA_SOURCE, "-o", output],
                       check=True, capture_output=True, timeout=COMPILE_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("The media helper could not compile. Check the installed Swift tools.") from error
    return output
