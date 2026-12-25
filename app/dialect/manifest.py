"""Read and write the adapted-line manifest from docs/contracts/dub-v1.md."""

import json
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


DIALECTS = ("palestinian", "egyptian", "saudi")
ISSUES = {"missing", "missing_name", "overlong", "uncertain"}
OLD_WORDING = "oldWording"  # optional: the longer wording a line replaced to fit its time


def source_identity(review, dialect):
    if dialect not in DIALECTS:
        raise ValueError("Choose Palestinian, Egyptian, or Saudi Arabic.")
    if (not isinstance(review, dict) or type(review.get("version")) is not int
            or review["version"] != 1 or review.get("approved") is not True
            or not isinstance(review.get("sourceId"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", review["sourceId"])
            or type(review.get("revision")) is not int or review["revision"] < 0):
        raise ValueError("An approved v1 transcript is required.")
    return {
        "version": 1, "sourceId": review["sourceId"],
        "reviewRevision": review["revision"], "dialect": dialect,
    }


def line_identity(turn):
    start, end = turn["start"], turn["end"]
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (start, end)):
        raise ValueError("Dialogue times must be finite numbers.")
    if (not 0 <= start < end or type(turn["overlap"]) is not bool
            or any(not isinstance(turn[key], str) or not turn[key] for key in ("id", "speakerId"))):
        raise ValueError("Each turn needs valid timing, identity, a speaker and an overlap flag.")
    return {
        "turnId": turn["id"], "speakerId": turn["speakerId"],
        "start": start, "end": end, "overlap": turn["overlap"],
    }


def validate_manifest(manifest, review, dialect):
    identity = source_identity(review, dialect)
    if (not isinstance(manifest, dict) or set(manifest) != {*identity, "lines"}
            or any(type(manifest[key]) is not type(value) or manifest[key] != value
                   for key, value in identity.items())):
        raise ValueError("The manifest belongs to a different source, revision, or dialect.")
    lines = manifest["lines"]
    turns = review["turns"]
    if not isinstance(lines, list) or len(lines) != len(turns) or not turns:
        raise ValueError("Expected one adapted line per reviewed turn.")
    for turn, line in zip(turns, lines):
        expected = line_identity(turn)
        fields = {*expected, "text", "issues"}
        if (not isinstance(line, dict) or set(line) not in (fields, fields | {OLD_WORDING})
                or any(line[key] != value or isinstance(line[key], bool) != isinstance(value, bool)
                       for key, value in expected.items())):
            raise ValueError("An adapted line changed its turn identity or timing.")
        text, issues = line["text"], line["issues"]
        if (not isinstance(issues, list)
                or any(not isinstance(issue, str) or issue not in ISSUES for issue in issues)
                or len(set(issues)) != len(issues)
                or (text is None and issues != ["missing"])
                or (text is not None and (not isinstance(text, str) or not text.strip() or "missing" in issues))
                or (OLD_WORDING in line
                    and not (isinstance(line[OLD_WORDING], str) and line[OLD_WORDING].strip()))):
            raise ValueError("An adapted line has invalid dialogue or issue flags.")
    return manifest


def read_manifest(path, review, dialect):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("An adapted manifest field is repeated.")
        return fields

    raw = Path(path).read_text(encoding="utf-8")
    return validate_manifest(json.loads(raw, object_pairs_hook=unique_fields), review, dialect)


def write_manifest(path, manifest, review, dialect):
    validate_manifest(manifest, review, dialect)
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
