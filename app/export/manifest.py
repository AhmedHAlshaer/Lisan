"""Validate the v1 voice handoff and the browser-facing export manifest."""

import json
import math
from pathlib import Path

# Largest overrun of the clip's end that is trimmed instead of refused (AAC decode slack).
CUE_END_TOLERANCE = 0.1
# Timing drift a native mux may add to the finished MP4.
DURATION_TOLERANCE = 0.002
# A finished MP4 may end this much before the last reviewed cue.
FINISHED_END_TOLERANCE = CUE_END_TOLERANCE + DURATION_TOLERANCE

from ..dialect.manifest import line_identity, source_identity


def read_json(path):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("A manifest field is repeated.")
        return fields

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def job_file(job_dir, relative):
    if not isinstance(relative, str) or not relative or "\0" in relative:
        raise ValueError("Expected a relative file path in the dub job.")
    root = Path(job_dir).resolve()
    path = root / relative
    try:
        if (Path(relative).is_absolute() or ".." in Path(relative).parts
                or not path.resolve().is_relative_to(root) or not path.is_file()):
            raise ValueError("Expected an existing file within the dub job.")
    except (OSError, RuntimeError) as error:
        raise ValueError("The dub job file could not be accessed.") from error
    return path


def _matches(value, expected):
    return (isinstance(value, dict)
            and all(type(value.get(key)) is type(field) and value[key] == field
                    for key, field in expected.items()))


def _positive_seconds(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _cues(review):
    turns = review.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("The approved transcript needs at least one dialogue turn.")
    try:
        cues = [line_identity(turn) for turn in turns]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("The approved transcript has invalid dialogue timing or identity.") from error
    if len({cue["turnId"] for cue in cues}) != len(cues):
        raise ValueError("The approved transcript repeats a dialogue turn.")
    if cues != sorted(cues, key=lambda cue: cue["start"]):
        raise ValueError("The approved transcript must list turns in source order.")
    previous_end = 0
    for cue in cues:
        if cue["start"] < previous_end:
            raise ValueError(f"The line at {cue['start']:.2f} s starts before the line before it ends. "
                             "Retime it in review before exporting.")
        previous_end = cue["end"]
    return cues


def validate_takes(manifest, review, dialect, job_dir):
    identity = source_identity(review, dialect)
    if (not _matches(manifest, identity) or set(manifest) != {*identity, "takes", "failures"}
            or any(not isinstance(manifest[key], list) for key in ("takes", "failures"))):
        raise ValueError("The accepted-take manifest must match the approved source, revision, and dialect.")

    cues = {cue["turnId"]: cue for cue in _cues(review)}
    takes, failures = {}, {}
    for collection, records in (("takes", takes), ("failures", failures)):
        for row in manifest[collection]:
            turn_id = row.get("turnId") if isinstance(row, dict) else None
            if not isinstance(turn_id, str) or turn_id not in cues:
                raise ValueError("The voice job returned a result for an unknown dialogue turn.")
            if turn_id in takes or turn_id in failures:
                raise ValueError(f"The voice job returned multiple results for {turn_id}.")
            cue = cues[turn_id]
            if row.get("speakerId") != cue["speakerId"]:
                raise ValueError(f"The voice job changed the speaker for {turn_id}.")
            records[turn_id] = row
            if collection == "failures":
                if (set(row) != {"turnId", "speakerId", "attempts", "reason"}
                        or type(row["attempts"]) is not int or row["attempts"] < 0
                        or not isinstance(row["reason"], str) or not row["reason"].strip()):
                    raise ValueError(f"The voice failure for {turn_id} is invalid.")
                continue
            if (set(row) != {"turnId", "speakerId", "start", "end", "duration", "audioPath", "provider", "checks"}
                    or any(type(row[k]) not in (int, float) or row[k] != cue[k] for k in ("start", "end"))
                    or not _positive_seconds(row["duration"])
                    or not isinstance(row["provider"], str) or not row["provider"].strip()
                    or not isinstance(row["checks"], list)
                    or any(not isinstance(check, str) or not check.strip() for check in row["checks"])):
                raise ValueError(f"The accepted take for {turn_id} has invalid timing or screening metadata.")

    # A line with a recorded voice failure keeps its original audio in the mix.
    # With no take at all there is nothing to dub, so every line counts as missing.
    missing = cues.keys() - takes.keys() - (failures.keys() if takes else set())
    if missing:
        details = ", ".join(f"{key} ({failures[key]['reason']})" if key in failures else key
                            for key in cues if key in missing)
        raise ValueError(f"Missing accepted takes for {details}. Retry voice generation for those lines.")
    for turn_id, row in takes.items():
        try:
            job_file(job_dir, row["audioPath"])
        except ValueError as error:
            raise ValueError(f"Audio for {turn_id} is unavailable in this dub job. Retry voice generation.") from error
    return [takes[turn_id] for turn_id in cues if turn_id in takes]


def validate_manifest(manifest, review, dialect, job_dir):
    identity = source_identity(review, dialect)
    if (not _matches(manifest, identity) or set(manifest) != {*identity, "videoPath", "duration"}
            or not _positive_seconds(manifest["duration"])
            or manifest["duration"] + FINISHED_END_TOLERANCE < _cues(review)[-1]["end"]):
        raise ValueError("The export manifest must match the approved timeline, revision, and dialect.")
    if job_file(job_dir, manifest["videoPath"]).suffix.lower() != ".mp4":
        raise ValueError("The finished dub must be an MP4.")
    return manifest


def read_manifest(path, review, dialect, job_dir):
    return validate_manifest(read_json(path), review, dialect, job_dir)
