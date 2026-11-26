"""Read and write the v1 voice handoff described in docs/contracts/dub-v1.md."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.dialect.manifest import source_identity, validate_manifest as validate_adapted


def read_json(path):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("A JSON field is repeated.")
        return fields

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def job_path(job_dir, value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("A job path must be a nonempty relative path.")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("A job path must stay inside the job directory.")
    root = Path(job_dir).resolve()
    path = root / relative
    if not path.resolve().is_relative_to(root) or path.resolve() == root:
        raise ValueError("A job path must stay inside the job directory.")
    return path


def confirmed_lines(adapted, review, dialect):
    lines = validate_adapted(adapted, review, dialect)["lines"]
    if len({line["turnId"] for line in lines}) != len(lines):
        raise ValueError("Turn IDs must be unique.")
    return {line["turnId"]: line for line in lines if not line["issues"]}


def overlaps_other_speech(turns, speaker, start, end):
    return any(start < turn["end"] and end > turn["start"]
               and (turn["speakerId"] != speaker or turn["overlap"]) for turn in turns)


def validate_references(references, review, job_dir):
    if not isinstance(references, list):
        raise ValueError("Expected an array of speaker references.")
    speakers = {turn["speakerId"] for turn in review["turns"]}
    end_of_dialogue = max(turn["end"] for turn in review["turns"])
    paths = {}
    used = set()
    for row in references:
        if not isinstance(row, dict) or set(row) != {"speakerId", "start", "end", "audioPath"}:
            raise ValueError("A reference needs a speaker, source window and audio path.")
        speaker, start, end = row["speakerId"], row["start"], row["end"]
        if not isinstance(speaker, str) or speaker not in speakers or speaker in paths:
            raise ValueError("Each reference must name a different reviewed speaker.")
        if (not all(type(n) in (int, float) and math.isfinite(n) for n in (start, end))
                or not 0 <= start < end <= end_of_dialogue):
            raise ValueError("A reference needs a finite source window within reviewed dialogue.")
        matching = any(turn["speakerId"] == speaker and not turn["overlap"]
                       and turn["start"] <= start < end <= turn["end"] for turn in review["turns"])
        if not matching or overlaps_other_speech(review["turns"], speaker, start, end):
            raise ValueError("A reference window must come from a clean turn of its reviewed speaker.")
        path = job_path(job_dir, row["audioPath"])
        if path.resolve() in used:
            raise ValueError("Speaker references must use distinct audio files.")
        used.add(path.resolve())
        paths[speaker] = path
    return paths


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def validate_manifest(manifest, review, dialect, adapted, job_dir):
    identity = source_identity(review, dialect)
    if (not isinstance(manifest, dict) or set(manifest) != {*identity, "takes", "failures"}
            or any(type(manifest[key]) is not type(value) or manifest[key] != value
                   for key, value in identity.items())):
        raise ValueError("Voice results belong to a different source, revision, or dialect.")
    lines = confirmed_lines(adapted, review, dialect)
    seen = set()
    used = set()
    for group, fields in (
        ("takes", {"start", "end", "audioPath", "duration", "provider", "checks"}),
        ("failures", {"attempts", "reason"}),
    ):
        rows = manifest[group]
        if not isinstance(rows, list):
            raise ValueError("Expected arrays of takes and failures.")
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"turnId", "speakerId", *fields}:
                raise ValueError("A voice result has invalid fields.")
            turn = row["turnId"]
            if not isinstance(turn, str) or turn not in lines or turn in seen:
                raise ValueError("Each confirmed turn needs one voice result.")
            seen.add(turn)
            line = lines[turn]
            if row["speakerId"] != line["speakerId"]:
                raise ValueError("A voice result changed its speaker.")
            if group == "failures":
                if type(row["attempts"]) is not int or row["attempts"] < 0 or not nonempty(row["reason"]):
                    raise ValueError("A failed turn needs an attempt count and actionable reason.")
                continue
            if any(type(row[key]) not in (int, float) or row[key] != line[key] for key in ("start", "end")):
                raise ValueError("An accepted take changed its cue window.")
            duration, checks = row["duration"], row["checks"]
            if (type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
                    or not nonempty(row["provider"]) or not isinstance(checks, list) or not checks
                    or any(not nonempty(check) for check in checks) or len(set(checks)) != len(checks)):
                raise ValueError("An accepted take needs a duration, provider and passed checks.")
            path = job_path(job_dir, row["audioPath"]).resolve()
            if path in used:
                raise ValueError("Accepted takes must have distinct audio paths.")
            used.add(path)
    if seen != lines.keys():
        raise ValueError("A confirmed turn is missing its voice result.")
    return manifest


def read_manifest(path, review, dialect, adapted, job_dir):
    return validate_manifest(read_json(path), review, dialect, adapted, job_dir)


def write_manifest(path, manifest, review, dialect, adapted, job_dir):
    validate_manifest(manifest, review, dialect, adapted, job_dir)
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
