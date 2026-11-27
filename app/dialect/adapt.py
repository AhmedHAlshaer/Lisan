"""Adapt approved English dialogue and retain the source timeline for dubbing."""

import re
from copy import deepcopy
from math import ceil
from unicodedata import category, name

from .manifest import line_identity, source_identity, validate_manifest


def character_budget(turn):
    # First-pass estimate. Generated speech duration is checked later.
    return max(8, ceil((turn["end"] - turn["start"]) * 15))


def adapted_text(candidate, turn):
    if not isinstance(candidate, dict) or not isinstance(candidate.get("text"), str):
        return None, ["missing"]
    text = candidate["text"].strip()
    if not text:
        return None, ["missing"]
    issues = []
    if sum(char.isalnum() for char in text) > character_budget(turn):
        issues.append("overlong")
    unmarked = "".join(char for char in text if not category(char).startswith("M"))
    words = re.findall(r"[^\W_]+", unmarked)
    repeated_word = any(first == second == third for first, second, third in zip(words, words[1:], words[2:]))
    if repeated_word or candidate.get("uncertain") is not False or not any(
        char.isalpha() and name(char, "").startswith("ARABIC ") for char in text
    ):
        issues.append("uncertain")
    return text, issues


def adapt(review, dialect, translator, *, previous=None, retry=None):
    identity = source_identity(review, dialect)
    turns = review["turns"]
    base_lines = [line_identity(turn) for turn in turns]
    ids = [line["turnId"] for line in base_lines]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The transcript needs nonempty, unique turns.")
    if retry is not None and previous is None:
        raise ValueError("A retry needs the previous manifest.")
    if previous is not None:
        validate_manifest(previous, review, dialect)
    targets = set(ids if retry is None else retry)
    if not targets or targets.difference(ids):
        raise ValueError("Choose known turn IDs to adapt.")

    context = [
        {"id": turn["id"], "speakerId": turn["speakerId"], "text": turn["text"],
         "seconds": round(turn["end"] - turn["start"], 2), "characterBudget": character_budget(turn)}
        for turn in turns
    ]
    results = translator(dialect, context, [turn_id for turn_id in ids if turn_id in targets])
    lines = []
    for index, (identity_line, turn) in enumerate(zip(base_lines, turns)):
        if turn["id"] in targets:
            text, issues = adapted_text(results.get(turn["id"]), turn)
            lines.append({**identity_line, "text": text, "issues": issues})
        else:
            lines.append(deepcopy(previous["lines"][index]))
    return {**identity, "lines": lines}


def review_line(manifest, review, turn_id, text):
    """Record a human wording correction and keep any script warning.

    The length warning is only an estimate; confirming the line lets the voice stage
    measure the real take against the cue and retry shorter.
    """
    validate_manifest(manifest, review, manifest["dialect"])
    updated = deepcopy(manifest)
    for turn, line in zip(review["turns"], updated["lines"]):
        if line["turnId"] == turn_id:
            corrected, issues = adapted_text({"text": text, "uncertain": False}, turn)
            if corrected is None:
                raise ValueError("Enter dialogue before confirming the line.")
            line.update(text=corrected, issues=[issue for issue in issues if issue != "overlong"])
            return updated
    raise ValueError("That turn ID does not exist.")
