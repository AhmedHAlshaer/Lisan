"""Versioned transcript reviews. Turn identity and timing belong to the draft."""

import copy
import json
import tempfile
from pathlib import Path


class ReviewError(ValueError):
    def __init__(self, message, *, conflict=False):
        super().__init__(message)
        self.conflict = conflict


def make_review(source_id, original, edited=None):
    current = copy.deepcopy(original if edited is None else edited)
    return {
        **current,
        "sourceId": source_id,
        "originalDraft": original,
        "approved": False,
        "revision": 0,
    }


def apply_edit(review, edit):
    if not isinstance(edit, dict):
        raise ReviewError("The review edit could not be read.")
    if set(edit) == {"approveRevision"} and type(edit["approveRevision"]) is int:
        if edit["approveRevision"] != review["revision"]:
            raise ReviewError("The review changed. Upload the same clip again before approving.", conflict=True)
        if not review["turns"] or any(turn["speakerId"] is None for turn in review["turns"]):
            raise ReviewError("Assign a speaker to every line before approving.", conflict=True)
        review["approved"] = True
        return

    fields = set(edit) - {"turnId"}
    if fields not in ({"text"}, {"speakerId"}) or not isinstance(edit.get("turnId"), str):
        raise ReviewError("Choose a line and edit its text or speaker.")
    turn = next((turn for turn in review["turns"] if turn["id"] == edit["turnId"]), None)
    if turn is None:
        raise ReviewError("That dialogue turn does not exist.")
    if "text" in fields:
        text = edit["text"]
        if not isinstance(text, str) or not text.strip() or len(text.strip()) > 1000:
            raise ReviewError("Enter 1 to 1,000 characters of dialogue.")
        turn["text"] = text.strip()
    else:
        speaker_id = edit["speakerId"]
        if speaker_id == "new":
            number = len(review["speakers"]) + 1
            speaker_id = f"speaker-{number}"
            review["speakers"].append({"id": speaker_id, "name": f"Speaker {number}"})
        elif speaker_id is not None and all(s["id"] != speaker_id for s in review["speakers"]):
            raise ReviewError("Choose a speaker from the list.")
        turn["speakerId"] = speaker_id
        turn["speakerSuggested"] = False
    review["approved"] = False
    review["revision"] += 1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_edit(data):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate edit field")
        return fields

    return json.loads(data, object_pairs_hook=unique_fields)


def save_review(path, review):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "review.json"
        temporary.touch(mode=0o600)
        temporary.write_text(json.dumps(review, ensure_ascii=True), encoding="utf-8")
        temporary.replace(path)
