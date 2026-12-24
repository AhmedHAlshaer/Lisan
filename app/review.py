"""Versioned transcript reviews with an immutable original draft."""

import copy
import re
import json
import tempfile
from pathlib import Path
from uuid import uuid4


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


def timing_edit(review, index, edit, duration):
    turns = review["turns"]
    turn = turns[index]
    if "splitAt" in edit:
        point = edit["splitAt"]
        if type(point) not in (int, float) or not turn["start"] < point < turn["end"]:
            raise ReviewError("Move the playhead inside this dialogue turn before splitting.")
        if index + 1 < len(turns) and point > turns[index + 1]["start"]:
            # The new row would start after its successor and break source order.
            raise ReviewError("This turn overlaps the next turn. Retime the two turns so they "
                              "no longer overlap, then split.")
        right = {
            **turn, "id": f"turn-{uuid4().hex}", "start": point, "text": "",
            "speakerId": None, "speakerSuggested": False,
            "originalTurnId": turn.get("originalTurnId", turn["id"]),
        }
        right.pop("speakerGuessedByCleanup", None)
        turn["end"] = point
        turns.insert(index + 1, right)
        return

    start, end = edit["start"], edit["end"]
    if (type(start) not in (int, float) or type(end) not in (int, float)
            or duration is None or not 0 <= start < end <= duration):
        raise ReviewError("Enter a start and end within the clip, with the start before the end.")
    if (index > 0 and start < turns[index - 1]["end"]
            or index + 1 < len(turns) and end > turns[index + 1]["start"]):
        raise ReviewError("Adjust the timing so it does not overlap a neighboring turn.")
    turn.update(start=start, end=end)


def set_names(review, names):
    """Save the reviewer's Arabic name for each English character name; dubs use them."""
    if (not isinstance(names, dict) or len(names) > 50
            or any(not isinstance(k, str) or not re.fullmatch(r"[A-Z][a-z]+(?:-[A-Z][a-z]+)?", k)
                   or not isinstance(v, str) or not 0 < len(v.strip()) <= 30
                   or not re.fullmatch(r"[\u0621-\u064a\u064b-\u0652\u0670 ]+", v.strip())
                   for k, v in names.items())):
        raise ReviewError("Give each English name an Arabic name of up to 30 Arabic letters.")
    review["names"] = {key: value.strip() for key, value in names.items()}


def merge_speakers(review, source, target):
    speakers = review["speakers"]
    if (not isinstance(source, str) or not isinstance(target, str) or source == target
            or not {source, target} <= {speaker["id"] for speaker in speakers}):
        raise ReviewError("Choose two different speakers from the list to merge.")

    for turn in review["turns"]:
        if turn["speakerId"] == source:
            turn.update(speakerId=target, speakerSuggested=False)
            turn.pop("speakerGuessedByCleanup", None)
    review["speakers"] = [speaker for speaker in speakers if speaker["id"] != source]
    review.setdefault("retiredSpeakerIds", []).append(source)


def add_speaker(review):
    reserved_ids = set(review.get("retiredSpeakerIds", []))
    for snapshot in (review, review.get("originalDraft", {})):
        reserved_ids.update(speaker["id"] for speaker in snapshot.get("speakers", []))
        reserved_ids.update(turn["speakerId"] for turn in snapshot.get("turns", []))

    number = 1
    while f"speaker-{number}" in reserved_ids:
        number += 1
    speaker_id = f"speaker-{number}"
    review["speakers"].append({"id": speaker_id, "name": f"Speaker {number}"})
    return speaker_id


def join_next(review, index):
    turns = review["turns"]
    if index + 1 >= len(turns):
        raise ReviewError("This is the last line. Choose a line that has a line after it.")
    left, right = turns[index], turns.pop(index + 1)
    left["text"] = " ".join(part for part in (left["text"].strip(), right["text"].strip()) if part)
    if left["speakerId"] is None:
        left["speakerId"], left["speakerSuggested"] = right["speakerId"], right["speakerSuggested"]
        if right.get("speakerGuessedByCleanup"):
            left["speakerGuessedByCleanup"] = True
    left["end"] = max(left["end"], right["end"])
    left["overlap"] = left["overlap"] or right["overlap"]


def edit_turn(review, edit, duration):
    fields = set(edit) - {"turnId"}
    if (fields not in ({"text"}, {"speakerId"}, {"overlap"}, {"start", "end"}, {"splitAt"}, {"joinNext"})
            or not isinstance(edit.get("turnId"), str)):
        raise ReviewError("Choose a line and edit its text, speaker, overlap flag or timing, split it "
                          "or join it with the next line.")
    index = next((index for index, turn in enumerate(review["turns"])
                  if turn["id"] == edit["turnId"]), None)
    if index is None:
        raise ReviewError("That dialogue turn does not exist.")
    turn = review["turns"][index]
    if "text" in fields:
        text = edit["text"]
        if not isinstance(text, str) or not text.strip() or len(text.strip()) > 1000:
            raise ReviewError("Enter 1 to 1,000 characters of dialogue.")
        turn["text"] = text.strip()
    elif "speakerId" in fields:
        speaker_id = edit["speakerId"]
        if speaker_id == "new":
            speaker_id = add_speaker(review)
        elif speaker_id is not None and all(s["id"] != speaker_id for s in review["speakers"]):
            raise ReviewError("Choose a speaker from the list.")
        turn["speakerId"] = speaker_id
        turn["speakerSuggested"] = False
        turn.pop("speakerGuessedByCleanup", None)
    elif "overlap" in fields:
        overlap = edit["overlap"]
        if type(overlap) is not bool:
            raise ReviewError("Set the overlap flag to true or false.")
        turn["overlap"] = overlap
    elif "joinNext" in fields:
        if edit["joinNext"] is not True:
            raise ReviewError("Set joinNext to true to join this line with the next one.")
        join_next(review, index)
    else:
        timing_edit(review, index, edit, duration)


def apply_edit(review, edit, *, duration=None):
    if not isinstance(edit, dict):
        raise ReviewError("The review edit could not be read.")
    if set(edit) == {"approveRevision"} and type(edit["approveRevision"]) is int:
        if edit["approveRevision"] != review["revision"]:
            raise ReviewError("The review changed. Upload the same clip again before approving.", conflict=True)
        if not review["turns"] or any(turn["speakerId"] is None for turn in review["turns"]):
            raise ReviewError("Assign a speaker to every line before approving.", conflict=True)
        if any(not turn["text"].strip() for turn in review["turns"]):
            raise ReviewError("Enter dialogue for every line before approving.", conflict=True)
        review["approved"] = True
        return

    if set(edit) == {"names"}:
        set_names(review, edit["names"])
    elif set(edit) == {"mergeSpeaker", "into"}:
        merge_speakers(review, edit["mergeSpeaker"], edit["into"])
    else:
        edit_turn(review, edit, duration)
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
