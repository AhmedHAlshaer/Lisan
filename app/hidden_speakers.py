"""Give a second voice that Sortformer heard, but never labelled, a speaker of its own.

Sortformer can hear a second voice in a turn below its own segment threshold, so the turn
joins the main speaker. A turn moves to a new speaker only when a channel that never got a
segment is active in it and its voice is unlike the rest of its speaker's turns.
"""

if __package__:
    from .review import add_speaker
    from .speaker_check import MIN_TURN_SECONDS, eligible, speaker_checks, unit
else:
    from review import add_speaker
    from speaker_check import MIN_TURN_SECONDS, eligible, speaker_checks, unit

# Leave-one-out cosine to the speaker's other turns; same-speaker turns measured 0.45-0.85 with CAM++.
MAX_OWN_SIMILARITY = 0.4


def splittable(turn):
    """Overlapped turns mix two voices and short ones embed unreliably."""
    return not turn.get("overlap") and eligible(turn, MIN_TURN_SECONDS)


def hidden_candidates(turns, hidden_channel):
    """Map each splittable turn to the unlabelled Sortformer channel heard in it."""
    return {turn["id"]: channel for turn in turns if splittable(turn)
            if (channel := hidden_channel(turn["start"], turn["end"])) is not None}


def own_similarity(turn, turns, vectors):
    """Cosine of a turn's voice to the centroid of all its speaker's other splittable turns, candidates included."""
    others = [vectors[other["id"]] for other in turns
              if other["id"] != turn["id"] and other["speakerId"] == turn["speakerId"]
              and other["id"] in vectors and splittable(other)]
    centroid = unit(sum(others)) if others else None
    return None if centroid is None else float(vectors[turn["id"]] @ centroid)


def hidden_splits(draft, candidates, embeddings):
    """Split each candidate turn unlike its speaker to one new speaker per hidden channel.

    Every turn is judged on the draft's speakers as they are, so call this before any check is recorded.
    """
    turns = draft["turns"]
    vectors = {key: vector for key, embedding in embeddings.items() if (vector := unit(embedding)) is not None}
    new_speakers, splits = {}, []
    for turn in turns:
        if turn["id"] not in candidates or turn["id"] not in vectors:
            continue
        score = own_similarity(turn, turns, vectors)
        if score is None or score >= MAX_OWN_SIMILARITY:
            continue
        channel = candidates[turn["id"]]
        if channel not in new_speakers:
            new_speakers[channel] = add_speaker(draft)
        splits.append({"turnId": turn["id"], "from": turn["speakerId"], "to": new_speakers[channel],
                       "ownScore": score, "kind": "split"})
    return splits


def voice_checks(draft, candidates, embeddings):
    """Both voice checks, judged on the original speakers; a turn that splits keeps only its split.

    Sortformer heard a voice in that turn that is none of its labelled speakers, so the split wins over a
    move to one of them, and the turn's single check undoes back to its original speaker.
    """
    checks = speaker_checks(draft["turns"], embeddings)
    splits = hidden_splits(draft, candidates, embeddings)
    split_turns = {split["turnId"] for split in splits}
    return [check for check in checks if check["turnId"] not in split_turns] + splits
