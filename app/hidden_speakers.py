"""Give a second voice that Sortformer heard, but never labelled, a speaker of its own.

Sortformer can hear a second voice in a turn below its own segment threshold, so the turn
joins the main speaker. A turn moves to a new speaker only when a channel that never got a
segment is active in it and its voice is unlike the rest of its speaker's turns.
"""

if __package__:
    from .review import add_speaker
    from .speaker_check import MIN_TURN_SECONDS, eligible, record_checks, unit
else:
    from review import add_speaker
    from speaker_check import MIN_TURN_SECONDS, eligible, record_checks, unit

# Cosine to the centroid of the speaker's other turns; same-speaker turns measured 0.45-0.85 with CAM++.
MAX_OWN_SIMILARITY = 0.4


def splittable(turn):
    """Overlapped turns mix two voices and short ones embed unreliably."""
    return not turn.get("overlap") and eligible(turn, MIN_TURN_SECONDS)


def hidden_candidates(turns, hidden_channel):
    """Map each splittable turn to the unlabelled Sortformer channel heard in it."""
    return {turn["id"]: channel for turn in turns if splittable(turn)
            if (channel := hidden_channel(turn["start"], turn["end"])) is not None}


def own_similarity(turn, turns, candidates, vectors):
    """Cosine of a turn's voice to its speaker's other turns that no hidden channel touches."""
    others = [vectors[other["id"]] for other in turns
              if other["speakerId"] == turn["speakerId"] and other["id"] in vectors
              and other["id"] not in candidates and splittable(other)]
    centroid = unit(sum(others)) if others else None
    return None if centroid is None else float(vectors[turn["id"]] @ centroid)


def split_hidden_speakers(draft, candidates, embeddings):
    """Move each candidate turn unlike its speaker to one new speaker per hidden channel."""
    turns = draft["turns"]
    vectors = {key: vector for key, embedding in embeddings.items() if (vector := unit(embedding)) is not None}
    new_speakers, checks = {}, []
    for turn in turns:
        if turn["id"] not in candidates or turn["id"] not in vectors:
            continue
        score = own_similarity(turn, turns, candidates, vectors)
        if score is None or score >= MAX_OWN_SIMILARITY:
            continue
        channel = candidates[turn["id"]]
        if channel not in new_speakers:
            new_speakers[channel] = add_speaker(draft)
        checks.append({"turnId": turn["id"], "from": turn["speakerId"], "to": new_speakers[channel],
                       "ownScore": score, "kind": "split"})
    record_checks(draft, checks)
