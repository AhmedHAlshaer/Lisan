"""Check diarization labels against voice embeddings of each turn."""

import logging

# Shorter turns give unreliable voice embeddings.
MIN_TURN_SECONDS = 0.5
# A speaker's centroid is built only from turns this long.
MIN_ANCHOR_SECONDS = 1.5
# How much closer a turn must be to another speaker to be moved, or noted. Measured with
# ECAPA and kept for CAM++ until the clip set is re-measured on the Mac (#169).
MOVE_MARGIN = 0.15
NOTE_MARGIN = 0.05
# Checks of these kinds give the turn a different speaker; the review can undo them.
MOVING_KINDS = ("move", "split")
# A missing package, model file or Seed-VC checkout, or a model that cannot run on this audio.
EMBEDDER_ERRORS = (ImportError, OSError, RuntimeError, ValueError)

LOG = logging.getLogger("speaker_check")


def unit(vector):
    import numpy as np

    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 and np.isfinite(norm) else None


def eligible(turn, seconds):
    return turn["speakerId"] is not None and turn["end"] >= turn["start"] + seconds


def unit_vectors(turns, embeddings):
    """By turn ID, the unit embedding of each turn long enough to check."""
    return {turn["id"]: vector for turn in turns
            if eligible(turn, MIN_TURN_SECONDS) and turn["id"] in embeddings
            and (vector := unit(embeddings[turn["id"]])) is not None}


def reference(entries, excluded):
    """The unit centroid of a speaker's anchor vectors other than turn `excluded`'s, or None without any."""
    remaining = [anchor for key, anchor in entries if key != excluded]
    return unit(sum(remaining)) if remaining else None


def speaker_anchors(turns, vectors):
    """Per speaker, the (turn ID, unit vector) of their turns long enough to stand for their voice."""
    anchors = {}
    for turn in turns:
        if turn["id"] in vectors and eligible(turn, MIN_ANCHOR_SECONDS):
            anchors.setdefault(turn["speakerId"], []).append((turn["id"], vectors[turn["id"]]))
    return anchors


def best_match(turn, vector, anchors):
    own = turn["speakerId"]
    scores = {}
    for speaker, entries in anchors.items():
        if (centroid := reference(entries, turn["id"])) is not None:
            scores[speaker] = float(vector @ centroid)
    if own not in scores:
        return None
    own_score = scores.pop(own)
    if not scores:
        return None
    other = max(scores, key=scores.get)
    margin = scores[other] - own_score
    if margin < NOTE_MARGIN:
        return None
    return {"turnId": turn["id"], "from": own, "to": other,
            "ownScore": own_score, "otherScore": scores[other],
            "kind": "move" if margin >= MOVE_MARGIN else "note"}


def score_turns(turns, embeddings):
    """Evaluate every candidate against the same original speaker assignments."""
    vectors = unit_vectors(turns, embeddings)
    anchors = speaker_anchors(turns, vectors)
    return [match for turn in turns if turn["id"] in vectors
            if (match := best_match(turn, vectors[turn["id"]], anchors)) is not None]


def needs_check(turns):
    """Turns can only be compared across speakers when two speakers have anchor turns."""
    return len({turn["speakerId"] for turn in turns if eligible(turn, MIN_ANCHOR_SECONDS)}) >= 2


def skipped(reason, error):
    """Log why the voice checks did not run, in the line the server passes on, and return None."""
    LOG.warning("Speaker check skipped: %s: %s", reason, error)
    return None


def embed_turns(turns, waveform, load_embedder, *, sample_rate):
    """Embed every turn long enough to check, or log why the check is skipped and return None."""
    try:
        embed = load_embedder()
    except EMBEDDER_ERRORS as error:
        return skipped("the voice model could not load", error)
    try:
        return {turn["id"]: embed(waveform[round(turn["start"] * sample_rate):round(turn["end"] * sample_rate)])
                for turn in turns if eligible(turn, MIN_TURN_SECONDS)}
    except EMBEDDER_ERRORS as error:
        return skipped("the voice model could not embed this audio", error)


def record_checks(draft, checks):
    """Give each moved turn its new speaker and keep every check for the review to show and undo."""
    if not checks:
        return
    moves = {check["turnId"]: check["to"] for check in checks if check["kind"] in MOVING_KINDS}
    draft["turns"] = [dict(turn, speakerId=moves[turn["id"]]) if turn["id"] in moves else turn
                      for turn in draft["turns"]]
    draft.setdefault("speakerChecks", []).extend(checks)


def speaker_checks(turns, embeddings):
    """Move a turn whose voice clearly matches another speaker; note a closer call."""
    return score_turns(turns, embeddings) if needs_check(turns) else []
