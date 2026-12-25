"""Check diarization labels against locally cached ECAPA voice embeddings."""

import logging
from pathlib import Path

MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
MODEL_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt",
               "classifier.ckpt", "label_encoder.txt")
MIN_TURN_SECONDS = 0.5
MIN_ANCHOR_SECONDS = 1.5
MOVE_MARGIN = 0.15
NOTE_MARGIN = 0.05

LOG = logging.getLogger("speaker_check")


def load_encoder(cache):
    """Use only the pinned snapshot already downloaded into the analysis cache."""
    from huggingface_hub import snapshot_download

    model = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=cache,
                                   allow_patterns=MODEL_FILES, local_files_only=True))
    for filename in MODEL_FILES:
        if not (model / filename).is_file():
            raise FileNotFoundError(f"ECAPA snapshot is missing {filename}")
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig, LocalStrategy
    import torch

    encoder = EncoderClassifier.from_hparams(
        source=str(model), savedir=None, local_strategy=LocalStrategy.NO_LINK,
        overrides={"pretrained_path": str(model)},
        fetch_config=FetchConfig(allow_network=False),
        run_opts={"device": "cpu"},
    )

    def encode(samples):
        with torch.inference_mode():
            return encoder.encode_batch(torch.from_numpy(samples)).flatten().numpy()

    return encode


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


def check_speakers(draft, waveform, cache, *, sample_rate):
    """Update the draft only after the optional check completes successfully."""
    turns = draft["turns"]
    candidates = [turn for turn in turns if eligible(turn, MIN_TURN_SECONDS)]
    if len({turn["speakerId"] for turn in candidates if eligible(turn, MIN_ANCHOR_SECONDS)}) < 2:
        return
    try:
        encode = load_encoder(cache)
        embeddings = {
            turn["id"]: encode(waveform[round(turn["start"] * sample_rate):
                                        round(turn["end"] * sample_rate)])
            for turn in candidates
        }
        checks = score_turns(turns, embeddings)
        if checks:
            moves = {check["turnId"]: check["to"] for check in checks if check["kind"] == "move"}
            updated = [dict(turn, speakerId=moves[turn["id"]]) if turn["id"] in moves else turn
                       for turn in turns]
            draft.update(turns=updated, speakerChecks=checks)
    except Exception as error:
        LOG.warning("Speaker check skipped: %s", error)
