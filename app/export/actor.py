"""Confirm that the English line under a cue is its own actor speaking before tone match copies it (#166).

Signal measures cannot tell a voice from an effect that also has harmonics and a moving pitch,
such as an alarm the separator left in the actor's place, and a speaker model cannot either
when the same effect is left under two of the actor's lines: it embeds identically in both.
So two independent checks must agree. First, the voice stage's speech recognizer must have
heard the line's English words in the dialogue stem under its cue (app/voice/heard.py); an
effect yields none of them. Second, among the lines that pass, each line's separated English
audio is embedded with a local ECAPA speaker model and compared, with its speaker's reference: the centroid of their other heard lines.
"""

import logging
from pathlib import Path

from ..speaker_check import (MIN_TURN_SECONDS, eligible, reference, speaker_anchors,
                             unit_vectors)

# ECAPA was trained on 16 kHz speech.
ENCODER_RATE = 16_000
# SpeechBrain's verification threshold for this ECAPA model: lower cosine scores are judged different speakers.
SAME_SPEAKER_MIN_SCORE = 0.25
# Half the line's words: a recognizer drops some under music or a raised voice, but hears none in an effect.
MIN_HEARD_SHARE = 0.5
# One word can be a recognizer's guess on noise (Whisper's "you"); two of the line's own words rarely are.
MIN_HEARD_WORDS = 2

LOG = logging.getLogger(__name__)


MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
MODEL_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt",
               "classifier.ckpt", "label_encoder.txt")


def load_ecapa(cache):
    """Use only the pinned snapshot already downloaded into the local model cache."""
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


def load_encoder(cache):
    """The ECAPA encoder from the analysis model cache, or None when it is not configured or installed here."""
    if cache is None:
        return None
    try:
        return load_ecapa(cache)
    except Exception as error:
        LOG.warning("Speaker model unavailable, so no line's tone is matched: %s", error)
        return None


def resample(samples, rate):
    """Mono float32 `samples` at ENCODER_RATE, band-limited to its Nyquist frequency."""
    import numpy as np

    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    count = round(len(mono) * ENCODER_RATE / rate)
    spectrum = np.fft.rfft(mono.astype(np.float64))[:count // 2 + 1]
    return (np.fft.irfft(spectrum, count) * count / max(len(mono), 1)).astype(np.float32)


def unheard_reason(evidence):
    """Why the recognizer's `evidence` ({"words", "heard"} or None) does not show the line spoken, or None."""
    if evidence is None:
        return ("speech recognition gave no evidence that the original line is spoken under the cue "
                "(no separated dialogue, or the recognizer could not run)")
    if evidence["heard"] < max(MIN_HEARD_WORDS, MIN_HEARD_SHARE * evidence["words"]):
        return (f"speech recognition heard {evidence['heard']} of the line's {evidence['words']} words "
                "in the separated dialogue, so it may be an effect rather than the actor")
    return None


def heard_turns(turns, heard):
    """The turns whose line the recognizer heard: the only ones checked, or used as a reference."""
    return [turn for turn in turns if unheard_reason(heard.get(turn["id"])) is None]


def actor_scores(turns, line_of, encode, rate, heard):
    """Per reviewed turn ID, the cosine between its English line's voice and its speaker's reference.

    `line_of(turn)` gives the turn's separated English audio and `heard` the recognizer's evidence by
    turn ID. A turn not heard, or without a heard reference, scores None, and without an encoder
    (or if it fails) there are no scores at all.
    """
    if encode is None:
        return {}
    spoken = heard_turns(turns, heard)
    try:
        embeddings = {turn["id"]: encode(resample(line_of(turn), rate))
                      for turn in spoken if eligible(turn, MIN_TURN_SECONDS)}
    except Exception as error:
        LOG.warning("Speaker check failed, so no line's tone is matched: %s", error)
        return {}
    vectors = unit_vectors(spoken, embeddings)
    anchors = speaker_anchors(spoken, vectors)
    scores = {}
    for turn in turns:
        centroid = reference(anchors.get(turn["speakerId"], []), turn["id"])
        vector = vectors.get(turn["id"])
        scores[turn["id"]] = None if vector is None or centroid is None else float(vector @ centroid)
    return scores


def unconfirmed_reason(score):
    """Why the line is not confirmed as its actor's voice, or None when it is."""
    if score is None:
        return ("the original actor's voice could not be confirmed "
                "(no speaker model, or no other heard line of theirs to compare with)")
    if score < SAME_SPEAKER_MIN_SCORE:
        return f"the original line does not sound like this actor's other lines (voice match {score:.2f})"
    return None


def missing_evidence(evidence, score):
    """Why the line is not confirmed as its actor speaking, given both checks, or None when it is."""
    return unheard_reason(evidence) or unconfirmed_reason(score)
