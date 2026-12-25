"""Confirm that the English line under a cue is its own actor speaking before tone match copies it (#166).

Signal measures cannot tell a voice from an effect that also has harmonics and a moving pitch,
such as an alarm the separator left in the actor's place. So each reviewed line's separated
English audio is embedded with the analysis's ECAPA speaker model and compared, as the
analysis's speaker check does, with its speaker's reference: the centroid of their other lines.
A line far from it, or with no reference, gives no evidence that the actor is speaking.
"""

import logging

from ..speaker_check import (MIN_TURN_SECONDS, eligible, load_encoder as load_ecapa, reference, speaker_anchors,
                             unit_vectors)

# ECAPA was trained on 16 kHz speech.
ENCODER_RATE = 16_000
# SpeechBrain's verification threshold for this ECAPA model: lower cosine scores are judged different speakers.
SAME_SPEAKER_MIN_SCORE = 0.25

LOG = logging.getLogger(__name__)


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


def actor_scores(turns, line_of, encode, rate):
    """Per reviewed turn ID, the cosine between its English line's voice and its speaker's reference.

    `line_of(turn)` gives the turn's separated English audio. A turn without a reference scores None,
    and without an encoder (or if it fails) there are no scores at all.
    """
    if encode is None:
        return {}
    try:
        embeddings = {turn["id"]: encode(resample(line_of(turn), rate))
                      for turn in turns if eligible(turn, MIN_TURN_SECONDS)}
    except Exception as error:
        LOG.warning("Speaker check failed, so no line's tone is matched: %s", error)
        return {}
    vectors = unit_vectors(turns, embeddings)
    anchors = speaker_anchors(turns, vectors)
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
                "(no speaker model, or no other line of theirs to compare with)")
    if score < SAME_SPEAKER_MIN_SCORE:
        return f"the original line does not sound like this actor's other lines (voice match {score:.2f})"
    return None
