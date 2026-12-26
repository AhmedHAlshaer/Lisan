"""Decide each speaker's gender from a local multimodal model hearing and seeing their lines.

Every heard line gives two votes: its audio from the dialogue stem, and the video frame at its middle.
Each speaker gets one decision by majority; too few or too close votes leave them undecided.
"""

import base64
import io
import logging
import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from app.audio.pcm16 import RATE, SAMPLE_BYTES, read_pcm16_at_rates, write_pcm16
from app.dialect.local import request_ollama
from app.export.media import compile_media_helper
from app.export.render import RATE as FULL_BAND_RATE
from app.gender_labels import GENDERS

GENDER_MODEL = "gemma4:12b-it-qat"
MIN_LINE_SECONDS = 0.6  # a shorter clip gives the model too little voice to judge
MIN_VOTES = 2  # one vote is not a decision
MIN_SHARE = 0.6  # the winning gender's share of the male and female votes
FRAME_SIZE = 768  # the longest side of each frame in pixels: enough to see who speaks, small enough to send
FRAMES_TIMEOUT = 300  # seconds for the media helper to grab every frame of a clip
ANSWER_TOKENS = 8  # room for a one-word answer
KEEP_ALIVE = "2m"  # keep the model loaded between the questions of one clip
SEED = 1  # the same clip gets the same answers on every run
FINISHED = "stop"  # Ollama's only done_reason for an answer that ended on its own; any other may be cut short
ROUNDING_SAMPLES = 1  # the stem's length and the line's end each round to whole samples
# Whole one-word replies that vote, so "woman" never reads as "man" nor "female" as "male".
ANSWER_GENDERS = {"man": "male", "male": "male", "woman": "female", "female": "female"}
VOICE_SYSTEM = "You judge voices. Answer with exactly one word: man, woman, child, or unclear."
VOICE_QUESTION = "Is this speaker a man, a woman, or a child?"
FRAME_SYSTEM = "You look at film frames. Answer with exactly one word: male, female, or unclear."
FRAME_QUESTION = ('At this moment a character says: "{text}". Is the character who is speaking male or female? '
                  "If you cannot tell who is speaking, answer unclear.")


def answer_gender(answer):
    """The gender of a one-word answer, or None for child, unclear and any longer or hedged reply."""
    words = re.findall(r"[a-z]+", answer.lower())
    return ANSWER_GENDERS.get(words[0]) if len(words) == 1 else None


def decide(votes):
    """The winning gender when there are enough votes and it has a clear share, else None."""
    total = sum(votes[gender] for gender in GENDERS)
    if total < MIN_VOTES:
        return None
    winner = max(GENDERS, key=lambda gender: votes[gender])
    return winner if votes[winner] / total >= MIN_SHARE else None


def heard(turn):
    """Lines spoken alone and long enough to judge; whole milliseconds, so a line of exactly the minimum counts."""
    seconds = round((turn["end"] - turn["start"]) * 1000)
    return not turn.get("overlap") and seconds >= round(MIN_LINE_SECONDS * 1000)


def read_pcm(path):
    """Read a complete dialogue stem and return its PCM16 samples at the model's 16 kHz rate."""
    try:
        samples, rate = read_pcm16_at_rates(path, (RATE, FULL_BAND_RATE))
    except ValueError as error:
        raise ValueError(f"The gender model cannot hear the dialogue stem: {error}") from error
    if rate == RATE:
        return samples

    try:
        import numpy as np
        from scipy.signal import resample_poly
    except ImportError as error:
        raise ValueError("Install NumPy and SciPy in the server runtime to resample 48 kHz dialogue.") from error

    full_band = np.frombuffer(samples, dtype="<i2").astype(np.float32)
    resampled = resample_poly(full_band, 1, FULL_BAND_RATE // RATE)
    return np.clip(np.rint(resampled), -32768, 32767).astype("<i2").tobytes()


def line_clip(pcm, turn):
    """The line's samples as a WAV file; raise ValueError when the audio does not cover the whole line."""
    start, end = (round(turn[key] * RATE) for key in ("start", "end"))
    samples = pcm[start * SAMPLE_BYTES:end * SAMPLE_BYTES]
    if len(samples) // SAMPLE_BYTES < end - start - ROUNDING_SAMPLES:
        raise ValueError(f"The dialogue stem does not cover the line from {turn['start']} s to {turn['end']} s.")
    clip = io.BytesIO()
    write_pcm16(clip, samples)
    return clip.getvalue()


def middle(turn):
    return (turn["start"] + turn["end"]) / 2


def run_frames(helper, original, times, work):
    """One JPEG per time, in order, from the media helper."""
    try:
        subprocess.run([helper, "frames", original, str(FRAME_SIZE), work, *(f"{t:.3f}" for t in times)],
                       capture_output=True, check=True, timeout=FRAMES_TIMEOUT)
    except subprocess.SubprocessError as error:
        raise ValueError("The media helper could not grab the video frames.") from error
    return [(Path(work) / f"{index}.jpg").read_bytes() for index in range(len(times))]


def grab_frames(original, times, work):
    return run_frames(compile_media_helper(Path(work) / "media"), original, times, work)


def ask(system, question, attachment):
    """The model's answer to one question about one clip or frame."""
    answer = request_ollama("chat", {
        "model": GENDER_MODEL, "stream": False, "think": False, "keep_alive": KEEP_ALIVE,
        "options": {"temperature": 0, "seed": SEED, "num_predict": ANSWER_TOKENS},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": question, "images": [base64.b64encode(attachment).decode()]}],
    })
    if not isinstance(answer, dict) or answer.get("done_reason") != FINISHED:
        raise ValueError("The gender model did not finish its answer.")
    try:
        content = answer["message"]["content"]
    except (TypeError, KeyError) as error:
        raise ValueError("The gender model returned no answer.") from error
    if not isinstance(content, str):
        raise ValueError("The gender model returned no answer.")
    return content


def line_votes(turn, clip, frame):
    """The voice vote and the frame vote of one line; child and unclear answers do not vote."""
    answers = (ask(VOICE_SYSTEM, VOICE_QUESTION, clip),
               ask(FRAME_SYSTEM, FRAME_QUESTION.format(text=turn["text"]), frame))
    return [gender for gender in map(answer_gender, answers) if gender is not None]


def decide_genders(stem, original, turns):
    """Return {speakerId: gender} for the speakers the model decided; raise ValueError or OSError on any failure."""
    pcm = read_pcm(stem)
    lines = [turn for turn in turns if heard(turn)]
    with TemporaryDirectory(prefix="speaker-frames-") as work:
        frames = grab_frames(original, [middle(turn) for turn in lines], work) if lines else []
    votes = {}
    for turn, frame in zip(lines, frames):
        votes.setdefault(turn["speakerId"], Counter()).update(line_votes(turn, line_clip(pcm, turn), frame))
    logging.info("Speaker gender votes: %s", {speaker: dict(count) for speaker, count in votes.items()})
    return {speaker: gender for speaker, count in votes.items() if (gender := decide(count)) is not None}


def readiness():
    """None when the gender model is installed, else a note saying dubs will use the voice classifier."""
    try:
        request_ollama("show", {"model": GENDER_MODEL})
    except ValueError as error:
        return f"Speaker genders will come from the voice classifier until {GENDER_MODEL} is available: {error}"
    return None
