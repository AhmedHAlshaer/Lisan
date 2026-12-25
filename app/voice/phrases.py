"""Voice a hesitant line phrase by phrase, so its Arabic keeps the English pauses.

`Phrased` wraps a provider below voice conversion. A line marked with PHRASES_KEY (see
`generate.with_pauses`) is spoken one phrase at a time with the same voice, reference,
attempt and seed, and the phrases are joined with HESITATION_PAUSE_SECONDS of silence
(digital silence, as the timing fit's plain splices insert). The joined take then goes
through the usual screening, conversion and timing as one take. Any other line passes
straight to the provider, unchanged.
"""

import wave
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory

from app.pacing import (HESITATION_PAUSE_SECONDS, PHRASE_SEED_KEY, PHRASES_KEY, natural_seconds, phrase_rooms,
                        without_phrases)
from app.timing.policy import TARGET_SPEECH_KEY
from tools.take_selection import COMPLETION_CHECKS

from .generate import EXPORT_RATE, TakeError, cue_frames, decoded_pcm

PHRASE_SEED = 4127  # any fixed seed; each attempt adds its number so retries still vary


class Phrased:
    def __init__(self, provider):
        self.provider = provider

    def __getattr__(self, name):
        return getattr(self.provider, name)  # name, design, use_voices and the rest stay the provider's

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy):
        if PHRASES_KEY not in line:
            return self.provider.synthesize(line, reference, dialect, attempt, path, strategy=strategy)
        rows = phrase_lines(line, attempt)
        if rows is None:  # generate marks only lines whose phrases fit; any other is voiced whole, unmarked
            return self.provider.synthesize(without_phrases(line), reference, dialect, attempt, path,
                                            strategy=strategy)
        path = Path(path)
        with TemporaryDirectory(dir=path.parent) as scratch:
            parts = []
            for index, row in enumerate(rows):
                part = Path(scratch) / f"phrase-{index}.wav"
                stop = self.provider.synthesize(row, reference, dialect, attempt, part, strategy=strategy)
                if stop not in COMPLETION_CHECKS:
                    return stop
                parts.append(part)
            join_phrases(parts, path)
        return stop  # the last phrase ends the take, so its stop describes the ending


def phrase_lines(line, attempt):
    """Provider requests for each phrase, sharing the line's room after its pauses; None when they cannot fit.

    The rooms are `pacing.phrase_rooms`, the same check adaptation used to ask for a shorter
    wording. When a phrase could only be said faster than MAX_SQUEEZE in its share, the line
    is voiced whole instead.
    """
    phrases = line[PHRASES_KEY]
    pauses = HESITATION_PAUSE_SECONDS * (len(phrases) - 1)
    weights = [natural_seconds(phrase) for phrase in phrases]
    shares = phrase_rooms(phrases, cue_frames(line) / EXPORT_RATE)
    if shares is None:
        return None
    rooms = [floor(share * EXPORT_RATE) / EXPORT_RATE for share in shares]
    plain = without_phrases(line)
    rows = []
    for phrase, room, weight in zip(phrases, rooms, weights):
        row = dict(plain, text=phrase, end=line["start"] + room, **{PHRASE_SEED_KEY: PHRASE_SEED + attempt})
        if TARGET_SPEECH_KEY in line:
            row[TARGET_SPEECH_KEY] = max(0.0, line[TARGET_SPEECH_KEY] - pauses) * weight / sum(weights)
        rows.append(row)
    return rows


def join_phrases(parts, path):
    """Write the phrase takes as one mono PCM16 take with a pause of silence between each."""
    audio, rates = [], set()
    for part in parts:
        count, rate = decoded_pcm(part)
        with wave.open(str(part), "rb") as stream:
            audio.append(stream.readframes(count))
        rates.add(rate)
    if len(rates) != 1:
        raise TakeError("phrase_rate_mismatch")
    rate, = rates
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((b"\0\0" * round(HESITATION_PAUSE_SECONDS * rate)).join(audio))
