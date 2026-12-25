"""Classify reviewed speakers from the upload's analysis WAV in the voice runtime."""

import argparse
import json
import wave
from array import array
from pathlib import Path

from app.gender_labels import GENDERS

from .designed import (
    FEMALE_OVERRIDE_HZ, MALE_OVERRIDE_HZ, MIN_GENDER_SHARE, design_gender, gender_vote, line_votes,
    speaker_gender_shares,
)
from .local import CACHE, load_gender_classifier
from .manifest import read_json


def read_mono_pcm16(path):
    """Return (samples as floats in [-1, 1], rate) from the mono PCM16 source timeline."""
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError("Voice checks need mono PCM16 WAV.")
        samples = array("h", stream.readframes(stream.getnframes()))
        return [value / 32768 for value in samples], stream.getframerate()


# Restrict autocorrelation to speech F0 and reject weakly periodic frames.
PITCH_RATE = 4000
PITCH_FRAME_SECONDS = 0.04
PITCH_MIN_HZ, PITCH_MAX_HZ = 65, 400
PITCH_MIN_RMS = 0.005
PITCH_MIN_PERIODICITY = 0.75
PITCH_PEAK_FRACTION = 0.9
PITCH_MIN_FRAMES = 5
# Keep the decimated band clear of its Nyquist so energy above it cannot alias into F0.
PITCH_CUTOFF_FRACTION = 0.4
# Filter length per output sample: about a 340 Hz Blackman transition at the 4 kHz pitch rate.
PITCH_FILTER_PERIODS = 64


def anti_alias_taps(stride):
    """Windowed-sinc low-pass for keeping every `stride`-th sample, unity gain at DC."""
    import numpy as np

    count = PITCH_FILTER_PERIODS * stride + 1
    taps = np.sinc(2 * PITCH_CUTOFF_FRACTION / stride * (np.arange(count) - count // 2)) * np.blackman(count)
    return taps / taps.sum()


def decimate(samples, stride):
    """Low-pass then keep every `stride`-th sample, so only the pitch band reaches the lower rate."""
    import numpy as np

    signal = np.asarray(samples, dtype=float)
    if stride == 1 or not signal.size:
        return signal
    taps = anti_alias_taps(stride)
    size = 1 << (len(signal) + len(taps) - 2).bit_length()
    filtered = np.fft.irfft(np.fft.rfft(signal, size) * np.fft.rfft(taps, size), size)
    return filtered[len(taps) // 2:len(taps) // 2 + len(signal):stride]


def frame_pitches(samples, rate):
    import numpy as np

    stride = max(1, rate // PITCH_RATE)
    rate = rate / stride
    signal = decimate(samples, stride)
    size = round(rate * PITCH_FRAME_SECONDS)
    lo, hi = max(1, int(rate / PITCH_MAX_HZ)), round(rate / PITCH_MIN_HZ)
    for start in range(0, len(signal) - size + 1, size):
        frame = signal[start:start + size]
        frame = frame - frame.mean()
        if np.mean(frame ** 2) < PITCH_MIN_RMS ** 2:
            continue
        power = np.r_[0, np.cumsum(frame ** 2)]
        corr = np.correlate(frame, frame, "full")[size - 1:size + hi + 1]
        lags = np.arange(len(corr))
        corr /= np.sqrt((power[size - lags] * (power[-1] - power[lags])).clip(1e-12))
        candidates = np.flatnonzero((corr[lo:hi + 1] > corr[lo - 1:hi])
                                    & (corr[lo:hi + 1] >= corr[lo + 1:hi + 2])) + lo
        if candidates.size:
            threshold = max(PITCH_MIN_PERIODICITY, PITCH_PEAK_FRACTION * max(corr[candidates]))
            for lag in candidates:
                if corr[lag] >= threshold:
                    left, peak, right = corr[lag - 1:lag + 2]
                    offset = 0.5 * (left - right) / (left - 2 * peak + right)
                    yield float(rate / (lag + offset))
                    break


def speaker_pitches(signal, rate, turns):
    """Median F0 over periodic frames from each speaker's non-overlapping speech."""
    from statistics import median

    pitches = {}
    for turn in turns:
        if not turn.get("overlap"):
            start, end = (round(turn[key] * rate) for key in ("start", "end"))
            pitches.setdefault(turn["speakerId"], []).extend(frame_pitches(signal[start:end], rate))
    return {speaker: median(values) for speaker, values in pitches.items() if len(values) >= PITCH_MIN_FRAMES}


def dialogue_pitches(path, review):
    signal, rate = read_mono_pcm16(path)
    return speaker_pitches(signal, rate, review["turns"])


# Near-even classifier scores are noise, not evidence against a relative pitch decision.
MIN_GENDER_LEAN_SHARE = 0.55
# Require clear pitch separation before inferring gender relative to a decided speaker.
RELATIVE_GENDER_PITCH_RATIO = 1.5
UNDECIDED_PITCH_MIDPOINT_HZ = (MALE_OVERRIDE_HZ + FEMALE_OVERRIDE_HZ) / 2


def relative_pitch_genders(pitches, decided):
    """Suggest labels from decisive anchors only, never from other inferred speakers."""
    anchors = {gender: [pitches[s] for s in decided if decided[s] == gender and s in pitches]
               for gender in ("male", "female")}
    high = max(anchors["male"], default=float("inf")) * RELATIVE_GENDER_PITCH_RATIO
    low = min(anchors["female"], default=0) / RELATIVE_GENDER_PITCH_RATIO
    for speaker, pitch in pitches.items():
        if speaker in decided:
            continue
        if pitch > UNDECIDED_PITCH_MIDPOINT_HZ and pitch >= high:
            yield speaker, "female"
        elif pitch < UNDECIDED_PITCH_MIDPOINT_HZ and pitch <= low:
            yield speaker, "male"


# A line whose classifier probability reaches this is a strong vote for that gender.
STRONG_LINE_VOTE = 0.8
# Weakly calibrated (set on one test clip; calibrate on more before trusting it): when this share of a
# speaker's strongly voted speech strongly says the other gender, their classifier vote is not trusted.
MAX_OPPOSITE_SHARE = 0.15


def disagreeing_speakers(votes):
    """Speakers whose strongly voted lines say both genders, the minority at least MAX_OPPOSITE_SHARE."""
    strong = {}
    for speaker, seconds, scores in votes:
        for gender in GENDERS:
            if scores[gender] >= STRONG_LINE_VOTE:
                tally = strong.setdefault(speaker, dict.fromkeys(GENDERS, 0.0))
                tally[gender] += seconds
    return {speaker for speaker, tally in strong.items()
            if min(tally.values()) / sum(tally.values()) >= MAX_OPPOSITE_SHARE}


def classify_speakers(source_wav, review, classify, *, separated_dialogue=False):
    signal, rate = read_mono_pcm16(source_wav)
    turns = review["turns"]
    votes = list(line_votes(signal, rate, turns, classify))
    abstaining = disagreeing_speakers(votes)
    shares = {speaker: share for speaker, share in speaker_gender_shares(votes).items() if speaker not in abstaining}
    pitches = speaker_pitches(signal, rate, turns) if separated_dialogue else {}
    decided = {
        speaker: gender for speaker in shares.keys() | pitches.keys()
        if (gender := design_gender(gender_vote(shares.get(speaker), MIN_GENDER_SHARE),
                                    pitches.get(speaker))) is not None
    }
    inferred = {speaker: gender for speaker, gender in relative_pitch_genders(pitches, decided)
                if gender_vote(shares.get(speaker), MIN_GENDER_LEAN_SHARE) in (None, gender)}
    return decided | inferred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_wav", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--separated-dialogue", action="store_true", help="Enable pitch inference on a dialogue stem")
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        classify = load_gender_classifier(args.cache)
        if classify is None:
            raise ValueError("Voice gender classifier unavailable.")
        genders = classify_speakers(args.source_wav, review, classify, separated_dialogue=args.separated_dialogue)
    except Exception as error:  # an optional model init or inference failure is reported to the caller
        parser.exit(1, f"{error}\n")
    print(json.dumps(genders))


if __name__ == "__main__":
    main()
