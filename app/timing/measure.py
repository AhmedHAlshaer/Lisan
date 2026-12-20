"""Measure how far each Arabic take's speech is from its English line's speech.

Design: docs/design/timing-sync.md §1. Both sides go through the same frame-energy
detector (app/audio/activity.py). English comes from the dialogue stem inside the line's
cue; the take is placed at the cue start, as the export places it. Times are seconds from
the cue start. A line that cannot be measured fairly abstains with a reason.
"""

from collections import namedtuple

from app.audio.activity import (TIME_SLACK_SECONDS, active_frames, excess, frame_length, frame_power, reaches,
                                speech_runs)
from app.voice.manifest import overlaps_other_speech

# All timing constants, global for every line of every video (owner decisions 2026-12-20).
# Ticket 2 moves them to app/timing/policy.py.
FRAME_SECONDS = 0.01  # detector frame
SPEECH_RANGE_DB = 30.0  # a frame is speech within this range of the line's loudest frame
MERGE_GAP_SECONDS = 0.12  # shorter gaps are inside a word or phrase
PAUSE_SECONDS = 0.25  # a gap this long or longer inside a line is a pause
STRAY_PAUSE_SECONDS = 0.35  # an Arabic pause this long over an English phrase is stray
ONSET_TOLERANCE = 0.12  # onset error allowed either way (about three frames at 24 fps)
END_EARLY_TOLERANCE = 0.30  # stopping early is less noticeable than running late
END_LATE_TOLERANCE = 0.12
PAUSE_TOLERANCE = 0.25  # matched pause error allowed either way
# The English edges are trusted only when the quiet frames (this percentile of the line's
# frame powers: noise, bleed) sit below the speech range with this margin to spare, so no
# noise frame can pass for speech; otherwise the stem is too noisy to measure.
NOISE_FLOOR_PERCENTILE = 10
NOISE_MARGIN_DB = 6.0
MIN_CONTRAST_DB = SPEECH_RANGE_DB + NOISE_MARGIN_DB

NO_STEM = "no dialogue stem"
OVERLAPS = "the line overlaps other speech"
TOO_NOISY = "the dialogue stem is too noisy to find speech edges"
NO_EDGES = "the English speech runs past the cue edges"
SHORT_STEM = "the dialogue stem ends before the line"
NO_ENGLISH = "the dialogue stem is silent in the line"
SHORT_CUE = "the cue is shorter than one detector frame"
SILENT_TAKE = "the take has no speech"

Audio = namedtuple("Audio", "samples rate")


class Abstain(Exception):
    """The line cannot be measured fairly; the message says why."""


def measure_turn(turn, turns, take, stem):
    """Return the timing of `take` against the English of `turn`, or {"abstain": reason}.

    `turns` is the reviewed timeline (for overlaps); `take` and `stem` are Audio, with
    `stem` covering the whole source timeline, or None when the dub has no dialogue stem.
    """
    try:
        if stem is None:
            raise Abstain(NO_STEM)
        if overlaps_other_speech(turns, turn["speakerId"], turn["start"], turn["end"]):
            raise Abstain(OVERLAPS)
        english = english_runs(stem, turn["start"], turn["end"])
        arabic = detect_runs(take)
        if not arabic:
            raise Abstain(SILENT_TAKE)
    except Abstain as reason:
        return {"abstain": str(reason)}
    return compare_runs(english, arabic)


def settings():
    """The constants above, recorded with every report so a baseline names what it measured with."""
    return {
        "frameSeconds": FRAME_SECONDS, "speechRangeDb": SPEECH_RANGE_DB, "mergeGapSeconds": MERGE_GAP_SECONDS,
        "pauseSeconds": PAUSE_SECONDS, "strayPauseSeconds": STRAY_PAUSE_SECONDS,
        "onsetTolerance": ONSET_TOLERANCE, "endEarlyTolerance": END_EARLY_TOLERANCE,
        "endLateTolerance": END_LATE_TOLERANCE, "pauseTolerance": PAUSE_TOLERANCE,
        "noiseFloorPercentile": NOISE_FLOOR_PERCENTILE, "noiseMarginDb": NOISE_MARGIN_DB,
        "minContrastDb": MIN_CONTRAST_DB, "timeSlackSeconds": TIME_SLACK_SECONDS,
    }


def detect_runs(audio):
    """Speech runs of `audio` in seconds from its start."""
    power = frame_power(audio.samples, audio.rate, FRAME_SECONDS)
    return runs_from_power(power, audio.rate)


def runs_from_power(power, rate):
    frame_seconds = frame_length(rate, FRAME_SECONDS) / rate
    return speech_runs(active_frames(power, SPEECH_RANGE_DB), frame_seconds, MERGE_GAP_SECONDS)


def english_runs(stem, start, end):
    """English speech runs inside the cue [start, end], in seconds from `start`; raise Abstain if unclear.

    Only whole frames count: a zero-padded stub at the cue end could hide speech running past it.
    """
    import numpy

    begin, finish = round(start * stem.rate), round(end * stem.rate)
    if begin < 0:
        raise ValueError(f"A cue cannot start before the source timeline ({start} s).")
    if finish > len(stem.samples):
        raise Abstain(SHORT_STEM)
    power = frame_power(stem.samples[begin:finish], stem.rate, FRAME_SECONDS, whole_frames_only=True)
    if len(power) == 0:
        raise Abstain(SHORT_CUE)
    if power.max() <= 0:
        raise Abstain(NO_ENGLISH)
    if power.max() < numpy.percentile(power, NOISE_FLOOR_PERCENTILE) * 10 ** (MIN_CONTRAST_DB / 10):
        raise Abstain(TOO_NOISY)
    runs = runs_from_power(power, stem.rate)
    window = len(power) * frame_length(stem.rate, FRAME_SECONDS) / stem.rate
    if runs[0][0] <= 0 or runs[-1][1] >= window:
        raise Abstain(NO_EDGES)
    return runs


def pauses(runs):
    """(start, end) of each gap between runs that is long enough to be a pause."""
    return [(left[1], right[0]) for left, right in zip(runs, runs[1:]) if reaches(right[0] - left[1], PAUSE_SECONDS)]


def phrases(runs):
    """The runs joined across gaps too short to be pauses."""
    joined = [runs[0]]
    for start, end in runs[1:]:
        if not reaches(start - joined[-1][1], PAUSE_SECONDS):
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def compare_runs(english, arabic):
    """Timing errors of the Arabic speech runs against the English ones, both from the cue start.

    A pause's position is where the phrase after it starts; pauses are matched in order
    only when both sides have the same number. Cost is the sum of every violation in
    seconds (a stray pause counts in full); a line is in sync when its cost is zero.
    """
    onset = arabic[0][0] - english[0][0]
    end = arabic[-1][1] - english[-1][1]
    english_pauses, arabic_pauses = pauses(english), pauses(arabic)
    matched = len(english_pauses) == len(arabic_pauses)
    pause_errors = [ours[1] - theirs[1] for ours, theirs in zip(arabic_pauses, english_pauses)] if matched else []
    stray = [finish - begin for begin, finish in arabic_pauses
             if reaches(finish - begin, STRAY_PAUSE_SECONDS)
             and any(reaches(begin, start) and reaches(stop, finish) for start, stop in phrases(english))]
    cost = (excess(abs(onset), ONSET_TOLERANCE)
            + excess(end, END_LATE_TOLERANCE) + excess(-end, END_EARLY_TOLERANCE)
            + sum(excess(abs(error), PAUSE_TOLERANCE) for error in pause_errors)
            + sum(stray))
    return {
        "onsetError": onset, "endError": end,
        "pausesMatched": matched, "pauseErrors": pause_errors, "strayPauses": stray,
        "cost": cost, "inSync": cost == 0,
        "english": {"start": english[0][0], "end": english[-1][1], "pauses": len(english_pauses)},
        "arabic": {"start": arabic[0][0], "end": arabic[-1][1], "pauses": len(arabic_pauses)},
    }
