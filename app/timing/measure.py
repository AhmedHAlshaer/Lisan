"""Measure how far each Arabic take's speech is from its English line's speech.

Design: docs/design/timing-sync.md §1. Both sides go through the same frame-energy
detector (app/audio/activity.py). English comes from the dialogue stem around the line's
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
MAX_CUE_MARGIN_SECONDS = 0.5
NOISE_FLOOR_PERCENTILE = 10
NOISE_MARGIN_DB = 6.0
MIN_CONTRAST_DB = SPEECH_RANGE_DB + NOISE_MARGIN_DB
# A sustained local pedestal can be absent from the clip floor (e.g. music bleed).
BLEED_STATIONARITY_DB = 3.0
BLEED_PEAK_SEPARATION_DB = 12.0
GAP_QUIET_FRAMES = 3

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


def measure_turn(turn, turns, take, stem, *, noise_floor=None):
    """Return the timing of `take` against the English of `turn`, or {"abstain": reason}.

    `turns` is the reviewed timeline (for overlaps); `take` and `stem` are Audio, with
    `stem` covering the whole source timeline, or None when the dub has no dialogue stem.
    """
    try:
        if stem is None:
            raise Abstain(NO_STEM)
        if overlaps_other_speech(turns, turn["speakerId"], turn["start"], turn["end"]):
            raise Abstain(OVERLAPS)
        if noise_floor is None:
            noise_floor = clip_noise_floor(stem)
        english = english_runs(stem, turn, turns, noise_floor)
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
        "maxCueMarginSeconds": MAX_CUE_MARGIN_SECONDS, "gapQuietFrames": GAP_QUIET_FRAMES,
        "bleedStationarityDb": BLEED_STATIONARITY_DB, "bleedPeakSeparationDb": BLEED_PEAK_SEPARATION_DB,
    }


def detect_runs(audio):
    """Speech runs of `audio` in seconds from its start."""
    power = frame_power(audio.samples, audio.rate, FRAME_SECONDS)
    return runs_from_power(power, audio.rate)


def runs_from_power(power, rate):
    frame_seconds = frame_length(rate, FRAME_SECONDS) / rate
    return speech_runs(active_frames(power, SPEECH_RANGE_DB), frame_seconds, MERGE_GAP_SECONDS)


def clip_noise_floor(stem):
    """Estimate the background once using quiet frames across the whole stem."""
    import numpy

    power = frame_power(stem.samples, stem.rate, FRAME_SECONDS, whole_frames_only=True)
    return numpy.percentile(power, NOISE_FLOOR_PERCENTILE) if len(power) else 0.0


def cue_margins(stem, turn, turns):
    """Search up to 0.5 s into each free gap, stopping at a quiet span before the next cue."""
    start, end = turn["start"], turn["end"]
    left, right = start - MAX_CUE_MARGIN_SECONDS, end + MAX_CUE_MARGIN_SECONDS
    for other in turns:
        if other["id"] == turn["id"]:
            continue
        if other["start"] <= start:
            left = max(left, min(start, other["end"]))
        if other["end"] >= end:
            right = min(right, max(end, other["start"]))
    return max(0, start - quiet_cut(stem, left, start)), max(0, quiet_cut(stem, end, right) - end)


def quiet_cut(stem, start, end):
    """Put the search edge in a quiet span, favoring the midpoint on ties."""
    import numpy

    rate = stem.rate
    begin, finish = max(0, round(start * rate)), min(len(stem.samples), round(end * rate))
    power = frame_power(stem.samples[begin:finish], rate, FRAME_SECONDS, whole_frames_only=True)
    if not len(power):
        return (start + end) / 2
    hop = frame_length(rate, FRAME_SECONDS)
    width = min(GAP_QUIET_FRAMES, len(power))
    quiet = numpy.convolve(power, numpy.ones(width), mode="valid")
    quietest = (quiet == quiet.min()).nonzero()[0]
    index = min(quietest, key=lambda i: abs(i + width / 2 - len(power) / 2))
    return (begin + (index + width / 2) * hop) / rate


def check_contrast(power, noise_floor):
    """Reject low contrast to the clip or a stationary pedestal within this cue."""
    import numpy

    peak = power.max()
    if peak <= 0:
        raise Abstain(NO_ENGLISH)
    minimum = peak * 10 ** (-MIN_CONTRAST_DB / 10)
    if noise_floor > minimum:
        raise Abstain(TOO_NOISY)
    low, median = numpy.percentile(power, [NOISE_FLOOR_PERCENTILE, 50])
    stationary = median <= low * 10 ** (BLEED_STATIONARITY_DB / 10)
    separate_peak = peak >= median * 10 ** (BLEED_PEAK_SEPARATION_DB / 10)
    if minimum < low and stationary and separate_peak:
        raise Abstain(TOO_NOISY)


def english_runs(stem, turn, turns, noise_floor):
    """Find English around the cue, with run times still relative to the cue start."""
    start, end = turn["start"], turn["end"]
    rate = stem.rate
    begin, finish = round(start * rate), round(end * rate)
    if begin < 0:
        raise ValueError(f"A cue cannot start before the source timeline ({start} s).")
    if finish > len(stem.samples):
        raise Abstain(SHORT_STEM)
    hop = frame_length(rate, FRAME_SECONDS)
    if finish - begin < hop:
        raise Abstain(SHORT_CUE)
    left, right = cue_margins(stem, turn, turns)
    # Keep frames aligned to the cue start even when the padding changes.
    # Use whole frames so zero-padding cannot mask speech at the search edge.
    first = begin - min(begin, int(left * rate)) // hop * hop
    last = min(len(stem.samples), finish + int(right * rate))
    power = frame_power(stem.samples[first:last], rate, FRAME_SECONDS, whole_frames_only=True)
    offset = (begin - first) // hop
    check_contrast(power[offset:offset + (finish - begin) // hop], noise_floor)
    runs = runs_from_power(power, rate)
    return cue_runs(runs, (begin - first) / rate, (finish - first) / rate, len(power) * hop / rate)


def cue_runs(runs, start, end, window):
    """Discard detached speech in the margins before checking whether a cue run is cut off."""
    runs = [(a, b) for a, b in runs if not reaches(start, b) and not reaches(a, end)]
    if not runs:
        raise Abstain(NO_ENGLISH)
    if runs[0][0] <= 0 or reaches(runs[-1][1], window):
        raise Abstain(NO_EDGES)
    return [(a - start, b - start) for a, b in runs]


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
