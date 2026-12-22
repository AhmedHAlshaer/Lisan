"""Measure how far each Arabic take's speech is from its English line's speech.

Design: docs/design/timing-sync.md §1. Both sides go through the same frame-energy
detector (app/audio/activity.py). English comes from the dialogue stem around the line's
cue; the take is placed at the cue start, as the export places it. Times are seconds from
the cue start. A line that cannot be measured fairly abstains with a reason.
"""

from collections import namedtuple
from math import copysign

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
MAX_CUE_MARGIN_SECONDS = 0.5  # limit the search outside a subtitle
NOISE_FLOOR_PERCENTILE = 10  # estimate the quiet background without requiring absolute silence
NOISE_MARGIN_DB = 6.0  # keep the estimated floor below the activity threshold
MIN_CONTRAST_DB = SPEECH_RANGE_DB + NOISE_MARGIN_DB
# A sustained local pedestal can be absent from the clip floor (e.g. music bleed).
BLEED_STATIONARITY_DB = 3.0
CUE_BLEED_PEAK_SEPARATION_DB = 12.0
BLEED_EDGE_SECONDS = 0.15  # require sustained elevated power, not a few quiet speech frames
BLEED_EDGE_PERCENTILES = (10, 90)
BLEED_DECAY_DROP_DB = 2.0
BLEED_EDGE_LOW_DB = 42.0  # allow modulation dips below the activity range
BLEED_DECAY_BLOCKS = 3  # compare median power across successive parts of an edge
BLEED_EDGE_SEPARATION_DB = 18.0  # distinguish the plateau from soft voiced speech
DETACHED_WORD_SECONDS = 0.15  # short detached clicks are not words
GAP_QUIET_FRAMES = 3  # average over a few frames instead of cutting at a single dip

NO_STEM = "no dialogue stem"
OVERLAPS = "the line overlaps other speech"
TOO_NOISY = "the dialogue stem is too noisy to find speech edges"
NO_EDGES = "the English speech runs past the cue edges"
SHORT_STEM = "the dialogue stem ends before the line"
NO_ENGLISH = "the dialogue stem is silent in the line"
SHORT_CUE = "the cue is shorter than one detector frame"
SILENT_TAKE = "the take has no speech"

Audio = namedtuple("Audio", "samples rate")
Margin = namedtuple("Margin", "seconds neighbour")


class Abstain(Exception):
    """The line cannot be measured fairly; the message says why."""


def measure_turn(turn, turns, take, stem, *, noise_floor=None):
    """Return the timing of `take` against the English of `turn`, or {"abstain": reason}.

    `turns` is the reviewed timeline (for overlaps); `take` and `stem` are Audio, with
    `stem` covering the whole source timeline, or None when the dub has no dialogue stem.
    Batch callers pass the cached clip noise floor; standalone calls compute it on demand.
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
        "bleedEdgeSeconds": BLEED_EDGE_SECONDS, "bleedEdgeSeparationDb": BLEED_EDGE_SEPARATION_DB,
        "detachedWordSeconds": DETACHED_WORD_SECONDS, "bleedEdgePercentiles": BLEED_EDGE_PERCENTILES,
        "bleedDecayBlocks": BLEED_DECAY_BLOCKS, "bleedDecayDropDb": BLEED_DECAY_DROP_DB,
        "bleedEdgeLowDb": BLEED_EDGE_LOW_DB,
        "bleedStationarityDb": BLEED_STATIONARITY_DB, "bleedPeakSeparationDb": CUE_BLEED_PEAK_SEPARATION_DB,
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


def cue_margins(stem, turn, turns, peak):
    """Search up to MAX_CUE_MARGIN_SECONDS on each side, without entering other cues."""
    start, end = turn["start"], turn["end"]
    left, right = float("-inf"), float("inf")
    for other in turns:
        if other["id"] == turn["id"]:
            continue
        if other["start"] <= start:
            left = max(left, min(start, other["end"]))
        if other["end"] >= end:
            right = min(right, max(end, other["start"]))
    return search_margin(stem, start, left, peak), search_margin(stem, end, right, peak)


def search_margin(stem, edge, neighbour, peak):
    """Pick a quiet cut in the available gap, bounded by the maximum search margin."""
    gap = abs(neighbour - edge)
    direction = copysign(1, neighbour - edge)
    limit = edge + direction * min(gap, MAX_CUE_MARGIN_SECONDS)
    target = edge + direction * min(gap / 2, MAX_CUE_MARGIN_SECONDS)
    cut = quiet_cut(stem, min(edge, limit), max(edge, limit), target, peak, after=direction > 0)
    return Margin(abs(cut - edge), gap <= MAX_CUE_MARGIN_SECONDS)


def quiet_cut(stem, start, end, target, peak, *, after):
    """Prefer a quiet cut near the target; fall back to the quietest available dip."""
    import numpy

    rate = stem.rate
    begin, finish = max(0, round(start * rate)), min(len(stem.samples), round(end * rate))
    power = frame_power(stem.samples[begin:finish], rate, FRAME_SECONDS, whole_frames_only=True)
    if not len(power):
        return (start + end) / 2
    hop = frame_length(rate, FRAME_SECONDS)
    width = min(GAP_QUIET_FRAMES, len(power))
    quiet = numpy.convolve(power, numpy.ones(width), mode="valid")
    below_floor = quiet < width * peak * 10 ** (-MIN_CONTRAST_DB / 10)
    candidates = (below_floor if below_floor.any() else quiet == quiet.min()).nonzero()[0]
    center = width // 2
    if after:
        candidates = prefer_clear_cuts(candidates, power, peak, center, hop / rate)
    index = min(candidates, key=lambda i: abs(begin + (i + center) * hop - target * rate))
    return (begin + (index + center) * hop) / rate


def prefer_clear_cuts(candidates, power, peak, center, step):
    """Leave a full merge gap before the cut, plus one frame for grid rounding."""
    gap = round(MERGE_GAP_SECONDS / step) + 1
    threshold = peak * 10 ** (-SPEECH_RANGE_DB / 10)
    centers = ((i, i + center) for i in candidates)
    return [i for i, mid in centers if mid >= gap and power[mid - gap:mid].max() < threshold] or candidates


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
    if is_cue_bleed(low, median, peak):
        raise Abstain(TOO_NOISY)


def is_cue_bleed(low, level, peak):
    return (peak * 10 ** (-MIN_CONTRAST_DB / 10) < low
            and level <= low * 10 ** (BLEED_STATIONARITY_DB / 10)
            and peak >= level * 10 ** (CUE_BLEED_PEAK_SEPARATION_DB / 10))


def check_edge_bleed(power, runs, step, peak):
    """Reject a sustained pedestal unless its energy fades outward."""
    import numpy

    width = round(BLEED_EDGE_SECONDS / step)
    first, last = (round(edge / step) for edge in (runs[0][0], runs[-1][1]))
    elevated = set()
    nondecaying = False
    for start, reverse in {(0, False), (first - width, False), (first, False),
                           (last - width, True), (last, True), (len(power) - width, True)}:
        if 0 <= start <= len(power) - width:
            edge = power[start:start + width]
            low, high = numpy.percentile(edge, BLEED_EDGE_PERCENTILES)
            if (peak * 10 ** (-BLEED_EDGE_LOW_DB / 10) < low
                    and peak >= high * 10 ** (BLEED_EDGE_SEPARATION_DB / 10)):
                elevated.add(reverse)
                if edge_decays(power, start, width, reverse, low, high, peak):
                    continue
                if low > peak * 10 ** (-MIN_CONTRAST_DB / 10):
                    raise Abstain(TOO_NOISY)
                nondecaying = True
    # For weaker residue, require corroboration from the opposite edge.
    if nondecaying and len(elevated) == 2:
        raise Abstain(TOO_NOISY)


def edge_decays(power, start, width, reverse, low, high, peak):
    """Distinguish a sustained pedestal from an envelope that fades outward."""
    if high <= low * 10 ** (BLEED_STATIONARITY_DB / 10):
        return False
    end = start + width
    inside = power[start:end]
    outside = power[end:end + width] if reverse else power[max(0, start - width):start]
    inside = inside[::-1] if reverse else inside
    outside = outside[::-1] if reverse else outside
    return (grows_toward_speech(inside)
            or (len(outside) >= width // 2 and grows_toward_speech(outside)
                and outside[0] < peak * 10 ** (-BLEED_EDGE_LOW_DB / 10)))


def grows_toward_speech(edge):
    """Keep gradual tails: median power should climb from the outside toward speech."""
    import numpy

    levels = [numpy.median(part) for part in numpy.array_split(edge, BLEED_DECAY_BLOCKS)]
    return (levels[-1] > levels[0] * 10 ** (BLEED_DECAY_DROP_DB / 10)
            and all(a < b for a, b in zip(levels, levels[1:])))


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
    cue_power = frame_power(stem.samples[begin:finish], rate, FRAME_SECONDS, whole_frames_only=True)
    check_contrast(cue_power, noise_floor)
    peak = cue_power.max()
    left, right = cue_margins(stem, turn, turns, peak)
    # Keep frames aligned to the cue start even when the padding changes.
    # Use whole frames so zero-padding cannot mask speech at the search edge.
    first = begin - min(begin, int(left.seconds * rate)) // hop * hop
    last = min(len(stem.samples), finish + int(right.seconds * rate))
    power = frame_power(stem.samples[first:last], rate, FRAME_SECONDS, whole_frames_only=True)
    return cue_runs(power, rate, (begin - first) / rate, (finish - first) / rate, left, right, peak)


def cue_runs(power, rate, start, end, left, right, peak):
    """Keep cue runs; abstain if a detached word or clipped edge makes ownership ambiguous."""
    runs = []
    for a, b in runs_from_power(power, rate):
        if not reaches(start, b) and not reaches(a, end):
            runs.append((a, b))
        elif reaches(b - a, DETACHED_WORD_SECONDS) and not (left if reaches(start, b) else right).neighbour:
            raise Abstain(NO_EDGES)
    if not runs:
        raise Abstain(NO_ENGLISH)
    step = frame_length(rate, FRAME_SECONDS) / rate
    check_edge_bleed(power, runs, step, peak)
    clearance = len(power) * step - runs[-1][1]
    if (runs[0][0] <= 0 or reaches(0, clearance)
            or (right.neighbour and right.seconds > 0 and reaches(MERGE_GAP_SECONDS, clearance))):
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
