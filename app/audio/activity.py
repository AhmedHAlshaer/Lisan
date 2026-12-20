"""One frame-energy speech detector, shared by voice conversion, export levelling and timing.

A signal is cut into fixed frames; a frame carries speech when its power is within a fixed
range of the loudest frame's. Callers choose the frame length and range, so each keeps its
own settings while the detection itself lives here once.
"""


def frame_length(rate, frame_seconds):
    """Samples per frame at `rate`, at least one."""
    return max(1, round(frame_seconds * rate))


def frame_power(samples, rate, frame_seconds, *, whole_frames_only=False):
    """Return the mean square of each frame of `samples` (mono, or channels averaged).

    A short last frame is zero-padded, or left out when `whole_frames_only` is set.
    """
    import numpy

    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    hop = frame_length(rate, frame_seconds)
    count = len(mono) // hop if whole_frames_only else -(-len(mono) // hop)
    frames = numpy.pad(mono[:count * hop], (0, max(0, count * hop - len(mono)))).reshape(count, hop)
    return (frames.astype(numpy.float64) ** 2).mean(axis=1)


def active_frames(power, range_db, floor_db=None):
    """Frames within `range_db` of the loudest frame and, when given, above `floor_db` dBFS."""
    import numpy

    if len(power) == 0 or power.max() <= 0:
        return numpy.zeros(len(power), dtype=bool)
    active = power >= power.max() * 10 ** (-range_db / 10)
    if floor_db is not None:
        active &= power > 10 ** (floor_db / 10)
    return active


def speech_runs(active, frame_seconds, merge_gap_seconds):
    """Return (start, end) seconds of each run of active frames, joining gaps shorter than `merge_gap_seconds`.

    `frame_seconds` is the exact frame duration (frame length divided by the rate).
    """
    runs = []
    start = None
    for index, speaking in enumerate(list(active) + [False]):
        if speaking and start is None:
            start = index
        elif not speaking and start is not None:
            if runs and (start - runs[-1][1]) * frame_seconds < merge_gap_seconds:
                runs[-1] = (runs[-1][0], index)
            else:
                runs.append((start, index))
            start = None
    return [(begin * frame_seconds, end * frame_seconds) for begin, end in runs]
