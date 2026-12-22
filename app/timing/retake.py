"""Model-backed timing rungs; reuse the resident synthesis and screening pipeline."""

import logging
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import floor
from tempfile import TemporaryDirectory
from pathlib import Path

from app.audio.activity import TIME_SLACK_SECONDS, excess, reaches
from app.voice.generate import CHECKS, COMPLETION_CHECKS, StopReason, Strategy, TakeError, fits_export_frames, screen_take

from . import measure, policy
from .fit import accepts, read_take, write_take


@dataclass
class Budget:
    lines: int
    first_pass: float
    clock: object
    started: float = None
    attempts: list = field(default_factory=list)

    def __post_init__(self):
        if self.started is None:
            self.started = self.clock()

    @property
    def tts_limit(self):
        return floor(self.lines * policy.EXTRA_TAKES_PER_LINE)

    @property
    def tts_calls(self):
        return sum(row["rung"] == "timing_retake" for row in self.attempts)

    @property
    def seconds_limit(self):
        return self.first_pass * policy.EXTRA_WALL_FRACTION

    def remaining(self):
        return self.seconds_limit - (self.clock() - self.started)

    def allows_tts(self):
        return self.remaining() > 0 and self.tts_calls < self.tts_limit

    @contextmanager
    def attempt(self, turn, rung):
        started = self.clock()
        try:
            yield
        finally:
            seconds = self.clock() - started
            self.attempts.append(dict(turnId=turn, rung=rung, seconds=seconds))
            logging.info("Timing %s %s: %.3f seconds", turn, rung, seconds)


@dataclass
class Voice:
    provider: object
    transcribe: object
    matches_voice: object
    dialect: str
    inputs: dict

    def faster(self, line, reference, attempt, path, screen, expected_provider):
        args = line, reference, self.dialect, attempt, path
        screened = getattr(self.provider, "synthesize_screened", None)
        if screened:
            def eligible(candidate, stop):
                return stop in COMPLETION_CHECKS and not screen(candidate, stop)[3]
            stop = screened(*args, strategy=Strategy.FIT_CUE, eligible=eligible)
        else:
            stop = self.provider.synthesize(*args, strategy=Strategy.FIT_CUE)
        if (self.provider.name != expected_provider
                or getattr(self.provider, "voice_not_matched", False)):
            raise TakeError("wrong_voice")
        return stop


def stretch(audio, speed, path, *, timeout):
    with TemporaryDirectory(dir=path.parent) as scratch:
        source = Path(scratch) / "original.wav"
        write_take(source, audio)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
                        "-af", f"atempo={speed:.9f}", "-c:a", "pcm_s16le", str(path)],
                       check=True, timeout=timeout, capture_output=True)


def speech_span(edges):
    return edges["end"] - edges["start"]


def evaluate(path, stop, screen, english, current, original, bounds, cps_floor):
    if not isinstance(stop, StopReason) or stop not in COMPLETION_CHECKS:
        return None
    count, rate, _, issues = screen(path, stop)
    _, left, right = bounds
    if issues or count / rate > right:
        return None
    candidate = read_take(path)
    runs = measure.detect_runs(candidate)
    if not runs or runs[0][0] < left - TIME_SLACK_SECONDS:
        return None
    after = measure.compare_runs(english, runs)
    duration = speech_span(after["arabic"])
    if (not reaches(duration, speech_span(original["arabic"]) / policy.MAX_SPEEDUP)
            or not reaches(duration, cps_floor) or not accepts(current, after)):
        return None
    return candidate, after, ["decoded_pcm", COMPLETION_CHECKS[stop], *CHECKS, "fits_cue"]


def improve(voice, budget, take, audio, current, english, bounds, folder, *, original=None):
    """Return one or more accepted paid edits, leaving failed candidates unpublished."""
    turn = take["turnId"]
    if current.get("inSync", True) or turn not in voice.inputs or budget.remaining() <= 0:
        return None
    original = current if original is None else original
    line, reference = voice.inputs[turn]
    available, _, _ = bounds
    cps_floor = len(line["text"]) / policy.MAX_CHARACTERS_PER_SECOND
    span = speech_span(current["arabic"])
    english_span = speech_span(current["english"])
    target = max(english_span, speech_span(original["arabic"]) * policy.MIN_RETAKE_FRACTION, cps_floor)
    order = policy.RUNG_ORDER[2:]
    accepted = []
    with TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch) / "candidate.wav"
        for rung in order:
            late = current["endError"]
            if current["inSync"] or not excess(late, policy.END_LATE_TOLERANCE):
                break
            if rung == "timing_retake":
                if not excess(span - english_span, policy.RETAKE_EXCESS_SECONDS) or target >= span:
                    continue
                if not budget.allows_tts():
                    break
                request = dict(line, **{policy.TARGET_SPEECH_KEY: target})
                attempts = range(1, policy.MAX_RETAKES + 1)
            else:
                if (late > policy.STRETCH_LATE_SECONDS + TIME_SLACK_SECONDS
                        or current["english"]["end"] <= 0):
                    continue
                speed = min(policy.MAX_STRETCH_FACTOR,
                            current["arabic"]["end"] / current["english"]["end"])
                attempts = (None,)
            for attempt in attempts:
                if budget.remaining() <= 0 or (attempt is not None and not budget.allows_tts()):
                    break
                path.unlink(missing_ok=True)
                def screen(candidate, stop):
                    return screen_take(candidate, line, stop, voice.transcribe, available, voice.matches_voice)
                with budget.attempt(turn, rung):
                    try:
                        if attempt is not None:
                            stop = voice.faster(request, reference, attempt, path, screen, take["provider"])
                        else:
                            stretch(audio, speed, path, timeout=budget.remaining())
                            stop = StopReason.COMPLETE
                        result = evaluate(path, stop, screen, english, current, original, bounds,
                                          cps_floor if attempt is not None else 0)
                    except (TakeError, OSError, subprocess.SubprocessError):
                        result = None
                if result and budget.remaining() >= 0:
                    audio, current, checks = result
                    accepted.append(rung)
                    break
    if accepted:
        return audio, current, accepted, checks
    return None
