"""Model-backed timing rungs; reuse the resident synthesis and screening pipeline."""

import logging
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import floor
from tempfile import TemporaryDirectory
from pathlib import Path

from app.audio.activity import TIME_SLACK_SECONDS, excess, reaches
from app.pacing import squeeze_floor, take_seconds
from app.voice.generate import (CHECKS, COMPLETION_CHECKS, PAUSE_DROPPED, StopReason, Strategy, TakeError,
                                VOICE_NOT_MATCHED, screen_take)

from . import measure, policy
from .fit import accepts, read_take, write_take

logger = logging.getLogger(__name__)


@dataclass
class Budget:
    lines: int
    first_pass: float
    clock: object
    started: float = None
    attempts: list = field(default_factory=list)
    deadline: float | None = None
    initial_take_seconds: float = 0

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
        limit = self.first_pass * policy.EXTRA_WALL_FRACTION
        return limit if self.deadline is None else max(0, min(limit, self.deadline - self.started))

    def remaining(self):
        return self.seconds_limit - (self.clock() - self.started)

    def allows_tts(self):
        paid = [row["seconds"] for row in self.attempts if row["rung"] == "timing_retake"]
        mean = sum(paid) / len(paid) if paid else self.initial_take_seconds
        remaining = self.remaining()
        return 0 < remaining and remaining >= mean and len(paid) < self.tts_limit

    @contextmanager
    def attempt(self, turn, rung):
        started = self.clock()
        try:
            yield
        finally:
            seconds = self.clock() - started
            self.attempts.append(dict(turnId=turn, rung=rung, seconds=seconds))
            logger.info("Timing %s %s: %.3f seconds", turn, rung, seconds)


@dataclass
class Voice:
    provider: object
    transcribe: object
    matches_voice: object
    dialect: str
    inputs: dict
    designed_without_conversion: frozenset = frozenset()

    def faster(self, line, reference, attempt, path, screen):
        args = line, reference, self.dialect, attempt, path
        screened = getattr(self.provider, "synthesize_screened", None)
        if screened:
            def eligible(candidate, stop):
                return (isinstance(stop, StopReason) and stop in COMPLETION_CHECKS
                        and not screen(candidate, stop, has_fade=True)[3])
            stop = screened(*args, strategy=Strategy.FIT_CUE, eligible=eligible)
        else:
            stop = self.provider.synthesize(*args, strategy=Strategy.FIT_CUE)
        has_fade = not screened or getattr(self.provider, "voice_not_matched", False)
        return stop, has_fade


def stretch(audio, speed, path, *, timeout):
    with TemporaryDirectory(dir=path.parent) as scratch:
        source = Path(scratch) / "original.wav"
        write_take(source, audio)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
                        "-af", f"atempo={speed:.17g}", "-c:a", "pcm_s16le", str(path)],
                       check=True, timeout=timeout, capture_output=True)


def speech_span(edges):
    return edges["end"] - edges["start"]


@dataclass(frozen=True)
class Floors:
    """How short a candidate may get: its speech span (characters per second) and its whole take.

    The take floor holds MAX_SQUEEZE speech plus the provider's padding, so the squeeze is
    measured on speech, as the voice stage requests it, never on the padding.
    """
    speech: float
    take: float

    @classmethod
    def of(cls, text):
        return cls(len(text) / policy.MAX_CHARACTERS_PER_SECOND, take_seconds(squeeze_floor(text)))


def evaluate(path, stop, screen, english, current, original, bounds, floors, *, has_fade):
    if not isinstance(stop, StopReason) or stop not in COMPLETION_CHECKS:
        return None
    count, rate, _, issues = screen(path, stop, has_fade=has_fade)
    _, left, right = bounds
    if issues or count / rate > right or count / rate + 1e-9 < floors.take:
        return None
    candidate = read_take(path)
    runs = measure.detect_runs(candidate)
    if not runs or runs[0][0] < left - TIME_SLACK_SECONDS:
        return None
    after = measure.compare_runs(english, runs)
    duration = speech_span(after["arabic"])
    if (not reaches(duration, speech_span(original["arabic"]) / policy.MAX_SPEEDUP)
            or duration + 1e-9 < floors.speech or not accepts(current, after)):
        return None
    return candidate, after, ["decoded_pcm", COMPLETION_CHECKS[stop], *CHECKS, "fits_cue"]


def try_retake(voice, budget, take, line, reference, path, screen, english, current,
               original, bounds, floors):
    if (line["speakerId"] in voice.designed_without_conversion
            or VOICE_NOT_MATCHED in take.get("checks", ())
            or not getattr(voice.provider, "can_convert", lambda _: True)(reference)):
        return None
    span = speech_span(current["arabic"])
    english_span = speech_span(current["english"])
    target = max(english_span, speech_span(original["arabic"]) * policy.MIN_RETAKE_FRACTION, floors.speech)
    clamp = getattr(voice.provider, "clamp_retake_duration", None)
    if clamp is not None:
        target = clamp(line, target)
    if target <= 0:
        return None
    english_start, english_end = current["english"]["start"], current["english"]["end"]
    earliest_onset = max(0, bounds[1], english_start - policy.ONSET_TOLERANCE)
    could_sync = (
        not excess(earliest_onset - english_start, policy.ONSET_TOLERANCE)
        and not excess(earliest_onset + target - english_end, policy.END_LATE_TOLERANCE)
    )
    meaningful_drop = (reaches(span - target, policy.MIN_COST_DROP_SECONDS)
                       and reaches(current["cost"], policy.MIN_COST_DROP_SECONDS))
    if (not excess(span - english_span, policy.RETAKE_EXCESS_SECONDS)
            or not (could_sync or meaningful_drop)):
        return None
    request = dict(line, **{policy.TARGET_SPEECH_KEY: target})
    for attempt in range(1, policy.MAX_RETAKES + 1):
        if not budget.allows_tts():
            break
        path.unlink(missing_ok=True)
        with budget.attempt(take["turnId"], "timing_retake"):
            try:
                stop, has_fade = voice.faster(request, reference, attempt, path, screen)
                result = evaluate(path, stop, screen, english, current, original, bounds, floors,
                                  has_fade=has_fade)
                if (voice.provider.name != take["provider"]
                        or getattr(voice.provider, "voice_not_matched", False)):
                    result = None
            except (TakeError, OSError, subprocess.SubprocessError):
                result = None
        if result and budget.remaining() >= 0:
            return (*result, has_fade)
    return None


def try_stretch(budget, take, audio, path, screen, english, current, original, bounds,
                floors, source_checks, *, has_fade):
    end = current["english"]["end"]
    if (current["endError"] > policy.STRETCH_LATE_SECONDS + TIME_SLACK_SECONDS
            or end <= 0 or budget.remaining() <= 0):
        return None
    span = speech_span(current["arabic"])
    speed = min(policy.MAX_STRETCH_FACTOR, current["arabic"]["end"] / end,
                policy.MAX_SPEEDUP * span / speech_span(original["arabic"]))
    if floors.speech:
        speed = min(speed, span / floors.speech)
    speed = min(speed, len(audio.samples) / audio.rate / floors.take)  # never past MAX_SQUEEZE
    if speed <= 1:
        return None
    source_stop = next((stop for stop, check in COMPLETION_CHECKS.items() if check in source_checks), None)
    with budget.attempt(take["turnId"], "timing_stretch"):
        try:
            stretch(audio, speed, path, timeout=budget.remaining())
            result = evaluate(path, source_stop or StopReason.COMPLETE, screen, english, current,
                              original, bounds, floors, has_fade=has_fade)
        except (TakeError, OSError, subprocess.SubprocessError):
            return None
    if not result or budget.remaining() < 0:
        return None
    fitted, after, checks = result
    if source_stop is None:
        checks.remove(COMPLETION_CHECKS[StopReason.COMPLETE])
    if VOICE_NOT_MATCHED in source_checks:
        checks.append(VOICE_NOT_MATCHED)
    return fitted, after, checks


def improve(voice, budget, take, audio, current, english, bounds, folder, *, original=None):
    """Try a shorter decode, then a bounded stretch of the best available take."""
    turn = take["turnId"]
    if current.get("inSync", True) or turn not in voice.inputs or budget.remaining() <= 0:
        return None
    if not excess(current["endError"], policy.END_LATE_TOLERANCE):
        return None
    original = current if original is None else original
    line, reference, has_fade = voice.inputs[turn]

    def screen(path, stop, *, has_fade):
        return screen_take(path, line, stop, voice.transcribe, bounds[0], voice.matches_voice,
                           checks_cut_ending=getattr(voice.provider, "checks_cut_ending", False),
                           has_fade=has_fade)

    floors = Floors.of(line["text"])
    accepted = []
    checks = take.get("checks", ())
    with TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch) / "candidate.wav"
        result = try_retake(voice, budget, take, line, reference, path, screen, english,
                            current, original, bounds, floors)
        if result:
            audio, current, checks, has_fade = result
            accepted.append("timing_retake")
        if not current["inSync"] and excess(current["endError"], policy.END_LATE_TOLERANCE):
            result = try_stretch(budget, take, audio, path, screen, english, current, original,
                                 bounds, floors, checks, has_fade=has_fade)
            if result:
                audio, current, checks = result
                accepted.append("timing_stretch")
    if accepted:
        # A timing edit re-screens the take but voices the same request: a dropped pause stays dropped.
        dropped = PAUSE_DROPPED in take.get("checks", ()) and PAUSE_DROPPED not in checks
        return audio, current, accepted, [*checks, *([PAUSE_DROPPED] if dropped else [])]
    return None
