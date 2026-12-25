"""Fit timing of screened mono PCM16 takes; offline, only splice silence."""

import argparse
import json
import logging
import shutil
import tempfile
import wave
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter

from app.audio.activity import TIME_SLACK_SECONDS, excess, frame_length, reaches
from app.dialect.manifest import OLD_WORDING
from app.export.manifest import job_file, read_json, validate_takes
from app.pacing import fits_room, slot_ends
from app.voice.generate import (EXPORT_RATE, MIN_DECODED_SECONDS, PAUSE_DROPPED, TakeError, cue_frames, decoded_pcm,
                                fits_export_frames)

from . import measure, policy
from .report import STEM_NAME, read_audio

logger = logging.getLogger(__name__)
NO_TAKE = "the voice stage kept no take"  # a failed line's reason in the report


def accepts(before, after):
    """A cost win cannot trade away any previously satisfied constraint."""
    if not (after["inSync"] and not before["inSync"]) and not reaches(
            before["cost"] - after["cost"], policy.MIN_COST_DROP_SECONDS):
        return False
    if before["pausesMatched"] and not after["pausesMatched"]:
        return False
    limits = [(abs(before["onsetError"]), abs(after["onsetError"]), policy.ONSET_TOLERANCE),
              (before["endError"], after["endError"], policy.END_LATE_TOLERANCE),
              (-before["endError"], -after["endError"], policy.END_EARLY_TOLERANCE)]
    limits.extend((abs(a), abs(b), policy.PAUSE_TOLERANCE)
                  for a, b in zip(before["pauseErrors"], after["pauseErrors"]))
    return (len(after["strayPauses"]) <= len(before["strayPauses"])
            and all(excess(a, limit) or not excess(b, limit) for a, b, limit in limits))


def splice(samples, start, delta, room=None):
    import numpy as np

    if delta < 0:
        return np.concatenate((samples[:start], samples[start - delta:]))
    return np.concatenate((samples[:start], room if room is not None else np.zeros(delta, dtype=samples.dtype), samples[start:]))


def placed(audio, english, arabic, before, valid, left):
    """Search detector-frame shifts, then remeasure the best legal splice."""
    rate = audio.rate
    hop = frame_length(rate, policy.FRAME_SECONDS)
    maximum = floor(policy.MAX_SHIFT_SECONDS * rate / hop)
    minimum_lead = max(left, policy.MIN_LEAD_SECONDS)
    options = []
    for frames in range(-maximum, maximum + 1):
        delta = frames * hop
        shift = delta / rate
        if not delta or arabic[0][0] + shift < minimum_lead - TIME_SLACK_SECONDS or not valid(delta):
            continue
        moved = [(a + shift, b + shift) for a, b in arabic]
        after = measure.compare_runs(english, moved)
        if accepts(before, after):
            options.append((after["cost"], abs(after["onsetError"]), abs(delta), delta))
    if options:
        return splice(audio.samples, 0, min(options)[-1])
    return audio.samples


def pause_edits(audio, english, arabic):
    """Align the next phrase, charging both insertions and deletions to one budget."""
    rate = audio.rate
    hop = frame_length(rate, policy.FRAME_SECONDS)
    remaining = floor(policy.MAX_PAUSE_CHANGE_SECONDS * rate / hop)
    shift = 0
    for (start, end), (_, target) in zip(measure.pauses(arabic), measure.pauses(english)):
        wanted = round((target - end) * rate / hop) - shift
        gap = round(end * rate) - round(start * rate)
        minimum = ceil(policy.PAUSE_FLOOR_SECONDS * rate)
        shortest = ceil((minimum - gap) / hop)
        delta = min(remaining, max(-remaining, shortest, wanted))
        if delta:
            cut, room = pause_splice(audio.samples, round(start * rate), round(end * rate),
                                     delta * hop, hop)
            yield cut, delta * hop, room
            shift += delta
            remaining -= abs(delta)


def pause_splice(samples, begin, end, delta, hop):
    """Choose quiet splice endpoints near the middle, away from active frames."""
    import numpy as np

    removed = max(0, -delta)
    middle = (begin + end - removed) // 2
    radius = hop * policy.GAP_QUIET_FRAMES
    candidates = np.arange(max(begin + hop, middle - radius),
                           min(end - hop - removed, middle + radius) + 1)
    if not candidates.size:
        candidates = np.array([middle])
    # Minimize a discontinuity at both sides; a zero crossing scores best.
    energy = abs(samples[candidates - 1].astype(float)) + abs(samples[candidates + removed].astype(float))
    cut = int(candidates[energy.argmin()])
    if delta < 0:
        return cut, None
    return cut, room_tone(samples[begin + hop:end - hop], delta, hop)


def room_tone(gap, length, hop):
    """Use a long excerpt; crossfade varied offsets if the gap is too short."""
    import numpy as np

    if len(gap) >= length:
        offset = (len(gap) - length) // 2
        return gap[offset:offset + length]
    if len(gap) < 4:
        return np.zeros(length, dtype=gap.dtype)
    rng = np.random.default_rng(0)  # reproducible offline and during dubbing
    chunk = len(gap) * 3 // 4
    overlap = min(hop, chunk // 2)
    fade = np.linspace(0, 1, overlap + 2)[1:-1]
    output = gap[:chunk].copy()
    while len(output) < length:
        offset = rng.integers(0, len(gap) - chunk + 1)
        excerpt = gap[offset:offset + chunk]
        output[-overlap:] = np.rint(output[-overlap:] * (1 - fade) + excerpt[:overlap] * fade)
        output = np.concatenate((output, excerpt[overlap:]))
    return output[:length]


def moved_pauses(audio, english, arabic, before, valid, left):
    if (arabic[0][0] < left - TIME_SLACK_SECONDS or not before["pausesMatched"]
            or not any(excess(abs(error), policy.PAUSE_TOLERANCE) for error in before["pauseErrors"])):
        return audio.samples
    edits = list(pause_edits(audio, english, arabic))
    if not valid(sum(delta for _, delta, _ in edits)):
        return audio.samples
    samples = audio.samples
    for cut, delta, room in reversed(edits):
        samples = splice(samples, cut, delta, room)
    return samples


def fit_take(audio, english, available_frames, left, right):
    """Return original or fitted PCM, its final metrics, and accepted rung names."""
    arabic = measure.detect_runs(audio)
    if not arabic:
        return audio, {"abstain": measure.SILENT_TAKE}, []
    current = measure.compare_runs(english, arabic)
    checks = []
    editors = {"timing_placed": placed, "timing_pauses": moved_pauses}

    def valid(delta):
        count = len(audio.samples) + delta
        return (count >= MIN_DECODED_SECONDS * audio.rate
                and (not isfinite(right) or count <= floor(right * audio.rate))
                and fits_export_frames(count, audio.rate, available_frames))

    for name in policy.RUNG_ORDER[:2]:
        if current["inSync"]:
            break
        samples = editors[name](audio, english, arabic, current, valid, left)
        if samples is audio.samples:
            continue
        candidate = measure.Audio(samples, audio.rate)
        runs = measure.detect_runs(candidate)
        if runs and accepts(current, after := measure.compare_runs(english, runs)):
            audio, arabic, current = candidate, runs, after
            checks.append(name)
    return audio, current, checks


def read_take(path):
    import numpy as np

    count, rate = decoded_pcm(path)
    with wave.open(str(path), "rb") as stream:
        return measure.Audio(np.frombuffer(stream.readframes(count), dtype="<i2"), rate)


def write_take(path, audio):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, audio.rate, 0, "NONE", "not compressed"))
        stream.writeframes(audio.samples.astype("<i2", copy=False).tobytes())


def measured_line(turn, turns, audio, stem, noise_floor, bounds):
    try:
        english = measure.reference_runs(turn, turns, stem, noise_floor)
    except measure.Abstain as reason:
        return audio, {"abstain": str(reason)}, {"abstain": str(reason)}, [], None
    runs = measure.detect_runs(audio)
    before = measure.compare_runs(english, runs) if runs else {"abstain": measure.SILENT_TAKE}
    fitted, after, checks = fit_take(audio, english, *bounds)
    return fitted, before, after, checks, english


@dataclass
class TimedLine:
    take: dict
    before: dict
    after: dict
    rungs: list
    bounds: tuple
    english: list = None
    wording: dict = None  # the adapted line, when known

    def row(self):
        wording = self.wording or {}
        # Wording too long for its slot at MAX_SQUEEZE was voiced at the last-resort pace: unresolved.
        too_long = "text" in wording and not fits_room(wording["text"], self.bounds[0] / EXPORT_RATE)
        return dict(turnId=self.take["turnId"], before=self.before, after=self.after, rungs=self.rungs,
                    oldWording=wording.get(OLD_WORDING), pauseDropped=PAUSE_DROPPED in self.take.get("checks", ()),
                    unresolved=too_long or not self.after.get("inSync", True))


def failure_row(failure, wording):
    """A line the voice stage could not voice stays in the report, unresolved, with any old wording."""
    reason = {"abstain": NO_TAKE}
    return dict(turnId=failure["turnId"], before=reason, after=reason, rungs=[],
                oldWording=(wording or {}).get(OLD_WORDING), pauseDropped=False, unresolved=True)


def line_bounds(take, following, slot_end, latest_end):
    """Frames the take may fill, and how far its speech may move left and right of its start.

    `following` is the next line's start, or None for the last line, whose right bound is its slot end.
    """
    start = take["start"]
    available = cue_frames(dict(take, end=slot_end))
    left = latest_end + policy.NEIGHBOUR_GAP_SECONDS - start
    right = (slot_end if following is None else following - policy.NEIGHBOUR_GAP_SECONDS) - start
    return available, left, right


def publish(line, audio, path, checks):
    write_take(path, audio)
    line.take = dict(line.take, audioPath=path.relative_to(path.parent.parent).as_posix(),
                     duration=len(audio.samples) / audio.rate, checks=[*checks, *line.rungs])


def timed_lines(job, review, takes, stem, folder, media_end=None, wordings=None):
    turns = review["turns"]
    slots = slot_ends(turns, media_end)
    wordings = wordings or {}
    floor_level = measure.clip_noise_floor(stem) if stem is not None else None
    positions = {turn["id"]: index for index, turn in enumerate(turns)}
    latest_end, last_position = float("-inf"), -1
    for index, take in enumerate(takes):
        turn_id, start = take["turnId"], take["start"]
        position = positions[turn_id]
        if position > last_position + 1:
            latest_end = max(latest_end, start)  # a partial pass omitted a preceding take
        following = turns[position + 1]["start"] if position + 1 < len(turns) else None
        if index + 1 < len(takes):
            following = min(following, takes[index + 1]["start"])
        bounds = line_bounds(take, following, slots[turn_id], latest_end)
        try:
            audio = read_take(job_file(job, take["audioPath"])) if stem is not None else None
        except TakeError as error:
            metrics = {"abstain": str(error)}
            line = TimedLine(take, metrics, metrics, [], bounds, wording=wordings.get(turn_id))
        else:
            fitted, before, after, checks, english = measured_line(
                turns[position], turns, audio, stem, floor_level, bounds)
            line = TimedLine(take, before, after, checks, bounds, english, wordings.get(turn_id))
            if checks:
                publish(line, fitted, folder / f"take-{index + 1}.wav", take["checks"])
        latest_end = max(latest_end, start + line.take["duration"])
        last_position = position
        yield line


def spend_budget(job, lines, folder, voice, budget):
    from .retake import improve

    ranked = sorted(enumerate(lines), key=lambda pair: -pair[1].after.get("cost", 0))
    for index, line in ranked:
        if not line.after.get("cost") or budget.remaining() <= 0:
            break
        try:
            take = line.take
            audio = read_take(job_file(job, take["audioPath"]))
            # Initial bounds are conservative; a prior take may now occupy more of its slot.
            available, left, right = line.bounds
            if index:
                previous = lines[index - 1].take
                left = max(left, previous["start"] + previous["duration"]
                           + policy.NEIGHBOUR_GAP_SECONDS - take["start"])
            result = improve(voice, budget, take, audio, line.after, line.english,
                             (available, left, right), folder, original=line.before)
            if result is not None:
                audio, after, rungs, checks = result
                updated = TimedLine(line.take, line.before, after, [*line.rungs, *rungs],
                                    line.bounds, line.english, line.wording)
                path = folder / f"paid-{index + 1}.wav"
                try:
                    publish(updated, audio, path, checks)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
                line.take, line.after, line.rungs = updated.take, updated.after, updated.rungs
        except Exception as error:  # optional model work must not discard other lines
            logger.warning("Timing fit skipped %s (%s)", line.take["turnId"], error)


def fit_timing(job, review, manifest, *, out=None, voice=None, first_pass=0, clock=perf_counter,
               deadline=None, folder=None, sidecar_path=None, initial_take_seconds=0, media_end=None,
               adapted=None):
    """Fit screened takes, optionally using the resident voice runtime.

    `media_end` lets the last line run to the end of the video, as the voice stage allowed.
    `adapted` (the adapted manifest) adds each line's old wording to the report and marks
    a line whose wording cannot fit its slot without passing MAX_SQUEEZE unresolved.
    """
    started = clock()
    job = Path(job).resolve()
    target = Path(out).resolve() if out is not None else job
    stem_path = job.parent / STEM_NAME
    stem = read_audio(stem_path) if stem_path.is_file() else None
    if out is not None:
        target.mkdir(parents=True, exist_ok=False)
        if (job / "screened.json").is_file():
            shutil.copyfile(job / "screened.json", target / "screened.json")
    if folder is None:
        folder = Path(tempfile.mkdtemp(prefix="timing-", dir=target))
    else:
        folder.mkdir()
    try:
        positions = {turn["id"]: index for index, turn in enumerate(review["turns"])}
        originals = sorted(manifest["takes"], key=lambda take: positions[take["turnId"]])
        wordings = {line["turnId"]: line for line in adapted["lines"]} if adapted is not None else {}
        lines = list(timed_lines(job, review, originals, stem, folder, media_end, wordings))
        budget_data = {}
        if voice is not None and out is None:
            from .retake import Budget
            budget = Budget(len(originals), first_pass, clock, started, deadline=deadline,
                            initial_take_seconds=initial_take_seconds)
            spend_budget(job, lines, folder, voice, budget)
            budget_data = dict(extraTtsCalls=budget.tts_calls, attempts=budget.attempts,
                               budget=dict(maxTtsCalls=budget.tts_limit, maxExtraSeconds=budget.seconds_limit,
                                           firstPassSeconds=first_pass))
        if out is not None:
            for line in lines:
                if not line.rungs:
                    path = target / line.take["audioPath"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(job_file(job, line.take["audioPath"]), path)
        if not any(line.rungs for line in lines):
            folder.rmdir()
        elapsed = clock() - started
        sidecar = {key: manifest[key] for key in ("sourceId", "reviewRevision", "dialect")}
        rows = [line.row() for line in lines] + [failure_row(failure, wordings.get(failure["turnId"]))
                                                 for failure in manifest.get("failures", [])]
        rows.sort(key=lambda row: positions[row["turnId"]])
        details = dict(sidecar, version=1, lines=rows,
                       extraSeconds=elapsed, extraTtsCalls=0, attempts=[])
        details.update(budget_data)
        write_json(sidecar_path or target / policy.SIDECAR_NAME, details)
        logger.info("Timing fit: %.3f extra seconds, %s", elapsed, json.dumps(budget_data))
        return dict(manifest, takes=[line.take for line in lines])
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New directory outside the input upload")
    args = parser.parse_args()
    job, out = args.job.resolve(), args.out.resolve()
    if out == job.parent or out.is_relative_to(job.parent):
        parser.error("--out must be outside the input upload")
    try:
        review = read_json(job / "review.json")
        voice = read_json(job / "voice.json")
        validate_takes(voice, review, voice["dialect"], job)
        fitted = fit_timing(job, review, voice, out=out)
        write_json(out / "voice.json", fitted)
        shutil.copyfile(job / "review.json", out / "review.json")
    except (OSError, ValueError, KeyError, TypeError, wave.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
