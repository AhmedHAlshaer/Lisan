"""Fit timing by splicing only the silence in screened mono PCM16 takes."""

import argparse
import json
import logging
import shutil
import tempfile
import wave
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter

from app.audio.activity import TIME_SLACK_SECONDS, excess, frame_length, reaches
from app.export.manifest import job_file, read_json, validate_takes
from app.voice.generate import MIN_DECODED_SECONDS, TakeError, cue_frames, decoded_pcm, fits_export_frames, slot_ends

from . import measure, policy
from .report import STEM_NAME, read_audio


def accepts(before, after):
    """A cost win cannot trade away any previously satisfied constraint."""
    if not reaches(before["cost"] - after["cost"], policy.MIN_COST_DROP_SECONDS):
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


def splice(samples, start, delta):
    import numpy as np

    if delta < 0:
        return np.concatenate((samples[:start], samples[start - delta:]))
    return np.concatenate((samples[:start], np.zeros(delta, dtype=samples.dtype), samples[start:]))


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
        shortest = ceil((policy.MIN_PAUSE_SECONDS - (end - start)) * rate / hop)
        delta = min(remaining, max(-remaining, shortest, wanted))
        if delta:
            # Remove or insert in the middle of the inactive gap, away from both edges.
            cut = round(start * rate) + (round((end - start) * rate) + min(0, delta * hop)) // 2
            yield cut, delta * hop
            shift += delta
            remaining -= abs(delta)


def moved_pauses(audio, english, arabic, before, valid, left):
    if (arabic[0][0] < left - TIME_SLACK_SECONDS or not before["pausesMatched"]
            or not any(excess(abs(error), policy.PAUSE_TOLERANCE) for error in before["pauseErrors"])):
        return audio.samples
    edits = list(pause_edits(audio, english, arabic))
    if not valid(sum(delta for _, delta in edits)):
        return audio.samples
    samples = audio.samples
    for cut, delta in reversed(edits):
        samples = splice(samples, cut, delta)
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

    for name in policy.RUNG_ORDER:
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


def fit_line(turn, turns, audio, stem, noise_floor, bounds):
    try:
        english = measure.reference_runs(turn, turns, stem, noise_floor)
    except measure.Abstain as reason:
        return audio, {"abstain": str(reason)}, {"abstain": str(reason)}, []
    runs = measure.detect_runs(audio)
    before = measure.compare_runs(english, runs) if runs else {"abstain": measure.SILENT_TAKE}
    fitted, after, checks = fit_take(audio, english, *bounds)
    return fitted, before, after, checks


def timed_lines(job, review, takes, stem, folder):
    turns = {turn["id"]: turn for turn in review["turns"]}
    slots = slot_ends(review)
    floor_level = measure.clip_noise_floor(stem) if stem is not None else None
    positions = {turn_id: index for index, turn_id in enumerate(turns)}
    latest_end = float("-inf")
    last_position = -1
    for index, take in enumerate(takes):
        start = take["start"]
        position = positions[take["turnId"]]
        slot_end = slots[take["turnId"]]
        available = cue_frames(dict(take, end=slot_end))
        right = (takes[index + 1]["start"] - start - policy.NEIGHBOUR_GAP_SECONDS
                 if index + 1 < len(takes) else float("inf"))
        # A partial provider pass may omit a take occupying the preceding slot.
        if position > last_position + 1:
            latest_end = max(latest_end, start)
        if position + 1 < len(turns):
            following = review["turns"][position + 1]["start"]
            right = min(right, following - start - policy.NEIGHBOUR_GAP_SECONDS)
        left = latest_end + policy.NEIGHBOUR_GAP_SECONDS - start
        original = job_file(job, take["audioPath"])
        try:
            audio = read_take(original) if stem is not None else None
        except TakeError as error:
            before = after = {"abstain": str(error)}
            checks = []
        else:
            fitted, before, after, checks = fit_line(turns[take["turnId"]], review["turns"], audio,
                                                      stem, floor_level, (available, left, right))
            if checks:
                path = folder / f"take-{index + 1}.wav"
                write_take(path, fitted)
                take = dict(take, audioPath=path.relative_to(folder.parent).as_posix(),
                            duration=len(fitted.samples) / fitted.rate, checks=[*take["checks"], *checks])
        latest_end = max(latest_end, start + take["duration"])
        last_position = position
        yield take, {"turnId": take["turnId"], "before": before, "after": after,
                     "rungs": checks, "oldWording": None,
                     "unresolved": not after.get("inSync", True)}


def fit_timing(job, review, manifest, *, out=None):
    """Fit a manifest without TTS. With out set, copy unchanged takes into a new job."""
    started = perf_counter()
    job = Path(job).resolve()
    target = Path(out).resolve() if out is not None else job
    stem_path = job.parent / STEM_NAME
    stem = read_audio(stem_path) if stem_path.is_file() else None
    if out is not None:
        target.mkdir(parents=True, exist_ok=False)
    folder = Path(tempfile.mkdtemp(prefix="timing-", dir=target))
    takes, lines = [], []
    positions = {turn["id"]: index for index, turn in enumerate(review["turns"])}
    originals = sorted(manifest["takes"], key=lambda take: positions[take["turnId"]])
    for take, row in timed_lines(job, review, originals, stem, folder):
        if out is not None and not row["rungs"]:
            path = target / take["audioPath"]
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(job_file(job, take["audioPath"]), path)
        takes.append(take)
        lines.append(row)
    if not any(row["rungs"] for row in lines):
        folder.rmdir()
    elapsed = perf_counter() - started
    sidecar = {key: manifest[key] for key in ("sourceId", "reviewRevision", "dialect")}
    write_json(target / policy.SIDECAR_NAME,
               dict(sidecar, version=1, lines=lines, extraSeconds=elapsed, extraTtsCalls=0))
    logging.info("Timing fit: %.3f extra seconds, zero TTS calls", elapsed)
    return dict(manifest, takes=takes)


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
