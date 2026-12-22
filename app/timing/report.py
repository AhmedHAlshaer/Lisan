"""Report each finished dub's line timing against the English, per clip.

Reads the dub job folder as app/dub_jobs.py writes it and changes nothing in it except
adding the report: `<upload>/dialogue.wav` (the English dialogue stem, absent when
separation failed), `<upload>/<job>/review.json`, `voice.json` with its takes, and
`screened.json` (the adapted Arabic wording, used for characters per second).
"""

import json
from collections import Counter
from pathlib import Path

from app.export.manifest import job_file, read_json, validate_takes
from app.voice.generate import spoken_script
from app.voice.genders import read_mono_pcm16

from . import measure

REPORT_NAME = "timing-report.json"
STEM_NAME = "dialogue.wav"
SCREENED_NAME = "screened.json"
DECIMALS = 3  # milliseconds


def read_audio(path):
    import numpy

    samples, rate = read_mono_pcm16(path)
    return measure.Audio(numpy.asarray(samples, dtype="float32"), rate)


def arabic_texts(job):
    """{turnId: adapted Arabic text} from the voice stage's checkpoint, or {} when it is absent."""
    path = job / SCREENED_NAME
    if not path.is_file():
        return {}
    screened = read_json(path)
    adapted = screened.get("adapted") if isinstance(screened, dict) else None
    lines = adapted.get("lines") if isinstance(adapted, dict) else None
    if not isinstance(lines, list) or not all(
            isinstance(line, dict) and isinstance(line.get("turnId"), str) and isinstance(line.get("text"), str)
            for line in lines):
        raise ValueError(f"{path} has no adapted lines; voice the dub again.")
    return {line["turnId"]: line["text"] for line in lines}


def characters_per_second(text, timing):
    """Characters the take speaks (bracketed notes dropped, as the voice stage does) per second of its speech."""
    if text is None or "abstain" in timing:
        return None
    return len(spoken_script(text)) / (timing["arabic"]["end"] - timing["arabic"]["start"])


def measure_job(job_dir):
    """Return the timing report of the dub in `job_dir`: identity, settings, summary and one row per take."""
    job = Path(job_dir).resolve()  # the stem sits beside the job folder, so "." must have a parent
    review = read_json(job / "review.json")
    voice = read_json(job / "voice.json")
    if not isinstance(voice, dict):
        raise ValueError(f"{job / 'voice.json'} is not a voice manifest.")
    takes = validate_takes(voice, review, voice.get("dialect"), job)
    stem_path = job.parent / STEM_NAME
    stem = read_audio(stem_path) if stem_path.is_file() else None
    noise_floor = measure.clip_noise_floor(stem) if stem is not None else None
    texts = arabic_texts(job)
    turns = {turn["id"]: turn for turn in review["turns"]}
    lines = []
    for take in takes:
        timing = measure.measure_turn(turns[take["turnId"]], review["turns"],
                                      read_audio(job_file(job, take["audioPath"])), stem, noise_floor=noise_floor)
        lines.append({key: take[key] for key in ("turnId", "speakerId", "start", "end")} | timing
                     | {"charactersPerSecond": characters_per_second(texts.get(take["turnId"]), timing)})
    return rounded({
        "sourceId": voice["sourceId"], "reviewRevision": voice["reviewRevision"], "dialect": voice["dialect"],
        "jobDir": str(job), "dialogueStem": str(stem_path) if stem is not None else None,
        "settings": measure.settings(), "summary": summarize(lines, len(voice["failures"])), "lines": lines,
    })


def spread(values):
    """Median and 90th percentile of `values`, or None for each when there are none."""
    import numpy

    if not values:
        return {"median": None, "p90": None}
    return {"median": float(numpy.median(values)), "p90": float(numpy.percentile(values, 90))}


def summarize(lines, voice_failures):
    measured = [line for line in lines if "abstain" not in line]
    reasons = Counter(line["abstain"] for line in lines if "abstain" in line)
    in_sync = sum(line["inSync"] for line in measured)
    rates = [line["charactersPerSecond"] for line in measured if line["charactersPerSecond"] is not None]
    return {
        "lines": len(lines), "measured": len(measured), "abstained": len(lines) - len(measured),
        "abstainReasons": dict(reasons), "voiceFailures": voice_failures,
        "inSync": in_sync, "inSyncShare": in_sync / len(measured) if measured else None,
        "onsetError": spread([abs(line["onsetError"]) for line in measured]),
        "endError": spread([abs(line["endError"]) for line in measured]),
        "pauseError": spread([abs(error) for line in measured for error in line["pauseErrors"]])
        | {"unmatchedLines": sum(not line["pausesMatched"] for line in measured)},
        "strayPauses": sum(len(line["strayPauses"]) for line in measured),
        "charactersPerSecond": spread(rates),
    }


def rounded(value):
    """`value` with every float rounded to milliseconds, for a readable report."""
    if isinstance(value, float):
        return round(value, DECIMALS)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def seconds(value):
    return "n/a" if value is None else f"{value:.3f} s"


def text_report(report):
    """A short plain-text summary of `report`."""
    summary = report["summary"]
    reasons = "; ".join(f"{reason}: {count}" for reason, count in summary["abstainReasons"].items())
    share = summary["inSyncShare"]
    pause, rate = summary["pauseError"], summary["charactersPerSecond"]
    return "\n".join([
        f"Timing of {report['sourceId'][:12]} ({report['dialect']}, review revision {report['reviewRevision']})",
        *([] if report["dialogueStem"] else
          [f"no dialogue stem at {Path(report['jobDir']).parent / STEM_NAME}: every line abstains"]),
        f"lines: {summary['lines']} voiced, {summary['measured']} measured, {summary['abstained']} abstained"
        + (f" ({reasons})" if reasons else "") + f", {summary['voiceFailures']} voice failures",
        f"in sync: {summary['inSync']} of {summary['measured']} measured"
        + ("" if share is None else f" ({share:.0%})"),
        f"onset error: median {seconds(summary['onsetError']['median'])}, p90 {seconds(summary['onsetError']['p90'])}",
        f"end error: median {seconds(summary['endError']['median'])}, p90 {seconds(summary['endError']['p90'])}",
        f"pause error: median {seconds(pause['median'])}, p90 {seconds(pause['p90'])}, "
        f"{pause['unmatchedLines']} lines with different pause counts",
        f"stray pauses: {summary['strayPauses']}",
        "characters per second: " + ("n/a" if rate["median"] is None
                                     else f"median {rate['median']:.1f}, p90 {rate['p90']:.1f}"),
    ])


def write_report(job_dir, output=None):
    """Measure the dub in `job_dir`, write its JSON report and return the text summary."""
    report = measure_job(job_dir)
    target = Path(output) if output is not None else Path(job_dir) / REPORT_NAME
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return text_report(report)
