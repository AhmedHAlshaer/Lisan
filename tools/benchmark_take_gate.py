"""Audit and select takes from the local three-dialect benchmark."""

import argparse
import json
import re
from pathlib import Path

from take_selection import StopReason, review_take

_TAKE = re.compile(r"^((?:snail|camp|discovery)-\d+-(?:ps|eg|sa)) \d")
_PROGRESS = re.compile(r"\b(\d+)/(\d+)\b")
_RETRY_LIMIT = 2


def _legacy_stops(directory: Path) -> dict[str, StopReason]:
    result = {}
    for log_name, folder in (
        ("generate.log", "raw"), ("resume.log", "raw"),
        ("resume-filtered.log", "raw"), ("retry.log", "retake"), ("repair.log", "repair"),
    ):
        path = directory / log_name
        if not path.is_file():
            continue
        progress = None
        guard = None
        for line in path.read_text().splitlines():
            if line.startswith("Sampling:"):
                progress = _PROGRESS.search(line)
            if "forcing EOS token" in line:
                if "alignment_repetition=tensor(True)" in line or "token_repetition=True" in line:
                    guard = StopReason.REPETITION_GUARD
                elif guard is None:
                    guard = StopReason.TAIL_GUARD
            if match := _TAKE.match(line):
                reason = guard or StopReason.UNKNOWN
                if guard is None and progress:
                    reason = (StopReason.TOKEN_LIMIT if int(progress[1]) >= int(progress[2])
                              else StopReason.COMPLETE)
                result[f"{folder}/{match[1]}.wav"] = reason
                progress, guard = None, None
    return result


def screen_benchmark(directory: Path) -> dict[str, dict]:
    manifest = json.loads((directory / "scenes.json").read_text())
    transcripts = json.loads((directory / "speech-check.json").read_text())
    legacy_stops = _legacy_stops(directory)
    folders = ("raw", "retake", "repair", *(f"verified-{i}" for i in range(1, _RETRY_LIMIT + 1)))
    report = {}
    for scene in manifest:
        for index, turn in enumerate(scene["turns"]):
            for dialect in ("ps", "eg", "sa"):
                name = f"{scene['id']}-{index}-{dialect}"
                takes = []
                for folder in folders:
                    key = f"{folder}/{name}.wav"
                    path = directory / key
                    if not path.is_file():
                        continue
                    metadata = path.with_suffix(".stop.json")
                    stop = (StopReason(json.loads(metadata.read_text())["stop"]) if metadata.is_file()
                            else legacy_stops.get(key, StopReason.UNKNOWN))
                    transcript = transcripts.get(key, {}).get("heard")
                    review = review_take(turn[dialect], transcript, stop)
                    takes.append({
                        "folder": folder, "stop": stop.value, "eligible": review.eligible,
                        "similarity": round(review.similarity, 3), "issues": list(review.issues),
                    })
                approved = [row["folder"] for row in takes if row["eligible"]]
                used = sum(row["folder"].startswith("verified-") for row in takes)
                report[name] = {"takes": takes, "approved": approved,
                                "retry": not approved and used < _RETRY_LIMIT}
    return report



def verify_mix(directory: Path, report: dict[str, dict]) -> list[str]:
    """Reject stale or unscreened mixes before packaging an exported dub."""
    path = directory / "qc.json"
    if not path.is_file():
        return list(report)
    selected = {
        f"{row['scene']}-{row['turn'] - 1}-{row['language']}": row
        for row in json.loads(path.read_text())
    }
    return [
        name for name, result in report.items()
        if selected.get(name, {}).get("screened") is not True
        or selected[name]["take"] not in result["approved"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--only", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retry", type=int, choices=range(1, _RETRY_LIMIT + 1))
    mode.add_argument("--verify-mix", action="store_true")
    args = parser.parse_args()
    rows = screen_benchmark(args.directory)
    if args.only:
        rows = {name: rows[name] for name in args.only}
    if args.verify_mix:
        if rejected := verify_mix(args.directory, rows):
            raise SystemExit("Mix is missing a screened take for: " + ", ".join(rejected))
    elif args.retry:
        folder = f"verified-{args.retry}"
        for name, row in rows.items():
            if row["retry"] and not any(t["folder"] == folder for t in row["takes"]):
                print(name)
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
