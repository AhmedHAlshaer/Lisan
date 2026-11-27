"""Proof of the browser-facing dub flow with injected stages.

Before implementation the start route returned 404 instead of 202. Existing
review tests could not catch missing job routing, lost edits during retries, or
publishing a result when a screened take failed.

For a browser smoke test, run from the repo root with PYTHONPATH=.:
python3 -B tests/test_dub_flow.py --serve-fixture ORIGINAL_MP4 FIXTURE_MP4 MEDIA_PROBE
Both MP4s stay local; the output is fixture media.
"""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from app.dialect.adapt import review_line
from app.dialect.manifest import line_identity, source_identity
from app.dub_jobs import LocalStages
from app.export.manifest import validate_takes
from app.voice.manifest import confirmed_lines, write_manifest
from app.review import apply_edit, make_review, save_review
from app.server import IntakeServer


UPLOAD_ID = "1" * 32
ORIGINAL = b"synthetic original bytes"
OUTPUT = b"synthetic exported bytes"


class FixtureStages:
    def __init__(self, output=None, hold=False):
        self.output = output
        self.calls = []
        self.adapting = Event()
        self.release = Event()
        self.voicing = Event()
        self.release_voice = Event()
        self.exporting = Event()
        self.release_export = Event()
        if not hold:
            self.release.set()
            self.release_voice.set()
            self.release_export.set()

    def adapt(self, review, dialect):
        self.calls.append(("adapt", dialect, review["turns"][0]["text"]))
        self.adapting.set()
        if not self.release.wait(5):
            raise ValueError("Fixture adaptation was not released.")
        return {**source_identity(review, dialect), "lines": [
            {**line_identity(turn), "text": "وين رايح", "issues": ["uncertain"]}
            for turn in review["turns"]
        ]}

    def voice(self, job, wav, review, dialect, adapted, *, invalidated=()):
        line = adapted["lines"][0]
        self.calls.append(("voice", dialect, line["text"]))
        self.voicing.set()
        if not self.release_voice.wait(5):
            raise ValueError("Fixture voice was not released.")
        outcome = {k: line[k] for k in ("turnId", "speakerId")}
        takes, failures = [], []
        if dialect == "egyptian" and sum(call[:2] == ("voice", dialect) for call in self.calls) == 1:
            failures.append({**outcome, "attempts": 3, "reason": "Ending could not be confirmed."})
        else:
            (job / "take.wav").write_bytes(b"synthetic audio bytes")
            takes.append({**outcome, "start": line["start"], "end": line["end"],
                          "audioPath": "take.wav", "duration": 1, "provider": "fixture",
                          "checks": ["fixture"]})
        return {**source_identity(review, dialect), "takes": takes, "failures": failures}

    def export(self, job, original, review, dialect, voice):
        self.calls.append(("export", dialect, original.read_bytes() == ORIGINAL))
        self.exporting.set()
        if not self.release_export.wait(5):
            raise ValueError("Fixture export was not released.")
        path = job / "fixture.mp4"
        if self.output is None:
            path.write_bytes(OUTPUT)
        else:
            shutil.copyfile(self.output, path)
        return {**source_identity(review, dialect), "videoPath": path.name, "duration": 35}


def sample_review(original, *, overlap=False, intersecting=False):
    source = hashlib.sha256(original).hexdigest()
    draft = {"version": 1, "speakers": [{"id": "speaker-1", "name": "Speaker 1"}], "turns": [
        {"id": "turn-1", "speakerId": "speaker-1", "start": 2, "end": 4, "overlap": overlap,
         "speakerSuggested": True, "text": "Where are you?"}
    ]}
    if intersecting:
        draft["turns"].insert(0, {
            "id": "turn-0", "speakerId": "speaker-1", "start": 1, "end": 3, "overlap": False,
            "speakerSuggested": False, "text": "Wait!",
        })
    review = make_review(source, draft)
    apply_edit(review, {"turnId": "turn-1", "text": "Where are you going?"})
    apply_edit(review, {"approveRevision": 1})
    return review


@contextmanager
def fixture_server(directory, stages, original, probe=None, *, review=None):
    work = directory / "uploads"
    upload = work / UPLOAD_ID
    upload.mkdir(parents=True)
    (upload / "original.mp4").write_bytes(original)
    (upload / "analysis.wav").touch()
    if review is None:
        review = sample_review(original)
    (upload / "sha256").write_text(review["sourceId"])
    reviews = directory / "reviews"
    save_review(reviews / (review["sourceId"] + ".json"), review)
    with IntakeServer(0, work, probe, None, None, reviews, dub_stages=stages) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            yield server
        finally:
            stages.release.set()
            stages.release_voice.set()
            stages.release_export.set()
            server.shutdown()
            worker.join()


def request(server, method, route, data=None, headers=None):
    headers = dict(headers or {})
    body = None
    if data is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(data)
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request(method, route, body, headers)
        response = connection.getresponse()
        payload = response.read()
        if response.getheader("Content-Type", "").startswith("application/json"):
            payload = json.loads(payload)
        return response.status, payload, dict(response.getheaders())
    finally:
        connection.close()


class DubFlowTest(unittest.TestCase):
    def wait_state(self, server, url, stage):
        for _ in range(100):
            status, body, _ = request(server, "GET", url)
            self.assertEqual(status, 200)
            if body["stage"] == stage:
                return body
            if body["stage"] == "failed":
                self.fail(body)
            Event().wait(.02)
        self.fail(f"Expected {stage}, last status {body}")

    def test_review_to_fixture_dub_with_failed_take_and_retry(self):
        stages = FixtureStages(hold=True)
        route = f"/media/{UPLOAD_ID}/dub"
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL) as server:
            status, body, _ = request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": 1})
            self.assertEqual(status, 202, "Approved review must start a local dub job.")
            url = body["statusUrl"]
            self.assertTrue(stages.adapting.wait(5))
            self.assertEqual(request(server, "GET", url)[1]["stage"], "adapting")
            self.assertEqual(request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": 1})[1]["statusUrl"], url)
            stages.release.set()
            adapted = self.wait_state(server, url, "review")
            self.assertEqual(adapted["lines"][0]["issues"], ["uncertain"])
            self.assertEqual(stages.calls, [("adapt", "egyptian", "Where are you going?")])
            self.assertEqual(request(server, "POST", url, {})[0], 409)
            status, confirmed, _ = request(server, "POST", url, {"turnId": "turn-1", "text": "رايح فين"})
            self.assertEqual(status, 200)
            self.assertEqual(confirmed["lines"][0]["issues"], [])
            self.assertEqual(request(server, "POST", url, {})[0], 202)
            self.assertTrue(stages.voicing.wait(5))
            self.assertEqual(request(server, "GET", url)[1]["stage"], "voice")
            stages.release_voice.set()
            failure = self.wait_state(server, url, "failed")
            self.assertIn("Ending could not be confirmed.", failure["error"])
            self.assertIn("turn-1", failure["error"])
            self.assertNotIn("videoUrl", failure)
            self.assertEqual(stages.calls[-1], ("voice", "egyptian", "رايح فين"))
            saved = request(server, "POST", f"/media/{UPLOAD_ID}/analyze")[1]
            self.assertEqual(saved, sample_review(ORIGINAL))

            self.assertEqual(request(server, "POST", url, {})[0], 202)
            self.assertTrue(stages.exporting.wait(5))
            self.assertEqual(request(server, "GET", url)[1]["stage"], "exporting")
            self.assertEqual(request(server, "GET", url + "/preview")[0], 404)
            stages.release_export.set()
            result = self.wait_state(server, url, "done")
            self.assertEqual(stages.calls, [
                ("adapt", "egyptian", "Where are you going?"), ("voice", "egyptian", "رايح فين"),
                ("voice", "egyptian", "رايح فين"), ("export", "egyptian", True),
            ])
            status, payload, headers = request(server, "GET", result["videoUrl"], headers={"Range": "bytes=0-8"})
            self.assertEqual((status, payload), (206, OUTPUT[:9]))
            self.assertEqual(headers["Content-Type"], "video/mp4")
            status, payload, headers = request(server, "GET", result["downloadUrl"])
            self.assertEqual((status, payload), (200, OUTPUT))
            self.assertIn("attachment", headers["Content-Disposition"])
            self.assertEqual(request(server, "POST", f"/media/{UPLOAD_ID}/review",
                                     {"turnId": "turn-1", "text": "A newer edit."})[0], 200)
            self.assertEqual(request(server, "GET", result["videoUrl"])[0], 404)
            self.assertEqual(request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": 1})[0], 409)

    def test_voice_retry_keeps_screened_progress_and_invalidates_changed_wording(self):
        review = sample_review(ORIGINAL)
        turns = review["turns"]
        turns.extend({**turns[0], "id": f"turn-{i}", "start": i * 3, "end": i * 3 + 2}
                     for i in (2, 3))
        dialect = "egyptian"
        ids = [turn["id"] for turn in turns]
        identity = source_identity(review, dialect)
        adapted = {**identity, "lines": [
            {**line_identity(turn), "text": "رايح فين", "issues": []} for turn in turns
        ]}
        runtime = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None)
        calls = []

        def screen(python, stage, job, review_path, requested_dialect, adaptation, *options, timeout):
            lines = confirmed_lines(json.loads(adaptation.read_text()), review, requested_dialect)
            calls.append(list(lines))
            batch = len(calls)
            failed = {1: "turn-3", 2: "turn-2"}.get(batch)
            takes, failures = [], []
            for turn_id, line in lines.items():
                who = {"turnId": turn_id, "speakerId": line["speakerId"]}
                if turn_id == failed:
                    failures.append({**who, "attempts": 3, "reason": "Ending unconfirmed."})
                else:
                    path = f"{batch}-{turn_id}.wav"
                    (job / path).write_bytes(bytes([batch]))
                    takes.append({**who, "start": line["start"], "end": line["end"],
                                  "audioPath": path, "duration": 1,
                                  "provider": "fixture", "checks": ["fits_cue"]})
            output = options[options.index("--output") + 1] if "--output" in options else "voice.json"
            write_manifest(job / output, {**identity, "takes": takes, "failures": failures},
                           review, dialect, json.loads(adaptation.read_text()), job)

        with tempfile.TemporaryDirectory() as tmp, patch.object(LocalStages, "run", side_effect=screen):
            job = Path(tmp)
            first = runtime.voice(job, job / "source.wav", review, dialect, adapted)
            self.assertEqual([row["turnId"] for row in first["takes"]], ids[:2])
            self.assertEqual([row["turnId"] for row in first["failures"]], ["turn-3"])

            edited = review_line(adapted, review, "turn-2", "أنا رايح")
            second = runtime.voice(job, job / "source.wav", review, dialect, edited)
            self.assertEqual(calls[1], ["turn-2", "turn-3"],
                             "Retry should screen only the changed and missing lines.")
            self.assertEqual([row["audioPath"] for row in second["takes"]], ["1-turn-1.wav", "2-turn-3.wav"])
            self.assertEqual([row["turnId"] for row in second["failures"]], ["turn-2"])
            with self.assertRaisesRegex(ValueError, "Missing accepted takes"):
                validate_takes(second, review, dialect, job)

            complete = runtime.voice(job, job / "source.wav", review, dialect, edited)
            self.assertEqual(calls[2], ["turn-2"])
            self.assertEqual([row["audioPath"] for row in validate_takes(complete, review, dialect, job)],
                             ["1-turn-1.wav", "3-turn-2.wav", "2-turn-3.wav"])
            self.assertEqual(json.loads((job / "voice.json").read_text()), complete)
            self.assertEqual(runtime.voice(job, job / "source.wav", review, dialect, edited), complete)
            self.assertEqual(len(calls), 3)

            # A line edited and restored before retry must still be screened again.
            invalidated = runtime.voice(job, job / "source.wav", review, dialect, edited,
                                        invalidated={"turn-1"})
            self.assertEqual(calls[3], ["turn-1"])
            self.assertEqual(invalidated["takes"][0]["audioPath"], "4-turn-1.wav")

            # Loss of a cached file must trigger generation, not a broken export path.
            (job / "2-turn-3.wav").unlink()
            repaired = runtime.voice(job, job / "source.wav", review, dialect, edited)
            self.assertEqual(calls[4], ["turn-3"])
            self.assertEqual(validate_takes(repaired, review, dialect, job)[2]["audioPath"], "5-turn-3.wav")

    def test_clearing_overlap_allows_dub_start_only_when_timings_do_not_intersect(self):
        route = f"/media/{UPLOAD_ID}/dub"
        review_route = f"/media/{UPLOAD_ID}/review"
        for intersecting in (False, True):
            with self.subTest(intersecting=intersecting):
                stages = FixtureStages()
                review = sample_review(ORIGINAL, overlap=True, intersecting=intersecting)
                with tempfile.TemporaryDirectory() as tmp, fixture_server(
                    Path(tmp), stages, ORIGINAL, review=review,
                ) as server:
                    status, body, _ = request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": 1})
                    self.assertEqual(status, 409)
                    self.assertIn("Dialogue overlaps at turn-1", body["error"])
                    self.assertEqual(stages.calls, [])

                    status, cleared, _ = request(server, "POST", review_route, {"turnId": "turn-1", "overlap": False})
                    self.assertEqual(status, 200, cleared)
                    revision = cleared["revision"]
                    self.assertEqual(request(server, "POST", review_route, {"approveRevision": revision})[0], 200)
                    status, body, _ = request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": revision})
                    if intersecting:
                        self.assertEqual(status, 409)
                        self.assertIn("Dialogue overlaps at turn-1", body["error"])
                        self.assertEqual(stages.calls, [])
                    else:
                        self.assertEqual(status, 202, body)
                        self.wait_state(server, body["statusUrl"], "review")

    def test_start_rejects_unrecognized_input_and_stale_review(self):
        route = f"/media/{UPLOAD_ID}/dub"
        stages = FixtureStages()
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL) as server:
            for data, expected in [
                ({"dialect": "unknown", "reviewRevision": 1}, 400),
                ({"dialect": "saudi", "reviewRevision": True}, 400),
                ({"dialect": "saudi", "reviewRevision": 1, "source": "elsewhere"}, 400),
                ({"dialect": "saudi", "reviewRevision": 2}, 409),
            ]:
                with self.subTest(data=data):
                    self.assertEqual(request(server, "POST", route, data)[0], expected)
            self.assertEqual(stages.calls, [])


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--serve-fixture":
        original, output, probe = map(Path, sys.argv[2:])
        with tempfile.TemporaryDirectory() as tmp, fixture_server(
            Path(tmp), FixtureStages(output), original.read_bytes(), probe,
        ) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            Event().wait()
    else:
        unittest.main()
