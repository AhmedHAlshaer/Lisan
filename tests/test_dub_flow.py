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
import signal
import subprocess
import sys
import tempfile
import time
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
from app.review import apply_edit, make_review, read_json, save_review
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

    def adapt(self, review, dialect, *, wav=None):
        self.calls.append(("adapt", dialect, review["turns"][0]["text"]))
        self.adapting.set()
        if not self.release.wait(5):
            raise ValueError("Fixture adaptation was not released.")
        return {**source_identity(review, dialect), "lines": [
            {**line_identity(turn), "text": "وين رايح", "issues": ["uncertain"]}
            for turn in review["turns"]
        ]}

    def gender_review_flags(self, wav, review):
        return []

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
            self.assertIn("The line at 2.00 s", failure["error"])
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

    def test_dialect_voice_options_control_screening_and_checkpoint_reuse(self):
        review = sample_review(ORIGINAL)
        turn = review["turns"][0]
        shared_options = ("--clean-references", "--voices", "actors")
        egyptian_options = ("--convert-to-actor", "--voices", "designed")
        runtime = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None,
                              voice_options=shared_options,
                              dialect_voice_options={"egyptian": egyptian_options})

        for dialect in ("egyptian", "palestinian", "saudi"):
            expected = egyptian_options if dialect == "egyptian" else shared_options
            identity = source_identity(review, dialect)
            adapted = {**identity, "lines": [
                {**line_identity(turn), "text": "رايح فين", "issues": []}
            ]}
            providers = iter(("omnivoice", "omnivoice+seed-vc"))

            def screen(python, stage, job, review_path, requested_dialect, adaptation, *options, timeout):
                self.assertEqual(requested_dialect, dialect)
                self.assertEqual(options[-len(expected):], expected)
                provider = next(providers)
                path = f"{provider}.wav"
                (job / path).write_bytes(b"take")
                take = dict(turnId=turn["id"], speakerId=adapted["lines"][0]["speakerId"],
                            start=turn["start"], end=turn["end"], audioPath=path, duration=1,
                            provider=provider, checks=["fits_cue"])
                output = options[options.index("--output") + 1]
                write_manifest(job / output, {**identity, "takes": [take], "failures": []},
                               review, dialect, adapted, job)

            with self.subTest(dialect=dialect), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(LocalStages, "run", side_effect=screen) as run:
                job = Path(tmp)
                first = runtime.voice(job, job / "source.wav", review, dialect, adapted)
                second = runtime.voice(job, job / "source.wav", review, dialect, adapted)
                third = runtime.voice(job, job / "source.wav", review, dialect, adapted)
                self.assertEqual(second, third)
                if dialect == "egyptian":
                    self.assertEqual(run.call_count, 2)
                    self.assertEqual(second["takes"][0]["provider"], "omnivoice+seed-vc")
                else:
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(first, second)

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
            # The failed line keeps its original audio; export mixes the voiced lines.
            self.assertEqual([row["turnId"] for row in validate_takes(second, review, dialect, job)],
                             ["turn-1", "turn-3"])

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

            checkpoint = job / "screened.json"
            prior = json.loads(checkpoint.read_text())
            prior["voice"]["takes"][0]["checks"].append("voice not matched")
            checkpoint.write_text(json.dumps(prior))
            rematched = runtime.voice(job, job / "source.wav", review, dialect, edited)
            self.assertEqual(calls[5:], [["turn-1"]])
            self.assertNotIn("voice not matched", rematched["takes"][0]["checks"])

    def test_overlap_flag_is_a_note_and_only_crossing_timings_refuse_the_dub(self):
        route = f"/media/{UPLOAD_ID}/dub"
        for intersecting in (False, True):
            with self.subTest(intersecting=intersecting):
                stages = FixtureStages()
                review = sample_review(ORIGINAL, overlap=True, intersecting=intersecting)
                with tempfile.TemporaryDirectory() as tmp, fixture_server(
                    Path(tmp), stages, ORIGINAL, review=review,
                ) as server:
                    status, body, _ = request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": 1})
                    if intersecting:
                        self.assertEqual(status, 409)
                        self.assertIn("The line at 2.00 s starts before the line before it ends", body["error"])
                        self.assertEqual(stages.calls, [])
                    else:
                        self.assertEqual(status, 202, body)
                        self.wait_state(server, body["statusUrl"], "review")

    def test_dub_refuses_a_line_too_short_to_voice(self):
        route = f"/media/{UPLOAD_ID}/dub"
        stages = FixtureStages()
        review = sample_review(ORIGINAL)
        review["turns"].append({**review["turns"][0], "id": "turn-2", "start": 4, "end": 4.05, "text": "Oh!"})
        review["turns"].append({**review["turns"][0], "id": "turn-3", "start": 4.05, "end": 5, "text": "Go."})
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL, review=review) as server:
            status, body, _ = request(server, "POST", route, {"dialect": "egyptian", "reviewRevision": 1})
            self.assertEqual(status, 409)
            self.assertIn("The line at 4.00 s is too short to voice", body["error"])
            self.assertEqual(stages.calls, [])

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


class DialogueStemTest(unittest.TestCase):
    def stages(self, model):
        from app.dub_jobs import LocalStages
        return LocalStages(Path("/missing/python"), "omnivoice", Path("/missing/python"), model)

    def test_without_a_separator_voices_clone_from_the_original_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "analysis.wav"
            wav.touch()
            self.assertEqual(self.stages(None).dialogue_stem(wav), wav)

    def test_an_existing_stem_is_reused_and_a_failed_separation_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav, model = Path(tmp) / "analysis.wav", Path(tmp) / "model.onnx"
            wav.touch()
            model.touch()
            self.assertEqual(self.stages(model).dialogue_stem(wav), wav)  # runtime missing: fall back
            self.assertFalse((Path(tmp) / "dialogue.partial.wav").exists())
            (Path(tmp) / "dialogue.wav").touch()
            self.assertEqual(self.stages(model).dialogue_stem(wav), Path(tmp) / "dialogue.wav")


class KeptOriginalStages(FixtureStages):
    """Voices the first line; the second fails screening until the retry."""

    def voice(self, job, wav, review, dialect, adapted, *, invalidated=()):
        self.calls.append(("voice", dialect, len(adapted["lines"])))
        first, second = adapted["lines"]
        (job / "take.wav").write_bytes(b"synthetic audio bytes")
        take = lambda line, name: {"turnId": line["turnId"], "speakerId": line["speakerId"],
                                   "start": line["start"], "end": line["end"], "audioPath": name,
                                   "duration": 1, "provider": "fixture", "checks": ["fixture"]}
        takes, failures = [take(first, "take.wav")], []
        takes[0]["checks"] += ["best_effort", "missing_words"]
        if sum(call[0] == "voice" for call in self.calls) == 1:
            failures.append({"turnId": second["turnId"], "speakerId": second["speakerId"],
                             "attempts": 3, "reason": "Screening rejected the attempts (missing_words)."})
        else:
            (job / "take-2.wav").write_bytes(b"synthetic audio bytes")
            takes.append(take(second, "take-2.wav"))
            takes[-1]["checks"].append("voice not matched")
        return {**source_identity(review, dialect), "takes": takes, "failures": failures}


class KeptOriginalTest(unittest.TestCase):
    wait_state = DubFlowTest.wait_state

    def test_dub_finishes_keeping_an_unvoiced_line_and_retries_it(self):
        stages = KeptOriginalStages()
        review = sample_review(ORIGINAL)
        review["turns"].append({**review["turns"][0], "id": "turn-2", "start": 5, "end": 6, "text": "Go."})
        route = f"/media/{UPLOAD_ID}/dub"
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL, review=review) as server:
            url = request(server, "POST", route, {"dialect": "saudi", "reviewRevision": 1})[1]["statusUrl"]
            self.wait_state(server, url, "review")
            for turn in ("turn-1", "turn-2"):
                request(server, "POST", url, {"turnId": turn, "text": "يلا"})
            self.assertEqual(request(server, "POST", url, {})[0], 202)
            done = self.wait_state(server, url, "done")
            self.assertEqual([(row["turnId"], row["start"]) for row in done["keptOriginal"]], [("turn-2", 5)])
            self.assertEqual(done["needsReview"], [{"turnId": "turn-1", "reason": "missing_words"}])
            self.assertEqual(request(server, "POST", url, {})[0], 202)
            retried = self.wait_state(server, url, "done")
            self.assertEqual(retried["keptOriginal"], [])
            self.assertIn({"turnId": "turn-2", "reason": "voice not matched"}, retried["needsReview"])
            self.assertEqual(retried["voiceNotMatchedCount"], 1)
            self.assertEqual([call[0] for call in stages.calls].count("voice"), 2)


class LostNameStages(KeptOriginalStages):
    def adapt(self, review, dialect, *, wav=None):
        return {**source_identity(review, dialect), "lines": [
            {**line_identity(turn), "text": "يلا", "issues": ["missing_name"]} for turn in review["turns"]]}

    def voice(self, job, wav, review, dialect, adapted, *, invalidated=()):
        self.calls.append(("voice", dialect, 0))  # later calls voice every line
        return super().voice(job, wav, review, dialect, adapted, invalidated=invalidated)


class LostNameTest(unittest.TestCase):
    wait_state = DubFlowTest.wait_state

    def test_a_lost_name_stays_on_the_job_until_the_line_is_rewritten(self):
        review = sample_review(ORIGINAL)
        review["turns"].append({**review["turns"][0], "id": "turn-2", "start": 5, "end": 6, "text": "Go."})
        route = f"/media/{UPLOAD_ID}/dub"
        with tempfile.TemporaryDirectory() as tmp, \
                fixture_server(Path(tmp), LostNameStages(), ORIGINAL, review=review) as server:
            url = request(server, "POST", route, {"dialect": "saudi", "reviewRevision": 1})[1]["statusUrl"]
            self.assertEqual(self.wait_state(server, url, "review")["lostNames"], [2, 5])
            request(server, "POST", url, {"turnId": "turn-1", "text": "يلا"})  # accepted as written
            request(server, "POST", url, {"turnId": "turn-2", "text": "يلا يا فارس"})  # fixed by hand
            self.assertEqual(request(server, "POST", url, {})[0], 202)
            self.assertEqual(self.wait_state(server, url, "done")["lostNames"], [2])
            again = request(server, "POST", route, {"dialect": "saudi", "reviewRevision": 1})[1]
            self.assertEqual((again["statusUrl"], again["lostNames"]), (url, [2]), "a repeat run still warns")


class TimelineCheckTest(unittest.TestCase):
    def test_a_slot_of_exactly_the_minimum_passes(self):
        from app.dub_jobs import check_dub_timeline
        for start, end in ((1.10, 1.40), (2.00, 2.30)):
            with self.subTest(start=start):
                check_dub_timeline([{"start": start, "end": end}])


class FailingRetryStages(KeptOriginalStages):
    def voice(self, job, wav, review, dialect, adapted, *, invalidated=()):
        if [call[0] for call in self.calls].count("voice") == 1:
            self.calls.append(("voice", dialect, 0))
            raise ValueError("Local voice failed. Runtime crashed.")
        return super().voice(job, wav, review, dialect, adapted, invalidated=invalidated)


class FailedRetryKeepsDubTest(unittest.TestCase):
    wait_state = DubFlowTest.wait_state

    def test_a_failed_retry_keeps_the_published_dub_and_its_notes(self):
        stages = FailingRetryStages()
        review = sample_review(ORIGINAL)
        review["turns"].append({**review["turns"][0], "id": "turn-2", "start": 5, "end": 6, "text": "Go."})
        route = f"/media/{UPLOAD_ID}/dub"
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL, review=review) as server:
            url = request(server, "POST", route, {"dialect": "saudi", "reviewRevision": 1})[1]["statusUrl"]
            self.wait_state(server, url, "review")
            for turn in ("turn-1", "turn-2"):
                request(server, "POST", url, {"turnId": turn, "text": "يلا"})
            request(server, "POST", url, {})
            done = self.wait_state(server, url, "done")
            self.assertEqual(request(server, "GET", done["downloadUrl"])[0], 200)
            self.assertEqual(request(server, "POST", url, {})[0], 202)
            for _ in range(250):
                after = request(server, "GET", url)[1]
                if after.get("error"):
                    break
                Event().wait(.02)
            self.assertEqual(after["stage"], "done")
            self.assertIn("Runtime crashed", after["error"])
            self.assertEqual([row["turnId"] for row in after["keptOriginal"]], ["turn-2"])
            self.assertEqual(request(server, "GET", after["downloadUrl"])[0], 200)


class HeldRetryStages(KeptOriginalStages):
    def __init__(self):
        super().__init__()
        self.retrying, self.release_retry = Event(), Event()

    def voice(self, job, wav, review, dialect, adapted, *, invalidated=()):
        if [call[0] for call in self.calls].count("voice") == 1:
            self.retrying.set()
            self.release_retry.wait(5)
        return super().voice(job, wav, review, dialect, adapted, invalidated=invalidated)


class RetryKeepsPlaybackTest(unittest.TestCase):
    wait_state = DubFlowTest.wait_state

    def test_the_published_dub_stays_playable_while_kept_lines_retry(self):
        stages = HeldRetryStages()
        review = sample_review(ORIGINAL)
        review["turns"].append({**review["turns"][0], "id": "turn-2", "start": 5, "end": 6, "text": "Go."})
        route = f"/media/{UPLOAD_ID}/dub"
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL, review=review) as server:
            url = request(server, "POST", route, {"dialect": "saudi", "reviewRevision": 1})[1]["statusUrl"]
            self.wait_state(server, url, "review")
            for turn in ("turn-1", "turn-2"):
                request(server, "POST", url, {"turnId": turn, "text": "يلا"})
            request(server, "POST", url, {})
            first = self.wait_state(server, url, "done")
            request(server, "POST", url, {})
            self.assertTrue(stages.retrying.wait(5))
            during = request(server, "GET", url)[1]
            self.assertEqual(during["stage"], "voice")
            self.assertEqual(during["videoUrl"], first["videoUrl"])
            self.assertEqual(request(server, "GET", during["downloadUrl"])[0], 200)
            stages.release_retry.set()
            after = self.wait_state(server, url, "done")
            self.assertNotEqual(after["videoUrl"], first["videoUrl"])
            self.assertEqual(after["keptOriginal"], [])


class VoiceFallbackTest(unittest.TestCase):
    def test_hard_fit_deadline_keeps_checkpoint_without_fallback(self):
        from app.dub_jobs import VOICE_STAGE_TIMEOUT

        review = sample_review(ORIGINAL)
        dialect = "egyptian"
        turn = review["turns"][0]
        identity = source_identity(review, dialect)
        adapted = {**identity, "lines": [{**line_identity(turn), "text": "يلا", "issues": []}]}
        take = dict(turnId=turn["id"], speakerId=turn["speakerId"], start=turn["start"],
                    end=turn["end"], audioPath="screened.wav", duration=.5, provider="omnivoice",
                    checks=["fits_cue"])
        runtime = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None,
                              Path(sys.executable), "chatterbox")
        run = subprocess.run

        def voice_process(cmd, **kwargs):
            self.assertEqual(kwargs["timeout"], VOICE_STAGE_TIMEOUT)
            self.assertEqual(cmd[cmd.index("--stage-timeout") + 1], str(VOICE_STAGE_TIMEOUT))
            output = job / cmd[cmd.index("--output") + 1]
            (job / take["audioPath"]).write_bytes(b"screened take")
            manifest = dict(identity, takes=[take], failures=[])
            write_manifest(output.with_name("screened.json"), manifest, review, dialect, adapted, job)
            timing = job / ("timing-" + output.parent.name)
            timing.mkdir()
            (timing / "partial.wav").touch()
            try:
                run([sys.executable, "-c", """
from time import perf_counter, sleep
from unittest.mock import patch
from app.voice.__main__ import fit_screened_takes
with patch("app.timing.fit.fit_timing", side_effect=lambda *a, **kw: sleep(10)):
    fit_screened_takes(None, {}, {}, deadline=perf_counter() + .2, hard_stop=True)
"""], timeout=5, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as error:
                self.assertEqual(error.returncode, -signal.SIGALRM)
                raise
            self.fail("The blocked fit was not terminated")

        with tempfile.TemporaryDirectory() as tmp, patch("app.dub_jobs.subprocess.run", side_effect=voice_process):
            job = Path(tmp)
            result = runtime.voice(job, job / "source.wav", review, dialect, adapted)
            self.assertEqual(result["takes"], [take])
            self.assertEqual(list(job.glob("timing-*")), [])

    def run_voice(self, fallback_python, fail_on):
        return self.run_voice_with(Path(sys.executable), fallback_python, fail_on)

    def run_voice_with(self, primary_python, fallback_python, fail_on, before=None):
        review = sample_review(ORIGINAL)
        turns = review["turns"]
        turns.extend({**turns[0], "id": f"turn-{i}", "start": i * 3, "end": i * 3 + 2} for i in (2, 3))
        dialect = "saudi"
        identity = source_identity(review, dialect)
        adapted = {**identity, "lines": [{**line_identity(turn), "text": "يلا", "issues": []} for turn in turns]}
        runtime = LocalStages(primary_python, "omnivoice", Path(sys.executable), None,
                              fallback_python, "chatterbox")
        calls = []

        def screen(python, stage, job, review_path, requested_dialect, adaptation, *options, timeout):
            provider = options[options.index("--provider") + 1]
            if before:
                before(provider)
            pending = json.loads(adaptation.read_text())
            lines = confirmed_lines(pending, review, requested_dialect)
            calls.append((provider, list(lines)))
            takes, failures = [], []
            for turn_id, line in lines.items():
                who = {"turnId": turn_id, "speakerId": line["speakerId"]}
                if turn_id in fail_on.get(provider, ()):
                    failures.append({**who, "attempts": 3, "reason": "Ending unconfirmed."})
                else:
                    path = f"{provider}-{turn_id}.wav"
                    (job / path).write_bytes(b"x")
                    takes.append({**who, "start": line["start"], "end": line["end"], "audioPath": path,
                                  "duration": 1, "provider": provider, "checks": ["fits_cue"]})
            output = options[options.index("--output") + 1]
            write_manifest(job / output, {**identity, "takes": takes, "failures": failures},
                           review, dialect, pending, job)

        with tempfile.TemporaryDirectory() as tmp, patch.object(LocalStages, "run", side_effect=screen):
            result = runtime.voice(Path(tmp), Path(tmp) / "source.wav", review, dialect, adapted)
        return calls, result

    def test_lines_the_first_model_fails_go_to_the_second_model_only(self):
        calls, result = self.run_voice(Path(sys.executable), {"omnivoice": {"turn-3"}})
        self.assertEqual(calls, [("omnivoice", ["turn-1", "turn-2", "turn-3"]), ("chatterbox", ["turn-3"])])
        self.assertEqual([(t["turnId"], t["provider"]) for t in result["takes"]],
                         [("turn-1", "omnivoice"), ("turn-2", "omnivoice"), ("turn-3", "chatterbox")])
        self.assertEqual(result["failures"], [])

    def test_a_line_both_models_fail_stays_a_failure(self):
        calls, result = self.run_voice(Path(sys.executable), {"omnivoice": {"turn-3"}, "chatterbox": {"turn-3"}})
        self.assertEqual(len(calls), 2)
        self.assertEqual([row["turnId"] for row in result["failures"]], ["turn-3"])

    def test_a_missing_second_model_is_skipped(self):
        calls, result = self.run_voice(Path("/missing/python"), {"omnivoice": {"turn-3"}})
        self.assertEqual([provider for provider, _ in calls], ["omnivoice"])
        self.assertEqual([row["turnId"] for row in result["failures"]], ["turn-3"])

    def test_a_missing_first_model_sends_every_line_to_the_installed_one(self):
        runtime_calls, result = self.run_voice_with(Path("/missing/python"), Path(sys.executable), {})
        self.assertEqual([provider for provider, _ in runtime_calls], ["chatterbox"])
        self.assertEqual([t["provider"] for t in result["takes"]], ["chatterbox"] * 3)

    def test_a_fallback_launch_error_keeps_the_first_models_takes(self):
        def broken(provider):
            if provider == "chatterbox":
                raise PermissionError("not executable")
        calls, result = self.run_voice_with(Path(sys.executable), Path(sys.executable),
                                            {"omnivoice": {"turn-2", "turn-3"}}, before=broken)
        self.assertEqual([t["turnId"] for t in result["takes"]], ["turn-1"])
        self.assertEqual([row["turnId"] for row in result["failures"]], ["turn-2", "turn-3"])


class DubItTest(unittest.TestCase):
    """Dub it runs from an unapproved draft to finished dubs with no manual step."""

    def test_dub_it_cleans_approves_confirms_and_retries_through_the_server(self):
        stages = KeptOriginalStages()
        source = hashlib.sha256(ORIGINAL).hexdigest()
        draft = {"version": 1, "speakers": [{"id": "speaker-1", "name": "Speaker 1"}], "turns": [
            {"id": "turn-1", "speakerId": "speaker-1", "start": 2, "end": 4, "overlap": False,
             "speakerSuggested": True, "text": "Where are you?"},
            {"id": "turn-2", "speakerId": "speaker-1", "start": 4, "end": 4.1, "overlap": False,
             "speakerSuggested": True, "text": "Now"},
            {"id": "turn-3", "speakerId": None, "start": 4.1, "end": 6, "overlap": True,
             "speakerSuggested": False, "text": "Go."},
        ]}
        review = make_review(source, draft)
        route = f"/media/{UPLOAD_ID}/quick"
        with tempfile.TemporaryDirectory() as tmp, fixture_server(Path(tmp), stages, ORIGINAL, review=review) as server:
            self.assertEqual(request(server, "GET", route)[0], 404)
            self.assertEqual(request(server, "POST", route, {"dialects": ["klingon"]})[0], 400)
            status, started, _ = request(server, "POST", route, {"dialects": ["saudi", "egyptian"]})
            self.assertEqual(status, 202)
            self.assertEqual([run["dialect"] for run in started["dialects"]], ["saudi", "egyptian"])
            deadline = time.monotonic() + 10
            while (snapshot := request(server, "GET", route)[1])["running"]:
                self.assertLess(time.monotonic(), deadline, snapshot)
                time.sleep(0.05)
            self.assertEqual(snapshot["step"], "done", snapshot)
            for run in snapshot["dialects"]:
                self.assertEqual((run["step"], run["keptOriginal"]), ("done", []), run)
                self.assertEqual(request(server, "GET", run["videoUrl"])[0], 200)
            saved = read_json(Path(tmp) / "reviews" / (source + ".json"))
            self.assertTrue(saved["approved"])
            self.assertEqual([(t["start"], t["end"], t["speakerId"]) for t in saved["turns"]],
                             [(2, 4, "speaker-1"), (4, 6, "speaker-1")])
            # Saudi kept one line, then its single automatic retry voiced it.
            self.assertEqual([call[0] for call in stages.calls].count("voice"), 3)
            self.assertEqual(snapshot["speakers"], [{"id": "speaker-1", "name": "Speaker 1"}])
            self.assertEqual(snapshot["dialects"][1]["script"], [
                {"turnId": "turn-1", "speakerId": "speaker-1", "speaker": "Speaker 1",
                 "start": 2, "end": 4, "english": "Where are you?", "arabic": "وين رايح"},
                {"turnId": "turn-2", "speakerId": "speaker-1", "speaker": "Speaker 1",
                 "start": 4, "end": 6, "english": "Now Go.", "arabic": "وين رايح"},
            ])

    def test_dub_job_snapshot_includes_script_when_adapted(self):
        from app.dub_jobs import DubJob, script_lines
        review = sample_review(ORIGINAL)
        review["turns"].append({
            **review["turns"][0],
            "id": "turn-2",
            "start": 4.5,
            "end": 6.0,
            "text": "Right here.",
        })
        job = DubJob(Path("/tmp"), Path("/tmp"), "/media/u/dub/j", review, "egyptian", stage="done")
        self.assertNotIn("script", job.snapshot())
        # Single-path script_lines keeps review turn order and base keys even when adapted is partial/reordered.
        partial = {**source_identity(review, "egyptian"), "lines": [
            {**line_identity(review["turns"][1]), "text": "هنا.", "issues": []},
        ]}
        self.assertEqual(script_lines(review, partial), [
            {"turnId": "turn-1", "speakerId": "speaker-1", "speaker": "Speaker 1",
             "start": 2, "end": 4, "english": "Where are you going?", "arabic": ""},
            {"turnId": "turn-2", "speakerId": "speaker-1", "speaker": "Speaker 1",
             "start": 4.5, "end": 6.0, "english": "Right here.", "arabic": "هنا."},
        ])
        job.adapted = {**source_identity(review, "egyptian"), "lines": [
            {**line_identity(review["turns"][0]), "text": "رايح فين؟", "issues": []},
            {**line_identity(review["turns"][1]), "text": "هنا.", "issues": []},
        ]}
        self.assertEqual(job.snapshot()["script"], [
            {"turnId": "turn-1", "speakerId": "speaker-1", "speaker": "Speaker 1",
             "start": 2, "end": 4, "english": "Where are you going?", "arabic": "رايح فين؟"},
            {"turnId": "turn-2", "speakerId": "speaker-1", "speaker": "Speaker 1",
             "start": 4.5, "end": 6.0, "english": "Right here.", "arabic": "هنا."},
        ])


class ClipEndSlackTest(unittest.TestCase):
    def test_a_finished_mp4_milliseconds_shorter_than_the_last_cue_is_accepted(self):
        from app.dub_jobs import DubJob, DubJobs
        review = sample_review(ORIGINAL)
        review["turns"][-1]["end"] = 46.02
        with tempfile.TemporaryDirectory() as tmp:
            job = DubJob(Path(tmp), Path(tmp), "/x", review, "saudi")
            (Path(tmp) / "dubbed.mp4").write_bytes(OUTPUT)
            output = {**source_identity(review, "saudi"), "videoPath": "dubbed.mp4", "duration": 46.0}
            self.assertEqual(DubJobs.export_path(output, job), (Path(tmp) / "dubbed.mp4").resolve())
            with self.assertRaisesRegex(ValueError, "does not match"):
                DubJobs.export_path(dict(output, duration=45.5), job)
            # The last cue used the full 100 ms allowance and the mux trimmed 0.5 ms more.
            review["turns"][-1]["end"] = 46.1
            self.assertTrue(DubJobs.export_path(dict(output, duration=45.9995), job).is_file())
