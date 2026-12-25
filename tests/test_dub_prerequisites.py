"""The shorter-wording judge (#161) asks QWEN35_MODEL, so a dub needs that model installed before it starts.

A fake Ollama server stands in for the real one, so the app's own request and error handling runs.
"""

import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from app.dialect import local
from app.dialect.local import DEFAULT_MODEL, QWEN35_MODEL
from app.dub_jobs import LocalStages
from app.review import save_review
from app.server import IntakeServer
from tests.test_dub_flow import ORIGINAL, UPLOAD_ID, request, sample_review

PULL_QWEN = f"ollama pull {QWEN35_MODEL}"
DUB = {"dialect": "egyptian", "reviewRevision": 1}


class FakeOllama(ThreadingHTTPServer):
    """Lists `installed` on /api/tags and, like Ollama, answers HTTP 404 for a chat with a model it lacks."""

    def __init__(self, installed):
        self.installed = set(installed)
        super().__init__(("127.0.0.1", 0), FakeOllamaHandler)


class FakeOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/api/tags":
            return self.reply(404, {"error": "not found"})
        self.reply(200, {"models": [{"name": name, "model": name} for name in sorted(self.server.installed)]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if payload["model"] not in self.server.installed:
            return self.reply(404, {"error": f"model '{payload['model']}' not found"})
        self.reply(200, {"done_reason": "stop", "message": {"content": json.dumps({"complete": True})}})


@contextmanager
def ollama(installed):
    """Point the app at a fake Ollama with `installed` models for the duration."""
    server = FakeOllama(installed)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with patch.object(local, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}/api/"):
            yield server
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


@contextmanager
def ollama_stopped():
    """Point the app at a port where nothing answers."""
    with ollama(()) as server:
        port = server.server_port
    with patch.object(local, "OLLAMA_URL", f"http://127.0.0.1:{port}/api/"):
        yield


def local_stages():
    return LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None)


@contextmanager
def dub_server(directory):
    """The real server and dub jobs, with LocalStages and an approved review ready to dub."""
    work = directory / "uploads"
    upload = work / UPLOAD_ID
    upload.mkdir(parents=True)
    (upload / "original.mp4").write_bytes(ORIGINAL)
    (upload / "analysis.wav").touch()
    review = sample_review(ORIGINAL)
    (upload / "sha256").write_text(review["sourceId"])
    reviews = directory / "reviews"
    save_review(reviews / (review["sourceId"] + ".json"), review)
    with IntakeServer(0, work, None, directory / "python", directory / "cache", reviews,
                      dub_stages=local_stages()) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def job_folders(server):
    return [path for path in (server.work_dir / UPLOAD_ID).iterdir() if path.is_dir()]


class DubPrerequisiteTests(unittest.TestCase):
    def wait_failed(self, server, url):
        for _ in range(250):
            body = request(server, "GET", url)[1]
            if body["stage"] == "failed":
                return body
            Event().wait(.02)
        self.fail(f"The dub did not fail: {body}")

    def test_the_server_setup_check_lists_the_missing_judge_model_with_its_pull_command(self):
        with tempfile.TemporaryDirectory() as folder, dub_server(Path(folder)) as server:
            with ollama({DEFAULT_MODEL}):
                problems = server.setup_problems()
                self.assertTrue(any(PULL_QWEN in problem for problem in problems), problems)
            with ollama({DEFAULT_MODEL, QWEN35_MODEL}):
                self.assertFalse(any("ollama" in problem.lower() for problem in server.setup_problems()))
            with ollama_stopped():
                self.assertTrue(any("Ollama could not answer" in problem for problem in server.setup_problems()))

    def test_jais_installed_but_the_judge_missing_refuses_the_dub_before_any_line_is_translated(self):
        # The reviewer's probe: Jais would answer مش دلوقتي, but without the judge the shorter wording could
        # not be adopted and the line would fall back to English at voice time. The dub must not start.
        with tempfile.TemporaryDirectory() as folder, dub_server(Path(folder)) as server, \
                ollama({DEFAULT_MODEL}), patch.object(LocalStages, "adapt") as adapt:
            status, body, _ = request(server, "POST", f"/media/{UPLOAD_ID}/dub", DUB)
            self.assertEqual(status, 503)
            self.assertIn(PULL_QWEN, body["error"])
            status, body, _ = request(server, "POST", f"/media/{UPLOAD_ID}/quick", {"dialects": ["egyptian"]})
            self.assertEqual(status, 503, "Dub it refuses too, before analysing or translating")
            self.assertIn(PULL_QWEN, body["error"])
            adapt.assert_not_called()
            self.assertEqual(job_folders(server), [], "no dub job was created")

    def test_the_dub_starts_once_the_judge_is_pulled_and_a_retry_checks_again(self):
        with tempfile.TemporaryDirectory() as folder, dub_server(Path(folder)) as server, \
                ollama({DEFAULT_MODEL, QWEN35_MODEL}) as models, \
                patch.object(LocalStages, "adapt", side_effect=ValueError("Jais stopped.")) as adapt:
            status, body, _ = request(server, "POST", f"/media/{UPLOAD_ID}/dub", DUB)
            self.assertEqual(status, 202)
            url = body["statusUrl"]
            self.assertEqual(self.wait_failed(server, url)["error"], "Jais stopped.")
            self.assertEqual(adapt.call_count, 1)
            models.installed.discard(QWEN35_MODEL)
            status, body, _ = request(server, "POST", url, {})
            self.assertEqual(status, 503, "translating again needs the judge too")
            self.assertIn(PULL_QWEN, body["error"])
            self.assertEqual(adapt.call_count, 1)

    def test_a_dub_does_not_start_when_ollama_is_not_running(self):
        with tempfile.TemporaryDirectory() as folder, dub_server(Path(folder)) as server, ollama_stopped():
            status, body, _ = request(server, "POST", f"/media/{UPLOAD_ID}/dub", DUB)
        self.assertEqual(status, 503)
        self.assertIn("Ollama could not answer", body["error"])

    def test_a_chat_with_a_missing_model_names_the_same_pull_command(self):
        with ollama({DEFAULT_MODEL}), self.assertRaises(ValueError) as raised:
            local.request_ollama("chat", {"model": QWEN35_MODEL, "messages": []})
        self.assertIn(PULL_QWEN, str(raised.exception))


if __name__ == "__main__":
    unittest.main()
