from contextlib import redirect_stderr
from io import StringIO
import json
import subprocess
import tempfile
import unittest
import wave
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from app.server import SEED_VC_DIR, IntakeServer


def write_analysis_wav(path, seconds=30):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(round(seconds * 16000) * 2))


class UploadWarningTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "uploads"
        self.work.mkdir()
        self.reviews = self.root / "reviews"
        self.python = self.root / "analysis-python"
        self.python.write_text("#!/bin/sh\n")
        self.cache = self.root / "model-cache"
        self.cache.mkdir()
        self.server = IntakeServer(0, self.work, None, self.python, self.cache, self.reviews)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def upload(self, name="clip.mp4"):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            connection.request("POST", f"/upload?name={name}", b"video-bytes",
                               {"Content-Type": "application/octet-stream"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def analyze(self, url):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            connection.request("POST", url, b"", {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def extract(self, original, analysis, probe):
        write_analysis_wav(analysis)
        return 30.0

    def test_fresh_upload_reports_missing_sortformer_runtime(self):
        with patch("app.server.extract_audio", side_effect=self.extract), \
             patch("app.server.sortformer_ready", return_value=False):
            status, body = self.upload()

        self.assertEqual(status, 201)
        self.assertIn("Sortformer", body["warning"])
        self.assertIn("install-sortformer.sh", body["warning"])
        self.assertIn("analysisUrl", body)

    def test_fresh_upload_with_runtime_has_no_warning(self):
        with patch("app.server.extract_audio", side_effect=self.extract), \
             patch("app.server.sortformer_ready", return_value=True):
            status, body = self.upload()

        self.assertEqual(status, 201)
        self.assertNotIn("warning", body)

    def test_clean_setup_reports_both_prerequisites_and_sortformer_install(self):
        self.python.unlink()
        for entry in self.cache.iterdir():
            entry.unlink()
        self.cache.rmdir()

        with patch("app.server.extract_audio", side_effect=self.extract), \
             patch("app.server.sortformer_ready", return_value=False):
            status, body = self.upload()

        self.assertEqual(status, 201)
        warning = body["warning"]
        self.assertIn("analysis runtime", warning)
        self.assertIn("model cache", warning)
        self.assertIn("Sortformer", warning)
        self.assertIn("install-sortformer.sh", warning)

        status, body = self.analyze(body["analysisUrl"])
        self.assertEqual(status, 503)
        self.assertIn("analysis runtime", body["error"])
        self.assertIn("model cache", body["error"])
        self.assertIn("Sortformer", body["error"])
        self.assertIn("install-sortformer.sh", body["error"])


class UploadDeadlineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "uploads"
        self.work.mkdir()
        self.reviews = self.root / "reviews"
        self.python = self.root / "analysis-python"
        self.python.write_text("#!/bin/sh\n")
        self.cache = self.root / "model-cache"
        self.cache.mkdir()
        self.server = IntakeServer(0, self.work, None, self.python, self.cache, self.reviews)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def prepare_upload(self, seconds):
        upload_id = f"{seconds:032d}"
        working = self.work / upload_id
        working.mkdir()
        (working / "sha256").write_text(upload_id)
        write_analysis_wav(working / "analysis.wav", seconds)
        return upload_id

    def run_analysis(self, upload_id, behavior):
        seen = []

        def fake_run(argv, **kwargs):
            seen.append(kwargs["timeout"])
            return behavior()

        with patch("app.server.subprocess.run", side_effect=fake_run):
            status, body = self.request_analysis(upload_id)
        return status, body, seen

    def request_analysis(self, upload_id):
        url = f"/media/{upload_id}/analyze"
        with patch("app.server.sortformer_ready", return_value=True):
            connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
            try:
                connection.request("POST", url, b"", {"Content-Type": "application/json"})
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()

    def test_analysis_child_gets_the_seed_vc_setting(self):
        upload = self.prepare_upload(1)
        argv = []

        def fake_run(command, **kwargs):
            argv.extend(command)
            return subprocess.CompletedProcess([], 0, b'{"version": 1, "speakers": [], "turns": []}', b"")

        with patch("app.server.subprocess.run", side_effect=fake_run):
            self.request_analysis(upload)
        self.assertEqual(argv[argv.index("--seed-vc") + 1], SEED_VC_DIR)

    def test_deadline_scales_with_audio_length(self):
        short = self.prepare_upload(30)
        long = self.prepare_upload(60)

        def ok():
            return subprocess.CompletedProcess([], 0, b'{"version": 1, "speakers": [], "turns": []}', b"")

        _, _, short_seen = self.run_analysis(short, ok)
        _, _, long_seen = self.run_analysis(long, ok)

        self.assertEqual(short_seen, [180.0])
        self.assertGreater(long_seen[0], short_seen[0])
        self.assertGreater(long_seen[0], 180)

    def test_speaker_check_warning_reaches_server_log(self):
        upload = self.prepare_upload(1)
        log = StringIO()
        with redirect_stderr(log):
            status, _ = self.run_analyzer_child(
                upload,
                'import logging; '
                'logging.getLogger("speaker_check").warning("Speaker check skipped: missing weights"); '
                'print("unrelated child output", file=sys.stderr); '
                'analyze.analyze = lambda path, cache, seed_vc: {"version": 1, "speakers": [], "turns": []}; ',
            )
        self.assertEqual(status, 200)
        self.assertIn("Speaker check skipped: missing weights", log.getvalue())
        self.assertNotIn("unrelated child output", log.getvalue())

    def test_inner_timeout_surfaces_as_timeout(self):
        upload = self.prepare_upload(60)

        def timed_out():
            raise subprocess.TimeoutExpired(["analyze.py"], 240)

        status, body, _ = self.run_analysis(upload, timed_out)

        self.assertEqual(status, 504)
        self.assertIn("timed out", body["error"])

    def run_analyzer_child(self, upload_id, setup):
        repo = Path(__file__).resolve().parents[1]
        self.python.write_text(
            "#!/bin/sh\n"
            f"exec python3 -B -c 'import sys; sys.path.insert(0, \"{repo}\"); "
            "sys.argv = [\"analyze.py\", \"analysis.wav\", \"--cache\", \"cache\", \"--seed-vc\", \"seed-vc\"]; "
            "from app import analyze; "
            f"{setup}"
            "analyze.main()'\n"
        )
        self.python.chmod(0o755)
        return self.request_analysis(upload_id)

    def test_child_sortformer_timeout_surfaces_as_timeout(self):
        upload = self.prepare_upload(60)
        status, body = self.run_analyzer_child(
            upload,
            "from app.sortformer import SortformerTimeout; "
            "analyze.analyze = lambda path, cache, seed_vc: (_ for _ in ()).throw("
            "SortformerTimeout(\"NVIDIA Sortformer ran out of time.\")); ",
        )
        self.assertEqual(status, 504)
        self.assertIn("timed out", body["error"])

    def test_unreliable_transcript_surfaces_a_safe_reason_without_caching(self):
        upload = self.prepare_upload(1)
        status, body = self.run_analyzer_child(
            upload,
            "print(\"private dialogue\", file=sys.stderr); "
            "analyze.analyze = lambda path, cache, seed_vc: analyze.transcribe_words("
            "lambda samples: analyze.Heard([{\"text\": \"private dialogue\", \"timestamp\": (0, 1)}], True), "
            "bytes(analyze.SAMPLE_RATE), []); ",
        )
        self.assertEqual(body["error"], "The speech could not be transcribed reliably.")
        self.assertEqual(status, 422)
        self.assertFalse((self.work / upload / "draft.json").exists())


if __name__ == "__main__":
    unittest.main()
