import json
import tempfile
import unittest
import wave
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from app.server import IntakeServer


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


if __name__ == "__main__":
    unittest.main()
