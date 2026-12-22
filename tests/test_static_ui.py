"""Checks for the offline web UI assets and bundled fonts."""

import re
import shutil
import subprocess
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

from app.server import FONT_FILES, STATIC_FILES, IntakeServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "app" / "static"
SCREEN_STATE_TEST = REPO_ROOT / "tests" / "test_screen_state.js"
WEB_ASSET_SUFFIXES = {".html", ".css", ".js", ".svg"}
URL_PATTERN = re.compile(r"https?://", re.IGNORECASE)
FONT_URL_PATTERN = re.compile(r'url\(["\']?(/fonts/[^)"\']+)["\']?\)')


class StaticUiAssetsTest(unittest.TestCase):
    def test_no_static_web_asset_references_http_or_https(self):
        offenders = []
        for path in sorted(STATIC_DIR.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in WEB_ASSET_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8")
            if URL_PATTERN.search(text):
                offenders.append(str(path.relative_to(STATIC_DIR)))
        self.assertEqual(offenders, [], f"External URL found in static assets: {offenders}")

    def test_bundled_fonts_and_licenses_exist_and_are_served(self):
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        referenced = set(FONT_URL_PATTERN.findall(css))
        self.assertTrue(referenced, "Expected local @font-face /fonts/*.woff2 references in styles.css")
        self.assertEqual(referenced, set(FONT_FILES))

        fonts_dir = STATIC_DIR / "fonts"
        self.assertEqual(
            {path.name for path in fonts_dir.glob("*.woff2")},
            {Path(relative).name for relative, _ in FONT_FILES.values()},
            "Bundled woff2 files must match FONT_FILES with no unused fonts.",
        )
        for license_name in ("Inter-OFL.txt", "InstrumentSerif-OFL.txt", "IBMPlexSansArabic-OFL.txt"):
            self.assertTrue((fonts_dir / license_name).is_file(), f"Missing {license_name}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "uploads"
            work.mkdir()
            server = IntakeServer(0, work, None, root / "py", root / "cache", root / "reviews")
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                try:
                    for route in sorted(FONT_FILES):
                        conn.request("GET", route)
                        res = conn.getresponse()
                        body = res.read()
                        self.assertEqual(res.status, 200, route)
                        self.assertEqual(res.getheader("Content-Type"), "font/woff2", route)
                        self.assertEqual(body[:4], b"wOF2", route)
                finally:
                    conn.close()
            finally:
                server.shutdown()
                thread.join()
                server.server_close()

    def test_speaker_move_notice_names_previous_speaker(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        script = """
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const review = fs.readFileSync("app/static/review.js", "utf8");
const notice = vm.runInNewContext(
  review.slice(review.indexOf("function speakerCheckNotice"), review.indexOf("function showDraft"))
    + "speakerCheckNotice",
  { saving: false, document: { createElement: () => ({
    setAttribute() {}, addEventListener() {},
    append(separator, button) { this.textContent += separator + button.textContent; },
  }) } },
);
assert.equal(notice({ speakerId: "b", start: 1 }, { kind: "move", from: "a", to: "b" },
  [{ id: "a", name: "Speaker 1" }], true).textContent, "Moved from Speaker 1 · Undo");
"""
        result = subprocess.run([node, "-e", script], cwd=REPO_ROOT, capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_screen_state_module_is_served_and_node_tests_pass(self):
        self.assertIn("/screen-state.js", STATIC_FILES)
        self.assertTrue((STATIC_DIR / "screen-state.js").is_file())
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed; skipping JS screen-state tests")
        result = subprocess.run(
            [node, str(SCREEN_STATE_TEST)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)


if __name__ == "__main__":
    unittest.main()
