"""Checks for the offline web UI assets and bundled fonts."""

import re
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

from app.server import FONT_FILES, IntakeServer

STATIC_DIR = Path(__file__).resolve().parents[1] / "app" / "static"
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


if __name__ == "__main__":
    unittest.main()
