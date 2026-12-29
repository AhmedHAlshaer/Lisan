"""Loopback-only MP4 intake and preview for Language Converter."""

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

if __package__:
    from .review import ReviewError, apply_edit, make_review, parse_edit, read_json, save_review
else:
    from review import ReviewError, apply_edit, make_review, parse_edit, read_json, save_review
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.dub_jobs import ORIGINAL_NAME, DubError, DubJobs, LocalStages
from app.gender_model import readiness as gender_readiness
from app.pacing import save_media_end
from app.one_click import QuickDubs, clean_and_approve
from app.analyze import UNRELIABLE_TRANSCRIPT_EXIT, analysis_timeout
from app.sortformer import SORTFORMER_TIMEOUT_EXIT, ready as sortformer_ready

APP_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
BLOCK_BYTES = 64 * 1024
MEDIA_ROUTE = re.compile(r"/media/([0-9a-f]{32})/" + re.escape(ORIGINAL_NAME))
ANALYSIS_ROUTE = re.compile(r"/media/([0-9a-f]{32})/analyze")
REVIEW_ROUTE = re.compile(r"/media/([0-9a-f]{32})/review")
QUICK_ROUTE = re.compile(r"/media/([0-9a-f]{32})/quick")
DUB_ROUTE = re.compile(r"/media/([0-9a-f]{32})/dub(?:/([0-9a-f]{32})(?:/(preview|download))?)?")
DATA_DIR = Path.home() / "Library/Application Support/Language Converter"
VOICE_TEST_DIR = DATA_DIR / "Voice Test"
SEED_VC_DIR = VOICE_TEST_DIR / "seed-vc-src"
BYTE_RANGE = re.compile(r"bytes=(\d{0,20})-(\d{0,20})")
FONT_FILES = {
    f"/fonts/{name}": (f"fonts/{name}", "font/woff2")
    for name in (
        "InterVariable.woff2",
        "InstrumentSerif-Italic.woff2",
        "IBMPlexSansArabic-Regular.woff2",
        "IBMPlexSansArabic-Medium.woff2",
        "IBMPlexSansArabic-SemiBold.woff2",
    )
}
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/upload.js": ("upload.js", "text/javascript; charset=utf-8"),
    "/screen-state.js": ("screen-state.js", "text/javascript; charset=utf-8"),
    "/review.js": ("review.js", "text/javascript; charset=utf-8"),
    "/dub.js": ("dub.js", "text/javascript; charset=utf-8"),
    "/dub.css": ("dub.css", "text/css; charset=utf-8"),
    "/quick.js": ("quick.js", "text/javascript; charset=utf-8"),
    **FONT_FILES,
}


class UploadError(Exception):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def extract_audio(original, analysis, probe):
    try:
        metadata = json.loads(subprocess.run(
            [probe, original], capture_output=True, check=True, timeout=20,
        ).stdout)
    except subprocess.TimeoutExpired as error:
        raise UploadError("Reading this video took too long. Try another MP4.") from error
    except (subprocess.CalledProcessError, ValueError) as error:
        raise UploadError("This MP4 could not be read. Try exporting it again.") from error

    if not metadata["hasVideo"]:
        raise UploadError("This MP4 has no video track.")
    if not metadata["hasAudio"]:
        raise UploadError("This MP4 has no audio track. Choose a clip with dialogue.")
    duration = metadata["duration"]
    if duration is None or not 30 <= round(duration, 2) <= 60:
        raise UploadError("Choose an MP4 between 30 and 60 seconds long.")

    try:
        subprocess.run(
            ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
             "--mix", original, analysis],
            capture_output=True, check=True, timeout=30,
        )
        with wave.open(str(analysis)) as track:
            if (track.getnchannels(), track.getframerate(), track.getsampwidth()) != (1, 16000, 2):
                raise wave.Error("Unexpected analysis format")
            if track.getnframes() == 0:
                raise wave.Error("Empty analysis audio")
    except (subprocess.SubprocessError, OSError, wave.Error, EOFError) as error:
        raise UploadError("The audio could not be extracted. Try exporting the clip with AAC audio.") from error
    return duration


def byte_bounds(header, size):
    match = BYTE_RANGE.fullmatch(header)
    if not match or not any(match.groups()):
        raise ValueError("Unsupported byte range")
    start, end = match.groups()
    if not start:
        suffix = int(end)
        if suffix == 0:
            raise ValueError("Empty byte range")
        return max(0, size - suffix), size - 1
    first = int(start)
    last = min(int(end), size - 1) if end else size - 1
    if first > last:
        raise ValueError("Range outside the file")
    return first, last


class IntakeServer(ThreadingHTTPServer):
    def __init__(self, port, work_dir, probe, analysis_python, model_cache, review_dir, *, dub_stages=None,
                 seed_vc=SEED_VC_DIR):
        self.work_dir = work_dir
        self.seed_vc = seed_vc
        self.probe = probe
        self.analysis_python = analysis_python
        self.model_cache = model_cache
        self.review_dir = review_dir
        self.review_lock = Lock()
        self.analysis_lock = Lock()
        self.dub_jobs = DubJobs(work_dir, review_dir, dub_stages)
        self.quick_dubs = QuickDubs(self.dub_jobs, self.prepare_quick_dub, self.approved_revision,
                                    names_of=self.known_names)
        super().__init__(("127.0.0.1", port), IntakeHandler)

    def analysis_unavailable_reason(self):
        missing = []
        if not self.analysis_python.is_file():
            missing.append("the analysis runtime")
        if not self.model_cache.is_dir():
            missing.append("the model cache")
        if not sortformer_ready():
            missing.append("NVIDIA Sortformer (run tools/install-sortformer.sh on this Mac)")
        if not missing:
            return None
        return "The local speech models are unavailable. Check " + ", ".join(missing) + "."

    def setup_problems(self):
        """What this machine still needs before a clip can be analyzed and dubbed, each with its fix."""
        return [reason for reason in (self.analysis_unavailable_reason(), self.dub_jobs.unavailable_reason())
                if reason is not None]

    def analyze_upload(self, upload_id):
        working = self.work_dir / upload_id
        audio = working / "analysis.wav"
        cached = working / "draft.json"
        if not audio.is_file():
            raise UploadError("Prepare the video again before analyzing it.", HTTPStatus.NOT_FOUND)
        saved = self.review_path(working)
        if saved.is_file():
            review = read_json(saved)
            if "originalDraft" in review:
                return review
        if cached.is_file():
            return self.review_from_draft(saved, read_json(cached))
        if not self.analysis_lock.acquire(blocking=False):
            raise UploadError("Another clip is being analyzed. Try again when it finishes.", HTTPStatus.CONFLICT)
        try:
            if cached.is_file():
                return self.review_from_draft(saved, read_json(cached))
            reason = self.analysis_unavailable_reason()
            if reason is not None:
                raise UploadError(reason, HTTPStatus.SERVICE_UNAVAILABLE)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1")
            with wave.open(str(audio)) as track:
                deadline = analysis_timeout(track.getnframes() / track.getframerate())
            process = subprocess.run(
                [self.analysis_python, "-B", APP_DIR / "analyze.py", audio,
                 "--cache", self.model_cache, "--seed-vc", self.seed_vc],
                capture_output=True, check=True, timeout=deadline, env=env,
            )
            for line in process.stderr.splitlines():
                if line.startswith((b"Speaker check skipped: ", b"WARNING:speaker_check:Speaker check skipped: ")):
                    print(line.decode(errors="replace"), file=sys.stderr)
            result = json.loads(process.stdout)
            temporary = working / "draft.json.tmp"
            temporary.write_bytes(process.stdout)
            temporary.replace(cached)
            return self.review_from_draft(saved, result)
        except subprocess.TimeoutExpired as error:
            raise UploadError("Dialogue analysis timed out. Try analyzing again.",
                              HTTPStatus.GATEWAY_TIMEOUT) from error
        except subprocess.CalledProcessError as error:
            if error.returncode == SORTFORMER_TIMEOUT_EXIT:
                raise UploadError("Dialogue analysis timed out. Try analyzing again.",
                                  HTTPStatus.GATEWAY_TIMEOUT) from error
            if error.returncode == UNRELIABLE_TRANSCRIPT_EXIT:
                raise UploadError("The speech could not be transcribed reliably.",
                                  HTTPStatus.UNPROCESSABLE_ENTITY) from error
            raise UploadError("Dialogue analysis failed. Check that the local speech models are available and retry.",
                              HTTPStatus.SERVICE_UNAVAILABLE) from error
        except ValueError as error:
            raise UploadError("Dialogue analysis failed. Check that the local speech models are available and retry.",
                              HTTPStatus.SERVICE_UNAVAILABLE) from error
        finally:
            self.analysis_lock.release()

    def review_from_draft(self, saved, draft):
        with self.review_lock:
            if not saved.is_file():
                return make_review(saved.stem, draft)
            prior = read_json(saved)
            if "originalDraft" in prior:
                return prior
            review = make_review(saved.stem, draft, edited=prior)
            save_review(saved, review)
            return review

    def review_path(self, working):
        if not (working / "sha256").is_file():
            raise UploadError("Prepare the video again before reviewing it.", HTTPStatus.NOT_FOUND)
        return self.review_dir / ((working / "sha256").read_text() + ".json")

    def known_names(self, upload_id):
        stages = self.dub_jobs.stages
        if not hasattr(stages, "known_names"):
            return {}
        try:
            saved = self.review_path(self.work_dir / upload_id)
            return stages.known_names(read_json(saved)) if saved.is_file() else {}
        except (UploadError, OSError, ValueError):
            return {}

    def approved_revision(self, upload_id):
        try:
            return self.dub_jobs.approved_review(self.work_dir / upload_id)["revision"]
        except (DubError, OSError, ValueError):
            return None

    def prepare_quick_dub(self, upload_id):
        """Analyze when needed, then clean and approve the saved review for Dub it."""
        working = self.work_dir / upload_id
        try:
            draft = self.analyze_upload(upload_id)
        except UploadError as error:
            raise DubError(str(error), error.status) from error
        saved = self.review_path(working)
        with self.review_lock:
            review = read_json(saved) if saved.is_file() else draft
            if "originalDraft" not in review:
                raise DubError("Restore the original draft in Edit before using Dub it.", HTTPStatus.CONFLICT)
            if clean_and_approve(review):
                save_review(saved, review)
        return review


class IntakeHandler(BaseHTTPRequestHandler):
    timeout = 30

    @property
    def local_hosts(self):
        port = self.server.server_port
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def check_host(self):
        if self.headers.get("Host") in self.local_hosts:
            return True
        self.send_error(HTTPStatus.FORBIDDEN)
        return False

    def do_GET(self):
        if self.check_host():
            self.serve_resource()

    def do_HEAD(self):
        self.do_GET()

    def serve_resource(self):
        route = urlsplit(self.path).path
        if route in STATIC_FILES:
            name, content_type = STATIC_FILES[route]
            data = (APP_DIR / "static" / name).read_bytes()
            self.send_content(HTTPStatus.OK, content_type, data)
            return
        quick = QUICK_ROUTE.fullmatch(route)
        if quick:
            try:
                self.send_json(HTTPStatus.OK, self.server.quick_dubs.get(quick[1]))
            except DubError as error:
                self.send_json(error.status, {"error": str(error)})
            return
        dub = DUB_ROUTE.fullmatch(route)
        if dub and dub[2]:
            try:
                result = self.server.dub_jobs.get(dub[1], dub[2], video=bool(dub[3]))
                if dub[3]:
                    self.serve_video(result, download=dub[3] == "download")
                else:
                    self.send_json(HTTPStatus.OK, result)
            except DubError as error:
                self.send_json(error.status, {"error": str(error)})
            except OSError:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "The dub could not be read."})
            return
        match = MEDIA_ROUTE.fullmatch(route)
        if match:
            original = self.server.work_dir / match[1] / ORIGINAL_NAME
            if original.is_file():
                self.serve_video(original)
                return
        self.send_error(HTTPStatus.NOT_FOUND)

    def serve_video(self, path, *, download=False):
        size = path.stat().st_size
        header = self.headers.get("Range")
        first, last = 0, size - 1
        if header is not None:
            try:
                first, last = byte_bounds(header, size)
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if header else HTTPStatus.OK)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Accept-Ranges", "bytes")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="dubbed.mp4"')
        self.send_header("Content-Length", str(last - first + 1))
        if header:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as video:
            video.seek(first)
            remaining = last - first + 1
            try:
                while remaining:
                    block = video.read(min(BLOCK_BYTES, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError):
                # Browsers may cancel a range request when the viewer seeks.
                pass

    def do_POST(self):
        if not self.check_host():
            return
        route = urlsplit(self.path)
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host')}":
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            match = ANALYSIS_ROUTE.fullmatch(route.path)
            review = REVIEW_ROUTE.fullmatch(route.path)
            dub = DUB_ROUTE.fullmatch(route.path)
            quick = QUICK_ROUTE.fullmatch(route.path)
            if quick:
                if not (self.server.work_dir / quick[1] / "analysis.wav").is_file():
                    raise DubError("Prepare the video again before dubbing it.", HTTPStatus.NOT_FOUND)
                result = self.server.quick_dubs.start(quick[1], self.read_dub_request())
                status = HTTPStatus.ACCEPTED
            elif dub and not dub[3]:
                data = self.read_dub_request()
                if dub[2]:
                    status, result = self.server.dub_jobs.update(dub[1], dub[2], data)
                else:
                    result = self.server.dub_jobs.start(dub[1], data)
                    status = HTTPStatus.ACCEPTED
            elif match:
                result = self.analyze_upload(match[1])
                status = HTTPStatus.OK
            elif review:
                result = self.edit_review(review[1])
                status = HTTPStatus.OK
            elif route.path == "/upload":
                result = self.receive_upload(parse_qs(route.query).get("name", [""])[0])
                status = HTTPStatus.CREATED
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
        except (UploadError, DubError) as error:
            self.send_json(error.status, {"error": str(error)})
        except OSError:
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": "The local request could not finish. Try again.",
            })
        else:
            self.send_json(status, result)

    def read_dub_request(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 8192:
                raise ValueError()
            data = parse_edit(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError()
            return data
        except ValueError as error:
            raise DubError("The dub request could not be read.") from error

    def analyze_upload(self, upload_id):
        return self.server.analyze_upload(upload_id)

    def review_path(self, working):
        return self.server.review_path(working)

    def edit_review(self, upload_id):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 8192:
                raise ValueError()
            edit = parse_edit(self.rfile.read(length))
        except ValueError as error:
            raise UploadError("The review edit could not be read.") from error

        working = self.server.work_dir / upload_id
        saved = self.review_path(working)
        with self.server.review_lock:
            cached = working / "draft.json"
            if saved.is_file():
                review = read_json(saved)
                if "originalDraft" not in review:
                    raise UploadError("Restore the original draft before editing.", HTTPStatus.CONFLICT)
            elif cached.is_file():
                review = make_review(saved.stem, read_json(cached))
            else:
                raise UploadError("Analyze dialogue before reviewing it.", HTTPStatus.CONFLICT)
            duration = None
            if isinstance(edit, dict) and {"start", "end"} <= edit.keys():
                try:
                    with wave.open(str(working / "analysis.wav"), "rb") as audio:
                        duration = audio.getnframes() / audio.getframerate()
                except (OSError, wave.Error, EOFError) as error:
                    raise UploadError("Prepare the video again before editing timing.",
                                      HTTPStatus.CONFLICT) from error
            try:
                apply_edit(review, edit, duration=duration)
            except ReviewError as error:
                status = HTTPStatus.CONFLICT if error.conflict else HTTPStatus.BAD_REQUEST
                raise UploadError(str(error), status) from error
            save_review(saved, review)
        return review

    def receive_upload(self, name):
        if not name.lower().endswith(".mp4"):
            raise UploadError("Choose an MP4 file.")
        try:
            remaining = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise UploadError("The upload could not be read. Try selecting the file again.") from error
        if remaining <= 0:
            raise UploadError("The file is empty. Choose a different MP4.")
        if remaining > MAX_UPLOAD_BYTES:
            raise UploadError("Choose an MP4 under 150 MB.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)

        upload_id = uuid.uuid4().hex
        digest = hashlib.sha256()
        with tempfile.TemporaryDirectory(prefix="upload-", dir=self.server.work_dir) as staging:
            working = Path(staging)
            original = working / ORIGINAL_NAME
            with original.open("wb") as stream:
                while remaining:
                    block = self.rfile.read(min(BLOCK_BYTES, remaining))
                    if not block:
                        raise UploadError("The upload was incomplete. Try again.")
                    stream.write(block)
                    digest.update(block)
                    remaining -= len(block)
            duration = extract_audio(original, working / "analysis.wav", self.server.probe)
            save_media_end(working, duration)  # the video's own end; its audio track may stop sooner
            (working / "sha256").write_text(digest.hexdigest())
            saved = self.review_path(working)
            review = read_json(saved) if saved.is_file() else None
            warning = None if review is not None else self.server.analysis_unavailable_reason()
            working.rename(self.server.work_dir / upload_id)
        return {
            "name": name, "duration": round(duration, 2), "videoUrl": f"/media/{upload_id}/{ORIGINAL_NAME}",
            "analysisUrl": f"/media/{upload_id}/analyze",
            "reviewUrl": f"/media/{upload_id}/review", "savedReview": review,
            "dubUrl": f"/media/{upload_id}/dub", "quickUrl": f"/media/{upload_id}/quick",
            **({"warning": warning} if warning else {}),
        }

    def send_json(self, status, contents):
        self.send_content(status, "application/json; charset=utf-8", json.dumps(contents).encode())

    def send_content(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--analysis-python", type=Path, default=VOICE_TEST_DIR / "omnivoice-venv/bin/python")
    parser.add_argument("--model-cache", type=Path, default=VOICE_TEST_DIR / "hf-cache/hub")
    parser.add_argument("--review-dir", type=Path, default=DATA_DIR / "Reviews")
    parser.add_argument("--seed-vc", type=Path, default=SEED_VC_DIR,
                        help="the Seed-VC checkout; analysis checks speakers with its CAM++ model")
    parser.add_argument("--voice-python", type=Path, help="Python in the installed local voice runtime")
    parser.add_argument("--voice-provider", choices=("chatterbox", "omnivoice"), default="omnivoice")
    parser.add_argument("--export-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--separator-model", type=Path)
    parser.add_argument("--clean-references", action=argparse.BooleanOptionalAction, default=None,
                        help="remove music and noise from the actors' samples first (default: on except for Egyptian)")
    parser.add_argument("--convert-to-actor", action=argparse.BooleanOptionalAction, default=None,
                        help="convert every take's voice to its actor's with Seed-VC (default: on for Egyptian)")
    parser.add_argument("--voices", choices=("actors", "designed"),
                        help="which voice speaks each line (default: designed for Egyptian, actors otherwise)")
    return parser


def voice_cli_options(args, *, clean_references, convert_to_actor, voices):
    clean = clean_references if args.clean_references is None else args.clean_references
    convert = convert_to_actor if args.convert_to_actor is None else args.convert_to_actor
    options = ()
    if clean:
        options += ("--clean-references",)
    if convert:
        options += ("--convert-to-actor",)
    return options + ("--voices", args.voices or voices)


def main():
    args = make_parser().parse_args()
    voice_python = args.voice_python or VOICE_TEST_DIR / f"{args.voice_provider}-venv/bin/python"
    fallback = "chatterbox" if args.voice_provider == "omnivoice" else "omnivoice"
    fallback_python = VOICE_TEST_DIR / f"{fallback}-venv/bin/python"
    dub_stages = LocalStages(voice_python.absolute(), args.voice_provider, args.export_python.absolute(),
                             args.separator_model.absolute() if args.separator_model else None,
                             fallback_python.absolute() if fallback_python.is_file() else None, fallback,
                             args.review_dir.absolute() / "names",
                             voice_options=voice_cli_options(
                                 args, clean_references=True, convert_to_actor=False, voices="actors"),
                             speaker_model_cache=args.model_cache.absolute(),
                             dialect_voice_options={"egyptian": voice_cli_options(
                                 args, clean_references=False, convert_to_actor=True, voices="designed")})
    if (note := gender_readiness()) is not None:
        logging.warning(note)

    with tempfile.TemporaryDirectory(prefix="language-converter-") as work_dir:
        work_dir = Path(work_dir)
        probe = work_dir / "media-probe"
        subprocess.run(["/usr/bin/swiftc", "-parse-as-library", APP_DIR / "media.swift",
                        "-o", probe], check=True)
        with IntakeServer(args.port, work_dir, probe, args.analysis_python.absolute(),
                          args.model_cache.absolute(), args.review_dir.absolute(),
                          dub_stages=dub_stages, seed_vc=args.seed_vc.absolute()) as server:
            print(f"Language Converter · http://127.0.0.1:{server.server_port}", flush=True)
            for problem in server.setup_problems():
                print(f"Setup needed: {problem}", file=sys.stderr, flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
