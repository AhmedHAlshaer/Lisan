"""Run and track local dub stages for an immutable approved transcript."""

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import uuid
import wave
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread

from app.dialect.adapt import adapt_with_fallback, review_line
from app.dialect.arat5 import MODEL_ID as ARAT5_MODEL
from app.dialect.gender_clues import text_genders
from app.dialect import local as dialect_local
from app.dialect.local import DEFAULT_MODEL, QWEN35_MODEL, translate
from app.dialect.names import (ask_model_for_names, cache_name, choose_names, editable_names, english_text_hash,
                               required_names, valid_names, with_arabic_names, with_overrides)
from app.dialect.manifest import DIALECTS, OLD_WORDING, source_identity, validate_manifest, write_manifest
from app.export.manifest import FINISHED_END_TOLERANCE
from app.export.render import RATE as FULL_BAND_RATE  # the separator's rate: keeps the voice above 8 kHz
from app.gender_model import GENDER_MODEL, decide_genders
from app.pacing import read_media_end
from app.review import read_json, save_review
from app.timing.policy import SIDECAR_NAME
from app.voice.designed import validate_genders
from app.voice.generate import PAUSE_DROPPED, VOICE_NOT_MATCHED
from tools.take_selection import SOFT_SCREENING_ISSUES


DIALOGUE_STEM_NAME = "dialogue.wav"
ORIGINAL_NAME = "original.mp4"
GENDER_CACHE_VERSION = 7  # The local multimodal model hears and sees each line in place of the voice classifier.
GENDER_UNKNOWN = "gender unknown, Arabic may use masculine forms"
VOICE_STAGE_TIMEOUT = 3600
MIN_VOICE_SECONDS = 0.3
# Each later model retries only the lines the earlier ones flagged.
# Transcripts whose name lookup failed this session; every dialect then translates without names.
_NAMES_UNAVAILABLE = set()
TRANSLATION_CHAIN = (DEFAULT_MODEL, QWEN35_MODEL, ARAT5_MODEL)


def check_dub_timeline(turns):
    """Refuse timing a dub cannot voice; the overlap flag stays a review note."""
    previous_end = 0
    for index, turn in enumerate(turns):
        if turn["start"] < previous_end:
            raise DubError(f"The line at {turn['start']:.2f} s starts before the line before it ends. "
                           "Retime it in review, then approve again.", HTTPStatus.CONFLICT)
        following = turns[index + 1]["start"] if index + 1 < len(turns) else turn["end"]
        # Compare whole milliseconds so a slot of exactly the minimum passes.
        if round((max(turn["end"], following) - turn["start"]) * 1000) < round(MIN_VOICE_SECONDS * 1000):
            raise DubError(f"The line at {turn['start']:.2f} s is too short to voice. Join it with the "
                           "next line or lengthen it in review, then approve again.", HTTPStatus.CONFLICT)
        previous_end = turn["end"]


class DubError(Exception):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


class DubBusy(DubError):
    """The single local voice slot is taken by another dub."""

    def __init__(self):
        super().__init__("Another dub is processing. Try again when it finishes.", HTTPStatus.CONFLICT)


def stem_rate(path):
    """The dialogue stem's sample rate, or None when there is no readable stem and the mix is used."""
    try:
        with wave.open(str(path), "rb") as stream:
            return stream.getframerate()
    except (OSError, EOFError, wave.Error):
        return None


def stem_key(wav):
    """What results made from the upload's dialogue stem depend on: its rate, None when the mix is used."""
    return stem_rate(wav.with_name(DIALOGUE_STEM_NAME))


def soundtrack_path(upload, model):
    """Where `model`'s separation of the upload's original is kept for export; another model never reuses it."""
    found = model.stat()
    identity = json.dumps([str(model.resolve()), found.st_size, found.st_mtime_ns])
    return upload / f"soundtrack-{hashlib.sha256(identity.encode()).hexdigest()[:16]}.wav"


@dataclass(frozen=True)
class LocalStages:
    voice_python: Path
    voice_provider: str
    export_python: Path
    separator_model: Path | None
    # A second voice model for the lines the first one could not voice.
    fallback_python: Path | None = None
    fallback_provider: str | None = None
    # Where the names found in each transcript are kept, so every dialect uses the same ones.
    names_dir: Path | None = None
    # Default extra voice CLI settings for a dub, for example ("--clean-references",).
    voice_options: tuple = ()
    # The analysis model cache, whose ECAPA speaker model confirms each line before export tone-matches it.
    speaker_model_cache: Path | None = None
    # Speaker genders kept for this server session only: a decision the disk cache could not hold,
    # or one made without the gender model or the clue model (a restart tries again).
    unsaved_genders: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    # Uploads whose original could not be separated at full band this session; a restart tries again.
    unseparated: set = field(default_factory=set, init=False, repr=False, compare=False)

    dialect_voice_options: dict[str, tuple] = field(default_factory=dict)

    def voice_options_for(self, dialect):
        return self.dialect_voice_options.get(dialect, self.voice_options)

    @staticmethod
    def unavailable_reason():
        """Why no dub can start on this machine, with the command that fixes it, or None."""
        return dialect_local.missing_prerequisites()

    def adapt(self, review, dialect, *, wav=None):
        translators = [(model, partial(translate, model=model)) for model in TRANSLATION_CHAIN]
        genders = self.find_genders(wav, review) if wav is not None else None
        names = self.names(review)
        # Translate from English that already carries the Arabic names; identity is unchanged.
        required = required_names(review, names) if names else None
        if names:
            review = with_arabic_names(review, names)
        # The last line may use the rest of the video, so it is only shortened when that is too little.
        media_end = read_media_end(wav.parent) if wav is not None else None
        return adapt_with_fallback(review, dialect, translators, log=logging.info,
                                   required=required, genders=genders, media_end=media_end)

    def genders_path(self, wav, review):
        # Name substitutions and dialect choices cannot change a decision. Retime or reassign a
        # speaker and the old votes no longer apply; edit a line and its clues may change.
        cues = [(turn["speakerId"], turn["start"], turn["end"], turn["overlap"], turn["text"])
                for turn in review["turns"]]
        digest = hashlib.sha256(json.dumps([GENDER_CACHE_VERSION, stem_key(wav), cues]).encode()).hexdigest()
        root = self.names_dir.parent if self.names_dir is not None else wav.parent
        return root / "speaker-genders" / f"{review['sourceId']}-{digest}.json"

    def saved_genders(self, path, review):
        if path in self.unsaved_genders:
            return self.unsaved_genders[path]
        try:
            return validate_genders(read_json(path), review)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            logging.warning("Could not read the transcript's saved speaker genders: %s", error)
            return None

    def voice_genders(self, wav, review):
        """Return (decisions, final): the model's are final; the classifier's fallback or None is not."""
        audio = self.dialogue_stem(wav)
        try:
            return self.listen_and_look(wav, audio, review), True
        except (OSError, ValueError) as error:
            logging.warning("%s could not decide speaker genders; using the voice classifier until the server "
                            "restarts: %s", GENDER_MODEL, error)
        try:
            return self.classify_genders(wav, review, audio), False
        except (OSError, ValueError) as error:
            logging.warning("Speaker genders could not be found from the voice; deciding without it "
                            "until the server restarts: %s", error)
            return None, False

    @staticmethod
    def listen_and_look(wav, audio, review):
        """The model's decisions from the separated dialogue and the original video's frames, never the mix."""
        if audio == wav:
            raise ValueError("The gender model hears only separated dialogue, and separation is unavailable.")
        return decide_genders(audio, wav.with_name(ORIGINAL_NAME), review["turns"])

    def find_genders(self, wav, review):
        """Decide once per transcript: clues in the words override the voice's decisions."""
        self.dialogue_stem(wav)  # first, as the saved votes are keyed on the stem they come from
        path = self.genders_path(wav, review)
        genders = self.saved_genders(path, review)
        if genders is not None:  # an empty result is a decision, not a cache miss
            return genders
        (voice, final), text = self.voice_genders(wav, review), text_genders(review["turns"])
        genders = (voice or {}) | (text or {})
        unknown = {turn["speakerId"] for turn in review["turns"]} - genders.keys()
        if unknown:
            logging.warning("No clear gender evidence for %d reviewed speaker(s); omitting their genders.",
                            len(unknown))
        if not final or text is None:
            # Not a full decision: never save it, so a restart with working models decides again.
            self.unsaved_genders[path] = genders
            return genders
        try:
            save_review(path, genders)
        except OSError as error:
            logging.warning("Could not save speaker genders to disk: %s", error)
            self.unsaved_genders[path] = genders
        return genders

    def gender_review_flags(self, wav, review):
        """One note per unknown speaker, on that speaker's first turn."""
        genders = self.saved_genders(self.genders_path(wav, review), review) or {}
        first_turns = {}
        for turn in review["turns"]:
            if turn["speakerId"] not in genders:
                first_turns.setdefault(turn["speakerId"], turn["id"])
        return [{"turnId": turn_id, "reason": GENDER_UNKNOWN} for turn_id in first_turns.values()]

    def classify_genders(self, wav, review, audio):
        """Vote each speaker's gender in the voice runtime, from the audio the voice stage clones."""
        with TemporaryDirectory(prefix="speaker-genders-") as work:
            transcript = Path(work) / "review.json"
            save_review(transcript, review)
            pitch_options = ("--separated-dialogue",) if audio != wav else ()
            result = self.run(self.voice_runtime()[0], "voice.genders", audio, transcript, *pitch_options, timeout=900)
        return validate_genders(json.loads(result), review)

    def names(self, review):
        """Return {English name: Arabic name}, finding names once per transcript text."""
        overrides = review.get("names")
        return choose_names(with_overrides(self.found_names(review), overrides, review), overrides)

    def known_names(self, review):
        """The names already found for this transcript, one per person, without asking a model."""
        overrides = review.get("names")
        found = []
        if self.names_dir is not None:
            try:
                found = valid_names(json.loads((self.names_dir / cache_name(review)).read_text()), review)
            except (OSError, ValueError, KeyError):
                found = []
        return editable_names(with_overrides(found, overrides, review), overrides)

    def found_names(self, review):
        cache = None
        key = (review["sourceId"], english_text_hash(review))
        if key in _NAMES_UNAVAILABLE:
            return []
        if self.names_dir is not None:
            cache = self.names_dir / cache_name(review)
            try:
                return valid_names(json.loads(cache.read_text()), review)
            except (OSError, ValueError):
                pass
        try:
            found = valid_names(ask_model_for_names(review, dialect_local.request_ollama, QWEN35_MODEL), review)
        except ValueError as error:
            logging.warning("Character names could not be found: %s", error)
            # Remember the failure so later dialects match this one; a restart tries again.
            _NAMES_UNAVAILABLE.add(key)
            return []  # translate without name substitution rather than fail the dub
        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(found, ensure_ascii=False))
            except OSError:
                logging.warning("Could not save the names found for this transcript.")
        return found

    def voice(self, job, wav, review, dialect, adapted, *, invalidated=()):
        try:
            from app.voice import manifest
        except ImportError as error:
            raise ValueError("The local voice stage is unavailable in this checkout.") from error

        confirmed = manifest.confirmed_lines(adapted, review, dialect)
        stem = self.dialogue_stem(wav)
        made_from = stem_key(wav)  # takes copied from an older 16 kHz stem's actor samples are voiced again
        checkpoint = job / "screened.json"
        reusable = {}
        try:
            prior = manifest.read_json(checkpoint)
            if (not isinstance(prior, dict) or set(prior) != {"adapted", "voice", "stemRate"}
                    or prior["stemRate"] != made_from):
                raise ValueError("Invalid screened voice checkpoint.")
            previous = manifest.confirmed_lines(prior["adapted"], review, dialect)
            voice = manifest.validate_manifest(prior["voice"], review, dialect, prior["adapted"], job)
        except (FileNotFoundError, ValueError):
            pass
        else:
            for take in voice["takes"]:
                turn_id = take["turnId"]
                # Older checkpoints may contain a silent conversion fallback.
                conversion_tracked = ("--convert-to-actor" not in self.voice_options_for(dialect)
                                      or take["provider"].endswith("+seed-vc"))
                if (conversion_tracked and VOICE_NOT_MATCHED not in take["checks"]
                        and turn_id not in invalidated and confirmed.get(turn_id) == previous[turn_id]
                        and manifest.job_path(job, take["audioPath"]).is_file()):
                    reusable[turn_id] = take

        fresh = {"takes": [], "failures": []}
        if confirmed.keys() - reusable.keys():
            # The voice CLI renders confirmed rows only. Keep the full timeline
            # for reference selection and withhold already screened rows in this input.
            fresh = self.screen_with_fallback(job, stem, review, dialect, adapted,
                                              set(confirmed) - set(reusable))

        takes = {**reusable, **{take["turnId"]: take for take in fresh["takes"]}}
        combined = {**source_identity(review, dialect),
                    "takes": [takes[turn_id] for turn_id in confirmed if turn_id in takes],
                    "failures": fresh["failures"]}
        manifest.validate_manifest(combined, review, dialect, adapted, job)
        for take in combined["takes"]:
            if not manifest.job_path(job, take["audioPath"]).is_file():
                raise ValueError(f"Audio for {take['turnId']} is unavailable. Retry voice generation.")
        save_review(checkpoint, {"adapted": adapted, "voice": combined, "stemRate": made_from})
        manifest.write_manifest(job / "voice.json", combined, review, dialect, adapted, job)
        return combined

    def voice_chain(self):
        chain = [(self.voice_python, self.voice_provider)]
        if self.fallback_python and self.fallback_provider:
            chain.append((self.fallback_python, self.fallback_provider))
        return chain

    def installed_voices(self):
        return [(python, provider) for python, provider in self.voice_chain() if python.is_file()]

    def voice_runtime(self):
        """The first installed voice runtime, else the configured one so a run reports it missing."""
        return (self.installed_voices() or self.voice_chain())[0]

    def screen_with_fallback(self, job, wav, review, dialect, adapted, turn_ids):
        """Voice `turn_ids` with each installed provider in turn, passing on only failed lines."""
        available = self.installed_voices()
        if not available:
            # Report the configured runtime as before.
            return self.screen(job, wav, review, dialect, adapted, turn_ids, *self.voice_runtime())
        result, pending, error = None, set(turn_ids), None
        for python, provider in available:
            try:
                attempt = self.screen(job, wav, review, dialect, adapted, pending, python, provider)
            except (ValueError, OSError) as failure:
                logging.warning("Voice model %s could not run: %s", provider, failure)
                error = failure
                continue
            if result is None:
                result = attempt
            else:
                voiced = {take["turnId"] for take in attempt["takes"]}
                result = {"takes": result["takes"] + attempt["takes"],
                          "failures": [row for row in result["failures"] if row["turnId"] not in voiced]}
            pending = {row["turnId"] for row in result["failures"]}
            if not pending:
                break
        if result is None:
            raise error if isinstance(error, ValueError) else ValueError(f"Local voice could not run. {error}")
        return result

    def screen(self, job, wav, review, dialect, adapted, turn_ids, python, provider):
        """Voice only `turn_ids` with one provider; other rows stay for reference selection."""
        from app.voice import manifest

        # Withhold the other confirmed rows; rows still flagged keep their own issues.
        pending = {**adapted, "lines": [
            line if line["turnId"] in turn_ids or line["issues"] else {**line, "issues": ["uncertain"]}
            for line in adapted["lines"]
        ]}
        with TemporaryDirectory(prefix="screening-", dir=job) as work:
            adaptation = Path(work) / "adapted.json"
            output = Path(work) / "voice.json"
            gender_input = Path(work) / "speaker-genders.json"
            genders = self.saved_genders(self.genders_path(wav, review), review)
            if genders is None:
                logging.warning("No saved speaker genders for this dub; copying actors where needed.")
            save_review(gender_input, genders or {})
            write_manifest(adaptation, pending, review, dialect)
            pitch_options = ("--separated-dialogue",) if wav.name == DIALOGUE_STEM_NAME else ()
            # The probed video end, kept with the upload: the voice WAV (perhaps a stem) may end sooner.
            media_end = read_media_end(job.parent)
            media_options = ("--media-end", repr(media_end)) if media_end is not None else ()
            try:
                self.run(python, "voice", job, job / "review.json", dialect, adaptation,
                         "--source-wav", wav, "--provider", provider,
                         "--speaker-genders", gender_input, "--stage-timeout", str(VOICE_STAGE_TIMEOUT),
                         "--output", str(output.relative_to(job)), *pitch_options, *media_options,
                         *self.voice_options_for(dialect), timeout=VOICE_STAGE_TIMEOUT)
                screened = manifest.read_manifest(output, review, dialect, pending, job)
            except ValueError:
                checkpoint = Path(work) / "screened.json"
                if not checkpoint.is_file():
                    raise
                shutil.rmtree(job / ("timing-" + Path(work).name), ignore_errors=True)
                logging.warning("Timing fit did not finish; keeping screened takes.")
                return manifest.read_manifest(checkpoint, review, dialect, pending, job)
            sidecar = Path(work) / SIDECAR_NAME
            if sidecar.is_file():
                try:
                    sidecar.replace(job / SIDECAR_NAME)
                except OSError as error:
                    logging.warning("Could not save timing metrics: %s", error)
            return screened


    def dialogue_stem(self, wav):
        """Clone voices from separated dialogue when the separator is installed; else the mix."""
        stem = wav.with_name(DIALOGUE_STEM_NAME)
        if stem_rate(stem) == FULL_BAND_RATE or self.separate_original(wav.with_name(ORIGINAL_NAME), stem):
            return stem
        return self.analysis_stem(wav, stem)

    def separator_ready(self):
        return self.separator_model is not None and self.separator_model.is_file()

    def separate_original(self, original, stem):
        """Separate the original media at 48 kHz once per upload: the stem, and the soundtrack for export."""
        if not self.separator_ready() or original.parent in self.unseparated:
            return False
        soundtrack = soundtrack_path(original.parent, self.separator_model)
        partial_stem, partial_soundtrack = (path.with_suffix(".partial.wav") for path in (stem, soundtrack))
        try:
            self.run(self.export_python, "export.stem", original, partial_stem, "--soundtrack", partial_soundtrack,
                     "--separator-model", self.separator_model, timeout=900)
            partial_soundtrack.replace(soundtrack)
            partial_stem.replace(stem)  # last, so a 48 kHz stem means the soundtrack was saved too
        except (ValueError, OSError) as error:
            logging.warning("Full-band dialogue separation failed (%s); using the 16 kHz dialogue stem.", error)
            self.unseparated.add(original.parent)
            return False
        finally:
            partial_stem.unlink(missing_ok=True)
            partial_soundtrack.unlink(missing_ok=True)
        return True

    def analysis_stem(self, wav, stem):
        """The 16 kHz stem of the analysis WAV, kept or separated now; else the original mix."""
        if stem.is_file():
            return stem
        if not self.separator_ready():
            return wav
        partial = wav.with_name("dialogue.partial.wav")
        try:
            self.run(self.export_python, "export.stem", wav, partial,
                     "--separator-model", self.separator_model, timeout=900)
            partial.replace(stem)
        except (ValueError, OSError):
            logging.warning("Dialogue separation failed; using the original mix for voice references.")
            partial.unlink(missing_ok=True)
            return wav
        return stem

    def export(self, job, original, review, dialect, voice):
        try:
            from app.export.manifest import validate_manifest as validate_export
        except ImportError as error:
            raise ValueError("The local export stage is unavailable in this checkout.") from error
        if not self.separator_ready():
            raise ValueError("Set --separator-model to the installed voice-separation ONNX model and try again.")
        soundtrack = soundtrack_path(original.parent, self.separator_model)
        reuse = ("--soundtrack", soundtrack) if soundtrack.is_file() else ()
        speaker_model = ("--speaker-model-cache", self.speaker_model_cache) if self.speaker_model_cache else ()
        voices = self.installed_voices() if speaker_model else []
        speech = ("--speech-python", voices[0][0]) if voices else ()
        output = self.run(self.export_python, "export", original, job / "review.json",
                          job / "voice.json", dialect, job, "--separator-model",
                          self.separator_model, *reuse, *speaker_model, *speech, timeout=900)
        return validate_export(json.loads(output), review, dialect, job)

    @staticmethod
    def run(python, stage, *args, timeout):
        if not python.is_file():
            runtime = stage.split(".")[0]  # voice.genders runs in the voice runtime, export.stem in export
            raise ValueError(f"Set --{runtime}-python to the installed local {runtime} runtime and try again.")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        try:
            result = subprocess.run([python, "-B", "-m", f"app.{stage}", *args],
                                    cwd=Path(__file__).resolve().parents[1],
                                    env=env, capture_output=True, text=True, timeout=timeout, check=True)
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"Local {stage} timed out. Check the installed runtime and try again.") from error
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip().splitlines()
            raise ValueError(f"Local {stage} failed. " + (detail[-1] if detail else
                             "Check the installed runtime and model and try again.")) from error
        if stage == "voice":
            for message in result.stderr.splitlines():
                if message.startswith(("INFO:app.timing", "WARNING:root:Timing fit")):
                    logging.info("Voice: %s", message)
        return result.stdout


def script_lines(review, adapted=None):
    """Build read-only script rows pairing reviewed English dialogue with Arabic lines when adapted."""
    speakers = {speaker["id"]: speaker["name"] for speaker in review.get("speakers", [])}
    arabic_by_turn = (
        {line["turnId"]: line.get("text") or "" for line in adapted.get("lines", [])}
        if adapted is not None else None
    )
    # The longer wording a line replaced to fit its time, so the reviewer sees what changed.
    replaced = {line["turnId"]: line[OLD_WORDING] for line in (adapted or {}).get("lines", []) if OLD_WORDING in line}
    rows = []
    for turn in review.get("turns", []):
        row = {
            "turnId": turn["id"],
            "speakerId": turn["speakerId"],
            "speaker": speakers.get(turn["speakerId"], ""),
            "start": turn["start"],
            "end": turn["end"],
            "english": turn["text"],
        }
        if arabic_by_turn is not None:
            row["arabic"] = arabic_by_turn.get(turn["id"], "")
        if turn["id"] in replaced:
            row[OLD_WORDING] = replaced[turn["id"]]
        rows.append(row)
    return rows


def review_notes(takes):
    """Reviewer notes for accepted takes: the main screening reason of a best-effort or unmatched take,
    and a hesitation pause the take was voiced without."""
    notes = []
    for take in takes:
        checks = take["checks"]
        if {"best_effort", VOICE_NOT_MATCHED}.intersection(checks):
            reason = next((issue for issue in (VOICE_NOT_MATCHED, *SOFT_SCREENING_ISSUES) if issue in checks),
                          "best_effort")
            notes.append({"turnId": take["turnId"], "reason": reason})
        if PAUSE_DROPPED in checks:
            notes.append({"turnId": take["turnId"], "reason": PAUSE_DROPPED})
    return notes


@dataclass
class DubJob:
    upload: Path
    directory: Path
    url: str
    review: dict
    dialect: str
    stage: str = "adapting"
    adapted: dict | None = None
    invalidated: set[str] = field(default_factory=set)
    video: Path | None = None
    error: str | None = None
    kept: list = field(default_factory=list)
    needs_review: list = field(default_factory=list)
    gender_review: list = field(default_factory=list)
    published: int = 0
    # Start times of lines every model translated without their character name.
    lost_names: list = field(default_factory=list)

    def snapshot(self):
        result = {"statusUrl": self.url, "stage": self.stage,
                  "dialect": self.dialect, "reviewRevision": self.review["revision"]}
        if self.stage in {"review", "failed"} and self.adapted is not None:
            result["lines"] = self.adapted["lines"]
        if self.adapted is not None:
            result["script"] = script_lines(self.review, self.adapted)
        if self.video is not None:
            # A published dub stays playable while kept lines are retried; the
            # version changes only when a new MP4 replaces it.
            version = f"?v={self.published}"
            result.update(videoUrl=self.url + "/preview" + version,
                          downloadUrl=self.url + "/download" + version, keptOriginal=self.kept,
                          needsReview=self.gender_review + self.needs_review)
            result["voiceNotMatchedCount"] = sum(
                row["reason"] == VOICE_NOT_MATCHED for row in self.needs_review)
        elif self.gender_review:
            result["needsReview"] = self.gender_review
        if self.adapted is not None:
            result["genderUnknownCount"] = len(self.gender_review)
        if self.lost_names:
            result["lostNames"] = self.lost_names
        if self.error:
            result["error"] = self.error
        return result


class DubJobs:
    def __init__(self, work_dir, review_dir, stages):
        self.work_dir = work_dir
        self.review_dir = review_dir
        self.stages = stages
        self.lock = Lock()
        self.jobs = {}
        self.by_revision = {}
        self.running = False

    def approved_review(self, upload):
        try:
            source = (upload / "sha256").read_text()
            review = read_json(self.review_dir / (source + ".json"))
        except FileNotFoundError as error:
            raise DubError("Approve the saved transcript before generating a dub.", HTTPStatus.CONFLICT) from error
        if review.get("approved") is not True or review.get("sourceId") != source or not review.get("originalDraft"):
            raise DubError("Approve the saved transcript before generating a dub.", HTTPStatus.CONFLICT)
        return review

    def start(self, upload_id, data):
        if (set(data) != {"dialect", "reviewRevision"} or data["dialect"] not in DIALECTS
                or type(data["reviewRevision"]) is not int or data["reviewRevision"] < 0):
            raise DubError("Choose an Arabic dialect and an approved transcript revision.")
        with self.lock:
            upload = self.work_dir / upload_id
            review = self.approved_review(upload)
            revision, dialect = data["reviewRevision"], data["dialect"]
            if review["revision"] != revision:
                raise DubError("The transcript changed. Reopen the source and approve it again.", HTTPStatus.CONFLICT)
            key = (upload_id, revision, dialect)
            if key in self.by_revision:
                return self.by_revision[key].snapshot()
            self.check_idle()
            self.check_ready()
            check_dub_timeline(review["turns"])
            job_id = uuid.uuid4().hex
            directory = upload / job_id
            directory.mkdir(mode=0o700)
            save_review(directory / "review.json", review)
            job = DubJob(upload, directory, f"/media/{upload_id}/dub/{job_id}", review, dialect)
            self.jobs[upload_id, job_id] = job
            self.by_revision[key] = job
            self.launch(job, "adapting")
            return job.snapshot()

    def current(self, job):
        return self.approved_review(job.upload) == job.review

    def lookup(self, upload_id, job_id):
        job = self.jobs.get((upload_id, job_id))
        try:
            if job is not None and self.current(job):
                return job
        except DubError:
            pass
        raise DubError("This dub belongs to a different or outdated review. Generate a new dub.", HTTPStatus.NOT_FOUND)

    def get(self, upload_id, job_id, *, video=False):
        with self.lock:
            job = self.lookup(upload_id, job_id)
            if video:
                if job.video is None:
                    raise DubError("No finished dub is available.", HTTPStatus.NOT_FOUND)
                return job.video
            return job.snapshot()

    def update(self, upload_id, job_id, data):
        with self.lock:
            job = self.lookup(upload_id, job_id)
            editable = job.stage in {"review", "failed"}
            if job.stage == "done" and job.kept and not data:
                # Retry only the lines that kept their original audio; screened takes are reused.
                self.check_idle()
                self.launch(job, "voice")
                return HTTPStatus.ACCEPTED, job.snapshot()
            if data:
                if (set(data) != {"turnId", "text"} or not isinstance(data["turnId"], str)
                        or not isinstance(data["text"], str) or not 0 < len(data["text"].strip()) <= 1000):
                    raise DubError("Choose a line and enter 1 to 1,000 characters of Arabic dialogue.")
                if not editable or job.adapted is None:
                    raise DubError("The Arabic wording cannot be changed during this stage.", HTTPStatus.CONFLICT)
                try:
                    updated = review_line(job.adapted, job.review, data["turnId"], data["text"])
                    if updated != job.adapted:
                        job.invalidated.add(data["turnId"])
                    before = {line["turnId"]: line for line in job.adapted["lines"]}.get(data["turnId"])
                    if before is not None and before["text"] != data["text"].strip():
                        # Rewritten by hand: the reviewer has dealt with the name.
                        job.lost_names = [start for start in job.lost_names if start != before["start"]]
                    job.adapted = updated
                except ValueError as error:
                    raise DubError(str(error)) from error
                return HTTPStatus.OK, job.snapshot()
            if editable:
                if job.adapted and any(line["issues"] for line in job.adapted["lines"]):
                    raise DubError("Confirm every flagged Arabic line before generating voices.", HTTPStatus.CONFLICT)
                self.check_idle()
                if not job.adapted:
                    self.check_ready()
                self.launch(job, "voice" if job.adapted else "adapting")
            return HTTPStatus.ACCEPTED, job.snapshot()

    def check_idle(self):
        if self.running:
            raise DubBusy()

    def unavailable_reason(self):
        """Why the stages cannot dub on this machine, or None; test stages need no setup."""
        return self.stages.unavailable_reason() if hasattr(self.stages, "unavailable_reason") else None

    def check_ready(self):
        reason = self.unavailable_reason()
        if reason is not None:
            raise DubError(reason, HTTPStatus.SERVICE_UNAVAILABLE)

    def launch(self, job, stage):
        job.stage, job.error = stage, None
        self.running = True
        Thread(target=self.run, args=(job, stage), daemon=True).start()

    def run(self, job, stage):
        next_stage, error, video = "failed", None, None
        published = job.video
        review, dialect = job.review, job.dialect
        wav = job.upload / "analysis.wav"
        try:
            if stage == "adapting":
                adapted = validate_manifest(self.stages.adapt(review, dialect, wav=wav), review, dialect)
                gender_review = self.stages.gender_review_flags(wav, review)
                with self.lock:
                    job.adapted = adapted
                    job.gender_review = gender_review
                    job.lost_names = [line["start"] for line in adapted["lines"] if "missing_name" in line["issues"]]
                    if any(line["issues"] for line in adapted["lines"]):
                        next_stage = "review"
                        return
                    job.stage = "voice"
            if not self.current(job):
                raise ValueError("The transcript changed. Approve it again before generating voices.")
            voice = self.stages.voice(job.directory, wav, review, dialect, job.adapted, invalidated=job.invalidated)
            job.invalidated.clear()
            accepted = {take["turnId"] for take in voice["takes"]}
            failures = {row["turnId"]: row for row in voice["failures"]}
            missing = [(turn, failures.get(turn["id"])) for turn in review["turns"]
                       if turn["id"] not in accepted or turn["id"] in failures]
            if len(missing) == len(review["turns"]) or any(failure is None for _, failure in missing):
                details = []
                for turn, failure in missing:
                    reason = (f"{failure['reason']} ({failure['attempts']} attempts)"
                              if failure else "No screened take was returned.")
                    details.append(f"The line at {turn['start']:.2f} s: {reason}")
                raise ValueError("Missing screened voices. Review the Arabic wording or retry voice generation. "
                                 + " ".join(details))
            # A line no voice attempt could match keeps its original audio, so the dub still finishes.
            kept = [{"turnId": turn["id"], "start": turn["start"], "reason": failure["reason"]}
                    for turn, failure in missing]
            if not self.current(job):
                raise ValueError("The transcript changed. Approve it again before exporting.")
            with self.lock:
                job.stage = "exporting"
            output = self.stages.export(job.directory, job.upload / ORIGINAL_NAME, review, dialect, voice)
            video = self.export_path(output, job)
            job.kept = kept
            job.needs_review = review_notes(voice["takes"])
            job.published += 1
            next_stage = "done"
        except (DubError, ValueError) as failure:
            error = str(failure)
        except Exception:
            logging.exception("Local dub stage failed")
            error = "The local dub could not finish. Check the local runtime and try again."
        finally:
            with self.lock:
                if next_stage == "failed" and published is not None:
                    # A failed retry of kept lines leaves the published dub and its notes in place.
                    next_stage, video = "done", published
                job.stage, job.error, job.video = next_stage, error, video
                self.running = False

    @staticmethod
    def export_path(output, job):
        identity = source_identity(job.review, job.dialect)
        if (not isinstance(output, dict) or set(output) != {*identity, "videoPath", "duration"}
                or any(type(output[k]) is not type(v) or output[k] != v for k, v in identity.items())
                or type(output["duration"]) not in (int, float)
                or not math.isfinite(output["duration"]) or output["duration"] + FINISHED_END_TOLERANCE < job.review["turns"][-1]["end"]):
            raise ValueError("The export does not match the approved source, revision and dialect.")
        relative = output["videoPath"]
        if not isinstance(relative, str) or not relative or "\x00" in relative:
            raise ValueError("The export did not return a valid MP4 path.")
        path = Path(relative)
        resolved = (job.directory / path).resolve()
        if (path.is_absolute() or ".." in path.parts or not resolved.is_relative_to(job.directory.resolve())
                or path.suffix.lower() != ".mp4" or not resolved.is_file()):
            raise ValueError("The finished MP4 is missing or outside this dub job. Retry export.")
        return resolved
