"""One-click dubbing: clean and approve the draft, then dub each chosen dialect unattended.

The run drives the same DubJobs a reviewer uses, so every guard on revisions,
timelines and outputs still applies. Editing in review and pressing Dub it
again reuses unchanged work: an unchanged revision returns its finished dub.
"""

import logging
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from threading import Lock, Thread

from app.dialect.manifest import DIALECTS
from app.dub_jobs import MIN_VOICE_SECONDS, DubBusy, DubError, check_dub_timeline, script_lines
from app.review import ReviewError, apply_edit

# Measure speech alone so silence after a clipped phrase cannot hide it.
FRAGMENT_SECONDS = 1.0
# Limit a join to a brief pause within a sentence.
FRAGMENT_MAX_GAP_SECONDS = 0.8
# Short clauses with more words may already stand on their own.
FRAGMENT_MAX_WORDS = 2
# A finished short reply is not a fragment.
SENTENCE_ENDINGS = (".", "?", "!", "…", "؟")
MID_SENTENCE_NOTE = "speaker changed mid-sentence"

RUNNING_STAGES = {"adapting", "voice", "exporting"}
# How long an accepted run waits for a manual dub to free the voice slot.
BUSY_WAIT_SECONDS = 2 * 60 * 60
# The progress view shows these steps in order.
STAGE_STEP = {"adapting": "translating", "review": "translating", "voice": "voicing",
              "exporting": "mixing", "done": "done", "failed": "failed"}


def _slot(turns, index):
    turn = turns[index]
    following = turns[index + 1]["start"] if index + 1 < len(turns) else turn["end"]
    return max(turn["end"], following) - turn["start"]


def _join_target(turns, index):
    """Return the index whose joinNext absorbs this turn without mixing two known speakers."""
    turn = turns[index]
    speaker = turn["speakerId"]

    def compatible(other):
        return speaker is None or other["speakerId"] in (speaker, None)

    if index > 0 and turn["start"] < turns[index - 1]["end"]:
        return index - 1 if compatible(turns[index - 1]) else None
    if speaker is None and 0 < index < len(turns) - 1 and _is_fragment(turn):
        before, after = turns[index - 1]["speakerId"], turns[index + 1]["speakerId"]
        if before is not None and after is not None and before != after:
            # Even mandatory slot repair cannot safely place these words.
            return None
    if index + 1 < len(turns) and compatible(turns[index + 1]):
        return index
    if index > 0 and compatible(turns[index - 1]):
        return index - 1
    return None


def _ends_sentence(text):
    return text.rstrip("\"'”’»)] ").endswith(SENTENCE_ENDINGS)


def _is_fragment(turn, chain_seconds=None):
    text = turn["text"].strip()
    if chain_seconds is not None:
        # The word limit starts a chain, not each continuation of that chain.
        short = chain_seconds < FRAGMENT_SECONDS
    else:
        short = (turn["end"] < turn["start"] + FRAGMENT_SECONDS
                 and 0 < len(text.split()) <= FRAGMENT_MAX_WORDS)
    return short and not _ends_sentence(text)


def _fragment_join(turn, following, chain_seconds):
    return (not turn.get("speakerGuessedByCleanup") and not following.get("speakerGuessedByCleanup")
            and turn["speakerId"] == following["speakerId"]
            and following["start"] < turn["end"] + FRAGMENT_MAX_GAP_SECONDS
            and _is_fragment(turn, chain_seconds))


def _note_speaker_changes(review):
    existing = {(check["turnId"], check["from"]) for check in review.get("speakerChecks", [])
                if check.get("reason") == MID_SENTENCE_NOTE}
    turns = review["turns"]
    for previous, turn, following in zip(turns, turns[1:], turns[2:]):
        speaker = turn["speakerId"]
        key = (turn["id"], speaker)
        if (previous["speakerId"] == following["speakerId"] != speaker
                and _is_fragment(turn) and key not in existing):
            review.setdefault("speakerChecks", []).append({
                "turnId": turn["id"], "from": speaker, "to": following["speakerId"],
                "kind": "note", "reason": MID_SENTENCE_NOTE,
            })


def _repair_error(turn):
    return ReviewError(f"The line at {turn['start']:.2f} s is too short, empty or overlaps "
                       "another speaker. Open Edit, fix it, then press Dub it again.")


def _needs_join(turns, index):
    turn = turns[index]
    crosses = index > 0 and turn["start"] < turns[index - 1]["end"]
    too_short = round(_slot(turns, index) * 1000) < round(MIN_VOICE_SECONDS * 1000)
    return crosses or too_short or not turn["text"].strip()


def _trim_cross_speaker_overlap(turns, index):
    if index == 0:
        return False
    before, turn = turns[index - 1], turns[index]
    if before["speakerId"] == turn["speakerId"] or turn["start"] >= before["end"]:
        return False
    minimum = round(MIN_VOICE_SECONDS * 1000)
    if round((turn["end"] - before["end"]) * 1000) >= minimum:
        turn["start"] = before["end"]
    elif (round((turn["end"] - turn["start"]) * 1000) >= minimum
          and round((turn["start"] - before["start"]) * 1000) >= minimum):
        before["end"] = turn["start"]
    else:
        return False
    return True


def _repair_structure(review):
    # Mandatory timeline repairs are independent of fragment eligibility.
    turns = review["turns"]
    edits = 0
    while True:
        index = next((i for i in range(len(turns)) if _needs_join(turns, i)), None)
        if index is None:
            return edits
        target = _join_target(turns, index)
        if target is not None:
            apply_edit(review, {"turnId": turns[target]["id"], "joinNext": True})
        elif _trim_cross_speaker_overlap(turns, index):
            review["approved"] = False
            review["revision"] += 1
        else:
            raise _repair_error(turns[index])
        edits += 1


def _assign_speakers(review):
    edits = 0
    # Use only the speakers the draft assigned, so one guess never feeds the next.
    known = [(turn["start"], turn["speakerId"]) for turn in review["turns"] if turn["speakerId"] is not None]
    new_speaker = None
    for turn in list(review["turns"]):
        if turn["speakerId"] is not None:
            continue
        if known:
            speaker = min(known, key=lambda item: abs(item[0] - turn["start"]))[1]
        else:
            speaker = new_speaker or "new"
        apply_edit(review, {"turnId": turn["id"], "speakerId": speaker})
        # Keep the guess visible, but distinguish it from analyzer suggestions.
        turn["speakerSuggested"] = True
        turn["speakerGuessedByCleanup"] = True
        if speaker == "new":
            new_speaker = turn["speakerId"]
        edits += 1
    return edits


def auto_clean(review):
    """Repair the timeline and join fragments, then note possible diarization changes."""
    edits = _repair_structure(review) + _assign_speakers(review)
    turns = review["turns"]
    index = 0
    chain_seconds = None
    while index + 1 < len(turns):
        turn, following = turns[index:index + 2]
        if _fragment_join(turn, following, chain_seconds):
            if chain_seconds is None:
                chain_seconds = turn["end"] - turn["start"]
            chain_seconds += following["end"] - following["start"]
            apply_edit(review, {"turnId": turn["id"], "joinNext": True})
            edits += 1
        else:
            chain_seconds = None
            index += 1
    _note_speaker_changes(review)
    return edits


def clean_and_approve(review):
    """Return True when the review changed; leave an already approved, dubbable review alone."""
    if review.get("approved") is True:
        try:
            check_dub_timeline(review["turns"])
            return False
        except DubError:
            pass
    auto_clean(review)
    check_dub_timeline(review["turns"])
    apply_edit(review, {"approveRevision": review["revision"]})
    return True


@dataclass
class DialectRun:
    dialect: str
    step: str = "waiting"
    video_url: str | None = None
    download_url: str | None = None
    kept: list = field(default_factory=list)
    needs_review: list = field(default_factory=list)
    gender_unknown_count: int | None = None
    # Start times of lines finished although every model dropped a character name.
    lost_names: list = field(default_factory=list)
    script: list = field(default_factory=list)
    error: str | None = None

    def snapshot(self):
        result = {"dialect": self.dialect, "step": self.step, "keptOriginal": self.kept}
        if self.needs_review:
            result["needsReview"] = self.needs_review
        if self.gender_unknown_count is not None:
            result["genderUnknownCount"] = self.gender_unknown_count
        if self.lost_names:
            result["lostNames"] = self.lost_names
        if self.script:
            result["script"] = self.script
        if self.video_url:
            result.update(videoUrl=self.video_url, downloadUrl=self.download_url)
        if self.error:
            result["error"] = self.error
        return result


@dataclass
class QuickRun:
    dialects: list
    revision: int | None = None
    step: str = "listening"
    speakers: list = field(default_factory=list)
    script: list = field(default_factory=list)
    error: str | None = None
    running: bool = True

    def snapshot(self):
        result = {"step": self.step, "running": self.running,
                  "dialects": [run.snapshot() for run in self.dialects]}
        if self.speakers:
            result["speakers"] = self.speakers
        if self.script:
            result["script"] = self.script
        if self.error:
            result["error"] = self.error
        return result


class QuickDubs:
    """Run Dub it for one upload at a time per upload; dialects run one after another."""

    def __init__(self, dub_jobs, prepare, revision_of=None, *, poll_seconds=1.0, names_of=None):
        # prepare(upload_id) analyzes if needed, cleans and approves, and returns the review.
        # revision_of(upload_id) returns the current approved revision, or None.
        self.dub_jobs = dub_jobs
        self.prepare = prepare
        self.revision_of = revision_of
        # names_of(upload_id) returns {English name: Arabic name} already chosen, or {}.
        self.names_of = names_of
        self.poll_seconds = poll_seconds
        self.lock = Lock()
        self.runs = {}

    def start(self, upload_id, data):
        dialects = data.get("dialects") if isinstance(data, dict) and set(data) == {"dialects"} else None
        if (not isinstance(dialects, list) or not dialects or len(set(dialects)) != len(dialects)
                or any(dialect not in DIALECTS for dialect in dialects)):
            raise DubError("Choose one or more Arabic dialects to dub.")
        with self.lock:
            current = self.runs.get(upload_id)
            if current is not None and current.running:
                raise DubError("This video is already being dubbed.", HTTPStatus.CONFLICT)
            if self.dub_jobs.running:
                raise DubBusy()
            self.dub_jobs.check_ready()
            run = QuickRun([DialectRun(dialect) for dialect in dialects])
            self.runs[upload_id] = run
        Thread(target=self.run, args=(upload_id, run), daemon=True).start()
        return run.snapshot()

    def get(self, upload_id):
        with self.lock:
            run = self.runs.get(upload_id)
            if run is None:
                raise DubError("Press Dub it to start.", HTTPStatus.NOT_FOUND)
            snapshot = run.snapshot()
            revision = run.revision
        if revision is not None and self.revision_of is not None and self.revision_of(upload_id) != revision:
            # A saved transcript edit retires these dubs; their links no longer play.
            snapshot["stale"] = True
            snapshot["error"] = "The transcript changed since this dub. Press Dub it again."
            for dialect_run in snapshot["dialects"]:
                dialect_run.pop("videoUrl", None)
                dialect_run.pop("downloadUrl", None)
        if self.names_of is not None:
            snapshot["names"] = self.names_of(upload_id)
        return snapshot

    def run(self, upload_id, run):
        try:
            review = self.prepare(upload_id)
        except (DubError, ReviewError, ValueError) as error:
            self.finish(run, str(error))
            return
        except Exception:
            logging.exception("Dub it could not prepare the transcript")
            self.finish(run, "The transcript could not be prepared. Use Edit to review it, then try again.")
            return
        with self.lock:
            run.revision = review["revision"]
            run.speakers = list(review.get("speakers", []))
            run.script = script_lines(review)
        for dialect_run in run.dialects:
            with self.lock:
                run.step = dialect_run.step = "translating"
            try:
                self.dub(upload_id, review["revision"], dialect_run)
            except (DubError, ValueError) as error:
                self.record_failure(dialect_run, str(error))
            except Exception:
                logging.exception("Dub it failed for %s", dialect_run.dialect)
                self.record_failure(dialect_run, "This dialect could not finish. Try Dub it again.")
        self.finish(run, None)

    def when_idle(self, action, *args):
        """Call a DubJobs action, waiting while a manual dub holds the voice slot."""
        deadline = time.monotonic() + BUSY_WAIT_SECONDS
        while True:
            try:
                return action(*args)
            except DubBusy:
                if time.monotonic() > deadline:
                    raise
                time.sleep(max(self.poll_seconds, 0.01))

    def dub(self, upload_id, revision, dialect_run):
        snapshot = self.when_idle(self.dub_jobs.start, upload_id,
                                  {"dialect": dialect_run.dialect, "reviewRevision": revision})
        job_id = snapshot["statusUrl"].rsplit("/", 1)[1]
        snapshot = self.wait(upload_id, job_id, dialect_run)
        retried_failure = False
        while snapshot["stage"] in ("review", "failed"):
            if snapshot["stage"] == "failed":
                if retried_failure:
                    break
                retried_failure = True  # a cached or transient failure gets one fresh attempt
            self.confirm_flagged(upload_id, job_id, snapshot)
            self.when_idle(self.dub_jobs.update, upload_id, job_id, {})
            snapshot = self.wait(upload_id, job_id, dialect_run)
        if snapshot["stage"] == "done" and snapshot.get("keptOriginal"):
            self.when_idle(self.dub_jobs.update, upload_id, job_id, {})  # one retry of lines still in English
            snapshot = self.wait(upload_id, job_id, dialect_run)
        with self.lock:
            dialect_run.step = STAGE_STEP.get(snapshot["stage"], "failed")
            dialect_run.video_url = snapshot.get("videoUrl")
            dialect_run.download_url = snapshot.get("downloadUrl")
            dialect_run.kept = snapshot.get("keptOriginal", [])
            dialect_run.needs_review = snapshot.get("needsReview", [])
            dialect_run.gender_unknown_count = snapshot.get("genderUnknownCount")
            dialect_run.lost_names = snapshot.get("lostNames", [])
            if snapshot.get("script"):
                dialect_run.script = snapshot["script"]
            if snapshot["stage"] != "done":
                dialect_run.step = "failed"
                dialect_run.error = snapshot.get("error") or "This dialect could not finish."

    def confirm_flagged(self, upload_id, job_id, snapshot):
        """Accept usable flagged wording; name a line that has none so it can be fixed in Edit.

        The fallback chain already retranslated lines that failed mechanically; a line a
        model only marked uncertain is accepted as written. A line that lost a character
        name is accepted too; the job keeps its time (lostNames) so the result points to it.
        """
        for line in snapshot.get("lines", []):
            if not line["issues"]:
                continue
            text = line["text"].strip() if isinstance(line["text"], str) else ""
            if text:
                _, updated = self.dub_jobs.update(upload_id, job_id, {"turnId": line["turnId"], "text": text})
                confirmed = next((row for row in updated.get("lines", []) if row["turnId"] == line["turnId"]), None)
                if confirmed is None or not confirmed["issues"]:
                    continue
            raise DubError(f"No model produced usable Arabic for the line at {line['start']:.2f} s. "
                           "Open Edit, write that line, then press Dub it again.")

    def wait(self, upload_id, job_id, dialect_run):
        while True:
            snapshot = self.dub_jobs.get(upload_id, job_id)
            with self.lock:
                dialect_run.step = STAGE_STEP.get(snapshot["stage"], dialect_run.step)
                if snapshot.get("script"):
                    dialect_run.script = snapshot["script"]
            if snapshot["stage"] not in RUNNING_STAGES:
                return snapshot
            time.sleep(self.poll_seconds)

    def record_failure(self, dialect_run, message):
        with self.lock:
            dialect_run.step, dialect_run.error = "failed", message

    def finish(self, run, error):
        with self.lock:
            run.running = False
            run.error = error
            finished = [d for d in run.dialects if d.step == "done"]
            run.step = "done" if finished else "failed"
            if error:
                for dialect_run in run.dialects:
                    dialect_run.step, dialect_run.error = "failed", dialect_run.error or error
