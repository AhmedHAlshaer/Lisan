"""Screen local generation attempts before publishing any accepted audio."""

import hashlib
import logging
import shutil
import wave
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from app.dialect.manifest import source_identity
from app.pacing import PHRASES_KEY, pause_phrases, phrase_rooms, slot_ends, spoken_script, without_phrases
from tools.take_selection import (
    COMPLETION_CHECKS, CUT_ENDING, ENDING_UNCONFIRMED, SOFT_SCREENING_ISSUES,
    StopReason, has_cut_ending, normalized_words, review_take,
)

from .manifest import confirmed_lines, validate_manifest, validate_references

logger = logging.getLogger(__name__)
VOICE_NOT_MATCHED = "voice not matched"
UNCONFIRMED_REFERENCE = "unconfirmed_reference_speech"
# The wording cannot be said in its slot even at MAX_SQUEEZE_LAST_RESORT, so no take is voiced for it.
# The slot is the same on every attempt, so the line is not tried again.
TOO_LONG_FOR_SLOT = "too_long_for_slot"
# A take note, shown to the reviewer: the line's English hesitates, but its kept take was voiced without the pause.
PAUSE_DROPPED = "hesitation pause dropped"
MAX_ATTEMPTS = 3
BEST_EFFORT_SIMILARITY = 0.55
ENDING_RETRY_ATTEMPTS = 2
EXPORT_RATE = 48_000
CHECKS = ("asr_similarity", "asr_word_coverage",
          "asr_no_unexpected_repeat", "asr_confirmed_ending")


class TakeError(Exception):
    """A recoverable provider or speech-recognition error with a share-safe reason."""


class Strategy(Enum):
    DEFAULT = "default"
    FIT_CUE = "fit_cue"
    EXTEND_ENDING = "extend_ending"
    CLEAR_SPEECH = "clear_speech"
    STABLE_DECODE = "stable_decode"


SPEECH_ISSUES = {"transcript_mismatch", ENDING_UNCONFIRMED, "missing_words",
                 "no_verified_speech", "unexpected_repeat", "unexpected_filler", UNCONFIRMED_REFERENCE}


def retry_strategy(issues):
    if "take_exceeds_cue" in issues or TOO_LONG_FOR_SLOT in issues:
        return Strategy.FIT_CUE
    if CUT_ENDING in issues:
        return Strategy.EXTEND_ENDING
    if set(issues) == {"wrong_voice"}:
        return Strategy.DEFAULT
    if SPEECH_ISSUES.intersection(issues):
        return Strategy.CLEAR_SPEECH
    return Strategy.STABLE_DECODE


# Decoded audio shorter than this is not a usable take or reference.
MIN_DECODED_SECONDS = 0.12


def cue_frames(line):
    # Export rounds absolute cue boundaries independently on its 48 kHz timeline.
    return round(line["end"] * EXPORT_RATE) - round(line["start"] * EXPORT_RATE)


def fits_export_frames(count, rate, available_frames):
    """Export's polyphase resampler rounds output length up."""
    return (count * EXPORT_RATE + rate - 1) // rate <= available_frames


def with_pauses(line, english, slot_end):
    """Mark a line whose English hesitates with the Arabic phrases to pause between, when they fit its slot.

    Phrases that cannot fit at MAX_SQUEEZE (adaptation already asked once for a wording that
    leaves room) are dropped with a warning, and the line is voiced and screened as one take;
    its kept take then carries PAUSE_DROPPED (see `pause_notes`).
    """
    phrases = pause_phrases(english, line["text"])
    if not phrases:
        return line
    if phrase_rooms(phrases, cue_frames(dict(line, end=slot_end)) / EXPORT_RATE) is None:
        logger.warning("Line %s has no room for its hesitation pauses; voicing it in one go.", line["turnId"])
        return line
    return dict(line, **{PHRASES_KEY: phrases})


def pause_notes(english, line, request):
    """[PAUSE_DROPPED] when `line` should pause for its hesitation but the kept take's `request` was said in one go."""
    return [PAUSE_DROPPED] if pause_phrases(english, line["text"]) and PHRASES_KEY not in request else []


def decoded_pcm(path):
    try:
        with wave.open(str(path), "rb") as stream:
            count, rate = stream.getnframes(), stream.getframerate()
            if (rate <= 0 or count < rate * MIN_DECODED_SECONDS or stream.getsampwidth() != 2
                    or stream.getnchannels() != 1):
                raise TakeError("invalid_pcm")
            raw = stream.readframes(count)
            if len(raw) != count * 2 or not any(raw):
                raise TakeError("truncated_or_silent_pcm")
            return count, rate
    except (wave.Error, EOFError, OSError):
        raise TakeError("unreadable_pcm") from None


def decoded_cut_ending(path, *, has_fade, phrased=False):
    """Inspect an already validated mono PCM16 take; `phrased` for one joined from phrases."""
    import numpy

    with wave.open(str(path), "rb") as stream:
        return has_cut_ending(numpy.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2"),
                              stream.getframerate(), has_fade=has_fade, phrased=phrased)


def decoded_duration(path):
    count, rate = decoded_pcm(path)
    return count / rate


def transcribe_once(transcribe):
    """Return `transcribe`, remembering each take's transcript by the audio it holds.

    A converted take is heard by the conversion's word check and then by screening; both
    share one recognition. A take replaced with other audio, such as a conversion that
    lost words restoring the provider's take, holds other bytes and is heard again.
    """
    heard = {}

    def transcribed(path):
        audio = hashlib.sha256(Path(path).read_bytes()).digest()
        if audio not in heard:
            heard[audio] = transcribe(path)
        return heard[audio]

    return transcribed


def screen_take(path, line, stop, transcribe, available_frames, matches_voice, *,
                checks_cut_ending, has_fade):
    """Screen a take of the request `line`; a request with PHRASES_KEY was joined from phrases."""
    count, rate = decoded_pcm(path)
    result = review_take(line["text"], transcribe(path), stop)
    issues = list(result.issues)
    if not fits_export_frames(count, rate, available_frames):
        issues.append("take_exceeds_cue")
    if matches_voice is not None and not matches_voice(path, line["speakerId"]):
        issues.append("wrong_voice")
    if (stop is StopReason.FIXED_LENGTH_COMPLETE and checks_cut_ending
            and decoded_cut_ending(path, has_fade=has_fade, phrased=PHRASES_KEY in line)):
        issues.append(CUT_ENDING)
    return count, rate, result, issues


def is_soft(result, issues, attempt):
    return (bool(issues) and set(issues).issubset(SOFT_SCREENING_ISSUES)
            and not result.changes_negation and result.similarity >= BEST_EFFORT_SIMILARITY
            and (attempt <= MAX_ATTEMPTS or issues == [ENDING_UNCONFIRMED]))


def generate_takes(job_dir, review, dialect, adapted, references, provider, transcribe, *,
                   alternate_references=(), voiced_speakers=(), matches_voice=None, conversion_unavailable=False,
                   retake_inputs=None, media_end=None):
    """Return exactly one result per confirmed line, leaving earlier runs intact.

    A provider writes mono PCM16 WAV and returns the observed StopReason.
    Every attempt passes the retry strategy as the strategy keyword.
    The transcriber receives the decoded-file path and returns Arabic text.
    `voiced_speakers` are spoken from the provider's own designed voice, so they need no
    reference; the provider then receives None as their reference.
    `retake_inputs` records the kept attempt's (request line, reference, has_fade).
    `matches_voice(path, speakerId)` returns False for a take clearly in the wrong voice.
    `media_end` (seconds) lets the last line run on to the end of the video.
    A line whose English hesitates carries its Arabic phrases for a provider that pauses between them.
    That phrased try comes first and is not counted: when it fails screening (or cannot be built),
    the line gets its usual attempts without the pauses, and a take kept without them carries PAUSE_DROPPED.
    """
    english = {turn["id"]: turn.get("text", "") for turn in review["turns"]}
    slots = slot_ends(review["turns"], media_end)
    lines = {turn: with_pauses(dict(line, text=spoken_script(line["text"])), english[turn], slots[turn])
             for turn, line in confirmed_lines(adapted, review, dialect).items()}
    root = Path(job_dir).resolve(strict=True)
    refs = {}
    owners = {}
    for reference_set in (references, list(alternate_references)):
        for speaker, path in validate_references(reference_set, review, root).items():
            path = path.resolve()
            if owners.setdefault(path, speaker) != speaker:
                raise ValueError("Speaker references must use distinct audio files.")
            try:
                decoded_duration(path)
            except TakeError:
                continue
            choices = refs.setdefault(speaker, [])
            if path not in choices:
                choices.append(path)
    for speaker in voiced_speakers:
        refs.setdefault(speaker, [None])

    manifest = dict(source_identity(review, dialect), takes=[], failures=[])
    run = Path(mkdtemp(prefix="voice-", dir=root))
    try:
        with TemporaryDirectory(dir=run) as scratch:
            for index, line in enumerate(lines.values(), 1):
                speaker = line["speakerId"]
                info = {"turnId": line["turnId"], "speakerId": speaker}
                reason = "Provide a readable clean WAV reference from this speaker."
                attempts = 0
                if not normalized_words(line["text"]):
                    reason = "Review the adapted wording and provide spoken text before retrying."
                elif speaker in refs:
                    issues = []
                    last_issues = []
                    choices = refs[speaker]
                    reference_index = 0
                    overran = False
                    best = None
                    ending_only = True
                    available_frames = cue_frames(dict(line, end=slots[line["turnId"]]))
                    request = line  # the phrased line first, then the line spoken in one go
                    tries = 0
                    while attempts < MAX_ATTEMPTS + (ENDING_RETRY_ATTEMPTS if ending_only else 0):
                        phrased = PHRASES_KEY in request
                        attempts += 0 if phrased else 1
                        attempt = max(attempts, 1)
                        tries += 1
                        path = Path(scratch) / f"{index}-{tries}.wav"
                        # Keep fitting the cue once a take has overrun, even if the
                        # shorter budget then stops on a token limit instead.
                        overran = overran or "take_exceeds_cue" in last_issues
                        strategy = (Strategy.FIT_CUE if overran else
                                    retry_strategy(last_issues) if last_issues else Strategy.DEFAULT)
                        if UNCONFIRMED_REFERENCE in last_issues and len(choices) > 1:
                            reference_index = 1 - reference_index
                        try:
                            # Providers may use the silence before the next line.
                            args = (dict(request, end=slots[line["turnId"]]), choices[reference_index],
                                    dialect, attempt, path)

                            def screen(candidate, stop, *, has_fade):
                                return screen_take(
                                    candidate, request, stop, transcribe, available_frames, matches_voice,
                                    checks_cut_ending=getattr(provider, "checks_cut_ending", False),
                                    has_fade=has_fade)

                            plain_screen = None

                            def eligible(candidate, stop):
                                nonlocal plain_screen
                                if not isinstance(stop, StopReason) or stop not in COMPLETION_CHECKS:
                                    return False
                                plain_screen = screen(candidate, stop, has_fade=True)
                                _, _, result, issues = plain_screen
                                return not issues or is_soft(result, issues, attempt)

                            synthesize_screened = getattr(provider, "synthesize_screened", None)
                            stop = (synthesize_screened(*args, strategy=strategy, eligible=eligible)
                                    if synthesize_screened else provider.synthesize(*args, strategy=strategy))
                            if not isinstance(stop, StopReason) or stop not in COMPLETION_CHECKS:
                                last_issues = [stop.value if isinstance(stop, StopReason) else "unknown"]
                            else:
                                unmatched = conversion_unavailable or getattr(provider, "voice_not_matched", False)
                                can_retry_voice = (unmatched and not conversion_unavailable
                                                   and getattr(provider, "can_convert", lambda _: False)(args[1]))
                                # Only a successfully converted take loses the provider's fade.
                                has_fade = unmatched or not synthesize_screened
                                count, rate, result, last_issues = (
                                    plain_screen if unmatched and plain_screen is not None
                                    else screen(path, stop, has_fade=has_fade)
                                )
                                # Preserve R1: extra tries can win clean or improve an
                                # ending-only fallback, not introduce another soft issue.
                                soft = is_soft(result, last_issues, attempt)
                                rank = (not unmatched or (not can_retry_voice and not last_issues),
                                        not last_issues, result.similarity)
                                checks = ["decoded_pcm", COMPLETION_CHECKS[stop], "fits_cue"]
                                if not last_issues:
                                    checks.extend(CHECKS)
                                if (soft or not last_issues) and (best is None or rank > best[0]):
                                    notes = (["best_effort", *last_issues] if soft else [])
                                    if unmatched:
                                        notes.append(VOICE_NOT_MATCHED)
                                    best = (rank, path, count / rate, provider.name, checks + notes, (*args[:2], has_fade))
                                if can_retry_voice:
                                    last_issues.append(VOICE_NOT_MATCHED)
                        except TakeError as failure:
                            last_issues = [str(failure)]
                        if last_issues and phrased:
                            # Never worse than a normal take: retry the line without pauses, uncounted.
                            issues.extend(last_issues)
                            request = without_phrases(line)
                            last_issues = []
                            continue
                        if TOO_LONG_FOR_SLOT in last_issues:
                            issues.extend(last_issues)
                            break
                        if last_issues:
                            if attempts <= MAX_ATTEMPTS:
                                ending_only = ending_only and [issue for issue in last_issues
                                                               if issue != VOICE_NOT_MATCHED] == [ENDING_UNCONFIRMED]
                            issues.extend(last_issues)
                            continue
                        break
                    if best is not None:
                        _, kept, duration, voiced_by, checks, used_inputs = best
                        checks = checks + pause_notes(english[line["turnId"]], line, used_inputs[0])
                        target = run / f"take-{index}.wav"
                        kept.replace(target)
                        manifest["takes"].append(dict(
                            info, start=line["start"], end=line["end"], duration=duration,
                            audioPath=target.relative_to(root).as_posix(), provider=voiced_by,
                            checks=checks,
                        ))
                        if retake_inputs is not None:
                            retake_inputs[line["turnId"]] = used_inputs
                    else:
                        action = "Check the speaker reference and approved wording, then rerun voice."
                        if "take_exceeds_cue" in issues or TOO_LONG_FOR_SLOT in issues:
                            action = ("Generate a shorter take or review the adapted wording for this cue, "
                                      "then rerun voice.")
                        reason = "Screening rejected the attempts (" + ", ".join(dict.fromkeys(issues)) + "). " + action
                        manifest["failures"].append(dict(info, attempts=attempts, reason=reason))
                    continue
                manifest["failures"].append(dict(info, attempts=attempts, reason=reason))
        validate_manifest(manifest, review, dialect, adapted, root)
    except BaseException:
        shutil.rmtree(run)
        raise
    if not manifest["takes"]:
        run.rmdir()
    return manifest
