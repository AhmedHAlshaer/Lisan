"""Screen local generation attempts before publishing any accepted audio."""

import shutil
import wave
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from app.dialect.manifest import source_identity
from tools.take_selection import COMPLETION_CHECKS, StopReason, normalized_words, review_take

from .manifest import confirmed_lines, validate_manifest, validate_references

MAX_ATTEMPTS = 3
EXPORT_RATE = 48_000
CHECKS = ("asr_similarity", "asr_word_coverage",
          "asr_no_unexpected_repeat", "asr_confirmed_ending")


class TakeError(Exception):
    """A recoverable provider or speech-recognition error with a share-safe reason."""


class Strategy(Enum):
    DEFAULT = "default"
    FIT_CUE = "fit_cue"
    CLEAR_SPEECH = "clear_speech"
    STABLE_DECODE = "stable_decode"


SPEECH_ISSUES = {"transcript_mismatch", "ending_unconfirmed", "missing_words",
                 "no_verified_speech", "unexpected_repeat", "unconfirmed_reference_speech"}


def retry_strategy(issues):
    if "take_exceeds_cue" in issues:
        return Strategy.FIT_CUE
    if SPEECH_ISSUES.intersection(issues):
        return Strategy.CLEAR_SPEECH
    return Strategy.STABLE_DECODE


def cue_frames(line):
    # Export rounds absolute cue boundaries independently on its 48 kHz timeline.
    return round(line["end"] * EXPORT_RATE) - round(line["start"] * EXPORT_RATE)


def decoded_pcm(path):
    try:
        with wave.open(str(path), "rb") as stream:
            count, rate = stream.getnframes(), stream.getframerate()
            if (rate <= 0 or count < rate * 0.12 or stream.getsampwidth() != 2
                    or stream.getnchannels() != 1):
                raise TakeError("invalid_pcm")
            raw = stream.readframes(count)
            if len(raw) != count * 2 or not any(raw):
                raise TakeError("truncated_or_silent_pcm")
            return count, rate
    except (wave.Error, EOFError, OSError):
        raise TakeError("unreadable_pcm") from None



def decoded_duration(path):
    count, rate = decoded_pcm(path)
    return count / rate


def generate_takes(job_dir, review, dialect, adapted, references, provider, transcribe, *,
                   alternate_references=()):
    """Return exactly one result per confirmed line, leaving earlier runs intact.

    A provider writes mono PCM16 WAV and returns the observed StopReason.
    Providers with synthesize_retry also receive the strategy on retries.
    The transcriber receives the decoded-file path and returns Arabic text.
    """
    lines = confirmed_lines(adapted, review, dialect)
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

    manifest = dict(source_identity(review, dialect), takes=[], failures=[])
    synthesize_retry = getattr(provider, "synthesize_retry", None)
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
                    available_frames = cue_frames(line)
                    for attempts in range(1, MAX_ATTEMPTS + 1):
                        path = Path(scratch) / f"{index}-{attempts}.wav"
                        strategy = retry_strategy(last_issues) if last_issues else Strategy.DEFAULT
                        if SPEECH_ISSUES.intersection(last_issues):
                            reference_index = min(reference_index + 1, len(choices) - 1)
                        try:
                            args = (dict(line), choices[reference_index], dialect, attempts, path)
                            if last_issues and synthesize_retry is not None:
                                stop = synthesize_retry(*args, strategy=strategy)
                            else:
                                stop = provider.synthesize(*args)
                            if not isinstance(stop, StopReason) or stop not in COMPLETION_CHECKS:
                                last_issues = [stop.value if isinstance(stop, StopReason) else "unknown"]
                            else:
                                count, rate = decoded_pcm(path)
                                result = review_take(line["text"], transcribe(path), stop)
                                last_issues = list(result.issues)
                                # Export's polyphase resampler rounds output length up.
                                export_frames = (count * EXPORT_RATE + rate - 1) // rate
                                if export_frames > available_frames:
                                    last_issues.append("take_exceeds_cue")
                        except TakeError as failure:
                            last_issues = [str(failure)]
                        if last_issues:
                            issues.extend(last_issues)
                            continue
                        target = run / f"take-{index}.wav"
                        path.replace(target)
                        manifest["takes"].append(dict(
                            info, start=line["start"], end=line["end"], duration=count / rate,
                            audioPath=target.relative_to(root).as_posix(), provider=provider.name,
                            checks=["decoded_pcm", COMPLETION_CHECKS[stop], *CHECKS, "fits_cue"],
                        ))
                        break
                    else:
                        action = "Check the speaker reference and approved wording, then rerun voice."
                        if "take_exceeds_cue" in issues:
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
