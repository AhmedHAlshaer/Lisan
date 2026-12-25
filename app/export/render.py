"""Mix accepted local takes and publish a checked MP4 for the browser job."""

import hashlib
import json
import logging
import struct
import subprocess
import warnings
from math import ceil, gcd
from pathlib import Path
from tempfile import TemporaryDirectory

from ..audio.activity import active_frames, frame_power
from ..dialect.manifest import source_identity
from .manifest import CUE_END_TOLERANCE, DURATION_TOLERANCE, job_file, validate_takes

RATE = 48_000
PEAK_LIMIT = 0.995
CUE_PEAK_TARGET = 0.97
HOT_SOURCE_TARGET = 10 ** (-2 / 20)
MIN_CUE_GAIN = 10 ** (-1.5 / 20)
AAC_TAIL_FRAMES = 4096
AAC_RETRY_PEAK_TARGET = 0.97
# Boosting also raises noise, so boosts are limited more tightly than cuts.
MAX_LEVEL_BOOST = 10 ** (12 / 20)
MAX_LEVEL_CUT = 10 ** (30 / 20)
LEVEL_FRAME_SECONDS = 0.02
LOUDNESS_TOLERANCE_DB = 0.5
# Frames this far below a signal's loudest frame are pauses, not speech, when measuring level.
ACTIVE_RANGE_DB = 30
BED_FADE_SECONDS = 0.015
OUTPUT_NAME = "dubbed.mp4"


def _run(command, message, *, timeout=90):
    try:
        return subprocess.run(command, check=True, capture_output=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(message) from error


def _inspect(helper, path, error):
    return json.loads(_run([helper, "inspect", path], error))


def _decode(path, wav, message, *, soundtrack=False):
    import numpy as np
    from scipy.io.wavfile import WavFileWarning, read
    from scipy.signal import resample_poly

    options = ["-d", "LEF32@48000", "-c", "2", "--mix"] if soundtrack else ["-d", "LEF32"]
    _run(["/usr/bin/afconvert", "-f", "WAVE", *options, path, wav], message)
    try:
        with warnings.catch_warnings():
            # Core Audio includes a channel layout chunk that scipy skips.
            warnings.filterwarnings("ignore", message="Chunk .* not understood.*", category=WavFileWarning)
            rate, samples = read(wav)
    except (OSError, ValueError) as error:
        raise ValueError(message) from error
    finally:
        wav.unlink(missing_ok=True)
    if (not len(samples) or samples.dtype != np.float32 or not np.isfinite(samples).all()
            or (samples.ndim == 2 and samples.shape[1] != 2)):
        raise ValueError(message)
    duration = len(samples) / rate
    if rate != RATE:
        divisor = gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor, axis=0)
    if samples.ndim == 1:
        samples = np.repeat(samples[:, None], 2, axis=1)
    return samples, duration


def end_cues_with_clip(takes, slot_ends, duration, review_end=None):
    """End the last cue with the clip when it overruns by decode slack; refuse a real overrun.

    Decoded AAC can run a few milliseconds past the container, so the reviewed
    timeline may end just after the MP4 does. `review_end` is the last reviewed
    line's end, which may be a line that keeps its original audio.
    """
    # The same comparison as the manifest and dub-job checks, so all three agree at the bound.
    if any(end is not None and duration + CUE_END_TOLERANCE < end for end in (takes[-1]["end"], review_end)):
        raise ValueError("A reviewed cue extends beyond the original MP4. Check the approved timeline.")
    if takes[-1]["end"] <= duration:
        return takes, slot_ends
    last = takes[-1]["turnId"]
    return ([*takes[:-1], dict(takes[-1], end=duration)],
            {**slot_ends, last: min(slot_ends[last], duration)})


def fit_take(samples, room, turn_id, *, is_last):
    """Return samples that fit `room`, trimming only the clip's last take by decode slack."""
    excess = len(samples) - room
    if excess <= 0:
        return samples
    if not is_last or excess > round(CUE_END_TOLERANCE * RATE):
        raise ValueError(f"The accepted take for {turn_id} does not fit its cue. Generate a shorter take.")
    return samples[:room]


class _PeakOvershoot(ValueError):
    def __init__(self, message, peak):
        super().__init__(message)
        self.peak = peak


def _check_peak(samples, message):
    import numpy as np

    if not np.isfinite(samples).all():
        raise ValueError(message)
    peak = float(np.max(np.abs(samples)))
    if peak >= PEAK_LIMIT:
        raise _PeakOvershoot(message, peak)


def speech_level(samples):
    """RMS over the frames that carry speech (within ACTIVE_RANGE_DB of the loudest), or 0."""
    import numpy as np

    power = frame_power(samples, RATE, LEVEL_FRAME_SECONDS, whole_frames_only=True)
    active = active_frames(power, ACTIVE_RANGE_DB)
    return float(np.sqrt(power[active].mean())) if active.any() else 0.0


def dialogue_level(original, background, windows):
    """The original speech's level inside the reviewed line windows (original minus soundtrack)."""
    import numpy as np

    parts = [original[round(start * RATE):round(end * RATE)] - background[round(start * RATE):round(end * RATE)]
             for start, end in windows]
    parts = [part for part in parts if len(part)]
    return speech_level(np.concatenate(parts)) if parts else 0.0


def level_take(samples, level, target):
    import numpy as np

    if level <= 0 or target <= 0:
        return samples
    ratio = target / level
    gain = min(MAX_LEVEL_BOOST, max(1 / MAX_LEVEL_CUT, ratio))
    return samples * min(gain, PEAK_LIMIT / np.max(np.abs(samples)))


def level_takes(takes, target, *, match_speakers=False):
    """Anchor speech to the dialogue, optionally preserving near-median variations."""
    levels = [speech_level(samples) for _, samples in takes]
    medians = speaker_medians(takes, levels) if match_speakers else {}
    return [(cue, level_take(samples, rms, anchored_level(rms, target, medians.get(cue.get("speakerId")))))
            for (cue, samples), rms in zip(takes, levels)]


def anchored_level(level, anchor, median):
    from math import log10

    if median is None:
        return anchor
    target = anchor or median
    # Apply the speaker-wide gain even to takes within tolerance. Combine gains
    # before bounding them so neither the gain budget nor the peak cap is applied twice.
    if level > 0 and abs(20 * log10(level / median)) <= LOUDNESS_TOLERANCE_DB:
        return target * level / median
    return target


def speaker_medians(takes, levels):
    from collections import defaultdict
    from statistics import median
    from math import log10

    by_speaker = defaultdict(list)
    for (cue, _), rms in zip(takes, levels):
        if rms > 0:
            by_speaker[cue["speakerId"]].append(log10(rms))
    return {speaker: 10 ** median(values) for speaker, values in by_speaker.items()}


def match_speaker_levels(takes, target=0):
    return level_takes(takes, target, match_speakers=True)


def _crossfade(mixed, source, begin, end, fade):
    """Put `source[begin:end]` into `mixed`, fading in and out over `fade` frames."""
    import numpy as np

    if fade:
        up = np.linspace(0, 1, fade, endpoint=False, dtype=mixed.dtype)[:, None]
        mixed[begin:begin + fade] = mixed[begin:begin + fade] * (1 - up) + source[begin:begin + fade] * up
        mixed[end - fade:end] = (mixed[end - fade:end] * up[::-1] + source[end - fade:end] * (1 - up[::-1]))
        mixed[begin + fade:end - fade] = source[begin + fade:end - fade]
    else:
        mixed[begin:end] = source[begin:end]


def mix_audio(original, background, takes, kept=()):
    """Lay each take over the soundtrack estimate, which replaces the original speech everywhere.

    The estimate covers the whole clip, so English the transcript missed (a line cut
    short, an unlisted word) never plays under the Arabic. `kept` lists (start, end)
    windows of reviewed lines that keep their original audio; those keep the original.
    """
    import numpy as np

    if background.shape != original.shape or not np.isfinite(background).all():
        raise ValueError("The separator returned an invalid soundtrack estimate.")
    mixed = background.copy()
    for start, end in kept:
        begin, finish = max(0, round(start * RATE)), min(len(original), round(end * RATE))
        if finish > begin:
            _crossfade(mixed, original, begin, finish, min(round(BED_FADE_SECONDS * RATE), (finish - begin) // 2))
    for index, (cue, dialogue) in enumerate(takes):
        begin, end = (round(cue[key] * RATE) for key in ("start", "end"))
        following = cue.get("slotEnd", takes[index + 1][0]["start"] if index + 1 < len(takes) else cue["end"])
        limit = round(following * RATE)
        if not 0 <= begin < end <= len(original) or len(dialogue) > max(end, limit) - begin:
            raise ValueError(f"The accepted take for {cue['turnId']} does not fit its cue. Generate a shorter take.")
        # A take may run on into the silence before the next line.
        end = max(end, begin + len(dialogue))

        bed = mixed[begin:end]
        edge = min(round(0.005 * RATE), len(dialogue) // 2)
        if edge > 1:
            dialogue = dialogue.copy()
            ramp = np.linspace(0, 1, edge, dtype=dialogue.dtype)[:, None]
            dialogue[:edge] *= ramp
            dialogue[-edge:] *= ramp[::-1]
        bed[:len(dialogue)] += dialogue
        peak = np.max(np.abs(bed))
        if peak > CUE_PEAK_TARGET:
            # Leave AAC headroom with a small stereo-linked change over this cue,
            # easing in and out over the soundtrack just outside it.
            gain = max(MIN_CUE_GAIN, CUE_PEAK_TARGET / peak)
            bed *= gain
            fade = round(BED_FADE_SECONDS * RATE)
            before, after = max(0, begin - fade), min(len(mixed), end + fade)
            mixed[before:begin] *= np.linspace(1, gain, begin - before, dtype=mixed.dtype)[:, None]
            mixed[end:after] *= np.linspace(gain, 1, after - end, dtype=mixed.dtype)[:, None]
    if not np.isfinite(mixed).all():
        raise ValueError("The mixed audio is invalid. Retry voice generation.")
    peak = np.max(np.abs(mixed))
    if peak >= PEAK_LIMIT:
        # A mastered film can already be clipped. Lower the whole mix once, evenly,
        # to leave AAC headroom instead of refusing the source.
        mixed *= HOT_SOURCE_TARGET / peak
    return mixed


def timeline_start(samples, info):
    """The playback-timeline frame where the decoded track's first sample plays."""
    start = round(info["audioStart"] * RATE)
    # If the decoder included a leading edit, the samples already start at zero.
    track_frames = round(info["audioDuration"] * RATE)
    if start > 0 and len(samples) >= track_frames + start - 1:
        start = 0
    return max(0, start)


def _source_audio(samples, info):
    import numpy as np

    timeline = np.zeros((ceil(info["duration"] * RATE), 2), dtype=np.float32)
    start = timeline_start(samples, info)
    count = min(len(samples), len(timeline) - start)
    if count <= 0:
        raise ValueError("The original MP4 has no audio on its playback timeline.")
    timeline[start:start + count] = samples[:count]
    return timeline


def compile_helper(work):
    """Build the native media helper in `work`; it inspects and muxes MP4s."""
    helper = work / "media"
    _run(["/usr/bin/swiftc", "-parse-as-library", Path(__file__).with_name("media.swift"), "-o", helper],
         "The export helper could not compile. Check the installed Swift tools.")
    return helper


def read_original(helper, source, work):
    """Return (48 kHz stereo decode, the same on the playback timeline, media info) of the original."""
    source_error = "The original MP4 is unreadable or has no playable audio and video."
    info = _inspect(helper, source, source_error)
    decoded, _ = _decode(source, work / "decoded.wav", source_error, soundtrack=True)
    return decoded, _source_audio(decoded, info), info


def read_saved_soundtrack(path, shape):
    """The soundtrack the dub job saved when it separated the dialogue stem, or None if it does not fit."""
    import numpy as np
    from scipy.io.wavfile import read

    try:
        rate, samples = read(path)
    except (OSError, ValueError, struct.error) as error:  # a truncated header fails to unpack
        logging.warning("The saved soundtrack could not be read (%s); separating the original again.", error)
        return None
    if rate != RATE or samples.shape != shape or samples.dtype != np.float32 or not np.isfinite(samples).all():
        logging.warning("The saved soundtrack does not match the original; separating the original again.")
        return None
    return samples


def soundtrack(original, model, saved=None):
    """The original's music and effects: the saved separation when it fits, else a new one."""
    bed = read_saved_soundtrack(saved, original.shape) if saved is not None else None
    if bed is not None:
        return bed
    from .separate import background

    try:
        return background(original, model)
    except Exception as error:
        raise ValueError("Local voice separation failed. Check the ONNX model and installed export runtime.") from error


def export_dub(source, review, takes_manifest, dialect, job_dir, *, separator_model, saved_soundtrack=None):
    """Return the v1 manifest after verifying and atomically publishing dubbed.mp4.

    Use an isolated job directory per export. The source and review are read-only.
    `saved_soundtrack` is the dub job's separation of this original with this model, reused
    instead of separating again when it fits. Caller-facing failures are ValueErrors and
    leave any prior export intact.
    """
    job_dir = Path(job_dir).resolve()
    source = Path(source).resolve()
    takes = validate_takes(takes_manifest, review, dialect, job_dir)
    turns = review["turns"]
    # A take may run into silence, never into the next reviewed line, voiced or not.
    slot_ends = {turn["id"]: turns[i + 1]["start"] if i + 1 < len(turns) else turn["end"]
                 for i, turn in enumerate(turns)}
    target = job_dir / OUTPUT_NAME
    output_path = target.resolve()
    audio_paths = [job_file(job_dir, cue["audioPath"]) for cue in takes]
    if output_path == source or any(output_path == path.resolve() for path in audio_paths):
        raise ValueError("Use a separate output job directory for the dubbed MP4.")
    try:
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise ValueError("The original MP4 could not be read. Reopen the original upload.") from error
    if digest != review["sourceId"]:
        raise ValueError("This is a different original MP4. Reopen the source used for the approved review.")
    if not Path(separator_model).is_file():
        raise ValueError("The local voice-separation model is missing. Configure the installed ONNX model.")

    try:
        from scipy.io.wavfile import write
        from .separate import background  # noqa: F401  (a missing separator runtime fails before any work)
    except ImportError as error:
        raise ValueError("Use the installed export runtime with NumPy, SciPy, PyTorch, and ONNX Runtime.") from error

    with TemporaryDirectory(prefix=".export-", dir=job_dir) as workspace:
        work = Path(workspace)
        helper = compile_helper(work)
        _, original, info = read_original(helper, source, work)
        takes, slot_ends = end_cues_with_clip(takes, slot_ends, info["duration"], turns[-1]["end"])

        dialogue = []
        for index, (cue, path) in enumerate(zip(takes, audio_paths)):
            samples, duration = _decode(path, work / "decoded.wav",
                                        f"Cannot decode audio for {cue['turnId']}. Retry voice generation.")
            if abs(duration - cue["duration"]) > 1 / RATE:
                raise ValueError(f"Decoded audio duration changed for {cue['turnId']}. Retry voice generation.")
            following = slot_ends[cue["turnId"]]
            room = round(max(cue["end"], following) * RATE) - round(cue["start"] * RATE)
            samples = fit_take(samples, room, cue["turnId"], is_last=index + 1 == len(takes))
            dialogue.append((dict(cue, slotEnd=following), samples))

        bed = soundtrack(original, separator_model, saved_soundtrack)
        voiced = {cue["turnId"] for cue, _ in dialogue}
        kept = [(turn["start"], turn["end"]) for turn in turns if turn["id"] not in voiced]
        anchor = dialogue_level(original, bed, [(turn["start"], turn["end"]) for turn in turns])
        mixed = mix_audio(original, bed, match_speaker_levels(dialogue, anchor), kept)

        import numpy as np

        # Give the muxer room for Apple's AAC priming edit without trimming the
        # end of the soundtrack. The MP4 edit list limits the playable range.
        padded_mix = np.pad(mixed, ((0, AAC_TAIL_FRAMES), (0, 0)))
        gain = 1.0
        for attempt in range(2):
            attempt_dir = work / str(attempt)
            attempt_dir.mkdir()
            wav, aac, candidate = (attempt_dir / name for name in ("mix.wav", "mix.m4a", OUTPUT_NAME))
            write(wav, RATE, padded_mix if attempt == 0 else padded_mix * gain)
            _run(["/usr/bin/afconvert", "-f", "m4af", "-d", "aac ", "-b", "256000", wav, aac],
                 "The mixed soundtrack could not be encoded as AAC.")
            export_error = "The dubbed MP4 could not be played. Use an MP4 with browser-compatible video."
            _run([helper, "mux", source, aac, candidate], export_error)
            result = _inspect(helper, candidate, export_error)
            if (result["duration"] + DURATION_TOLERANCE < takes[-1]["end"]
                    or any(abs(result[key] - info[key]) > DURATION_TOLERANCE
                    for key in ("duration", "videoStart", "videoDuration"))
                    or abs(result["audioStart"]) > DURATION_TOLERANCE
                    or abs(result["audioDuration"] - info["duration"]) > DURATION_TOLERANCE):
                raise ValueError("Export changed the playback timeline. Retry with a conventional MP4.")
            encoded, duration = _decode(candidate, work / "decoded.wav", export_error, soundtrack=True)
            if (duration < result["audioDuration"] - DURATION_TOLERANCE
                    or duration > info["duration"] + AAC_TAIL_FRAMES / RATE + DURATION_TOLERANCE):
                raise ValueError("The decoded dub audio duration does not match the original video.")
            try:
                _check_peak(encoded, "The encoded audio exceeds the peak limit. Lower the take levels or choose a quieter source.")
            except _PeakOvershoot as error:
                if attempt:
                    raise
                gain = AAC_RETRY_PEAK_TARGET / error.peak
            else:
                break
        candidate.replace(target)
    return {**source_identity(review, dialect), "videoPath": OUTPUT_NAME, "duration": result["duration"]}
