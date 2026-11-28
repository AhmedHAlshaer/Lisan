"""Mix accepted local takes and publish a checked MP4 for the browser job."""

import hashlib
import json
import subprocess
import warnings
from math import ceil, gcd
from pathlib import Path
from tempfile import TemporaryDirectory

from ..dialect.manifest import source_identity
from .manifest import CUE_END_TOLERANCE, DURATION_TOLERANCE, job_file, validate_takes

RATE = 48_000
PEAK_LIMIT = 0.995
CUE_PEAK_TARGET = 0.97
HOT_SOURCE_TARGET = 10 ** (-2 / 20)
MIN_CUE_GAIN = 10 ** (-1.5 / 20)
AAC_TAIL_FRAMES = 4096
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


def _check_peak(samples, message):
    import numpy as np

    if not np.isfinite(samples).all() or np.max(np.abs(samples)) >= PEAK_LIMIT:
        raise ValueError(message)


def mix_audio(original, background, takes):
    """Blend the estimate inside each cue and place the take at its start."""
    import numpy as np

    if background.shape != original.shape or not np.isfinite(background).all():
        raise ValueError("The separator returned an invalid soundtrack estimate.")
    mixed = original.copy()
    for index, (cue, dialogue) in enumerate(takes):
        begin, end = (round(cue[key] * RATE) for key in ("start", "end"))
        following = cue.get("slotEnd", takes[index + 1][0]["start"] if index + 1 < len(takes) else cue["end"])
        limit = round(following * RATE)
        if not 0 <= begin < end <= len(original) or len(dialogue) > max(end, limit) - begin:
            raise ValueError(f"The accepted take for {cue['turnId']} does not fit its cue. Generate a shorter take.")
        # A take may run on into the silence before the next line.
        end = max(end, begin + len(dialogue))

        # Keep the entire interval between cues unchanged. Place the fades
        # inside the dialogue window to avoid clicks when switching beds.
        fade = min(round(0.015 * RATE), (end - begin) // 2)
        bed = mixed[begin:end]
        bed[:] = background[begin:end]
        if fade:
            up = np.linspace(0, 1, fade, endpoint=False, dtype=original.dtype)[:, None]
            bed[:fade] = original[begin:begin + fade] * (1 - up) + bed[:fade] * up
            bed[-fade:] = original[end - fade:end] * (1 - up[::-1]) + bed[-fade:] * up[::-1]

        edge = min(round(0.005 * RATE), len(dialogue) // 2)
        if edge > 1:
            dialogue = dialogue.copy()
            ramp = np.linspace(0, 1, edge, dtype=dialogue.dtype)[:, None]
            dialogue[:edge] *= ramp
            dialogue[-edge:] *= ramp[::-1]
        bed[:len(dialogue)] += dialogue
        peak = np.max(np.abs(bed))
        if peak > CUE_PEAK_TARGET:
            # Leave AAC headroom with a small stereo-linked change inside
            # this cue. Return to unity at the original soundtrack edges.
            gain = max(MIN_CUE_GAIN, CUE_PEAK_TARGET / peak)
            if fade:
                ramp = 1 - (1 - gain) * up
                bed[:fade] *= ramp
                bed[fade:-fade] *= gain
                bed[-fade:] *= ramp[::-1]
            else:
                bed *= gain
    if not np.isfinite(mixed).all():
        raise ValueError("The mixed audio is invalid. Retry voice generation.")
    peak = np.max(np.abs(mixed))
    if peak >= PEAK_LIMIT:
        # A mastered film can already be clipped. Lower the whole mix once, evenly,
        # to leave AAC headroom instead of refusing the source.
        mixed *= HOT_SOURCE_TARGET / peak
    return mixed


def _source_audio(samples, info):
    import numpy as np

    timeline = np.zeros((ceil(info["duration"] * RATE), 2), dtype=np.float32)
    start = round(info["audioStart"] * RATE)
    # If the decoder included a leading edit, the samples already start at zero.
    track_frames = round(info["audioDuration"] * RATE)
    if start > 0 and len(samples) >= track_frames + start - 1:
        start = 0
    start = max(0, start)
    count = min(len(samples), len(timeline) - start)
    if count <= 0:
        raise ValueError("The original MP4 has no audio on its playback timeline.")
    timeline[start:start + count] = samples[:count]
    return timeline


def export_dub(source, review, takes_manifest, dialect, job_dir, *, separator_model):
    """Return the v1 manifest after verifying and atomically publishing dubbed.mp4.

    Use an isolated job directory per export. The source and review are read-only.
    Caller-facing failures are ValueErrors and leave any prior export intact.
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
        from .separate import background
    except ImportError as error:
        raise ValueError("Use the installed export runtime with NumPy, SciPy, PyTorch, and ONNX Runtime.") from error

    with TemporaryDirectory(prefix=".export-", dir=job_dir) as workspace:
        work = Path(workspace)
        helper = work / "media"
        native_source = Path(__file__).with_name("media.swift")
        _run(["/usr/bin/swiftc", "-parse-as-library", native_source, "-o", helper],
             "The export helper could not compile. Check the installed Swift tools.")
        source_error = "The original MP4 is unreadable or has no playable audio and video."
        info = _inspect(helper, source, source_error)
        takes, slot_ends = end_cues_with_clip(takes, slot_ends, info["duration"], turns[-1]["end"])
        decoded, _ = _decode(source, work / "decoded.wav", source_error, soundtrack=True)
        original = _source_audio(decoded, info)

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

        try:
            bed = background(original, separator_model)
        except Exception as error:
            raise ValueError("Local voice separation failed. Check the ONNX model and installed export runtime.") from error
        mixed = mix_audio(original, bed, dialogue)

        wav, aac, candidate = (work / name for name in ("mix.wav", "mix.m4a", OUTPUT_NAME))
        import numpy as np

        # Give the muxer room for Apple's AAC priming edit without trimming the
        # end of the soundtrack. The MP4 edit list limits the playable range.
        write(wav, RATE, np.pad(mixed, ((0, AAC_TAIL_FRAMES), (0, 0))))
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
        _check_peak(encoded, "The encoded audio exceeds the peak limit. Lower the take levels or choose a quieter source.")
        candidate.replace(target)
    return {**source_identity(review, dialect), "videoPath": OUTPUT_NAME, "duration": result["duration"]}
