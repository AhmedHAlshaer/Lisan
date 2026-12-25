"""Run the locally installed NVIDIA Sortformer v2.1 Core ML model."""

import json
import logging
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

RUNTIME = Path.home() / "Library/Application Support/Language Converter/tools/sortformer"
MODEL_BUNDLE = "SortformerOffline_v2.1.mlmodelc"
FRAME_SECONDS = 0.08
MEL_WINDOW_SAMPLES = 400
MEL_HOP_SAMPLES = 160
MEL_PAD_SAMPLES = 512
FRAMES_PER_BLOCK = 8
SPEAKER_CHANNELS = 4
# The runtime processes audio far faster than real time; allow long clips a proportional budget.
MIN_TIMEOUT_SECONDS = 60
TIMEOUT_PER_AUDIO_SECOND = 2
# A gap word is given to a speaker only when that speaker clearly dominates its frames
# and already has established speech elsewhere in the clip.
MIN_RECOVERY_ACTIVITY = 0.2
MIN_RECOVERY_MARGIN = 0.1
MIN_ESTABLISHED_SPEECH_SECONDS = 2
# A channel that never got a segment but averages this much in a turn heard a second voice
# there; Emo in Elephants Dream measured 0.25-0.30 under Sortformer's own segment threshold.
MIN_HIDDEN_ACTIVITY = 0.2
# The analysis child exits with this code when Sortformer runs out of time, so the
# server can tell a timeout apart from a missing or broken model.
SORTFORMER_TIMEOUT_EXIT = 75


class SortformerTimeout(Exception):
    """The Sortformer child exceeded its own time budget."""


class SpeakerScores:
    """Sortformer's activity per frame for each channel, and the channels that became speakers."""

    def __init__(self, frames, labels, speech):
        self.frames = frames
        self.labels = labels
        self.speech = speech

    def activity(self, start, end):
        """Each channel's mean activity over start-end, weighting frames by their overlap."""
        import numpy as np

        first = max(0, int(start / FRAME_SECONDS))
        last = min(len(self.frames), int(np.ceil(end / FRAME_SECONDS)))
        if first >= last:
            return None
        edges = np.arange(first, last) * FRAME_SECONDS
        weights = np.maximum(0, np.minimum(end, edges + FRAME_SECONDS) - np.maximum(start, edges))
        if not weights.any():
            return None
        return np.average(self.frames[first:last], axis=0, weights=weights)

    def recover(self, start, end):
        """The established speaker that clearly dominates start-end, else None."""
        import numpy as np

        activity = self.activity(start, end)
        if activity is None:
            return None
        runner_up, best = np.argsort(activity)[-2:]
        if (self.speech[best] >= MIN_ESTABLISHED_SPEECH_SECONDS and activity[best] >= MIN_RECOVERY_ACTIVITY
                and activity[best] - activity[runner_up] >= MIN_RECOVERY_MARGIN):
            return self.labels[best]
        return None

    def hidden_channel(self, start, end):
        """The most active channel that never got a segment, when it heard a voice in start-end."""
        activity = self.activity(start, end)
        if activity is None:
            return None
        hidden = [channel for channel in range(len(activity))
                  if channel not in self.labels and activity[channel] >= MIN_HIDDEN_ACTIVITY]
        return max(hidden, key=lambda channel: activity[channel], default=None)


def diarize_timeout(duration):
    return max(MIN_TIMEOUT_SECONDS, duration * TIMEOUT_PER_AUDIO_SECOND)


def ready():
    binary = RUNTIME / "sortformer"
    model = RUNTIME / MODEL_BUNDLE
    return binary.is_file() and os.access(binary, os.X_OK) and (model / "weights/weight.bin").is_file()


def expected_frames(duration):
    samples = round(duration * 16000)
    mel = 1 + (samples + MEL_PAD_SAMPLES - MEL_WINDOW_SAMPLES) // MEL_HOP_SAMPLES
    return -(-mel // FRAMES_PER_BLOCK)


def load_timeline(payload, duration):
    import numpy as np

    frames = np.asarray(payload["frameScores"], dtype=np.float32).reshape(-1, SPEAKER_CHANNELS)
    if len(frames) != expected_frames(duration) or not np.all((frames >= 0) & (frames <= 1)):
        raise ValueError("Sortformer returned invalid speaker scores.")

    labels = {}
    spans = []
    boundaries = defaultdict(int)
    speech = Counter()
    timeline_end = len(frames) * FRAME_SECONDS
    for segment in sorted(payload["segments"], key=lambda s: (s["start"], s["speaker"])):
        left, right, channel = segment["start"], segment["end"], segment["speaker"]
        if not (0 <= channel < SPEAKER_CHANNELS and 0 <= left < right <= timeline_end + 1e-6):
            raise ValueError("Sortformer returned an invalid speaker segment.")
        right = min(right, duration)
        if left >= right:
            continue
        label = labels.setdefault(channel, f"speaker-{len(labels) + 1}")
        spans.append((left, right, label))
        speech[channel] += right - left
        boundaries[left] += 1
        boundaries[right] -= 1

    overlaps = []
    active = 0
    for position, delta in sorted(boundaries.items()):
        before = active
        active += delta
        if before < 2 <= active:
            start = position
        elif active < 2 <= before:
            overlaps.append((start, position))

    speakers = [{"id": label, "name": f"Speaker {index}"}
                for index, label in enumerate(labels.values(), 1)]
    return speakers, spans, overlaps, SpeakerScores(frames, labels, speech)


def diarize(path, duration):
    if not ready():
        raise ValueError("NVIDIA Sortformer is not installed. Run tools/install-sortformer.sh.")
    with TemporaryDirectory(prefix="lc-sortformer-") as temp:
        output = Path(temp) / "timeline.json"
        try:
            subprocess.run([RUNTIME / "sortformer", RUNTIME / MODEL_BUNDLE, path, output],
                           capture_output=True, check=True,
                           timeout=diarize_timeout(duration))
            return load_timeline(json.loads(output.read_text()), duration)
        except subprocess.TimeoutExpired as error:
            raise SortformerTimeout("NVIDIA Sortformer ran out of time.") from error
        except subprocess.CalledProcessError as error:
            logging.error("Sortformer failed: %s", error.stderr.decode(errors="replace").strip())
            raise ValueError("NVIDIA Sortformer could not analyze the clip.") from error
        except (OSError, KeyError, TypeError) as error:
            raise ValueError("NVIDIA Sortformer could not produce a speaker timeline.") from error
