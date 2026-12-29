"""Convert each take's voice to its actor's with Seed-VC, when it is installed.

The voice provider still chooses the wording, timing and pronunciation (for example a
designed voice that speaks the dialect). Seed-VC uses the actor's timbre and baseline
pitch, with a pitch offset from the original cue when available. It runs in its own
runtime, so this talks to a worker process.
Any failure, including a worker that stops answering or a converted take that no
longer says its line, keeps the unconverted take.
"""

import json
import logging
import queue
import shutil
import subprocess
import threading
from pathlib import Path

from app.audio.activity import active_frames, frame_length, frame_power
from tools.take_selection import SOFT_SCREENING_ISSUES, normalized_words, review_take

from .cleaning import REPO, read_mono, sample_rate, write_pcm16

# Seconds for Seed-VC to load its models, and for one take; past either the worker is
# stopped and every later take stays unconverted, so the dub still finishes.
START_TIMEOUT = 600
TAKE_TIMEOUT = 120
CONVERSION_ATTEMPTS = 4
CONVERSION_SIMILARITY_MARGIN = 0.05
# Seed-VC invents sound where a take is silent, such as a burst after the last word. A
# converted take may only sound where the original had speech: 10 ms frames within
# SPEECH_RANGE_DB of the original's loudest, widened by GATE_PAD_SECONDS, faded over GATE_RAMP_SECONDS.
SPEECH_RANGE_DB = 50.0
# PCM16's noise floor: a take with no frame above it has no speech to keep.
SILENCE_DB = -96.0
GATE_FRAME_SECONDS = 0.01
GATE_PAD_SECONDS = 0.04
GATE_RAMP_SECONDS = 0.01


def speech_gate(original, rate):
    """Return a gain per sample of `original` (mono floats): 1 near its speech, 0 in its silences."""
    import numpy

    if len(original) == 0:
        return numpy.zeros(0, dtype="float32")
    frame = frame_length(rate, GATE_FRAME_SECONDS)
    speech = active_frames(frame_power(original, rate, GATE_FRAME_SECONDS), SPEECH_RANGE_DB, SILENCE_DB)
    reach = round(GATE_PAD_SECONDS / GATE_FRAME_SECONDS)
    # Pad by the margin so the window stays centred on each frame, however short the take.
    widened = numpy.convolve(numpy.pad(speech, reach), numpy.ones(2 * reach + 1), "valid") > 0
    gain = numpy.repeat(widened.astype("float32"), frame)[:len(original)]
    ramp = max(1, round(GATE_RAMP_SECONDS * rate))
    # Pad with the edge values so speech at the very start or end of the take is not faded.
    edged = numpy.pad(gain, (ramp // 2, ramp - 1 - ramp // 2), mode="edge")
    return numpy.convolve(edged, numpy.ones(ramp, dtype="float32") / ramp, "valid")


def write_converted_take(converted, take, rate):
    """Replace `take` with `converted` at the take's rate and length, silent wherever the take was."""
    import numpy

    original = read_mono(take, rate)
    samples = read_mono(converted, rate)
    # Seed-VC's frames can end a few ms off; keep the length the take was made to fit.
    samples = numpy.pad(samples[:len(original)], (0, max(0, len(original) - len(samples))))
    write_pcm16(samples * speech_gate(original, rate), take, rate)


def says_its_line(transcribe):
    """Compare the converted audio with the actual take, not an ideal reading."""
    def keeps_words(plain, converted, line, stop):
        original, heard = transcribe(plain), transcribe(converted)
        before = review_take(line["text"], original, stop)
        after = review_take(line["text"], heard, stop)
        added = set(after.issues) - set(before.issues)
        if (added - (set(SOFT_SCREENING_ISSUES) - {"missing_words"})
                or (after.changes_negation and not before.changes_negation)
                or after.similarity < before.similarity - CONVERSION_SIMILARITY_MARGIN):
            return False
        # If the converted take still misses script words, check that it did not drop any
        # script word the unconverted take actually said (ignoring non-script mishearings).
        if "missing_words" in after.issues:
            script_words = set(normalized_words(line["text"]))
            kept_script = [word for word in normalized_words(original or "") if word in script_words]
            if kept_script:
                relative = review_take(" ".join(kept_script), heard, stop)
                return "missing_words" not in relative.issues and not relative.changes_negation
        return True

    return keeps_words


class ConvertToActor:
    """Wrap a voice provider so every take it writes is converted to its line's actor.

    Screening then checks the converted take. A take whose speaker has no actor sample
    (reference None) is left as the provider wrote it. `keeps_words(plain, converted, line, stop)`, when
    given, must accept a converted take, or the unconverted one is kept.
    """

    def __init__(self, provider, python, seed_vc, log_path, *, start_timeout=START_TIMEOUT,
                 take_timeout=TAKE_TIMEOUT, popen=subprocess.Popen, convert=write_converted_take, keeps_words=None,
                 source_wav=None, turn_bounds=None):
        self.source_wav = Path(source_wav).resolve() if source_wav is not None else None
        self.turn_bounds = turn_bounds or {}
        self.provider = provider
        self.keeps_words = keeps_words
        self.converted = False
        self.take_timeout = take_timeout
        self.write = convert
        self.worker = None
        self.answers = queue.Queue()
        self.log = open(log_path, "a")
        try:
            if not Path(python).is_file():
                raise OSError(f"no Seed-VC runtime at {python}")
            self.worker = popen([str(python), "-B", "-m", "app.voice.convert_worker", "--seed-vc", str(seed_vc)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                cwd=REPO)
            threading.Thread(target=self.read_answers, args=(self.worker.stdout,), daemon=True).start()
            if "ready" not in self.reply(start_timeout):
                raise RuntimeError("Seed-VC could not start; see the conversion log.")
        except BaseException:
            self.stop()
            self.close()
            raise

    @property
    def name(self):
        """The provider's name, marked +seed-vc when the last take was converted."""
        return f"{self.provider.name}+seed-vc" if self.converted else self.provider.name

    def __getattr__(self, name):
        return getattr(self.provider, name)  # design, use_voices and the rest stay the provider's

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy):
        return self.synthesize_screened(line, reference, dialect, attempt, path, strategy=strategy)

    def synthesize_screened(self, line, reference, dialect, attempt, path, *, strategy, eligible=None):
        self.converted = False
        stop = self.provider.synthesize(line, reference, dialect, attempt, path, strategy=strategy)
        path = Path(path)
        if self.can_convert(reference) and path.is_file() and (eligible is None or eligible(path, stop)):
            for retry in range(CONVERSION_ATTEMPTS):
                if not self.running():
                    break
                seed = (attempt - 1) * CONVERSION_ATTEMPTS + retry
                if self.convert(path, Path(reference), line, stop, seed):
                    self.converted = True
                    break
        return stop

    @property
    def voice_not_matched(self):
        return not self.converted

    def can_convert(self, reference):
        return reference is not None and self.running()

    def running(self):
        return self.worker is not None and self.worker.poll() is None

    def convert(self, path, reference, line, stop, seed):
        """Replace the take at `path` with its converted copy; return whether that happened."""
        converted = path.with_name(path.stem + "-actor.wav")
        job = {"source": str(path), "target": str(reference), "output": str(converted), "seed": seed}
        bounds = self.turn_bounds.get(line.get("turnId"))
        if self.source_wav is not None and bounds is not None:
            job.update(original=str(self.source_wav), start=bounds[0], end=bounds[1])
        try:
            self.worker.stdin.write(json.dumps(job) + "\n")
            self.worker.stdin.flush()
        except OSError as error:
            logging.warning("Voice conversion stopped (%s); keeping the unconverted takes.", error)
            self.stop()
            return False
        answer = self.reply(self.take_timeout)
        try:
            if "timeout" in answer:
                logging.warning("Voice conversion took over %s s on %s; keeping the unconverted takes.",
                                self.take_timeout, path.name)
                self.stop()
            elif "error" in answer or not converted.is_file():
                logging.warning("Voice conversion failed for %s: %s", path.name, answer.get("error"))
            else:
                return self.replace_take(path, converted, line, stop)
        finally:
            converted.unlink(missing_ok=True)
        return False

    def replace_take(self, path, converted, line, stop):
        """Write the converted take over `path`, restoring the provider's take if it fails or loses words."""
        plain = path.with_name(path.stem + "-plain.wav")
        shutil.copyfile(path, plain)
        kept = False
        try:
            self.write(converted, path, sample_rate(path))
            kept = self.keeps_words is None or self.keeps_words(plain, path, line, stop)
            if not kept:
                logging.warning("Voice conversion lost words in %s; keeping the unconverted take.", path.name)
        except Exception as error:  # A bad converted file keeps the take the provider wrote.
            logging.warning("Voice conversion failed for %s: %s", path.name, error)
        finally:
            if kept:
                plain.unlink()
            else:
                plain.replace(path)
        return kept

    def read_answers(self, stream):
        """Queue each JSON answer from the worker, skipping stray printed text."""
        try:
            for line in stream:
                try:
                    answer = json.loads(line)
                except ValueError:
                    continue
                if isinstance(answer, dict):
                    self.answers.put(answer)
        except (OSError, ValueError):
            pass
        finally:
            stream.close()
            self.answers.put({"error": "Seed-VC stopped"})

    def reply(self, timeout):
        try:
            return self.answers.get(timeout=timeout)
        except queue.Empty:
            return {"timeout": True}

    def stop(self):
        if self.running():
            self.worker.kill()
            self.worker.wait()
        if self.worker is not None and not self.worker.stdin.closed:
            try:
                self.worker.stdin.close()
            except OSError:
                pass  # The pipe was already broken by the stopped worker.

    def close(self):
        """End the worker and close the log; safe to call more than once and on any exit path."""
        try:
            if self.running():
                try:
                    self.worker.stdin.close()
                    self.worker.wait(timeout=30)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        finally:
            self.stop()  # also closes the pipe of a worker that had already ended
            if not self.log.closed:
                self.log.close()
