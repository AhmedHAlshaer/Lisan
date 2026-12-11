"""Convert each take's voice to its actor's with Seed-VC, when it is installed.

The voice provider still chooses the wording, timing and pronunciation (for example a
designed voice that speaks the dialect); Seed-VC then changes only the timbre to the
actor's sample. Seed-VC runs in its own runtime, so this talks to a worker process.
Any failure, including a worker that stops answering, keeps the unconverted take.
"""

import json
import logging
import queue
import subprocess
import threading
from pathlib import Path

from .cleaning import REPO, sample_rate, write_pcm16_mono

# Seconds for Seed-VC to load its models, and for one take; past either the worker is
# stopped and every later take stays unconverted, so the dub still finishes.
START_TIMEOUT = 600
TAKE_TIMEOUT = 120


class ConvertToActor:
    """Wrap a voice provider so every take it writes is converted to its line's actor.

    Screening then checks the converted take. A take whose speaker has no actor sample
    (reference None) is left as the provider wrote it.
    """

    def __init__(self, provider, python, seed_vc, log_path, *, start_timeout=START_TIMEOUT,
                 take_timeout=TAKE_TIMEOUT, popen=subprocess.Popen, convert=write_pcm16_mono):
        self.provider = provider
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
        stop = self.provider.synthesize(line, reference, dialect, attempt, path, strategy=strategy)
        path = Path(path)
        self.converted = reference is not None and path.is_file() and self.running() and \
            self.convert(path, Path(reference))
        return stop

    def running(self):
        return self.worker is not None and self.worker.poll() is None

    def convert(self, path, reference):
        """Replace the take at `path` with its converted copy; return whether that happened."""
        converted = path.with_name(path.stem + "-actor.wav")
        try:
            self.worker.stdin.write(json.dumps({"source": str(path), "target": str(reference),
                                                "output": str(converted)}) + "\n")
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
                self.write(converted, path, sample_rate(path))
                return True
        except Exception as error:  # A bad converted file keeps the take the provider wrote.
            logging.warning("Voice conversion failed for %s: %s", path.name, error)
        finally:
            converted.unlink(missing_ok=True)
        return False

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
                    self.stop()
        finally:
            if not self.log.closed:
                self.log.close()
