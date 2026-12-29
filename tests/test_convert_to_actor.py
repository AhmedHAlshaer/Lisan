import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

from app.voice import __main__ as voice_cli, convert_worker
from tools.take_selection import StopReason
import numpy

from app.voice.conversion import ConvertToActor, says_its_line, speech_gate, write_converted_take

# A stand-in for app.voice.convert_worker: same protocol, with a way to misbehave.
WORKER = r'''
import json, shutil, sys, time
mode = sys.argv[1]
if mode == "never-ready":
    time.sleep(60)
print("loading models")  # stray text the caller must skip
print(json.dumps({"ready": True}), flush=True)
for count, request in enumerate(sys.stdin):
    job = json.loads(request)
    if (mode, count) in {("hang", 1), ("hang-first", 0)}:
        time.sleep(60)
    if mode == "error":
        print(json.dumps({"error": "RuntimeError: bad"}), flush=True)
        continue
    print(f"conversion seed: {job['seed']}", file=sys.stderr, flush=True)
    shutil.copyfile(job["target"], job["output"])
    print(json.dumps({"ok": True}), flush=True)
'''


def write_wav(path, level, rate=8000):
    with wave.open(str(path), "wb") as track:
        track.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        track.writeframes(bytes([level, 0]) * 100)


def first_byte(path):
    with wave.open(str(path), "rb") as track:
        return track.readframes(1)[0]


class Provider:
    name = "omnivoice"

    def __init__(self):
        self.voices = None

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy):
        write_wav(path, 1)
        return "complete"

    def use_voices(self, voices):
        self.voices = voices


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "worker.py").write_text(WORKER)
        self.actor = self.root / "actor.wav"
        write_wav(self.actor, 9)

    def wrap(self, mode, convert=None, **options):
        def popen(command, **kwargs):
            return subprocess.Popen([sys.executable, "-B", str(self.root / "worker.py"), mode], **kwargs)

        def copy(source, target, rate):
            Path(target).write_bytes(Path(source).read_bytes())
        convert = convert or copy
        converter = ConvertToActor(Provider(), sys.executable, self.root, self.root / "conversion.log",
                                   popen=popen, convert=convert, **options)
        self.addCleanup(converter.close)
        return converter

    def take(self, converter, name, reference="actor"):
        path = self.root / f"{name}.wav"
        converter.synthesize({"speakerId": "a"}, reference and self.actor, "saudi", 1, path, strategy=None)
        return first_byte(path)

    def generate(self, converter, *, references=True, unavailable=False, transcribe=None):
        if __package__:
            from .test_voice import audio, inputs
        else:
            from test_voice import audio, inputs
        from app.voice.generate import generate_takes

        review, adapted, refs = inputs()
        for ref in refs:
            audio(self.root / ref["audioPath"])
        calls = []

        def synthesize(line, reference, dialect, attempt, path, *, strategy):
            calls.append((line["turnId"], attempt))
            audio(path)
            return StopReason.COMPLETE

        provider = converter.provider if isinstance(converter, ConvertToActor) else converter
        provider.synthesize = synthesize
        manifest = generate_takes(self.root, review, "palestinian", adapted, refs if references else [],
                                  converter, transcribe or (lambda _: "بدنا نخيم هون"),
                                  voiced_speakers={"a", "b"}, conversion_unavailable=unavailable)
        return calls, manifest["takes"]

    def test_unavailable_conversion_does_not_resynthesize(self):
        calls, takes = self.generate(Provider(), unavailable=True)
        self.assertEqual(calls, [("t1", 1), ("t2", 1), ("t3", 1)])
        self.assertEqual(len(takes), 3)
        self.assertTrue(all("voice not matched" in take["checks"] for take in takes))

    def test_generation_after_a_worker_timeout_does_not_resynthesize(self):
        converter = self.wrap("hang-first", take_timeout=1)
        with self.assertLogs(level="WARNING"):
            calls, takes = self.generate(converter)
        self.assertFalse(converter.running())
        self.assertEqual(calls, [("t1", 1), ("t2", 1), ("t3", 1)])
        self.assertEqual(len(takes), 3)
        self.assertTrue(all("voice not matched" in take["checks"] for take in takes))

    def test_missing_references_do_not_resynthesize(self):
        calls, takes = self.generate(self.wrap("ok"), references=False)
        self.assertEqual(calls, [("t1", 1), ("t2", 1), ("t3", 1)])
        self.assertEqual(len(takes), 3)
        self.assertTrue(all("voice not matched" in take["checks"] for take in takes))

    def test_conversion_skips_hard_rejected_plain_takes(self):
        converter = self.wrap("ok", convert=lambda *_: None)
        def transcribe(path):
            return "بدنا نخيم هون هون هون" if path.name == "1-1.wav" else "بدنا نخيم هون"
        calls, takes = self.generate(converter, transcribe=transcribe)
        self.assertEqual(calls, [("t1", 1), ("t1", 2), ("t2", 1), ("t3", 1)])
        self.assertEqual(len(takes), 3)
        self.assertEqual((self.root / "conversion.log").read_text().splitlines(),
                         ["conversion seed: 4", "conversion seed: 0", "conversion seed: 0"])

    def test_worker_receives_cue_bounds(self):
        original = self.root / "original.wav"
        converter = self.wrap("ok", source_wav=original, turn_bounds={"t1": (1.25, 2.5)})
        stdin = mock.Mock(wraps=converter.worker.stdin)
        with mock.patch.object(converter.worker, "stdin", stdin):
            take = self.root / "converted.wav"
            converter.synthesize({"turnId": "t1", "slotEnd": 4}, self.actor, "saudi", 1, take, strategy=None)
            job = json.loads(stdin.write.call_args.args[0])
        self.assertEqual((job["original"], job["start"], job["end"]), (str(original.resolve()), 1.25, 2.5))
        self.assertEqual(first_byte(take), 9)
        self.assertTrue(converter.converted)

    @unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("soundfile"),
                         "SciPy and soundfile are unavailable in this Python runtime")
    def test_replacement_keeps_take_format(self):
        write_wav(self.actor, 90, rate=44100)
        converter = self.wrap("ok", convert=write_converted_take)
        take = self.root / "converted.wav"
        converter.synthesize({"turnId": "t1"}, self.actor, "saudi", 1, take, strategy=None)
        with wave.open(str(take), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getnframes()), (8000, 100))
        self.assertGreater(first_byte(take), 1)
        self.assertTrue(converter.converted)

    def test_each_take_becomes_the_actor_and_is_marked(self):
        converter = self.wrap("ok")
        self.assertEqual(self.take(converter, "one"), 9)
        self.assertEqual(converter.name, "omnivoice+seed-vc")
        self.assertEqual(list(self.root.glob("*-actor.wav")), [])

    def test_a_conversion_that_loses_the_words_keeps_the_unconverted_take(self):
        converter = self.wrap("ok", keeps_words=says_its_line(
            lambda path: "أهلا يا فيصل" if first_byte(path) == 1 else "أهلا يا"))
        path = self.root / "rejected.wav"
        with self.assertLogs(level="WARNING"):
            converter.synthesize({"text": "أهلا يا فيصل"}, self.actor, "saudi", 1, path, strategy=None)
        self.assertEqual(first_byte(path), 1)
        self.assertTrue(converter.voice_not_matched)
        self.assertEqual(converter.name, "omnivoice")
        self.assertEqual(list(self.root.glob("*-plain.wav")), [])
        self.assertEqual((self.root / "conversion.log").read_text().splitlines(),
                         ["conversion seed: 0", "conversion seed: 1", "conversion seed: 2", "conversion seed: 3"])

    def test_an_unwritable_conversion_restores_the_take(self):
        def broken(source, target, rate):
            Path(target).write_bytes(b"partial")
            raise ValueError("unreadable converted file")
        converter = self.wrap("ok", convert=broken)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.take(converter, "one"), 1)
        self.assertEqual(converter.name, "omnivoice")
        self.assertEqual(list(self.root.glob("*-plain.wav")), [])

    def test_a_conversion_that_keeps_the_words_is_kept(self):
        converter = self.wrap("ok", keeps_words=lambda plain, path, line, stop: True)
        self.assertEqual(self.take(converter, "one"), 9)
        self.assertEqual(converter.name, "omnivoice+seed-vc")
        self.assertEqual(list(self.root.glob("*-plain.wav")), [])

    def test_best_effort_conversion_can_keep_its_own_words(self):
        check = says_its_line(lambda path: {"said": "أهلا يا", "blurred": "أهلا"}[path])
        line = {"text": "أهلا يا فيصل"}
        self.assertTrue(check("said", "said", line, StopReason.COMPLETE))
        self.assertFalse(check("said", "blurred", line, StopReason.COMPLETE))
        # A converted take that fixes a misheard word in the unconverted take must not be rejected
        # for dropping the unconverted take's non-script hallucination.
        repaired_line = {"text": "عم بحكي إنها عتمة زاباتو"}
        repaired = says_its_line(lambda path: {
            "plain": "يقول أنها عتمة إذاباته",
            "conv": "عم بحكي انها عتمة زعباته",
        }[path])
        self.assertTrue(repaired("plain", "conv", repaired_line, StopReason.COMPLETE))
        converter = self.wrap("ok", keeps_words=says_its_line(lambda path: "أهلا يا"))
        take = self.root / "best-effort.wav"
        converter.synthesize(line, self.actor, "saudi", 1, take, strategy=None)
        self.assertEqual(first_byte(take), 9)
        self.assertFalse(converter.voice_not_matched)

    def test_a_speaker_without_an_actor_sample_is_left_alone(self):
        converter = self.wrap("ok")
        self.assertEqual(self.take(converter, "one", reference=None), 1)
        self.assertEqual(converter.name, "omnivoice")

    def test_a_failed_conversion_keeps_the_take(self):
        converter = self.wrap("error")
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.take(converter, "one"), 1)
            self.assertEqual(converter.name, "omnivoice")
            self.assertTrue(converter.running())  # one bad take doesn't stop the rest
            self.assertEqual(self.take(converter, "two"), 1)

    def test_a_stuck_worker_is_stopped_and_the_rest_stay_unconverted(self):
        converter = self.wrap("hang", take_timeout=1)
        self.assertEqual(self.take(converter, "one"), 9)
        started = time.monotonic()
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.take(converter, "two"), 1)
        self.assertLess(time.monotonic() - started, 10)
        self.assertFalse(converter.running())
        self.assertEqual(self.take(converter, "three"), 1)
        self.assertEqual(converter.name, "omnivoice")

    def test_a_worker_that_never_starts_raises_and_closes_its_log(self):
        with self.assertRaises(RuntimeError):
            self.wrap("never-ready", start_timeout=1)
        log = self.root / "conversion.log"
        self.assertTrue(log.is_file())

    def test_a_missing_runtime_raises_and_closes_its_log(self):
        opened = []
        real_open = open

        def tracking_open(*args, **kwargs):
            handle = real_open(*args, **kwargs)
            opened.append(handle)
            return handle
        with mock.patch("builtins.open", tracking_open), self.assertRaises(OSError):
            ConvertToActor(Provider(), self.root / "missing", self.root, self.root / "conversion.log")
        self.assertTrue(all(handle.closed for handle in opened))

    def test_close_ends_the_worker_and_the_log(self):
        converter = self.wrap("ok")
        converter.close()
        converter.close()
        self.assertFalse(converter.running())
        self.assertTrue(converter.log.closed)

    def test_the_provider_keeps_its_own_settings(self):
        converter = self.wrap("ok")
        converter.use_voices({"a": "voice"})
        self.assertEqual(converter.provider.voices, {"a": "voice"})


class CliTests(unittest.TestCase):
    def run_cli(self, *extra, converter=None, transcribe=None):
        refs = [{"speakerId": "a", "start": 0.0, "end": 1.0, "audioPath": "refs/a.wav"}]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(voice_cli, "read_json", return_value={"turns": [{"id": "t1", "start": 1, "end": 2}]}), \
                mock.patch.object(voice_cli, "read_adapted"), mock.patch.object(voice_cli, "confirmed_lines"), \
                mock.patch.object(voice_cli, "extract_reference_sets", return_value=(refs, [])), \
                mock.patch.object(voice_cli, "join_references", return_value=(refs, {"a": 9.0})) as join, \
                mock.patch.object(voice_cli, "validate_references", return_value={}), \
                mock.patch.object(voice_cli, "local_models", return_value=(Provider(), transcribe)), \
                mock.patch.object(voice_cli, "load_gender_classifier", return_value=None), \
                mock.patch.object(voice_cli, "designed_voices", return_value={"a": "voice"}), \
                mock.patch.object(voice_cli, "ConvertToActor", converter or mock.DEFAULT) as wrap, \
                mock.patch.object(voice_cli, "generate_takes", side_effect=RuntimeError("generation")) as takes, \
                mock.patch.object(sys, "argv", ["voice", tmp, "review.json", "saudi", "adapted.json",
                                                "--source-wav", "source.wav", *extra]), \
                mock.patch("builtins.print") as printed:
            with self.assertRaises(RuntimeError):
                voice_cli.main()
        self.screened_with = takes.call_args.args[6]
        return join, wrap, printed

    def test_conversion_is_off_unless_asked(self):
        _, wrap, _ = self.run_cli("--voices", "designed")
        wrap.assert_not_called()

    def test_designed_voices_converted_to_the_actors_use_the_joined_samples(self):
        join, wrap, _ = self.run_cli("--voices", "designed", "--convert-to-actor")
        join.assert_called_once()
        wrap.assert_called_once()
        self.assertEqual(wrap.call_args.kwargs["turn_bounds"], {"t1": (1, 2)})
        self.assertEqual(wrap.call_args.kwargs["source_wav"], Path("source.wav"))
        self.assertIsNotNone(wrap.call_args.kwargs["keeps_words"])  # every conversion is word-checked

    def test_a_converted_take_is_heard_once_by_the_word_check_and_screening(self):
        heard = []

        def transcribe(path):
            heard.append(path)
            return "أهلا يا فيصل"
        _, wrap, _ = self.run_cli("--convert-to-actor", transcribe=transcribe)
        with tempfile.TemporaryDirectory() as tmp:
            take = Path(tmp) / "take.wav"
            write_wav(take, 9)
            plain = Path(tmp) / "plain.wav"
            write_wav(plain, 1)
            self.assertTrue(wrap.call_args.kwargs["keeps_words"](plain, take, {"text": "أهلا يا فيصل"},
                                                                 StopReason.COMPLETE))
            self.assertEqual(self.screened_with(take), "أهلا يا فيصل")
        self.assertEqual(heard, [plain, take], "the converted take was transcribed twice")

    def test_the_worker_is_closed_even_when_generation_fails(self):
        class Converter:
            closed = False

            def __init__(self, provider, *args, **options):
                self.provider = provider

            def close(self):
                Converter.closed = True
        self.run_cli("--convert-to-actor", converter=Converter)
        self.assertTrue(Converter.closed)

    def test_an_unavailable_converter_announces_the_review_flag(self):
        broken = mock.Mock(side_effect=RuntimeError("Seed-VC could not start"))
        _, _, printed = self.run_cli("--convert-to-actor", converter=broken)
        self.assertIn("unconverted takes will be marked voice not matched", printed.call_args.args[0])


class WorkerTests(unittest.TestCase):
    def test_worker_defaults_and_mps_compatibility(self):
        torch = mock.Mock()
        torch.cuda.is_available.return_value = False
        torch.backends.mps.is_available.return_value = True
        torch.device.return_value = SimpleNamespace(type="mps")
        torch.inference_mode.side_effect = nullcontext
        low_rate, high_rate = mock.Mock(), mock.Mock()
        rmvpe = SimpleNamespace(infer_from_audio=mock.Mock(return_value=numpy.ones(20, dtype="float64")))

        def convert(*args, **options):
            yield from ()
            return model.rmvpe.infer_from_audio(numpy.zeros(1600, dtype="float32"))

        model = SimpleNamespace(bigvgan_model=low_rate, bigvgan_44k_model=high_rate,
                                rmvpe=rmvpe, convert_voice=mock.Mock(side_effect=convert))
        writer = mock.Mock()
        modules = {"torch": torch, "soundfile": SimpleNamespace(write=writer),
                   "seed_vc_wrapper": SimpleNamespace(SeedVCWrapper=mock.Mock(return_value=model))}
        job = {"source": "take.wav", "target": "actor.wav", "output": "out.wav", "seed": 4}
        requests = [job, dict(job, f0_condition=False, auto_f0_adjust=False, pitch_shift=1.5)]
        answers = io.StringIO()
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "argv", ["worker", "--seed-vc", "."]), \
                mock.patch.object(sys, "path", sys.path.copy()), mock.patch.object(sys, "stdout", answers), \
                mock.patch.object(sys, "stdin", io.StringIO("".join(json.dumps(row) + "\n" for row in requests))), \
                mock.patch.object(convert_worker.os, "chdir"):
            convert_worker.main()
        self.assertEqual([json.loads(line) for line in answers.getvalue().splitlines()],
                         [{"ready": True}, {"ok": True}, {"ok": True}])
        for wrapped, module in [(model.bigvgan_model, low_rate), (model.bigvgan_44k_model, high_rate)]:
            self.assertIsInstance(wrapped, convert_worker.OnCpu)
            self.assertIs(wrapped.module, module.cpu.return_value)
        for call, write, expected in zip(model.convert_voice.call_args_list, writer.call_args_list,
                                         [(True, True, 0.0, 44100), (False, False, 1.5, 22050)]):
            self.assertEqual((call.kwargs["f0_condition"], call.kwargs["auto_f0_adjust"],
                              call.kwargs["pitch_shift"], write.args[2]), expected)
            self.assertEqual(write.args[1].dtype, numpy.float32)

    def test_pitch_math_clamping_cache_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference, source = Path(tmp) / "actor.wav", Path(tmp) / "original.wav"
            reference.touch()
            source.touch()
            job = {"target": str(reference), "original": str(source), "start": 1.0, "end": 2.0}
            audio = numpy.zeros(16000, dtype="float32")
            load = mock.Mock(return_value=(audio, 16000))
            infer = mock.Mock()
            model = SimpleNamespace(rmvpe=SimpleNamespace(infer_from_audio=infer))
            estimate = convert_worker.estimate_pitch_shift
            with mock.patch.dict(sys.modules, {"librosa": SimpleNamespace(load=load)}):
                for turn, expected in [(110, 12 * numpy.log2(1.1)), (200, 4), (51, -4), (50, 0)]:
                    with self.subTest(turn=turn):
                        infer.reset_mock(side_effect=True)
                        infer.side_effect = [numpy.full(10, 100), numpy.full(15, turn)]
                        cache = {}
                        self.assertAlmostEqual(estimate(model, job, cache), expected)
                        self.assertAlmostEqual(estimate(model, job, cache), expected)
                        self.assertEqual(infer.call_count, 2)
                        self.assertIs(infer.call_args.args[0], audio)
                        load.assert_called_with(str(source), sr=16000, mono=True, dtype=numpy.float32,
                                                offset=1.0, duration=1.0)
                infer.side_effect = [numpy.full(10, 100), numpy.full(14, 110)]
                self.assertEqual(estimate(model, job, {}), 0)
                infer.side_effect = RuntimeError("RMVPE failed")
                self.assertEqual(estimate(model, job, {}), 0)
                self.assertEqual(estimate(model, dict(job, original=str(source) + ".missing"), {}), 0)
                self.assertEqual(estimate(model, {"target": str(reference)}, {}), 0)


class SpeechGateTests(unittest.TestCase):
    """Seed-VC invents sound in a take's silences; the gate keeps only the original's speech."""

    RATE = 8000

    def gate_for(self, speech_seconds, silence_seconds):
        times = numpy.arange(round(speech_seconds * self.RATE)) / self.RATE
        speech = 0.5 * numpy.sin(2 * numpy.pi * 200 * times)
        return speech_gate(numpy.concatenate([speech, numpy.zeros(round(silence_seconds * self.RATE))]),
                           self.RATE)

    def test_speech_passes_and_the_silence_after_it_is_muted(self):
        gain = self.gate_for(0.5, 0.5)
        self.assertTrue(numpy.allclose(gain[:round(0.49 * self.RATE)], 1))
        self.assertTrue(numpy.allclose(gain[round(0.6 * self.RATE):], 0))

    def test_the_end_of_the_speech_keeps_a_margin(self):
        gain = self.gate_for(0.5, 0.5)
        self.assertTrue(numpy.allclose(gain[round(0.5 * self.RATE):round(0.53 * self.RATE)], 1))

    def test_an_all_silent_take_lets_nothing_through(self):
        self.assertFalse(speech_gate(numpy.zeros(self.RATE), self.RATE).any())
        self.assertEqual(len(speech_gate(numpy.zeros(0), self.RATE)), 0)

    def test_a_very_short_take_keeps_its_margin_in_place(self):
        # 50 ms: speech only in the last 10 ms, and every sample lies within the 40 ms margin.
        take = numpy.zeros(round(0.05 * self.RATE))
        take[round(0.04 * self.RATE):] = 0.5
        self.assertTrue(numpy.allclose(speech_gate(take, self.RATE), 1))

    def test_the_gate_matches_the_take_length(self):
        self.assertEqual(len(self.gate_for(0.3333, 0.1)), round(0.3333 * self.RATE) + round(0.1 * self.RATE))


if __name__ == "__main__":
    unittest.main()
