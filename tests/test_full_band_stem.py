"""Proof for #162: actors are copied from a 48 kHz dialogue stem of the original media.

Before the fix the dub separated the 16 kHz analysis WAV, so every actor sample lost the
voice above 8 kHz, export separated the original a second time, and caches made from the
16 kHz stem were reused.
"""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import wave
from pathlib import Path
from unittest.mock import patch

from app.dub_jobs import DIALOGUE_STEM_NAME, LocalStages

try:
    import numpy as np
except ImportError:
    np = None

try:
    from scipy.io import wavfile as scipy_wavfile
except ImportError:
    scipy_wavfile = None

FULL_BAND = 48_000
ANALYSIS = 16_000


def write_wav(path, rate, seconds=1.0, samples=None):
    if samples is None:
        samples = [0.1 * ((i // 20) % 2 * 2 - 1) for i in range(round(rate * seconds))]
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(b"".join(int(value * 32767).to_bytes(2, "little", signed=True) for value in samples))


def wav_rate(path):
    with wave.open(str(path), "rb") as stream:
        return stream.getframerate()


def review(sha="0" * 64):
    turns = [{"id": f"turn-{i}", "speakerId": speaker, "start": start, "end": start + 1.5, "overlap": False,
              "text": "Calm words here."} for i, (speaker, start) in enumerate((("a", 0.0), ("b", 2.0)))]
    return {"version": 1, "sourceId": sha, "revision": 1, "approved": True, "turns": turns}


class FakeRuntime:
    """Stands in for the export runtime: records each stage and writes what it would."""

    def __init__(self, *, full_band=True, analysis=True):
        self.full_band, self.analysis = full_band, analysis
        self.calls = []

    def __call__(self, python, stage, *args, timeout):
        self.calls.append((stage, args))
        if stage != "export.stem":
            return "{}"
        source, output = Path(args[0]), Path(args[1])
        if "--soundtrack" in args:
            if not self.full_band:
                raise ValueError("Local export.stem failed. afconvert could not decode the original.")
            write_wav(output, FULL_BAND)
            Path(args[args.index("--soundtrack") + 1]).write_bytes(b"soundtrack")
            return ""
        if not self.analysis:
            raise ValueError("Local export.stem failed. The separator could not run.")
        write_wav(output, ANALYSIS)
        return ""

    def stems(self):
        return [args for stage, args in self.calls if stage == "export.stem"]


class UploadCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.upload = Path(directory.name) / "upload"
        self.upload.mkdir()
        self.wav = self.upload / "analysis.wav"
        write_wav(self.wav, ANALYSIS)
        self.original = self.upload / "original.mp4"
        self.original.write_bytes(b"original media")
        self.model = Path(directory.name) / "separator.onnx"
        self.model.write_bytes(b"model")
        self.stem = self.upload / DIALOGUE_STEM_NAME

    def stages(self, model=None):
        return LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), model or self.model,
                           names_dir=self.upload.parent / "names")


class FullBandStemTest(UploadCase):
    def test_the_stem_is_separated_at_48_khz_from_the_original_media(self):
        runtime = FakeRuntime()
        with patch.object(LocalStages, "run", side_effect=runtime):
            stem = self.stages().dialogue_stem(self.wav)
        self.assertEqual(stem, self.stem)
        self.assertEqual(wav_rate(stem), FULL_BAND)
        self.assertEqual(wav_rate(self.wav), ANALYSIS, "The analysis WAV for speech recognition stays 16 kHz.")
        [args] = runtime.stems()
        self.assertEqual(Path(args[0]), self.original)

    def test_an_old_16_khz_stem_is_replaced_not_reused(self):
        write_wav(self.stem, ANALYSIS)
        runtime = FakeRuntime()
        with patch.object(LocalStages, "run", side_effect=runtime):
            self.assertEqual(wav_rate(self.stages().dialogue_stem(self.wav)), FULL_BAND)
            self.assertEqual(wav_rate(self.stages().dialogue_stem(self.wav)), FULL_BAND)
        self.assertEqual(len(runtime.stems()), 1, "A 48 kHz stem on disk is reused.")

    def test_a_failed_full_band_separation_falls_back_to_the_16_khz_stem_with_a_warning(self):
        runtime = FakeRuntime(full_band=False)
        stages = self.stages()
        with patch.object(LocalStages, "run", side_effect=runtime), self.assertLogs(level="WARNING") as logs:
            stem = stages.dialogue_stem(self.wav)
            self.assertEqual(stages.dialogue_stem(self.wav), stem)
        self.assertEqual(stem, self.stem)
        self.assertEqual(wav_rate(stem), ANALYSIS)
        self.assertIn("16 kHz", "\n".join(logs.output))
        sources = [Path(args[0]) for args in runtime.stems()]
        self.assertEqual(sources, [self.original, self.wav], "Full band is tried once per session, then 16 kHz.")
        self.assertEqual(sorted(path.name for path in self.upload.iterdir()),
                         ["analysis.wav", "dialogue.wav", "original.mp4"], "No partial files are left.")

    def test_when_both_separations_fail_the_mix_is_used_with_a_warning(self):
        runtime = FakeRuntime(full_band=False, analysis=False)
        with patch.object(LocalStages, "run", side_effect=runtime), self.assertLogs(level="WARNING") as logs:
            self.assertEqual(self.stages().dialogue_stem(self.wav), self.wav)
        self.assertIn("original mix", "\n".join(logs.output))
        self.assertFalse(self.stem.exists())

    def test_without_a_separator_an_existing_stem_or_the_mix_is_used(self):
        stages = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None)
        with patch.object(LocalStages, "run", side_effect=AssertionError("nothing may separate")):
            self.assertEqual(stages.dialogue_stem(self.wav), self.wav)
            write_wav(self.stem, ANALYSIS)
            self.assertEqual(stages.dialogue_stem(self.wav), self.stem)


class OneSeparationTest(UploadCase):
    def test_export_reuses_the_soundtrack_saved_with_the_stem(self):
        runtime = FakeRuntime()
        job = self.upload / "job"
        job.mkdir()
        with patch.object(LocalStages, "run", side_effect=runtime), \
                patch("app.export.manifest.validate_manifest", side_effect=lambda value, *args: value):
            stages = self.stages()
            stages.dialogue_stem(self.wav)  # translation votes genders from the stem
            stages.dialogue_stem(self.wav)  # the voice stage copies actors from it
            for dialect in ("egyptian", "saudi"):
                stages.export(job, self.original, review(), dialect, {})
        self.assertEqual(len(runtime.stems()), 1, "One separation per upload.")
        exports = [args for stage, args in runtime.calls if stage == "export"]
        self.assertEqual(len(exports), 2)
        [saved] = self.upload.glob("soundtrack-*.wav")
        for args in exports:
            self.assertEqual(Path(args[args.index("--soundtrack") + 1]), saved)

    def test_a_soundtrack_from_another_model_is_not_reused(self):
        runtime = FakeRuntime()
        other = self.model.with_name("other.onnx")
        other.write_bytes(b"another model")
        with patch.object(LocalStages, "run", side_effect=runtime), \
                patch("app.export.manifest.validate_manifest", side_effect=lambda value, *args: value):
            self.stages().dialogue_stem(self.wav)
            self.stages(other).export(self.upload, self.original, review(), "egyptian", {})
        [export] = [args for stage, args in runtime.calls if stage == "export"]
        self.assertNotIn("--soundtrack", export)

    def test_without_a_saved_soundtrack_export_separates_itself(self):
        with patch.object(LocalStages, "run", return_value="{}") as run, \
                patch("app.export.manifest.validate_manifest", side_effect=lambda value, *args: value):
            self.stages().export(self.upload, self.original, review(), "egyptian", {})
        self.assertNotIn("--soundtrack", run.call_args.args)


class StemCacheKeyTest(UploadCase):
    def test_the_gender_cache_key_changes_with_the_stem_rate(self):
        stages = self.stages()
        keys = {"mix": stages.genders_path(self.wav, review())}
        for rate in (ANALYSIS, FULL_BAND):
            write_wav(self.stem, rate)
            keys[rate] = stages.genders_path(self.wav, review())
            self.assertEqual(stages.genders_path(self.stem, review()), keys[rate],
                             "Translation and the voice stage look up the same votes.")
        self.assertEqual(len(set(keys.values())), 3, keys)

    def test_votes_saved_from_a_16_khz_stem_are_not_reused_for_the_48_khz_stem(self):
        write_wav(self.stem, ANALYSIS)
        old = self.stages().genders_path(self.wav, review())
        old.parent.mkdir(parents=True)
        old.write_text(json.dumps({"a": "female", "b": "female"}))
        votes = subprocess.CompletedProcess([], 0, stdout=json.dumps({"a": "male", "b": "female"}))
        runtime = FakeRuntime()

        def run(python, stage, *args, timeout):
            if stage == "voice.genders":
                self.assertEqual(wav_rate(args[0]), FULL_BAND)
                return votes.stdout
            return runtime(python, stage, *args, timeout=timeout)

        with patch.object(LocalStages, "run", side_effect=run):
            self.assertEqual(self.stages().find_genders(self.wav, review()), {"a": "male", "b": "female"})

    def test_screened_takes_made_from_a_16_khz_stem_are_voiced_again(self):
        from app.dialect.manifest import line_identity, source_identity

        job = self.upload / "job"
        job.mkdir()
        sha = hashlib.sha256(b"original media").hexdigest()
        transcript = review(sha)
        dialect = "egyptian"
        adapted = {**source_identity(transcript, dialect),
                   "lines": [{**line_identity(turn), "text": "رايح فين", "issues": []} for turn in transcript["turns"]]}
        stages = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None)
        voiced = []

        def screen(job, wav, review, dialect, adapted, turn_ids, *runtime):
            voiced.append((wav_rate(wav), sorted(turn_ids)))
            takes = []
            for turn in review["turns"]:
                if turn["id"] in turn_ids:
                    path = job / f"{len(voiced)}-{turn['id']}.wav"
                    write_wav(path, 24_000, 0.5)
                    takes.append({key: turn[key] for key in ("speakerId", "start", "end")} | {
                        "turnId": turn["id"], "audioPath": path.name, "duration": 0.5,
                        "provider": "fixture", "checks": ["fits_cue"]})
            return {"takes": takes, "failures": []}

        with patch.object(LocalStages, "screen", side_effect=screen):
            write_wav(self.stem, ANALYSIS)
            stages.voice(job, self.wav, transcript, dialect, adapted)
            stages.voice(job, self.wav, transcript, dialect, adapted)
            write_wav(self.stem, FULL_BAND)
            stages.voice(job, self.wav, transcript, dialect, adapted)
        self.assertEqual(voiced, [(ANALYSIS, ["turn-0", "turn-1"]), (FULL_BAND, ["turn-0", "turn-1"])])


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class StemConsumersTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def voice_stem(self, rate, path=None):
        """Two speakers: a 120 Hz voice with a 10 kHz partial, then a 220 Hz voice."""
        path = path or self.root / f"stem-{rate}.wav"
        time = np.arange(round(3.5 * rate)) / rate
        low = 0.3 * np.sin(2 * np.pi * 120 * time) + (0.05 * np.sin(2 * np.pi * 10_000 * time) if rate > 20_000 else 0)
        high = 0.3 * np.sin(2 * np.pi * 220 * time)
        signal = np.where(time < 2.0, low, high)
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes((signal * 32767).astype("<i2").tobytes())
        return path

    def test_actor_samples_keep_the_48_khz_stem_rate(self):
        from app.voice.references import extract_reference_sets, join_references

        turn = {"overlap": False, "text": "Calm words here."}
        transcript = {**review(), "turns": [
            {**turn, "id": "turn-0", "speakerId": "a", "start": 0.2, "end": 1.4},
            {**turn, "id": "turn-1", "speakerId": "a", "start": 1.5, "end": 1.95},
            {**turn, "id": "turn-2", "speakerId": "b", "start": 2.0, "end": 3.5},
        ]}
        stem = self.voice_stem(FULL_BAND)
        first, alternates = extract_reference_sets(self.root, stem, transcript, count=2)
        joined, _ = join_references(self.root, stem, transcript, first)
        samples = [self.root / row["audioPath"] for row in first + alternates + joined]
        self.assertTrue(samples)
        for path in samples:
            self.assertEqual(wav_rate(path), FULL_BAND, path)
        [actor] = [self.root / row["audioPath"] for row in first if row["speakerId"] == "a"]
        with wave.open(str(actor), "rb") as stream:
            spectrum = np.abs(np.fft.rfft(np.frombuffer(stream.readframes(stream.getnframes()), "<i2")))
        bins = np.fft.rfftfreq(2 * len(spectrum) - 2, 1 / FULL_BAND)
        self.assertGreater(spectrum[np.argmin(abs(bins - 10_000))], 100 * np.median(spectrum),
                           "The actor's voice above 8 kHz reaches the sample.")

    def test_pitch_and_gender_votes_read_the_stem_at_its_own_rate(self):
        from app.voice import genders

        rates = []

        def classify(samples, rate):
            rates.append(rate)
            return {"male": 1.0} if rate else {}

        transcript = review()
        for rate in (ANALYSIS, FULL_BAND):
            path = self.voice_stem(rate)
            pitches = genders.dialogue_pitches(path, transcript)
            self.assertAlmostEqual(pitches["a"], 120, delta=2)
            self.assertAlmostEqual(pitches["b"], 220, delta=3)
            genders.classify_speakers(path, transcript, classify, separated_dialogue=True)
        self.assertEqual(set(rates), {ANALYSIS, FULL_BAND})

    def write_voice(self, rate, whine=0.0):
        """A quiet 120 Hz voice, optionally under a loud 12.3 kHz whine above the pitch band."""
        time = np.arange(round(3.5 * rate)) / rate
        signal = 0.025 * np.sin(2 * np.pi * 120 * time) + whine * np.sin(2 * np.pi * 12_300 * time)
        path = self.root / f"voice-{rate}-{whine}.wav"
        write_wav(path, rate, samples=signal)
        return path

    def test_out_of_band_energy_does_not_become_a_voice_pitch(self):
        from app.voice import genders

        transcript = {**review(), "turns": review()["turns"][:1]}
        transcript["turns"][0]["end"] = 3.5
        male = lambda samples, rate: {"male": 1.0, "female": 0.0}
        cases = [(ANALYSIS, 0.0), (FULL_BAND, 0.0), (FULL_BAND, 0.1), (44_100, 0.1)]
        for rate, whine in cases:
            with self.subTest(rate=rate, whine=whine):
                path = self.write_voice(rate, whine)
                self.assertAlmostEqual(genders.dialogue_pitches(path, transcript)["a"], 120, delta=2,
                                       msg="A whine above the pitch band must not alias into it.")
                self.assertEqual(genders.classify_speakers(path, transcript, male, separated_dialogue=True),
                                 {"a": "male"})

    def test_the_gender_classifier_receives_16_khz(self):
        from types import ModuleType

        from app.voice import local

        seen = []
        transformers = ModuleType("transformers")
        transformers.AutoFeatureExtractor = transformers.AutoModelForAudioClassification = type(
            "Loader", (), {"from_pretrained": staticmethod(lambda *args, **kwargs: None)})
        transformers.pipeline = lambda *args, **kwargs: lambda audio: seen.append(audio) or [
            {"label": "male", "score": 1.0}]
        signal = ModuleType("scipy.signal")
        signal.resample_poly = lambda samples, up, down: np.asarray(samples)[::down // up]
        with patch.dict("sys.modules", {"transformers": transformers, "scipy.signal": signal}):
            classify = local.load_gender_classifier(self.root)
            classify(np.zeros(FULL_BAND, dtype="float32"), FULL_BAND)
        [audio] = seen
        self.assertEqual(audio["sampling_rate"], ANALYSIS)
        self.assertEqual(len(audio["raw"]), ANALYSIS)

    def test_speech_recognition_receives_16_khz_from_a_48_khz_file(self):
        from app.voice import local

        seen = []
        whisper = object.__new__(local.Whisper)
        whisper.numpy = np
        whisper.soundfile = type("SoundFile", (), {"read": staticmethod(
            lambda path, dtype: (np.zeros(FULL_BAND, dtype="float32"), FULL_BAND))})
        whisper.resample = lambda samples, up, down: samples[::down // up]
        whisper.recognize = lambda audio, **kwargs: seen.append(audio) or {"text": "كلام"}
        self.assertEqual(whisper.transcribe("take.wav", "arabic"), "كلام")
        [audio] = seen
        self.assertEqual((audio["sampling_rate"], len(audio["raw"])), (ANALYSIS, ANALYSIS))

    def test_timing_reads_speech_at_the_stem_rate(self):
        from app.timing import measure, report

        runs = {}
        for rate in (ANALYSIS, FULL_BAND):
            audio = report.read_audio(self.voice_stem(rate))
            self.assertEqual(audio.rate, rate)
            runs[rate] = [(round(a, 2), round(b, 2)) for a, b in measure.detect_runs(audio)]
        self.assertEqual(runs[ANALYSIS], runs[FULL_BAND])


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class SeparateOriginalTest(unittest.TestCase):
    """The export runtime's half: one separation gives the stem and the export soundtrack."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.saved = {}

    def wavfile(self):
        from types import ModuleType

        module = ModuleType("scipy.io.wavfile")
        module.write = lambda path, rate, samples: self.saved.update({Path(path): (rate, np.array(samples))})
        module.read = lambda path: self.saved[Path(path)]
        return module

    def test_the_stem_is_mono_48_khz_on_the_analysis_timeline_and_the_soundtrack_is_saved(self):
        from app.export import stem

        rate = FULL_BAND
        decoded = np.zeros((rate, 2), dtype=np.float32)
        decoded[: rate // 2] = 0.4  # speech in the first half
        start = rate // 10  # the playback timeline starts the track 0.1 s late
        timeline = np.zeros((rate + start, 2), dtype=np.float32)
        timeline[start:] = decoded
        separated = []

        def background(original, model):
            separated.append(model)
            return original * 0.5  # half of every sample is soundtrack

        with patch.dict("sys.modules", {"scipy.io.wavfile": self.wavfile()}), \
                patch.object(stem, "background", side_effect=background), \
                patch.object(stem, "read_original", return_value=(decoded, timeline, start)):
            stem.separate_original(self.root / "original.mp4", self.root / "dialogue.wav",
                                   self.root / "soundtrack.wav", "model.onnx")
        self.assertEqual(separated, ["model.onnx"])
        with wave.open(str(self.root / "dialogue.wav"), "rb") as stream:
            self.assertEqual((stream.getframerate(), stream.getnchannels(), stream.getsampwidth()),
                             (FULL_BAND, 1, 2))
            samples = np.frombuffer(stream.readframes(stream.getnframes()), "<i2") / 32768
        self.assertEqual(len(samples), len(decoded), "The stem lines up with analysis.wav, not the playback edit.")
        self.assertAlmostEqual(samples[100], 0.2 / stem.VOCAL_SCALE, places=3)
        self.assertAlmostEqual(samples[-100], 0, places=3)
        saved_rate, soundtrack = self.saved[self.root / "soundtrack.wav"]
        self.assertEqual(saved_rate, FULL_BAND)
        np.testing.assert_allclose(soundtrack, timeline * 0.5)

    def test_export_uses_a_saved_soundtrack_that_fits_and_separates_when_it_does_not(self):
        from app.export import render

        original = np.full((render.RATE, 2), 0.2, dtype=np.float32)
        path = self.root / "soundtrack.wav"
        separate = []
        module = type("Separator", (), {"background": staticmethod(
            lambda samples, model: separate.append(model) or samples * 0)})
        with patch.dict("sys.modules", {"scipy.io.wavfile": self.wavfile(), "app.export.separate": module}):
            self.saved[path] = (render.RATE, original * 0.25)
            np.testing.assert_allclose(render.soundtrack(original, "model.onnx", path), original * 0.25)
            self.assertEqual(separate, [], "A saved soundtrack that fits is not separated again.")
            for wrong in ((render.RATE, original[:-1] * 0.25), (ANALYSIS, original * 0.25)):
                self.saved[path] = wrong
                with self.assertLogs(level="WARNING"):
                    np.testing.assert_allclose(render.soundtrack(original, "model.onnx", path), original * 0)
            self.assertEqual(render.soundtrack(original, "model.onnx", None).shape, original.shape)
        self.assertEqual(separate, ["model.onnx"] * 3)


    def test_a_saved_soundtrack_with_a_malformed_header_is_separated_again(self):
        from app.export import render

        original = np.full((render.RATE, 2), 0.2, dtype=np.float32)
        path = self.root / "soundtrack.wav"
        separate = []
        module = type("Separator", (), {"background": staticmethod(
            lambda samples, model: separate.append(model) or samples * 0)})

        def read(path):
            raise struct.error("unpack requires a buffer of 4 bytes")

        reader = self.wavfile()
        reader.read = read
        path.write_bytes(b"RIFF")
        with patch.dict("sys.modules", {"scipy.io.wavfile": reader, "app.export.separate": module}), \
                self.assertLogs(level="WARNING"):
            np.testing.assert_allclose(render.soundtrack(original, "model.onnx", path), original * 0)
        self.assertEqual(separate, ["model.onnx"])

    @unittest.skipIf(scipy_wavfile is None, "SciPy is unavailable in this Python runtime")
    def test_a_truncated_real_soundtrack_wav_is_separated_again(self):
        from app.export import render

        original = np.full((render.RATE // 10, 2), 0.2, dtype=np.float32)
        whole = self.root / "whole.wav"
        scipy_wavfile.write(whole, render.RATE, original * 0.25)
        data = whole.read_bytes()
        separate = []
        module = type("Separator", (), {"background": staticmethod(
            lambda samples, model: separate.append(model) or samples * 0)})
        lengths = [*range(64), len(data) // 2, len(data) - 1]
        with patch.dict("sys.modules", {"app.export.separate": module}), warnings.catch_warnings():
            warnings.simplefilter("ignore", scipy_wavfile.WavFileWarning)
            for length in lengths:
                with self.subTest(length=length):
                    path = self.root / f"soundtrack-{length}.wav"
                    path.write_bytes(data[:length])
                    with self.assertLogs(level="WARNING"):
                        np.testing.assert_allclose(render.soundtrack(original, "model.onnx", path), original * 0)
            np.testing.assert_allclose(render.soundtrack(original, "model.onnx", whole), original * 0.25)
        self.assertEqual(separate, ["model.onnx"] * len(lengths), "Only the whole saved soundtrack is reused.")

    def test_the_stem_and_the_separator_share_one_vocal_gain(self):
        import inspect

        from app.export import separate, stem

        self.assertIs(stem.VOCAL_SCALE, separate.VOCAL_SCALE)
        self.assertNotIn(repr(separate.VOCAL_SCALE), inspect.getsource(separate.background))


if __name__ == "__main__":
    unittest.main()
