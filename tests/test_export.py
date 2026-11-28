import hashlib
import tempfile
import unittest
from pathlib import Path

from app.export import manifest, render

try:
    import numpy as np
except ImportError:
    np = None

class ExportManifestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)
        self.source = self.job / "original.mp4"
        self.source.write_bytes(b"synthetic source")
        self.turn = {
            "id": "turn-1", "speakerId": "speaker-1", "start": 0.25, "end": 0.75,
            "overlap": False, "text": "Fixture dialogue.",
        }
        self.review = {
            "version": 1, "sourceId": hashlib.sha256(b"synthetic source").hexdigest(),
            "revision": 4, "approved": True, "turns": [self.turn],
        }
        self.identity = {
            "version": 1, "sourceId": self.review["sourceId"],
            "reviewRevision": 4, "dialect": "palestinian",
        }
        self.take = {
            "turnId": "turn-1", "speakerId": "speaker-1", "start": 0.25, "end": 0.75,
            "audioPath": "take.wav", "duration": 0.25, "provider": "fixture",
            "checks": ["fixture-screen"],
        }
        (self.job / "take.wav").touch()
        self.takes = {**self.identity, "takes": [self.take], "failures": []}

    def test_missing_take_stops_before_any_final_export(self):
        self.takes["takes"].clear()
        with self.assertRaisesRegex(ValueError, r"turn-1.*Retry"):
            render.export_dub(self.source, self.review, self.takes, "palestinian", self.job,
                              separator_model=self.job / "unneeded.onnx")
        self.assertFalse((self.job / "dubbed.mp4").exists())

        previous = self.job / "dubbed.mp4"
        previous.write_bytes(b"previous result")
        self.takes["failures"] = [{
            "turnId": "turn-1", "speakerId": "speaker-1", "attempts": 2, "reason": "Take ended early.",
        }]
        with self.assertRaisesRegex(ValueError, r"turn-1.*Take ended early.*Retry"):
            render.export_dub(self.source, self.review, self.takes, "palestinian", self.job,
                              separator_model=self.job / "unneeded.onnx")
        self.assertEqual(previous.read_bytes(), b"previous result")

    def test_stage_and_cue_identity_and_job_paths(self):
        accepted = manifest.validate_takes(self.takes, self.review, "palestinian", self.job)
        self.assertEqual(accepted, [self.take])
        for field, wrong in (
            ("speakerId", "speaker-2"), ("end", 1), ("start", False),
            ("duration", float("nan")), ("audioPath", "../take.wav"),
            ("audioPath", str(self.job / "take.wav")),
        ):
            with self.subTest(field=field, wrong=wrong):
                with self.assertRaises(ValueError):
                    manifest.validate_takes({**self.takes, "takes": [{**self.take, field: wrong}]},
                                            self.review, "palestinian", self.job)
        for field, wrong in (("version", True), ("reviewRevision", 3), ("dialect", "egyptian")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    manifest.validate_takes({**self.takes, field: wrong},
                                            self.review, "palestinian", self.job)
        (self.job / "dubbed.mp4").touch()
        expected = {**self.identity, "videoPath": "dubbed.mp4", "duration": 1.0}
        self.assertEqual(manifest.validate_manifest(expected, self.review, "palestinian", self.job),
                         expected)
        with self.assertRaises(ValueError):
            manifest.validate_manifest({**expected, "videoPath": "../dubbed.mp4"},
                                       self.review, "palestinian", self.job)
        with self.assertRaises(ValueError):
            manifest.validate_manifest({**expected, "duration": 0.5},
                                       self.review, "palestinian", self.job)
        # A clip ending 50 ms before the last cue is AAC decode slack, not a short export.
        slack = {**expected, "duration": 0.6495}  # 100 ms cue allowance plus 0.5 ms mux drift
        self.assertEqual(manifest.validate_manifest(slack, self.review, "palestinian", self.job), slack)

    def test_export_refuses_different_source_bytes(self):
        self.source.write_bytes(b"different synthetic source")
        with self.assertRaisesRegex(ValueError, "original MP4"):
            render.export_dub(self.source, self.review, self.takes, "palestinian", self.job,
                              separator_model=self.job / "unneeded.onnx")
        self.assertFalse((self.job / "dubbed.mp4").exists())

    def test_refuses_overlap_duplicate_results_and_ambiguous_json(self):
        flagged = {**self.review, "turns": [{**self.turn, "overlap": True}]}
        self.assertEqual(len(manifest.validate_takes(self.takes, flagged, "palestinian", self.job)), 1)
        duplicate = {**self.takes, "takes": [self.take, self.take]}
        with self.assertRaisesRegex(ValueError, r"multiple results for turn-1"):
            manifest.validate_takes(duplicate, self.review, "palestinian", self.job)
        path = self.job / "duplicate.json"
        path.write_text('{"takes": [], "takes": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "field is repeated"):
            manifest.read_json(path)

    def test_refuses_symlink_outside_job(self):
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "take.wav"
            target.touch()
            (self.job / "linked.wav").symlink_to(target)
            self.take["audioPath"] = "linked.wav"
            with self.assertRaisesRegex(ValueError, r"Audio for turn-1.*unavailable"):
                manifest.validate_takes(self.takes, self.review, "palestinian", self.job)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class MixTests(unittest.TestCase):
    def test_loud_cue_gets_headroom_without_changing_gaps_or_quiet_cues(self):
        original = np.full((48_000, 2), 0.30, dtype="float32")
        original[9_000, 1] = 0.90
        bed = np.full_like(original, 0.52)
        loud_voice = np.full((12_000, 2), 0.58, dtype="float32")
        loud_voice[:, 1] *= -1
        quiet_voice = np.full((6_000, 2), 0.13, dtype="float32")
        loud = {"turnId": "turn-1", "start": 0.25, "end": 0.50}
        quiet = {"turnId": "turn-2", "start": 0.625, "end": 0.875}

        mixed = render.mix_audio(original, bed, [(loud, loud_voice), (quiet, quiet_voice)])

        # Allow room for codec overshoot while retaining most of the cue's gain.
        self.assertLess(float(np.max(np.abs(mixed[12_000:24_000]))), 0.985)
        self.assertGreater(float(mixed[18_000, 0]), 0.94)
        self.assertAlmostEqual(float(mixed[18_000, 1] / mixed[18_000, 0]), -0.06 / 1.10, places=6)
        np.testing.assert_array_equal(mixed[12_000], original[12_000])
        np.testing.assert_array_equal(mixed[23_999], original[23_999])
        np.testing.assert_array_equal(mixed[:12_000], original[:12_000])
        np.testing.assert_array_equal(mixed[24_000:30_000], original[24_000:30_000])
        np.testing.assert_array_equal(mixed[42_000:], original[42_000:])
        np.testing.assert_allclose(mixed[32_000], [0.65, 0.65], atol=1e-7)

    def test_clipped_gap_is_lowered_evenly_instead_of_refused(self):
        original = np.zeros((48_000, 2), dtype="float32")
        original[36_000, 0] = 1.01
        cue = {"turnId": "turn-1", "start": 0.25, "end": 0.50}
        mixed = render.mix_audio(original, np.zeros_like(original), [(cue, original[:4_800])])
        # A clipped source is lowered evenly to leave encoder headroom, not refused.
        self.assertAlmostEqual(float(np.max(np.abs(mixed))), render.HOT_SOURCE_TARGET, places=5)

    def test_cue_soundtrack_and_peak(self):
        rate = 48_000
        t = np.arange(2 * rate) / rate
        bed = (0.08 * np.cos(2 * np.pi * 120 * t)[:, None] * np.array([1, -1])).astype("float32")
        original = bed + (0.25 * np.cos(2 * np.pi * 220 * t)[:, None]).astype("float32")
        cue = {"turnId": "turn-1", "start": 0.25, "end": 0.75}
        second_cue = {"turnId": "turn-2", "start": 1.25, "end": 1.75}
        voice = np.full((12_000, 2), 0.30, dtype="float32")
        mixed = render.mix_audio(original, bed, [(cue, voice), (second_cue, -voice)])
        self.assertEqual(mixed.shape, (96_000, 2))
        np.testing.assert_array_equal(mixed[:12_000], original[:12_000])
        np.testing.assert_array_equal(mixed[36_000:60_000], original[36_000:60_000])
        np.testing.assert_array_equal(mixed[84_000:], original[84_000:])
        np.testing.assert_allclose(mixed[13_000:23_000], bed[13_000:23_000] + 0.30, atol=1e-7)
        np.testing.assert_array_equal(mixed[25_000:35_000], bed[25_000:35_000])
        np.testing.assert_allclose(mixed[61_000:71_000], bed[61_000:71_000] - 0.30, atol=1e-7)
        hot = render.mix_audio(original, bed, [(cue, voice * 4)])
        self.assertAlmostEqual(float(np.max(np.abs(hot))), render.HOT_SOURCE_TARGET, places=5)
        with self.assertRaisesRegex(ValueError, r"turn-1.*fit"):
            render.mix_audio(original, bed, [(cue, np.tile(voice, (3, 1)))])

    def test_take_runs_on_into_silence_but_not_into_the_next_line(self):
        rate = 48_000
        original = np.full((2 * rate, 2), 0.05, dtype="float32")
        bed = np.zeros_like(original)
        cue = {"turnId": "turn-1", "start": 0.25, "end": 0.50}
        second_cue = {"turnId": "turn-2", "start": 1.25, "end": 1.75}
        voice = np.full((30_000, 2), 0.30, dtype="float32")  # 0.625 s, longer than its 0.25 s cue
        mixed = render.mix_audio(original, bed, [(cue, voice), (second_cue, voice[:12_000])])
        np.testing.assert_allclose(mixed[13_000:40_000], 0.30, atol=1e-7)
        np.testing.assert_array_equal(mixed[42_000:60_000], original[42_000:60_000])
        with self.assertRaisesRegex(ValueError, r"turn-1.*fit"):
            render.mix_audio(original, bed, [(cue, np.tile(voice, (2, 1))), (second_cue, voice[:12_000])])


if __name__ == "__main__":
    unittest.main()


class ClipEndTest(unittest.TestCase):
    def test_a_last_cue_ending_milliseconds_after_the_clip_is_ended_with_the_clip(self):
        from app.export.render import end_cues_with_clip, fit_take
        takes = [{"turnId": "t1", "start": 0.0, "end": 10.0}, {"turnId": "t2", "start": 43.84, "end": 46.02}]
        fitted, slots = end_cues_with_clip(takes, {"t1": 43.84, "t2": 46.02}, 46.0)
        self.assertEqual(fitted[-1]["end"], 46.0)
        self.assertEqual(slots, {"t1": 43.84, "t2": 46.0})
        self.assertEqual(takes[-1]["end"], 46.02, "the input is not mutated")
        self.assertEqual(len(fit_take(list(range(110)), 100, "t2", is_last=True)), 100)

    def test_a_real_overrun_or_an_earlier_long_take_is_still_refused(self):
        from app.export.render import RATE, end_cues_with_clip, fit_take
        with self.assertRaisesRegex(ValueError, "extends beyond"):
            end_cues_with_clip([{"turnId": "t1", "start": 0.0, "end": 46.5}], {"t1": 46.5}, 46.0)
        # A later reviewed line that keeps its original audio is held to the same bound.
        with self.assertRaisesRegex(ValueError, "extends beyond"):
            end_cues_with_clip([{"turnId": "t1", "start": 0.0, "end": 40.0}], {"t1": 41.0}, 46.0, review_end=46.15)
        # Exactly at the bound is accepted, as the manifest and dub-job checks accept it.
        fitted, _ = end_cues_with_clip([{"turnId": "t1", "start": 0.0, "end": 46.1}], {"t1": 46.1}, 46.0)
        self.assertEqual(fitted[-1]["end"], 46.0)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            fit_take(list(range(110)), 100, "t1", is_last=False)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            fit_take([0] * (100 + RATE), 100, "t2", is_last=True)

