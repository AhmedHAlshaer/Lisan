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

    @unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
    def test_aac_retry_only_publishes_a_valid_candidate(self):
        from unittest.mock import patch

        # Existing mix tests never feed encoded audio back through export validation.
        # Exercise an unnecessary retry, a lost recoverable dub, and unsafe publication.
        info = dict(duration=1.0, videoStart=0, videoDuration=1.0,
                    audioStart=0, audioDuration=1.0)
        model = self.job / "fixture.onnx"
        model.touch()
        target = self.job / render.OUTPUT_NAME
        for case, overshoot_db, retry_peak, bad_timeline, attempts, error in (
            ("clean", 0, None, False, 1, ""),
            ("recoverable", 1, None, False, 2, ""),
            ("still loud", 1, 1.01, False, 2, "exceeds the peak limit"),
            ("invalid timeline", 1, None, True, 2, "changed the playback timeline"),
        ):
            with self.subTest(case=case):
                target.write_bytes(b"previous export")
                peaks = []
                decoded = None

                def write(path, rate, samples):
                    with path.open("wb") as stream:
                        np.save(stream, samples)

                def run(command, message):
                    nonlocal decoded
                    if command[0] == "/usr/bin/afconvert":
                        with command[-2].open("rb") as stream:
                            pcm = np.load(stream)
                        peaks.append(float(np.max(np.abs(pcm))))
                        decoded = pcm * 10 ** (overshoot_db / 20)
                        if len(peaks) == 2 and retry_peak is not None:
                            decoded[0, 0] = retry_peak
                    elif command[1] == "mux":
                        self.assertEqual(command[2], self.source)
                        command[-1].write_bytes(str(len(peaks)).encode())

                def inspect(helper, path, message):
                    if path != self.source and bad_timeline and len(peaks) == 2:
                        return dict(info, videoDuration=0.5)
                    return info

                def decode(path, *args, **kwargs):
                    if path == self.source:
                        return np.zeros((render.RATE, 2), dtype=np.float32), 1.0
                    if path == self.job / "take.wav":
                        return np.zeros((render.RATE // 4, 1), dtype=np.float32), 0.25
                    return decoded, len(decoded) / render.RATE

                with patch.dict("sys.modules", {
                    "scipy.io.wavfile": type("WaveIO", (), {"write": write}),
                    "app.export.separate": type("Separator", (), {
                        "background": lambda original, _: original,
                    }),
                }), patch.multiple(
                    render, _run=run, _inspect=inspect, _decode=decode,
                    mix_audio=lambda *args: np.full((render.RATE, 2), 0.97, dtype=np.float32),
                ):
                    failure = ""
                    try:
                        render.export_dub(self.source, self.review, self.takes, "palestinian",
                                          self.job, separator_model=model)
                    except ValueError as exc:
                        failure = str(exc)

                if error:
                    self.assertIn(error, failure)
                    self.assertEqual(target.read_bytes(), b"previous export")
                else:
                    self.assertEqual(failure, "")
                    self.assertEqual(target.read_bytes(), str(attempts).encode())
                    self.assertLess(np.max(np.abs(decoded)), 0.995)
                self.assertEqual(len(peaks), attempts)
                self.assertAlmostEqual(peaks[0], 0.97)
                if attempts == 2:
                    self.assertLess(peaks[1], peaks[0])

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
    def test_loud_cue_gets_headroom_easing_over_the_soundtrack_and_quiet_cues_stay(self):
        original = np.full((48_000, 2), 0.30, dtype="float32")
        bed = np.full_like(original, 0.52)
        loud_voice = np.full((12_000, 2), 0.58, dtype="float32")
        loud_voice[:, 1] *= -1
        quiet_voice = np.full((6_000, 2), 0.13, dtype="float32")
        loud = {"turnId": "turn-1", "start": 0.25, "end": 0.50}
        quiet = {"turnId": "turn-2", "start": 0.625, "end": 0.875}

        mixed = render.mix_audio(original, bed, [(loud, loud_voice), (quiet, quiet_voice)])

        # Allow room for codec overshoot while retaining most of the cue's gain.
        self.assertLess(float(np.max(np.abs(mixed))), 0.985)
        self.assertGreater(float(mixed[18_000, 0]), 0.94)
        self.assertAlmostEqual(float(mixed[18_000, 1] / mixed[18_000, 0]), -0.06 / 1.10, places=6)
        fade = round(render.BED_FADE_SECONDS * render.RATE)
        np.testing.assert_array_equal(mixed[:12_000 - fade], bed[:12_000 - fade])
        self.assertLess(float(mixed[11_999, 0]), 0.52, "the dip starts before the cue, over the soundtrack")
        np.testing.assert_array_equal(mixed[24_000 + fade:30_000], bed[24_000 + fade:30_000])
        np.testing.assert_array_equal(mixed[42_000:], bed[42_000:])
        np.testing.assert_allclose(mixed[32_000], [0.65, 0.65], atol=1e-7)

    def test_a_clipped_soundtrack_is_lowered_evenly_instead_of_refused(self):
        bed = np.zeros((48_000, 2), dtype="float32")
        bed[36_000, 0] = 1.01
        cue = {"turnId": "turn-1", "start": 0.25, "end": 0.50}
        mixed = render.mix_audio(np.zeros_like(bed), bed, [(cue, np.zeros((4_800, 2), dtype="float32"))])
        self.assertAlmostEqual(float(np.max(np.abs(mixed))), render.HOT_SOURCE_TARGET, places=5)

    def test_original_speech_is_replaced_everywhere_except_lines_that_keep_it(self):
        rate = 48_000
        t = np.arange(2 * rate) / rate
        bed = (0.08 * np.cos(2 * np.pi * 120 * t)[:, None] * np.array([1, -1])).astype("float32")
        original = bed + (0.25 * np.cos(2 * np.pi * 220 * t)[:, None]).astype("float32")
        cue = {"turnId": "turn-1", "start": 0.25, "end": 0.75}
        voice = np.full((12_000, 2), 0.30, dtype="float32")
        # English the transcript missed (before, between and after lines) never plays.
        mixed = render.mix_audio(original, bed, [(cue, voice)], kept=[(1.25, 1.75)])
        self.assertEqual(mixed.shape, (96_000, 2))
        np.testing.assert_array_equal(mixed[:12_000], bed[:12_000])
        np.testing.assert_allclose(mixed[12_240:23_760], bed[12_240:23_760] + 0.30, atol=1e-7)
        np.testing.assert_array_equal(mixed[25_000:59_000], bed[25_000:59_000])
        # A line that keeps its original audio keeps it, faded in and out.
        fade = round(render.BED_FADE_SECONDS * rate)
        np.testing.assert_array_equal(mixed[60_000 + fade:84_000 - fade], original[60_000 + fade:84_000 - fade])
        np.testing.assert_array_equal(mixed[85_000:], bed[85_000:])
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
        np.testing.assert_array_equal(mixed[42_000:60_000], bed[42_000:60_000])
        with self.assertRaisesRegex(ValueError, r"turn-1.*fit"):
            render.mix_audio(original, bed, [(cue, np.tile(voice, (2, 1))), (second_cue, voice[:12_000])])


class LevelTests(unittest.TestCase):
    def tone(self, amplitude, seconds=0.5):
        t = np.arange(round(seconds * render.RATE)) / render.RATE
        return np.repeat((amplitude * np.sin(2 * np.pi * 200 * t)).astype("float32")[:, None], 2, axis=1)

    def test_every_take_is_brought_to_the_original_speaking_level(self):
        target = render.speech_level(self.tone(0.1))
        hot, quiet = self.tone(0.8), self.tone(0.05)
        leveled = render.level_takes([({"turnId": "a"}, hot), ({"turnId": "b"}, quiet)], target)
        for _, samples in leveled:
            self.assertAlmostEqual(render.speech_level(samples), target, places=4)

    def test_pauses_do_not_count_and_boosts_are_limited_more_than_cuts(self):
        speech = np.concatenate([self.tone(0.2), np.zeros((24_000, 2), dtype="float32")])
        self.assertAlmostEqual(render.speech_level(speech), render.speech_level(self.tone(0.2)), places=6)
        whisper = self.tone(0.001)
        (_, boosted), = render.level_takes([({"turnId": "a"}, whisper)], render.speech_level(self.tone(1.0)))
        self.assertAlmostEqual(float(np.max(np.abs(boosted))), 0.001 * render.MAX_LEVEL_BOOST, places=5)
        shout = self.tone(0.9)
        (_, cut), = render.level_takes([({"turnId": "a"}, shout)], render.speech_level(self.tone(0.03)))
        self.assertAlmostEqual(render.speech_level(cut), render.speech_level(self.tone(0.03)), places=5)
        silent = np.zeros((4_800, 2), dtype="float32")
        self.assertIs(render.level_takes([({"turnId": "a"}, silent)], 0.0)[0][1], silent)

    def test_the_target_is_the_original_speech_inside_reviewed_lines(self):
        bed = self.tone(0.3, 2.0)
        original = bed.copy()
        original[24_000:48_000] += self.tone(0.1)
        level = render.dialogue_level(original, bed, [(0.5, 1.0)])
        self.assertAlmostEqual(level, render.speech_level(self.tone(0.1)), places=5)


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

