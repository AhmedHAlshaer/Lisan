import tempfile
import unittest
import wave
from pathlib import Path

import numpy

from app.voice import local
from app.voice.generate import Strategy, generate_takes, retry_strategy
from tools import take_selection
from test_voice import audio, inputs


class CutEndingTests(unittest.TestCase):
    def test_short_arabic_gets_more_time_even_on_fit_retry(self):
        for text in ("أهلاً", "إنت كده", "أيوه", "إزاي عرفت"):
            with self.subTest(text=text):
                old = 0.35 + len(text) / 13
                self.assertGreater(local.natural_seconds(text), old)
                line = dict(text=text, start=0, end=3)
                self.assertGreater(local.omnivoice_duration(line, 0.1), old)
                for attempt in (2, 3):
                    self.assertGreater(local.omnivoice_options(line, attempt, Strategy.FIT_CUE)["duration"], old)
                longer = local.omnivoice_options(line, 2, retry_strategy(["cut_ending"]))["duration"]
                self.assertGreater(longer, local.natural_seconds(text))
                self.assertAlmostEqual(local.omnivoice_options(dict(line, end=0.8), 3,
                                                              Strategy.FIT_CUE)["duration"], 0.6)

    def test_closed_short_words_get_enough_time(self):
        self.assertGreaterEqual(local.natural_seconds("إنت كده"), 1.1)
        self.assertEqual(local._syllable_units("أيوه"), 2)

    def test_cut_then_faded_unconverted_take(self):
        rate = 8000
        tone = numpy.sin(2 * numpy.pi * 200 * numpy.arange(rate // 2) / rate)
        tone[800:1600] = 0  # Pause between words.
        for level_db in (0, -5, -10, -15, -20, -25):
            with self.subTest(level_db=level_db):
                cut = tone.copy()
                cut[-1600:] *= 10 ** (level_db / 20)
                cut[-800:] *= numpy.linspace(1, 0, 800)
                clean = cut.copy()
                clean[-800:] *= numpy.linspace(1, 0, 800) ** 4
                self.assertTrue(take_selection.has_cut_ending(
                    numpy.pad(cut, (800, 800)), rate, has_fade=True))
                self.assertFalse(take_selection.has_cut_ending(
                    numpy.pad(clean, (800, 800)), rate, has_fade=True))

    def test_clean_decay_over_steady_bed(self):
        rate = 8000
        t = numpy.arange(rate) / rate
        speech = numpy.sin(2 * numpy.pi * 200 * t)
        speech[4800:5600] *= numpy.linspace(1, 0, 800) ** 3
        speech[5600:] = 0
        white = numpy.random.default_rng(152).standard_normal(rate)
        for name, bed in (("white", white), ("hum", numpy.sin(2 * numpy.pi * 100 * t))):
            mixed = speech + bed * (10 ** (-30 / 20) / numpy.sqrt(2 * numpy.mean(bed ** 2)))
            for faded in (False, True):
                with self.subTest(faded=faded, bed=name):
                    take = mixed.copy()
                    if faded:
                        take[-800:] *= numpy.linspace(1, 0, 800)
                    # Force the fade rule on even without the ramp to exercise its noise guard.
                    self.assertFalse(take_selection.has_cut_ending(
                        numpy.pad(take, (800, 800)), rate, has_fade=True))

    def test_converted_take_uses_only_peak_rule(self):
        for converted in (False, True):
            with self.subTest(converted=converted), tempfile.TemporaryDirectory() as folder:
                result, _ = self.generate_cut_then_retry(
                    Path(folder), False, converted=converted, quiet_cut=True)
                self.assertEqual(len(result["takes"]), int(converted))

    def test_cut_threshold_has_margin(self):
        rate = 8000
        tone = numpy.sin(2 * numpy.pi * 200 * numpy.arange(rate // 2) / rate)
        tone[-800:] *= 10 ** (-18 / 20)
        self.assertTrue(take_selection.has_cut_ending(numpy.pad(tone, (800, 800)), rate, has_fade=False))

    def test_long_line_keeps_character_estimate(self):
        text = "أنا كنت بفكر أروح السوق النهارده وأجيب حاجات للبيت"
        self.assertAlmostEqual(local.natural_seconds(text), 0.35 + len(text) / 13)

    def test_cut_decay_and_stop_release(self):
        rate = 8000
        tone = numpy.sin(2 * numpy.pi * 200 * numpy.arange(rate // 2) / rate)
        decay = tone.copy()
        decay[-960:] *= numpy.linspace(1, 0, 960) ** 4
        release = decay.copy()
        release[-24:] = tone[-24:]  # brief, sharp release after ordinary decay
        for speech, expected in ((tone, True), (decay, False), (release, False)):
            self.assertEqual(take_selection.has_cut_ending(numpy.pad(speech, (800, 800)), rate, has_fade=False), expected)


    def test_screening_retries_even_with_perfect_text_and_never_keeps_a_cut(self):
        for clean_retry in (True, False):
            with self.subTest(clean_retry=clean_retry), tempfile.TemporaryDirectory() as folder:
                result, strategies = self.generate_cut_then_retry(Path(folder), clean_retry)
                expected = [Strategy.DEFAULT, Strategy.EXTEND_ENDING]
                if not clean_retry:
                    expected.append(Strategy.EXTEND_ENDING)
                self.assertEqual(strategies, expected)
                self.assertEqual(len(result["takes"]), int(clean_retry))
                if not clean_retry:
                    self.assertIn("cut_ending", result["failures"][0]["reason"])

    @staticmethod
    def generate_cut_then_retry(root, clean_retry, *, converted=False, quiet_cut=False):
        was_converted = converted
        review, adapted, refs = inputs()
        for line in adapted["lines"][1:]:
            line["issues"] = ["uncertain"]
        audio(root / "a.wav")
        script = adapted["lines"][0]["text"]
        strategies = []

        class Provider:
            name = "test"
            checks_cut_ending = True
            converted = was_converted

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy):
                strategies.append(strategy)
                speech = 12000 * numpy.sin(numpy.arange(4000) * numpy.pi / 20)
                if quiet_cut:
                    speech[800:1600] = 0  # Pause between words.
                    speech[-1600:] *= 0.1
                    if not self.converted:
                        speech[-800:] *= numpy.linspace(1, 0, 800)
                if clean_retry and attempt > 1:
                    speech[-960:] *= numpy.linspace(1, 0, 960) ** 4
                with wave.open(str(path), "wb") as stream:
                    stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                    stream.writeframes(numpy.pad(speech, (800, 800)).astype("<i2").tobytes())
                return take_selection.StopReason.FIXED_LENGTH_COMPLETE

        return generate_takes(root, review, "palestinian", adapted, refs[:1], Provider(),
                              lambda _: script), strategies
