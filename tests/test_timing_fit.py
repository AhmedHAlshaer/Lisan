"""Timing edits preserve PCM speech and obey the acceptance guard."""
import unittest

import numpy as np

from app.timing import fit, measure
from app.voice.generate import cue_frames


class TimingFitTests(unittest.TestCase):
    def test_place_preserves_speech_and_lead(self):
        speech = np.arange(1000, 1300, dtype=np.int16)
        original = measure.Audio(np.r_[np.zeros(500, dtype=np.int16), speech], 1000)
        fitted, result, checks = fit.fit_take(original, [(0.08, 0.38)], cue_frames({"start": 0, "end": 2}), 0, 2)
        self.assertEqual(checks, ["timing_placed"])
        self.assertTrue(result["inSync"])
        self.assertEqual(fitted.samples[100:].tobytes(), speech.tobytes())

    def test_pause_move_preserves_both_phrases(self):
        speech = np.arange(1000, 1300, dtype=np.int16)
        silence = lambda count: np.zeros(count, dtype=np.int16)
        original = measure.Audio(np.r_[silence(30), speech, silence(700), -speech], 1000)
        fitted, result, checks = fit.fit_take(original, [(0.03, 0.33), (0.63, 0.93)], cue_frames({"start": 0, "end": 2}), 0, 2)
        self.assertEqual(checks, ["timing_pauses"])
        self.assertTrue(result["inSync"])
        self.assertEqual(fitted.samples[fitted.samples != 0].tobytes(), np.r_[speech, -speech].tobytes())

    def test_rejects_new_violation_and_small_improvement(self):
        english = [(0.1, 0.8)]
        before = measure.compare_runs(english, [(0.1, 1.4)])
        self.assertFalse(fit.accepts(before, measure.compare_runs(english, [(0.3, 0.9)])))
        self.assertFalse(fit.accepts(before, measure.compare_runs(english, [(0.1, 1.35)])))

    def test_no_padding_past_slot_or_into_neighbour(self):
        original = measure.Audio(np.r_[np.zeros(50, dtype=np.int16), np.full(500, 3000, dtype=np.int16)], 1000)
        for room, right in [(0.55, 2), (2, 0.55)]:
            fitted, _, checks = fit.fit_take(original, [(0.35, 0.85)], cue_frames({"start": 0, "end": room}), 0, right)
            self.assertIs(fitted, original)
            self.assertEqual(checks, [])


    def test_in_sync_stays_untouched(self):
        original = measure.Audio(np.r_[np.zeros(80, dtype=np.int16), np.full(500, 3000, dtype=np.int16)], 1000)
        fitted, result, checks = fit.fit_take(original, [(0.08, 0.58)], 48000, 0, 1)
        self.assertTrue(result["inSync"])
        self.assertIs(fitted, original)
        self.assertEqual(checks, [])

    def test_no_stem_abstains_without_reading_audio(self):
        fitted, before, after, checks = fit.fit_line({}, [], None, None, None, ())
        self.assertIsNone(fitted)
        self.assertEqual(before, {"abstain": measure.NO_STEM})
        self.assertEqual(before, after)
        self.assertEqual(checks, [])
