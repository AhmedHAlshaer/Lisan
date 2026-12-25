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
        fitted, before, after, checks, _ = fit.measured_line({}, [], None, None, None, ())
        self.assertIsNone(fitted)
        self.assertEqual(before, {"abstain": measure.NO_STEM})
        self.assertEqual(before, after)
        self.assertEqual(checks, [])

    def test_pause_planner_floor_budget_and_cumulative_shift(self):
        audio = measure.Audio(np.zeros(3000, dtype=np.int16), 1000)
        arabic = [(0.03, .33), (1.03, 1.33), (2.03, 2.33)]
        english = [(0.03, .08), (.34, .55), (1.28, 1.58)]
        edits = list(fit.pause_edits(audio, english, arabic))
        self.assertEqual([delta for _, delta, _ in edits], [-440, -60])
        self.assertAlmostEqual(.7 + edits[0][1] / audio.rate, .26)
        self.assertEqual(sum(abs(delta) for _, delta, _ in edits), 500)

    def test_insert_room_tone_and_honor_validity(self):
        speech = np.full(300, 5000, dtype=np.int16)
        room = np.resize(np.array([1, 2, 1, -1, -2, -1], dtype=np.int16), 300)
        audio = measure.Audio(np.r_[np.zeros(30, dtype=np.int16), speech, room, -speech], 1000)
        arabic = [(0.03, .33), (.63, .93)]
        english = [(0.03, .33), (1.03, 1.33)]
        before = measure.compare_runs(english, arabic)
        edited = fit.moved_pauses(audio, english, arabic, before, lambda _: True, 0)
        self.assertEqual(len(edited) - len(audio.samples), 400)
        self.assertGreater(np.count_nonzero(edited[330:1030]), 650)
        self.assertLessEqual(np.max(np.abs(edited[330:1030])), 2)
        self.assertEqual(edited[-300:].tobytes(), (-speech).tobytes())
        self.assertIs(fit.moved_pauses(audio, english, arabic, before, lambda _: False, 0), audio.samples)

    def test_sidecar_and_offline_screened_copy(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "input"
            job.mkdir()
            (job / "screened.json").write_text("{}")
            fit.write_take(job / "a.wav", measure.Audio(np.full(200, 2000, dtype=np.int16), 1000))
            review = dict(turns=[dict(id="t", start=0, end=1)])
            take = dict(turnId="t", audioPath="a.wav", start=0, end=1, duration=.2)
            manifest = dict(sourceId="source", reviewRevision=1, dialect="egyptian", takes=[take])
            out = root / "output"
            self.assertEqual(fit.fit_timing(job, review, manifest, out=out), manifest)
            data = json.loads((out / "timing.json").read_text())
            self.assertEqual(data["lines"], [dict(turnId="t", before={"abstain": measure.NO_STEM},
                                                 after={"abstain": measure.NO_STEM}, oldWording=None, pauseDropped=False,
                                                 unresolved=False, rungs=[])])
            self.assertEqual(data["extraTtsCalls"], 0)
            self.assertEqual(data["attempts"], [])
            self.assertEqual((out / "screened.json").read_text(), "{}")

    def test_timeline_reserves_missing_neighbours(self):
        from unittest.mock import patch

        turns = [dict(id=str(i), start=i, end=i + .9) for i in range(3)]
        take = dict(turnId="1", start=1, end=1.9, audioPath="a.wav", duration=.2)
        with patch.object(fit, "measured_line", return_value=(None, {}, {}, [], None)) as measure_line:
            list(fit.timed_lines(None, {"turns": turns}, [take], None, None))
        _, left, right = measure_line.call_args.args[-1]
        self.assertAlmostEqual(left, .08)
        self.assertAlmostEqual(right, .92)

    def test_cli_switch_and_optional_fallback(self):
        from unittest.mock import patch
        from app.voice import __main__ as cli

        args = cli.make_parser().parse_args(["job", "review", "egyptian", "adapted", "--references", "refs"])
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(cli.timing_disabled(args))
            args.no_timing_fit = True
            self.assertTrue(cli.timing_disabled(args))
            args.no_timing_fit = False
        with patch.dict("os.environ", {"DUB_DISABLE_TIMING_FIT": "1"}):
            self.assertTrue(cli.timing_disabled(args))
        manifest = {}
        with patch.object(fit, "fit_timing", side_effect=KeyError("fit")), self.assertLogs(level="WARNING"):
            self.assertIs(cli.fit_screened_takes(None, {}, manifest), manifest)

    def test_pause_planner_does_not_double_count_prior_shift(self):
        audio = measure.Audio(np.zeros(3000, dtype=np.int16), 1000)
        arabic = [(0.03, .33), (1.03, 1.33), (2.03, 2.33)]
        english = [(0.03, .33), (.83, 1.13), (1.73, 2.03)]
        self.assertEqual([delta for _, delta, _ in fit.pause_edits(audio, english, arabic)], [-200, -100])
