"""Regressions for the timing fit review; no installed voice models needed."""

import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from app.pacing import squeeze_floor, take_seconds
from app.timing import fit, measure, retake
from app.voice import __main__ as cli
from app.voice import generate
from app.voice.generate import VOICE_NOT_MATCHED
from test_timing_retake import Provider, tone


class TimingReviewTests(unittest.TestCase):
    def test_fit_allowance_uses_both_limits(self):
        self.assertEqual(cli.fit_allowance(300, 3600, 400), 150)
        self.assertEqual(cli.fit_allowance(3500, 3600, 3570), 0)
        self.assertEqual(cli.fit_allowance(3000, 3600, 3100), 455)

    def test_attempt_mean_and_named_logging(self):
        now = [0]
        budget = retake.Budget(8, 40, lambda: now[0])
        with self.assertLogs("app.timing", "INFO") as logs, budget.attempt("t", "timing_retake"):
            now[0] = 15
        self.assertIn("15.000 seconds", logs.output[0])
        self.assertFalse(budget.allows_tts())
        cold = retake.Budget(8, 40, lambda: 19, started=0, initial_take_seconds=2)
        self.assertFalse(cold.allows_tts())

    def improve(self, *, length=2, english_end=1.96, text="مرحبا بكم",
                checks=("fixed_length_decode_complete",), original_length=None, quota=1, designed_without_conversion=()):
        audio = tone(length)
        english = [(0.1, english_end)]
        before = measure.compare_runs(english, measure.detect_runs(audio))
        original = measure.compare_runs(english, measure.detect_runs(tone(original_length or length)))
        provider = Provider(audio)
        line = dict(text=text, start=0, end=4, speakerId="s")
        voice = retake.Voice(provider, lambda _: text, None, "egyptian", {"t": (line, None, True)},
                             designed_without_conversion=designed_without_conversion)
        def stretch(samples, speed, path, **_):
            fit.write_take(path, tone(length / speed, lead=.1 / speed))
        with tempfile.TemporaryDirectory() as tmp, patch.object(retake, "stretch", side_effect=stretch) as edit:
            result = retake.improve(voice, retake.Budget(quota, 20, lambda: 0),
                                    dict(turnId="t", provider="fake", checks=checks),
                                    audio, before, english, (192000, 0, 4), Path(tmp), original=original)
        return result, provider.calls, edit

    def test_quota_exhausted_small_sync_win_and_fixed_decode(self):
        result, calls, _ = self.improve()
        self.assertEqual(calls, [])
        self.assertIsNotNone(result)
        self.assertTrue(result[1]["inSync"])
        self.assertEqual(result[2], ["timing_stretch"])
        self.assertNotIn("natural_eos", result[3])
        self.assertIn("fixed_length_decode_complete", result[3])

    def test_a_dropped_pause_note_survives_a_timing_edit(self):
        result, _, _ = self.improve(checks=("fixed_length_decode_complete", generate.PAUSE_DROPPED))
        self.assertEqual(result[2], ["timing_stretch"])
        self.assertEqual(result[3].count(generate.PAUSE_DROPPED), 1)

    def test_stretch_combined_speed_and_cps_caps(self):
        _, _, edit = self.improve(original_length=2.44)
        self.assertLessEqual(edit.call_args.args[1], 1.30 * 2 / 2.44 + 1e-9)
        # Natural Arabic pace is slower than the CPS cap, so MAX_SQUEEZE binds first on a 2.1 s take,
        # measured on its speech: the stretched take keeps the provider's padding beyond that.
        _, _, edit = self.improve(text="ب" * 22)
        self.assertLessEqual(edit.call_args.args[1], 2.1 / take_seconds(squeeze_floor("ب" * 22)) + 1e-9)
        self.assertLess(edit.call_args.args[1], 17 * 2 / 22)
        _, _, edit = self.improve(text="ب" * 24)
        edit.assert_not_called()

    def test_does_not_pay_for_known_voice_refusal_or_near_identical_target(self):
        _, calls, _ = self.improve(english_end=1.7, quota=4, checks=[VOICE_NOT_MATCHED])
        self.assertEqual(calls, [])
        _, calls, _ = self.improve(length=1.83, english_end=1.55, text="ب" * 31, quota=4)
        self.assertEqual(calls, [])

    def test_no_paid_attempt_for_designed_speaker_without_conversion(self):
        _, calls, _ = self.improve(english_end=1.7, quota=4, designed_without_conversion={"s"})
        self.assertEqual(calls, [])

    def test_small_cost_in_sync_placement_is_accepted(self):
        original = tone(1, lead=.23)
        _, after, rungs = fit.fit_take(original, [(0.1, 1.1)], 144000, 0, 3)
        self.assertTrue(after["inSync"])
        self.assertEqual(rungs, ["timing_placed"])

    def test_provider_crash_does_not_drop_other_lines_or_free_edits(self):
        def line(i):
            return fit.TimedLine(dict(turnId=str(i), audioPath="a.wav", start=i * 4, duration=1),
                                 {}, {"cost": 3-i}, ["timing_placed"], (192000, 0, 4))
        lines = [line(0), line(1)]
        budget = retake.Budget(4, 20, lambda: 0)
        with patch.object(fit, "read_take"), patch.object(fit, "job_file"), patch.object(retake, "improve", side_effect=[
                RuntimeError("provider"), (tone(1), {"inSync": True}, ["timing_retake"], [])]), \
                patch.object(fit, "publish") as publish:
            fit.spend_budget(".", lines, Path("."), None, budget)
        self.assertEqual(lines[0].rungs, ["timing_placed"])
        self.assertEqual(lines[1].rungs, ["timing_placed", "timing_retake"])
        publish.assert_called_once()

    def test_fit_cleans_its_folder_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fit, "timed_lines", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                fit.fit_timing(tmp, {"turns": []}, {"takes": []})
            self.assertEqual(list(Path(tmp).glob("timing-*")), [])

    def test_room_tone_does_not_repeat_twenty_ms_palindrome(self):
        samples = np.random.default_rng(20).integers(-100, 100, 500, dtype=np.int16)
        _, room = fit.pause_splice(samples, 0, len(samples), 400, 10)
        self.assertEqual(len(room), 400)
        self.assertFalse(np.array_equal(room[:20], room[20:40]))

    def test_main_skips_fit_when_disabled(self):
        logger = logging.getLogger("app.timing")
        self.addCleanup(logger.setLevel, logger.level)
        argv = ["voice", "/tmp/job", "review", "egyptian", "adapted", "--references", "refs",
                "--no-timing-fit"]
        manifest = {"takes": [{"checks": []}], "failures": []}
        with patch.object(sys, "argv", argv), patch.multiple(cli, read_json=Mock(), read_adapted=Mock(),
                confirmed_lines=Mock(), validate_references=Mock(return_value={}), designed_voices=Mock(return_value={}),
                local_models=Mock(return_value=(object(), Mock())), generate_takes=Mock(return_value=manifest),
                write_manifest=Mock()), patch.object(cli, "fit_screened_takes") as fitter:
            cli.main()
            fitter.assert_not_called()
            self.assertIsNone(cli.generate_takes.call_args.kwargs["retake_inputs"])
            self.assertIs(cli.write_manifest.call_args.args[1], manifest)
