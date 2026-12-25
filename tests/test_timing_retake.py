"""Model-free proofs for the paid timing rungs."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.timing import fit, measure
from app.timing import retake
from app.voice.generate import COMPLETION_CHECKS, StopReason, Strategy, cue_frames, fits_export_frames
from app.voice.local import OmniVoice, omnivoice_options, syllable_floor
from tools.take_selection import OMNIVOICE_PADDING_SECONDS


def tone(length, lead=0.1, rate=8000):
    signal = (10000 * np.sin(2 * np.pi * 200 * np.arange(round(length * rate)) / rate)).astype("int16")
    return measure.Audio(np.r_[np.zeros(round(lead * rate), dtype="int16"), signal], rate)


class Provider:
    name = "fake"

    def __init__(self, audio):
        self.audio = audio
        self.calls = []

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy):
        self.calls.append((line, reference, strategy))
        fit.write_take(path, self.audio)
        return StopReason.COMPLETE


class FixedLengthProvider(Provider):
    checks_cut_ending = True
    clamp_retake_duration = staticmethod(OmniVoice.clamp_retake_duration)

    def synthesize(self, *args, **kwargs):
        super().synthesize(*args, **kwargs)
        return StopReason.FIXED_LENGTH_COMPLETE


class ConvertingProvider(FixedLengthProvider):
    name = "fake+seed-vc"

    def synthesize_screened(self, *args, strategy, eligible):
        stop = self.synthesize(*args, strategy=strategy)
        self.voice_not_matched = not eligible(args[-1], stop)
        return stop


class TimingRetakeTests(unittest.TestCase):
    def run_retake(self, candidate, *, transcript="مرحبا بكم", words="مرحبا بكم", matcher=None,
                   english=((0.1, 1.6),), original=None, provider_type=Provider,
                   slot=3, has_fade=True, checks=(), quota=4):
        original = original if original is not None else tone(1.8)
        before = measure.compare_runs(english, measure.detect_runs(original))
        provider = provider_type(candidate)
        line = dict(text=words, speakerId="s", turnId="t", start=0, end=slot)
        voice = retake.Voice(provider, lambda _: transcript, matcher, "egyptian",
                             {"t": (line, "same reference", has_fade)})
        budget = retake.Budget(quota, 20, lambda: 0)
        with tempfile.TemporaryDirectory() as tmp:
            result = retake.improve(voice, budget, dict(turnId="t", provider=provider.name, checks=checks),
                                    original, before, english, (cue_frames(line), 0, slot), Path(tmp))
        return result, provider.calls, budget

    def test_pilot_one_kept_two_accepted(self):
        result, calls, _ = self.run_retake(tone(1.5), original=tone(1.5))
        self.assertIsNone(result)
        self.assertEqual(calls, [])
        result, calls, _ = self.run_retake(tone(1.5))
        self.assertEqual(result[2], ["timing_retake"])
        line, reference, strategy = calls[0]
        self.assertEqual(reference, "same reference")
        self.assertIs(strategy, Strategy.FIT_CUE)
        self.assertAlmostEqual(line["targetSpeechSeconds"], 1.5)

    def test_word_loss_voice_and_excess_speed_refused(self):
        for candidate, kwargs in [(tone(1.5), {"transcript": "مرحبا"}),
                                  (tone(1.5), {"matcher": lambda *_: False}),
                                  (tone(1.2), {}),
                                  (tone(1.45), {"words": "مرحبا بكم في هذا اللقاء الجميل",
                                                "transcript": "مرحبا بكم في هذا اللقاء الجميل"})]:
            with self.subTest(kwargs=kwargs):
                result, calls, _ = self.run_retake(candidate, **kwargs)
                self.assertIsNone(result)
                self.assertEqual(len(calls), 0 if "words" in kwargs else 2)

    def test_small_cost_paid_attempt_allowed_when_target_can_sync(self):
        result, calls, _ = self.run_retake(tone(1.56), original=tone(1.69))
        self.assertEqual(len(calls), 1)
        self.assertEqual(result[2], ["timing_retake"])
        self.assertTrue(result[1]["inSync"])

    def test_omnivoice_target_clamped_to_cue_room_before_pay(self):
        _, calls, _ = self.run_retake(tone(1.7), original=tone(1.87, lead=.03),
                                      english=((.03, 1.76),), slot=1.9, provider_type=FixedLengthProvider)
        self.assertTrue(calls)
        line, _, strategy = calls[0]
        self.assertAlmostEqual(line["targetSpeechSeconds"], 1.7)
        target = omnivoice_options(dict(line, targetSpeechSeconds=1.73), 1, strategy)["duration"]
        self.assertAlmostEqual(target, line["targetSpeechSeconds"])
        self.assertAlmostEqual(target + 2 * OMNIVOICE_PADDING_SECONDS, 1.9)

    def test_omnivoice_floor_skips_small_improvement_unless_target_can_sync(self):
        for english_end, expected_calls in ((1.32, 0), (1.39, 2)):
            with self.subTest(english_end=english_end), patch.object(retake, "try_stretch", return_value=None):
                _, calls, budget = self.run_retake(tone(1.5), original=tone(1.56),
                                                   english=((.1, english_end),),
                                                   provider_type=FixedLengthProvider)
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(budget.tts_calls, expected_calls)
                if calls:
                    line, _, strategy = calls[0]
                    self.assertAlmostEqual(line["targetSpeechSeconds"], syllable_floor(line["text"]))
                    self.assertAlmostEqual(omnivoice_options(dict(line, targetSpeechSeconds=1.29),
                                                             1, strategy)["duration"], 1.5)

    def test_cut_fixed_length_retake_refused_with_perfect_asr(self):
        result, calls, _ = self.run_retake(tone(1.5), provider_type=FixedLengthProvider)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(result)

    def test_converted_retake_rechecks_ending_without_fade(self):
        with patch("app.voice.generate.decoded_cut_ending", side_effect=lambda _, has_fade, phrased: not has_fade) as cut:
            result, calls, _ = self.run_retake(tone(1.5), provider_type=ConvertingProvider)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(result)
        self.assertEqual([call.kwargs["has_fade"] for call in cut.call_args_list], [True, False] * 2)

    def test_stretched_fixed_length_take_inherits_source_fade_and_rejects_cut(self):
        for has_fade, provider in ((True, FixedLengthProvider), (False, ConvertingProvider)):
            with self.subTest(has_fade=has_fade), patch.object(retake, "stretch") as stretch, \
                    patch("app.voice.generate.decoded_cut_ending", return_value=True) as cut:
                stretch.side_effect = lambda _, speed, path, **kw: fit.write_take(path, tone(3 / speed))
                result, calls, _ = self.run_retake(tone(3), original=tone(3), english=((.1, 2.86),),
                                                   slot=4, provider_type=provider, has_fade=has_fade,
                                                   checks=(COMPLETION_CHECKS[StopReason.FIXED_LENGTH_COMPLETE],),
                                                   quota=1)
                self.assertEqual(calls, [])
                self.assertIsNone(result)
                cut.assert_called_once()
                self.assertIs(cut.call_args.kwargs["has_fade"], has_fade)

    def test_stretch_of_accepted_converted_retake_is_screened_again(self):
        with patch.object(retake, "stretch") as stretch, \
                patch("app.voice.generate.decoded_cut_ending", side_effect=[False, False, True]) as cut:
            stretch.side_effect = lambda _, speed, path, **kw: fit.write_take(path, tone(1.99 / speed))
            result, calls, _ = self.run_retake(tone(1.99), original=tone(2.4), english=((.1, 1.86),),
                                               provider_type=ConvertingProvider, has_fade=False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result[2], ["timing_retake"])
        stretch.assert_called_once()
        self.assertEqual([call.kwargs["has_fade"] for call in cut.call_args_list], [True, False, False])

    def test_pilot_three_refuses_pause_regression(self):
        rate = 8000
        def phrases(first, second, end):
            return measure.Audio(np.r_[tone(first).samples, np.zeros(round((second-first-.1)*rate),
                                                                     dtype="int16"),
                                       tone(end-second, lead=0).samples], rate)
        result, _, _ = self.run_retake(phrases(.36, 1.12, 1.8),
                                      english=((.1, .6), (.85, 1.8)),
                                      original=phrases(.5, .85, 2.2))
        self.assertIsNone(result)

    def test_budget_counts_attempts_and_stops_on_clock(self):
        now = [0]
        budget = retake.Budget(4, 10, lambda: now[0])
        self.assertTrue(budget.allows_tts())
        with budget.attempt("t", "timing_retake"):
            now[0] = 5
        self.assertFalse(budget.allows_tts())
        self.assertEqual(budget.attempts[0]["seconds"], 5)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_atempo_keeps_pitch_and_fits(self):
        original = tone(3, lead=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "take.wav"
            retake.stretch(original, 1.08, path, timeout=5)
            changed = fit.read_take(path)
        def f0(audio):
            return np.argmax(abs(np.fft.rfft(audio.samples))) * audio.rate / len(audio.samples)
        self.assertAlmostEqual(f0(original), f0(changed), delta=1)
        self.assertAlmostEqual(len(changed.samples) / 8000, 3 / 1.08, delta=.04)
        self.assertTrue(fits_export_frames(len(changed.samples), changed.rate, 134400))

    def test_worst_cost_first_and_unresolved_when_quota_spent(self):
        english = [(0.1, 1.6)]
        provider = Provider(tone(1.5))
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            folder = job / "fit"
            folder.mkdir()
            lines = []
            inputs = {}
            for index, length in enumerate((1.8, 1.92)):
                audio = tone(length)
                path = job / f"{index}.wav"
                fit.write_take(path, audio)
                turn = str(index)
                take = dict(turnId=turn, audioPath=path.name, provider="fake",
                            start=index * 4, duration=len(audio.samples) / audio.rate)
                metrics = measure.compare_runs(english, measure.detect_runs(audio))
                lines.append(fit.TimedLine(take, metrics, metrics, [], (144000, 0, 3), english))
                inputs[turn] = dict(take, end=3, text="مرحبا بكم", speakerId="s"), None, True
            voice = retake.Voice(provider, lambda _: "مرحبا بكم", None, "egyptian", inputs)
            budget = retake.Budget(2, 20, lambda: 0)
            fit.spend_budget(job, lines, folder, voice, budget)
        self.assertEqual([call[0]["turnId"] for call in provider.calls], ["1"])
        self.assertTrue(lines[0].row()["unresolved"])
        self.assertFalse(lines[1].row()["unresolved"])

    def test_over_deadline_candidate_not_published(self):
        now = [0]
        attempt = retake.Voice.faster

        def slow(*args):
            stop = attempt(*args)
            now[0] = 6
            return stop

        audio = tone(1.8)
        english = [(0.1, 1.6)]
        metrics = measure.compare_runs(english, measure.detect_runs(audio))
        provider = Provider(tone(1.5))
        line = dict(text="مرحبا بكم", speakerId="s", start=0, end=3)
        voice = retake.Voice(provider, lambda _: line["text"], None, "egyptian", {"t": (line, None, True)})
        budget = retake.Budget(4, 10, lambda: now[0])
        with tempfile.TemporaryDirectory() as tmp, patch.object(retake.Voice, "faster", slow):
            result = retake.improve(voice, budget, dict(turnId="t", provider="fake"),
                                    audio, metrics, english, (144000, 0, 3), Path(tmp))
        self.assertIsNone(result)
        self.assertEqual(len(provider.calls), 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_stretch_gets_a_fresh_word_check(self):
        audio = tone(3)
        english = [(0.1, 2.86)]
        before = measure.compare_runs(english, measure.detect_runs(audio))
        # One line gives no paid synthesis quota; the stretch still fits the CPS cap.
        text = ("مرحبا " * 5).strip()  # natural pace leaves room to stretch without passing MAX_SQUEEZE
        line = dict(text=text, speakerId="s", start=0, end=4)
        for transcript in (text, "مرحبا"):
            heard = []
            def transcribe(path):
                heard.append(len(fit.read_take(path).samples))
                return transcript
            voice = retake.Voice(Provider(audio), transcribe, None, "egyptian", {"t": (line, None, True)})
            budget = retake.Budget(1, 20, lambda: 0)
            with tempfile.TemporaryDirectory() as tmp:
                result = retake.improve(voice, budget, dict(turnId="t", provider="fake"),
                                        audio, before, english, (144000, 0, 3), Path(tmp))
            self.assertEqual(len(heard), 1)
            self.assertLess(heard[0], len(audio.samples))
            self.assertEqual(result is not None, transcript == text)
            if result:
                self.assertEqual(result[2], ["timing_stretch"])
