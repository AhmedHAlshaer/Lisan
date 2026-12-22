"""Measure each dubbed line's speech timing against the English (design: docs/design/timing-sync.md §1)."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

try:
    import numpy
except ImportError:
    numpy = None

if numpy is not None:
    from app.audio.activity import frame_length, speech_runs
    from app.timing import measure, report

REPO = Path(__file__).resolve().parents[1]
STEM_RATE = 16_000
TAKE_RATE = 24_000


def phrase(rate, seconds, amplitude=0.4):
    """Speech-like sound: 0.2 s syllables of a falling tone, 0.05 s apart (one run for the detector)."""
    times = numpy.arange(round(0.2 * rate)) / rate
    syllable = numpy.sin(2 * numpy.pi * 180 * times) * numpy.linspace(1.0, 0.3, len(times))
    gap = numpy.zeros(round(0.05 * rate))
    count = max(1, round(seconds / 0.25))
    return amplitude * numpy.concatenate([numpy.concatenate([syllable, gap]) for _ in range(count)])[:-len(gap)]


def place(length_seconds, rate, *pieces):
    """A signal of `length_seconds` with each (start seconds, samples) piece added in."""
    signal = numpy.zeros(round(length_seconds * rate))
    for start, samples in pieces:
        begin = round(start * rate)
        signal[begin:begin + len(samples)] += samples
    return signal


def audio(samples, rate):
    return measure.Audio(numpy.asarray(samples, dtype="float32"), rate)


def turn(turn_id, start, end, speaker="speaker-1", overlap=False, text="Hello there."):
    return {"id": turn_id, "speakerId": speaker, "start": start, "end": end, "overlap": overlap, "text": text}


@unittest.skipIf(numpy is None, "NumPy is not installed")
class DetectorTests(unittest.TestCase):
    def test_gaps_under_the_merge_gap_join_one_run(self):
        frames = numpy.array([1] * 5 + [0] * 11 + [1] * 5 + [0] * 13 + [1] * 5, dtype=bool)
        runs = speech_runs(frames, 0.01, measure.MERGE_GAP_SECONDS)
        self.assertEqual([(round(a, 3), round(b, 3)) for a, b in runs], [(0.0, 0.21), (0.34, 0.39)])


@unittest.skipIf(numpy is None, "NumPy is not installed")
class MeasureTurnTests(unittest.TestCase):
    CUE = turn("turn-1", 2.0, 4.5)

    def stem_with_line(self, speech_start=0.3, noise=0.0):
        """A 6 s stem whose line starts `speech_start` s into the cue, over faint steady noise."""
        rng = numpy.random.default_rng(7)
        stem = place(6.0, STEM_RATE, (self.CUE["start"] + speech_start, phrase(STEM_RATE, 1.5)))
        return audio(stem + noise * rng.standard_normal(len(stem)), STEM_RATE)

    def take_with_line(self, speech_start):
        return audio(place(2.6, TAKE_RATE, (speech_start, phrase(TAKE_RATE, 1.5))), TAKE_RATE)

    def test_tight_cue_recovers_speech_in_both_margins(self):
        cue = turn("turn-1", 2.4, 3.65)
        stem = self.stem_with_line()
        result = measure.measure_turn(cue, [cue], self.take_with_line(0), stem)
        self.assertNotIn("abstain", result)
        self.assertAlmostEqual(result["english"]["start"], -0.10)
        self.assertAlmostEqual(result["english"]["end"], 1.35)

    def test_margin_stops_before_neighbouring_speech(self):
        before = turn("before", 1.0, 1.8)
        cue = turn("turn-1", 2.0, 2.18)
        after = turn("after", 2.5, 3.0)
        line = phrase(STEM_RATE, 0.2)
        stem = audio(place(6.0, STEM_RATE, (1.65, line), (1.99, line), (2.4, line)), STEM_RATE)
        result = measure.measure_turn(cue, [after, cue, before], self.take_with_line(0), stem)
        self.assertNotIn("abstain", result)
        self.assertAlmostEqual(result["english"]["start"], -0.01)
        self.assertAlmostEqual(result["english"]["end"], 0.19)

    def test_short_fully_voiced_cue_in_a_quiet_clip(self):
        cue = turn("turn-1", 2.0, 2.22)
        tone = 0.4 * numpy.sin(2 * numpy.pi * 180 * numpy.arange(STEM_RATE // 5) / STEM_RATE)
        stem = audio(place(6.0, STEM_RATE, (2.01, tone)), STEM_RATE)
        # Adjacent cues leave no extra room: the clip floor, not padding, must help.
        turns = [turn("before", 1.0, 2.0), cue, turn("after", 2.22, 3.0)]
        result = measure.measure_turn(cue, turns, self.take_with_line(0), stem)
        self.assertNotIn("abstain", result)
        self.assertAlmostEqual(result["english"]["start"], 0.01)
        self.assertAlmostEqual(result["english"]["end"], 0.21)

    def test_a_known_shift_is_measured_within_ten_ms(self):
        stem = self.stem_with_line(noise=0.4 * 10 ** (-50 / 20))
        for shift in (-0.2, -0.05, 0.0, 0.037, 0.25):
            with self.subTest(shift=shift):
                result = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.3 + shift), stem)
                self.assertNotIn("abstain", result)
                self.assertLessEqual(abs(result["onsetError"] - shift), 0.01)
                self.assertLessEqual(abs(result["endError"] - shift), 0.01)

    def test_a_take_on_time_is_in_sync_and_a_late_one_is_not(self):
        stem = self.stem_with_line()
        on_time = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.3), stem)
        late = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.6), stem)
        self.assertTrue(on_time["inSync"])
        self.assertEqual(on_time["cost"], 0)
        self.assertFalse(late["inSync"])
        self.assertAlmostEqual(late["cost"], (0.3 - 0.12) + (0.3 - 0.12), delta=0.02)

    def test_a_noise_only_stem_abstains(self):
        rng = numpy.random.default_rng(3)
        noise = audio(0.05 * rng.standard_normal(6 * STEM_RATE), STEM_RATE)
        result = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.3), noise)
        self.assertEqual(result, {"abstain": measure.TOO_NOISY})

    def test_no_dialogue_stem_abstains(self):
        result = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.3), None)
        self.assertEqual(result, {"abstain": measure.NO_STEM})

    def test_an_overlapping_line_abstains(self):
        flagged = dict(self.CUE, overlap=True)
        other = turn("turn-2", 4.0, 5.0, speaker="speaker-2")
        stem, take = self.stem_with_line(), self.take_with_line(0.3)
        self.assertEqual(measure.measure_turn(flagged, [flagged], take, stem), {"abstain": measure.OVERLAPS})
        self.assertEqual(measure.measure_turn(self.CUE, [self.CUE, other], take, stem),
                         {"abstain": measure.OVERLAPS})

    def test_a_stem_silent_or_ending_inside_the_line_abstains(self):
        take = self.take_with_line(0.3)
        silent = audio(numpy.zeros(6 * STEM_RATE), STEM_RATE)
        short = audio(self.stem_with_line().samples[:4 * STEM_RATE], STEM_RATE)
        self.assertEqual(measure.measure_turn(self.CUE, [self.CUE], take, silent), {"abstain": measure.NO_ENGLISH})
        self.assertEqual(measure.measure_turn(self.CUE, [self.CUE], take, short), {"abstain": measure.SHORT_STEM})

    def test_steady_noise_near_the_detection_range_abstains(self):
        # Review of 70c271c (R3): noise ~30.5 dB under the peak frame gave edges 300-640 ms off.
        take, wrong = self.take_with_line(0.3), []
        for seed in range(50):
            rng = numpy.random.default_rng(seed)
            clean = self.stem_with_line().samples
            stem = audio(clean + 0.4 * 10 ** (-33.5 / 20) * rng.standard_normal(len(clean)), STEM_RATE)
            result = measure.measure_turn(self.CUE, [self.CUE], take, stem)
            if result != {"abstain": measure.TOO_NOISY}:
                wrong.append((seed, result.get("onsetError"), result.get("endError")))
        self.assertEqual(wrong, [])

    def test_bleed_quiet_only_at_the_cue_edges_abstains(self):
        # Review of 70c271c (R3): music bleed 22 dB under the speech, quiet in the cue's first
        # and last 50 ms, was reported as English speech from 0.05 s to 2.45 s.
        rng = numpy.random.default_rng(22)
        span = self.CUE["end"] - self.CUE["start"] - 0.1
        bleed = 0.4 / numpy.sqrt(2) * 10 ** (-22 / 20) * rng.standard_normal(round(span * STEM_RATE))
        stem = audio(self.stem_with_line().samples + place(6.0, STEM_RATE, (self.CUE["start"] + 0.05, bleed)),
                     STEM_RATE)
        result = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.3), stem)
        self.assertEqual(result, {"abstain": measure.TOO_NOISY})

    def test_bleed_under_well_filled_cues(self):
        for seconds in (1.75, 2.0, 2.25):
            self.assert_bleed_abstains(self.CUE, 6, 2.1, seconds, 2.05, 2.4, -22)

    def test_bleed_around_tight_cue(self):
        cue = turn("turn-1", 2.0, 3.5)
        for db in (-22, -28):
            self.assert_bleed_abstains(cue, 6, 2.0, 1.5, 1.7, 2.1, db)

    def test_amplitude_modulated_bleed_around_tight_cue(self):
        cue = turn("turn-1", 2.0, 3.5)
        for hz, depth, db in ((4, 0.5, -22), (8, 0.3, -22), (8, 0.3, -28),
                              (8, 0.2, -22), (8, 0.2, -28)):
            with self.subTest(hz=hz, depth=depth):
                self.assert_bleed_abstains(
                    cue, 6, 2.0, 1.5, 1.7, 2.1, db,
                    envelope=lambda t: 1 + depth * numpy.sin(2 * numpy.pi * hz * t))

    def test_plucked_bleed_around_tight_cue(self):
        cue = turn("turn-1", 2.0, 3.5)
        for db in (-22, -28):
            self.assert_bleed_abstains(
                cue, 6, 2.0, 1.5, 1.7, 2.1, db,
                envelope=lambda t: numpy.exp(-(t % 0.25) / 0.15))

    def test_amplitude_modulated_bleed_under_well_filled_cue(self):
        self.assert_bleed_abstains(
            self.CUE, 6, 2.1, 2.0, 2.05, 2.4, -22,
            envelope=lambda t: 1 + 0.3 * numpy.sin(2 * numpy.pi * 4 * t))

    def test_steady_noise_confined_to_a_scene(self):
        self.assert_bleed_abstains(self.CUE, 60, 2.1, 2.25, 0, 10, -33.5, rms=0.4, expected=(measure.TOO_NOISY, measure.NO_EDGES))

    def assert_bleed_abstains(self, cue, length, onset, seconds, bleed_start, span, db,
                              rms=0.4 / 2**0.5, expected=(measure.TOO_NOISY,), envelope=None):
        clean = phrase(STEM_RATE, seconds)
        take = self.take_with_line(0.3)
        for seed in range(20):
            with self.subTest(seconds=seconds, db=db, seed=seed):
                rng = numpy.random.default_rng(seed)
                bleed = rms * 10 ** (db / 20) * rng.standard_normal(round(span * STEM_RATE))
                if envelope is not None:
                    bleed *= envelope(numpy.arange(len(bleed)) / STEM_RATE)
                stem = audio(place(length, STEM_RATE, (onset, clean), (bleed_start, bleed)), STEM_RATE)
                result = measure.measure_turn(cue, [cue], take, stem)
                self.assertIn(result.get("abstain"), expected)

    def test_fading_tail_is_measurable_but_steady_fricative_still_abstains(self):
        cue = turn("turn-1", 2.0, 3.5)
        line = phrase(STEM_RATE, 1.5)
        rng = numpy.random.default_rng(42)
        for seconds in (0.15, 0.20, 0.25):
            with self.subTest(seconds=seconds):
                count = round(seconds * STEM_RATE)
                noise = 0.4 / numpy.sqrt(2) * rng.standard_normal(count)
                for fading in (False, True):
                    db = numpy.linspace(-16, -30, count) if fading else -20
                    tail = noise * 10 ** (db / 20)
                    stem = audio(place(6, STEM_RATE, (2.0, line), (3.45, tail)), STEM_RATE)
                    result = measure.measure_turn(cue, [cue], self.take_with_line(0), stem)
                    if fading:
                        self.assertGreater(result["english"]["end"], 1.5)
                    else:
                        self.assertEqual(result, {"abstain": measure.TOO_NOISY})

    def test_neighbour_window_can_cut_off_a_final_syllable(self):
        cue = turn("turn-1", 2.0, 2.98)
        after = turn("turn-2", 3.13, 4.0, "speaker-2")
        line = phrase(STEM_RATE, 1.0)
        final = phrase(STEM_RATE, 0.2)[:round(0.12 * STEM_RATE)]
        stem = audio(place(6, STEM_RATE, (2.0, line), (3.01, final), (3.15, line[:8000])), STEM_RATE)
        self.assertEqual(measure.measure_turn(cue, [cue, after], self.take_with_line(0), stem),
                         {"abstain": measure.NO_EDGES})

    def test_detached_word_but_not_clicks_in_unclaimed_margin(self):
        cue = turn("turn-1", 2.1, 3.0)
        line = phrase(STEM_RATE, 1.0)
        for duration in (0.02, 0.08, 0.15, 0.20):
            with self.subTest(duration=duration):
                detached = line[:round(duration * STEM_RATE)]
                stem = audio(place(6, STEM_RATE, (1.92 - duration, detached), (2.07, line)), STEM_RATE)
                result = measure.measure_turn(cue, [cue], self.take_with_line(0), stem)
                if duration >= 0.15:
                    self.assertEqual(result, {"abstain": measure.NO_EDGES})
                else:
                    self.assertAlmostEqual(result["english"]["start"], -0.03)

    def test_a_cue_shorter_than_one_frame_abstains(self):
        # Review of 70c271c (R4): an empty cue window raised ValueError instead of abstaining.
        take, stem = self.take_with_line(0.3), self.stem_with_line()
        for cue in (turn("turn-1", 2.0, 2.00002), turn("turn-1", 2.0, 2.005)):
            with self.subTest(end=cue["end"]):
                self.assertEqual(measure.measure_turn(cue, [cue], take, stem), {"abstain": measure.SHORT_CUE})

    def test_english_past_the_cue_end_is_seen_in_a_partial_last_frame(self):
        # Review of 70c271c (R5): the zero-padded last 0.2 ms of the cue hid English running past its end.
        cue = turn("turn-1", 2.0, 3.7002)
        tail = place(0.75, STEM_RATE, (0.0, 0.4 * 10 ** (-15 / 20) * numpy.sin(
            2 * numpy.pi * 180 * numpy.arange(round(0.75 * STEM_RATE)) / STEM_RATE)))
        stem = audio(place(6.0, STEM_RATE, (2.3, phrase(STEM_RATE, 1.0)), (3.28, tail)), STEM_RATE)
        # A touching next cue prevents widening on the right.
        next_cue = turn("turn-2", cue["end"], 4.5)
        result = measure.measure_turn(cue, [cue, next_cue], self.take_with_line(0.3), stem)
        self.assertEqual(result, {"abstain": measure.NO_EDGES})

    def test_english_cut_off_by_the_widened_edge_abstains(self):
        tone = 0.4 * numpy.sin(2 * numpy.pi * 180 * numpy.arange(STEM_RATE) / STEM_RATE)
        stem = audio(place(6.0, STEM_RATE, (1.4, tone)), STEM_RATE)
        result = measure.measure_turn(self.CUE, [self.CUE], self.take_with_line(0.3), stem)
        self.assertEqual(result, {"abstain": measure.NO_EDGES})

    def test_a_silent_take_abstains(self):
        result = measure.measure_turn(self.CUE, [self.CUE], audio(numpy.zeros(TAKE_RATE), TAKE_RATE),
                                      self.stem_with_line())
        self.assertEqual(result, {"abstain": measure.SILENT_TAKE})


@unittest.skipIf(numpy is None, "NumPy is not installed")
class CompareRunsTests(unittest.TestCase):
    """Errors from speech runs given in seconds from the cue start."""

    def test_the_end_may_be_early_by_more_than_it_may_be_late(self):
        english = [(0.3, 2.0)]
        for end_error, in_sync in ((-0.25, True), (0.10, True), (0.25, False), (-0.35, False)):
            with self.subTest(end_error=end_error):
                result = measure.compare_runs(english, [(0.3, 2.0 + end_error)])
                self.assertAlmostEqual(result["endError"], end_error)
                self.assertIs(result["inSync"], in_sync)
        self.assertAlmostEqual(measure.compare_runs(english, [(0.3, 2.25)])["cost"], 0.13)
        self.assertAlmostEqual(measure.compare_runs(english, [(0.3, 1.65)])["cost"], 0.05)

    def test_the_onset_tolerance_is_the_same_both_ways(self):
        english = [(0.3, 2.0)]
        for onset_error, in_sync in ((-0.11, True), (0.11, True), (-0.13, False), (0.13, False)):
            with self.subTest(onset_error=onset_error):
                result = measure.compare_runs(english, [(0.3 + onset_error, 2.0)])
                self.assertAlmostEqual(result["onsetError"], onset_error)
                self.assertIs(result["inSync"], in_sync)

    def test_pauses_are_matched_in_order_when_both_sides_have_the_same_count(self):
        english = [(0.3, 1.0), (1.5, 2.2), (2.6, 3.0)]
        close = measure.compare_runs(english, [(0.3, 0.9), (1.6, 2.1), (2.5, 3.0)])
        self.assertTrue(close["pausesMatched"])
        self.assertEqual([round(error, 3) for error in close["pauseErrors"]], [0.1, -0.1])
        self.assertTrue(close["inSync"])
        far = measure.compare_runs(english, [(0.3, 1.0), (1.9, 2.2), (2.6, 3.0)])
        self.assertEqual([round(error, 3) for error in far["pauseErrors"]], [0.4, 0.0])
        self.assertFalse(far["inSync"])
        self.assertAlmostEqual(far["cost"], 0.15)

    def test_exact_tolerances_and_thresholds_hold_at_every_frame(self):
        # Review of 70c271c (R2): detector times are frame multiples, and float drift put lines at
        # exactly +-0.12 s onset, +0.12/-0.30 s end or 0.25 s pause error out of sync, and missed
        # pauses of exactly 0.25 s and stray pauses of exactly 0.35 s.
        frame = frame_length(STEM_RATE, measure.FRAME_SECONDS) / STEM_RATE

        def runs(*pairs, start):
            return [((start + begin) * frame, (start + end) * frame) for begin, end in pairs]

        failures = []
        for i in range(12, 500):
            english = runs((0, 150), start=i)
            cases = {
                "onset +0.12": (english, runs((12, 150), start=i), True, 0, 0),
                "onset -0.12": (english, runs((-12, 150), start=i), True, 0, 0),
                "end +0.12": (english, runs((0, 162), start=i), True, 0, 0),
                "end -0.30": (english, runs((0, 120), start=i), True, 0, 0),
                "pause 0.25": (runs((0, 50), (75, 150), start=i), runs((0, 50), (75, 150), start=i), True, 1, 0),
                "pause error 0.25": (runs((0, 50), (75, 150), start=i), runs((0, 50), (100, 150), start=i),
                                     True, 1, 0),
                "stray 0.35": (english, runs((0, 40), (75, 150), start=i), False, 1, 1),
            }
            for name, (theirs, ours, in_sync, pauses, stray) in cases.items():
                result = measure.compare_runs(theirs, ours)
                found = (result["inSync"], result["arabic"]["pauses"], len(result["strayPauses"]))
                if found != (in_sync, pauses, stray):
                    failures.append((name, i))
        self.assertEqual(failures, [])

    def test_gaps_shorter_than_a_pause_are_not_pauses(self):
        result = measure.compare_runs([(0.3, 1.0), (1.2, 2.0)], [(0.3, 2.0)])
        self.assertTrue(result["pausesMatched"])
        self.assertEqual(result["pauseErrors"], [])

    def test_different_pause_counts_are_not_matched(self):
        result = measure.compare_runs([(0.3, 1.0), (1.5, 2.2)], [(0.3, 2.2)])
        self.assertFalse(result["pausesMatched"])
        self.assertEqual(result["pauseErrors"], [])
        self.assertTrue(result["inSync"])

    def test_a_long_arabic_pause_over_continuous_english_is_stray(self):
        english = [(0.3, 2.2)]
        stray = measure.compare_runs(english, [(0.3, 0.9), (1.3, 2.2)])
        self.assertEqual([round(pause, 3) for pause in stray["strayPauses"]], [0.4])
        self.assertFalse(stray["inSync"])
        self.assertAlmostEqual(stray["cost"], 0.4)
        short = measure.compare_runs(english, [(0.3, 0.9), (1.2, 2.2)])
        self.assertEqual(short["strayPauses"], [])
        self.assertTrue(short["inSync"])

    def test_an_arabic_pause_where_the_english_also_pauses_is_not_stray(self):
        result = measure.compare_runs([(0.3, 1.0), (1.3, 2.2)], [(0.3, 0.9), (1.4, 2.2)])
        self.assertEqual(result["strayPauses"], [])
        self.assertEqual([round(error, 3) for error in result["pauseErrors"]], [0.1])

    def test_a_short_english_gap_does_not_excuse_a_long_arabic_pause(self):
        result = measure.compare_runs([(0.3, 1.0), (1.2, 2.2)], [(0.3, 0.9), (1.4, 2.2)])
        self.assertEqual([round(pause, 3) for pause in result["strayPauses"]], [0.5])


def write_wav(path, samples, rate):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes((numpy.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())


@unittest.skipIf(numpy is None, "NumPy is not installed")
class ReportTests(unittest.TestCase):
    """A finished dub folder in the layout dub_jobs writes: upload/dialogue.wav, upload/<job>/..."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        upload = Path(directory.name)
        self.job = upload / "job-1"
        (self.job / "voice-run").mkdir(parents=True)
        turns = [turn("turn-1", 1.0, 3.0), turn("turn-2", 3.5, 5.5),
                 turn("turn-3", 6.0, 8.0, overlap=True), turn("turn-4", 8.5, 9.5)]
        review = {"version": 1, "sourceId": hashlib.sha256(b"clip").hexdigest(), "revision": 2,
                  "approved": True, "turns": turns}
        line = phrase(STEM_RATE, 1.0)
        write_wav(upload / "dialogue.wav",
                  place(10.0, STEM_RATE, *((cue["start"] + 0.3, line) for cue in turns)), STEM_RATE)
        # turn-1 on time, turn-2 late by 0.4 s, turn-3 overlaps; turn-4 failed to voice.
        takes = []
        for cue, delay in ((turns[0], 0.3), (turns[1], 0.7), (turns[2], 0.3)):
            path = self.job / "voice-run" / f"{cue['id']}.wav"
            samples = place(1.8, TAKE_RATE, (delay, phrase(TAKE_RATE, 1.0)))
            write_wav(path, samples, TAKE_RATE)
            takes.append({"turnId": cue["id"], "speakerId": cue["speakerId"], "start": cue["start"],
                          "end": cue["end"], "duration": len(samples) / TAKE_RATE,
                          "audioPath": path.relative_to(self.job).as_posix(), "provider": "omnivoice",
                          "checks": ["decoded_pcm"]})
        identity = {"version": 1, "sourceId": review["sourceId"], "reviewRevision": 2, "dialect": "egyptian"}
        voice = {**identity, "takes": takes, "failures": [
            {"turnId": "turn-4", "speakerId": "speaker-1", "attempts": 3, "reason": "Screening rejected."}]}
        adapted = {**identity, "lines": [{"turnId": cue["id"], "text": "مرحبا يا صاحبي"} for cue in turns]}
        for name, value in (("review.json", review), ("voice.json", voice),
                            ("screened.json", {"adapted": adapted, "voice": voice})):
            (self.job / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def test_a_dub_folder_is_reported_per_clip(self):
        result = report.measure_job(self.job)
        summary = result["summary"]
        self.assertEqual((result["sourceId"], result["dialect"]), (hashlib.sha256(b"clip").hexdigest(), "egyptian"))
        self.assertEqual((summary["lines"], summary["measured"], summary["abstained"], summary["voiceFailures"]),
                         (3, 2, 1, 1))
        self.assertEqual(summary["abstainReasons"], {measure.OVERLAPS: 1})
        self.assertEqual(summary["inSyncShare"], 0.5)
        self.assertAlmostEqual(summary["onsetError"]["median"], 0.2, delta=0.01)
        self.assertAlmostEqual(summary["onsetError"]["p90"], 0.36, delta=0.01)
        self.assertEqual(summary["strayPauses"], 0)
        speech_seconds = 0.95  # four 0.2 s syllables 0.05 s apart
        self.assertAlmostEqual(summary["charactersPerSecond"]["median"],
                               len("مرحبا يا صاحبي") / speech_seconds, delta=0.3)
        rows = {row["turnId"]: row for row in result["lines"]}
        self.assertTrue(rows["turn-1"]["inSync"])
        self.assertFalse(rows["turn-2"]["inSync"])
        self.assertEqual(rows["turn-3"]["abstain"], measure.OVERLAPS)

    def test_a_dub_without_a_dialogue_stem_abstains_on_every_line(self):
        stem = (self.job.parent / "dialogue.wav").resolve()
        stem.unlink()
        result = report.measure_job(self.job)
        summary = result["summary"]
        self.assertEqual((summary["measured"], summary["abstained"], summary["inSyncShare"]), (0, 3, None))
        self.assertEqual(summary["abstainReasons"], {measure.NO_STEM: 3})
        # Review of 70c271c (R1): a missing stem is named in the report, not only in each line.
        self.assertIsNone(result["dialogueStem"])
        self.assertIn(f"no dialogue stem at {stem}", report.text_report(result))

    def test_the_report_names_the_stem_it_measured_against(self):
        stem = (self.job.parent / "dialogue.wav").resolve()
        self.assertEqual(report.measure_job(self.job)["dialogueStem"], str(stem))

    def test_the_cli_run_inside_the_job_folder_finds_the_stem(self):
        # Review of 70c271c (R1): "." has no parent, so every line abstained for want of a stem.
        subprocess.run([sys.executable, "-B", "-m", "app.timing", "."], cwd=self.job,
                       env={"PYTHONPATH": str(REPO)}, capture_output=True, text=True, check=True)
        summary = json.loads((self.job / report.REPORT_NAME).read_text(encoding="utf-8"))["summary"]
        self.assertEqual((summary["measured"], summary["abstained"]), (2, 1))

    def test_bracketed_notes_are_not_counted_as_spoken_characters(self):
        # Review of 70c271c (R6): the voice stage never speaks [notes]; count characters as it does.
        screened = json.loads((self.job / "screened.json").read_text(encoding="utf-8"))
        for line in screened["adapted"]["lines"]:
            line["text"] += " [يضحك]"
        (self.job / "screened.json").write_text(json.dumps(screened, ensure_ascii=False), encoding="utf-8")
        rate = report.measure_job(self.job)["summary"]["charactersPerSecond"]["median"]
        self.assertAlmostEqual(rate, len("مرحبا يا صاحبي") / 0.95, delta=0.3)

    def test_the_cli_writes_the_report_and_leaves_the_dub_unchanged(self):
        before = {path: path.read_bytes() for path in self.job.rglob("*") if path.is_file()}
        printed = subprocess.run([sys.executable, "-B", "-m", "app.timing", str(self.job)], cwd=REPO,
                                 capture_output=True, text=True, check=True).stdout
        written = json.loads((self.job / report.REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(written["summary"]["inSyncShare"], 0.5)
        self.assertIn("in sync: 1 of 2 measured", printed)
        self.assertEqual({path: path.read_bytes() for path in before}, before)


if __name__ == "__main__":
    unittest.main()
