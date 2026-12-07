import unittest

from app.analyze import make_draft

SPEAKERS = [{"id": "speaker-1", "name": "Speaker 1"}, {"id": "speaker-2", "name": "Speaker 2"}]


def word(text, start, end):
    return {"text": " " + text, "timestamp": (start, end)}


def runtime_frames(duration):
    samples = round(duration * 16000)
    mel = 1 + (samples + 512 - 400) // 160
    return -(-mel // 8)


def turns(words, spans, overlaps=(), *, duration=60):
    draft = make_draft(words, SPEAKERS, spans, list(overlaps), duration)
    return [(t["start"], t["end"], t["speakerId"], t["text"]) for t in draft["turns"]]


class SortformerTimelineTests(unittest.TestCase):
    def test_padded_silent_tail_is_accepted(self):
        from app.sortformer import load_timeline

        samples = 511_984
        frames = runtime_frames(samples / 16000)
        speakers, spans, overlaps, _ = load_timeline(
            {"segments": [], "frameScores": [0.01] * (4 * frames)}, samples / 16000)
        self.assertEqual((speakers, spans, overlaps), ([], [], []))

    def test_speech_segment_reaching_padded_tail_is_clipped_to_audio(self):
        from app.sortformer import load_timeline

        samples = 511_984
        duration = samples / 16000
        frames = runtime_frames(duration)
        speakers, spans, overlaps, _ = load_timeline(
            {"segments": [{"start": 31.0, "end": frames * 0.08, "speaker": 0}],
             "frameScores": [0.01] * (4 * frames)}, duration)
        self.assertEqual(spans, [(31.0, duration, "speaker-1")])

    def test_out_of_range_frame_count_is_rejected(self):
        from app.sortformer import load_timeline

        samples = 511_984
        frames = runtime_frames(samples / 16000)
        for count in (frames - 2, frames + 2):
            with self.subTest(count=count), self.assertRaises(ValueError):
                load_timeline({"segments": [], "frameScores": [0.01] * (4 * count)}, samples / 16000)


class SortformerTimeoutTests(unittest.TestCase):
    def test_diarize_reports_a_timeout_distinctly(self):
        import subprocess
        from unittest.mock import patch

        from app.sortformer import SortformerTimeout, diarize

        with patch("app.sortformer.ready", return_value=True), \
             patch("app.sortformer.subprocess.run",
                   side_effect=subprocess.TimeoutExpired(["sortformer"], 120)):
            with self.assertRaises(SortformerTimeout):
                diarize("analysis.wav", 60)


class SortformerDraftTests(unittest.TestCase):
    def test_strength_of_score_can_fill_gap_but_never_replace_existing_label(self):
        from app.sortformer import load_timeline

        scores = [[0.01, 0.01, 0.01, 0.01] for _ in range(runtime_frames(4))]
        scores[30:32] = [[0.30, 0.09, 0, 0]] * 2
        scores[36:38] = [[0.30, 0.25, 0, 0]] * 2
        scores[41:43] = [[0.60, 0.01, 0, 0]] * 2
        speakers, spans, overlaps, recover = load_timeline({
            "segments": [{"start": 0, "end": 2.1, "speaker": 0},
                         {"start": 3.2, "end": 4, "speaker": 1}],
            "frameScores": [value for frame in scores for value in frame],
        }, 4)
        words = [word("Sure.", 2.4, 2.55), word("What?", 2.88, 3.04), word("Now.", 3.28, 3.44)]

        draft = make_draft(words, speakers, spans, overlaps, 4, recover_speaker=recover)

        self.assertEqual([(t["speakerId"], t["speakerSuggested"]) for t in draft["turns"]],
                         [("speaker-1", True), (None, False), ("speaker-2", False)])

    def test_uncovered_word_does_not_inherit_neighbour_without_frame_evidence(self):
        from app.sortformer import load_timeline

        speakers, spans, overlaps, recover = load_timeline({
            "segments": [{"start": 0, "end": 0.8, "speaker": 0}],
            "frameScores": [0.01] * (4 * runtime_frames(4)),
        }, 4)
        words = [word("I", 0.65, 0.8), word("agree", 0.81, 1.0)]

        draft = make_draft(words, speakers, spans, overlaps, 4, recover_speaker=recover)

        self.assertEqual([(t["speakerId"], t["text"]) for t in draft["turns"]],
                         [("speaker-1", "I"), (None, "agree")])

    def test_overlapping_tracks_are_retained_and_marked(self):
        from app.sortformer import load_timeline

        speakers, spans, overlaps, _ = load_timeline({
            "segments": [{"start": 0, "end": 1.2, "speaker": 0},
                         {"start": 0.8, "end": 1.6, "speaker": 1}],
            "frameScores": [0.5] * (4 * runtime_frames(2)),
        }, 2)

        self.assertEqual(overlaps, [(0.8, 1.2)])
        draft = make_draft([word("Hi.", 0.85, 1.0)], speakers, spans, overlaps, 2)
        self.assertTrue(draft["turns"][0]["overlap"])
        self.assertIsNone(draft["turns"][0]["speakerId"])


class DraftTests(unittest.TestCase):
    def test_overlapping_duplicate_keeps_earlier_start_and_later_punctuation(self):
        words = [word("FOUR", 23.10, 23.38), word("four,", 23.30, 23.50)]
        result = turns(words, [(23.0, 24.0, "speaker-1")])
        self.assertEqual(result, [(23.10, 23.50, "speaker-1", "four,")])

    def test_overlapping_duplicate_keeps_longer_end_from_earlier_copy(self):
        words = [word("FOUR", 23.10, 23.50), word("four,", 23.30, 23.38)]
        result = turns(words, [(23.0, 24.0, "speaker-1")])
        self.assertEqual(result, [(23.10, 23.50, "speaker-1", "four,")])

    def test_deliberate_repeats_with_touching_or_separate_times_are_kept(self):
        words = [word("no,", 23.0, 23.20), word("no,", 23.20, 23.40),
                 word("no.", 23.41, 23.60)]
        result = turns(words, [(23.0, 24.0, "speaker-1")])
        self.assertEqual(result, [(23.0, 23.60, "speaker-1", "no, no, no.")])

    def test_countdown_with_overlapping_window_estimates_keeps_each_word_once(self):
        words = [
            word("five,", 22.90, 23.12),
            word("four", 23.12, 23.40), word("four,", 23.32, 23.46),
            word("three", 23.46, 23.78), word("three,", 23.72, 23.86),
            word("two,", 23.86, 24.02), word("one,", 24.02, 24.22),
            word("go", 24.22, 24.50),
        ]
        result = turns(words, [(22.85, 24.55, "speaker-1")])
        self.assertEqual(result, [(22.90, 24.50, "speaker-1", "five, four, three, two, one, go")])

    def test_word_stretched_across_music_keeps_its_speaker_and_real_start(self):
        # Whisper can time the first word of a line from the end of the previous speech.
        words = [word("You're", 12.96, 23.40), word("a", 23.40, 23.60), word("jerk.", 23.60, 24.30)]
        result = turns(words, [(23.30, 24.38, "speaker-1")])
        self.assertEqual(result, [(23.10, 24.30, "speaker-1", "You're a jerk.")])

    def test_stretched_continuation_word_without_speech_joins_its_sentence(self):
        words = [word("two,", 9.0, 9.5), word("one,", 9.5, 10.06), word("go!", 10.06, 12.96)]
        result = turns(words, [(4.72, 9.67, "speaker-1")])
        self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                         [("speaker-1", "two, one, go!")])

    def test_word_split_between_two_speakers_stays_unassigned(self):
        words = [word("Hey", 5.0, 6.0)]
        result = turns(words, [(5.0, 5.45, "speaker-1"), (5.55, 6.0, "speaker-2")])
        self.assertEqual(result[0][2], None)

    def test_trimmed_cues_never_start_before_the_previous_turn_ends(self):
        words = [word("Thom.", 24.0, 24.5), word("Look", 24.4, 24.9)]
        result = turns(words, [(23.0, 24.45, "speaker-1"), (24.30, 26.0, "speaker-2")])
        self.assertGreaterEqual(result[1][0], result[0][1])

    def test_zero_length_word_is_kept_in_its_sentence(self):
        words = [word("Finn.", 8.96, 10.12), word("Listen", 10.12, 10.12), word("before", 10.12, 10.6)]
        result = turns(words, [(7.6, 11.65, "speaker-1")])
        self.assertEqual([text for _, _, _, text in result], ["Finn. Listen before"])

    def test_nested_handoff_words_get_positive_ordered_cues(self):
        words = [word("fine.", 5.00, 5.80), word("No", 5.67, 5.79)]
        result = turns(words, [(4.5, 5.70, "speaker-1"), (5.70, 6.5, "speaker-2")])
        self.assertEqual([speaker for _, _, speaker, _ in result], ["speaker-1", "speaker-2"])
        (_, first_end, _, _), (second_start, second_end, _, _) = result
        self.assertGreaterEqual(second_start, first_end)
        self.assertLess(second_start, second_end)

    def test_final_handoff_cues_fit_thirty_second_clip(self):
        words = [word("Fine.", 29.20, 29.98), word("No", 29.96, 30.00)]
        result = turns(words, [(29.0, 29.96, "speaker-1"), (29.96, 30.0, "speaker-2")],
                       duration=30.0)
        self.assertEqual([speaker for _, _, speaker, _ in result], ["speaker-1", "speaker-2"])
        (first_start, first_end, _, _), (second_start, second_end, _, _) = result
        self.assertGreaterEqual(first_start, 0)
        self.assertLess(first_start, first_end)
        self.assertLessEqual(first_end, second_start)
        self.assertLess(second_start, second_end)
        self.assertLessEqual(second_end, 30.0)

    def test_all_turns_stay_inside_clip_with_short_handoff_and_continuation(self):
        words = [word("Fine.", 29.97, 30.01), word("No", 29.985, 30.0),
                 word("way", 29.994, 30.02)]
        result = turns(words, [(29.95, 29.988, "speaker-1"), (29.988, 30.0, "speaker-2")],
                       duration=30.0)
        self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                         [("speaker-1", "Fine."), ("speaker-2", "No way")])
        previous_end = 0
        for start, end, _, text in result:
            with self.subTest(text=text):
                self.assertLessEqual(end, 30.0)
                self.assertLess(start, end)
                self.assertLessEqual(previous_end, start)
            previous_end = end

    def test_lines_separated_by_music_stay_separate_cues(self):
        # Whisper's raw gap is 0.1 s, but the diarized speech is 5.4 s apart.
        words = [word("Look.", 4.0, 5.5), word("There!", 5.6, 10.2)]
        result = turns(words, [(4.0, 4.6, "speaker-1"), (10.0, 10.2, "speaker-1")])
        self.assertEqual([(text, start) for start, _, _, text in result], [("Look.", 4.0), ("There!", 9.8)])


if __name__ == "__main__":
    unittest.main()


class OverlapNoteTest(unittest.TestCase):
    def test_overlap_flag_does_not_split_one_speakers_sentence(self):
        words = [word("Oh,", 42.5, 42.8), word("whatever", 42.86, 43.2), word("Tom!", 43.2, 43.6)]
        draft = make_draft(words, SPEAKERS, [(42.0, 44.0, "speaker-1")], [(42.4, 42.9)], 60)
        self.assertEqual([(t["text"], t["overlap"]) for t in draft["turns"]], [("Oh, whatever Tom!", True)])
