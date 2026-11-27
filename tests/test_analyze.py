import unittest

from app.analyze import make_draft

SPEAKERS = [{"id": "speaker-1", "name": "Speaker 1"}, {"id": "speaker-2", "name": "Speaker 2"}]


def word(text, start, end):
    return {"text": " " + text, "timestamp": (start, end)}


def turns(words, spans, overlaps=()):
    draft = make_draft(words, SPEAKERS, spans, list(overlaps), 60)
    return [(t["start"], t["end"], t["speakerId"], t["text"]) for t in draft["turns"]]


class DraftTests(unittest.TestCase):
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

    def test_lines_separated_by_music_stay_separate_cues(self):
        # Whisper's raw gap is 0.1 s, but the diarized speech is 5.4 s apart.
        words = [word("Look.", 4.0, 5.5), word("There!", 5.6, 10.2)]
        result = turns(words, [(4.0, 4.6, "speaker-1"), (10.0, 10.2, "speaker-1")])
        self.assertEqual([(text, start) for start, _, _, text in result], [("Look.", 4.0), ("There!", 9.8)])


if __name__ == "__main__":
    unittest.main()
