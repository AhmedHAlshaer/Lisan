import unittest
from unittest.mock import Mock

from app.analyze import (SAMPLE_RATE, Heard, find_loop, make_draft, spread_instant_words, timed_words,
                         transcribe_words, transcript_tokens)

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


def spoken(text, start, end):
    return {"text": text, "timestamp": (start, end)}


class WordTimingTests(unittest.TestCase):
    def test_words_keep_punctuation_the_aligner_drops(self):
        tokens = transcript_tokens("Hello, Dr. O'Neil - it's a dilly-dally!")
        aligned = [{"text": text, "start_time": index, "end_time": index + 0.5}
                   for index, text in enumerate(["Hello", "Dr", "O'Neil", "it's", "a", "dillydally"])]
        self.assertEqual([word["text"] for word in timed_words(tokens, aligned)],
                         ["Hello,", "Dr.", "O'Neil-", "it's", "a", "dilly-dally!"])

    def test_missing_space_after_a_sentence_is_restored_but_initials_stay(self):
        self.assertEqual(transcript_tokens("past.It shed U.S. blood."), ["past.", "It", "shed", "U.S.", "blood."])

    def test_alignment_that_lost_a_word_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            timed_words(["Go", "now."], [{"text": "Go", "start_time": 0, "end_time": 1}])

    def test_token_spans_several_aligned_characters(self):
        aligned = [{"text": text, "start_time": index, "end_time": index + 0.5}
                   for index, text in enumerate(["said", "你", "好", "me"])]
        self.assertEqual([(word["text"], word["timestamp"]) for word in timed_words(["said", "你好,", "me."], aligned)],
                         [("said", (0, 0.5)), ("你好,", (1, 2.5)), ("me.", (3, 3.5))])

    def test_one_endless_character_becomes_one(self):
        self.assertEqual(transcript_tokens("A" * 300 + " soooo good"), ["A", "soooo", "good"])

    def test_instant_word_shares_the_next_words_time(self):
        result = spread_instant_words([spoken("Of", 2.0, 2.0), spoken("course", 2.0, 2.4)])
        self.assertEqual([word["timestamp"] for word in result], [(2.0, 2.2), (2.2, 2.4)])

    def test_instant_word_before_silence_takes_only_a_short_time(self):
        result = spread_instant_words([spoken("asses!", 3.0, 3.0), spoken("Go", 5.0, 5.4)])
        self.assertEqual([word["timestamp"] for word in result], [(3.0, 3.25), (5.0, 5.4)])

    def test_instant_word_at_the_end_is_left_for_the_draft_to_pad(self):
        words = [spoken("Go", 1.0, 1.4), spoken("now.", 1.4, 1.4)]
        self.assertEqual(spread_instant_words(words), words)


def heard(*words, truncated=False):
    return Heard(list(words), truncated)


def chant(text, count, *, start=0.0, step=0.4):
    """Evenly spoken words, as the aligner times real repeated speech."""
    return [spoken(word, start + index * step, start + index * step + 0.3)
            for index, word in enumerate((text + " ").split() * count)]


def stuck(text, count, *, at=1.0):
    """Words the aligner could not place, as it times a stuck model's output."""
    return [spoken(word, at, at) for word in text.split() * count]


SPEECH = [(0.0, 60.0, "speaker-1")]


class TranscriptionSafetyTests(unittest.TestCase):
    def setUp(self):
        import numpy
        self.silence = lambda seconds: numpy.zeros(int(seconds * SAMPLE_RATE), dtype="float32")

    def texts(self, words):
        return [word["text"] for word in words]

    def test_short_repeats_are_not_a_loop(self):
        self.assertIsNone(find_loop(stuck("no", 11), SPEECH))
        self.assertIsNone(find_loop(stuck("wait for me", 3), SPEECH))

    def test_runs_without_speaking_time_are_a_loop(self):
        self.assertEqual(find_loop([spoken("well", 0, 0.4), *stuck("sorry", 12)], SPEECH), (1, 1, 12))
        self.assertEqual(find_loop(stuck("i do not know what you are talking about", 4), SPEECH), (0, 9, 4))

    def test_chant_in_detected_speech_is_kept_but_not_over_music(self):
        self.assertIsNone(find_loop(chant("we want the truth", 24), SPEECH))
        self.assertEqual(find_loop(chant("hey", 20), []), (0, 1, 20))

    def test_truncated_run_is_a_loop(self):
        recognize = Mock(return_value=heard(*chant("hey", 20), truncated=True))
        with self.assertRaisesRegex(ValueError, "[Tt]runcat"):
            transcribe_words(recognize, self.silence(7), SPEECH)

    def test_loop_after_a_real_chant_is_found(self):
        self.assertEqual(find_loop(chant("no", 12) + stuck("hey", 12, at=9.0), SPEECH), (12, 1, 12))

    def test_spoken_chant_reaches_the_transcript_whole(self):
        words = chant("No!", 25)
        recognize = Mock(return_value=heard(*words))
        self.assertEqual(transcribe_words(recognize, self.silence(30), SPEECH), words)
        recognize.assert_called_once()

    def test_loop_is_transcribed_again_in_two_parts(self):
        recognize = Mock(side_effect=[heard(*stuck("hey,", 20)), heard(spoken("Hi.", 1.0, 1.5)),
                                      heard(spoken("Bye.", 1.0, 1.5))])
        words = transcribe_words(recognize, self.silence(30), SPEECH)
        self.assertEqual(self.texts(words), ["Hi.", "Bye."])
        self.assertEqual(words[0]["timestamp"], (1.0, 1.5))
        split = len(recognize.call_args_list[1].args[0]) / SAMPLE_RATE
        self.assertAlmostEqual(words[1]["timestamp"][0], split + 1.0)

    def test_truncated_transcript_is_transcribed_again_in_two_parts(self):
        recognize = Mock(side_effect=[heard(spoken("Cut", 1.0, 1.5), truncated=True),
                                      heard(spoken("Hi.", 1.0, 1.5)), heard(spoken("Bye.", 1.0, 1.5))])
        self.assertEqual(self.texts(transcribe_words(recognize, self.silence(30), SPEECH)), ["Hi.", "Bye."])

    def test_loop_that_survives_the_retry_keeps_one_copy(self):
        recognize = Mock(side_effect=lambda samples: heard(*stuck("hey,", 20)))
        self.assertEqual(len(transcribe_words(recognize, self.silence(30), SPEECH)), 2)
        self.assertEqual(recognize.call_count, 3)

    def test_retry_halves_that_reassemble_a_loop_are_not_returned(self):
        run = stuck("Hey!", 11)
        recognize = Mock(side_effect=[heard(*(run + run)), heard(*run), heard(*run)])
        with self.assertRaisesRegex(ValueError, "[Rr]epeat"):
            transcribe_words(recognize, self.silence(30), [])

    def test_span_retries_that_join_into_a_loop_leave_original_words(self):
        spans = [(0, 1, "a"), (1.1, 4, "b")]
        first = spoken("Go!", 0, 4)
        run = stuck("Hey!", 11, at=0.2)
        recognize = Mock(side_effect=[heard(first), heard(*run), heard(*run, spoken("Go!", 0.5, 0.8))])
        self.assertEqual(self.texts(transcribe_words(recognize, self.silence(4), spans)), ["Go!"])

    def test_final_time_sort_cannot_create_a_loop_in_the_draft(self):
        run = stuck("Hey!", 11)
        recognize = Mock(return_value=heard(*run, spoken("Go!", 2, 2.4), *run))
        with self.assertRaisesRegex(ValueError, "final transcript still repeated"):
            transcribe_words(recognize, self.silence(4), SPEECH)

    def test_completed_long_cycle_triggers_split_retry(self):
        phrase = "i do not know what you are talking about but if you show me the letter we can figure it out"
        recognize = Mock(side_effect=[heard(*stuck(phrase, 4)), heard(spoken("Hi.", 1, 1.5)),
                                      heard(spoken("Bye.", 1, 1.5))])
        words = transcribe_words(recognize, self.silence(30), [])
        self.assertEqual(" ".join(self.texts(words)), "Hi. Bye.")

    def test_truncated_retry_halves_are_never_returned(self):
        phrase = "i do not know what you are talking about but if you show me the letter we can figure it out "
        recognize = Mock(return_value=heard(*stuck(phrase, 4), truncated=True))
        with self.assertRaisesRegex(ValueError, "[Tt]runcat"):
            transcribe_words(recognize, self.silence(30), [])

    def test_line_missed_before_a_stretched_phrase_is_heard_by_speaker(self):
        first = [spoken("Good", 0.0, 0.5), spoken("morning,", 0.8, 1.0), spoken("sir.", 1.1, 3.2),
                 spoken("Eight", 4.0, 4.4)]
        shout = [spoken("Fresh", 0.1, 0.5), spoken("meat!", 0.5, 1.0)]
        greeting = [spoken("Good", 0.1, 0.3), spoken("morning,", 0.3, 0.6), spoken("sir.", 0.6, 1.0)]
        recognize = Mock(side_effect=[heard(*first), heard(*shout), heard(*greeting)])
        words = transcribe_words(recognize, self.silence(5), [
            (0.1, 2.1, "speaker-2"), (2.2, 3.3, "speaker-1"), (3.9, 4.5, "speaker-1")])
        self.assertEqual(self.texts(words), ["Fresh", "meat!", "Good", "morning,", "sir.", "Eight"])
        self.assertAlmostEqual(words[2]["timestamp"][0], 2.2)

    def test_retry_never_repeats_words_kept_outside_the_phrase(self):
        first = [spoken("Hello", 0.0, 0.4), spoken("there,", 0.4, 2.2), spoken("friend.", 2.3, 2.45)]
        retry = [spoken("Hello", 0.1, 0.3), spoken("there,", 0.3, 0.6), spoken("friend.", 0.7, 1.0)]
        recognize = Mock(side_effect=[heard(*first), heard(*retry)])
        self.assertEqual(transcribe_words(recognize, self.silence(3), [(0.0, 2.5, "speaker-1")]), first)

    def test_retry_never_repeats_the_line_before_the_phrase(self):
        first = [spoken("Thank", 1.75, 1.9), spoken("you", 1.9, 3.5), spoken("today.", 2.0, 5.0)]
        retry = [spoken("Thank", 0.05, 0.2), spoken("you", 0.2, 0.3), spoken("Stop.", 0.5, 0.8),
                 spoken("today.", 2.5, 3.0)]
        recognize = Mock(side_effect=[heard(*first), heard(*retry)])
        self.assertEqual(transcribe_words(recognize, self.silence(6), [(1.8, 5.0, "speaker-1")]), first)
        self.assertEqual(recognize.call_count, 2)

    def test_missed_line_may_share_words_with_its_neighbours(self):
        first = [spoken("Good", 0.0, 0.5), spoken("sir.", 0.9, 3.2), spoken("Is", 3.6, 3.8),
                 spoken("the", 3.8, 3.9), spoken("meat", 3.9, 4.2), spoken("for", 4.2, 4.4), spoken("sale?", 4.4, 4.9)]
        shout = [spoken(text, 0.1 + index / 4, 0.3 + index / 4)
                 for index, text in enumerate("Grab the meat for sale.".split())]
        greeting = [spoken("Good", 0.1, 0.4), spoken("sir.", 0.5, 1.0)]
        recognize = Mock(side_effect=[heard(*first), heard(*shout), heard(*greeting)])
        words = transcribe_words(recognize, self.silence(6), [
            (0.1, 2.1, "speaker-2"), (2.2, 3.2, "speaker-1"), (3.5, 5.0, "speaker-1")])
        self.assertEqual(" ".join(self.texts(words)), "Grab the meat for sale. Good sir. Is the meat for sale?")

    def test_missed_line_that_shares_a_suffix_with_an_earlier_line_is_kept(self):
        spans = [(0.1, 1.4, "speaker-2"), (1.4, 3.1, "speaker-1"), (3.2, 4.3, "speaker-3")]
        first = [spoken("I", 0.0, 0.1), spoken("bought", 0.1, 0.3), spoken("fresh", 0.3, 0.5),
                 spoken("meat.", 0.5, 0.8), spoken("Good", 1.45, 1.8), spoken("morning.", 1.9, 4.2)]
        missed = [spoken("Grab", 0.15, 0.4), spoken("fresh", 0.4, 0.7), spoken("meat!", 0.7, 1.0)]
        greeting = [spoken("Good", 0.15, 0.4), spoken("morning.", 0.4, 1.0)]
        recognize = Mock(side_effect=[heard(*first), heard(*missed), heard(*greeting)])
        draft = make_draft(transcribe_words(recognize, self.silence(30), spans), SPEAKERS, spans, [], 30)
        self.assertEqual([(turn["speakerId"], turn["text"]) for turn in draft["turns"]],
                         [("speaker-2", "I bought fresh meat."), ("speaker-1", "Grab fresh meat!"),
                          ("speaker-3", "Good morning.")])

    def test_echoed_reply_and_greeting_keep_their_speakers(self):
        spans = [(0, 0.8, "old"), (1.4, 3.1, "vendor"), (3.2, 4.3, "customer")]
        first = [spoken("I", 0, 0.1), spoken("bought", 0.1, 0.3), spoken("fresh", 0.3, 0.5),
                 spoken("meat.", 0.5, 0.8), spoken("Good", 1.45, 1.8), spoken("morning.", 1.9, 4.2)]
        reply = [spoken("Fresh", 0.4, 0.7), spoken("meat!", 0.7, 1)]
        greeting = [spoken("Good", 0.15, 0.4), spoken("morning.", 0.4, 1)]
        recognize = Mock(side_effect=[heard(*first), heard(*reply), heard(*greeting)])
        draft = make_draft(transcribe_words(recognize, self.silence(5), spans), SPEAKERS, spans, [], 5)
        self.assertEqual([(turn["speakerId"], turn["text"]) for turn in draft["turns"]],
                         [("old", "I bought fresh meat."), ("vendor", "Fresh meat!"),
                          ("customer", "Good morning.")])

    def test_market_shout_and_greeting_keep_their_speakers_across_short_gaps(self):
        shout = [spoken("Rabbit,", 0.15, 0.4), spoken("duck", 0.4, 0.7), spoken("meat", 0.7, 0.95),
                 spoken("for", 0.95, 1.1), spoken("sale.", 1.1, 1.35)]
        greeting = [spoken("Good", 0.15, 0.4), spoken("morning,", 0.4, 0.7), spoken("sir.", 0.7, 1.0)]
        cases = [(gap, [("The", 0.15), ("usual?", 0.35)])
                 for gap in (0.25, 0.15, 0.08, 0.05, 0.02, 0.0)]
        cases += [(gap, [("Usually", 0.25), ("now?", 0.25)]) for gap in (0.02, 0.0)]
        cases.append((0.0, [("Is", 0.15), ("the", 0.1), ("meat", 0.2), ("for", 0.15), ("sale?", 0.25)]))
        for gap, reply in cases:
            with self.subTest(gap=gap, reply=reply):
                next_start = 4.3 + gap
                first = [spoken("Good", 1.45, 1.65), spoken("morning,", 1.65, 1.9),
                         spoken("sir.", 1.9, next_start)]
                end = next_start
                for text, duration in reply:
                    first.append(spoken(text, end, end + duration))
                    end += duration
                spans = [(1.4, 3.1, "vendor"), (3.2, 4.3, "customer"), (next_start, max(end, next_start + 0.6), "old")]
                recognize = Mock(side_effect=[heard(*first), heard(*shout), heard(*greeting)])
                words = transcribe_words(recognize, self.silence(48), spans)
                self.assertEqual([(speaker, line) for _, _, speaker, line in turns(words, spans, duration=48)],
                                 [("vendor", "Rabbit, duck meat for sale."), ("customer", "Good morning, sir."),
                                  ("old", " ".join(text for text, _ in reply))])

    def test_market_retry_owns_the_reheard_span_edges(self):
        first = [spoken("I", 0, 0.1), spoken("bought", 0.1, 0.3), spoken("fresh", 0.3, 0.5),
                 spoken("meat.", 0.5, 0.8), spoken("Good", 1.45, 1.8), spoken("morning.", 1.9, 4.2)]
        cases = [
            (1.2, [spoken("Grab", 0.1, 0.3), spoken("fresh", 0.3, 0.6), spoken("meat!", 0.6, 0.9)],
             [spoken("Good", 0.15, 0.4), spoken("morning.", 0.4, 1)], "Good morning."),
            (1.4, [spoken("Grab", 0.15, 0.4), spoken("fresh", 0.4, 0.7), spoken("meat!", 0.7, 1)],
             [spoken("Good", 0.15, 0.4), spoken("morning,", 0.4, 0.9), spoken("sir.", 1.05, 1.2)],
             "Good morning, sir."),
        ]
        for start, shout, greeting, line in cases:
            with self.subTest(vendor_start=start):
                spans = [(0, 0.8, "old"), (start, 3.1, "vendor"), (3.2, 4.3, "customer")]
                recognize = Mock(side_effect=[heard(*first), heard(*shout), heard(*greeting)])
                words = transcribe_words(recognize, self.silence(5), spans)
                self.assertEqual([(speaker, text) for _, _, speaker, text in turns(words, spans, duration=5)],
                                 [("old", "I bought fresh meat."), ("vendor", "Grab fresh meat!"),
                                  ("customer", line)])

    def test_market_gap_recovers_the_missed_vendor_and_reassigns_the_greeting(self):
        spans = [(0, 0.24, "s1"), (0.16, 2.24, "s2"), (2.32, 3.28, "s1"), (3.76, 4.8, "s3")]
        first = [spoken("Good", 0.16, 0.48), spoken("morning,", 0.80, 1.04), spoken("sir.", 2.80, 3.20),
                 spoken("Is", 3.76, 3.84), spoken("the", 3.84, 4.00), spoken("meat", 4.00, 4.16),
                 spoken("for", 4.16, 4.32), spoken("sale?", 4.32, 4.32)]
        shout = [spoken("Lava", 0.06, 0.46), spoken("duck", 0.46, 0.86), spoken("meat", 0.86, 1.02),
                 spoken("for", 1.10, 1.26), spoken("sale.", 1.26, 2.14)]
        greeting = [spoken("Good", 2.22, 2.38), spoken("morning,", 2.38, 2.78), spoken("sir.", 2.78, 3.26)]

        def local(words, padded_start):
            return heard(*(spoken(word["text"], *(time - padded_start for time in word["timestamp"]))
                           for word in words))

        recognize = Mock(side_effect=[heard(*first), local(shout, 0.06), local(greeting, 2.22)])
        words = transcribe_words(recognize, self.silence(5), spans)
        self.assertEqual([(speaker, text) for _, _, speaker, text in turns(words, spans, duration=5)][:3],
                         [("s2", "Lava duck meat for sale."), ("s1", "Good morning, sir."),
                          ("s3", "Is the meat for sale?")])

    def test_gap_in_a_mostly_covered_span_triggers_retry(self):
        first = heard(spoken("Come", 0, 0.6), spoken("here.", 1.2, 1.8))
        retry = heard(spoken("Come", 0, 0.5), spoken("right", 0.6, 1.1), spoken("here.", 1.2, 1.8))
        recognize = Mock(side_effect=[first, retry])
        words = transcribe_words(recognize, self.silence(2), [(0, 1.8, "speaker-1")])
        self.assertEqual(self.texts(words), ["Come", "right", "here."])

    def test_uncovered_span_without_an_interword_gap_triggers_retry(self):
        recognize = Mock(side_effect=[heard(), heard(spoken("Hello!", 0.2, 0.5))])
        words = transcribe_words(recognize, self.silence(2), [(0.1, 0.8, "speaker-1")])
        self.assertEqual(self.texts(words), ["Hello!"])

    def test_retry_cannot_add_words_beyond_the_last_phrase(self):
        first = [spoken("Run!", 0, 2)]
        retry = [spoken("Run!", 0.1, 0.5), spoken("quickly", 2.1, 2.3)]
        recognize = Mock(side_effect=[heard(*first), heard(*retry)])
        self.assertEqual(transcribe_words(recognize, self.silence(4), [(0, 2.2, "speaker-1")]), first)

    def test_retry_that_rehears_part_of_next_line_is_rejected(self):
        spans = [(0, 2.45, "a"), (2.46, 4, "b")]
        first = [spoken("Go!", 0, 2.2), spoken("Fresh", 2.3, 2.4), spoken("meat.", 2.4, 2.6),
                 spoken("Coming", 2.8, 3), spoken("soon.", 3, 3.4)]
        retry = [spoken("Go!", 0.1, 0.3), spoken("Fresh", 0.8, 1), spoken("meat.", 1, 1.2),
                 spoken("Okay.", 1.3, 1.5)]
        recognize = Mock(side_effect=lambda samples: {
            4: heard(*first), 2.55: heard(*retry), 1.64: heard(),
        }[len(samples) / SAMPLE_RATE])
        self.assertEqual(self.texts(transcribe_words(recognize, self.silence(4), spans)), self.texts(first))
        self.assertIn(round(2.55 * SAMPLE_RATE), [len(call.args[0]) for call in recognize.call_args_list])

    def test_chant_with_bunched_word_times_is_kept(self):
        bunched = [spoken("No.", index // 5 * 2.0, index // 5 * 2.0 + (0.4 if index % 5 == 4 else 0.0))
                   for index in range(30)]
        self.assertIsNone(find_loop(bunched, SPEECH))

    def test_retry_outside_the_gap_between_its_neighbours_changes_nothing(self):
        first = [spoken("Run!", 0.0, 2.0), spoken("Now", 2.1, 2.4)]
        retry = [spoken("Run!", 0.1, 0.5), spoken("quickly", 2.2, 2.5)]
        recognize = Mock(side_effect=[heard(*first), heard(*retry)])
        self.assertEqual(transcribe_words(recognize, self.silence(4), [(0.0, 2.2, "speaker-1")]), first)

    def test_retry_that_loses_a_word_is_still_stretched_or_fails_changes_nothing(self):
        first = [spoken("Well,", 0.0, 0.4), spoken("Hector.", 0.4, 2.6)]
        for retry in (heard(spoken("Hector.", 0.2, 0.8)), heard(*first), ValueError("no match")):
            with self.subTest(retry=retry):
                recognize = Mock(side_effect=[heard(*first), retry])
                self.assertEqual(transcribe_words(recognize, self.silence(3), [(0.0, 2.6, "speaker-1")]), first)

    def test_normal_words_are_not_heard_again(self):
        recognize = Mock(return_value=heard(spoken("Hi.", 0.2, 1.0)))
        transcribe_words(recognize, self.silence(2), [(0.1, 1.1, "speaker-1")])
        recognize.assert_called_once()

    def test_silence_returns_no_words(self):
        self.assertEqual(transcribe_words(Mock(return_value=heard()), self.silence(2), []), [])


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
    def test_cleanup_joins_sintel_fragment_even_with_frame_recovered_speaker(self):
        from app.one_click import auto_clean, clean_and_approve
        from app.review import make_review
        from app.sortformer import FRAME_SECONDS, load_timeline

        duration = 47
        for recover_fragment in (True, False):
            with self.subTest(recover_fragment=recover_fragment):
                segments = [{"start": 40, "end": 42.1, "speaker": 0},
                            {"start": 44.1 if recover_fragment else 44.5, "end": 46.2,
                             "speaker": 0}]
                if not recover_fragment:
                    segments.insert(1, {"start": 43.2, "end": 43.5, "speaker": 0})
                start, end = (43.2, 43.5) if recover_fragment else (44.2, 44.45)
                scores = [
                    value
                    for frame in range(runtime_frames(duration))
                    for value in ([0.6, 0, 0, 0] if start <= frame * FRAME_SECONDS < end else [0] * 4)
                ]
                speakers, spans, overlaps, speaker_scores = load_timeline({
                    "segments": segments, "frameScores": scores,
                }, duration)
                words = [word(text, start, end) for text, start, end in (
                    ("Sintel.", 41, 42), ("A", 43.2, 43.5), ("dangerous", 44.2, 44.45),
                    ("quest", 44.5, 44.8), ("for", 44.8, 45), ("a", 45, 45.1),
                    ("lone", 45.1, 45.5), ("hunter.", 45.5, 45.95),
                )]

                draft = make_draft(words, speakers, spans, overlaps, duration, recover_speaker=speaker_scores.recover)
                expected_draft = [("Sintel.", False), ("A", recover_fragment),
                                  ("dangerous quest for a lone hunter.", not recover_fragment)]
                self.assertEqual([(t["text"], t["speakerSuggested"]) for t in draft["turns"]],
                                 expected_draft)
                review = make_review("a" * 64, draft)

                self.assertTrue(clean_and_approve(review))

                self.assertTrue(review["approved"])
                self.assertEqual([(t["start"], t["text"], t["speakerId"]) for t in review["turns"]],
                                 [(41, "Sintel.", "speaker-1"),
                                  (43.2, "A dangerous quest for a lone hunter.", "speaker-1")])
                self.assertEqual([(t["text"], t["speakerSuggested"])
                                  for t in review["originalDraft"]["turns"]], expected_draft)
                self.assertEqual(auto_clean(review), 0)

    def test_strength_of_score_can_fill_gap_but_never_replace_existing_label(self):
        from app.sortformer import load_timeline

        scores = [[0.01, 0.01, 0.01, 0.01] for _ in range(runtime_frames(4))]
        scores[30:32] = [[0.30, 0.09, 0, 0]] * 2
        scores[36:38] = [[0.30, 0.25, 0, 0]] * 2
        scores[41:43] = [[0.60, 0.01, 0, 0]] * 2
        speakers, spans, overlaps, speaker_scores = load_timeline({
            "segments": [{"start": 0, "end": 2.1, "speaker": 0},
                         {"start": 3.2, "end": 4, "speaker": 1}],
            "frameScores": [value for frame in scores for value in frame],
        }, 4)
        words = [word("Sure.", 2.4, 2.55), word("What?", 2.88, 3.04), word("Now.", 3.28, 3.44)]

        draft = make_draft(words, speakers, spans, overlaps, 4, recover_speaker=speaker_scores.recover)

        self.assertEqual([(t["speakerId"], t["speakerSuggested"]) for t in draft["turns"]],
                         [("speaker-1", True), (None, False), ("speaker-2", False)])

    def test_uncovered_word_does_not_inherit_neighbour_without_frame_evidence(self):
        from app.sortformer import load_timeline

        speakers, spans, overlaps, speaker_scores = load_timeline({
            "segments": [{"start": 0, "end": 0.8, "speaker": 0}],
            "frameScores": [0.01] * (4 * runtime_frames(4)),
        }, 4)
        words = [word("I", 0.65, 0.8), word("agree", 0.81, 1.0)]

        draft = make_draft(words, speakers, spans, overlaps, 4, recover_speaker=speaker_scores.recover)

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
        # Recognition can time the first word of a line from the end of the previous speech.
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
        # The raw word gap is 0.1 s, but the diarized speech is 5.4 s apart.
        words = [word("Look.", 4.0, 5.5), word("There!", 5.6, 10.2)]
        result = turns(words, [(4.0, 4.6, "speaker-1"), (10.0, 10.2, "speaker-1")])
        self.assertEqual([(text, start) for start, _, _, text in result], [("Look.", 4.0), ("There!", 9.8)])


class SplitSentenceTest(unittest.TestCase):
    """A sentence that runs on with no pause belongs to one speaker (#123)."""

    PEPPER = [("I", 10.0, 10.15), ("would", 10.15, 10.35), ("like", 10.35, 10.55), ("eight", 10.55, 10.75),
              ("pumpkin", 10.8, 11.2), ("stars,", 11.2, 11.6), ("please.", 11.6, 12.1)]

    def draft(self, pieces, gap=0.05):
        """Speaker-2 says the first piece and speaker-1 the second, `gap` seconds later."""
        first, second = pieces
        words, spans, clock = [], [], 10.0
        for speaker, piece in (("speaker-2", first), ("speaker-1", second)):
            start = clock
            for text, seconds in piece:
                words.append(word(text, clock, clock + seconds))
                clock += seconds
            spans.append((start, clock, speaker))
            clock += gap
        return turns(words, spans)

    def test_sentence_split_across_speakers_goes_to_the_speaker_heard_most(self):
        cases = [
            # The Pepper & Carrot customer: the longer second half wins the whole sentence.
            ([("I", 0.15), ("would", 0.2), ("like", 0.2), ("eight", 0.2)],
             [("pumpkin", 0.4), ("stars,", 0.4), ("please.", 0.5)], "speaker-1", 12.1),
            ([("I", 0.15), ("would", 0.2), ("like", 0.2), ("eight", 0.2), ("pumpkin", 0.4), ("stars,", 0.4)],
             [("please.", 0.3)], "speaker-2", 11.9),
        ]
        for first, second, owner, end in cases:
            with self.subTest(owner=owner):
                result = self.draft((first, second))
                self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                                 [(owner, "I would like eight pumpkin stars, please.")])
                self.assertEqual((result[0][0], round(result[0][1], 2)), (10.0, end))

    def test_joined_sentence_keeps_the_overlap_note_and_is_marked_suggested(self):
        draft = make_draft([word(text, start, end) for text, start, end in self.PEPPER], SPEAKERS,
                           [(10.0, 10.75, "speaker-2"), (10.8, 12.1, "speaker-1")], [(10.2, 10.3)], 60)
        self.assertEqual([(t["speakerId"], t["overlap"], t["speakerSuggested"]) for t in draft["turns"]],
                         [("speaker-1", True, True)])

    def test_only_the_split_sentence_changes_speaker(self):
        words = [word("Hello.", 9.0, 9.6)] + [word(text, start, end) for text, start, end in self.PEPPER]
        spans = [(9.0, 10.75, "speaker-2"), (10.8, 12.1, "speaker-1")]
        self.assertEqual([(speaker, text) for _, _, speaker, text in turns(words, spans)],
                         [("speaker-2", "Hello."), ("speaker-1", "I would like eight pumpkin stars, please.")])

    def test_cut_off_interruption_stays_split(self):
        for cut in ("would—", "would-", "would…", "would..."):
            with self.subTest(cut=cut):
                result = self.draft(([("I", 0.2), (cut, 0.3)], [("no,", 0.3), ("listen", 0.4), ("to", 0.2),
                                                                 ("me.", 0.4)]))
                self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                                 [("speaker-2", f"I {cut}"), ("speaker-1", "no, listen to me.")])

    def test_reply_that_starts_its_own_sentence_stays_split(self):
        result = self.draft(([("I", 0.2), ("would", 0.3)], [("No!", 0.4), ("Stop", 0.3), ("that.", 0.4)]))
        self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                         [("speaker-2", "I would"), ("speaker-1", "No! Stop that.")])

    def test_piece_ending_a_sentence_stays_split(self):
        result = self.draft(([("I", 0.2), ("want", 0.2), ("eight.", 0.4)],
                             [("pumpkin", 0.4), ("stars,", 0.4), ("please.", 0.5)]))
        self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                         [("speaker-2", "I want eight."), ("speaker-1", "pumpkin stars, please.")])

    def test_pause_between_pieces_keeps_them_split(self):
        first = [("I", 0.25), ("would", 0.25), ("like", 0.25), ("eight", 0.25)]
        second = [("pumpkin", 0.5), ("stars,", 0.25), ("please.", 0.5)]
        for gap in (0.5, 0.75):
            with self.subTest(gap=gap):
                result = self.draft((first, second), gap=gap)
                self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                                 [("speaker-2", "I would like eight"), ("speaker-1", "pumpkin stars, please.")])

    def test_two_complete_sentences_from_two_speakers_stay_split(self):
        first = [(text, 0.3) for text in "I went to the market this morning.".split()]
        second = [(text, 0.3) for text in "We should cook dinner together tonight.".split()]
        result = self.draft((first, second))
        self.assertEqual([(speaker, text) for _, _, speaker, text in result],
                         [("speaker-2", "I went to the market this morning."),
                          ("speaker-1", "We should cook dinner together tonight.")])

    def test_run_on_longer_than_one_turn_keeps_its_speakers(self):
        # Without punctuation for longer than a turn may last, the transcript is no evidence of one sentence.
        first = [(text, 0.5) for text in "so we walked down to the market and then".split()]
        second = [(text, 0.5) for text in "we bought some bread and cheese for".split()]
        result = self.draft((first, second))
        self.assertEqual([speaker for _, _, speaker, _ in result], ["speaker-2", "speaker-1"])


if __name__ == "__main__":
    unittest.main()


class OverlapNoteTest(unittest.TestCase):
    def test_overlap_flag_does_not_split_one_speakers_sentence(self):
        words = [word("Oh,", 42.5, 42.8), word("whatever", 42.86, 43.2), word("Tom!", 43.2, 43.6)]
        draft = make_draft(words, SPEAKERS, [(42.0, 44.0, "speaker-1")], [(42.4, 42.9)], 60)
        self.assertEqual([(t["text"], t["overlap"]) for t in draft["turns"]], [("Oh, whatever Tom!", True)])
