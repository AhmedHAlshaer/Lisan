import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmark_take_gate import screen_benchmark, verify_mix

from take_selection import StopReason, generation_stop, review_take


class TakeSelectionTests(TestCase):
    def test_forced_stop_and_limit_cannot_pass_with_a_perfect_transcript(self):
        text = "بدنا نخيّم هون."
        for stop in (StopReason.TOKEN_LIMIT, StopReason.REPETITION_GUARD,
                     StopReason.TAIL_GUARD, StopReason.UNKNOWN):
            with self.subTest(stop=stop):
                self.assertFalse(review_take(text, text, stop).eligible)

    def test_complete_dialect_line_can_pass_with_different_spelling(self):
        result = review_take("أهلاً يا حَلَزون!", "اهلا يا حلزون", StopReason.COMPLETE)
        self.assertTrue(result.eligible)

    def test_missing_ending_and_duplicate_phrase_fail(self):
        text = "عنجد شو حلوين!"
        self.assertIn("ending_unconfirmed", review_take(
            text, "عنجد شو", StopReason.COMPLETE).issues)
        self.assertIn("unexpected_repeat", review_take(
            text, "عنجد شو حلوين عنجد شو حلوين", StopReason.COMPLETE).issues)

    def test_missing_middle_word_fails_even_with_high_similarity(self):
        result = review_take("اليوم بدنا نروح سوا عالسوق",
                             "اليوم بدنا نروح عالسوق", StopReason.COMPLETE)
        self.assertIn("missing_words", result.issues)

    def test_repeated_vocative_with_joined_words_is_rejected(self):
        result = review_take("أهلاً يا حلزون، يا حلاوتك يا كورنو أسبيرسوم الصغير",
                             "أهلنيا حلزون يا حلزون يا حلوتك يا كرنو أسبرسم الصغير",
                             StopReason.COMPLETE)
        self.assertIn("unexpected_repeat", result.issues)

    def test_scripted_repeat_does_not_trigger_repetition_gate(self):
        text = "هلا هلا يا شاطر"
        self.assertTrue(review_take(text, text, StopReason.COMPLETE).eligible)

    def test_unscripted_vocalization_fails_even_when_all_dialogue_is_present(self):
        result = review_take("أهلاً يا فندم", "آآه أهلاً يا فندم", StopReason.COMPLETE)
        self.assertIn("unexpected_filler", result.issues)

    def test_scripted_reaction_is_allowed_but_extra_reaction_fails(self):
        script = "آه، افتكرت اسمها."
        self.assertTrue(review_take(script, "آه افتكرت اسمها", StopReason.COMPLETE).eligible)
        result = review_take(script, "آه آه افتكرت اسمها", StopReason.COMPLETE)
        self.assertIn("unexpected_filler", result.issues)

    def test_unscripted_hum_fails_in_short_and_held_spellings(self):
        script = "بدنا نخيم هون"
        for heard in ("hm بدنا نخيم هون", "hmm بدنا نخيم هون",
                      "hmmmm بدنا نخيم هون", "همم بدنا نخيم هون"):
            with self.subTest(heard=heard):
                self.assertIn("unexpected_filler",
                              review_take(script, heard, StopReason.COMPLETE).issues)

    def test_held_scripted_reaction_matches_its_plain_spelling(self):
        self.assertTrue(review_take("آه؟", "آه", StopReason.COMPLETE).eligible)
        self.assertTrue(review_take("آه؟", "آهههه", StopReason.COMPLETE).eligible)

    def test_cut_off_reaction_still_reports_an_unconfirmed_ending(self):
        self.assertIn("ending_unconfirmed",
                      review_take("آه؟", "آ", StopReason.COMPLETE).issues)

    def test_scripted_held_reaction_is_kept_and_an_unscripted_one_fails(self):
        self.assertTrue(review_take("Ahhh!", "Ahhh!", StopReason.COMPLETE).eligible)
        self.assertIn("unexpected_filler",
                      review_take("خلاص", "Ahhh خلاص", StopReason.COMPLETE).issues)

    def test_ordinary_arabic_words_are_not_fillers(self):
        self.assertNotIn("unexpected_filler",
                         review_take("هو أخوه", "هم أخوه", StopReason.COMPLETE).issues)

    def test_held_oh_without_heh_is_a_filler_but_the_conjunction_is_not(self):
        self.assertIn("unexpected_filler", review_take(
            "بدنا نخيم هون", "أووو بدنا نخيم هون", StopReason.COMPLETE).issues)
        self.assertTrue(review_take(
            "بدنا نخيم أو نرجع", "بدنا نخيم او نرجع", StopReason.COMPLETE).eligible)
        self.assertNotIn("unexpected_filler", review_take(
            "بدنا نخيم ونرجع", "بدنا نخيم أو نرجع", StopReason.COMPLETE).issues)

    def test_scripted_hum_matches_with_or_without_heh(self):
        result = review_take("همم؟", "ممم", StopReason.COMPLETE)
        self.assertTrue(result.eligible, result.issues)
        self.assertEqual(result.similarity, 1.0)

    def test_unrelated_final_word_cannot_confirm_a_scripted_reaction(self):
        for heard in ("ياه", "آه ياه"):
            with self.subTest(heard=heard):
                self.assertIn("ending_unconfirmed", review_take(
                    "آهههه؟", heard, StopReason.COMPLETE).issues)

    def test_explicit_end_on_last_token_counts_as_complete(self):
        self.assertEqual(generation_stop(token_count=100, token_limit=100, eos=True),
                         StopReason.COMPLETE)
        self.assertEqual(generation_stop(token_count=100, token_limit=100, eos=False),
                         StopReason.TOKEN_LIMIT)
        self.assertEqual(generation_stop(token_count=60, token_limit=100, eos=True,
                                         guard=StopReason.REPETITION_GUARD),
                         StopReason.REPETITION_GUARD)


class BenchmarkTakeGateTests(TestCase):
    def test_completed_retry_beats_a_capped_take_with_the_same_words(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            text = "بدنا نخيّم هون."
            (root / "scenes.json").write_text(json.dumps([
                {"id": "camp", "turns": [dict.fromkeys(("ps", "eg", "sa"), text)]},
            ]))
            name = "camp-0-ps"
            (root / "speech-check.json").write_text(json.dumps({
                f"{folder}/{name}.wav": {"heard": text} for folder in ("raw", "verified-1")
            }))
            (root / "raw").mkdir()
            (root / "raw" / f"{name}.wav").touch()
            (root / "generate.log").write_text(f"Sampling: 100% 90/90\n{name} 3.60\n")
            before = screen_benchmark(root)[name]
            self.assertEqual(before["approved"], [])
            self.assertTrue(before["retry"])
            (root / "verified-1").mkdir()
            (root / "verified-1" / f"{name}.wav").touch()
            (root / "verified-1" / f"{name}.stop.json").write_text('{"stop": "complete"}')
            after = screen_benchmark(root)[name]
            self.assertEqual(after["approved"], ["verified-1"])
            self.assertFalse(after["retry"])
            report = {name: after}
            qc = [{"scene": "camp", "turn": 1, "language": "ps", "take": "raw"}]
            (root / "qc.json").write_text(json.dumps(qc))
            self.assertEqual(verify_mix(root, report), [name])
            qc[0].update(take="verified-1", screened=True)
            (root / "qc.json").write_text(json.dumps(qc))
            self.assertEqual(verify_mix(root, report), [])
