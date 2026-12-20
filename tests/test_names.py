import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.dialect.adapt import adapt_with_fallback
from app.dialect.names import (choose_names, english_text_hash, required_names, says_name, valid_names,
                               with_arabic_names, with_overrides)
from app.dub_jobs import LocalStages
from app.review import ReviewError, apply_edit


def review(*texts):
    turns = [{"id": f"turn-{i}", "speakerId": "speaker-1", "start": float(i), "end": i + 0.9,
              "overlap": False, "text": text} for i, text in enumerate(texts, 1)]
    return {"version": 1, "sourceId": "a" * 64, "revision": 2, "approved": True, "turns": turns,
            "speakers": [{"id": "speaker-1", "name": "Speaker 1"}]}


class NameChoiceTests(unittest.TestCase):
    def test_only_capitalized_names_really_spoken_are_kept(self):
        source = review("I've come a long way for you, Frank.", "Thank you, sir. How's it looking Barley?")
        found = valid_names([
            {"name": "Frank", "gender": "male"}, {"name": "Barley", "gender": "unknown"},
            {"name": "Sir", "gender": "male"}, {"name": "Paris", "gender": "male"},
            {"name": "frank", "gender": "male"}, {"name": "Frank", "gender": "male"}, "junk",
        ], source)
        self.assertEqual(found, [{"name": "Frank", "gender": "male"}, {"name": "Barley", "gender": "male"}])

    def test_each_name_gets_an_arabic_name_with_the_same_first_sound_and_gender(self):
        names = choose_names([{"name": "Frank", "gender": "male"}, {"name": "Victor", "gender": "male"},
                              {"name": "Barley", "gender": "male"}, {"name": "Tom", "gender": "male"},
                              {"name": "Sarah", "gender": "female"}, {"name": "Fred", "gender": "male"}])
        self.assertEqual(names, {"Frank": "فارس", "Victor": "فيصل", "Barley": "بلال", "Tom": "طارق",
                                 "Sarah": "سارة", "Fred": "فادي"})

    def test_a_reviewer_choice_wins_and_is_not_given_to_anyone_else(self):
        names = choose_names([{"name": "Frank", "gender": "male"}, {"name": "Fred", "gender": "male"}],
                             {"Fred": "فارس"})
        self.assertEqual(names, {"Frank": "فادي", "Fred": "فارس"})

    def test_names_are_written_into_whole_words_only_and_listed_per_line(self):
        source = review("Frank's friend Franklin met Frank.", "No names here.")
        named = with_arabic_names(source, {"Frank": "فارس"})
        self.assertEqual(named["turns"][0]["text"], "فارس's friend Franklin met فارس.")
        self.assertEqual(source["turns"][0]["text"], "Frank's friend Franklin met Frank.", "input untouched")
        self.assertEqual(required_names(source, {"Frank": "فارس"}), {"turn-1": ["فارس"]})


    def test_the_first_sound_not_the_first_letter_picks_the_name(self):
        names = choose_names([{"name": "Chloe", "gender": "female"}, {"name": "George", "gender": "male"},
                              {"name": "Celia", "gender": "female"}, {"name": "Charlotte", "gender": "female"},
                              {"name": "Thomas", "gender": "male"}])
        self.assertEqual(names, {"Chloe": "كوثر", "George": "جمال", "Celia": "سارة", "Charlotte": "شهد",
                                 "Thomas": "طارق"})

    def test_a_name_that_is_also_a_word_is_left_alone_at_a_sentence_start(self):
        source = review("Will it rain?", "Thanks, Will. Will, come here.")
        named = with_arabic_names(source, {"Will": "وليد"})
        self.assertEqual([t["text"] for t in named["turns"]], ["Will it rain?", "Thanks, وليد. وليد, come here."])
        self.assertEqual(required_names(source, {"Will": "وليد"}), {"turn-2": ["وليد"]})

    def test_a_sentence_start_name_followed_by_a_verb_is_still_a_name(self):
        source = review("Will is my friend.", "Will you come?", "Will I go?", "Rose took the key.",
                        "Rose to the occasion.", "Will someone answer?", "Will is coming?", "Rose took the key?")
        named = with_arabic_names(source, {"Will": "وليد", "Rose": "ريم"})
        self.assertEqual([t["text"] for t in named["turns"]],
                         ["وليد is my friend.", "Will you come?", "Will I go?", "ريم took the key.",
                          "Rose to the occasion.", "Will someone answer?", "وليد is coming?", "ريم took the key?"])

    def test_a_used_up_sound_falls_back_to_the_same_letter_before_any_name(self):
        found = [{"name": n, "gender": "male"} for n in ("Victor", "Vince", "Vic")]
        names = choose_names(found)
        self.assertEqual(list(names.values())[:2], ["فيصل", "فراس"])
        self.assertTrue(names["Vic"].startswith("ف"), names["Vic"])

    def test_only_the_name_as_a_whole_word_counts(self):
        self.assertTrue(says_name("وين فارس؟", "فارس"))
        self.assertTrue(says_name("قلت لفارس", "فارس"))
        self.assertFalse(says_name("الفارسي هنا", "فارس"))
        self.assertFalse(says_name("أسامي كثيرة", "سامي"))
        self.assertFalse(says_name("الفارسِي هنا", "فارس"), "a short vowel does not end the word")
        self.assertTrue(says_name("يا فارِس", "فارس"))

    def test_names_are_inserted_literally(self):
        source = review("Hi Frank.")
        self.assertEqual(with_arabic_names(source, {"Frank": "فارس\\1"})["turns"][0]["text"], "Hi فارس\\1.")


class NameVariantTests(unittest.TestCase):
    def test_old_cache_localizes_both_spellings_in_every_line(self):
        source = review("It's always a pleasure to serve you, Miss Safran. Saffron.",
                        "Safran is here with Pepper.", "Thank you, Saffron.", "No names here.")
        old_cache = '[{"name": "Safran", "gender": "female"}, {"name": "Pepper", "gender": "female"}]'
        with tempfile.TemporaryDirectory() as tmp:
            stages = LocalStages(Path("x"), "omnivoice", Path("x"), None, names_dir=Path(tmp))
            cache = Path(tmp) / f"{source['sourceId']}-{english_text_hash(source)}.json"
            cache.write_text(old_cache)
            with mock.patch("app.dub_jobs.ask_model_for_names", side_effect=AssertionError("cache was not used")):
                names = stages.names(source)
            self.assertEqual(stages.known_names(source), names)
            self.assertEqual(cache.read_text(), old_cache)

        arabic, pepper = names["Safran"], names["Pepper"]
        self.assertEqual(names.get("Saffron"), arabic)
        named = with_arabic_names(source, names)
        self.assertEqual([turn["text"] for turn in named["turns"]],
                         [f"It's always a pleasure to serve you, Miss {arabic}. {arabic}.",
                          f"{arabic} is here with {pepper}.", f"Thank you, {arabic}.", "No names here."])
        self.assertEqual(required_names(source, names),
                         {"turn-1": [arabic], "turn-2": [arabic, pepper], "turn-3": [arabic]})

    def test_nearby_spellings_do_not_fold_distinct_people(self):
        for name, variant, other, gender in (("Mark", "Marrk", "Mike", "male"),
                                             ("Tom", "Tomm", "Tim", "male"),
                                             ("Celia", "Ceelia", "Sally", "female")):
            with self.subTest(name=name, other=other):
                source = review(f"{name} met {other}.", f"See you, {variant}.")
                found = [{"name": name, "gender": gender}]
                names = choose_names(with_overrides(found, None, source))
                self.assertEqual(names.get(variant), names[name])
                self.assertNotIn(other, names)
                found.append({"name": other, "gender": gender})
                names = choose_names(with_overrides(found, None, source))
                self.assertNotEqual(names[name], names[other])

    def test_only_capitalized_name_uses_with_the_same_first_sound_are_variants(self):
        source = review("Barley ordered barley. Thanks, Barrley. Hi, Carley.",
                        "Thanks, Docter. See you, Docterr, Doctor.",
                        "Thanks, Willl", "Will it rain?")
        found = [{"name": name, "gender": "male"} for name in ("Barley", "Docter", "Willl")]
        names = choose_names(with_overrides(found, None, source))
        self.assertEqual(names.get("Barrley"), names["Barley"])
        self.assertEqual(names.get("Docterr"), names["Docter"])
        self.assertNotIn("barley", names)
        self.assertNotIn("Carley", names)
        self.assertNotIn("Doctor", names)
        self.assertNotIn("Will", names)
        self.assertEqual(with_arabic_names(source, names)["turns"][0]["text"],
                         f"{names['Barley']} ordered barley. Thanks, {names['Barley']}. Hi, Carley.")

    def test_ambiguous_spelling_is_left_alone(self):
        source = review("Adrian and Adrien are here. Say hi to Adriaan.")
        found = [{"name": name, "gender": "male"} for name in ("Adrian", "Adrien")]
        names = choose_names(with_overrides(found, None, source))
        self.assertNotIn("Adriaan", names)
        # A candidate close to only one anchor is still eligible after removing a competing anchor.
        names = choose_names(with_overrides(found[:1], None, source))
        self.assertEqual(names.get("Adriaan"), names["Adrian"])

    def test_reviewer_values_win_for_a_found_name_and_an_explicit_spelling(self):
        source = review("Hi, Isabelle. Hello, Isabell. Bye, Isabbeelle.")
        found = [{"name": "Isabelle", "gender": "female"}]
        overrides = {"Isabelle": "ليلى", "Isabbeelle": "مريم"}
        names = choose_names(with_overrides(found, overrides, source), overrides)
        self.assertEqual(names, {"Isabelle": "ليلى", "Isabell": "ليلى", "Isabbeelle": "مريم"})


class NameTranslationTests(unittest.TestCase):
    def test_a_line_that_drops_the_name_goes_to_the_next_model(self):
        source = review("You are so much more, Frank.", "Look at you.")
        named = with_arabic_names(source, {"Frank": "فارس"})

        def first(dialect, context, targets):
            return {"turn-1": {"text": "أنت أكثر بكثير يا بيرة", "uncertain": False},
                    "turn-2": {"text": "شوف نفسك", "uncertain": False}}

        def second(dialect, context, targets):
            self.assertEqual(targets, ["turn-1"])
            self.assertIn("فارس", json.dumps(context, ensure_ascii=False))
            return {"turn-1": {"text": "أنت أكثر بكثير يا فارس", "uncertain": False}}

        manifest = adapt_with_fallback(named, "saudi", [("one", first), ("two", second)],
                                       required=required_names(source, {"Frank": "فارس"}))
        self.assertEqual([line["text"] for line in manifest["lines"]], ["أنت أكثر بكثير يا فارس", "شوف نفسك"])

    def test_a_name_every_model_drops_is_flagged_for_review(self):
        source = review("You are so much more, Frank.")
        drop = lambda dialect, context, targets: {"turn-1": {"text": "أنت أكثر بكثير يا بيرة", "uncertain": False}}
        manifest = adapt_with_fallback(with_arabic_names(source, {"Frank": "فارس"}), "saudi",
                                       [("one", drop), ("two", drop)],
                                       required=required_names(source, {"Frank": "فارس"}))
        self.assertIn("missing_name", manifest["lines"][0]["issues"])

    def test_a_longer_word_containing_the_name_does_not_count(self):
        source = review("You are so much more, Frank.")
        near = lambda dialect, context, targets: {"turn-1": {"text": "أنت الفارسي", "uncertain": False}}
        manifest = adapt_with_fallback(with_arabic_names(source, {"Frank": "فارس"}), "saudi", [("one", near)],
                                       required=required_names(source, {"Frank": "فارس"}))
        self.assertIn("missing_name", manifest["lines"][0]["issues"])

    def test_a_failed_lookup_gives_every_dialect_the_same_answer_this_session(self):
        source = review("Hi Frank.", "Bye.")
        stages = LocalStages(Path("x"), "omnivoice", Path("x"), None)
        outcomes = [ValueError("Ollama is down"), [{"name": "Frank", "gender": "male"}]]

        def ask(*args):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with mock.patch("app.dub_jobs.ask_model_for_names", side_effect=ask), \
                mock.patch("app.dub_jobs._NAMES_UNAVAILABLE", set()):
            self.assertEqual(stages.names(source), {})
            self.assertEqual(stages.names(source), {}, "the next dialect matches the first")

    def test_names_are_found_once_per_transcript_and_reused_by_every_dialect(self):
        source = review("My name is Victor.", "Hi Frank.")
        answers = [[{"name": "Victor", "gender": "male"}, {"name": "Frank", "gender": "male"}]]
        with tempfile.TemporaryDirectory() as tmp:
            stages = LocalStages(Path("x"), "omnivoice", Path("x"), None, names_dir=Path(tmp) / "names")
            self.assertEqual(stages.known_names(source), {})
            with mock.patch("app.dub_jobs.ask_model_for_names", side_effect=lambda *a: answers.pop()) as ask:
                first = stages.names(source)
                second = stages.names(source)
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(first, second)
            self.assertEqual(first, {"Victor": "فيصل", "Frank": "فارس"})
            self.assertEqual(stages.known_names(dict(source, names={"Frank": "فهد"})),
                             {"Victor": "فيصل", "Frank": "فهد"})

    def test_saved_names_still_apply_when_the_lookup_fails(self):
        stages = LocalStages(Path("x"), "omnivoice", Path("x"), None)
        source = dict(review("Hi Frank.", "Bye Tom."), names={"Frank": "فهد", "Ghost": "سامي"})
        with mock.patch("app.dub_jobs.ask_model_for_names", side_effect=ValueError("Ollama is down")), \
                mock.patch("app.dub_jobs._NAMES_UNAVAILABLE", set()):
            self.assertEqual(stages.names(source), {"Frank": "فهد"})
        self.assertEqual(stages.known_names(source), {"Frank": "فهد"})

    def test_a_model_failure_dubs_without_names_instead_of_failing(self):
        stages = LocalStages(Path("x"), "omnivoice", Path("x"), None)
        with mock.patch("app.dub_jobs.ask_model_for_names", side_effect=ValueError("Ollama is down")), \
                mock.patch("app.dub_jobs._NAMES_UNAVAILABLE", set()):
            self.assertEqual(stages.names(review("Hi Frank.")), {})


class NameEditTests(unittest.TestCase):
    def test_saving_names_is_a_review_edit_that_needs_approval_again(self):
        source = review("Hi Frank.")
        apply_edit(source, {"names": {"Frank": " فهد "}})
        self.assertEqual(source["names"], {"Frank": "فهد"})
        self.assertEqual((source["revision"], source["approved"]), (3, False))
        for bad in ({"Frank": "Fahd"}, {"frank": "فهد"}, {"Frank": ""}, ["Frank"], {"Frank": "فهد\\1"}):
            with self.assertRaises(ReviewError):
                apply_edit(source, {"names": bad})


if __name__ == "__main__":
    unittest.main()
