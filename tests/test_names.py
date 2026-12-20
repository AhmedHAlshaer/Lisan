import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.dialect.adapt import adapt_with_fallback
from app.dialect.names import (ask_model_for_names, choose_names, english_text_hash, required_names, says_name,
                               valid_names, with_arabic_names)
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
        self.assertEqual(found, [{"name": "Frank", "gender": "male", "spellings": []},
                                 {"name": "Barley", "gender": "male", "spellings": []}])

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


def person(name, gender="male", *spellings):
    """One row of the name model's answer: a person and every spelling of their name it heard."""
    return {"name": name, "gender": gender, "spellings": [name, *spellings]}


def names_from_model(source, answer, overrides=None):
    """Run the real lookup, validation and cache on a fake model answer; return (names, shown names)."""
    source = dict(source, names=overrides) if overrides else source
    with tempfile.TemporaryDirectory() as tmp:
        stages = LocalStages(Path("x"), "omnivoice", Path("x"), None, names_dir=Path(tmp))
        with mock.patch("app.dub_jobs.ask_model_for_names", return_value=answer):
            return stages.names(source), stages.known_names(source)


def texts(source, names):
    return [turn["text"] for turn in with_arabic_names(source, names)["turns"]]


class NameSpellingTests(unittest.TestCase):
    def test_ordinary_sentence_start_words_are_not_names(self):
        source = review("Hi Frank, Tim and Carrot.", "Frankly, I disagree.", "Time to go.", "Carrots are great.",
                        "Victory is ours!", "Hurry up, Harry.")
        names, _ = names_from_model(source, [person("Frank"), person("Tim"), person("Carrot"),
                                             person("Harry")])
        self.assertEqual(set(names), {"Frank", "Tim", "Carrot", "Harry"})
        self.assertEqual(texts(source, names)[1:],
                         ["Frankly, I disagree.", "Time to go.", "Carrots are great.", "Victory is ours!",
                          f"Hurry up, {names['Harry']}."])
        self.assertEqual(set(required_names(source, names)), {"turn-1", "turn-6"})

    def test_a_form_of_address_the_model_puts_in_a_name_or_spelling_is_stripped(self):
        source = review("It's always a pleasure to serve you, Miss Safran. Saffron.", "Thank you, sir.",
                        "Hi Pepper.")
        # The real qwen3.5:4b answer for Pepper & Carrot at 81a607c (PR #126 Mac check).
        answer = [{"name": "Sir", "gender": "male", "spellings": ["sir"]},
                  {"name": "Miss Safran", "gender": "female", "spellings": ["Miss Safran", "Saffron"]},
                  {"name": "Pepper", "gender": "female", "spellings": ["Pepper"]}]
        names, shown = names_from_model(source, answer)
        arabic = names["Safran"]
        self.assertEqual(names, {"Safran": arabic, "Saffron": arabic, "Pepper": names["Pepper"]})
        self.assertEqual(set(shown), {"Safran", "Pepper"})
        self.assertEqual(texts(source, names)[0], f"It's always a pleasure to serve you, Miss {arabic}. {arabic}.")
        self.assertEqual(valid_names([person("Tom", "male", "Mr. Tom", "Mister", "Dr Tommy")],
                                     review("Tommy? Tom.")),
                         [{"name": "Tom", "gender": "male", "spellings": ["Tommy"]}])

    def test_what_the_spelling_checks_guard_and_what_they_trust_the_model_for(self):
        source = review("Hi Frank.", "Frankly, I disagree.", "Hank? Mister Frank, frankly.")
        names, _ = names_from_model(source, [person("Frank", "male", "Fred", "frankly", "Mister", "Hank",
                                                    "Frankly")])
        # Guarded: a spelling never said (Fred), not capitalized (frankly), a form of address (Mister),
        # or starting with another sound (Hank) is dropped.
        for dropped in ("Fred", "frankly", "Mister", "Hank"):
            self.assertNotIn(dropped, names)
        # Not guarded: a capitalized word with the same first sound that the model wrongly calls a
        # spelling of the name is kept. Grouping spellings is the model's job; it is asked never to.
        self.assertEqual(names.get("Frankly"), names["Frank"])

    def test_a_spelling_the_model_groups_gets_one_arabic_name_everywhere(self):
        source = review("It's always a pleasure to serve you, Miss Safran. Saffron.",
                        "Safran is here with Pepper.", "Thank you, Saffron.", "No names here.")
        names, shown = names_from_model(source, [person("Safran", "female", "Saffron"),
                                                 person("Pepper", "female")])
        arabic, pepper = names["Safran"], names["Pepper"]
        self.assertEqual(names, {"Safran": arabic, "Saffron": arabic, "Pepper": pepper})
        self.assertNotEqual(arabic, pepper)
        self.assertEqual(shown, {"Safran": arabic, "Pepper": pepper}, "one name to edit per person")
        self.assertEqual(texts(source, names),
                         [f"It's always a pleasure to serve you, Miss {arabic}. {arabic}.",
                          f"{arabic} is here with {pepper}.", f"Thank you, {arabic}.", "No names here."])
        self.assertEqual(required_names(source, names),
                         {"turn-1": [arabic], "turn-2": [arabic, pepper], "turn-3": [arabic]})

    def test_a_name_heard_as_two_words_gets_one_arabic_name_when_the_model_groups_it(self):
        # Proves the validation path for #128's line shape; the 4B model does not group these yet.
        source = review("Maria, Mariaevna, I just can't get it. We aren't that rich.", "Tom, Tim, come here.")
        names, _ = names_from_model(source, [person("Maria", "female", "Mariaevna"), person("Tom"),
                                             person("Tim")])
        maria = names["Maria"]
        self.assertEqual(names.get("Mariaevna"), maria)
        self.assertEqual(texts(source, names)[0], f"{maria}, {maria}, I just can't get it. We aren't that rich.")
        self.assertEqual(required_names(source, names)["turn-1"], [maria])
        self.assertNotEqual(names["Tom"], names["Tim"], "two people side by side stay two people")

    def test_close_names_of_different_people_stay_apart(self):
        for name, other, gender in (("Paul", "Paula", "female"), ("Jack", "Jake", "male")):
            with self.subTest(name=name, other=other):
                source = review(f"{name} met {other}.", f"Bye, {other}.")
                names, _ = names_from_model(source, [person(name), person(other, gender)])
                self.assertNotEqual(names[name], names[other])
                names, _ = names_from_model(source, [person(name)])
                self.assertNotIn(other, names, "a name the model did not group is not folded in")

    def test_a_spelling_named_for_two_people_belongs_to_neither(self):
        source = review("Sam, Sammy, Sally.")
        names, _ = names_from_model(source, [person("Sam", "male", "Sammy", "Sally"),
                                             person("Sally", "female", "Sammy")])
        self.assertEqual(set(names), {"Sam", "Sally"})
        self.assertNotEqual(names["Sam"], names["Sally"])

    def test_spellings_with_the_same_first_sound_in_other_letters_are_kept(self):
        source = review("Catherine? Katherine! Philip, Filip.")
        names, _ = names_from_model(source, [person("Catherine", "female", "Katherine"),
                                             person("Philip", "male", "Filip")])
        self.assertEqual(names.get("Katherine"), names["Catherine"])
        self.assertEqual(names.get("Filip"), names["Philip"])

    def test_an_old_cache_without_spellings_is_asked_again_once(self):
        source = review("Miss Safran. Saffron.", "Thank you, Saffron.")
        old_cache = '[{"name": "Safran", "gender": "female"}]'
        with tempfile.TemporaryDirectory() as tmp:
            stages = LocalStages(Path("x"), "omnivoice", Path("x"), None, names_dir=Path(tmp))
            old = Path(tmp) / f"{source['sourceId']}-{english_text_hash(source)}.json"
            old.write_text(old_cache)
            with mock.patch("app.dub_jobs.ask_model_for_names",
                            return_value=[person("Safran", "female", "Saffron")]) as ask:
                first, second = stages.names(source), stages.names(source)
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(first, second)
            self.assertEqual(first, {"Safran": first["Safran"], "Saffron": first["Safran"]})
            self.assertEqual(stages.known_names(source), {"Safran": first["Safran"]})

    def test_spellings_follow_their_name_unless_the_reviewer_names_them(self):
        source = review("Hi, Isabelle. Hello, Isabell.")
        answer = [person("Isabelle", "female", "Isabell")]
        _, shown = names_from_model(source, answer)
        self.assertEqual(list(shown), ["Isabelle"])
        # The Character Names form sends back every name it shows, with the one the reviewer changed.
        apply_edit(source, {"names": dict(shown, Isabelle="ليلى")})
        names, shown = names_from_model(source, answer, source["names"])
        self.assertEqual(names, {"Isabelle": "ليلى", "Isabell": "ليلى"})
        self.assertEqual(shown, {"Isabelle": "ليلى"})
        overrides = {"Isabelle": "ليلى", "Isabell": "مريم"}
        names, shown = names_from_model(source, answer, overrides)
        self.assertEqual(names, overrides)
        self.assertEqual(shown, overrides, "a spelling the reviewer named is shown and kept")

    def test_the_model_is_asked_for_every_spelling_of_each_person(self):
        source = review("Miss Safran. Saffron.")
        sent = []

        def request(path, payload):
            sent.append(payload)
            return {"message": {"content": json.dumps({"names": [person("Safran", "female", "Saffron")]})}}

        self.assertEqual(ask_model_for_names(source, request, "model"), [person("Safran", "female", "Saffron")])
        person_schema = sent[0]["format"]["properties"]["names"]["items"]
        self.assertIn("spellings", person_schema["required"])
        self.assertIn("spelling", sent[0]["messages"][0]["content"])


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
