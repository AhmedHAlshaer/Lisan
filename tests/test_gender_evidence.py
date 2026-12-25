"""Speaker gender from clues in the words, an abstaining voice, and a masculine default (#160)."""

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.dialect import gender_clues
from app.dialect.gender_clues import kept_clues, text_genders
from app.dialect.local import DEFAULT_MODEL, JAIS_DIALECTS, QWEN35_MODEL, gender_agreement, translate
from app.dub_jobs import GENDER_UNKNOWN, LocalStages
from app.voice.genders import classify_speakers

MASCULINE_SPEAKER = "When speakerGender is missing, use masculine first-person forms"
MASCULINE_LISTENER = "When listenerGender is missing, address the listener with masculine forms"


def turns(*rows):
    """Build turns from (speaker, text) or (speaker, text, overlap) rows, one second apart."""
    return [{"id": f"turn-{i}", "speakerId": row[0], "text": row[1], "start": i, "end": i + 1,
             "overlap": row[2] if len(row) > 2 else False} for i, row in enumerate(rows)]


def clue(line, word, kind="address", gender="male"):
    return {"line": line, "word": word, "kind": kind, "gender": gender}


def answer(clues, **status):
    return {"done": True, "done_reason": "stop", "message": {"content": json.dumps({"clues": clues})}} | status


# Ollama answers that parse as a clue list but did not finish normally.
INCOMPLETE = ({"done_reason": "length"}, {"done": False, "done_reason": None}, {"done_reason": "load"})


def decide(rows, clues):
    with patch.object(gender_clues, "request_ollama", return_value=answer(clues)) as request:
        return text_genders(rows), request


class ClueGuardTest(unittest.TestCase):
    TEXTS = ["Yes, sir.", "My name is John.", "Watch the hawk, the dog and your step.", "Tell him."]

    def assertDropped(self, *clues):
        self.assertEqual(kept_clues(list(clues), self.TEXTS), [])

    def test_titles_and_capitalised_names_in_their_line_are_kept(self):
        clues = [clue(1, "Sir"), clue(2, "John", "self")]
        self.assertEqual(kept_clues(clues, self.TEXTS), clues)

    def test_a_word_that_is_not_in_its_line_is_dropped(self):
        self.assertDropped(clue(1, "ma'am"), clue(3, "John"), clue(2, "sir"))

    def test_a_lowercase_word_that_is_not_a_title_is_dropped(self):
        self.assertDropped(clue(3, "hawk"), clue(3, "dog"))

    def test_a_name_must_be_capitalised_as_written_in_the_line(self):
        self.assertDropped(clue(3, "Hawk"))

    def test_pronouns_are_never_names(self):
        self.assertDropped(clue(3, "your"), clue(3, "Your"), clue(4, "him"), clue(4, "Him"))

    def test_a_title_with_a_typographic_apostrophe_is_kept(self):
        for text in ("Good evening, ma\u2019am.", "Good evening, ma'am.", "Good evening, ma\u02bcam."):
            for word in ("ma\u2019am", "ma'am", "ma\u02bcam"):
                with self.subTest(text=text, word=word):
                    found = clue(1, word, gender="female")
                    self.assertEqual(kept_clues([found], [text]), [found])

    def test_punctuation_never_lets_a_pronoun_pass_as_a_name(self):
        texts = ["Her.", "Him!", "(Her)", "\u201cYou,\u201d she said."]
        clues = [clue(1, "Her."), clue(1, "Her"), clue(2, "Him!"), clue(3, "(Her)"), clue(3, "Her)"),
                 clue(4, "\u201cYou,\u201d"), clue(4, "You,")]
        self.assertEqual(kept_clues(clues, texts), [])

    def test_a_name_matches_its_line_in_any_case_but_must_be_capitalised_there(self):
        texts = ["My name is JOHN.", "My name is John.", "my name is john."]
        kept = [clue(1, "John", "self"), clue(2, "JOHN", "self"), clue(2, "John.", "self")]
        self.assertEqual(kept_clues(kept + [clue(3, "John", "self")], texts), kept)

    def test_a_bad_line_index_or_malformed_clue_is_dropped(self):
        self.assertDropped(clue(0, "sir"), clue(5, "sir"), clue(-4, "sir"), clue("1", "sir"), clue(True, "sir"),
                           clue(1, "sir", kind="about"), clue(1, "sir", gender="other"), {"line": 1}, "sir")


class AddresseeTest(unittest.TestCase):
    def test_two_speakers_address_points_at_the_other_speaker(self):
        rows = turns(("a", "Is it ready?"), ("b", "Yes, sir."))
        self.assertEqual(decide(rows, [clue(2, "sir")])[0], {"a": "male"})

    def test_three_speakers_address_points_at_the_nearest_other_speaker(self):
        rows = turns(("a", "Hello."), ("b", "Hi."), ("b", "Thank you, ma'am."), ("c", "You're welcome."))
        self.assertEqual(decide(rows, [clue(3, "ma'am", gender="female")])[0], {"c": "female"})

    def test_overlapped_turns_are_skipped_when_picking_the_addressee(self):
        rows = turns(("a", "Over here, Miss!"), ("b", "Wait!", True), ("c", "Coming."))
        self.assertEqual(decide(rows, [clue(1, "Miss", gender="female")])[0], {"c": "female"})

    def test_two_equally_near_other_speakers_drop_the_clue(self):
        rows = turns(("b", "Hey."), ("a", "Morning, sir."), ("c", "Morning."))
        self.assertEqual(decide(rows, [clue(2, "sir")])[0], {})

    def test_a_self_introduction_names_the_speaker_of_that_line(self):
        rows = turns(("a", "Who are you?"), ("b", "My name is John."))
        self.assertEqual(decide(rows, [clue(2, "John", "self")])[0], {"b": "male"})

    def test_conflicting_clues_give_no_text_decision(self):
        rows = turns(("a", "Yes, sir."), ("b", "Thanks."), ("a", "Of course, Miss."))
        decided = decide(rows, [clue(1, "sir"), clue(3, "Miss", gender="female")])[0]
        self.assertEqual(decided, {})

    def test_agreeing_clues_decide_and_dropped_clues_do_not_conflict(self):
        rows = turns(("a", "Yes, sir."), ("b", "Thanks."), ("a", "Of course, sir."))
        decided = decide(rows, [clue(1, "sir"), clue(3, "sir"), clue(3, "Lady", gender="female")])[0]
        self.assertEqual(decided, {"b": "male"})

    def test_the_local_model_only_lists_clues_from_numbered_lines(self):
        rows = turns(("a", "Is it ready?"), ("b", "Yes, sir."))
        request = decide(rows, [])[1]
        endpoint, payload = request.call_args.args
        self.assertEqual(endpoint, "chat")
        self.assertEqual((payload["model"], payload["stream"], payload["think"], payload["keep_alive"]),
                         (QWEN35_MODEL, False, False, 0))
        self.assertEqual((payload["options"]["temperature"], payload["options"]["seed"]), (0, 17))
        self.assertEqual(payload["format"]["required"], ["clues"])
        self.assertIn("1. Is it ready?\n2. Yes, sir.", payload["messages"][-1]["content"])
        self.assertIn("SPEAKER", payload["messages"][0]["content"])

    def test_a_model_or_answer_failure_gives_no_text_decisions(self):
        rows = turns(("a", "Is it ready?"), ("b", "Yes, sir."))
        for failure in (ValueError("Local Ollama could not answer."), None):
            with self.subTest(failure=failure), self.assertLogs(level="WARNING"), \
                    patch.object(gender_clues, "request_ollama", side_effect=failure,
                                 return_value={"done_reason": "stop", "message": {"content": "not json"}}):
                self.assertIsNone(text_genders(rows))

    def test_an_unfinished_model_answer_gives_no_text_decisions(self):
        rows = turns(("a", "Is it ready?"), ("b", "Yes, sir."))
        for status in INCOMPLETE:
            with self.subTest(status=status), self.assertLogs(level="WARNING"), \
                    patch.object(gender_clues, "request_ollama", return_value=answer([clue(2, "sir")], **status)):
                self.assertIsNone(text_genders(rows))


class SharedLabelsTest(unittest.TestCase):
    def test_dialect_code_never_imports_voice_code(self):
        for path in Path("app/dialect").glob("*.py"):
            tree = ast.parse(path.read_text(), str(path))
            imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            with self.subTest(path=path.name):
                self.assertEqual([name for name in imported if name.startswith("app.voice")], [])

    def test_dialect_and_voice_share_one_set_of_gender_labels(self):
        from app import gender_labels
        from app.voice import designed
        self.assertIs(designed.GENDERS, gender_labels.GENDERS)
        self.assertEqual(gender_clues.CLUE_SCHEMA["properties"]["clues"]["items"]["properties"]["gender"]["enum"],
                         list(gender_labels.GENDERS))


def line(speaker, start, seconds):
    return {"id": f"t{start}", "speakerId": speaker, "start": start, "end": start + seconds, "overlap": False,
            "text": "Hi"}


class VoiceAbstainTest(unittest.TestCase):
    RATE = 100

    def classify(self, rows, strong, *, pitches=None):
        """Every line votes 0.9 for its gender in `strong`, keyed by start time."""
        signal = list(range(round(max(row["end"] for row in rows) * self.RATE) + 1))
        model = lambda samples, rate: {g: 0.9 if g == strong[round(samples[0] / rate, 2)] else 0.1
                                       for g in ("male", "female")}
        with patch("app.voice.genders.read_mono_pcm16", return_value=(signal, self.RATE)), \
                patch("app.voice.genders.speaker_pitches", return_value=pitches or {}):
            return classify_speakers("unused.wav", {"turns": rows}, model, separated_dialogue=pitches is not None)

    @staticmethod
    def speaker(name, lines):
        """Lay (gender, seconds) lines out back to back from second 0."""
        rows, strong, start = [], {}, 0
        for gender, seconds in lines:
            rows.append(line(name, start, seconds))
            strong[start] = gender
            start = round(start + seconds + 1, 2)
        return rows, strong

    def test_strongly_opposite_lines_of_18_percent_take_away_the_classifier_vote(self):
        rows, strong = self.speaker("a", [("female", 1.64)] * 6 + [("male", 1.08)] * 2)
        self.assertEqual(self.classify(rows, strong), {})

    def test_one_opposite_line_of_5_percent_keeps_the_vote(self):
        rows, strong = self.speaker("a", [("male", 0.5)] + [("female", 1.9)] * 5)
        self.assertEqual(self.classify(rows, strong), {"a": "female"})

    def test_pitch_overrides_still_decide_an_abstaining_speaker(self):
        rows, strong = self.speaker("a", [("female", 1.64)] * 6 + [("male", 1.08)] * 2)
        self.assertEqual(self.classify(rows, strong, pitches={"a": 120}), {"a": "male"})

    def test_sintel_shaped_relative_pitch_still_decides_next_to_a_decided_male(self):
        # b's mostly-male but disagreeing lines no longer outvote a 175 Hz voice beside a 91 Hz man.
        male, male_votes = self.speaker("a", [("male", 2)] * 3)
        other, other_votes = self.speaker("b", [("male", 1.64)] * 6 + [("female", 1.08)] * 2)
        offset = male[-1]["end"] + 1
        other = [dict(row, start=row["start"] + offset, end=row["end"] + offset) for row in other]
        strong = male_votes | {round(start + offset, 2): gender for start, gender in other_votes.items()}
        self.assertEqual(self.classify(male + other, strong, pitches={"a": 91, "b": 175}),
                         {"a": "male", "b": "female"})


class CombinedDecisionTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.wav = self.root / "upload" / "analysis.wav"
        self.wav.parent.mkdir()
        self.stages = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None,
                                  names_dir=self.root / "names")
        self.review = {"sourceId": "c" * 64, "turns": turns(
            ("a", "Is it ready?"), ("b", "Yes, sir."), ("b", "Here it is."), ("c", "Thanks."), ("b", "Bye."))}

    def find(self, voice, clues=None, failure=None, status=None):
        response = answer(clues or [], **(status or {}))
        with patch.object(LocalStages, "classify_genders", return_value=voice), \
                patch.object(gender_clues, "request_ollama", return_value=response, side_effect=failure):
            return self.stages.find_genders(self.wav, self.review)

    def test_text_overrides_voice(self):
        self.assertEqual(self.find({"a": "female", "b": "female"}, [clue(2, "sir")]), {"a": "male", "b": "female"})

    def test_a_model_failure_keeps_the_voice_decision_and_is_not_saved(self):
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.find({"a": "female"}, failure=ValueError("down")), {"a": "female"})
        self.assertEqual(list((self.root / "speaker-genders").glob("*.json")), [])

    def test_a_length_cut_answer_keeps_the_voice_decision_and_is_not_saved(self):
        status = {"done": True, "done_reason": "length"}
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.find({"a": "female"}, [clue(2, "sir")], status=status), {"a": "female"})
        self.assertEqual(list((self.root / "speaker-genders").glob("*.json")), [])

    def test_the_combined_decision_is_the_one_saved_decision(self):
        self.find({"b": "female"}, [clue(2, "sir")])
        with patch.object(LocalStages, "classify_genders") as classify, \
                patch.object(gender_clues, "request_ollama") as request:
            self.assertEqual(self.stages.find_genders(self.wav, self.review), {"a": "male", "b": "female"})
        classify.assert_not_called()
        request.assert_not_called()

    def test_the_cache_key_changes_when_a_turn_text_changes(self):
        before = self.stages.genders_path(self.wav, self.review)
        self.review["turns"][1]["text"] = "Yes, ma'am."
        self.assertNotEqual(self.stages.genders_path(self.wav, self.review), before)

    def test_the_unknown_note_appears_once_per_unknown_speaker_on_their_first_turn(self):
        self.find({"a": "male"})
        self.assertEqual(self.stages.gender_review_flags(self.wav, self.review), [
            {"turnId": "turn-1", "reason": GENDER_UNKNOWN}, {"turnId": "turn-3", "reason": GENDER_UNKNOWN},
        ])


class MasculineDefaultPromptTest(unittest.TestCase):
    CONTEXTS = {
        "no gender fields": [{"id": "turn-0", "speakerId": "a", "text": "Are you ready?"}],
        "both fields": [{"id": "turn-0", "speakerId": "a", "text": "Are you ready?",
                         "speakerGender": "female", "listenerGender": "male"}],
    }

    @staticmethod
    def instructions(model, dialect, context):
        reply = {"done_reason": "stop", "response": json.dumps({"lines": [{"id": "turn-0", "text": "جاهز؟"}]})}
        with patch("app.dialect.local.request_ollama", return_value=reply) as request:
            translate(dialect, context, ["turn-0"], model=model)
        payload = request.call_args.args[1]
        return payload["prompt"] if "prompt" in payload else payload["messages"][0]["content"]

    def test_every_dialect_and_translation_path_states_the_masculine_default(self):
        for (name, context), dialect, model in ((c, d, m) for c in self.CONTEXTS.items()
                                                for d in JAIS_DIALECTS for m in (DEFAULT_MODEL, QWEN35_MODEL)):
            with self.subTest(context=name, dialect=dialect, model=model):
                instructions = self.instructions(model, dialect, context)
                self.assertIn(MASCULINE_SPEAKER, instructions)
                self.assertIn(MASCULINE_LISTENER, instructions)
                self.assertIn("unless the English line itself shows the listener's gender", instructions)

    def test_the_agreement_check_is_still_added_only_with_gender_fields(self):
        self.assertNotIn("agree with speakerGender", gender_agreement(self.CONTEXTS["no gender fields"]))
        self.assertIn("agree with speakerGender", gender_agreement(self.CONTEXTS["both fields"]))


if __name__ == "__main__":
    unittest.main()
