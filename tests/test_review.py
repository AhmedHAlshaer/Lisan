import json
import tempfile
import unittest
import wave
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.server import IntakeServer


SOURCE = "5" * 64
DRAFT = {
    "version": 1,
    "speakers": [{"id": "speaker-1", "name": "Speaker 1"}],
    "turns": [
        {"id": "turn-1", "start": 0.75, "end": 1.23, "text": "See the pear.",
         "speakerId": "speaker-1", "overlap": False, "speakerSuggested": False},
        {"id": "turn-2", "start": 1.4, "end": 2.1, "text": "Look up!",
         "speakerId": "speaker-1", "overlap": True, "speakerSuggested": True},
    ],
}


class ReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "uploads"
        self.saved = self.root / "reviews"
        self.prepare("1" * 32)
        self.server = IntakeServer(0, self.work, None, None, None, self.saved)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def prepare(self, upload_id, *, initial=True):
        working = self.work / upload_id
        working.mkdir(parents=True)
        (working / "sha256").write_text(SOURCE)
        with wave.open(str(working / "analysis.wav"), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(3 * 16000 * 2))
        if initial:
            (working / "draft.json").write_text(json.dumps(DRAFT))

    def post(self, upload_id, route, body=None):
        url = f"http://127.0.0.1:{self.server.server_port}/media/{upload_id}/{route}"
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        request = Request(url, data, {"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    def test_text_and_speaker_edits_keep_original_and_reopen(self):
        upload = "1" * 32
        new_upload = "2" * 32
        self.prepare(new_upload, initial=False)
        edited = self.post(upload, "review", {"turnId": "turn-1", "text": "See the bear."})
        self.assertEqual(edited["turns"][0]["text"], "See the bear.")
        edited = self.post(upload, "review", {"turnId": "turn-2", "speakerId": "new"})
        self.assertEqual(edited["turns"][1]["speakerId"], "speaker-2")
        self.assertEqual(edited["turns"][1]["id"], "turn-2")
        self.assertEqual((edited["turns"][1]["start"], edited["turns"][1]["end"]), (1.4, 2.1))
        self.assertTrue(edited["turns"][1]["overlap"])
        self.assertEqual(edited["sourceId"], SOURCE)
        self.assertEqual(edited["originalDraft"], DRAFT)
        self.assertEqual(self.post(new_upload, "analyze"), edited)

    def test_overlap_edits_preserve_the_turn_and_original_and_clear_approval(self):
        upload = "1" * 32
        approved = self.post(upload, "review", {"approveRevision": 0})
        self.assertTrue(approved["approved"])

        for revision, overlap in enumerate((False, True), start=1):
            with self.subTest(overlap=overlap):
                try:
                    edited = self.post(upload, "review", {"turnId": "turn-2", "overlap": overlap})
                except HTTPError as error:
                    self.fail(f"Setting overlap to {overlap} should succeed, got HTTP {error.code}.")
                self.assertEqual(edited["revision"], revision)
                self.assertIs(edited["approved"], False)
                self.assertIs(edited["turns"][1]["overlap"], overlap)
                self.assertEqual(edited["turns"], [DRAFT["turns"][0], {**DRAFT["turns"][1], "overlap": overlap}])
                self.assertEqual(edited["originalDraft"], DRAFT)
                self.assertEqual(self.post(upload, "analyze"), edited)
                approved = self.post(upload, "review", {"approveRevision": revision})
                self.assertTrue(approved["approved"])

    def test_rejects_non_boolean_overlap_without_saving(self):
        upload = "1" * 32
        self.post(upload, "review", {"approveRevision": 0})
        saved = self.saved / (SOURCE + ".json")
        original_bytes = saved.read_bytes()
        for overlap in ("false", 0, 1, None):
            with self.subTest(overlap=overlap):
                with self.assertRaises(HTTPError) as error:
                    self.post(upload, "review", {"turnId": "turn-2", "overlap": overlap})
                self.assertEqual(error.exception.code, 400)
                self.assertEqual(saved.read_bytes(), original_bytes)

    def test_rejects_overlap_mixed_with_text_without_saving(self):
        upload = "1" * 32
        self.post(upload, "review", {"approveRevision": 0})
        saved = self.saved / (SOURCE + ".json")
        original_bytes = saved.read_bytes()
        with self.assertRaises(HTTPError) as error:
            self.post(upload, "review", {"turnId": "turn-2", "overlap": False, "text": "Look down!"})
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(saved.read_bytes(), original_bytes)

    def test_merge_moves_all_source_turns_and_preserves_original(self):
        upload = "1" * 32
        draft = json.loads(json.dumps(DRAFT))
        draft["speakers"].append({"id": "speaker-2", "name": "Speaker 2"})
        draft["turns"][0]["speakerSuggested"] = True
        draft["turns"][1]["speakerId"] = "speaker-2"
        draft["turns"].append({**draft["turns"][1], "id": "turn-3", "start": 2.2, "end": 2.6})
        (self.work / upload / "draft.json").write_text(json.dumps(draft))
        approved = self.post(upload, "review", {"approveRevision": 0})
        self.assertTrue(approved["approved"])

        try:
            merged = self.post(upload, "review", {"mergeSpeaker": "speaker-2", "into": "speaker-1"})
        except HTTPError as error:
            self.fail(f"Merging two existing speakers should succeed, got HTTP {error.code}.")
        self.assertEqual(merged["speakers"], [draft["speakers"][0]])
        self.assertEqual(merged["turns"], [
            draft["turns"][0],
            {**draft["turns"][1], "speakerId": "speaker-1", "speakerSuggested": False},
            {**draft["turns"][2], "speakerId": "speaker-1", "speakerSuggested": False},
        ])
        self.assertEqual(merged["revision"], 1)
        self.assertIs(merged["approved"], False)
        self.assertEqual(merged["originalDraft"], draft)
        self.assertEqual(self.post(upload, "analyze"), merged)

    def test_merge_rejects_invalid_ids_and_mixed_actions_without_saving(self):
        upload = "1" * 32
        self.post(upload, "review", {"turnId": "turn-2", "speakerId": "new"})
        self.post(upload, "review", {"approveRevision": 1})
        saved = self.saved / (SOURCE + ".json")
        original_bytes = saved.read_bytes()
        for edit in (
            {"mergeSpeaker": "speaker-9", "into": "speaker-1"},
            {"mergeSpeaker": "speaker-2", "into": "speaker-9"},
            {"mergeSpeaker": "speaker-1", "into": "speaker-1"},
            {"mergeSpeaker": ["speaker-2"], "into": "speaker-1"},
            {"mergeSpeaker": "speaker-2", "into": None},
            {"mergeSpeaker": "speaker-2"},
            {"mergeSpeaker": "speaker-2", "into": "speaker-1", "approveRevision": 1},
        ):
            with self.subTest(edit=edit):
                with self.assertRaises(HTTPError) as error:
                    self.post(upload, "review", edit)
                self.assertEqual(error.exception.code, 400)
                self.assertEqual(saved.read_bytes(), original_bytes)

    def test_add_speaker_after_merging_a_manually_added_speaker(self):
        upload = "1" * 32
        self.post(upload, "review", {"turnId": "turn-2", "speakerId": "new"})
        self.post(upload, "review", {"turnId": "turn-1", "speakerId": "new"})
        try:
            self.post(upload, "review", {"mergeSpeaker": "speaker-2", "into": "speaker-1"})
        except HTTPError as error:
            self.fail(f"Merging a manually added speaker should succeed, got HTTP {error.code}.")

        reopened = "2" * 32
        self.prepare(reopened, initial=False)
        self.post(reopened, "analyze")
        edited = self.post(reopened, "review", {"turnId": "turn-2", "speakerId": "new"})
        self.assertEqual([speaker["id"] for speaker in edited["speakers"]],
                         ["speaker-1", "speaker-3", "speaker-4"])
        self.assertEqual(edited["turns"][1]["speakerId"], "speaker-4")
        self.assertEqual(edited["originalDraft"], DRAFT)

    def test_add_speaker_reserves_ids_from_original_draft_and_turns(self):
        upload = "1" * 32
        original = json.loads(json.dumps(DRAFT))
        original["speakers"].append({"id": "speaker-2", "name": "Speaker 2"})
        original["turns"][1]["speakerId"] = "speaker-3"
        legacy = json.loads(json.dumps(DRAFT))
        legacy["turns"][0]["speakerId"] = "speaker-4"
        self.saved.mkdir()
        saved = self.saved / (SOURCE + ".json")
        saved.write_text(json.dumps({**legacy, "sourceId": SOURCE, "revision": 0,
                                     "approved": False, "originalDraft": original}))

        edited = self.post(upload, "review", {"turnId": "turn-2", "speakerId": "new"})
        self.assertEqual(edited["turns"][1]["speakerId"], "speaker-5")
        self.assertEqual(edited["turns"][0]["speakerId"], "speaker-4")
        self.assertEqual(edited["originalDraft"], original)

    def test_reject_invalid_text_and_stale_or_unassigned_approval(self):
        upload = "1" * 32
        for edit in [
            {"turnId": "turn-1", "text": "   "},
            {"turnId": "turn-1", "start": 5, "text": "Hey."},
            {"turnId": "turn-1", "speakerId": "speaker-9"},
            b'{"turnId":"turn-1","text":"one","text":"two"}',
        ]:
            with self.assertRaises(HTTPError) as error:
                self.post(upload, "review", edit)
            self.assertEqual(error.exception.code, 400)
        edited = self.post(upload, "review", {"turnId": "turn-1", "speakerId": None})
        with self.assertRaises(HTTPError) as error:
            self.post(upload, "review", {"approveRevision": edited["revision"]})
        self.assertEqual(error.exception.code, 409)
        fixed = self.post(upload, "review", {"turnId": "turn-1", "speakerId": "speaker-1"})
        with self.assertRaises(HTTPError) as error:
            self.post(upload, "review", {"approveRevision": edited["revision"]})
        self.assertEqual(error.exception.code, 409)
        approved = self.post(upload, "review", {"approveRevision": fixed["revision"]})
        self.assertTrue(approved["approved"])
        self.assertFalse(self.post(upload, "review", {"turnId": "turn-1", "text": "Hello."})["approved"])

    def test_split_retime_and_reapprove_persists_both_rows(self):
        upload = "1" * 32
        new_upload = "2" * 32
        self.prepare(new_upload, initial=False)
        approved = self.post(upload, "review", {"approveRevision": 0})
        self.assertTrue(approved["approved"])

        try:
            split = self.post(upload, "review", {"turnId": "turn-1", "splitAt": 1.0})
        except HTTPError as error:
            self.fail(f"Splitting within the selected turn should succeed, got HTTP {error.code}.")
        left, right, next_turn = split["turns"]
        self.assertEqual((left["id"], left["start"], left["end"]), ("turn-1", 0.75, 1.0))
        self.assertEqual((right["start"], right["end"], right["text"], right["speakerId"]),
                         (1.0, 1.23, "", None))
        self.assertNotIn(right["id"], {"turn-1", "turn-2"})
        self.assertEqual(next_turn, DRAFT["turns"][1])
        self.assertEqual(split["originalDraft"], DRAFT)
        self.assertFalse(split["approved"])
        with self.assertRaises(HTTPError) as stale:
            self.post(upload, "review", {"approveRevision": 0})
        self.assertEqual(stale.exception.code, 409)

        self.post(upload, "review", {"turnId": "turn-1", "text": "See."})
        self.post(upload, "review", {"turnId": right["id"], "speakerId": "new"})
        edited = self.post(upload, "review", {"turnId": right["id"], "start": 1.02, "end": 1.3})
        with self.assertRaises(HTTPError) as incomplete:
            self.post(upload, "review", {"approveRevision": edited["revision"]})
        self.assertEqual(incomplete.exception.code, 409)
        edited = self.post(upload, "review", {"turnId": right["id"], "text": "The pear!"})
        final = self.post(upload, "review", {"approveRevision": edited["revision"]})
        self.assertTrue(final["approved"])
        second = final["turns"][1]
        self.assertEqual((second["id"], second["start"], second["end"], second["speakerId"], second["text"]),
                         (right["id"], 1.02, 1.3, "speaker-2", "The pear!"))
        self.assertEqual(self.post(new_upload, "analyze"), final)

    def test_timing_rejects_invalid_media_bounds_and_new_overlap_atomically(self):
        upload = "1" * 32
        initial = self.post(upload, "review", {"approveRevision": 0})
        for edit in [
            {"splitAt": 0.75},
            {"splitAt": 1.23},
            {"splitAt": True},
            {"start": -0.01, "end": 1.0},
            {"start": 1.0, "end": 1.0},
            {"start": 0.75, "end": 1.5},
            {"start": 0.75, "end": 3.01},
            {"start": 0.75, "end": float("nan")},
        ]:
            with self.subTest(edit=edit), self.assertRaises(HTTPError) as error:
                self.post(upload, "review", {"turnId": "turn-1", **edit})
            self.assertEqual(error.exception.code, 400)
        for edit in [
            {"start": 1.4, "end": 3.01},  # past the clip end, with no later row to cross
            {"start": 1.0, "end": 2.1},  # starts before the previous row ends
        ]:
            with self.subTest(edit=edit), self.assertRaises(HTTPError) as error:
                self.post(upload, "review", {"turnId": "turn-2", **edit})
            self.assertEqual(error.exception.code, 400)
        self.assertEqual(self.post(upload, "analyze"), initial)

    def test_split_past_the_next_row_start_is_refused_unchanged(self):
        upload = "2" * 32
        self.prepare(upload, initial=False)
        overlapping = json.loads(json.dumps(DRAFT))
        overlapping["turns"][0]["end"] = 1.6  # analysis already overlaps turn-2 at 1.4
        (self.work / upload / "draft.json").write_text(json.dumps(overlapping))
        initial = self.post(upload, "analyze")
        with self.assertRaises(HTTPError) as error:
            self.post(upload, "review", {"turnId": "turn-1", "splitAt": 1.5})
        self.assertEqual(error.exception.code, 400)
        self.assertIn("next turn", json.load(error.exception)["error"])
        self.assertEqual(self.post(upload, "analyze"), initial)
        split = self.post(upload, "review", {"turnId": "turn-1", "splitAt": 1.4})
        self.assertEqual([turn["start"] for turn in split["turns"]], [0.75, 1.4, 1.4])

    def test_recovers_original_for_an_earlier_saved_speaker_edit(self):
        upload = "1" * 32
        earlier = json.loads(json.dumps(DRAFT))
        earlier["speakers"].append({"id": "speaker-2", "name": "Speaker 2"})
        earlier["turns"][1]["speakerId"] = "speaker-2"
        self.saved.mkdir()
        (self.saved / (SOURCE + ".json")).write_text(json.dumps(earlier))
        review = self.post(upload, "analyze")
        self.assertEqual(review["turns"], earlier["turns"])
        self.assertEqual(review["originalDraft"], DRAFT)
        self.assertEqual(json.loads((self.saved / (SOURCE + ".json")).read_text()), review)


if __name__ == "__main__":
    unittest.main()


class JoinLinesTest(unittest.TestCase):
    def review(self):
        from app.review import make_review
        draft = {"version": 1, "speakers": [{"id": "speaker-1", "name": "Speaker 1"}], "turns": [
            {"id": "turn-1", "speakerId": "speaker-1", "start": 42.50, "end": 42.86, "overlap": True,
             "speakerSuggested": False, "text": "Oh,"},
            {"id": "turn-2", "speakerId": None, "start": 42.86, "end": 42.91, "overlap": False,
             "speakerSuggested": False, "text": "whatever Tom!"},
            {"id": "turn-3", "speakerId": "speaker-1", "start": 44.0, "end": 45.0, "overlap": False,
             "speakerSuggested": False, "text": "We're done."},
        ]}
        return make_review("a" * 64, draft)

    def test_join_merges_text_and_timing_and_keeps_the_left_line(self):
        from app.review import apply_edit
        review = self.review()
        review["approved"] = True
        apply_edit(review, {"turnId": "turn-1", "joinNext": True})
        first = review["turns"][0]
        self.assertEqual([turn["id"] for turn in review["turns"]], ["turn-1", "turn-3"])
        self.assertEqual((first["start"], first["end"], first["text"]), (42.50, 42.91, "Oh, whatever Tom!"))
        self.assertEqual((first["speakerId"], first["overlap"]), ("speaker-1", True))
        self.assertEqual((review["revision"], review["approved"]), (1, False))
        self.assertEqual(len(review["originalDraft"]["turns"]), 3)

    def test_join_refuses_the_last_line_or_a_non_true_value(self):
        from app.review import ReviewError, apply_edit
        review = self.review()
        for edit in ({"turnId": "turn-3", "joinNext": True}, {"turnId": "turn-1", "joinNext": 1},
                     {"turnId": "turn-1", "joinNext": True, "text": "x"}):
            with self.subTest(edit=edit), self.assertRaises(ReviewError):
                apply_edit(review, edit)
        self.assertEqual((len(review["turns"]), review["revision"]), (3, 0))

    def test_joining_a_nested_fragment_keeps_the_containing_lines_end(self):
        from app.review import apply_edit
        review = self.review()
        review["turns"][0].update(start=1.0, end=2.0)
        review["turns"][1].update(start=1.2, end=1.25)
        apply_edit(review, {"turnId": "turn-1", "joinNext": True})
        self.assertEqual((review["turns"][0]["start"], review["turns"][0]["end"]), (1.0, 2.0))
