import copy
import time
import unittest
from http import HTTPStatus

from app.dub_jobs import DubBusy, DubError
from app.one_click import QuickDubs, auto_clean, clean_and_approve
from app.review import ReviewError


def review_with(turns):
    turns = [dict(id=f"turn-{i}", overlap=False, speakerSuggested=False, **turn) for i, turn in enumerate(turns, 1)]
    speakers = [{"id": "speaker-1", "name": "Speaker 1"}, {"id": "speaker-2", "name": "Speaker 2"}]
    draft = {"speakers": copy.deepcopy(speakers), "turns": copy.deepcopy(turns)}
    return {"speakers": speakers, "turns": turns, "sourceId": "a" * 64, "originalDraft": draft,
            "approved": False, "revision": 0}


class AutoCleanTests(unittest.TestCase):
    def test_a_fragment_joins_its_own_speaker_and_unassigned_lines_get_the_nearest_speaker(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 2.0, "text": "Are you"},
            {"speakerId": "speaker-2", "start": 2.5, "end": 4.0, "text": "Ready?"},
            {"speakerId": "speaker-2", "start": 4.0, "end": 4.1, "text": "Yes"},  # 0.1 s slot
            {"speakerId": "speaker-2", "start": 4.1, "end": 6.0, "text": "we are."},
            {"speakerId": None, "start": 8.0, "end": 9.0, "text": "Go!"},
        ])
        review["turns"][1]["overlap"] = True

        auto_clean(review)

        turns = review["turns"]
        self.assertEqual([(t["start"], t["end"]) for t in turns], [(0.0, 2.0), (2.5, 4.0), (4.0, 6.0), (8.0, 9.0)])
        self.assertEqual(turns[2]["text"], "Yes we are.")
        self.assertEqual(turns[3]["speakerId"], "speaker-2")
        self.assertTrue(turns[1]["overlap"], "the overlap flag stays a note")

    def test_subminimum_slots_are_repaired_and_approved_as_on_main(self):
        for rows, expected in (
            ([(1, 0, 3, "Here it"), (1, 3.2, 3.4, "comes")], ["Here it comes"]),
            ([(1, 0, .2, "Yes."), (1, .25, 2, "I will.")], ["Yes. I will."]),
            ([(1, 0, .2, "No!"), (1, .25, 2, "I won't.")], ["No! I won't."]),
            ([(1, 0, 1.5, "Wait."), (1, 2, 2.2, "Hi"), (2, 2.25, 4, "Go.")],
             ["Wait. Hi", "Go."]),
            ([(2, 2, 2.2, "Yes."), (2, 2.25, 4, "We are.")], ["Yes. We are."]),
            ([(1, 0, .25, "I am here"), (1, .28, 2, "Let's go.")], ["I am here Let's go."]),
        ):
            with self.subTest(rows=rows):
                review = review_with([
                    dict(speakerId=f"speaker-{speaker}", start=start, end=end, text=text)
                    for speaker, start, end, text in rows
                ])
                self.assertTrue(clean_and_approve(review))
                self.assertTrue(review["approved"])
                self.assertEqual([turn["text"] for turn in review["turns"]], expected)
                self.assert_clean_again(review)

    def test_fragment_chain_does_not_stop_at_the_initial_word_limit(self):
        review = review_with([
            dict(speakerId="speaker-1", start=start, end=end, text=text)
            for start, end, text in (
                (0, .2, "A"), (.3, .5, "very"), (.6, .8, "long"),
                (.9, 1.1, "and"), (1.2, 3, "winding road."),
            )
        ])
        self.assertTrue(clean_and_approve(review))
        self.assertEqual([(t["start"], t["end"], t["text"]) for t in review["turns"]],
                         [(0, 3, "A very long and winding road.")])
        self.assert_clean_again(review)

    def test_a_guessed_fragment_does_not_join_a_known_speaker(self):
        for next_start in (2.39, 2.4):
            with self.subTest(next_start=next_start):
                review = review_with([
                    dict(speakerId="speaker-1", start=0, end=2, text="Hello"),
                    dict(speakerId=None, start=2.1, end=2.3, text="you"),
                    dict(speakerId="speaker-2", start=next_start, end=4, text="Hi there."),
                ])
                if next_start == 2.39:
                    # An ambiguous, unvoiceable slot needs a human edit, not a forced guess.
                    with self.assertRaisesRegex(ReviewError, r"2\.10 s.*Open Edit, fix it, then press Dub it again"):
                        clean_and_approve(review)
                else:
                    self.assertTrue(clean_and_approve(review))
                    self.assertEqual([t["speakerId"] for t in review["turns"]],
                                     ["speaker-1", "speaker-2", "speaker-2"])
                    self.assert_clean_again(review)
                self.assertEqual([t["text"] for t in review["turns"]], ["Hello", "you", "Hi there."])

    def test_sentence_endings_before_closing_quotes_and_brackets_are_kept(self):
        for reply in ('"Yes."', "Yes.'", "Yes?”", "Yes!’", "Yes.…»", "Yes.)", "Yes.]", '("Yes.")'):
            with self.subTest(reply=reply):
                self.assert_clean_again(review_with([
                    dict(speakerId="speaker-1", start=0, end=.2, text=reply),
                    dict(speakerId="speaker-1", start=.4, end=2, text="Go."),
                ]))

    def test_sintel_fragment_uses_spoken_duration_not_the_slot(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 43.2, "end": 43.5, "text": "A"},
            {"speakerId": "speaker-1", "start": 44.1, "end": 46.0, "text": "dangerous quest…"},
        ])

        self.assertEqual(auto_clean(review), 1)

        turn, = review["turns"]
        self.assertEqual((turn["id"], turn["start"], turn["end"], turn["text"]),
                         ("turn-1", 43.2, 46.0, "A dangerous quest…"))
        self.assertEqual(review["revision"], 1)
        self.assertEqual([t["text"] for t in review["originalDraft"]["turns"]], ["A", "dangerous quest…"])
        self.assert_clean_again(review)

    def test_short_replies_and_other_nonfragments_are_kept(self):
        for text, end, next_start, next_speaker in (
            ("Thank you.", 0.2, 0.4, "speaker-1"),
            ("Yes?", 0.2, 0.4, "speaker-1"),
            ("Yes!", 0.2, 0.4, "speaker-1"),
            ("A dragon.", 0.2, 0.4, "speaker-1"),
            ("Hi…", 0.2, 0.4, "speaker-1"),
            ("نعم؟", 0.2, 0.4, "speaker-1"),
            ("Hi", 0.2, 0.4, "speaker-2"),
            ("Hi", 0.2, 1.0, "speaker-1"),  # Exactly the gap limit.
            ("Hi", 0.2, 1.5, "speaker-1"),
            ("Hi", 1.0, 1.1, "speaker-1"),  # Exactly the speech limit.
            ("I can go", 0.7, 0.8, "speaker-1"),
        ):
            with self.subTest(text=text, end=end, next_start=next_start, next_speaker=next_speaker):
                self.assert_clean_again(review_with([
                    {"speakerId": "speaker-1", "start": 0.0, "end": end, "text": text},
                    {"speakerId": next_speaker, "start": next_start, "end": 3.0, "text": "Let's go."},
                ]))

    def test_fragment_before_a_different_speaker_does_not_join_backwards(self):
        self.assert_clean_again(review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 2.0, "text": "Wait."},
            {"speakerId": "speaker-1", "start": 2.0, "end": 2.3, "text": "Hi"},
            {"speakerId": "speaker-2", "start": 2.4, "end": 4.0, "text": "Come back."},
        ]))

    def test_sandwiched_fragment_gets_only_a_non_blocking_speaker_note(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 2.0, "text": "Listen to"},
            {"speakerId": "speaker-2", "start": 2.0, "end": 2.4, "text": "the"},
            {"speakerId": "speaker-1", "start": 2.5, "end": 4.0, "text": "wind."},
        ])
        turns = copy.deepcopy(review["turns"])

        self.assertTrue(clean_and_approve(review))

        self.assertTrue(review["approved"])
        self.assertEqual(review["turns"], turns)
        note, = review["speakerChecks"]
        self.assertEqual((note["turnId"], note["kind"], note["reason"]),
                         ("turn-2", "note", "speaker changed mid-sentence"))
        self.assert_clean_again(review)

    def test_cleanup_reaches_a_fixed_point_after_assigning_speakers(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 0.2, "text": "A"},
            {"speakerId": None, "start": 0.4, "end": 0.7, "text": "very"},
            {"speakerId": "speaker-1", "start": 0.9, "end": 2.5, "text": "dangerous quest."},
        ])

        auto_clean(review)

        self.assertEqual([turn["text"] for turn in review["turns"]], ["A", "very", "dangerous quest."])
        self.assertTrue(review["turns"][1]["speakerSuggested"])
        self.assert_clean_again(review)

    def assert_clean_again(self, review):
        before = copy.deepcopy(review)
        self.assertEqual(auto_clean(review), 0)
        self.assertEqual(review, before)

    def test_crossing_and_empty_lines_are_joined_into_their_neighbour(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 3.0, "text": "First"},
            {"speakerId": "speaker-1", "start": 2.0, "end": 4.0, "text": "crosses"},
            {"speakerId": "speaker-2", "start": 5.0, "end": 6.0, "text": " "},
            {"speakerId": "speaker-2", "start": 6.0, "end": 8.0, "text": "Last"},
        ])
        self.assertTrue(clean_and_approve(review))
        self.assertEqual([(t["start"], t["end"], t["text"]) for t in review["turns"]],
                         [(0.0, 4.0, "First crosses"), (5.0, 8.0, "Last")])
        self.assertTrue(review["approved"])

    def test_an_approved_dubbable_review_is_left_alone_so_finished_work_is_reused(self):
        review = review_with([{"speakerId": "speaker-1", "start": 0.0, "end": 2.0, "text": "Hi"}])
        review.update(approved=True, revision=4)
        self.assertFalse(clean_and_approve(review))
        self.assertEqual(review["revision"], 4)

    def test_cross_speaker_overlap_trims_one_edge_and_preserves_both_lines(self):
        for second_end, expected in (
            (2.3, [(0.0, 2.0), (2.0, 2.3)]),
            (2.1, [(0.0, 1.7), (1.7, 2.1)]),
        ):
            with self.subTest(second_end=second_end):
                review = review_with([
                    {"speakerId": "speaker-1", "start": 0.0, "end": 2.0, "text": "Wait."},
                    {"speakerId": "speaker-2", "start": 1.7, "end": second_end, "text": "No."},
                ])
                original = copy.deepcopy(review["originalDraft"])
                review["approved"] = True

                self.assertEqual(auto_clean(review), 1)

                self.assertEqual([(t["start"], t["end"]) for t in review["turns"]], expected)
                self.assertEqual([(t["id"], t["speakerId"], t["text"]) for t in review["turns"]],
                                 [("turn-1", "speaker-1", "Wait."), ("turn-2", "speaker-2", "No.")])
                self.assertEqual(review["originalDraft"], original)
                self.assertEqual(review["revision"], 1)
                self.assertFalse(review["approved"])
                self.assertTrue(clean_and_approve(review))
                self.assert_clean_again(review)


class AutoCleanSpeakerTests(unittest.TestCase):
    def test_a_short_reply_between_another_speakers_lines_is_never_merged_into_them(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 2.0, "text": "Wait"},
            {"speakerId": "speaker-2", "start": 2.0, "end": 2.1, "text": "No"},
            {"speakerId": "speaker-1", "start": 2.1, "end": 4.0, "text": "Come back."},
        ])
        with self.assertRaisesRegex(ReviewError, "2.00 s"):
            auto_clean(review)

    def test_unassigned_lines_take_the_nearest_speaker_the_draft_assigned(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.0, "end": 1.0, "text": "One"},
            {"speakerId": None, "start": 4.0, "end": 5.0, "text": "Two"},
            {"speakerId": None, "start": 6.0, "end": 7.0, "text": "Three"},
            {"speakerId": "speaker-2", "start": 10.0, "end": 11.0, "text": "Four"},
        ])
        auto_clean(review)
        self.assertEqual([t["speakerId"] for t in review["turns"]],
                         ["speaker-1", "speaker-1", "speaker-2", "speaker-2"])

    def test_a_draft_with_no_speakers_gets_one_new_speaker(self):
        review = review_with([{"speakerId": None, "start": 0.0, "end": 1.0, "text": "One"},
                              {"speakerId": None, "start": 2.0, "end": 3.0, "text": "Two"}])
        auto_clean(review)
        self.assertEqual(len({t["speakerId"] for t in review["turns"]}), 1)
        self.assertIsNotNone(review["turns"][0]["speakerId"])


class FakeJobs:
    """Scripted DubJobs: each dialect walks through the stages given for it."""

    running = False

    def __init__(self, scripts):
        self.scripts = scripts
        self.calls = []
        self.state = {}

    def check_ready(self):
        pass  # the scripted stages need no local models

    def start(self, upload_id, data):
        dialect = data["dialect"]
        self.calls.append(("start", dialect))
        script = self.scripts[dialect]
        if isinstance(script, Exception):
            raise script
        self.state[dialect] = list(script)
        return {"statusUrl": f"/media/{upload_id}/dub/{dialect}", "stage": "adapting"}

    def get(self, upload_id, job_id):
        steps = self.state[job_id]
        snapshot = steps[0]
        if len(steps) > 1 and snapshot["stage"] in {"adapting", "voice", "exporting"}:
            steps.pop(0)
        return snapshot

    def update(self, upload_id, job_id, data):
        self.calls.append(("update", job_id, data.get("turnId")))
        steps = self.state[job_id]
        if not data and len(steps) > 1:
            steps.pop(0)
        elif data and data["text"] != "BAD":
            for line in steps[0].get("lines", []):
                if line["turnId"] == data["turnId"]:
                    line["issues"] = []
        return HTTPStatus.ACCEPTED, steps[0]


def done(dialect, kept=()):
    return {"stage": "done", "videoUrl": f"/v/{dialect}", "downloadUrl": f"/d/{dialect}", "keptOriginal": list(kept)}


class QuickDubTests(unittest.TestCase):
    def run_quick(self, jobs, dialects, prepare=lambda _: {"revision": 3}):
        quick = QuickDubs(jobs, prepare, poll_seconds=0)
        quick.start("u", {"dialects": dialects})
        for _ in range(500):
            snapshot = quick.get("u")
            if not snapshot["running"]:
                return snapshot
            time.sleep(0.01)
        self.fail("Dub it did not finish")

    def test_all_three_confirms_flags_retries_kept_lines_once_and_survives_one_failed_dialect(self):
        flagged = {"stage": "review", "lines": [{"turnId": "t1", "text": "يلا", "issues": ["uncertain"]},
                                                {"turnId": "t2", "text": "تمام", "issues": []}]}
        jobs = FakeJobs({
            "saudi": [{"stage": "adapting"}, flagged, {"stage": "voice"},
                      done("saudi", kept=[{"turnId": "t2"}]), {"stage": "voice"}, done("saudi")],
            "palestinian": DubError("Another dub is processing.", HTTPStatus.CONFLICT),
            "egyptian": [{"stage": "adapting"}, {"stage": "voice"}, {"stage": "exporting"}, done("egyptian")],
        })

        snapshot = self.run_quick(jobs, ["saudi", "palestinian", "egyptian"])

        by_dialect = {run["dialect"]: run for run in snapshot["dialects"]}
        self.assertEqual(snapshot["step"], "done")
        self.assertEqual(by_dialect["saudi"]["step"], "done")
        self.assertEqual(by_dialect["saudi"]["videoUrl"], "/v/saudi")
        self.assertEqual(by_dialect["saudi"]["keptOriginal"], [])
        self.assertEqual(by_dialect["palestinian"]["step"], "failed")
        self.assertIn("Another dub", by_dialect["palestinian"]["error"])
        self.assertEqual(by_dialect["egyptian"]["videoUrl"], "/v/egyptian")
        saudi_updates = [call for call in jobs.calls if call[0] == "update" and call[1] == "saudi"]
        # Confirm the one flagged line, generate, then retry kept lines exactly once.
        self.assertEqual(saudi_updates, [("update", "saudi", "t1"), ("update", "saudi", None),
                                         ("update", "saudi", None)])

    def test_review_flags_and_unknown_count_reach_the_run_without_triggering_an_english_retry(self):
        flags = [{"turnId": "t1", "reason": "ending_unconfirmed"},
                 {"turnId": "t1", "reason": "gender unknown, Arabic may use masculine forms"}]
        jobs = FakeJobs({"egyptian": [dict(done("egyptian"), needsReview=flags, genderUnknownCount=1)]})
        snapshot = self.run_quick(jobs, ["egyptian"])
        run, = snapshot["dialects"]
        self.assertEqual(run["needsReview"], flags)
        self.assertEqual(run["genderUnknownCount"], 1)
        self.assertEqual(run["keptOriginal"], [])
        self.assertFalse(any(call[0] == "update" for call in jobs.calls))

    def test_a_failed_dialect_gets_one_fresh_attempt_and_a_busy_slot_is_waited_for(self):
        jobs = FakeJobs({"saudi": [{"stage": "failed", "error": "transient"}, {"stage": "voice"}, done("saudi")]})
        start = jobs.start
        busy = [DubBusy()]

        def start_after_manual_dub(upload_id, data):
            if busy:
                raise busy.pop()
            return start(upload_id, data)

        jobs.start = start_after_manual_dub
        snapshot = self.run_quick(jobs, ["saudi"])
        self.assertEqual(snapshot["dialects"][0]["step"], "done", snapshot)

    def test_a_line_no_model_could_translate_is_named_for_edit(self):
        flagged = {"stage": "review", "lines": [{"turnId": "t1", "start": 3.5, "text": "BAD", "issues": ["uncertain"]}]}
        snapshot = self.run_quick(FakeJobs({"saudi": [{"stage": "adapting"}, flagged]}), ["saudi"])
        self.assertIn("3.50 s", snapshot["dialects"][0]["error"])

    def test_a_line_that_lost_a_name_is_accepted_but_reported(self):
        flagged = {"stage": "review", "lines": [{"turnId": "t1", "start": 4.25, "text": "يلا",
                                                 "issues": ["missing_name"]}]}
        finished = dict(done("saudi"), lostNames=[4.25])  # the job keeps the warning
        snapshot = self.run_quick(FakeJobs({"saudi": [{"stage": "adapting"}, flagged, {"stage": "voice"},
                                                      finished]}), ["saudi"])
        self.assertEqual(snapshot["dialects"][0]["step"], "done", snapshot)
        self.assertEqual(snapshot["dialects"][0]["lostNames"], [4.25])

    def test_an_edited_transcript_retires_finished_links(self):
        revision = {"value": 3}
        quick = QuickDubs(FakeJobs({"saudi": [{"stage": "adapting"}, done("saudi")]}),
                          lambda _: {"revision": 3}, lambda _: revision["value"], poll_seconds=0)
        quick.start("u", {"dialects": ["saudi"]})
        for _ in range(500):
            if not quick.get("u")["running"]:
                break
            time.sleep(0.01)
        self.assertEqual(quick.get("u")["dialects"][0]["videoUrl"], "/v/saudi")
        revision["value"] = 4
        stale = quick.get("u")
        self.assertTrue(stale["stale"])
        self.assertNotIn("videoUrl", stale["dialects"][0])

    def test_dub_it_reports_busy_before_accepting_while_a_manual_dub_runs(self):
        jobs = FakeJobs({})
        jobs.running = True
        with self.assertRaises(DubBusy):
            QuickDubs(jobs, lambda _: {"revision": 0}).start("u", {"dialects": ["saudi"]})

    def test_a_transcript_that_cannot_be_prepared_fails_every_dialect_with_the_reason(self):
        def prepare(_):
            raise DubError("Dialogue analysis failed.")

        snapshot = self.run_quick(FakeJobs({}), ["saudi", "egyptian"], prepare)

        self.assertEqual(snapshot["step"], "failed")
        self.assertEqual(snapshot["error"], "Dialogue analysis failed.")
        self.assertEqual({run["step"] for run in snapshot["dialects"]}, {"failed"})

    def test_requests_need_known_dialects_and_one_run_per_video(self):
        quick = QuickDubs(FakeJobs({}), lambda _: time.sleep(0.2) or {"revision": 0}, poll_seconds=0)
        for bad in ({}, {"dialects": []}, {"dialects": ["french"]}, {"dialects": ["saudi", "saudi"]}):
            with self.assertRaises(DubError):
                quick.start("u", bad)
        quick.start("u", {"dialects": ["saudi"]})
        with self.assertRaises(DubError) as busy:
            quick.start("u", {"dialects": ["saudi"]})
        self.assertEqual(busy.exception.status, HTTPStatus.CONFLICT)

    def test_snapshot_exposes_read_only_speakers_and_script_lines(self):
        review = review_with([
            {"speakerId": "speaker-1", "start": 0.5, "end": 2.25, "text": "Hello there."},
            {"speakerId": "speaker-2", "start": 2.5, "end": 4.0, "text": "Welcome!"},
        ])
        review["revision"] = 5
        translated = [
            {"turnId": "turn-1", "speakerId": "speaker-1", "speaker": "Speaker 1",
             "start": 0.5, "end": 2.25, "english": "Hello there.", "arabic": "أهلاً بيك."},
            {"turnId": "turn-2", "speakerId": "speaker-2", "speaker": "Speaker 2",
             "start": 2.5, "end": 4.0, "english": "Welcome!", "arabic": "أهلاً وسهلاً!"},
        ]
        jobs = FakeJobs({
            "egyptian": [
                {"stage": "adapting"},
                {"stage": "voice", "script": translated},
                dict(done("egyptian"), script=translated),
            ]
        })

        snapshot = self.run_quick(jobs, ["egyptian"], prepare=lambda _: review)

        self.assertEqual(snapshot["speakers"], review["speakers"])
        self.assertEqual(snapshot["script"], [
            {"turnId": "turn-1", "speakerId": "speaker-1", "speaker": "Speaker 1",
             "start": 0.5, "end": 2.25, "english": "Hello there."},
            {"turnId": "turn-2", "speakerId": "speaker-2", "speaker": "Speaker 2",
             "start": 2.5, "end": 4.0, "english": "Welcome!"},
        ])
        self.assertEqual(snapshot["dialects"][0]["script"], translated)


if __name__ == "__main__":
    unittest.main()
