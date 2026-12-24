import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.dialect.adapt import adapt, review_line
from app.dialect.local import jais_batches, translate
from app.dialect.manifest import read_manifest, write_manifest


REVIEW = {
    "version": 1, "sourceId": "5" * 64, "revision": 2, "approved": True,
    "speakers": [{"id": "speaker-1"}, {"id": "speaker-2"}],
    "turns": [
        {"id": "turn-1", "speakerId": "speaker-1", "start": 0.2, "end": 1.4,
         "overlap": False, "text": "Where did it go?"},
        {"id": "turn-2", "speakerId": "speaker-2", "start": 1.4, "end": 2.8,
         "overlap": True, "text": "Under the bench."},
    ],
}

DIALECT_LINES = {
    "palestinian": ["وين راح؟", "تحت الدكة."],
    "egyptian": ["راح فين؟", "تحت الدكة."],
    "saudi": ["وين راح؟", "تحت الدكّة."],
}


def without_shortening(test):
    """Isolate the translation chain; the one shorter-wording retry is proven in test_pacing."""
    patcher = patch("app.dialect.adapt.overlong", return_value=[])
    patcher.start()
    test.addCleanup(patcher.stop)


class DialectTest(unittest.TestCase):
    def test_all_dialects_keep_context_and_ids_through_retry(self):
        for dialect, translations in DIALECT_LINES.items():
            with self.subTest(dialect=dialect):
                def translator(target_dialect, context, targets):
                    self.assertEqual(dialect, target_dialect)
                    self.assertEqual([line["text"] for line in context], ["Where did it go?", "Under the bench."])
                    return {turn_id: {"text": translations[int(turn_id[-1])-1], "uncertain": False}
                            for turn_id in targets}

                first = adapt(REVIEW, dialect, translator)
                retried = adapt(REVIEW, dialect, translator, previous=first, retry=["turn-2"])
                self.assertEqual(first, retried)
                self.assertEqual(first["dialect"], dialect)
                self.assertEqual(first["reviewRevision"], 2)
                self.assertEqual(first["lines"][0]["text"], translations[0])
                self.assertEqual(first["lines"][1], {
                    "turnId": "turn-2", "speakerId": "speaker-2", "start": 1.4,
                    "end": 2.8, "overlap": True, "text": translations[1], "issues": [],
                })
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "adapted.json"
                    write_manifest(path, retried, REVIEW, dialect)
                    self.assertEqual(read_manifest(path, REVIEW, dialect), retried)
                    path.write_text(json.dumps({**retried, "reviewRevision": 1}))
                    with self.assertRaises(ValueError):
                        read_manifest(path, REVIEW, dialect)
                    path.write_text('{"version":0,' + json.dumps(retried)[1:])
                    with self.assertRaisesRegex(ValueError, "field is repeated"):
                        read_manifest(path, REVIEW, dialect)

    def test_flags_unusable_lines_and_preserves_manual_edit(self):
        def translator(dialect, context, targets):
            return {"turn-1": {"text": "هذي جملة طويلة جدا وما تلحق تنقال بهذا الوقت", "uncertain": True}}

        manifest = adapt(REVIEW, "saudi", translator)
        self.assertEqual(manifest["lines"][0]["issues"], ["overlong", "uncertain"])
        self.assertEqual(manifest["lines"][1]["issues"], ["missing"])
        reviewed = review_line(manifest, REVIEW, "turn-1", "وين راح؟")
        self.assertEqual(reviewed["lines"][0]["issues"], [])
        self.assertEqual(reviewed["lines"][1], manifest["lines"][1])
        self.assertIn("overlong", manifest["lines"][0]["issues"])

    def test_confirming_a_long_line_leaves_the_real_fit_to_the_voice_stage(self):
        manifest = adapt(REVIEW, "saudi", lambda *_: {})
        long_text = "هذي جملة طويلة جدا وما تلحق تنقال بهذا الوقت"
        reviewed = review_line(manifest, REVIEW, "turn-1", long_text)
        self.assertEqual(reviewed["lines"][0]["issues"], [])

    def test_retry_changes_only_requested_lines_and_rejects_a_changed_cue(self):
        manifest = adapt(REVIEW, "palestinian", lambda _dialect, _context, _targets: {})
        first = review_line(manifest, REVIEW, "turn-1", "وين راح؟")

        def translator(_dialect, _context, targets):
            self.assertEqual(targets, ["turn-2"])
            return {"turn-1": {"text": "وينك؟", "uncertain": False},
                    "turn-2": {"text": "تحت الدكة.", "uncertain": False}}

        updated = adapt(REVIEW, "palestinian", translator, previous=first, retry=["turn-2"])
        self.assertEqual(updated["lines"][0], first["lines"][0])
        self.assertEqual(updated["lines"][1]["text"], "تحت الدكة.")
        updated["lines"][1]["end"] = 3.0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "adapted.json"
            with self.assertRaises(ValueError):
                write_manifest(path, updated, REVIEW, "palestinian")
            self.assertFalse(path.exists())

    def test_flags_repeated_filler_even_when_model_claims_confidence(self):
        def translator(_dialect, _context, _targets):
            return {"turn-1": {"text": "بس، بس بس وين؟", "uncertain": False}}

        manifest = adapt(REVIEW, "palestinian", translator)
        self.assertEqual(manifest["lines"][0]["issues"], ["uncertain"])

    def test_local_model_cannot_confirm_its_own_wording(self):
        with patch("app.dialect.local.build_opener") as build_opener:
            response = build_opener.return_value.open.return_value.__enter__.return_value
            response.read.return_value = json.dumps({
                "done_reason": "stop", "message": {"content": json.dumps({
                    "lines": [
                        {"id": "turn-1", "text": "وين راح؟", "uncertain": False},
                        {"id": "turn-2", "text": "تحت الدكة.", "uncertain": False},
                    ],
                })},
            })
            manifest = adapt(REVIEW, "palestinian", lambda *args: translate(*args, model="qwen3:4b-instruct"))
        self.assertEqual([line["issues"] for line in manifest["lines"]], [["uncertain"], ["uncertain"]])
        confirmed = review_line(manifest, REVIEW, "turn-1", "وين راح؟")
        self.assertEqual(confirmed["lines"][0]["issues"], [])
        self.assertEqual(confirmed["lines"][1]["issues"], ["uncertain"])

    def test_translate_rejects_duplicate_and_missing_ids_through_the_response_path(self):
        context = [
            {"id": "turn-1", "speakerId": "a", "text": "hello", "seconds": 1.0, "characterBudget": 15},
            {"id": "turn-2", "speakerId": "a", "text": "world", "seconds": 1.0, "characterBudget": 15},
        ]
        duplicate = {"done_reason": "stop", "response": json.dumps({"lines": [
            {"id": "turn-1", "text": "طيب"}, {"id": "turn-1", "text": "تمام"}]})}
        missing = {"done_reason": "stop", "response": json.dumps({"lines": [
            {"id": "turn-1", "text": "طيب"}]})}
        for answer in (duplicate, missing):
            with self.subTest(answer=answer):
                with patch("app.dialect.local.request_ollama", return_value=answer):
                    with self.assertRaisesRegex(ValueError, "invalid dialogue"):
                        translate("egyptian", context, ["turn-1", "turn-2"])

    def test_default_jais_uses_scene_context_and_keeps_drafts_unconfirmed(self):
        with patch("app.dialect.local.build_opener") as build_opener:
            opener = build_opener.return_value
            response = opener.open.return_value.__enter__.return_value
            response.read.return_value = json.dumps({
                "done_reason": "stop", "response": json.dumps({
                    "lines": [{"id": "turn-2", "text": "تحت الدكة."}],
                }),
            })
            first = adapt(REVIEW, "saudi", lambda *_: {})
            retried = adapt(REVIEW, "saudi", translate, previous=first, retry=["turn-2"])

        request = opener.open.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
        self.assertEqual(payload["model"], "hf.co/IFM/Jais-3-7B-GGUF:Q4_K_M")
        self.assertTrue(payload["raw"])
        self.assertIn("light Najdi register", payload["prompt"])
        self.assertIn('"targets": ["turn-2"]', payload["prompt"])
        self.assertIn("Where did it go?", payload["prompt"])
        self.assertEqual(retried["lines"][0], first["lines"][0])
        self.assertEqual(retried["lines"][1]["text"], "تحت الدكة.")
        self.assertEqual(retried["lines"][1]["issues"], ["uncertain"])


class JaisBatchTest(unittest.TestCase):
    context = [
        {"id": f"turn-{i}", "speakerId": speaker, "text": text}
        for i, (speaker, text) in enumerate([
            ("a", "Are you coming?"),
            ("b", "Wait."),
            ("a", "Tell Dr."),
            ("a", "Morris I'll be there"),
            ("a", "as soon as I can."),
            ("b", "I'll let him know."),
        ], 1)
    ]

    def test_batches_keep_sentence_fragments_together_and_speakers_separate(self):
        ids = [row["id"] for row in self.context]
        batches = list(jais_batches(self.context, ids, max_turns=4))
        self.assertEqual([targets for _, targets in batches], [ids[:2], ids[2:]])
        self.assertEqual(batches[0][0], self.context[:5])
        self.assertEqual(batches[1][0], self.context[1:])

    def test_dotted_abbreviations_and_ellipses_do_not_end_a_sentence_at_a_boundary(self):
        rows = [{"id": f"turn-{i}", "speakerId": "a", "text": text}
                for i, text in enumerate(["Wait.", "Listen.", "Look.", "Meet me at 5 p.m.", "tomorrow."], 1)]
        ids = [row["id"] for row in rows]
        batches = list(jais_batches(rows, ids, max_turns=4))
        self.assertEqual([targets for _, targets in batches], [ids[:3], ids[3:]])

        ellipsis = [{"id": f"turn-{i}", "speakerId": "a", "text": text}
                    for i, text in enumerate(["It was", "so quiet...", "and then", "it started."], 1)]
        ellipsis_ids = [row["id"] for row in ellipsis]
        self.assertEqual([targets for _, targets in jais_batches(ellipsis, ellipsis_ids)], [ellipsis_ids])

    def test_unicode_and_ascii_ellipses_continue_a_sentence_at_a_batch_boundary(self):
        texts = ["Wait.", "Listen.", "Look.", "It was so quiet{}", "and then it started."]
        for mark in ("…", "..."):
            with self.subTest(mark=mark):
                rows = [{"id": f"turn-{i}", "speakerId": "a", "text": text.format(mark)}
                        for i, text in enumerate(texts, 1)]
                ids = [row["id"] for row in rows]
                batches = list(jais_batches(rows, ids))
                self.assertEqual([targets for _, targets in batches], [ids[:3], ids[3:]])

    def test_a_lowercase_or_ellipsis_continuation_keeps_a_sentence_in_one_batch(self):
        prefixes = ["Wait.", "Listen.", "Look."]
        continuations = [
            ("I grew up near Mt.", "Rainier in Washington."),
            ("I worked at Acme Inc.", "before I moved."),
            ("It was so quiet . . .", "and then it started."),
            ("It was so quiet…", "and then it started."),
        ]
        for first, second in continuations:
            with self.subTest(continuation=(first, second)):
                rows = [{"id": f"turn-{i}", "speakerId": "a", "text": text}
                        for i, text in enumerate(prefixes + [first, second], 1)]
                ids = [row["id"] for row in rows]
                batches = list(jais_batches(rows, ids))
                self.assertEqual([targets for _, targets in batches], [ids[:3], ids[3:]])

    def test_a_capitalised_next_cue_still_ends_a_sentence(self):
        rows = [{"id": f"turn-{i}", "speakerId": "a", "text": text}
                for i, text in enumerate(["Wait.", "Listen.", "Look.", "Wait.", "Listen."], 1)]
        ids = [row["id"] for row in rows]
        batches = list(jais_batches(rows, ids))
        self.assertEqual([targets for _, targets in batches], [ids[:4], ids[4:]])

    def test_a_sentence_longer_than_the_cap_bounds_targets_and_keeps_the_sentence_in_context(self):
        rows = [{"id": f"turn-{i}", "speakerId": "a", "text": text}
                for i, text in enumerate(["I thought", "we could", "go out", "and get", "some coffee."], 1)]
        ids = [row["id"] for row in rows]
        batches = list(jais_batches(rows, ids))
        self.assertTrue(all(len(targets) <= 4 for _, targets in batches))
        self.assertEqual([targets for _, targets in batches], [ids[:4], ids[4:]])
        sentence = {row["id"] for row in rows}
        for scene, _targets in batches:
            self.assertTrue(sentence.issubset({row["id"] for row in scene}))

    def test_retry_retains_sentence_context_without_requesting_unselected_lines(self):
        batches = list(jais_batches(self.context, ["turn-4"]))
        self.assertEqual(batches, [(self.context[1:], ["turn-4"])])

    def test_batch_failure_preserves_completed_targets_for_fallback(self):
        ids = [row["id"] for row in self.context]
        completed = {id_: {"text": "طيب.", "uncertain": True} for id_ in ids[:2]}
        with patch("app.dialect.local.translate_jais_batch", side_effect=[completed, ValueError("timeout")]) as batch:
            with self.assertLogs(level="WARNING"):
                output = translate("egyptian", self.context, ids)
        self.assertEqual(output, completed)
        self.assertEqual(batch.call_args_list[0].args[2], ids[:2])
        self.assertEqual(batch.call_args_list[1].args[2], ids[2:])


class TranslationFallbackTest(unittest.TestCase):
    def setUp(self):
        without_shortening(self)

    def test_only_flagged_lines_go_to_the_next_model_until_clean(self):
        from app.dialect.adapt import adapt_with_fallback
        seen = []

        def model(lines):
            def translate(dialect, context, targets):
                seen.append(list(targets))
                return {turn_id: lines[turn_id] for turn_id in targets if turn_id in lines}
            return translate

        first = model({"turn-1": {"text": "وين راح؟", "uncertain": False}, "turn-2": {"text": "under", "uncertain": False}})
        second = model({"turn-2": {"text": "تحت الدكة.", "uncertain": False}})
        third = model({})
        result = adapt_with_fallback(REVIEW, "saudi", [("a", first), ("b", second), ("c", third)])
        self.assertEqual(seen, [["turn-1", "turn-2"], ["turn-2"]])
        self.assertEqual([line["text"] for line in result["lines"]], ["وين راح؟", "تحت الدكة."])
        self.assertEqual([line["issues"] for line in result["lines"]], [[], []])

    def test_a_flagged_result_keeps_the_earlier_line_and_a_broken_model_is_skipped(self):
        from app.dialect.adapt import adapt_with_fallback

        def broken(*_):
            raise ValueError("Local Ollama could not answer.")

        first = lambda d, c, targets: {"turn-1": {"text": "وين راح؟", "uncertain": True}}
        later = lambda d, c, targets: {"turn-1": {"text": "wrong", "uncertain": False},
                                       "turn-2": {"text": "تحت الدكة.", "uncertain": True}}
        result = adapt_with_fallback(REVIEW, "saudi", [("x", broken), ("a", first), ("b", later)])
        self.assertEqual(result["lines"][0]["text"], "وين راح؟")
        self.assertEqual(result["lines"][0]["issues"], ["uncertain"])
        # Text beats a missing line even when it is still flagged.
        self.assertEqual((result["lines"][1]["text"], result["lines"][1]["issues"]), ("تحت الدكة.", ["uncertain"]))

    def test_every_model_failing_raises(self):
        from app.dialect.adapt import adapt_with_fallback

        def broken(*_):
            raise ValueError("Local Ollama could not answer.")

        with self.assertRaisesRegex(ValueError, "Ollama"):
            adapt_with_fallback(REVIEW, "saudi", [("a", broken), ("b", broken)])


class NeighbourWordsTest(unittest.TestCase):
    """A line translates only its own words, never its neighbour's (#123)."""

    def setUp(self):
        without_shortening(self)

    def review(self, *texts):
        return {**REVIEW, "turns": [
            {"id": f"turn-{i}", "speakerId": f"speaker-{2 - i % 2}", "start": i - 1.0, "end": float(i),
             "overlap": False, "text": text} for i, text in enumerate(texts, 1)]}

    def run_chain(self, review, *models):
        from app.dialect.adapt import adapt_with_fallback
        seen, logged = [], []

        def model(lines):
            def translate(dialect, context, targets):
                seen.append(list(targets))
                return {turn_id: {"text": lines[turn_id], "uncertain": False} for turn_id in targets if turn_id in lines}
            return translate

        result = adapt_with_fallback(review, "egyptian", [(str(i), model(lines)) for i, lines in enumerate(models)],
                                     log=logged.append)
        return [line["text"] for line in result["lines"]], seen, logged

    def test_line_holding_its_neighbours_translation_is_retried(self):
        review = self.review("I would like eight", "pumpkin stars, please.")
        texts, seen, _ = self.run_chain(
            review,
            {"turn-1": "عايز تمانية نجوم القرع، لو سمحت.", "turn-2": "نجوم القرع، لو سمحت."},
            {"turn-1": "عايز تمانية"})
        self.assertEqual(seen, [["turn-1", "turn-2"], ["turn-1"]])
        self.assertEqual(texts, ["عايز تمانية", "نجوم القرع، لو سمحت."])

    def test_line_copying_its_neighbour_is_retried(self):
        review = self.review("Where did it go?", "Under the bench, I think.")
        texts, seen, _ = self.run_chain(
            review,
            {"turn-1": "تحت الدكة، على ما أظن.", "turn-2": "تحت الدكة، على ما أظن."},
            {"turn-1": "راح فين؟", "turn-2": "تحت الدكة، على ما أظن."})
        self.assertEqual(seen, [["turn-1", "turn-2"], ["turn-1", "turn-2"]])
        self.assertEqual(texts, ["راح فين؟", "تحت الدكة، على ما أظن."])

    def test_short_echo_is_not_retried(self):
        review = self.review("No way.", "No, not under the bench.")
        texts, seen, _ = self.run_chain(review, {"turn-1": "لا، لا.", "turn-2": "لا، لا. مش تحت الدكة."},
                                        {"turn-1": "wrong", "turn-2": "wrong"})
        self.assertEqual(seen, [["turn-1", "turn-2"]])
        self.assertEqual(texts, ["لا، لا.", "لا، لا. مش تحت الدكة."])

    def test_quoting_less_than_half_of_a_neighbour_is_not_retried(self):
        review = self.review("I bought fresh meat at the big market next to the house today.",
                             "Fresh meat from the market? Where exactly in this town, man?")
        lines = {"turn-1": "اشتريت لحمة طازة من السوق الكبير اللي جنب البيت النهارده.",
                 "turn-2": "لحمة طازة من السوق؟ يعني فين بالظبط يا عم في البلد دي؟"}
        texts, seen, _ = self.run_chain(review, lines, {"turn-1": "wrong", "turn-2": "wrong"})
        self.assertEqual(seen, [["turn-1", "turn-2"]])
        self.assertEqual(texts, list(lines.values()))

    def test_echo_the_english_already_has_is_not_retried(self):
        review = self.review("Eight pumpkin stars?", "Eight pumpkin stars, yes.")
        texts, seen, _ = self.run_chain(review, {"turn-1": "تمن نجوم قرع؟", "turn-2": "تمن نجوم قرع، أيوه."},
                                        {"turn-1": "wrong", "turn-2": "wrong"})
        self.assertEqual(seen, [["turn-1", "turn-2"]])
        self.assertEqual(texts, ["تمن نجوم قرع؟", "تمن نجوم قرع، أيوه."])

    def test_clean_manifest_is_untouched(self):
        clean = {"turn-1": "راح فين؟", "turn-2": "تحت الدكة."}
        texts, seen, logged = self.run_chain(REVIEW, clean, {"turn-1": "wrong", "turn-2": "wrong"})
        self.assertEqual(seen, [["turn-1", "turn-2"]])
        self.assertEqual(texts, list(clean.values()))
        self.assertEqual(logged, [])

    def test_line_that_still_borrows_after_every_model_is_kept_and_logged(self):
        review = self.review("I would like eight", "pumpkin stars, please.")
        borrowed = {"turn-1": "عايز تمانية نجوم القرع، لو سمحت.", "turn-2": "نجوم القرع، لو سمحت."}
        texts, seen, logged = self.run_chain(review, borrowed, {"turn-1": borrowed["turn-1"]})
        self.assertEqual(seen, [["turn-1", "turn-2"], ["turn-1"]])
        self.assertEqual(texts, list(borrowed.values()))
        self.assertIn("Line turn-1 still repeats a neighbouring line's words in every model.", logged)


class TruncatedTransportTest(unittest.TestCase):
    def setUp(self):
        without_shortening(self)

    review = {
        "version": 1, "sourceId": "5" * 64, "revision": 2, "approved": True,
        "speakers": [{"id": "speaker-1"}],
        "turns": [
            {"id": f"turn-{i}", "speakerId": "speaker-1", "start": i - 1, "end": i,
             "overlap": False, "text": "Yes."}
            for i in range(1, 6)
        ],
    }

    class _Response:
        def __init__(self, reads):
            self._reads = list(reads)
            self._count = 0

        def read(self, *_):
            value = self._reads[self._count]
            self._count += 1
            if isinstance(value, Exception):
                raise value
            return value

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class _Opener:
        def __init__(self, sequences):
            self._sequences = iter(sequences)

        def open(self, _request, timeout=None):
            return TruncatedTransportTest._Response(next(self._sequences))

    def test_a_truncated_later_response_keeps_completed_batches_for_fallback(self):
        import http.client
        from app.dialect.adapt import adapt_with_fallback
        from app.dialect.local import translate

        completed = json.dumps({"done_reason": "stop", "response": json.dumps({"lines": [
            {"id": f"turn-{i}", "text": "نعم."} for i in range(1, 5)]})}).encode()
        sequences = [[completed], [http.client.IncompleteRead(b"{", 20)]]
        seen = []

        def fallback(_dialect, _context, targets):
            seen.append(list(targets))
            return {turn_id: {"text": "بديل.", "uncertain": False} for turn_id in targets}

        with patch("app.dialect.local.build_opener", return_value=self._Opener(sequences)):
            result = adapt_with_fallback(self.review, "saudi", [("jais", translate), ("fb", fallback)])

        self.assertEqual(seen, [["turn-5"]])
        self.assertEqual([line["text"] for line in result["lines"]], ["نعم."] * 4 + ["بديل."])


class TranslationChainThroughStagesTest(unittest.TestCase):
    def setUp(self):
        without_shortening(self)

    def ollama(self, replies):
        def request(endpoint, payload):
            text = replies[payload["model"]]
            wanted = json.loads(payload["messages"][-1]["content"])["targets"] if "messages" in payload \
                else None
            if wanted is None:
                body = json.dumps({"lines": [{"id": "turn-1", "text": text[0]}, {"id": "turn-2", "text": text[1]}]})
            else:
                body = json.dumps({"lines": [{"id": turn_id, "text": text[int(turn_id[-1]) - 1]}
                                             for turn_id in wanted]})
            key = "response" if endpoint == "generate" else "message"
            return {"done_reason": "stop", key: body if key == "response" else {"content": body}}
        return request

    def test_qwen_repairs_an_english_jais_line_and_review_flags_stay(self):
        from app.dialect.local import DEFAULT_MODEL, QWEN35_MODEL
        from app.dub_jobs import LocalStages
        replies = {DEFAULT_MODEL: ("وين راح؟", "under"), QWEN35_MODEL: ("x", "تحت الدكة.")}
        with patch("app.dialect.local.request_ollama", side_effect=self.ollama(replies)), \
                patch("app.dialect.local.translate_arat5", side_effect=AssertionError("not needed")):
            result = LocalStages(Path("/x"), "omnivoice", Path("/x"), None).adapt(REVIEW, "saudi")
        self.assertEqual([line["text"] for line in result["lines"]], ["وين راح؟", "تحت الدكة."])
        self.assertTrue(all("uncertain" in line["issues"] for line in result["lines"]))

    def test_an_arat5_runtime_error_keeps_the_earlier_draft(self):
        from app.dialect.local import DEFAULT_MODEL, QWEN35_MODEL
        from app.dub_jobs import LocalStages
        replies = {DEFAULT_MODEL: ("وين راح؟", "under"), QWEN35_MODEL: ("x", "under")}
        with patch("app.dialect.local.request_ollama", side_effect=self.ollama(replies)), \
                patch("app.dialect.local.translate_arat5", side_effect=RuntimeError("weights")):
            result = LocalStages(Path("/x"), "omnivoice", Path("/x"), None).adapt(REVIEW, "saudi")
        self.assertEqual([line["text"] for line in result["lines"]], ["وين راح؟", "under"])

    def test_a_partial_qwen_response_keeps_its_usable_line_for_the_next_model(self):
        from app.dialect.local import DEFAULT_MODEL
        from app.dub_jobs import LocalStages

        def request(endpoint, payload):
            if payload["model"] == DEFAULT_MODEL:
                raise ValueError("Local Ollama could not answer.")
            body = json.dumps({"lines": [{"id": "turn-1", "text": "راح فين؟"}]})
            return {"done_reason": "stop", "message": {"content": body}}

        seen = []

        def arat5(_dialect, _context, targets):
            seen.append(list(targets))
            return {turn_id: {"text": "تحت الدكة.", "uncertain": True} for turn_id in targets}

        with patch("app.dialect.local.request_ollama", side_effect=request), \
                patch("app.dub_jobs.ask_model_for_names", side_effect=ValueError("names unavailable")), \
                patch("app.dialect.local.translate_arat5", side_effect=arat5):
            result = LocalStages(Path("/x"), "omnivoice", Path("/x"), None).adapt(REVIEW, "saudi")
        self.assertEqual(seen, [["turn-2"]])
        self.assertEqual([line["text"] for line in result["lines"]], ["راح فين؟", "تحت الدكة."])

    def test_a_qwen_reply_with_a_context_id_keeps_its_usable_requested_lines(self):
        from app.dialect.local import DEFAULT_MODEL, QWEN35_MODEL
        from app.dub_jobs import LocalStages
        review = {
            "version": 1, "sourceId": "5" * 64, "revision": 2, "approved": True,
            "speakers": [{"id": "speaker-1"}],
            "turns": [
                {"id": f"turn-{i}", "speakerId": "speaker-1", "start": i - 1, "end": i,
                 "overlap": False, "text": "Yes."}
                for i in range(1, 7)
            ],
        }
        jais_calls = []

        def request(endpoint, payload):
            if payload["model"] == DEFAULT_MODEL:
                jais_calls.append(payload)
                if len(jais_calls) == 1:
                    body = json.dumps({"lines": [{"id": f"turn-{i}", "text": "نعم."} for i in range(1, 5)]})
                    return {"done_reason": "stop", "response": body}
                raise ValueError("Local Ollama could not answer.")
            body = json.dumps({"lines": [
                {"id": "turn-4", "text": "تمام."}, {"id": "turn-5", "text": "أيوه."}]})
            return {"done_reason": "stop", "message": {"content": body}}

        seen = []

        def arat5(_dialect, _context, targets):
            seen.append(list(targets))
            raise ValueError("Local Ollama could not answer.")

        with patch("app.dialect.local.request_ollama", side_effect=request), \
                patch("app.dub_jobs.ask_model_for_names", side_effect=ValueError("names unavailable")), \
                patch("app.dialect.local.translate_arat5", side_effect=arat5):
            result = LocalStages(Path("/x"), "omnivoice", Path("/x"), None).adapt(review, "saudi")
        self.assertEqual(seen, [["turn-6"]])
        self.assertEqual([line["text"] for line in result["lines"]],
                         ["نعم.", "نعم.", "نعم.", "نعم.", "أيوه.", None])


class RepeatedDialogueTest(unittest.TestCase):
    def test_go_go_go_is_dialogue_and_a_long_loop_is_a_failure(self):
        from app.dialect.adapt import mechanical_failure
        self.assertFalse(mechanical_failure("يلا، يلا، يلا!"))
        self.assertTrue(mechanical_failure("يلا يلا يلا يلا يلا"))

    def test_confirming_a_deliberate_repeat_clears_its_flag(self):
        manifest = adapt(REVIEW, "egyptian", lambda *_: {"turn-1": {"text": "يلا، يلا، يلا!", "uncertain": False}})
        self.assertIn("uncertain", manifest["lines"][0]["issues"])
        self.assertEqual(review_line(manifest, REVIEW, "turn-1", "يلا، يلا، يلا!")["lines"][0]["issues"], [])
