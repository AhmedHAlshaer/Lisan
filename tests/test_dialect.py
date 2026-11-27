import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.dialect.adapt import adapt, review_line
from app.dialect.local import translate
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
