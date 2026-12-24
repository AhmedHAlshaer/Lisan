from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import analyze, speaker_check
from app.dialect.adapt import translation_context
from app.dialect.names import valid_names
from app.review import apply_edit, make_review
from app.voice.genders import classify_speakers


def draft(long=1):
    return {"speakers": [{"id": s, "name": s} for s in ("a", "b")], "turns": [
        {"id": "judge", "speakerId": "a", "start": 0, "end": long,
         "text": "Hello, Frank.", "overlap": True},
        {"id": "own", "speakerId": "a", "start": 2, "end": 3.5, "text": "Yes."},
        {"id": "other", "speakerId": "b", "start": 4, "end": 5.5, "text": "Right."},
    ]}


def scores(review, judge):
    return speaker_check.score_turns(review["turns"], {
        "judge": judge, "own": [1, 0], "other": [0, 1],
    })


class SpeakerCheckTests(unittest.TestCase):
    def test_move_even_if_overlapping(self):
        self.assertEqual(scores(draft(), [0, 1])[0], {
            "turnId": "judge", "from": "a", "to": "b",
            "ownScore": 0, "otherScore": 1, "kind": "move",
        })

    def test_note(self):
        self.assertEqual(scores(draft(), [0.65, 0.75])[0]["kind"], "note")

    def test_no_anchor_left(self):
        review = draft(1.5)
        del review["turns"][1]
        self.assertEqual(scores(review, [0, 1]), [])

    def test_leave_one_out(self):
        review = draft(1.5)
        hit, = scores(review, [0.65, 0.80])
        self.assertAlmostEqual(hit["ownScore"], 0.65 / np.hypot(0.65, 0.80))
        self.assertEqual(hit["kind"], "note")

    def test_missing_model_skips(self):
        review = draft()
        with tempfile.TemporaryDirectory() as cache:
            cached = Mock(return_value=cache)
            with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=cached)}):
                with self.assertLogs("speaker_check", "WARNING") as logs:
                    speaker_check.check_speakers(review, np.zeros(88000), cache, sample_rate=analyze.SAMPLE_RATE)
            self.assertTrue(cached.call_args.kwargs["local_files_only"])
        self.assertIn("missing hyperparams.yaml", logs.output[0])
        self.assertEqual(review, draft())

    def test_runtime_uses_readme_snapshot_patterns(self):
        readme = Path(__file__).resolve().parents[1] / "README.md"
        command = readme.read_text().split('"$ANALYSIS_PYTHON" -c \'\n', 1)[1]
        setup = command.split("\n' ", 1)[0]
        cached = Mock()
        with tempfile.TemporaryDirectory() as cache, patch.dict(
            sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=cached)}
        ):
            with patch.object(sys, "argv", ["-c", cache]):
                exec(setup, {})
            setup_args = cached.call_args
            cached.return_value = cache
            with self.assertRaises(FileNotFoundError):
                speaker_check.load_encoder(cache)
            self.assertEqual(cached.call_args.args, setup_args.args)
            self.assertEqual(cached.call_args.kwargs, {
                **setup_args.kwargs, "local_files_only": True,
            })
            self.assertIs(setup_args.kwargs["allow_patterns"], speaker_check.MODEL_FILES)

    def test_encode_error_preserves_draft(self):
        review = draft()
        encode = Mock(side_effect=ValueError("invalid embedding"))
        with (patch.object(speaker_check, "load_encoder", return_value=encode),
              self.assertLogs("speaker_check", "WARNING") as logs):
            speaker_check.check_speakers(review, np.zeros(88000), "unused", sample_rate=analyze.SAMPLE_RATE)
        self.assertIn("invalid embedding", logs.output[0])
        self.assertEqual(review, draft())

    def test_analysis_audio_format_does_not_depend_on_speaker_check(self):
        self.assertEqual(analyze.SAMPLE_RATE, 16000)
        self.assertNotIn("SAMPLE_RATE", vars(speaker_check))

    def test_analysis_continues_when_package_is_missing(self):
        review = draft()
        audio = Mock()
        audio.getnchannels.return_value = 1
        audio.getframerate.return_value = 16000
        audio.getsampwidth.return_value = 2
        audio.readframes.return_value = bytes(176000)
        with (patch.dict(sys.modules, {"torch": Mock(), "huggingface_hub": None}),
              patch.object(analyze.wave, "open") as opened,
              patch.object(analyze, "diarize", return_value=([], [], [], None)),
              patch.object(analyze, "load_recognizer"),
              patch.object(analyze, "transcribe_words"),
              patch.object(analyze, "make_draft", return_value=review),
              self.assertLogs("speaker_check", "WARNING")):
            opened.return_value.__enter__.return_value = audio
            self.assertEqual(analyze.analyze("unused.wav", "unused"), draft())

    def test_review_consumers_and_undo(self):
        original = draft(1.5)
        original["turns"][0]["overlap"] = False
        signal = np.zeros(88000)
        signal[:24000] = 1
        vectors = iter(([0, 1], [1, 0], [0, 1]))
        with patch.object(speaker_check, "load_encoder", return_value=lambda samples: next(vectors)):
            speaker_check.check_speakers(original, signal, "unused", sample_rate=analyze.SAMPLE_RATE)
        review = make_review("source", original)
        self.assertEqual(review["turns"][0]["speakerId"], "b")
        self.assertEqual(review["speakerChecks"][0]["from"], "a")
        self.assertEqual(valid_names([{"name": "Frank"}], review)[0]["name"], "Frank")
        with patch("app.voice.genders.read_mono_pcm16", return_value=(signal, 16000)):
            genders = classify_speakers("unused.wav", review,
                                        lambda samples, _: {"female": 1} if samples[0] else {"male": .2})
        self.assertEqual(genders, {"a": "male", "b": "female"})
        line = next(translation_context(review["turns"], genders))
        self.assertEqual((line["speakerId"], line["speakerGender"], line["text"]),
                         ("b", "female", "Hello, Frank."))
        apply_edit(review, {"turnId": "judge", "speakerId": "a"})
        self.assertEqual(review["turns"][0]["speakerId"], "a")
        self.assertEqual(review["originalDraft"]["turns"][0]["speakerId"], "b")
