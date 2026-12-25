from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import analyze, campplus, speaker_check
from app.dialect.adapt import translation_context
from app.dialect.names import valid_names
from app.review import apply_edit, make_review
from app.voice.genders import classify_speakers


NO_HIDDEN_VOICE = SimpleNamespace(recover=None, hidden_channel=lambda start, end: None)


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
        load = Mock(side_effect=FileNotFoundError("campplus_cn_common.bin is not cached"))
        with self.assertLogs("speaker_check", "WARNING") as logs:
            embeddings = speaker_check.embed_turns(draft()["turns"], np.zeros(88000), load,
                                                   sample_rate=analyze.SAMPLE_RATE)
        self.assertIsNone(embeddings)
        self.assertEqual(logs.output, ["WARNING:speaker_check:Speaker check skipped: the voice model could not load: "
                                       "campplus_cn_common.bin is not cached"])

    def test_encode_error_preserves_draft(self):
        review = draft()
        encode = Mock(side_effect=ValueError("invalid embedding"))
        with (patch.object(campplus, "load_embedder", return_value=encode),
              self.assertLogs("speaker_check", "WARNING") as logs):
            analyze.check_voices(review, np.zeros(88000), NO_HIDDEN_VOICE, Path("seed-vc"))
        self.assertEqual(logs.output, ["WARNING:speaker_check:Speaker check skipped: "
                                       "the voice model could not embed this audio: invalid embedding"])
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
              patch.object(analyze, "diarize", return_value=([], [], [], NO_HIDDEN_VOICE)),
              patch.object(analyze, "load_recognizer"),
              patch.object(analyze, "transcribe_words"),
              patch.object(analyze, "make_draft", return_value=review),
              self.assertLogs("speaker_check", "WARNING")):
            opened.return_value.__enter__.return_value = audio
            self.assertEqual(analyze.analyze("unused.wav", "unused", Path("seed-vc")), draft())

    def test_review_consumers_and_undo(self):
        original = draft(1.5)
        original["turns"][0]["overlap"] = False
        signal = np.zeros(88000)
        signal[:24000] = 1
        speaker_check.record_checks(original, speaker_check.speaker_checks(
            original["turns"], {"judge": [0, 1], "own": [1, 0], "other": [0, 1]}))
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
