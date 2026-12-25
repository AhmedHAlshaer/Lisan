"""Proof for #169: a second voice Sortformer heard but never labelled gets its own speaker."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import analyze, campplus, hidden_speakers, speaker_check
from app.review import apply_edit, make_review
from app.sortformer import FRAME_SECONDS, expected_frames, load_timeline

DURATION = 15
MAIN, HIDDEN, QUIET = 0, 1, 2
SAME_VOICE, OTHER_VOICE = [1.0, 0.0], [0.0, 1.0]
VOICES = {"X": SAME_VOICE, "Y": OTHER_VOICE}
# The reviewer's fixtures: clean two-second turns and a hidden channel averaging 0.28.
FIXTURE_TURN_SECONDS, FIXTURE_GAP_SECONDS, FIXTURE_HIDDEN_LEVEL = 2, 0.5, 0.28


def turn(key, start, end, speaker="speaker-1", **extra):
    return {"id": key, "start": start, "end": end, "text": key, "speakerId": speaker,
            "overlap": False, "speakerSuggested": False, **extra}


def one_speaker_draft(*extra_turns):
    return {"version": 1, "speakers": [{"id": "speaker-1", "name": "Speaker 1"}], "turns": [
        turn("t1", 0, 2), turn("t2", 2.5, 3.5), turn("t3", 4, 6), turn("t4", 6.5, 8), *extra_turns]}


def scores_with(hidden_spans, *, level=0.25, channel=HIDDEN):
    """Sortformer output: channel 0 is the only speaker; `channel` stays below its threshold in `hidden_spans`."""
    frames = np.zeros((expected_frames(DURATION), 4), dtype=np.float32)
    frames[:, MAIN] = 0.8
    for start, end in hidden_spans:
        frames[round(start / FRAME_SECONDS):round(end / FRAME_SECONDS), channel] = level
    _, _, _, scores = load_timeline({"segments": [{"start": 0, "end": 8, "speaker": MAIN}],
                                     "frameScores": frames.ravel().tolist()}, DURATION)
    return scores


def split(draft, scores, voices):
    candidates = hidden_speakers.hidden_candidates(draft["turns"], scores.hidden_channel)
    speaker_check.record_checks(draft, hidden_speakers.hidden_splits(draft, candidates, voices))
    return draft


def fixture(*layout):
    """Clean two-second turns from (speaker, voice, hidden) triples; returns draft, scores, voices."""
    turns, voices, hidden = [], {}, []
    for index, (speaker, voice, heard) in enumerate(layout, 1):
        start = (index - 1) * (FIXTURE_TURN_SECONDS + FIXTURE_GAP_SECONDS)
        turns.append(turn(f"t{index}", start, start + FIXTURE_TURN_SECONDS, speaker))
        voices[f"t{index}"] = VOICES[voice]
        if heard:
            hidden.append((start, start + FIXTURE_TURN_SECONDS))
    speakers = sorted({t["speakerId"] for t in turns})
    draft = {"version": 1, "speakers": [{"id": s, "name": s} for s in speakers], "turns": turns}
    return draft, scores_with(hidden, level=FIXTURE_HIDDEN_LEVEL), voices


def checked(draft, scores, voices):
    """Run both voice checks the way analysis does, with the given embeddings."""
    candidates = hidden_speakers.hidden_candidates(draft["turns"], scores.hidden_channel)
    speaker_check.record_checks(draft, hidden_speakers.voice_checks(draft, candidates, voices))
    return draft


def speakers_of(draft):
    return {t["id"]: t["speakerId"] for t in draft["turns"]}


class HiddenChannelTests(unittest.TestCase):
    def test_timeline_exposes_frame_scores(self):
        scores = scores_with([(2.5, 3.5)])
        self.assertEqual(scores.frames.shape, (expected_frames(DURATION), 4))
        self.assertEqual(scores.labels, {MAIN: "speaker-1"})

    def test_unlabelled_channel_active_in_turn_is_hidden(self):
        scores = scores_with([(2.5, 3.5)])
        self.assertEqual(scores.hidden_channel(2.5, 3.5), HIDDEN)
        self.assertIsNone(scores.hidden_channel(4, 6))

    def test_channel_below_hidden_activity_is_not_hidden(self):
        self.assertIsNone(scores_with([(2.5, 3.5)], level=0.15).hidden_channel(2.5, 3.5))

    def test_labelled_channel_is_never_hidden(self):
        self.assertIsNone(scores_with([(2.5, 3.5)], channel=MAIN, level=0.3).hidden_channel(2.5, 3.5))

    def test_recover_still_works_from_the_same_scores(self):
        scores = scores_with([])
        self.assertEqual(scores.recover(8.5, 9), "speaker-1")
        self.assertIsNone(scores.recover(DURATION + 1, DURATION + 2))


class SplitRuleTests(unittest.TestCase):
    def voices(self, **changes):
        return {"t1": SAME_VOICE, "t2": SAME_VOICE, "t3": SAME_VOICE, "t4": SAME_VOICE, **changes}

    def test_hidden_channel_and_unlike_voice_split(self):
        draft = split(one_speaker_draft(), scores_with([(2.5, 3.5)]), self.voices(t2=OTHER_VOICE))
        self.assertEqual(speakers_of(draft), {"t1": "speaker-1", "t2": "speaker-2",
                                              "t3": "speaker-1", "t4": "speaker-1"})
        self.assertEqual(draft["speakers"][-1], {"id": "speaker-2", "name": "Speaker 2"})

    def test_hidden_channel_alone_does_not_split(self):
        # Cosine 0.6 to the speaker's other turns: inside the measured same-speaker range.
        draft = one_speaker_draft()
        split(draft, scores_with([(2.5, 3.5)]), self.voices(t2=[0.6, 0.8]))
        self.assertEqual(draft, one_speaker_draft())

    def test_unlike_voice_alone_does_not_split(self):
        draft = one_speaker_draft()
        split(draft, scores_with([]), self.voices(t2=OTHER_VOICE))
        self.assertEqual(draft, one_speaker_draft())

    def test_overlapped_and_short_turns_are_untouched(self):
        for changed in ({"overlap": True}, {"end": 2.9}):
            with self.subTest(changed=changed):
                draft = one_speaker_draft()
                draft["turns"][1].update(changed)
                expected = one_speaker_draft()
                expected["turns"][1].update(changed)
                split(draft, scores_with([(2.5, 3.5)]), self.voices(t2=OTHER_VOICE))
                self.assertEqual(draft, expected)

    def test_turns_on_one_hidden_channel_share_one_new_speaker(self):
        draft = one_speaker_draft(turn("t5", 8.2, 9.2))
        split(draft, scores_with([(2.5, 3.5), (8.2, 9.2)]),
              self.voices(t2=OTHER_VOICE, t5=OTHER_VOICE))
        self.assertEqual(speakers_of(draft)["t2"], "speaker-2")
        self.assertEqual(speakers_of(draft)["t5"], "speaker-2")
        self.assertEqual([s["id"] for s in draft["speakers"]], ["speaker-1", "speaker-2"])

    def test_new_speaker_id_skips_taken_ids(self):
        draft = one_speaker_draft()
        draft["speakers"].append({"id": "speaker-2", "name": "Speaker 2"})
        split(draft, scores_with([(2.5, 3.5)]), self.voices(t2=OTHER_VOICE))
        self.assertEqual(speakers_of(draft)["t2"], "speaker-3")

    def test_split_is_recorded_in_speaker_checks(self):
        draft = split(one_speaker_draft(), scores_with([(2.5, 3.5)]), self.voices(t2=OTHER_VOICE))
        self.assertEqual(draft["speakerChecks"], [{"turnId": "t2", "from": "speaker-1", "to": "speaker-2",
                                                   "ownScore": 0.0, "kind": "split"}])

    def test_split_can_be_undone_in_review(self):
        draft = split(one_speaker_draft(), scores_with([(2.5, 3.5)]), self.voices(t2=OTHER_VOICE))
        review = make_review("source", draft)
        check, = review["speakerChecks"]
        apply_edit(review, {"turnId": check["turnId"], "speakerId": check["from"]})
        self.assertEqual(speakers_of(review)["t2"], "speaker-1")
        self.assertEqual(speakers_of(review["originalDraft"])["t2"], "speaker-2")


class LeaveOneOutTests(unittest.TestCase):
    """Review finding 1: each candidate is compared with ALL its speaker's other turns, candidates included."""

    def test_main_voice_heard_with_a_hidden_channel_is_not_split(self):
        draft, scores, voices = fixture(("speaker-1", "X", True), ("speaker-1", "X", True),
                                        ("speaker-1", "X", True), ("speaker-1", "Y", False))
        expected = speakers_of(draft)
        split(draft, scores, voices)
        self.assertEqual(speakers_of(draft), expected)
        self.assertNotIn("speakerChecks", draft)

    def test_hidden_voice_is_split_even_when_every_turn_is_a_candidate(self):
        draft, scores, voices = fixture(("speaker-1", "X", True), ("speaker-1", "X", True),
                                        ("speaker-1", "Y", True))
        split(draft, scores, voices)
        self.assertEqual(speakers_of(draft), {"t1": "speaker-1", "t2": "speaker-1", "t3": "speaker-2"})
        self.assertEqual(draft["speakerChecks"], [{"turnId": "t3", "from": "speaker-1", "to": "speaker-2",
                                                   "ownScore": 0.0, "kind": "split"}])

    def test_own_score_is_the_leave_one_out_cosine(self):
        draft, scores, voices = fixture(("speaker-1", "X", False), ("speaker-1", "Y", False),
                                        ("speaker-1", "X", True))
        vectors = {key: np.asarray(value) for key, value in voices.items()}
        self.assertAlmostEqual(hidden_speakers.own_similarity(draft["turns"][2], draft["turns"], vectors),
                               1 / np.sqrt(2))


class PrecedenceTests(unittest.TestCase):
    """Review finding 2: both checks judge the original speakers and a split wins over a move."""

    def layout(self):
        return fixture(("speaker-1", "X", False), ("speaker-1", "Y", True), ("speaker-1", "X", False),
                       ("speaker-2", "Y", False), ("speaker-2", "Y", False))

    def test_split_wins_over_a_move_to_an_existing_speaker(self):
        draft = checked(*self.layout())
        self.assertEqual(speakers_of(draft), {"t1": "speaker-1", "t2": "speaker-3", "t3": "speaker-1",
                                              "t4": "speaker-2", "t5": "speaker-2"})
        self.assertEqual(draft["speakerChecks"], [{"turnId": "t2", "from": "speaker-1", "to": "speaker-3",
                                                   "ownScore": 0.0, "kind": "split"}])

    def test_without_a_hidden_channel_the_same_turn_still_moves(self):
        draft, _, voices = self.layout()
        checked(draft, scores_with([]), voices)
        self.assertEqual(speakers_of(draft)["t2"], "speaker-2")
        self.assertEqual([(c["turnId"], c["kind"]) for c in draft["speakerChecks"]], [("t2", "move")])

    def test_split_is_judged_on_the_original_speakers_even_if_another_turn_moves(self):
        # t3 (Y on speaker-1) moves to speaker-2; t2's split still compares it with speaker-1's original turns.
        draft, scores, voices = fixture(("speaker-1", "X", False), ("speaker-1", "X", True),
                                        ("speaker-1", "Y", False), ("speaker-2", "Y", False),
                                        ("speaker-2", "Y", False))
        voices["t2"] = [0.3, 1.0]
        checked(draft, scores, voices)
        kinds = {c["turnId"]: c["kind"] for c in draft["speakerChecks"]}
        self.assertEqual(kinds["t3"], "move")
        self.assertNotIn("split", kinds.values())
        self.assertEqual(speakers_of(draft)["t2"], "speaker-1")

    def test_one_reassignment_undone_back_to_the_original_speaker(self):
        review = make_review("source", checked(*self.layout()))
        check, = [c for c in review["speakerChecks"] if c["turnId"] == "t2"]
        apply_edit(review, {"turnId": "t2", "speakerId": check["from"]})
        self.assertEqual(speakers_of(review)["t2"], "speaker-1")


class VoiceCheckTests(unittest.TestCase):
    """Both checks in analysis share one CAM++ embedder."""

    def waveform(self, unlike):
        """Turns in `unlike` carry a marker the fake embedder hears as another voice."""
        samples = np.zeros(DURATION * analyze.SAMPLE_RATE, dtype=np.float32)
        for start, end in unlike:
            samples[round(start * analyze.SAMPLE_RATE):round(end * analyze.SAMPLE_RATE)] = 1
        return samples

    def fake_embedder(self):
        return Mock(return_value=lambda samples: OTHER_VOICE if samples.mean() > 0.5 else SAME_VOICE)

    def test_analysis_splits_hidden_voice_with_campplus(self):
        draft = one_speaker_draft()
        loader = self.fake_embedder()
        with patch.object(campplus, "load_embedder", loader):
            analyze.check_voices(draft, self.waveform([(2.5, 3.5)]), scores_with([(2.5, 3.5)]), Path("seed-vc"))
        loader.assert_called_once_with(Path("seed-vc"), analyze.SAMPLE_RATE)
        self.assertEqual(speakers_of(draft)["t2"], "speaker-2")
        self.assertEqual(draft["speakerChecks"][0]["kind"], "split")

    def test_existing_check_runs_with_campplus(self):
        draft = one_speaker_draft()
        draft["speakers"].append({"id": "speaker-2", "name": "Speaker 2"})
        draft["turns"][3]["speakerId"] = "speaker-2"
        draft["turns"][0]["speakerId"] = "speaker-2"
        loader = self.fake_embedder()
        with patch.object(campplus, "load_embedder", loader):
            analyze.check_voices(draft, self.waveform([(6.5, 8)]), scores_with([]), Path("seed-vc"))
        loader.assert_called_once_with(Path("seed-vc"), analyze.SAMPLE_RATE)
        self.assertEqual([(c["turnId"], c["kind"]) for c in draft["speakerChecks"]], [("t1", "move")])
        self.assertEqual(speakers_of(draft)["t1"], "speaker-1")

    def test_model_is_not_loaded_when_neither_check_applies(self):
        loader = self.fake_embedder()
        draft = one_speaker_draft()
        with patch.object(campplus, "load_embedder", loader):
            analyze.check_voices(draft, self.waveform([]), scores_with([]), Path("seed-vc"))
        loader.assert_not_called()
        self.assertEqual(draft, one_speaker_draft())

    def missing_weights(self, seed_vc):
        """Run analysis's voice checks with a fake hub that has no CAM++ weights cached."""
        download = Mock(side_effect=FileNotFoundError("campplus_cn_common.bin is not cached"))
        fake_hub = SimpleNamespace(hf_hub_download=download)
        draft = one_speaker_draft()
        with (patch.dict(sys.modules, {"huggingface_hub": fake_hub, "torch": Mock(), "torchaudio": Mock()}),
              self.assertLogs("speaker_check", "WARNING") as logs):
            analyze.check_voices(draft, self.waveform([]), scores_with([(2.5, 3.5)]), seed_vc)
        self.assertEqual(draft, one_speaker_draft())
        return download, logs.output

    def test_missing_campplus_weights_skip_both_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            seed_vc = Path(folder)
            (seed_vc / campplus.SOURCE).parent.mkdir(parents=True)
            (seed_vc / campplus.SOURCE).touch()
            download, logs = self.missing_weights(seed_vc)
        self.assertEqual(download.call_args.args, (campplus.REPO, campplus.WEIGHTS))
        self.assertEqual(download.call_args.kwargs, {"cache_dir": seed_vc / "checkpoints",
                                                     "local_files_only": True})
        self.assertEqual(logs, [
            "WARNING:speaker_check:Speaker check skipped: the voice model could not load: CAM++ weights "
            f"funasr/campplus/campplus_cn_common.bin are not cached in {seed_vc / 'checkpoints'}: "
            "campplus_cn_common.bin is not cached"])

    def test_missing_seed_vc_checkout_names_the_configured_path(self):
        with tempfile.TemporaryDirectory() as folder:
            seed_vc = Path(folder) / "seed-vc-src"
            download, logs = self.missing_weights(seed_vc)
        download.assert_not_called()
        self.assertEqual(logs, ["WARNING:speaker_check:Speaker check skipped: the voice model could not load: "
                                f"no Seed-VC checkout with CAM++ at {seed_vc}"])

    def test_analysis_reads_seed_vc_setting(self):
        with patch.object(sys, "argv", ["analyze.py", "a.wav", "--cache", "c", "--seed-vc", "s"]), \
             patch.object(analyze, "analyze", return_value={}) as run, patch("builtins.print"):
            analyze.main()
        run.assert_called_once_with(Path("a.wav"), Path("c"), Path("s"))


if __name__ == "__main__":
    unittest.main()
