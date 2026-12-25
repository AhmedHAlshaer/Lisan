import json
import struct
import tempfile
import unittest
import wave
from argparse import Namespace
from pathlib import Path
from unittest import mock

from app.voice import __main__ as voice_cli
from app.voice.designed import VARIANTS, load_voices, save_voices, voice_descriptions
from app.voice.genders import classify_speakers


def turn(speaker, start, end):
    return {"id": f"t{start}", "speakerId": speaker, "start": start, "end": end, "overlap": False, "text": "Hi"}


class GenderTests(unittest.TestCase):
    def classify(self, signal, rate, turns, model):
        with mock.patch("app.voice.genders.read_mono_pcm16", return_value=(signal, rate)):
            return classify_speakers("unused.wav", {"turns": turns}, model)

    def test_votes_are_weighted_by_duration_and_short_turns_are_skipped(self):
        turns = [turn("a", 0.0, 3.0), turn("a", 3.0, 3.4), turn("a", 4.0, 5.0), turn("b", 6.0, 8.0),
                 turn("c", 9.0, 9.3)]
        # Turn a@4 leans female (not strongly), but a's long turn outweighs it; a@3 is too short to judge.
        scores = {0.0: {"male": 0.9, "female": 0.1}, 3.0: {"male": 0.0, "female": 1.0},
                  4.0: {"male": 0.3, "female": 0.7}, 6.0: {"male": 0.1, "female": 0.9}}
        calls = []

        def classify(samples, rate):
            start = samples[0] / rate
            calls.append(start)
            return scores[start]

        signal = [i for i in range(10 * 100)]  # sample value = index, so the classifier can see the start
        self.assertEqual(self.classify(signal, 100, turns, classify), {"a": "male", "b": "female"})
        self.assertNotIn(3.0, calls)

    def test_a_tied_unsure_empty_or_overlapping_vote_copies_the_actor(self):
        signal = [0.0] * 1000
        for scores in ({"male": 0.5, "female": 0.5}, {"male": 0.51, "female": 0.49}, {}):
            self.assertEqual(self.classify(signal, 100, [turn("a", 0.0, 2.0)], lambda s, r: scores), {})
        overlap = dict(turn("a", 2.0, 8.0), overlap=True)
        clean = turn("a", 0.0, 2.0)
        classify = lambda samples, rate: ({"male": 0.0, "female": 1.0} if len(samples) > 300
                                          else {"male": 1.0, "female": 0.0})
        self.assertEqual(self.classify(signal, 100, [clean, overlap], classify), {"a": "male"},
                         "a louder voice in an overlap does not vote")

    def test_same_gender_speakers_never_share_a_description(self):
        count = len(VARIANTS["male"]) + 1
        turns = [turn(f"s{i}", float(i), i + 0.9) for i in range(count)]
        descriptions = voice_descriptions({f"s{i}": "male" for i in range(count)}, turns)
        self.assertEqual(len(descriptions), count - 1, "the extra speaker keeps the actor voice")
        self.assertEqual(len(set(descriptions.values())), count - 1)

    def test_each_speaker_gets_a_distinct_description_of_their_gender_main_speaker_first(self):
        turns = [turn("quiet", 0.0, 1.0), turn("lead", 1.0, 9.0), turn("her", 9.0, 11.0)]
        descriptions = voice_descriptions({"quiet": "male", "lead": "male", "her": "female"}, turns)
        self.assertEqual(descriptions["lead"], "male, middle-aged, low pitch")
        self.assertEqual(descriptions["quiet"], "male, young adult, moderate pitch")
        self.assertTrue(descriptions["her"].startswith("female"))


class SavedVoiceTests(unittest.TestCase):
    def test_saved_voices_load_only_files_inside_the_job(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            (root / "voices").mkdir()
            (root / "voices/voice-1.wav").write_bytes(b"x")
            (Path(outside) / "evil.wav").write_bytes(b"x")
            save_voices(root, {"a": {"audioPath": "voices/voice-1.wav", "text": "أهلاً"},
                               "b": {"audioPath": str(Path(outside) / "evil.wav"), "text": "أهلاً"},
                               "c": {"audioPath": "voices/missing.wav", "text": "أهلاً"}})
            voices = load_voices(root)
            self.assertEqual(list(voices), ["a"])
            self.assertEqual(voices["a"]["path"], (root / "voices/voice-1.wav").resolve())


class FakeProvider:
    def __init__(self):
        self.designed = []

    def design(self, description, text, dialect, path, *, seed):
        self.designed.append((description, dialect, seed))
        Path(path).write_bytes(b"designed")


def write_wav(path, seconds):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<h", 1000) * int(seconds * 1000))


class DesignStepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        write_wav(self.root / "dialogue.wav", 10)
        self.review = {"turns": [turn("a", 0.0, 6.0), turn("b", 6.0, 9.0)]}
        self.args = Namespace(job_dir=self.root, source_wav=self.root / "dialogue.wav", cache=self.root,
                              dialect="saudi")

    def test_voices_are_designed_once_per_job_and_reused_by_later_passes(self):
        provider = FakeProvider()
        genders = {"a": {"male": 1.0, "female": 0.0}, "b": {"male": 0.0, "female": 1.0}}
        classify = lambda samples, rate: genders["a"] if len(samples) > 4 * rate else genders["b"]
        with mock.patch.object(voice_cli, "load_gender_classifier", return_value=classify):
            voices = voice_cli.designed_voices(self.args, self.review, provider)
            again = voice_cli.designed_voices(self.args, self.review, FakeProvider())
        self.assertEqual({s: v["gender"] for s, v in voices.items()}, {"a": "male", "b": "female"})
        self.assertEqual([d[0].split(",")[0] for d in provider.designed], ["male", "female"])
        self.assertEqual(again.keys(), voices.keys(), "a later pass, such as the fallback model, reuses them")
        saved = json.loads((self.root / "designed-voices.json").read_text())
        self.assertEqual(saved["a"]["description"], "male, middle-aged, low pitch")

    def test_without_the_gender_classifier_the_actors_are_copied(self):
        with mock.patch.object(voice_cli, "load_gender_classifier", return_value=None):
            self.assertEqual(voice_cli.designed_voices(self.args, self.review, FakeProvider()), {})

    def test_the_first_pass_settles_the_voices_for_every_later_provider(self):
        # Chatterbox cannot design: it copies the actors, and OmniVoice then must not switch voices.
        self.assertEqual(voice_cli.designed_voices(self.args, self.review, object()), {})
        later = FakeProvider()
        with mock.patch.object(voice_cli, "load_gender_classifier", return_value=lambda s, r: {"male": 1.0}):
            self.assertEqual(voice_cli.designed_voices(self.args, self.review, later), {})
        self.assertEqual(later.designed, [])

    def test_an_existing_voices_file_is_never_overwritten(self):
        (self.root / "designed-voices.json").write_text("not ours")
        with mock.patch.object(voice_cli, "load_gender_classifier", return_value=lambda s, r: {"male": 1.0}):
            self.assertEqual(voice_cli.designed_voices(self.args, self.review, FakeProvider()), {})
        self.assertEqual((self.root / "designed-voices.json").read_text(), "not ours")


    def test_a_pass_that_loses_the_race_uses_the_winners_voices_and_overwrites_no_sample(self):
        (self.root / "designed-voices").mkdir()
        (self.root / "designed-voices/voice-1.wav").write_bytes(b"older sample")

        class RacingProvider(FakeProvider):
            def design(inner, description, text, dialect, path, *, seed):
                super().design(description, text, dialect, path, seed=seed)
                if not (self.root / "designed-voices.json").exists():
                    save_voices(self.root, {})  # another pass settled on copied actors meanwhile

        with mock.patch.object(voice_cli, "load_gender_classifier", return_value=lambda s, r: {"male": 1.0}):
            self.assertEqual(voice_cli.designed_voices(self.args, self.review, RacingProvider()), {})
        self.assertEqual(json.loads((self.root / "designed-voices.json").read_text()), {})
        self.assertEqual((self.root / "designed-voices/voice-1.wav").read_bytes(), b"older sample")

class ReservedPathTests(unittest.TestCase):
    def test_the_designed_voice_paths_cannot_be_the_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "review.json").write_text("{}")
            argv = ["app.voice", str(root), str(root / "review.json"), "saudi", str(root / "adapted.json"),
                    "--references", str(root / "refs.json"), "--output", "designed-voices.json"]
            with mock.patch("sys.argv", argv), mock.patch.object(voice_cli, "read_json", return_value={}), \
                    mock.patch.object(voice_cli, "read_adapted", return_value={}), \
                    mock.patch.object(voice_cli, "confirmed_lines"), \
                    mock.patch.object(voice_cli, "validate_references", return_value={}), \
                    mock.patch.object(voice_cli, "local_models") as load, \
                    self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                voice_cli.main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
