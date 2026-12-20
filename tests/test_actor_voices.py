import json
import struct
import tempfile
import unittest
import wave
from argparse import Namespace
from pathlib import Path
from unittest import mock

from app.voice import __main__ as voice_cli
from app.voice.generate import Strategy, generate_takes
from app.voice.manifest import validate_references
from app.voice.references import JOINED_SECONDS, extract_reference_sets, join_references
from tools.take_selection import StopReason

RATE = 100


def turn(speaker, start, end, text="Fine."):
    return {"id": f"t{start}", "speakerId": speaker, "start": start, "end": end, "overlap": False, "text": text}


def write_source(path, turns, levels):
    """Write one PCM16 sample per 1/RATE s; each turn holds its own marker level."""
    with wave.open(str(path), "wb") as track:
        track.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        position = 0.0
        for item, level in zip(turns, levels):
            gap = round((item["start"] - position) * RATE)
            track.writeframes(struct.pack("<h", 0) * gap)
            track.writeframes(struct.pack("<h", level) * round((item["end"] - item["start"]) * RATE))
            position = item["end"]


def levels_in(path):
    with wave.open(str(path), "rb") as track:
        values = struct.unpack(f"<{track.getnframes()}h", track.readframes(track.getnframes()))
    found = []
    for value in values:
        if value and (not found or found[-1] != value):
            found.append(value)
    return found


class JoinedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def join(self, turns, levels):
        review = {"turns": turns}
        source = self.root / "source.wav"
        write_source(source, turns, levels)
        primary, _ = extract_reference_sets(self.root, source, review, count=2)
        return review, join_references(self.root, source, review, primary)

    def test_calm_turns_are_joined_longest_first_and_the_window_names_the_first(self):
        turns = [turn("a", 0, 2), turn("a", 2, 6), turn("a", 6, 9, "Run!"), turn("a", 9, 12),
                 turn("b", 12, 15)]
        review, (refs, seconds) = self.join(turns, [1000, 2000, 3000, 4000, 5000])
        by_speaker = {row["speakerId"]: row for row in refs}
        self.assertEqual((by_speaker["a"]["start"], by_speaker["a"]["end"]), (2, 6))
        self.assertEqual(levels_in(self.root / by_speaker["a"]["audioPath"]), [2000, 4000, 1000],
                         "the shouted turn is never copied")
        self.assertEqual(seconds, {"a": 9.0, "b": 3.0})
        self.assertEqual(set(validate_references(refs, review, self.root)), {"a", "b"},
                         "a joined reference still meets the v1 reference rules")
        self.assertEqual(levels_in(self.root / by_speaker["b"]["audioPath"]), [5000],
                         "a speaker with one calm turn keeps the reference they had")

    def test_a_joined_sample_stops_at_the_length_limit(self):
        turns = [turn("a", 5 * i, 5 * i + 5) for i in range(5)]
        _, (refs, seconds) = self.join(turns, [1000, 2000, 3000, 4000, 5000])
        joined = levels_in(self.root / refs[0]["audioPath"])
        self.assertEqual(len(joined), int(JOINED_SECONDS // 5))
        self.assertEqual(seconds["a"], 25.0, "all calm speech counts toward having enough")

    def test_a_long_calm_turn_is_kept_over_a_shorter_joined_sample(self):
        long_turn = JOINED_SECONDS + 3
        turns = [turn("a", 0, long_turn), turn("a", long_turn, long_turn + 1.5),
                 turn("a", long_turn + 1.5, long_turn + 3)]
        _, (refs, seconds) = self.join(turns, [1000, 2000, 3000])
        self.assertEqual((refs[0]["start"], refs[0]["end"]), (0, long_turn))
        self.assertEqual(levels_in(self.root / refs[0]["audioPath"]), [1000], "the 15 s turn is the sample")
        self.assertEqual(seconds["a"], long_turn + 3)

    def test_a_speaker_with_only_shouted_turns_has_no_clean_speech(self):
        turns = [turn("a", 0, 4, "Stop!"), turn("b", 4, 8)]
        _, (refs, seconds) = self.join(turns, [3000, 3000])
        self.assertEqual(seconds["a"], 0.0)
        self.assertEqual({row["speakerId"] for row in refs}, {"a", "b"}, "the old reference stays as before")


class FakeProvider:
    name = "test"

    def __init__(self):
        self.designed, self.voices = [], {}

    def design(self, description, text, dialect, path, *, seed):
        self.designed.append(description)
        Path(path).write_bytes(b"designed")

    def use_voices(self, voices):
        self.voices = dict(voices)


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.review = {"turns": [turn("a", 0, 6), turn("b", 6, 9)]}
        write_source(self.root / "dialogue.wav", self.review["turns"], [1000, 1000])
        self.args = Namespace(job_dir=self.root, source_wav=self.root / "dialogue.wav", cache=self.root,
                              dialect="saudi")

    def classify(self, samples, rate):
        return {"male": 1.0, "female": 0.0}

    def test_only_speakers_with_too_little_clean_speech_get_a_designed_voice(self):
        provider = FakeProvider()
        voices = voice_cli.designed_voices(self.args, self.review, provider, only={"b"}, classify=self.classify)
        self.assertEqual(list(voices), ["b"])
        self.assertEqual(len(provider.designed), 1)

    def test_with_enough_speech_for_everyone_nothing_is_designed(self):
        provider = FakeProvider()
        with mock.patch.object(voice_cli, "load_gender_classifier") as load:
            self.assertEqual(voice_cli.designed_voices(self.args, self.review, provider, only=set()), {})
        load.assert_not_called()
        self.assertEqual(json.loads((self.root / "designed-voices.json").read_text()), {})

    def test_designed_voices_are_the_default(self):
        args = voice_cli.make_parser().parse_args(
            [str(self.root), "review.json", "saudi", "adapted.json", "--source-wav", "dialogue.wav"])
        self.assertEqual(args.voices, "designed")


def take_audio(path, seconds=1.0):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<hh", -100, 100) * int(4000 * seconds))


def line_inputs():
    turns = [{"id": "t1", "speakerId": "a", "start": 0, "end": 2, "overlap": False},
             {"id": "t2", "speakerId": "b", "start": 3, "end": 5, "overlap": False}]
    review = {"version": 1, "sourceId": "a" * 64, "revision": 2, "approved": True, "turns": turns}
    adapted = {"version": 1, "sourceId": "a" * 64, "reviewRevision": 2, "dialect": "palestinian",
               "lines": [dict(t, turnId=t["id"], text="بدنا نخيّم هون.", issues=[]) for t in turns]}
    for line in adapted["lines"]:
        del line["id"]
    return review, adapted


class TakeTests(unittest.TestCase):
    def run_takes(self, matches_voice=None, voiced=()):
        review, adapted = line_inputs()
        calls = []

        class Provider:
            name = "test"

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                calls.append((line["speakerId"], reference and reference.name, strategy))
                take_audio(path)
                return StopReason.COMPLETE

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            take_audio(root / "a.wav")
            take_audio(root / "a-alt.wav")
            refs = [{"speakerId": "a", "start": 0, "end": 2, "audioPath": "a.wav"}]
            alternates = [{"speakerId": "a", "start": 0, "end": 1, "audioPath": "a-alt.wav"}]
            manifest = generate_takes(root, review, "palestinian", adapted, refs, Provider(),
                                      lambda path: "بدنا نخيم هون", alternate_references=alternates,
                                      voiced_speakers=voiced, matches_voice=matches_voice)
        return calls, manifest

    def test_a_designed_speaker_needs_no_actor_reference(self):
        calls, manifest = self.run_takes(voiced={"b"})
        self.assertIn(("b", None, Strategy.DEFAULT), calls)
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1", "t2"])

    def test_without_a_designed_voice_a_speaker_with_no_reference_still_fails(self):
        _, manifest = self.run_takes()
        self.assertEqual([row["turnId"] for row in manifest["failures"]], ["t2"])

    def test_a_take_in_the_wrong_voice_retries_on_the_alternate_and_is_never_kept(self):
        calls, manifest = self.run_takes(matches_voice=lambda path, speaker: False, voiced={"b"})
        self.assertEqual([c for c in calls if c[0] == "a"],
                         [("a", "a.wav", Strategy.DEFAULT), ("a", "a-alt.wav", Strategy.DEFAULT),
                          ("a", "a-alt.wav", Strategy.DEFAULT)])
        self.assertEqual([row["turnId"] for row in manifest["failures"]], ["t1", "t2"])
        self.assertIn("wrong_voice", manifest["failures"][0]["reason"])


class VoiceCheckTests(unittest.TestCase):
    def test_only_a_clear_other_gender_verdict_fails_a_take(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            review = {"turns": [turn("a", 0, 2), turn("b", 2, 4), turn("c", 4, 6)]}
            write_source(root / "source.wav", review["turns"], [1000, 2000, 3000])
            take_audio(root / "take.wav")
            take_audio(root / "short.wav", 0.2)

            def classify(samples, rate):
                if rate == RATE:  # the actors' own turns
                    return {1000: {"male": 0.9, "female": 0.1}, 2000: {"male": 0.5, "female": 0.5},
                            3000: {"male": 0.9, "female": 0.1}}[round(samples[0] * 32768)]
                return {"male": 0.1, "female": 0.9}  # every take sounds female

            matches = voice_cli.voice_check(root / "source.wav", review, classify, skip={"c"})
            self.assertFalse(matches(root / "take.wav", "a"))
            self.assertTrue(matches(root / "short.wav", "a"), "too short to judge")
            self.assertTrue(matches(root / "take.wav", "b"), "nobody can tell b's gender")
            self.assertTrue(matches(root / "take.wav", "c"), "designed voices are not checked")


if __name__ == "__main__":
    unittest.main()
