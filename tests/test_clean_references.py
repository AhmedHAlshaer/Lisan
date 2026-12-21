import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from app.dub_jobs import LocalStages
from app.voice import __main__ as voice_cli
from app.voice.cleaning import CLEAN_SUFFIX, clean_references


def write_wav(path, rate=24000, frames=10):
    with wave.open(str(path), "wb") as track:
        track.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        track.writeframes(b"\0\0" * frames)


def ref(speaker, path, start=0.0, end=1.0):
    return {"speakerId": speaker, "start": start, "end": end, "audioPath": path}


class CleanReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "refs").mkdir()
        for name in ("a.wav", "b.wav", "a2.wav"):
            write_wav(self.root / "refs" / name)
        self.python = self.root / "python"
        self.python.write_text("")
        self.sets = [[ref("a", "refs/a.wav"), ref("b", "refs/b.wav")], [ref("a", "refs/a2.wav")]]

    def fake_run(self, fail=False):
        calls = []

        def run(command, *, input, **options):
            calls.append((command, json.loads(input), options))
            if fail:
                raise subprocess.CalledProcessError(1, command)
            for pair in json.loads(input):
                Path(pair["output"]).write_bytes(b"48k")
        return run, calls

    def convert(self, source, target, rate):
        self.assertEqual(Path(source).read_bytes(), b"48k")
        write_wav(target, rate)

    def test_rows_point_at_cleaned_copies_beside_their_samples(self):
        run, calls = self.fake_run()
        primary, alternates = clean_references(self.sets, self.root, self.python, self.root / "models",
                                               run=run, convert=self.convert)
        self.assertEqual([row["audioPath"] for row in primary],
                         [f"refs/a{CLEAN_SUFFIX}.wav", f"refs/b{CLEAN_SUFFIX}.wav"])
        self.assertEqual(alternates, [ref("a", f"refs/a2{CLEAN_SUFFIX}.wav")])
        self.assertEqual(primary[0]["start"], 0.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0][1]), 3)
        self.assertIn("timeout", calls[0][2])
        with wave.open(str(self.root / "refs" / f"a{CLEAN_SUFFIX}.wav")) as track:
            self.assertEqual(track.getframerate(), 24000)
        self.assertEqual(sorted(p.name for p in (self.root / "refs").glob("*.48k.wav")), [])

    def test_designed_speakers_keep_their_rows(self):
        run, calls = self.fake_run()
        primary, _ = clean_references(self.sets, self.root, self.python, self.root / "models",
                                      skip={"b"}, run=run, convert=self.convert)
        self.assertEqual(primary[1], ref("b", "refs/b.wav"))
        self.assertNotIn(str(self.root / "refs" / "b.wav"), [pair["input"] for pair in calls[0][1]])

    def test_a_failed_run_keeps_the_uncleaned_samples(self):
        run, _ = self.fake_run(fail=True)
        with self.assertLogs(level="WARNING"):
            result = clean_references(self.sets, self.root, self.python, self.root / "models",
                                      run=run, convert=self.convert)
        self.assertEqual(result, self.sets)
        self.assertEqual(list((self.root / "refs").glob(f"*{CLEAN_SUFFIX}*")), [])

    def test_a_failed_conversion_keeps_the_uncleaned_samples(self):
        run, _ = self.fake_run()

        def convert(source, target, rate):
            write_wav(target, rate)
            raise RuntimeError("bad file")
        with self.assertLogs(level="WARNING"):
            result = clean_references(self.sets, self.root, self.python, self.root / "models",
                                      run=run, convert=convert)
        self.assertEqual(result, self.sets)
        self.assertEqual(list((self.root / "refs").glob(f"*{CLEAN_SUFFIX}*")), [])

    def test_a_missing_runtime_keeps_the_uncleaned_samples(self):
        run, calls = self.fake_run()
        with self.assertLogs(level="WARNING"):
            result = clean_references(self.sets, self.root, self.root / "missing", self.root / "models",
                                      run=run, convert=self.convert)
        self.assertEqual(result, self.sets)
        self.assertEqual(calls, [])

    def test_nothing_to_clean_runs_nothing(self):
        run, calls = self.fake_run()
        result = clean_references(self.sets, self.root, self.python, self.root / "models",
                                  skip={"a", "b"}, run=run, convert=self.convert)
        self.assertEqual(result, self.sets)
        self.assertEqual(calls, [])


class SettingTests(unittest.TestCase):
    def test_cleaning_is_off_unless_asked(self):
        args = voice_cli.make_parser().parse_args(["job", "review.json", "saudi", "adapted.json",
                                                   "--source-wav", "source.wav"])
        self.assertFalse(args.clean_references)

    def test_the_server_setting_reaches_every_voice_run(self):
        stages = LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None,
                             voice_options=("--clean-references",))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(LocalStages, "run", side_effect=RuntimeError("stop")) as run, \
                mock.patch("app.dub_jobs.write_manifest"):
            with self.assertRaises(RuntimeError):
                stages.screen(Path(tmp), Path(tmp) / "source.wav", {"sourceId": "a" * 64, "turns": []}, "saudi",
                              {"lines": []}, set(), Path(sys.executable), "omnivoice")
        self.assertEqual(run.call_args.args[-1], "--clean-references")


class CliTests(unittest.TestCase):
    def run_cli(self, *extra):
        refs = [ref("a", "refs/a.wav"), ref("b", "refs/b.wav")]
        cleaned = [ref("a", "refs/a-clean.wav"), ref("b", "refs/b.wav")]
        provider = mock.Mock(spec=["use_voices"])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(voice_cli, "read_json", return_value={"turns": []}), \
                mock.patch.object(voice_cli, "read_adapted"), mock.patch.object(voice_cli, "confirmed_lines"), \
                mock.patch.object(voice_cli, "extract_reference_sets", return_value=(refs, [])), \
                mock.patch.object(voice_cli, "join_references", return_value=(refs, {"a": 9.0, "b": 1.0})), \
                mock.patch.object(voice_cli, "validate_references", return_value={}), \
                mock.patch.object(voice_cli, "local_models", return_value=(provider, None)), \
                mock.patch.object(voice_cli, "load_gender_classifier", return_value=None), \
                mock.patch.object(voice_cli, "designed_voices", return_value={"b": "voice"}), \
                mock.patch.object(voice_cli, "clean_references", return_value=[cleaned, []]) as clean, \
                mock.patch.object(voice_cli, "ConvertToActor", side_effect=OSError("no Seed-VC here")), \
                mock.patch.object(voice_cli, "generate_takes",
                                  return_value={"takes": [], "failures": []}) as generate, \
                mock.patch.object(voice_cli, "write_manifest"), \
                mock.patch.object(sys, "argv", ["voice", tmp, "review.json", "saudi", "adapted.json",
                                                "--source-wav", "source.wav", *extra]), \
                mock.patch("builtins.print"):
            voice_cli.main()
        return clean, generate.call_args.args[4]

    def test_asked_for_cleaning_cleans_only_the_copied_actors(self):
        clean, used = self.run_cli("--clean-references", "--voices", "actors")
        self.assertEqual(clean.call_args.kwargs["skip"], {"b"})
        self.assertEqual(used[0]["audioPath"], "refs/a-clean.wav")

    def test_without_the_setting_nothing_is_cleaned(self):
        clean, used = self.run_cli()
        clean.assert_not_called()
        self.assertEqual(used[0]["audioPath"], "refs/a.wav")

    def test_every_actor_sample_a_conversion_targets_is_cleaned(self):
        for voices in ("actors", "designed"):
            with self.subTest(voices=voices):
                clean, used = self.run_cli("--clean-references", "--voices", voices, "--convert-to-actor")
                self.assertEqual(set(clean.call_args.kwargs["skip"]), set(),
                                 "a designed voice still converts to its actor's sample")
                self.assertEqual(used[0]["audioPath"], "refs/a-clean.wav")

    def test_designed_voices_are_not_cleaned(self):
        clean, _ = self.run_cli("--clean-references", "--voices", "designed")
        clean.assert_not_called()


if __name__ == "__main__":
    unittest.main()
