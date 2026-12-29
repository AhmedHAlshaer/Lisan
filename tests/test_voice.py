import copy
import json
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from app.voice.generate import TakeError, Strategy, generate_takes, transcribe_once
from unittest import mock

from app.voice import __main__ as voice_cli, local
from app.voice.local import chatterbox_settings, omnivoice_options, spoken_text
from app.voice.manifest import read_manifest, validate_references, write_manifest
from app.voice.references import extract_references, extract_reference_sets
from tools.take_selection import SOFT_SCREENING_ISSUES, StopReason, review_take


class LocalModelTests(unittest.TestCase):
    def test_replica_is_preferred_only_for_egyptian_omnivoice(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"torch": mock.Mock()}), \
                mock.patch.dict(local.os.environ), \
                mock.patch.object(local, "load_transcriber"), \
                mock.patch.object(local, "OmniVoice") as lahgtna, \
                mock.patch.object(local, "ReplicaHarfEG") as replica:
            cache = Path(folder)
            model, _ = local.local_models(cache, provider="omnivoice", dialect="egyptian")
            self.assertIs(model, lahgtna.return_value)

            checkpoint = cache / local.REPLICA_HARF_EG
            checkpoint.mkdir(parents=True)
            for name in local.REPLICA_FILES:
                (checkpoint / name).touch()
            model, _ = local.local_models(cache, provider="omnivoice", dialect="egyptian")
            self.assertIs(model, replica.return_value)
            self.assertEqual(replica.call_args.args[0], checkpoint)
            for dialect in ("palestinian", "saudi"):
                model, _ = local.local_models(cache, provider="omnivoice", dialect=dialect)
                self.assertIs(model, lahgtna.return_value)
            override = cache / "custom"
            model, _ = local.local_models(cache, override, "omnivoice", dialect="egyptian")
            self.assertIs(model, lahgtna.return_value)
            self.assertEqual(lahgtna.call_args.args[0], override)

    def test_incomplete_replica_snapshot_falls_back_to_lahgtna(self):
        loaded = mock.Mock()

        def replica_loader(checkpoint, *_):
            missing = [name for name in local.REPLICA_FILES if not (checkpoint / name).is_file()]
            if missing:
                raise OSError(f"missing {missing}")
            return loaded

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"torch": mock.Mock()}), \
                mock.patch.dict(local.os.environ), \
                mock.patch.object(local, "load_transcriber"), \
                mock.patch.object(local, "OmniVoice") as lahgtna, \
                mock.patch.object(local, "ReplicaHarfEG", side_effect=replica_loader) as replica:
            checkpoint = Path(folder) / local.REPLICA_HARF_EG
            checkpoint.mkdir(parents=True)
            for name in ("model.safetensors", "config.json"):
                (checkpoint / name).touch()
            model, _ = local.local_models(Path(folder), provider="omnivoice", dialect="egyptian")
            self.assertIs(model, lahgtna.return_value)
            replica.assert_not_called()

            for name in local.REPLICA_FILES:
                (checkpoint / name).touch()
            model, _ = local.local_models(Path(folder), provider="omnivoice", dialect="egyptian")
            self.assertIs(model, loaded)
            replica.assert_called_once_with(checkpoint, Path(folder) / local.AUDIO_TOKENIZER, mock.ANY)

    def test_saudi_replica_is_preferred_for_saudi_omnivoice(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"torch": mock.Mock()}), \
                mock.patch.dict(local.os.environ), \
                mock.patch.object(local, "load_transcriber") as transcriber, \
                mock.patch.object(local, "OmniVoice") as lahgtna, \
                mock.patch.object(local, "ReplicaHarfSA") as replica:
            cache = Path(folder)
            checkpoint = cache / ("hub/models--tokenaii--Replica-Harf-SA/snapshots/"
                                  "f7f8ce850894738f97a8b818f660d09f6a02b351")
            checkpoint.mkdir(parents=True)
            for name in local.REPLICA_FILES:
                (checkpoint / name).touch()

            model, transcribe = local.local_models(cache, provider="omnivoice", dialect="saudi")
            self.assertIs(model, replica.return_value)
            self.assertIs(transcribe, transcriber.return_value)
            replica.assert_called_once_with(checkpoint, cache / local.AUDIO_TOKENIZER, transcribe.transcribe)

            override = cache / "custom"
            model, _ = local.local_models(cache, override, "omnivoice", dialect="saudi")
            self.assertIs(model, lahgtna.return_value)
            self.assertEqual(lahgtna.call_args.args[0], override)
            replica.assert_called_once()

    def test_missing_or_incomplete_saudi_replica_snapshot_falls_back_to_lahgtna(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"torch": mock.Mock()}), \
                mock.patch.dict(local.os.environ), \
                mock.patch.object(local, "load_transcriber"), \
                mock.patch.object(local, "OmniVoice") as lahgtna, \
                mock.patch.object(local, "ReplicaHarfSA") as replica:
            cache = Path(folder)
            checkpoint = cache / local.REPLICA_HARF_SA
            model, _ = local.local_models(cache, provider="omnivoice", dialect="saudi")
            self.assertIs(model, lahgtna.return_value)
            self.assertEqual(lahgtna.call_args.args[0], cache / local.OMNIVOICE)

            checkpoint.mkdir(parents=True)
            for name in ("model.safetensors", "config.json"):
                (checkpoint / name).touch()
            model, _ = local.local_models(cache, provider="omnivoice", dialect="saudi")
            self.assertIs(model, lahgtna.return_value)
            self.assertEqual(lahgtna.call_args.args[0], cache / local.OMNIVOICE)
            replica.assert_not_called()

            for name in local.REPLICA_FILES:
                (checkpoint / name).touch()
            model, _ = local.local_models(cache, provider="omnivoice", dialect="saudi")
            self.assertIs(model, replica.return_value)


def audio(path, seconds=0.5):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<hh", -100, 100) * round(seconds * 4000))


def inputs():
    turns = [
        {"id": "t1", "speakerId": "a", "start": 0, "end": 2, "overlap": False},
        {"id": "t2", "speakerId": "b", "start": 3, "end": 4, "overlap": False},
        {"id": "t3", "speakerId": "a", "start": 5, "end": 6, "overlap": False},
        {"id": "t4", "speakerId": "b", "start": 6, "end": 7, "overlap": False},
    ]
    review = {"version": 1, "sourceId": "a" * 64, "revision": 2, "approved": True, "turns": turns}
    adapted = {
        "version": 1, "sourceId": "a" * 64, "reviewRevision": 2, "dialect": "palestinian",
        "lines": [dict(turn, text="بدنا نخيّم هون.", issues=[]) for turn in turns],
    }
    for line in adapted["lines"]:
        line["turnId"] = line.pop("id")
    adapted["lines"][-1]["issues"] = ["uncertain"]
    refs = [
        {"speakerId": "a", "start": 0, "end": 2, "audioPath": "a.wav"},
        {"speakerId": "b", "start": 3, "end": 4, "audioPath": "b.wav"},
    ]
    return review, adapted, refs


class VoiceCLITests(unittest.TestCase):
    def test_actor_clone_is_kept_despite_a_confident_other_gender_verdict(self):
        review, adapted, _ = inputs()
        review["turns"] = [dict(review["turns"][0], end=4)]
        adapted["lines"] = [dict(adapted["lines"][0], end=4)]

        class Provider:
            name = "omnivoice"

            def synthesize(self, _line, reference, _dialect, _attempt, path, *, strategy):
                if not reference.is_file():
                    raise AssertionError("Expected an actor reference")
                audio(path)
                return StopReason.COMPLETE

        classifier = mock.Mock(return_value={"male": 0.01, "female": 0.99})
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            source = job / "source.wav"
            audio(source, seconds=4)
            (job / "review.json").write_text(json.dumps(review))
            (job / "adapted.json").write_text(json.dumps(adapted))
            (job / "genders.json").write_text(json.dumps({"a": "male"}))
            argv = ["voice", str(job), str(job / "review.json"), "palestinian", str(job / "adapted.json"),
                    "--source-wav", str(source), "--speaker-genders", str(job / "genders.json"),
                    "--voices", "actors", "--no-timing-fit"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(voice_cli, "local_models", return_value=(Provider(), lambda _: "بدنا نخيم هون")), \
                    mock.patch.object(voice_cli, "load_gender_classifier", return_value=classifier), \
                    mock.patch("builtins.print"):
                voice_cli.main()
            manifest = json.loads((job / "voice.json").read_text())

        self.assertEqual(manifest["failures"], [])
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1"])
        classifier.assert_not_called()


class TranscribeOnceTests(unittest.TestCase):
    def test_a_take_is_heard_once_until_its_audio_is_replaced(self):
        heard = []

        def transcribe(path):
            heard.append(Path(path).read_bytes())
            return f"take {len(heard)}"
        transcribed = transcribe_once(transcribe)
        with tempfile.TemporaryDirectory() as temporary:
            take = Path(temporary) / "take.wav"
            audio(take)
            self.assertEqual([transcribed(take), transcribed(take)], ["take 1", "take 1"])
            self.assertEqual(len(heard), 1)
            replacement = Path(temporary) / "plain.wav"
            with wave.open(str(replacement), "wb") as stream:
                stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                stream.writeframes(struct.pack("<hh", -200, 200) * 2000)
            replacement.replace(take)  # as a conversion that lost words restores the plain take
            self.assertEqual(transcribed(take), "take 2")
            self.assertEqual(len(heard), 2, "replaced audio is heard again")


class VoiceStageTests(unittest.TestCase):
    def test_retries_keep_script_and_speaker_and_exhaustion_stays_visible(self):
        review, adapted, refs = inputs()

        class Provider:
            name = "test"
            calls = []

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                self.calls.append((line["turnId"], line["text"], reference.name, dialect, attempt, strategy))
                audio(path)
                if line["turnId"] == "t2":
                    return StopReason.REPETITION_GUARD
                if line["turnId"] == "t1" and attempt == 1:
                    return StopReason.TOKEN_LIMIT
                return StopReason.COMPLETE


        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio(root / "a.wav")
            audio(root / "b.wav")
            provider = Provider()
            manifest = generate_takes(root, review, "palestinian", adapted, refs, provider,
                                      lambda _: "بدنا نخيم هون")
            self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1", "t3"])
            self.assertEqual(manifest["failures"][0]["turnId"], "t2")
            self.assertEqual(manifest["failures"][0]["attempts"], 3)
            self.assertIn("repetition_guard", manifest["failures"][0]["reason"])
            self.assertEqual(len(manifest["failures"]), 1)
            self.assertEqual([(r[0], r[2], r[4]) for r in provider.calls], [
                ("t1", "a.wav", 1), ("t1", "a.wav", 2),
                ("t2", "b.wav", 1), ("t2", "b.wav", 2), ("t2", "b.wav", 3),
                ("t3", "a.wav", 1),
            ])
            self.assertEqual({(r[1], r[3]) for r in provider.calls}, {("بدنا نخيّم هون.", "palestinian")})
            self.assertEqual([r[-1] for r in provider.calls], [
                Strategy.DEFAULT, Strategy.STABLE_DECODE, Strategy.DEFAULT,
                Strategy.STABLE_DECODE, Strategy.STABLE_DECODE, Strategy.DEFAULT,
            ])
            self.assertEqual([(take["start"], take["end"], take["duration"]) for take in manifest["takes"]],
                             [(0, 2, 0.5), (5, 6, 0.5)])
            self.assertEqual(len(list(root.rglob("take-*.wav"))), 2)

    def test_real_screening_rejects_missing_and_repeated_words(self):
        review, adapted, refs = inputs()
        adapted["lines"][0]["text"] = "اليوم بدنا نروح سوا عالسوق"
        adapted["lines"][1]["issues"] = ["uncertain"]
        adapted["lines"][2]["issues"] = ["uncertain"]
        heard = iter(["اليوم بدنا نروح عالسوق", "اليوم بدنا نروح سوا سوا عالسوق",
                      "اليوم بدنا نروح سوا عالسوق"])

        class Provider:
            name = "test"
            calls = []

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                self.calls.append((reference.name, strategy))
                audio(path)
                return StopReason.FIXED_LENGTH_COMPLETE


        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio(root / "a.wav")
            audio(root / "a-alt.wav")
            screened = []

            def transcribe(path):
                screened.append(path.name)
                return next(heard)

            alternate = [{"speakerId": "a", "start": 5, "end": 6, "audioPath": "a-alt.wav"}]
            provider = Provider()
            result = generate_takes(root, review, "palestinian", adapted, refs, provider, transcribe,
                                    alternate_references=alternate)
            self.assertEqual(screened, ["1-1.wav", "1-2.wav", "1-3.wav"])
            self.assertEqual(provider.calls, [("a.wav", Strategy.DEFAULT),
                                              ("a.wav", Strategy.CLEAR_SPEECH),
                                              ("a.wav", Strategy.CLEAR_SPEECH)])
            self.assertEqual(len(result["takes"]), 1)
            self.assertEqual(result["failures"], [])
            self.assertIn("fixed_length_decode_complete", result["takes"][0]["checks"])
            self.assertNotIn("natural_eos", result["takes"][0]["checks"])

    def test_transcript_passing_overrun_retries_to_fit_or_reports_exhaustion(self):
        review, adapted, refs = inputs()
        # The rounded cue is 12001 frames. Subtracting times first would give 12000.
        window = {"start": 0.4 / 48000, "end": 12000.6 / 48000}
        review["turns"][0].update(window)
        review["turns"][1]["start"] = adapted["lines"][1]["start"] = window["end"]  # no silence to run on into
        adapted["lines"][0].update(window)
        refs[0].update(window)
        for line in adapted["lines"][1:]:
            line["issues"] = ["uncertain"]

        class Provider:
            name = "test"

            def __init__(self, fits_on_retry):
                self.fits_on_retry = fits_on_retry
                self.strategies = []

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                self.strategies.append(strategy)
                # 11026 frames at 44.1 kHz round to 12001 but resample to 12002.
                rate, frames = ((48000, 12001) if self.fits_on_retry and attempt == 2
                                else (44100, 11026))
                with wave.open(str(path), "wb") as stream:
                    stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    stream.writeframes(struct.pack("<h", attempt) * frames)
                return StopReason.COMPLETE


        for fits in (True, False):
            with self.subTest(fits=fits), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                audio(root / "a.wav")
                screened = []

                def transcribe(path):
                    screened.append(path.name)
                    return "بدنا نخيم هون"

                provider = Provider(fits)
                result = generate_takes(root, review, "palestinian", adapted, refs, provider, transcribe)
                self.assertEqual(provider.strategies, [Strategy.DEFAULT] + [Strategy.FIT_CUE] * (1 if fits else 2))
                self.assertEqual(screened, ["1-1.wav", "1-2.wav"] if fits
                                 else ["1-1.wav", "1-2.wav", "1-3.wav"])
                if fits:
                    take, = result["takes"]
                    self.assertEqual((take["start"], take["end"]), (window["start"], window["end"]))
                    self.assertEqual(take["duration"], 12001 / 48000)
                    self.assertIn("fits_cue", take["checks"])
                    self.assertEqual(result["failures"], [])
                    with wave.open(str(root / take["audioPath"]), "rb") as stream:
                        self.assertEqual(stream.readframes(12002), struct.pack("<h", 2) * 12001)
                else:
                    self.assertEqual(result["takes"], [])
                    self.assertEqual(list(root.rglob("take-*.wav")), [])
                    failure, = result["failures"]
                    self.assertEqual((failure["turnId"], failure["speakerId"], failure["attempts"]),
                                     ("t1", "a", 3))
                    self.assertIn("shorter take", failure["reason"])

    def test_unreadable_reference_becomes_actionable_failure_without_generation(self):
        review, adapted, refs = inputs()
        with tempfile.TemporaryDirectory() as temporary:
            manifest = generate_takes(temporary, review, "palestinian", adapted, refs, None, None)
        self.assertEqual(manifest["takes"], [])
        self.assertEqual([(row["turnId"], row["attempts"]) for row in manifest["failures"]],
                         [("t1", 0), ("t2", 0), ("t3", 0)])
        self.assertIn("reference", manifest["failures"][0]["reason"])

    def test_alternate_references_stay_with_their_speaker(self):
        review, adapted, refs = inputs()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio(root / "a.wav")
            borrowed = [{"speakerId": "b", "start": 6, "end": 7, "audioPath": "a.wav"}]
            with self.assertRaisesRegex(ValueError, "distinct audio files"):
                generate_takes(root, review, "palestinian", adapted, refs, None, None,
                               alternate_references=borrowed)

            # b's primary file is missing, so only its own clean alternate may stand in.
            (root / "a.wav").unlink()
            audio(root / "b-alt.wav")
            used = []

            class Provider:
                name = "test"

                def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                    used.append((line["speakerId"], reference.name))
                    audio(path)
                    return StopReason.COMPLETE

            alternate = [{"speakerId": "b", "start": 6, "end": 7, "audioPath": "b-alt.wav"}]
            manifest = generate_takes(root, review, "palestinian", adapted, refs[:1] + [
                dict(refs[1], audioPath="b-missing.wav")], Provider(), lambda path: "بدنا نخيم هون",
                alternate_references=alternate)
        self.assertEqual(used, [("b", "b-alt.wav")])
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t2"])
        self.assertEqual([row["turnId"] for row in manifest["failures"]], ["t1", "t3"])

    def run_line_attempts(self, outcomes, *, expected=None, retake_inputs=None):
        """Run t1 alone; each outcome is (seconds of audio or a StopReason, heard text[, provider name])."""
        review, adapted, refs = inputs()
        if expected is not None:
            adapted["lines"][0]["text"] = expected
        review["turns"][1]["start"] = adapted["lines"][1]["start"] = 2  # no silence to run on into
        for line in adapted["lines"][1:]:
            line["issues"] = ["uncertain"]
        calls = []

        class Provider:
            name = "test"

            def can_convert(self, reference):
                return reference is not None

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                calls.append((reference.name, strategy))
                result, _, *named = outcomes[attempt - 1]
                self.name = named[0] if named else "test"
                if isinstance(result, TakeError):
                    raise result
                self.voice_not_matched = self.name == "unmatched"
                if isinstance(result, StopReason):
                    return result
                with wave.open(str(path), "wb") as stream:
                    stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                    stream.writeframes(struct.pack("<hh", -100, 100) * int(4000 * result))
                return StopReason.COMPLETE

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio(root / "a.wav")
            audio(root / "a-alt.wav")
            alternate = [{"speakerId": "a", "start": 5, "end": 6, "audioPath": "a-alt.wav"}]
            # Screening hears the text of the attempt that wrote this file.
            manifest = generate_takes(root, review, "palestinian", adapted, refs, Provider(),
                                      lambda path: outcomes[len(calls) - 1][1], alternate_references=alternate,
                                      retake_inputs=retake_inputs)
        return calls, manifest

    def test_overrun_keeps_fitting_the_cue_after_a_token_limit(self):
        right = "بدنا نخيم هون"
        calls, manifest = self.run_line_attempts([(3.0, right), (StopReason.TOKEN_LIMIT, None), (1.0, right)])
        self.assertEqual(calls, [("a.wav", Strategy.DEFAULT), ("a.wav", Strategy.FIT_CUE),
                                 ("a.wav", Strategy.FIT_CUE)])
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1"])

    def test_overrun_with_wrong_words_fits_the_cue_on_the_primary(self):
        calls, _ = self.run_line_attempts([(3.0, "كلام تاني خالص"), (1.0, "بدنا نخيم هون")])
        self.assertEqual(calls, [("a.wav", Strategy.DEFAULT), ("a.wav", Strategy.FIT_CUE)])

    def test_decoder_failure_keeps_the_primary(self):
        calls, manifest = self.run_line_attempts([
            (1.0, "كلام تاني خالص"), (StopReason.REPETITION_GUARD, None), (1.0, "بدنا نخيم")])
        self.assertEqual(calls, [("a.wav", Strategy.DEFAULT), ("a.wav", Strategy.CLEAR_SPEECH),
                                 ("a.wav", Strategy.STABLE_DECODE)])
        self.assertIn("best_effort", manifest["takes"][0]["checks"])

    def test_unconfirmed_reference_tries_alternate_then_returns_to_primary(self):
        error = TakeError("unconfirmed_reference_speech")
        calls, manifest = self.run_line_attempts([(error, None), (error, None), (1.0, "بدنا نخيم هون")])
        self.assertEqual(calls, [("a.wav", Strategy.DEFAULT), ("a-alt.wav", Strategy.CLEAR_SPEECH),
                                 ("a.wav", Strategy.CLEAR_SPEECH)])
        self.assertEqual(len(manifest["takes"]), 1)

    def test_retake_inputs_use_the_reference_of_the_kept_attempt(self):
        error = TakeError("unconfirmed_reference_speech")
        for heard, soft in [("بدنا نخيم هون", False), ("بدنا نخيم", True)]:
            with self.subTest(soft=soft):
                retake_inputs = {}
                outcomes = [(error, None), (1.0, heard), (StopReason.REPETITION_GUARD, None)]
                _, manifest = self.run_line_attempts(outcomes, retake_inputs=retake_inputs)
                self.assertEqual("best_effort" in manifest["takes"][0]["checks"], soft)
                line, reference, has_fade = retake_inputs["t1"]
                self.assertTrue(has_fade)
                self.assertEqual(reference.name, "a-alt.wav")
                self.assertEqual(line["text"], "بدنا نخيّم هون.")
                self.assertEqual(line["end"], 2)

    def test_unmatched_take_gets_fresh_attempts_then_review_flag(self):
        calls, manifest = self.run_line_attempts([(1.0, "بدنا نخيم هون", "unmatched")] * 3)
        self.assertEqual(len(calls), 3)
        self.assertIn("voice not matched", manifest["takes"][0]["checks"])

    def test_actor_pitch_overrules_wrong_design_gender(self):
        import numpy as np
        from app.voice.designed import design_gender, voice_descriptions
        from app.voice.genders import speaker_pitches

        rate = 8000
        signal = 0.3 * np.sin(2 * np.pi * 260 * np.arange(rate) / rate)
        turns = [{"speakerId": "a", "start": 0, "end": 1}]
        pitches = speaker_pitches(signal, rate, turns)
        self.assertAlmostEqual(pitches["a"], 260, delta=5)
        self.assertRegex(voice_descriptions({"a": design_gender("male", pitches["a"])}, turns, pitches)["a"], r"^female, .*high pitch$")

    def test_low_pitch_descriptions_use_every_variant_at_most_once(self):
        from app.voice.designed import VARIANTS, voice_descriptions

        genders = dict.fromkeys("abcdefghi", "male")
        pitches = dict.fromkeys("abcd", 95)
        descriptions = voice_descriptions(genders, [], pitches)
        self.assertEqual(len(set(descriptions[s] for s in "abcd")), 4)
        self.assertEqual(set(descriptions.values()), set(VARIANTS["male"]))
        self.assertTrue(descriptions["d"].endswith("very low pitch"))

    def test_speaker_levels_are_anchored_to_original_dialogue(self):
        import numpy as np
        from app.export import render

        tone = np.tile([[1., 1.], [-1., -1.]], (2400, 1))
        bed = tone * 0.25
        original = bed + tone * 10 ** (-29.9 / 20)
        anchor = render.dialogue_level(original, bed, [(0, len(tone) / render.RATE)])
        takes = [({"speakerId": speaker}, tone * 10 ** (db / 20))
                 for speaker, db in [("a", -12.1), ("a", -11.7), ("a", -12.6), ("b", -20.1)]]
        for _, samples in render.match_speaker_levels(takes, anchor):
            self.assertAlmostEqual(20 * np.log10(render.speech_level(samples)), -29.9,
                                   delta=render.LOUDNESS_TOLERANCE_DB)

    def test_final_takes_match_speaker_median_loudness(self):
        import numpy as np
        from app.export.render import LOUDNESS_TOLERANCE_DB, match_speaker_levels, speech_level

        cue = {"speakerId": "a"}
        signal = np.tile([[0.1, 0.1], [-0.1, -0.1]], (2400, 1))
        matched = match_speaker_levels([(cue, signal * gain) for gain in (0.5, 1, 2)])
        target = speech_level(signal)
        for _, samples in matched:
            self.assertLessEqual(abs(20 * np.log10(speech_level(samples) / target)), LOUDNESS_TOLERANCE_DB)
            self.assertLess(np.max(np.abs(samples)), 1)

    def test_close_take_is_kept_as_best_effort_after_every_attempt_fails(self):
        _, manifest = self.run_line_attempts([(1.0, "بدنا نخييييييييييم هون"), (1.0, "بدنا"), (1.0, "كلام تاني")])
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1"])
        self.assertIn("best_effort", manifest["takes"][0]["checks"])
        self.assertEqual(manifest["failures"], [])

    def test_a_best_effort_take_names_the_provider_that_voiced_it(self):
        # A later attempt can be converted (its name changes) while an earlier one is kept.
        _, manifest = self.run_line_attempts([(1.0, "بدنا نخييييييييييم هون", "test"),
                                              (1.0, "بدنا", "test+seed-vc"),
                                              (1.0, "كلام تاني", "test+seed-vc")])
        self.assertIn("best_effort", manifest["takes"][0]["checks"])
        self.assertEqual(manifest["takes"][0]["provider"], "test")

    def test_ending_only_failure_retries_with_the_speech_strategy(self):
        calls, manifest = self.run_line_attempts(
            [(1.0, "بدنا نخيم هون س")] * 3 + [(1.0, "بدنا نخيم هون")])
        self.assertEqual(calls, [("a.wav", Strategy.DEFAULT)] +
                         [("a.wav", Strategy.CLEAR_SPEECH)] * 3)
        self.assertNotIn("best_effort", manifest["takes"][0]["checks"])

    def test_ending_only_failures_keep_the_best_take_for_review_after_two_extra_attempts(self):
        calls, manifest = self.run_line_attempts(
            [(1.0, "بدنا نخيم هون سس")] * 4 + [(0.8, "بدنا نخيم هون س")])
        self.assertEqual(len(calls), 5)
        self.assertEqual(manifest["failures"], [])
        take, = manifest["takes"]
        self.assertEqual(take["duration"], 0.8)
        self.assertIn("best_effort", take["checks"])
        self.assertIn("ending_unconfirmed", take["checks"])

    def test_normal_attempt_with_missing_words_disqualifies_ending_retries(self):
        calls, manifest = self.run_line_attempts(
            [(1.0, "بدنا نخيم هون س"), (1.0, "بدنا نخيم"), (1.0, "بدنا نخيم هون س")])
        self.assertEqual(len(calls), 3)
        self.assertIn("best_effort", manifest["takes"][0]["checks"])

    def test_extra_attempt_with_missing_words_does_not_disqualify_ending_fallback(self):
        calls, manifest = self.run_line_attempts(
            [(1.0, "بدنا نخيم هون س")] * 3 + [(0.8, "بدنا نخيم")] * 2)
        self.assertEqual(len(calls), 5)
        self.assertEqual(manifest["failures"], [])
        take, = manifest["takes"]
        self.assertEqual(take["duration"], 1.0)
        self.assertIn("best_effort", take["checks"])
        self.assertIn("ending_unconfirmed", take["checks"])

    def test_extra_attempt_four_can_drop_a_word_and_keep_the_best_normal_take(self):
        _, manifest = self.run_line_attempts([
            (1.0, "بدنا نخيم هون سس"), (0.9, "بدنا نخيم هون س"),
            (0.8, "بدنا نخيم هون سس"), (0.7, "بدنا نخيم"),
            (StopReason.TOKEN_LIMIT, None),
        ])
        take, = manifest["takes"]
        self.assertEqual(take["duration"], 0.9)
        self.assertIn("best_effort", take["checks"])
        self.assertEqual(manifest["failures"], [])

    def test_garbled_or_overlong_takes_are_never_kept(self):
        for expected, heard, duration in (
            ("بدنا نخيم هون", "كلام تاني", 1.0),
            ("انا عايز اروح البيت النهارده بدري", "انا", 1.0),
            ("بدنا نخيم هون", "بدنا نخيم هون", 3.0),
        ):
            with self.subTest(expected=expected, heard=heard, duration=duration):
                _, manifest = self.run_line_attempts([(duration, heard)] * 3, expected=expected)
                self.assertEqual(manifest["takes"], [])
                self.assertEqual(manifest["failures"][0]["attempts"], 3)

    def test_single_missing_word_still_keeps_a_flagged_take(self):
        for expected, heard in (
            ("بدنا نخيم هون", "بدنا نخيم"),
            ("انا عايز اروح البيت", "انا عايز البيت"),
            ("ممكن نطلع بكره الصبح", "ممكن بكره الصبح"),
        ):
            with self.subTest(expected=expected, heard=heard):
                _, manifest = self.run_line_attempts([(1.0, heard)] * 3, expected=expected)
                take, = manifest["takes"]
                self.assertIn("best_effort", take["checks"])
                self.assertIn("missing_words", take["checks"])

    def test_option_b_keeps_the_best_soft_take_despite_hard_failures(self):
        for outcomes in (
            [(0.8, "بدنا"), (1.0, "بدنا نخيم"), (0.9, "بدنا")],
            [(StopReason.TOKEN_LIMIT, None), (3.0, "بدنا نخيم هون"), (1.0, "بدنا نخيم")],
        ):
            with self.subTest(outcomes=outcomes):
                calls, manifest = self.run_line_attempts(outcomes)
                self.assertEqual(len(calls), 3)
                take, = manifest["takes"]
                self.assertEqual(take["duration"], 1.0)
                self.assertIn("best_effort", take["checks"])
                self.assertEqual(manifest["failures"], [])

    def test_option_b_leaves_all_hard_failures_in_english(self):
        _, manifest = self.run_line_attempts([
            (StopReason.TOKEN_LIMIT, None), (3.0, "بدنا نخيم هون"), (1.0, None)])
        self.assertEqual(manifest["takes"], [])
        self.assertEqual(manifest["failures"][0]["attempts"], 3)

    def test_option_b_requires_negations_and_prefers_a_take_that_keeps_them(self):
        review, adapted, refs = inputs()
        adapted["lines"][0]["text"] = "انا مش رايح البيت النهارده"
        dropped = (1.0, "انا رايح البيت النهارده")
        with mock.patch(f"{__name__}.inputs", return_value=(review, adapted, refs)):
            _, missing = self.run_line_attempts([dropped] * 3)
            _, kept = self.run_line_attempts([dropped, (0.8, "انا مش رايح البيت"), dropped])
        self.assertEqual(missing["takes"], [])
        self.assertEqual(len(missing["failures"]), 1)
        take, = kept["takes"]
        self.assertEqual(take["duration"], 0.8)
        self.assertIn("best_effort", take["checks"])

    def test_added_negation_retries_and_leaves_the_line_in_english(self):
        for expected, heard in (
            ("انا جاي", "انا مش جاي"),
            ("روح هناك دلوقتي", "لا روح هناك دلوقتي"),
            ("انا عايز اروح البيت", "انا مش عايز اروح البيت"),
        ):
            with self.subTest(expected=expected, heard=heard):
                self.assertTrue(review_take(expected, heard, StopReason.COMPLETE).changes_negation)
                calls, manifest = self.run_line_attempts([(1.0, heard)] * 3, expected=expected)
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[1][1], Strategy.CLEAR_SPEECH)
                self.assertEqual(manifest["takes"], [])
                self.assertEqual(manifest["failures"][0]["attempts"], 3)

    def test_correct_negation_wins_after_an_attempt_that_adds_one(self):
        calls, manifest = self.run_line_attempts(
            [(1.0, "انا مش جاي"), (0.8, "انا جاي")], expected="انا جاي")
        self.assertEqual(len(calls), 2)
        take, = manifest["takes"]
        self.assertEqual(take["duration"], 0.8)
        self.assertNotIn("best_effort", take["checks"])
        self.assertEqual(manifest["failures"], [])

    def test_attached_negation_drops_leave_the_line_in_english(self):
        for expected, heard in (
            ("انا تعبان ومش عايز اروح", "انا تعبان وعايز اروح"),
            ("انا تعبان ومش عايز اروح", "انا تعبان و عايز اروح"),
            ("ولن يعود ابدا", "ويعود ابدا"),
            ("فلا تخاف خالص", "فتخاف خالص"),
            ("وماكانش موجود هنا", "وكان موجود هنا"),
            ("ولم", "و"),
            ("ولم يذهب", "و يذهب"),
            ("وليس", "و"),
            ("وليس هنا", "و هنا"),
            ("وما تقلقش", "وتقلقش"),
            ("ومفيش حد", "وفيه حد"),
            ("هو جه ومعرفش حاجه", "هو جه وعرف حاجه"),
            ("قالي ومحدش صدقه", "قالي وحد صدقه"),
            ("ومكانش موجود هنا", "وكان موجود هنا"),
            ("ومبيحبش القهوه", "وبيحب القهوه"),
        ):
            with self.subTest(expected=expected, heard=heard):
                self.assertTrue(review_take(expected, heard, StopReason.COMPLETE).changes_negation)
                calls, manifest = self.run_line_attempts([(1.0, heard)] * 3, expected=expected)
                self.assertEqual(len(calls), 3)
                self.assertEqual(manifest["takes"], [])
                self.assertEqual(manifest["failures"][0]["attempts"], 3)

    def test_joined_ma_is_clean_in_both_directions(self):
        for joined, spaced in (
            ("مابعرف شو صار", "ما بعرف شو صار"), ("مافي حدا هون", "ما في حدا هون"),
            ("ماعندي وقت", "ما عندي وقت"), ("ماحدا اجا", "ما حدا اجا"),
            ("ماقدرت انام", "ما قدرت انام"), ("ماكان في حدا", "ما كان في حدا"),
            ("مابدي اروح", "ما بدي اروح"), ("مالك يا ابني", "ما لك يا ابني"),
            ("ماله", "ما له"), ("انت مالك", "انت ما لك"),
            ("وماله", "وما له"), ("ماشفته", "ما شفته"),
            ("ماشي الحال", "ما شي الحال"), ("ماقلتلك", "ما قلتلك"),
            ("وماعندي", "و ما عندي"), ("وماعندي", "وما عندي"),
            ("فمابعرف", "فما بعرف"),
        ):
            for expected, heard in ((joined, spaced), (spaced, joined)):
                with self.subTest(expected=expected, heard=heard):
                    calls, manifest = self.run_line_attempts([(1.0, heard)] * 3, expected=expected)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(manifest["failures"], [])
                    self.assertNotIn("best_effort", manifest["takes"][0]["checks"])

    def test_joined_ma_with_stem_spelling_variants(self):
        for left, right, clean in (
            ("ماعنده وقت", "ما عندو وقت", True),
            ("ماعرفته", "ما عرفتو", True),
            ("ماحكيتله", "ما حكيتلو", True),
            ("ماله", "ما لو", True),
            ("وماله", "وما لو", True),
            ("ماشفته", "ما شفتو", True),
            ("ماقلتلك", "ما قولتلك", True),
            ("مافي حدا", "ما فيه حدا", True),
            ("مافيه احد", "ما فيه احد", True),
            ("ماقدرت انام", "ما قدرتش انام", False),
            ("مابعرف", "ما بعرفش", False),
            ("مكانش هنا", "ما كان هنا", False),
        ):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    calls, manifest = self.run_line_attempts([(1.0, heard)] * 5, expected=expected)
                    self.assertFalse(manifest["failures"])
                    take, = manifest["takes"]
                    if clean:
                        self.assertEqual(len(calls), 1)
                        self.assertNotIn("best_effort", take["checks"])
                    elif "best_effort" in take["checks"]:
                        self.assertTrue(set(take["checks"]).intersection(SOFT_SCREENING_ISSUES))

    def test_negation_alignment_matrix(self):
        forms = {
            "particle": "مش {}", "joined": "ما{}", "spaced": "ما {}",
            "circumfix": "م{}ش", "wala": "ولا {}", "la": "لا {}",
            "lam": "لم {}", "lan": "لن {}", "laysa": "ليس {}",
        }
        for stem, spelling in (("شوفته", "شفته"), ("وريته", "ووريته"), ("فاتته", "فتته")):
            for name, form in forms.items():
                for prefix in ("", "و", "ف"):
                    negated = prefix + form.format(stem)
                    for change, heard in (
                        ("same", negated),
                        ("spelling", prefix + form.format(spelling)),
                        ("waw_suffix", prefix + form.format(stem[:-1] + "و")),
                        ("shin_suffix", prefix + form.format(stem + "ش")),
                        ("drop", (prefix + " " if prefix else "") + stem),
                        ("add", negated),
                    ):
                        expected = ((prefix + " " if prefix else "") + stem
                                    if change == "add" else negated)
                        with self.subTest(stem=stem, form=name, prefix=prefix, change=change):
                            review = review_take(expected, heard, StopReason.COMPLETE)
                            english = change in ("drop", "add")
                            self.assertEqual(review.changes_negation, english)
                            calls, manifest = self.run_line_attempts([(1.0, heard)] * 5, expected=expected)
                            if english:
                                self.assertEqual(len(calls), 3)
                                self.assertFalse(manifest["takes"])
                                self.assertEqual(len(manifest["failures"]), 1)
                            else:
                                self.assertFalse(manifest["failures"])
                                take, = manifest["takes"]
                                if "best_effort" in take["checks"]:
                                    self.assertTrue(set(take["checks"]).intersection(SOFT_SCREENING_ISSUES))
                                else:
                                    self.assertEqual(len(calls), 1)

    def test_joined_ma_changes_leave_the_line_in_english(self):
        for joined, bare in (
            ("ماعندي وقت", "عندي وقت"), ("انا ماعندي فلوس", "انا عندي فلوس"),
            ("مابعرف شو صار", "بعرف شو صار"), ("مابدي اروح", "بدي اروح"),
            ("ماكان في حدا", "كان في حدا"), ("ماقدرت انام", "قدرت انام"),
            ("مافي حدا هون", "في حدا هون"), ("ماشفته", "شفته"),
            ("وماله", "وله"), ("فماعندي وقت", "فعندي وقت"),
            ("وماعندي وقت", "وعندي وقت"), ("وماعندي وقت", "عندي وقت"),
            ("ماعندي وقت", "وعندي وقت"), ("هو ماشفنيش", "هو شفنيش"),
            ("مابعرفش", "بعرفش"), ("ماعرفتش", "عرفتش"),
            ("مافيه حد", "فيه حد"), ("مافيه احد هنا", "فيه احد هنا"),
            ("مافيه شي", "فيه شي"), ("لا مافيه", "لا فيه"),
            ("هو ماوصل", "هو وصل"), ("ماوصل لسا", "وصل لسا"),
            ("ماوقع", "وقع"), ("ماوجد", "وجد"), ("مافات الوقت", "فات الوقت"),
            ("وماوصل", "ووصل"),
            ("ماله", "اله"), ("مالي حدا", "الي حدا"),
            ("مالك حق", "الك حق"), ("ماحد جه", "احد جه"),
            ("مارس", "ارس"),  # Same clipped-meem spelling, even in an ordinary word.
            ("ماعندى", "عندي"), ("مابدّي", "بدي"), ("ماكينه جديده", "كينه جديده"),
        ):
            for expected, heard in ((joined, bare), (bare, joined)):
                with self.subTest(expected=expected, heard=heard):
                    self.assertTrue(review_take(expected, heard, StopReason.COMPLETE).changes_negation)
                    calls, manifest = self.run_line_attempts([(1.0, heard)] * 3, expected=expected)
                    self.assertEqual(len(calls), 3)
                    self.assertEqual(manifest["takes"], [])
                    self.assertEqual(manifest["failures"][0]["attempts"], 3)

    def test_unchanged_ma_initial_words_are_clean(self):
        for word in ("ماشي", "ماما", "مايه", "مال", "المال", "ماضي", "مارس"):
            with self.subTest(word=word):
                self.assertEqual(review_take(word, word, StopReason.COMPLETE).issues, ())

    def test_ordinary_ma_spelling_changes_do_not_change_negation(self):
        for left, right in (
            ("ماشي", "مشي"), ("مايه", "ميه"), ("مانع", "منع"),
            ("ماهر", "مهر"), ("المال", "مال"), ("الماضي", "ماضي"),
            ("مارس", "المارس"), ("ماهر", "الماهر"), ("ماما", "مامه"),
            ("ماما", "مام"), ("مايه", "الميه"), ("عنده مال", "عنده المال"),
        ):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    _, manifest = self.run_line_attempts([(1.0, heard)] * 5, expected=expected)
                    self.assertFalse(manifest["failures"])
                    self.assertFalse(review_take(expected, heard, StopReason.COMPLETE).changes_negation)

    def test_circumfix_lookalikes_with_longer_endings_keep_review(self):
        for left, right in (
            ("دول ناس مدهشين", "دول ناس مدهش"), ("الشقه مفروشات", "الشقه مفروش"),
            ("معرفش", "معرفشي"), ("مكانش", "مكانشي"), ("مبحبش", "مبحبشوش"),
        ):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    _, manifest = self.run_line_attempts([(1.0, heard)] * 5, expected=expected)
                    take, = manifest["takes"]
                    self.assertIn("best_effort", take["checks"])
                    self.assertIn("ending_unconfirmed", take["checks"])

    def test_negation_lookalikes_keep_ending_review(self):
        for left, right in (
            ("مدهشه", "مدهش"), ("مفروشه", "مفروش"), ("منعشه", "منعش"),
            ("مشي", "مش"), ("ومشي هناك", "ومش هناك"), ("ومعاش ابوه", "ومعاشه ابوه"),
        ):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    _, manifest = self.run_line_attempts([(1.0, heard)] * 5, expected=expected)
                    take, = manifest["takes"]
                    self.assertIn("best_effort", take["checks"])
                    self.assertIn("ending_unconfirmed", take["checks"])

    def test_negation_lookalikes_with_articles_are_clean(self):
        for left, right in (
            ("ومشمش وتفاح", "والمشمش والتفاح"), ("متوحش", "المتوحش"),
            ("خد معاش", "خد المعاش"), ("فمشمش", "فالمشمش"),
        ):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    self.assertEqual(review_take(expected, heard, StopReason.COMPLETE).issues, ())

    def test_real_circumfix_changes_still_leave_the_line_in_english(self):
        for left, right in (("ومعرفش", "وعرف"), ("مكانش", "كان")):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    calls, manifest = self.run_line_attempts([(1.0, heard)] * 3, expected=expected)
                    self.assertEqual(len(calls), 3)
                    self.assertEqual(manifest["takes"], [])
                    self.assertEqual(manifest["failures"][0]["attempts"], 3)

    def test_attached_waw_before_la_is_a_clean_spelling_variant(self):
        for expected, heard in (("ولا حاجه", "و لا حاجه"), ("و لا حاجه", "ولا حاجه")):
            with self.subTest(expected=expected):
                calls, manifest = self.run_line_attempts([(1.0, heard)], expected=expected)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("best_effort", manifest["takes"][0]["checks"])
                self.assertEqual(manifest["failures"], [])

    def test_definite_article_exempts_weak_feminine_endings(self):
        for expected, heard in (
            ("بص على النحله", "بص على النحل"),
            ("بص على النحله فوق الزهره", "بص على النحل فوق الزهرة"),
            ("دي المدرسه", "دي المدرس"),
        ):
            for left, right in ((expected, heard), (heard, expected)):
                with self.subTest(left=left, right=right):
                    self.assertEqual(review_take(left, right, StopReason.COMPLETE).issues, ())

    def test_meaning_changing_short_words_stay_distinct(self):
        for left, right in (("لا", "له"), ("لا", "ليه"), ("مين", "من"),
                            ("انه", "انا"), ("منه", "منا"), ("عنه", "عنا"),
                            ("ميت", "مت"), ("خير", "خر"), ("فين", "فن")):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    self.assertIn("missing_words", review_take(
                        expected + " هناك", heard + " هناك", StopReason.COMPLETE).issues)

    def test_distinct_numbers_never_match(self):
        for left, right in ((8, 80), (4, 40), (6, 60), (15, 50), (2, 12),
                            (13, 30), (7, 70), (9, 90), (5, 50)):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    self.assertIn("missing_words", review_take(
                        f"خد {expected} جنيه", f"خد {heard} جنيه", StopReason.COMPLETE).issues)

    def test_number_construct_form_before_noun_matches(self):
        for left, right in (
            ("عندي 3 ساعات", "عندي تلات ساعات"), ("3 ساعات", "تلات ساعات"),
            ("خد 4 كتب", "خد اربع كتب"), ("8 ساعات", "تمن ساعات"),
        ):
            for expected, heard in ((left, right), (right, left)):
                with self.subTest(expected=expected, heard=heard):
                    self.assertEqual(review_take(expected, heard, StopReason.COMPLETE).issues, ())

    def test_screening_accepts_short_egyptian_spelling_and_number_variants(self):
        for expected, heard in (
            ("كده", "كدا"), ("ده", "دا"), ("في البيت", "فالبيت"),
            ("في البيت", "ف البيت"), ("ب البيت", "بالبيت"), ("علي الترابيزه", "عالترابيزه"),
            ("شيء", "شي"), ("شيء", "شئ"), ("هو", "هوا"), ("هي", "هيا"),
            ("يلا", "يالا"), ("طب", "طيب"), ("ما تقلقش", "متقلقش"),
            ("خمستاشر", "15"), ("عشرين", "20"), ("عشرين", "٢٠"),
        ):
            for left, right in ((expected, heard), (heard, expected)):
                with self.subTest(expected=left, heard=right):
                    self.assertEqual(review_take(left, right, StopReason.COMPLETE).issues, ())

    def test_screening_detects_dropped_negation(self):
        for expected, heard in (
            ("انا مش رايح", "انا رايح"), ("لا تروح هناك", "تروح هناك"),
            ("ما تقلقش", "تقلقش"), ("متقلقش", "تقلقش"), ("ما تقلق", "تقلق"),
            ("لا مش هروح", "له مش هروح"), ("مفيش حد", "فيه حد"),
            ("لم يذهب", "يذهب"), ("لن يعود", "يعود"), ("ليس هنا", "هنا"),
            ("ولا حاجه", "حاجه"),
        ):
            with self.subTest(expected=expected):
                result = review_take(expected, heard, StopReason.COMPLETE)
                self.assertIn("missing_words", result.issues)
                self.assertTrue(result.changes_negation)

    def test_screening_detects_lost_heh_endings(self):
        for expected, heard in (
            ("مستمتعه جدا", "مستمتع جدا"), ("مستمتعة جدا", "مستمتع جدا"),
            ("معه كتاب", "مع كتاب"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(review_take(expected, heard, StopReason.COMPLETE).issues,
                                 ("ending_unconfirmed",))

    def test_screening_detects_word_final_yeh_even_before_more_words(self):
        for expected, heard in (
            ("افردي", "افرد"), ("تحياتي", "تحيات"),
            ("افردي العجينة", "افرد العجينة"),
            ("تحياتي للجميع", "تحيات للجميع"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(review_take(expected, heard, StopReason.COMPLETE).issues,
                                 ("ending_unconfirmed",))

    def test_a_take_with_an_extra_vocalization_is_not_kept(self):
        _, manifest = self.run_line_attempts([(1.0, "آه بدنا نخيم هون")] * 3)
        self.assertEqual(manifest["takes"], [])
        self.assertEqual([row["turnId"] for row in manifest["failures"]], ["t1"])

    def test_an_unscripted_short_hum_is_never_kept(self):
        for heard in ("hm بدنا نخيم هون", "همم بدنا نخيم هون"):
            with self.subTest(heard=heard):
                _, manifest = self.run_line_attempts([(1.0, heard)] * 3)
                self.assertEqual(manifest["takes"], [])
                self.assertEqual([row["turnId"] for row in manifest["failures"]], ["t1"])

    def test_a_held_scripted_reaction_passes_but_a_cut_one_stays_in_english(self):
        review, adapted, refs = inputs()
        adapted["lines"][0]["text"] = "آه؟"
        with mock.patch(f"{__name__}.inputs", return_value=(review, adapted, refs)):
            _, kept = self.run_line_attempts([(1.0, "آهههه")] * 3)
            _, cut = self.run_line_attempts([(1.0, "آ")] * 3)
        self.assertEqual([take["turnId"] for take in kept["takes"]], ["t1"])
        self.assertEqual(kept["failures"], [])
        self.assertEqual(cut["takes"], [])
        self.assertEqual([row["turnId"] for row in cut["failures"]], ["t1"])

    def test_an_extra_held_oh_is_never_kept(self):
        for heard in ("أووو بدنا نخيم هون", "أووو بدنا نخيييييييم هون"):
            with self.subTest(heard=heard):
                _, manifest = self.run_line_attempts([(1.0, heard)] * 3)
                self.assertEqual(manifest["takes"], [])
                self.assertEqual([(row["turnId"], row["attempts"])
                                  for row in manifest["failures"]], [("t1", 3)])

    def test_scripted_hum_with_an_alternate_spelling_is_kept_strictly(self):
        review, adapted, refs = inputs()
        adapted["lines"][0]["text"] = "همم؟"
        with mock.patch(f"{__name__}.inputs", return_value=(review, adapted, refs)):
            _, manifest = self.run_line_attempts([(1.0, "ممم")] * 3)
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1"])
        self.assertIn("asr_confirmed_ending", manifest["takes"][0]["checks"])
        self.assertNotIn("best_effort", manifest["takes"][0]["checks"])
        self.assertEqual(manifest["failures"], [])

    def test_an_unrelated_reaction_stays_in_english(self):
        review, adapted, refs = inputs()
        adapted["lines"][0]["text"] = "آهههه؟"
        with mock.patch(f"{__name__}.inputs", return_value=(review, adapted, refs)):
            _, manifest = self.run_line_attempts([(1.0, "ياه")] * 3)
        self.assertEqual(manifest["takes"], [])
        self.assertEqual([row["turnId"] for row in manifest["failures"]], ["t1"])

    def test_provider_settings_follow_the_retry_strategy(self):
        line = {"start": 0, "end": 2, "text": "ا" * 19}  # natural length just exceeds the cue, within MAX_SQUEEZE
        budgets = {strategy: chatterbox_settings(line, strategy) for strategy in Strategy}
        self.assertEqual(budgets[Strategy.DEFAULT], (175, 0.64, 2.55))
        self.assertEqual(budgets[Strategy.FIT_CUE], (58, 0.54, 2.55))
        self.assertEqual(budgets[Strategy.CLEAR_SPEECH], (175, 0.54, 2.55))
        self.assertEqual(budgets[Strategy.STABLE_DECODE], (175, 0.54, 2.8))

        self.assertEqual(omnivoice_options(line, 1, Strategy.DEFAULT), {"num_step": 32, "duration": 1.8})
        for attempt, scale in ((2, 0.95), (3, 0.9)):
            fit = omnivoice_options(line, attempt, Strategy.FIT_CUE)
            self.assertEqual(fit["num_step"], 32)
            self.assertAlmostEqual(fit["duration"], 1.8 * scale)
        self.assertEqual(omnivoice_options(line, 2, Strategy.CLEAR_SPEECH), {"num_step": 40, "duration": 1.8})
        self.assertEqual(omnivoice_options(line, 2, Strategy.STABLE_DECODE),
                         {"num_step": 40, "duration": 1.8, "position_temperature": 2.0})

    def test_a_short_line_keeps_its_natural_length_in_a_long_cue(self):
        line = {"start": 0, "end": 3.03, "text": "عندنا"}
        self.assertAlmostEqual(omnivoice_options(line, 1, Strategy.DEFAULT)["duration"], local.natural_seconds(line["text"]))
        self.assertLess(local.natural_seconds(line["text"]), 1.5)

    def test_screening_finds_word_loss_even_with_spelling_changes(self):
        # A long matching line can hide an omitted word when another word changes spelling.
        cases = (
            ("النهارده من دواعي سروري اني اقابلك يا انسه مها",
             "النهارده من دواعي سرور نقابلك يا انسمها"),
            ("ليه نقلتي شنطه مدرستي الجديده هناك",
             "لنقلتي شنطه مدرستي الجديده هناك"),
            ("حطيت علبه نحل صغيره جنب سور الحديقه", "حطيت علشان حل صغيره جنب سور الحديقه"),
            ("اتصل بيا عشان لو المروحه وقفت", "اتصل بيا عشان لو الموقف"),
            ("الكتاب الازرق فوق الرف جنب الباب", "الازرق الكتاب فوق الرف جنب الباب"),
        )
        for expected, heard in cases:
            with self.subTest(expected=expected):
                self.assertIn("missing_words", review_take(expected, heard, StopReason.COMPLETE).issues)

    def test_screening_requires_the_final_letter(self):
        # A nearly identical final word used to pass the suffix similarity gate.
        for expected, heard in (
            ("انا مبسوطه", "انا مبسوط"),
            ("ده كرسي", "ده كرس"),
        ):
            with self.subTest(expected=expected):
                self.assertIn("ending_unconfirmed", review_take(expected, heard, StopReason.COMPLETE).issues)

    def test_screening_accepts_spacing_and_spelling_variants(self):
        for expected, heard in (
            ("هاتلي الكتاب", "هات لي الكتاب"),
            ("هات لي الكتاب", "هاتلي الكتاب"),
            ("اكتر", "اكثر"),
            ("هارجع", "هرجع"),
            ("معنديش", "ما عنديش"),
        ):
            with self.subTest(expected=expected):
                self.assertTrue(review_take(expected, heard, StopReason.COMPLETE).eligible)

    def test_screening_reads_digits_as_number_words(self):
        result = review_take("أربعة، تلاتة، اتنين، واحد", "4 3 2 1", StopReason.COMPLETE)
        self.assertEqual(result.issues, ())

    def test_reference_extraction_uses_source_samples_and_skips_overlapping_window(self):
        review, _, _ = inputs()
        review["turns"][1]["overlap"] = True
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.wav"
            with wave.open(str(source), "wb") as track:
                track.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                for marker in range(1, 8):
                    track.writeframes(struct.pack("<h", marker) * 8000)

            refs = extract_references(root, source, review)
            self.assertEqual([(r["speakerId"], r["start"], r["end"]) for r in refs],
                             [("a", 0, 2), ("b", 6, 7)])
            paths = validate_references(refs, review, root)
            for speaker, first, last in (("a", 1, 2), ("b", 7, 7)):
                with wave.open(str(paths[speaker]), "rb") as track:
                    self.assertEqual(track.readframes(1), struct.pack("<h", first))
                    track.setpos(track.getnframes() - 1)
                    self.assertEqual(track.readframes(1), struct.pack("<h", last))
            with self.assertRaisesRegex(ValueError, "clean turn"):
                validate_references([dict(refs[0], speakerId="b")], review, root)
            primary, alternate = extract_reference_sets(root, source, review, count=2)
            self.assertEqual([(r["speakerId"], r["start"], r["end"]) for r in primary],
                             [("a", 0, 2), ("b", 6, 7)])
            self.assertEqual([(r["speakerId"], r["start"], r["end"]) for r in alternate], [("a", 5, 6)])
            self.assertNotEqual(primary[0]["audioPath"], alternate[0]["audioPath"])
            review["turns"][2]["end"] = 5.5  # too short to clone a voice from
            _, alternate = extract_reference_sets(root, source, review, count=2)
            self.assertEqual(alternate, [])

    def test_reference_prefers_a_calm_turn_and_never_a_silent_one(self):
        turns = [
            {"id": "t1", "speakerId": "a", "start": 0, "end": 6, "overlap": False, "text": "Are"},
            {"id": "t2", "speakerId": "a", "start": 6, "end": 9, "overlap": False, "text": "You're ready."},
            {"id": "t3", "speakerId": "a", "start": 9, "end": 14, "overlap": False, "text": "Go, go, go!"},
            {"id": "t4", "speakerId": "a", "start": 14, "end": 18, "overlap": False, "text": "Well, perfect."},
            {"id": "t5", "speakerId": "a", "start": 18, "end": 20, "overlap": False, "text": "Nothing to worry about."},
        ]
        review = {"version": 1, "sourceId": "a" * 64, "revision": 2, "approved": True, "turns": turns}
        # t1 near silence, t3 shouted, t4 clipped; t2 and t5 calm.
        levels = [(2, 2), (3000, 6000), (9000, 20000), (4000, 32767), (3000, 6000)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.wav"
            with wave.open(str(source), "wb") as track:
                track.setparams((1, 2, 100, 0, "NONE", "not compressed"))
                for turn, (level, peak) in zip(turns, levels):
                    count = round((turn["end"] - turn["start"]) * 100)
                    track.writeframes(struct.pack("<h", peak) + struct.pack("<h", level) * (count - 1))
            sets = extract_reference_sets(root, source, review, count=3)
            picked = [[(r["start"], r["end"]) for r in group] for group in sets]
            self.assertEqual(picked, [[(6, 9)], [(18, 20)], [(9, 14)]])

    def test_a_loud_blip_too_short_to_use_does_not_silence_the_real_sample(self):
        turns = [
            {"id": "t1", "speakerId": "a", "start": 0, "end": 2, "overlap": False, "text": "Okay."},
            {"id": "t2", "speakerId": "a", "start": 2, "end": 2.1, "overlap": False, "text": "Hm."},
        ]
        review = {"version": 1, "sourceId": "a" * 64, "revision": 2, "approved": True, "turns": turns}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.wav"
            with wave.open(str(source), "wb") as track:
                track.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                track.writeframes(struct.pack("<h", 500) * 16000 + struct.pack("<h", 12000) * 800)
            refs = extract_references(root, source, review)
            self.assertEqual([(r["start"], r["end"]) for r in refs], [(0, 2)])

    def test_unexpected_cohere_errors_are_not_hidden_by_the_fallback(self):
        with mock.patch.object(local, "CohereArabic", side_effect=TypeError("bug")), \
                mock.patch.object(local, "Whisper") as whisper:
            with self.assertRaises(TypeError):
                local.load_transcriber("/cache")
        whisper.assert_not_called()

    def test_shouted_turns_still_serve_a_speaker_with_nothing_calmer(self):
        review, _, _ = inputs()
        for turn in review["turns"]:
            turn["text"] = "Go!"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.wav"
            with wave.open(str(source), "wb") as track:
                track.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                track.writeframes(struct.pack("<h", 500) * 8000 * 7)
            refs = extract_references(root, source, review)
            self.assertEqual([(r["speakerId"], r["start"], r["end"]) for r in refs],
                             [("a", 0, 2), ("b", 3, 4)])

    def test_bracketed_reviewer_notes_are_not_voiced(self):
        review, adapted, refs = inputs()
        adapted["lines"][0]["text"] = "بدنا نخيّم هون. [غير واضح]"
        spoken = []

        class Provider:
            name = "test"

            def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
                spoken.append(line["text"])
                audio(path)
                return StopReason.COMPLETE

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio(root / "a.wav")
            audio(root / "b.wav")
            manifest = generate_takes(root, review, "palestinian", adapted, refs, Provider(),
                                      lambda _: "بدنا نخيم هون")
        self.assertEqual(spoken[0], "بدنا نخيّم هون.")
        self.assertIn("t1", [take["turnId"] for take in manifest["takes"]])

    def test_cohere_tags_for_silence_noise_and_music_are_not_words(self):
        self.assertEqual(spoken_text(" @@@فراغ "), "")
        self.assertEqual(spoken_text("♫ يلا @@@ضوضاء يلا"), "يلا يلا")

    def test_screening_falls_back_to_whisper_without_cohere(self):
        with mock.patch.object(local, "CohereArabic", side_effect=ImportError("old transformers")), \
                mock.patch.object(local, "Whisper", return_value="whisper") as whisper:
            self.assertEqual(local.load_transcriber("/cache"), "whisper")
        whisper.assert_called_once_with("/cache")

    def test_manifest_checks_cue_identity_completeness_and_path_containment(self):
        review, adapted, _ = inputs()
        manifest = {key: adapted[key] for key in ("version", "sourceId", "reviewRevision", "dialect")}
        manifest.update(takes=[dict(turnId="t1", speakerId="a", start=0, end=2,
                                    audioPath="take.wav", duration=0.5, provider="test", checks=["decoded_pcm"])],
                        failures=[dict(turnId=turn, speakerId=speaker, attempts=3, reason="Retry voice.")
                                  for turn, speaker in (("t2", "b"), ("t3", "a"))])
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as outside:
            root = Path(temporary)
            (root / "escape").symlink_to(outside, target_is_directory=True)
            path = root / "manifest.json"
            write_manifest(path, manifest, review, "palestinian", adapted, root)
            saved = path.read_bytes()
            self.assertEqual(read_manifest(path, review, "palestinian", adapted, root), manifest)
            for patch, reason in [
                ({"audioPath": "../take.wav"}, "job directory"),
                ({"audioPath": "escape/take.wav"}, "job directory"),
                ({"duration": float("inf")}, "duration"),
                ({"speakerId": "b"}, "speaker"),
                ({"end": 3}, "cue window"),
            ]:
                with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, reason):
                    broken = copy.deepcopy(manifest)
                    broken["takes"][0].update(patch)
                    write_manifest(path, broken, review, "palestinian", adapted, root)
                    self.fail("Bad results replaced the manifest")
            self.assertEqual(path.read_bytes(), saved)
            with self.assertRaisesRegex(ValueError, "missing its voice result"):
                write_manifest(path, dict(manifest, failures=[]), review, "palestinian", adapted, root)
            with self.assertRaisesRegex(ValueError, "different source, revision, or dialect"):
                read_manifest(path, dict(review, revision=3), "palestinian", adapted, root)
            path.write_bytes(saved.replace(b'"version": 1', b'"version": 1, "version": 1'))
            with self.assertRaisesRegex(ValueError, "repeated"):
                read_manifest(path, review, "palestinian", adapted, root)
