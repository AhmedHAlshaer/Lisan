import json
import subprocess
import sys
import tempfile
import unittest
import wave
from array import array
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from app.dialect.adapt import adapt
from app.dialect.local import DEFAULT_MODEL, QWEN35_MODEL, translate
from app.dialect.manifest import write_manifest
from app.dub_jobs import DubJob, DubJobs, LocalStages
from app.review import save_review
from app.voice import __main__ as voice_cli
from test_designed_voices import FakeProvider, write_wav
from test_dialect import without_shortening


GENDERS = {"a": "male", "b": "female"}


def transcript(*speakers):
    return {"version": 1, "sourceId": "c" * 64, "revision": 1, "approved": True, "turns": [
        {"id": f"turn-{i}", "speakerId": speaker, "text": "Ready?", "start": i, "end": i + 1,
         "overlap": False}
        for i, speaker in enumerate(speakers)
    ]}


def draft(targets, *, uncertain=False):
    return {turn_id: {"text": "جاهز؟", "uncertain": uncertain} for turn_id in targets}


def gender_fields(context):
    return [(line.get("speakerGender"), line.get("listenerGender")) for line in context]


class GenderContextTest(unittest.TestCase):
    def assert_context(self, review, genders, expected):
        def translator(dialect, context, targets):
            self.assertEqual(gender_fields(context), expected)
            for line, (speaker, listener) in zip(context, expected, strict=True):
                self.assertEqual("speakerGender" in line, speaker is not None)
                self.assertEqual("listenerGender" in line, listener is not None)
            return draft(targets)

        options = {} if genders is None else {"genders": genders}
        result = adapt(review, "egyptian", translator, **options)
        self.assertTrue(all(not line["issues"] for line in result["lines"]))

    def test_two_person_exchange_uses_the_other_speaker_as_listener(self):
        review = transcript("a", "b", "b", "a")
        self.assert_context(review, GENDERS, [
            ("male", "female"), ("female", "male"), ("female", "male"), ("male", "female"),
        ])

    def test_three_person_stretch_omits_listeners_even_during_back_and_forth(self):
        self.assert_context(transcript("a", "b", "a", "c"), {**GENDERS, "c": "female"}, [
            ("male", None), ("female", None), ("male", None), ("female", None),
        ])

    def test_known_listener_is_sent_even_when_the_speaker_is_unknown(self):
        review = transcript("a", "c", "a", "b")
        for turn in review["turns"][2:]:
            turn["start"] += 10
            turn["end"] += 10
        self.assert_context(review, GENDERS, [
            ("male", None), (None, "male"), ("male", "female"), ("female", "male"),
        ])

    def test_adapt_without_genders_keeps_the_old_context_and_output(self):
        self.assert_context(transcript("a", "b"), None, [(None, None), (None, None)])

    def test_monologue_sends_the_speaker_but_no_listener(self):
        self.assert_context(transcript("a", "a"), GENDERS, [("male", None), ("male", None)])

    def test_a_pause_of_exactly_three_seconds_keeps_the_exchange(self):
        for pause, expected in ((3.0, [("male", "female"), ("female", "male")]),
                                (3.01, [("male", None), ("female", None)])):
            with self.subTest(pause=pause):
                review = transcript("a", "b")
                second = review["turns"][1]
                second["start"] = review["turns"][0]["end"] + pause
                second["end"] = second["start"] + 1
                self.assert_context(review, GENDERS, expected)

    @staticmethod
    def instructions(model, context):
        target = context[0]["id"]
        with patch("app.dialect.local.request_ollama") as request:
            request.return_value = {"done_reason": "stop", "response": json.dumps({"lines": [
                {"id": target, "text": "جاهزة؟", "uncertain": False}
            ]})}
            translate("egyptian", context, [target], model=model)
        payload = request.call_args.args[1]
        return (payload["prompt"].split("<|ifm|im_end|>", 1)[0] if "prompt" in payload
                else payload["messages"][0]["content"])

    def test_both_model_prompts_use_the_same_agreement_rule(self):
        context = [{"id": "turn-0", "speakerId": "a", "text": "Are you ready?",
                    "speakerGender": "male", "listenerGender": "female"}]
        for model in (DEFAULT_MODEL, QWEN35_MODEL):
            with self.subTest(model=model):
                instructions = self.instructions(model, context)
                self.assertIn("first-person forms agree with speakerGender", instructions)
                self.assertIn("second-person forms agree with listenerGender", instructions)

    def test_prompts_without_gender_fields_have_no_agreement_check_but_the_masculine_default(self):
        context = [{"id": "turn-0", "speakerId": "a", "text": "Are you ready?"}]
        for model in (DEFAULT_MODEL, QWEN35_MODEL):
            with self.subTest(model=model):
                instructions = self.instructions(model, context)
                self.assertNotIn("agree with speakerGender", instructions)
                self.assertNotIn("agree with listenerGender", instructions)
                self.assertIn("When speakerGender is missing, use masculine", instructions)


class GenderPipelineTest(unittest.TestCase):
    def setUp(self):
        without_shortening(self)
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.upload = self.root / "upload"
        self.job_dir = self.upload / "job"
        self.job_dir.mkdir(parents=True)
        self.wav = self.upload / "analysis.wav"
        write_wav(self.wav, 3)
        self.review = transcript("a", "b")
        save_review(self.job_dir / "review.json", self.review)
        self.contexts = []
        # These lines carry no gendered words; the local clue model is never contacted.
        no_clues = {"done_reason": "stop", "message": {"content": json.dumps({"clues": []})}}
        clues = patch("app.dialect.gender_clues.request_ollama", return_value=no_clues)
        clues.start()
        self.addCleanup(clues.stop)
        # The gender model is not installed here, so the voice classifier decides unless a test installs it.
        model = patch("app.dub_jobs.decide_genders", side_effect=ValueError("The gender model is not installed."))
        self.model = model.start()
        self.addCleanup(model.stop)

    def stages(self):
        return LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), None,
                           names_dir=self.root / "names")

    def translate(self, dialect, context, targets, *, model):
        self.contexts.append(context)
        return draft(targets, uncertain=True)

    def adapt_job(self, stages, dialect):
        job = DubJob(self.upload, self.job_dir, "/dub", self.review, dialect)
        DubJobs(self.root, self.root, stages).run(job, "adapting")
        self.assertEqual(job.stage, "review", job.error)
        return job

    def test_unknown_gender_note_reaches_review_snapshot_and_is_counted(self):
        stages = self.stages()
        with patch.object(LocalStages, "classify_genders", return_value={"a": "male"}), \
                patch.object(LocalStages, "names", return_value={}), \
                patch("app.dub_jobs.translate", side_effect=self.translate):
            snapshot = self.adapt_job(stages, "egyptian").snapshot()
        self.assertEqual(snapshot["needsReview"], [
            {"turnId": "turn-1", "reason": "gender unknown, Arabic may use masculine forms"},
        ])
        self.assertEqual(snapshot["genderUnknownCount"], 1)

    def test_undecided_band_combines_weighted_votes_and_relative_dialogue_pitch(self):
        from app.voice import genders

        # A confident 180 Hz male stays male; a conflicting weak vote stays unknown.
        cases = [
            (91, 175, 0.50, {"a": "male", "b": "female"}),
            (100, 180, 0.70, {"a": "male", "b": "male"}),
            (100, 180, 0.60, {"a": "male"}),
            (100, 180, 0.40, {"a": "male", "b": "female"}),
            (120, 175, 0.40, {"a": "male"}),
            (120, 175, 0.50, {"a": "male"}),
        ]
        for anchor, pitch, male_share, expected in cases:
            with self.subTest(anchor=anchor, pitch=pitch, male_share=male_share), \
                    patch.object(genders, "speaker_pitches", return_value={"a": anchor, "b": pitch}):
                votes = iter([{"male": 0.9, "female": 0.1},
                              {"male": male_share, "female": 1 - male_share}])
                self.assertEqual(genders.classify_speakers(
                    self.wav, self.review, lambda *_: next(votes), separated_dialogue=True), expected)

    def test_relative_pitch_requires_separation_from_every_opposite_gender_anchor(self):
        from app.voice import genders

        review = transcript("a", "b", "c")
        for anchors, candidate, gender in [
            ((91, 124), 182, "male"),   # Clears 91 × 1.5, but not the closer 124 Hz anchor.
            ((300, 220), 155, "female"), # Clears 300 / 1.5, but not the closer 220 Hz anchor.
            ((91, 124), 186, "male"),   # Meets the ratio against both males exactly.
            ((300, 225), 150, "female"), # Meets the ratio against both females exactly.
        ]:
            with self.subTest(anchors=anchors, candidate=candidate), patch.object(
                    genders, "speaker_pitches", return_value=dict(zip("abc", (*anchors, candidate)))):
                votes = iter([{gender: 1}, {gender: 1}, {"male": 0.52, "female": 0.48}])
                expected = {"a": gender, "b": gender}
                if candidate in (186, 150):
                    expected["c"] = "female" if gender == "male" else "male"
                self.assertEqual(genders.classify_speakers(
                    self.wav, review, lambda *_: next(votes), separated_dialogue=True), expected)

    def test_relative_pitch_must_be_strictly_on_the_right_side_of_band_midpoint(self):
        from app.voice import genders

        for anchor, pitch, expected in [
            (91, 175, {"a": "male", "b": "female"}),
            (91, 150, {"a": "male"}),
            (91, 167.5, {"a": "male"}),
            (270, 167.5, {"a": "female"}),
            (270, 175, {"a": "female"}),
        ]:
            with self.subTest(anchor=anchor, pitch=pitch), patch.object(
                    genders, "speaker_pitches", return_value={"a": anchor, "b": pitch}):
                votes = iter([{"male": 1}, {"male": 0.52, "female": 0.48}])
                self.assertEqual(genders.classify_speakers(
                    self.wav, self.review, lambda *_: next(votes), separated_dialogue=True), expected)

    def test_short_turn_without_vote_needs_both_midpoint_and_ratio(self):
        from app.voice import genders

        self.review["turns"][1]["end"] = 1.4
        for anchor, pitch, expected in [
            (91, 175, {"a": "male", "b": "female"}),
            (91, 150, {"a": "male"}),
            (125, 175, {"a": "male"}),
        ]:
            with self.subTest(anchor=anchor, pitch=pitch), patch.object(
                    genders, "speaker_pitches", return_value={"a": anchor, "b": pitch}):
                votes = iter([{"male": 1}])
                self.assertEqual(genders.classify_speakers(
                    self.wav, self.review, lambda *_: next(votes), separated_dialogue=True), expected)

    def test_ratio_can_infer_male_from_female_anchor_but_not_on_the_mix(self):
        from app.voice import genders

        model = lambda *_: next(votes)
        with patch.object(genders, "speaker_pitches", return_value={"a": 240, "b": 160}) as pitches:
            votes = iter([{"female": 1}, {}])
            self.assertEqual(genders.classify_speakers(self.wav, self.review, model), {"a": "female"})
            pitches.assert_not_called()
            votes = iter([{"female": 1}, {}])
            self.assertEqual(genders.classify_speakers(self.wav, self.review, model, separated_dialogue=True),
                             {"a": "female", "b": "male"})

    def test_cache_ignores_decisions_from_the_old_relative_pitch_rules(self):
        stages = self.stages()
        with patch("app.dub_jobs.GENDER_CACHE_VERSION", 3):
            old = stages.genders_path(self.wav, self.review)
        old.parent.mkdir()
        old.write_text(json.dumps(GENDERS))
        with patch.object(LocalStages, "classify_genders", return_value={"a": "male"}) as classify:
            self.assertEqual(stages.find_genders(self.wav, self.review), {"a": "male"})
        classify.assert_called_once()

    def test_one_model_decision_is_reused_by_retries_dialects_and_voice(self):
        self.model.side_effect, self.model.return_value = None, GENDERS
        write_wav(self.wav.with_name("dialogue.wav"), 3)  # the model hears only separated dialogue

        def runtime(command, **kwargs):
            self.assertEqual(command[3], "app.voice")
            self.assertEqual(Path(command[command.index("--source-wav") + 1]).name, "dialogue.wav")
            saved = Path(command[command.index("--speaker-genders") + 1])
            self.assertEqual(json.loads(saved.read_text()), GENDERS)
            raise ValueError("Stop after inspecting voice subprocess inputs.")

        with patch.object(LocalStages, "names", return_value={}), \
                patch("app.dub_jobs.translate", side_effect=self.translate), \
                patch("app.dub_jobs.subprocess.run", side_effect=runtime) as run:
            stages = self.stages()
            self.adapt_job(stages, "egyptian")
            # Deliberately use a fresh stages instance to verify that the result was saved.
            job = self.adapt_job(self.stages(), "saudi")
            self.adapt_job(stages, "egyptian")
            self.model.assert_called_once()
            run.assert_not_called()
            self.assertEqual([gender_fields(context) for context in self.contexts],
                             [[("male", "female"), ("female", "male")]] * 3)
            dialogue = self.wav.with_name("dialogue.wav")
            with self.assertRaisesRegex(ValueError, "Stop after inspecting voice subprocess inputs"):
                stages.screen(self.job_dir, dialogue, self.review, job.dialect, job.adapted,
                              {"turn-0"}, stages.voice_python, stages.voice_provider)
            self.assertEqual(run.call_count, 1)

    def test_dialogue_pitch_decides_both_translation_and_voice_descriptions(self):
        import numpy as np
        from app.voice import genders
        from app.voice.designed import voice_descriptions

        dialogue = self.wav.with_name("dialogue.wav")
        rate = 8000
        time = np.arange(rate) / rate
        low_voice = sum(gain * np.sin(2 * np.pi * hz * time)
                        for hz, gain in ((91, 0.045), (182, 0.02), (273, 0.01)))
        chord = sum(gain * np.sin(2 * np.pi * hz * time)
                    for hz, gain in ((262, 0.4), (330, 0.04), (392, 0.04)))
        low_turn = self.review["turns"][:1]
        self.assertAlmostEqual(genders.speaker_pitches(low_voice, rate, low_turn)["a"], 91, delta=3)
        self.assertAlmostEqual(genders.speaker_pitches(low_voice + chord, rate, low_turn)["a"], 262, delta=3)
        high_voice = 0.2 * np.sin(2 * np.pi * 175 * time)
        for path, low in ((self.wav, low_voice + chord), (dialogue, low_voice)):
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                stream.writeframes((32767 * np.r_[low, high_voice]).astype("<i2").tobytes())

        def run(_python, stage, audio, transcript, *flags, timeout):
            self.assertEqual(stage, "voice.genders")
            self.assertEqual(audio, dialogue)
            model = lambda samples, rate: {"female": 1} if samples[1] < 0.015 else {"male": 0.5, "female": 0.5}
            with patch("sys.argv", [stage, str(audio), str(transcript), *flags]), \
                    patch.object(genders, "load_gender_classifier", return_value=model), \
                    redirect_stdout(StringIO()) as output:
                genders.main()
            return output.getvalue()

        with patch.object(LocalStages, "run", side_effect=run), \
                patch.object(LocalStages, "names", return_value={}), \
                patch("app.dub_jobs.translate", side_effect=self.translate):
            stages = self.stages()
            self.adapt_job(stages, "egyptian")
            decided = stages.find_genders(self.wav, self.review)
        self.assertEqual(gender_fields(self.contexts[0]), [("male", "female"), ("female", "male")])
        self.assertEqual({s: d.split(",")[0] for s, d in voice_descriptions(decided, self.review["turns"]).items()},
                         {"a": "male", "b": "female"})

    def test_decisions_without_the_model_are_not_saved_and_a_restart_decides_again(self):
        failure = subprocess.CalledProcessError(1, ["python"], stderr="classifier failed")
        success = subprocess.CompletedProcess([], 0, stdout=json.dumps(GENDERS))
        saved = self.root / "speaker-genders"
        write_wav(self.wav.with_name("dialogue.wav"), 3)  # the model hears only separated dialogue
        with patch.object(LocalStages, "names", return_value={}), \
                patch("app.dub_jobs.translate", side_effect=self.translate), \
                patch("app.dub_jobs.subprocess.run", side_effect=[failure, success]) as run, \
                self.assertLogs(level="WARNING") as logs:
            stages = self.stages()
            self.adapt_job(stages, "egyptian")
            self.adapt_job(stages, "palestinian")
            self.assertEqual(run.call_count, 1, "This session keeps the failure in memory.")
            self.assertEqual(list(saved.glob("*")), [], "A failed classification must not be saved.")
            self.adapt_job(self.stages(), "egyptian")  # a restart, e.g. after installing the classifier
            self.assertEqual(run.call_count, 2, "A restart classifies again.")
            self.assertEqual(list(saved.glob("*")), [], "The classifier's fallback decision is not saved.")
            self.model.side_effect, self.model.return_value = None, GENDERS  # the gender model is installed
            self.adapt_job(self.stages(), "saudi")
            self.assertEqual(len(list(saved.glob("*.json"))), 1, "The model's decision is saved.")
            self.adapt_job(self.stages(), "egyptian")
            self.assertEqual((run.call_count, self.model.call_count), (2, 3), "The saved decision is reused.")
        self.assertIn("classifier failed", "\n".join(logs.output))
        known = [("male", "female"), ("female", "male")]
        self.assertEqual([gender_fields(context) for context in self.contexts],
                         [[(None, None)] * 2] * 2 + [known] * 3)

    def test_gender_runtime_falls_back_to_the_installed_voice_runtime(self):
        missing = self.root / "missing" / "python"
        response = subprocess.CompletedProcess([], 0, stdout=json.dumps(GENDERS))
        stages = LocalStages(missing, "omnivoice", Path(sys.executable), None,
                             fallback_python=Path(sys.executable), fallback_provider="chatterbox",
                             names_dir=self.root / "names")
        with patch("app.dub_jobs.subprocess.run", return_value=response) as run:
            self.assertEqual(stages.find_genders(self.wav, self.review), GENDERS)
        self.assertEqual(run.call_args.args[0][0], Path(sys.executable))

    def test_missing_voice_runtime_names_the_real_flag(self):
        stages = LocalStages(self.root / "missing" / "python", "omnivoice", Path(sys.executable), None,
                             names_dir=self.root / "names")
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(stages.find_genders(self.wav, self.review), {})
        self.assertIn("Set --voice-python to the installed local voice runtime", "\n".join(logs.output))

    def test_genders_are_voted_from_the_dialogue_stem_the_voice_stage_uses(self):
        dialogue = self.wav.with_name("dialogue.wav")
        write_wav(dialogue, 3)
        response = subprocess.CompletedProcess([], 0, stdout=json.dumps(GENDERS))
        stages = self.stages()
        with patch("app.dub_jobs.subprocess.run", return_value=response) as run:
            stages.find_genders(self.wav, self.review)
        command = run.call_args.args[0]
        self.assertIn(stages.dialogue_stem(self.wav), command)
        self.assertNotIn(self.wav, command)

    def test_speaker_reassignment_retiming_and_overlap_invalidate_the_audio_vote_cache(self):
        response = subprocess.CompletedProcess([], 0, stdout=json.dumps({"a": "male"}))
        edits = (lambda turn: turn.update(speakerId="a"), lambda turn: turn.update(end=turn["end"] + 0.5),
                 lambda turn: turn.update(overlap=True))
        with patch.object(LocalStages, "names", return_value={}), \
                patch("app.dub_jobs.translate", side_effect=self.translate), \
                patch("app.dub_jobs.subprocess.run", return_value=response) as run:
            stages = self.stages()
            self.adapt_job(stages, "egyptian")
            for count, edit in enumerate(edits, start=2):
                edit(self.review["turns"][1])
                self.adapt_job(stages, "egyptian")
                self.assertEqual(run.call_count, count)

    def test_gender_entry_point_votes_from_pcm_and_omits_an_unclear_speaker(self):
        from app.voice import genders

        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
            stream.writeframes(array("h", [1000] * 1000 + [0] * 1000).tobytes())

        def classify(samples, rate):
            self.assertEqual(rate, 1000)
            self.assertEqual(len(samples), rate)
            return {"male": 0.9, "female": 0.1} if samples[0] > 0 else {"male": 0.5, "female": 0.5}

        with patch("sys.argv", ["app.voice.genders", str(self.wav), str(self.job_dir / "review.json")]), \
                patch.object(genders, "load_gender_classifier", return_value=classify), \
                redirect_stdout(StringIO()) as output:
            genders.main()
        self.assertEqual(json.loads(output.getvalue()), {"a": "male"})

    def test_actor_gender_check_uses_saved_expectations_and_classifies_only_the_take(self):
        def classify(samples, rate):
            self.assertEqual(len(samples), 3 * rate, "Only the new take should be classified.")
            return {"male": 0.1, "female": 0.9}

        source = self.root / "not-needed.wav"
        matches = voice_cli.voice_check(source, self.review, classify, genders=GENDERS)
        self.assertFalse(matches(self.wav, "a"))
        self.assertTrue(matches(self.wav, "b"))

    def design_from_saved_genders(self, genders):
        args = ["app.voice", str(self.job_dir), str(self.job_dir / "review.json"), "egyptian",
                str(self.job_dir / "adapted.json"), "--source-wav", str(self.wav),
                "--speaker-genders", str(self.job_dir / "genders.json")]
        adapted = adapt(self.review, "egyptian", lambda _d, _c, targets: draft(targets))
        write_manifest(self.job_dir / "adapted.json", adapted, self.review, "egyptian")
        save_review(self.job_dir / "genders.json", genders)
        provider = FakeProvider()
        with patch("sys.argv", args), patch.object(voice_cli, "local_models", return_value=(provider, None)), \
                patch.object(voice_cli, "load_gender_classifier", side_effect=AssertionError("classified twice")), \
                patch.object(voice_cli, "generate_takes", side_effect=ValueError("Stop after voice design.")), \
                redirect_stdout(StringIO()), patch("sys.stderr", new_callable=StringIO) as errors:
            with self.assertRaises(SystemExit):
                voice_cli.main()
            self.assertIn("Stop after voice design", errors.getvalue())
        return provider, json.loads((self.job_dir / "designed-voices.json").read_text())

    def test_copied_actors_without_saved_genders_classify_the_source_once(self):
        args = ["app.voice", str(self.job_dir), str(self.job_dir / "review.json"), "egyptian",
                str(self.job_dir / "adapted.json"), "--source-wav", str(self.wav), "--voices", "actors"]
        adapted = adapt(self.review, "egyptian", lambda _d, _c, targets: draft(targets))
        write_manifest(self.job_dir / "adapted.json", adapted, self.review, "egyptian")
        heard = []

        def classify(samples, rate):
            heard.append(len(samples))
            return {"male": 0.9, "female": 0.1}

        with patch("sys.argv", args), patch.object(voice_cli, "local_models", return_value=(FakeProvider(), None)), \
                patch.object(voice_cli, "load_gender_classifier", return_value=classify), \
                patch.object(voice_cli, "generate_takes", side_effect=ValueError("Stop before takes.")) as takes, \
                redirect_stdout(StringIO()), patch("sys.stderr", new_callable=StringIO):
            with self.assertRaises(SystemExit):
                voice_cli.main()
        # Both speakers have too little speech to copy, so source genders inform their designed fallbacks.
        self.assertEqual(len(heard), len(self.review["turns"]), "one gender pass over the source turns")
        self.assertIsNone(takes.call_args.kwargs.get("matches_voice"))

    def test_voice_cli_designs_from_saved_genders_without_loading_classifier(self):
        provider, voices = self.design_from_saved_genders(GENDERS)
        self.assertEqual({speaker: voice["gender"] for speaker, voice in voices.items()}, GENDERS)
        self.assertEqual([description.split(",")[0] for description, *_ in provider.designed], ["male", "female"])

    def test_voice_cli_settles_no_designed_voices_from_unknown_saved_genders(self):
        provider, voices = self.design_from_saved_genders({})
        self.assertEqual(voices, {})
        self.assertEqual(provider.designed, [])
