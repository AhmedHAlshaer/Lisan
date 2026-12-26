"""Speaker gender from a local multimodal model hearing and seeing each line, one decision per person (#168)."""

import ast
import base64
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import unittest
import wave
from array import array
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from app import gender_model
from app.dialect import gender_clues
from app.dub_jobs import GENDER_CACHE_VERSION, LocalStages
from app.audio.pcm16 import RATE as LINE_RATE
from app.gender_model import GENDER_MODEL, answer_gender, decide, decide_genders, line_clip, read_pcm, readiness, run_frames

FRAME = "frame at {:.2f}"


def turns(*rows):
    """(speaker, start, end[, overlap]) rows; each line's text names its start."""
    return [{"id": f"turn-{i}", "speakerId": row[0], "start": row[1], "end": row[2],
             "overlap": row[3] if len(row) > 3 else False, "text": f"Line at {row[1]}."}
            for i, row in enumerate(rows)]


def write_stem(path, rows, *, rate=LINE_RATE, channels=1):
    """Each line's samples hold its index + 1, so a cut clip says which line it came from."""
    samples = array("h", [0] * round(max(row["end"] for row in rows) * rate + rate) * channels)
    for index, row in enumerate(rows):
        for frame in range(round(row["start"] * rate), round(row["end"] * rate)):
            for channel in range(channels):
                samples[frame * channels + channel] = index + 1
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


def fake_frames(_original, times, _work):
    return [FRAME.format(seconds).encode() for seconds in times]


class FakeOllama:
    """Answer each voice question from the clip's line and each frame question from the frame's time."""

    def __init__(self, rows, voice, sight, unfinished=()):
        """`unfinished` answers stop at the token limit, as Ollama reports with done_reason "length"."""
        self.rows, self.voice, self.sight, self.unfinished, self.payloads = rows, voice, sight, unfinished, []

    def __call__(self, endpoint, payload):
        assert endpoint == "chat", endpoint
        self.payloads.append(payload)
        image = base64.b64decode(payload["messages"][1]["images"][0])
        if image.startswith(b"RIFF"):
            with wave.open(io.BytesIO(image)) as clip:
                index = array("h", clip.readframes(1))[0] - 1
            answer = self.voice[index]
        else:
            index = next(i for i, row in enumerate(self.rows)
                         if FRAME.format((row["start"] + row["end"]) / 2) == image.decode())
            answer = self.sight[index]
        reason = "length" if answer in self.unfinished else "stop"
        return {"done": True, "done_reason": reason, "message": {"role": "assistant", "content": answer}}


class Run:
    """Decide genders for rows with scripted voice and frame answers, one per row."""

    def __init__(self, test, rows, voice, sight, unfinished=()):
        work = tempfile.TemporaryDirectory()
        test.addCleanup(work.cleanup)
        self.stem = Path(work.name) / "dialogue.wav"
        write_stem(self.stem, rows)
        self.ollama = FakeOllama(rows, voice, sight, unfinished)
        with patch.object(gender_model, "request_ollama", side_effect=self.ollama), \
                patch.object(gender_model, "grab_frames", side_effect=fake_frames):
            self.genders = decide_genders(self.stem, Path(work.name) / "original.mp4", rows)

    def asked(self, kind):
        return [payload for payload in self.ollama.payloads if kind in payload["messages"][0]["content"]]


class AnswerTest(unittest.TestCase):
    def test_woman_is_read_before_man(self):
        for answer in ("woman", "Woman.", " WOMAN\n"):
            with self.subTest(answer=answer):
                self.assertEqual(answer_gender(answer), "female")

    def test_female_is_read_before_male(self):
        for answer in ("female", "Female.", "FEMALE"):
            with self.subTest(answer=answer):
                self.assertEqual(answer_gender(answer), "female")

    def test_man_and_male_vote_male(self):
        for answer in ("man", "Man.", "male", "Male"):
            with self.subTest(answer=answer):
                self.assertEqual(answer_gender(answer), "male")

    def test_child_unclear_and_other_words_do_not_vote(self):
        for answer in ("child", "Unclear.", "", "human", "manly", "I cannot tell."):
            with self.subTest(answer=answer):
                self.assertIsNone(answer_gender(answer))

    def test_a_reply_that_is_not_one_answer_word_abstains(self):
        # Only a one-word answer votes; a gender word is never mined out of a longer or hedged reply.
        for answer in ("man or woman, I cannot tell", "Not a man.", "woman? man?", "It is a man", "male female"):
            with self.subTest(answer=answer):
                self.assertIsNone(answer_gender(answer))


class DecisionRuleTest(unittest.TestCase):
    def test_one_vote_is_not_a_decision(self):
        self.assertIsNone(decide(Counter(male=1)))
        self.assertIsNone(decide(Counter(female=1)))

    def test_two_agreeing_votes_decide(self):
        self.assertEqual(decide(Counter(female=2)), "female")

    def test_a_sixty_percent_winner_decides(self):
        self.assertEqual(decide(Counter(male=3, female=2)), "male")
        self.assertEqual(decide(Counter(male=1, female=9)), "female")

    def test_a_winner_under_sixty_percent_does_not(self):
        self.assertIsNone(decide(Counter(male=4, female=3)))

    def test_a_tie_does_not_decide(self):
        self.assertIsNone(decide(Counter(male=1, female=1)))
        self.assertIsNone(decide(Counter(male=5, female=5)))

    def test_no_votes_do_not_decide(self):
        self.assertIsNone(decide(Counter()))


class ListenAndLookTest(unittest.TestCase):
    def test_each_heard_line_gives_a_voice_vote_and_a_frame_vote_per_speaker(self):
        rows = turns(("a", 0, 1), ("b", 2, 3), ("a", 4, 5), ("b", 6, 7))
        run = Run(self, rows, voice=["man", "woman", "unclear", "woman"], sight=["male", "female", "male", "unclear"])
        self.assertEqual(run.genders, {"a": "male", "b": "female"})

    def test_child_and_unclear_answers_do_not_vote(self):
        rows = turns(("a", 0, 1), ("a", 2, 3))
        run = Run(self, rows, voice=["man", "child"], sight=["unclear", "unclear"])
        self.assertEqual(run.genders, {})

    def test_overlapped_and_short_lines_are_never_asked(self):
        # 1.7 to 2.3 is exactly 0.6 s although its float difference is just under it.
        rows = turns(("a", 0, 1, True), ("a", 1.1, 1.65), ("a", 1.7, 2.3), ("a", 3, 4))
        run = Run(self, rows, voice=["woman", "woman", "man", "man"], sight=["female", "female", "male", "male"])
        self.assertEqual(run.genders, {"a": "male"})
        self.assertEqual(len(run.ollama.payloads), 4)

    def test_a_speaker_with_only_skipped_lines_has_no_decision(self):
        rows = turns(("a", 0, 1), ("a", 2, 3), ("b", 3, 3.5), ("b", 4, 5, True))
        run = Run(self, rows, voice=["man", "man", "woman", "woman"], sight=["male", "male", "female", "female"])
        self.assertEqual(run.genders, {"a": "male"})

    def test_the_voice_question_hears_the_line_alone_at_16_khz_mono(self):
        rows = turns(("a", 0.5, 1.25))
        run = Run(self, rows, voice=["man"], sight=["male"])
        (payload,) = run.asked("voices")
        with wave.open(io.BytesIO(base64.b64decode(payload["messages"][1]["images"][0]))) as clip:
            self.assertEqual((clip.getnchannels(), clip.getsampwidth(), clip.getframerate()), (1, 2, 16000))
            self.assertEqual(clip.getnframes(), round(0.75 * 16000))
            self.assertEqual(set(array("h", clip.readframes(clip.getnframes()))), {1})
        self.assertIn("man, woman, child, or unclear", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1]["content"], "Is this speaker a man, a woman, or a child?")

    def test_the_frame_question_sees_the_line_middle_and_quotes_the_line(self):
        rows = turns(("a", 0.5, 1.5))
        run = Run(self, rows, voice=["man"], sight=["male"])
        (payload,) = run.asked("film frames")
        self.assertEqual(base64.b64decode(payload["messages"][1]["images"][0]).decode(), FRAME.format(1.0))
        self.assertEqual(payload["messages"][1]["content"],
                         'At this moment a character says: "Line at 0.5.". Is the character who is speaking '
                         "male or female? If you cannot tell who is speaking, answer unclear.")
        self.assertIn("male, female, or unclear", payload["messages"][0]["content"])

    def test_every_question_is_deterministic_short_and_without_thinking(self):
        rows = turns(("a", 0, 1))
        run = Run(self, rows, voice=["man"], sight=["male"])
        self.assertEqual(len(run.ollama.payloads), 2)
        for payload in run.ollama.payloads:
            self.assertEqual(payload["model"], GENDER_MODEL)
            self.assertIs(payload["think"], False)
            self.assertIs(payload["stream"], False)
            self.assertEqual(payload["options"]["temperature"], 0)
            self.assertLessEqual(payload["options"]["num_predict"], 16)

    def test_a_failed_model_call_fails_the_whole_decision(self):
        rows = turns(("a", 0, 1), ("a", 2, 3))
        with tempfile.TemporaryDirectory() as work:
            stem = Path(work) / "dialogue.wav"
            write_stem(stem, rows)
            with patch.object(gender_model, "request_ollama", side_effect=ValueError("Ollama is down")), \
                    patch.object(gender_model, "grab_frames", side_effect=fake_frames), \
                    self.assertRaisesRegex(ValueError, "Ollama is down"):
                decide_genders(stem, Path(work) / "original.mp4", rows)

    def test_an_answer_without_a_message_fails_the_decision(self):
        rows = turns(("a", 0, 1))
        with tempfile.TemporaryDirectory() as work:
            stem = Path(work) / "dialogue.wav"
            write_stem(stem, rows)
            with patch.object(gender_model, "request_ollama", return_value={"error": "model failed"}), \
                    patch.object(gender_model, "grab_frames", side_effect=fake_frames), \
                    self.assertRaises(ValueError):
                decide_genders(stem, Path(work) / "original.mp4", rows)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is needed for full-band resampling")
    def test_the_full_band_stem_is_sent_as_a_16_khz_clip(self):
        rows = turns(("a", 0, 1))
        with tempfile.TemporaryDirectory() as work:
            stem = Path(work) / "dialogue.wav"
            write_stem(stem, rows, rate=48000)
            answer = {"done_reason": "stop", "message": {"content": "man"}}
            with patch.object(gender_model, "request_ollama", return_value=answer) as request, \
                    patch.object(gender_model, "grab_frames", side_effect=fake_frames):
                self.assertEqual(decide_genders(stem, Path(work) / "original.mp4", rows), {"a": "male"})
            self.assertEqual(request.call_count, 2)
            message = request.call_args_list[0].args[1]["messages"][1]
            with wave.open(io.BytesIO(base64.b64decode(message["images"][0]))) as clip:
                self.assertEqual((clip.getframerate(), clip.getnframes()), (LINE_RATE, LINE_RATE))
            with wave.open(str(stem), "rb") as original:
                self.assertEqual(original.getframerate(), 48000)

    def test_missing_resampler_reports_a_fallback_error(self):
        rows = turns(("a", 0, 1))
        import_module = __import__

        def without_resampler(name, *args, **kwargs):
            if name == "scipy.signal":
                raise ImportError(name)
            return import_module(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as work:
            stem = Path(work) / "dialogue.wav"
            write_stem(stem, rows, rate=48000)
            with patch("builtins.__import__", side_effect=without_resampler), \
                    self.assertRaisesRegex(ValueError, "Install NumPy and SciPy"):
                read_pcm(stem)

    def test_audio_with_an_unsupported_rate_or_channel_count_is_refused(self):
        rows = turns(("a", 0, 1))
        with tempfile.TemporaryDirectory() as work:
            for name, options in (("rate", {"rate": 44100}), ("stereo", {"channels": 2})):
                stem = Path(work) / f"{name}.wav"
                write_stem(stem, rows, **options)
                with self.subTest(name), patch.object(gender_model, "request_ollama") as request, \
                        patch.object(gender_model, "grab_frames", side_effect=fake_frames), \
                        self.assertRaisesRegex(ValueError, "mono PCM16"):
                    decide_genders(stem, Path(work) / "original.mp4", rows)
                request.assert_not_called()

    def test_an_answer_cut_off_at_the_token_limit_fails_the_whole_decision(self):
        # A reply that stopped at the token limit never votes, even if it already holds a gender word.
        rows = turns(("a", 0, 1), ("a", 2, 3))
        with self.assertRaisesRegex(ValueError, "did not finish"):
            Run(self, rows, voice=["man or woman, I cannot tell", "man"], sight=["male", "male"],
                unfinished=("man or woman, I cannot tell",))

    def test_an_answer_without_a_done_reason_fails_the_decision(self):
        rows = turns(("a", 0, 1))
        with tempfile.TemporaryDirectory() as work:
            stem = Path(work) / "dialogue.wav"
            write_stem(stem, rows)
            with patch.object(gender_model, "request_ollama", return_value={"message": {"content": "man"}}), \
                    patch.object(gender_model, "grab_frames", side_effect=fake_frames), \
                    self.assertRaisesRegex(ValueError, "did not finish"):
                decide_genders(stem, Path(work) / "original.mp4", rows)


class TruncatedAudioTest(unittest.TestCase):
    """Broken audio never reaches the model: the decision fails, so the caller falls back unsaved."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def stem(self, seconds, *, kept_seconds=None):
        """A silent stem whose header declares `seconds`; only `kept_seconds` of its samples are on disk."""
        path = self.work / "dialogue.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, LINE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(round(seconds * LINE_RATE) * 2))
        if kept_seconds is not None:
            header = path.stat().st_size - round(seconds * LINE_RATE) * 2
            os.truncate(path, header + round(kept_seconds * LINE_RATE) * 2)
        return path

    def test_a_payload_shorter_than_its_header_is_refused(self):
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_pcm(self.stem(2, kept_seconds=0.1))

    def test_a_truncated_stem_never_reaches_the_model(self):
        rows = turns(("a", 0.25, 1.25))
        with patch.object(gender_model, "request_ollama") as request, \
                patch.object(gender_model, "grab_frames", side_effect=fake_frames), \
                self.assertRaisesRegex(ValueError, "truncated"):
            decide_genders(self.stem(2, kept_seconds=0.1), self.work / "original.mp4", rows)
        request.assert_not_called()

    def test_a_line_past_the_end_of_the_audio_is_refused(self):
        pcm = read_pcm(self.stem(1))
        for start, end in ((0.25, 1.25), (1.5, 2.5), (0.5, 1 + 2 / LINE_RATE)):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "does not cover"):
                line_clip(pcm, {"start": start, "end": end})

    def test_a_line_ending_on_the_last_sample_is_cut_whole(self):
        # The stem's length and the line's end each round to whole samples, so part of a sample past the end is kept.
        pcm = read_pcm(self.stem(1))
        for end in (1, 1 + 0.6 / LINE_RATE):
            with self.subTest(end=end), wave.open(io.BytesIO(line_clip(pcm, {"start": 0.25, "end": end}))) as clip:
                self.assertEqual(clip.getnframes(), round(0.75 * LINE_RATE))


class FrameHelperTest(unittest.TestCase):
    def helper(self, work, body):
        path = Path(work) / "media"
        path.write_text(f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n{body}\n")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_the_media_helper_writes_one_frame_per_time_in_order(self):
        with tempfile.TemporaryDirectory() as work:
            helper = self.helper(work, (
                "command, video, size, directory, *times = sys.argv[1:]\n"
                "assert command == 'frames' and video.endswith('original.mp4'), sys.argv\n"
                "for index, seconds in enumerate(times):\n"
                "    Path(directory, f'{index}.jpg').write_text(f'{video} {size} {seconds}')"))
            frames = run_frames(helper, Path(work) / "original.mp4", [0.5, 2.25], Path(work))
        self.assertEqual([frame.decode().split()[1:] for frame in frames],
                         [[str(gender_model.FRAME_SIZE), "0.500"], [str(gender_model.FRAME_SIZE), "2.250"]])

    def test_a_failing_media_helper_is_a_value_error(self):
        with tempfile.TemporaryDirectory() as work:
            helper = self.helper(work, "sys.exit('cannot read video')")
            with self.assertRaisesRegex(ValueError, "frames"):
                run_frames(helper, Path(work) / "original.mp4", [0.5], Path(work))

    def test_the_apple_media_helper_has_the_frames_command(self):
        source = Path("app/export/media.swift").read_text()
        self.assertIn('case "frames"', source)
        self.assertIn("AVAssetImageGenerator", source)


class StagesTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.wav = self.root / "upload" / "analysis.wav"
        self.wav.parent.mkdir()
        self.saved = self.root / "speaker-genders"
        self.review = {"sourceId": "d" * 64, "turns": [
            {"id": "turn-0", "speakerId": "a", "text": "Is it ready?", "start": 0, "end": 1, "overlap": False},
            {"id": "turn-1", "speakerId": "b", "text": "Yes, sir.", "start": 1, "end": 2, "overlap": False}]}
        self.stem = self.wav.with_name("dialogue.wav")  # the separator already wrote the dialogue stem
        write_stem(self.stem, self.review["turns"])
        no_clues = {"done_reason": "stop", "message": {"content": json.dumps({"clues": []})}}
        self.clues = patch.object(gender_clues, "request_ollama", return_value=no_clues)
        self.clues.start()
        self.addCleanup(self.clues.stop)

    def stages(self, separator=None):
        return LocalStages(Path(sys.executable), "omnivoice", Path(sys.executable), separator,
                           names_dir=self.root / "names")

    def separation(self, *, works):
        """An installed separator whose run writes the dialogue stem, or fails like a transient crash."""
        separator = self.root / "separator.onnx"
        separator.write_bytes(b"model")
        self.stem.unlink(missing_ok=True)

        def run(_python, stage, source, partial, *args, timeout):
            self.assertEqual(stage, "export.stem")
            if not works:
                raise ValueError("Local export.stem failed. The separator crashed.")
            write_stem(partial, self.review["turns"])
        return separator, patch.object(LocalStages, "run", side_effect=run)

    def real_path(self, ollama, classify):
        """find_genders through the real gender model with fake frames and a fake Ollama."""
        return (patch.object(gender_model, "request_ollama", side_effect=ollama),
                patch.object(gender_model, "grab_frames", side_effect=fake_frames),
                patch.object(LocalStages, "classify_genders", return_value=classify))

    def test_a_failed_separation_never_sends_the_mix_to_the_model_and_is_not_saved(self):
        separator, separate = self.separation(works=False)
        ollama = FakeOllama(self.review["turns"], voice=["man", "man"], sight=["male", "male"])
        model, frames, classify = self.real_path(ollama, {"a": "female"})
        with separate, model as request, frames, classify as classifier, self.assertLogs(level="WARNING") as logs:
            self.assertEqual(self.stages(separator).find_genders(self.wav, self.review), {"a": "female"})
        request.assert_not_called()
        classifier.assert_called_once()
        self.assertIn("separated dialogue", "\n".join(logs.output))
        self.assertEqual(list(self.saved.glob("*")), [], "A decision without the dialogue stem is not saved.")
        # Once the separator works, a restart decides again with the model and saves it.
        separator, separate = self.separation(works=True)
        with separate, patch("app.dub_jobs.decide_genders", return_value={"a": "male"}) as model:
            self.assertEqual(self.stages(separator).find_genders(self.wav, self.review), {"a": "male"})
        self.assertEqual(model.call_args.args[0], self.stem)
        self.assertEqual(len(list(self.saved.glob("*.json"))), 1)

    def test_without_a_separator_the_mix_never_reaches_the_model(self):
        self.stem.unlink()
        with patch("app.dub_jobs.decide_genders") as model, \
                patch.object(LocalStages, "classify_genders", return_value={"b": "male"}) as classify, \
                self.assertLogs(level="WARNING"):
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"b": "male"})
        model.assert_not_called()
        classify.assert_called_once()
        self.assertEqual(list(self.saved.glob("*")), [])

    def test_an_answer_cut_off_at_the_token_limit_falls_back_unsaved(self):
        hedge = "man or woman, I cannot tell"
        ollama = FakeOllama(self.review["turns"], voice=[hedge, "woman"], sight=["male", "female"], unfinished=(hedge,))
        model, frames, classify = self.real_path(ollama, {})
        with model, frames, classify as classifier, self.assertLogs(level="WARNING"):
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {})
        classifier.assert_called_once()
        self.assertEqual(list(self.saved.glob("*")), [], "A cut-off answer never decides nor is saved.")

    def test_a_truncated_stem_falls_back_unsaved(self):
        size = self.stem.stat().st_size
        os.truncate(self.stem, size - (size - 44) * 19 // 20)  # the header still declares the full length
        ollama = FakeOllama(self.review["turns"], voice=["man", "woman"], sight=["male", "female"])
        model, frames, classify = self.real_path(ollama, {"a": "male"})
        with model as request, frames, classify as classifier, self.assertLogs(level="WARNING"):
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"a": "male"})
        request.assert_not_called()
        classifier.assert_called_once()
        self.assertEqual(list(self.saved.glob("*")), [])

    def test_text_clues_still_override_the_model(self):
        sir = {"done_reason": "stop", "message": {"content": json.dumps(
            {"clues": [{"line": 2, "word": "sir", "kind": "address", "gender": "male"}]})}}
        with patch.object(gender_clues, "request_ollama", return_value=sir), \
                patch("app.dub_jobs.decide_genders", return_value={"a": "female", "b": "female"}):
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"a": "male", "b": "female"})

    def test_the_model_decision_is_saved_and_the_classifier_never_runs(self):
        with patch("app.dub_jobs.decide_genders", return_value={"a": "male"}) as model, \
                patch.object(LocalStages, "classify_genders") as classify:
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"a": "male"})
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"a": "male"})
        model.assert_called_once()
        classify.assert_not_called()
        self.assertEqual(len(list(self.saved.glob("*.json"))), 1)

    def test_the_model_hears_the_dialogue_stem_and_sees_the_original_video(self):
        stem = self.wav.with_name("dialogue.wav")
        stem.write_bytes(b"")
        with patch("app.dub_jobs.decide_genders", return_value={}) as model:
            self.stages().find_genders(self.wav, self.review)
        self.assertEqual(model.call_args.args, (stem, self.wav.with_name("original.mp4"), self.review["turns"]))

    def test_without_the_model_the_classifier_decides_this_run_and_nothing_is_saved(self):
        stages = self.stages()
        with patch("app.dub_jobs.decide_genders", side_effect=ValueError("Download the local model first")), \
                patch.object(LocalStages, "classify_genders", return_value={"a": "female"}) as classify, \
                self.assertLogs(level="WARNING") as logs:
            self.assertEqual(stages.find_genders(self.wav, self.review), {"a": "female"})
        classify.assert_called_once()
        self.assertIn(GENDER_MODEL, "\n".join(logs.output))
        self.assertEqual(list(self.saved.glob("*")), [])
        # A restart with the model installed decides again, with the model, and saves it.
        with patch("app.dub_jobs.decide_genders", return_value={"a": "male"}), \
                patch.object(LocalStages, "classify_genders") as classify:
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"a": "male"})
        classify.assert_not_called()
        self.assertEqual(len(list(self.saved.glob("*.json"))), 1)

    def test_a_media_failure_also_falls_back_to_the_classifier(self):
        with patch("app.dub_jobs.decide_genders", side_effect=OSError("no swiftc")), \
                patch.object(LocalStages, "classify_genders", return_value={"b": "male"}), \
                self.assertLogs(level="WARNING"):
            self.assertEqual(self.stages().find_genders(self.wav, self.review), {"b": "male"})
        self.assertEqual(list(self.saved.glob("*")), [])

    def test_the_cache_version_is_bumped_so_classifier_decisions_are_decided_again(self):
        self.assertGreaterEqual(GENDER_CACHE_VERSION, 7)
        stages = self.stages()
        with patch("app.dub_jobs.GENDER_CACHE_VERSION", 6):
            old = stages.genders_path(self.wav, self.review)
        old.parent.mkdir(parents=True)
        old.write_text(json.dumps({"a": "female"}))
        self.assertNotEqual(stages.genders_path(self.wav, self.review), old)
        with patch("app.dub_jobs.decide_genders", return_value={"a": "male"}):
            self.assertEqual(stages.find_genders(self.wav, self.review), {"a": "male"})


class ReadinessTest(unittest.TestCase):
    def test_a_missing_model_is_listed_with_its_pull_command(self):
        missing = ValueError(f"Download the local model first with ollama pull {GENDER_MODEL}.")
        with patch.object(gender_model, "request_ollama", side_effect=missing) as request:
            note = readiness()
        self.assertIn(f"ollama pull {GENDER_MODEL}", note)
        self.assertIn("classifier", note)
        self.assertEqual(request.call_args.args, ("show", {"model": GENDER_MODEL}))

    def test_an_installed_model_needs_no_note(self):
        with patch.object(gender_model, "request_ollama", return_value={"details": {}}):
            self.assertIsNone(readiness())

    def test_the_setup_guide_lists_the_model(self):
        self.assertIn(f"ollama pull {GENDER_MODEL}", Path("README.md").read_text())

    def test_the_server_reports_readiness_at_start(self):
        tree = ast.parse(Path("app/server.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        called = {node.func.id for node in ast.walk(main) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name)}
        self.assertIn("gender_readiness", called)


class BoundaryTest(unittest.TestCase):
    def test_the_gender_model_never_imports_voice_code(self):
        tree = ast.parse(Path("app/gender_model.py").read_text())
        imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertEqual([name for name in imported if name.startswith(("app.voice", "voice"))], [])


if __name__ == "__main__":
    unittest.main()
