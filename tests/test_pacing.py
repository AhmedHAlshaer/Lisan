"""Pacing (#161): the last line runs to the video end, speech is never squeezed past
MAX_SQUEEZE, an over-long line is sent back once for a shorter wording, and
hesitations keep a short audible pause."""

import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import pacing
from app.dialect import adapt as adaptation
from app.dialect import completeness
from app.dialect.adapt import adapt_with_fallback, character_budget, letter_limit, letters
from app.dialect.manifest import validate_manifest
from app.timing import fit, measure, retake
from app.timing.policy import TARGET_SPEECH_KEY
from app.voice import generate
from app.voice.generate import (EXPORT_RATE, TOO_LONG_FOR_SLOT, StopReason, Strategy, TakeError, cue_frames,
                                generate_takes)
from app.voice.local import OmniVoice, omnivoice_options
from app.voice.phrases import Phrased, join_phrases, phrase_lines
from tools import take_selection

RATE = 8000


def write_tone(path, seconds, rate=RATE, count=None):
    count = round(seconds * rate) if count is None else count
    samples = (8000 * np.sin(2 * np.pi * 220 * np.arange(count) / rate)).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


def write_silence(path, seconds, rate=16000):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * round(seconds * rate))


def review_of(*turns):
    rows = [dict(id=f"t{i}", speakerId="a" if i % 2 else "b", start=start, end=end, overlap=False, text=text)
            for i, (start, end, text) in enumerate(turns, 1)]
    return {"version": 1, "sourceId": "a" * 64, "revision": 1, "approved": True, "turns": rows}


def adapted_for(review, *texts, dialect="egyptian"):
    lines = [dict(turnId=turn["id"], speakerId=turn["speakerId"], start=turn["start"], end=turn["end"],
                  overlap=False, text=text, issues=[]) for turn, text in zip(review["turns"], texts)]
    return {"version": 1, "sourceId": review["sourceId"], "reviewRevision": review["revision"],
            "dialect": dialect, "lines": lines}


class RoomProvider:
    """Speaks every request for exactly the room it is given, so a take fills its slot."""

    name = "room"

    def __init__(self):
        self.calls = []

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        self.calls.append(dict(line, reference=Path(reference).name, attempt=attempt, strategy=strategy))
        write_tone(path, None, count=cue_frames(line) * RATE // EXPORT_RATE)
        return StopReason.COMPLETE


class ToneProvider(RoomProvider):
    """Speaks every request for a fixed time."""

    def __init__(self, seconds):
        super().__init__()
        self.seconds = seconds

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        self.calls.append(dict(line, reference=Path(reference).name, attempt=attempt, strategy=strategy))
        write_tone(path, self.seconds)
        return StopReason.COMPLETE


def voice(root, review, adapted, provider, *, media_end=None, heard=None, windows=None):
    """Voice `adapted`; each speaker's reference is its first-two-turn cue, or its (start, end) in `windows`."""
    write_tone(root / "a.wav", 0.5)
    write_tone(root / "b.wav", 0.5)
    windows = windows or {turn["speakerId"]: (turn["start"], turn["end"]) for turn in review["turns"][1::-1]}
    refs = [{"speakerId": speaker, "start": start, "end": end, "audioPath": f"{speaker}.wav"}
            for speaker, (start, end) in sorted(windows.items())]
    texts = {line["turnId"]: line["text"] for line in adapted["lines"]}

    def transcribe(path):
        if heard is not None:
            heard.append(Path(path).name)
        # The take's turn is the file's index; screening hears exactly its own words.
        index = int(Path(path).name.split("-")[0]) - 1
        return pacing.spoken_script(list(texts.values())[index])

    return generate_takes(root, review, "egyptian", adapted, refs, provider, transcribe, media_end=media_end)


class LastLineTests(unittest.TestCase):
    def test_slots_run_into_the_next_line_and_the_last_runs_to_the_media_end(self):
        turns = review_of((0, 1, "a"), (2, 3, "b"), (4, 5, "c"))["turns"]
        self.assertEqual(pacing.slot_ends(turns, 9.5), {"t1": 2, "t2": 4, "t3": 9.5})
        self.assertEqual(pacing.slot_ends(turns), {"t1": 2, "t2": 4, "t3": 5}, "unknown media keeps today's slot")
        self.assertEqual(pacing.slot_ends(turns, 4.9)["t3"], 5, "a slot never ends before its own cue")

    def test_media_end_is_the_probed_video_length_kept_with_the_upload(self):
        with tempfile.TemporaryDirectory() as folder:
            upload = Path(folder)
            self.assertIsNone(pacing.read_media_end(upload), "an older upload keeps each line's cue")
            write_silence(upload / "analysis.wav", 31.25)
            self.assertIsNone(pacing.read_media_end(upload), "the audio track is not the video's end")
            pacing.save_media_end(upload, 40.125)
            self.assertEqual(pacing.read_media_end(upload), 40.125)
            for bad in ("", "nan", "-1", "inf", "forty"):
                (upload / pacing.MEDIA_END_NAME).write_text(bad)
                with self.subTest(bad=bad):
                    self.assertIsNone(pacing.read_media_end(upload))

    def test_the_last_line_is_voiced_into_the_rest_of_the_video(self):
        review = review_of((0, 1, "One."), (2, 3, "Two."), (4, 5, "Three."))
        adapted = adapted_for(review, "واحد", "اتنين", "تلاتة")
        with tempfile.TemporaryDirectory() as folder:
            provider = RoomProvider()
            manifest = voice(Path(folder), review, adapted, provider, media_end=9.5)
        self.assertEqual([call["end"] for call in provider.calls], [2, 4, 9.5])
        self.assertEqual(manifest["failures"], [])
        last = manifest["takes"][-1]
        self.assertEqual(last["end"], 5, "the take keeps its reviewed cue")
        self.assertAlmostEqual(last["start"] + last["duration"], 9.5)

    def test_the_timing_fit_bounds_the_last_line_at_the_media_end(self):
        turns = review_of((0, 1, "a"), (2, 3, "b"))["turns"]
        takes = [dict(turnId=turn["id"], start=turn["start"], end=turn["end"], audioPath="x.wav", duration=.5)
                 for turn in turns]
        lines = list(fit.timed_lines(None, {"turns": turns}, takes, None, None, media_end=7.0))
        available, _, right = lines[-1].bounds
        self.assertEqual(available, cue_frames({"start": 2, "end": 7.0}))
        self.assertAlmostEqual(right, 5.0)
        self.assertAlmostEqual(right, available / EXPORT_RATE, msg="slot and right bound agree")
        self.assertAlmostEqual(lines[0].bounds[2], 2 - 0 - fit.policy.NEIGHBOUR_GAP_SECONDS,
                               msg="other lines still stop short of the next line")

    def test_export_lets_the_last_take_run_to_the_clip_end(self):
        from app.export import render

        review = review_of((0.25, 0.75, "Hi."))
        take = dict(turnId="t1", speakerId="a", start=0.25, end=0.75, audioPath="take.wav", duration=0.7,
                    provider="fixture", checks=["fixture"])
        mixed = []

        class Stop(Exception):
            pass

        def decode(path, *args, **kwargs):
            if path.name == "take.wav":
                return np.zeros((round(0.7 * render.RATE), 2), dtype=np.float32), 0.7
            return np.zeros((render.RATE, 2), dtype=np.float32), 1.0

        def mix(original, bed, dialogue, kept):
            mixed.extend(dialogue)
            raise Stop

        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            source = job / "original.mp4"
            source.write_bytes(b"clip")
            review["sourceId"] = hashlib.sha256(b"clip").hexdigest()
            (job / "take.wav").touch()
            (job / "model.onnx").touch()
            manifest = {"version": 1, "sourceId": review["sourceId"], "reviewRevision": 1, "dialect": "egyptian",
                        "takes": [take], "failures": []}
            info = dict(duration=1.0, videoStart=0, videoDuration=1.0, audioStart=0, audioDuration=1.0)
            with patch.dict("sys.modules", {"scipy.io.wavfile": type("W", (), {"write": None}),
                                            "app.export.separate": type("S", (), {"background": lambda o, _: o})}), \
                    patch.multiple(render, _run=lambda *a: None, _inspect=lambda *a: info, _decode=decode,
                                   compile_media_helper=lambda output: output,
                                   dialogue_level=lambda *a: 0.1, match_speaker_levels=lambda d, a: d,
                                   mix_audio=mix), self.assertRaises(Stop):
                render.export_dub(source, review, manifest, "egyptian", job, separator_model=job / "model.onnx")
        (cue, samples), = mixed
        self.assertEqual(cue["slotEnd"], 1.0)
        self.assertEqual(len(samples), round(0.7 * render.RATE), "the whole take plays, untrimmed")


LONG = "ا" * 40  # natural length about 3.4 s, far beyond a 2 s cue


class SqueezeFloorTests(unittest.TestCase):
    def test_max_squeeze_stays_below_the_liked_dubs_worst_line(self):
        self.assertEqual(pacing.MAX_SQUEEZE, 1.15)
        self.assertAlmostEqual(pacing.squeeze_floor(LONG), pacing.natural_seconds(LONG) / 1.15)

    def test_every_strategy_keeps_the_floor_when_the_room_is_too_small(self):
        line = {"start": 0, "end": 4, "text": LONG}  # fits its 3.8 s of speech room at MAX_SQUEEZE
        floor = pacing.natural_seconds(LONG) / pacing.MAX_SQUEEZE
        self.assertLessEqual(floor, pacing.speech_room(4))
        for strategy in Strategy:
            for attempt in (1, 2, 3):
                with self.subTest(strategy=strategy, attempt=attempt):
                    self.assertGreaterEqual(omnivoice_options(line, attempt, strategy)["duration"], floor - 1e-9)
        retake_request = dict(line, **{TARGET_SPEECH_KEY: 0.5})
        self.assertGreaterEqual(omnivoice_options(retake_request, 2, Strategy.FIT_CUE)["duration"], floor - 1e-9)
        self.assertGreaterEqual(OmniVoice.clamp_retake_duration(line, 0.5), floor - 1e-9)

    def test_a_line_that_fits_keeps_todays_durations(self):
        line = {"start": 0, "end": 4, "text": "ا" * 26}
        natural = pacing.natural_seconds(line["text"])
        self.assertEqual(omnivoice_options(line, 1, Strategy.DEFAULT)["duration"], natural)
        self.assertAlmostEqual(omnivoice_options(line, 2, Strategy.FIT_CUE)["duration"], natural * 0.95)
        self.assertAlmostEqual(omnivoice_options(line, 3, Strategy.FIT_CUE)["duration"], natural * 0.9)

    def test_a_timing_retake_is_not_requested_below_the_floor(self):
        words = "مرحبا بكم في هذا اللقاء الجميل"
        original = retake_tone(2.0)
        english = ((0.1, 1.2),)
        before = measure.compare_runs(english, measure.detect_runs(original))
        provider = FixedLengthTone(retake_tone(1.2))
        line = dict(text=words, speakerId="s", turnId="t", start=0, end=4)
        voice_ = retake.Voice(provider, lambda _: words, None, "egyptian", {"t": (line, "ref", True)})
        with tempfile.TemporaryDirectory() as folder, patch.object(retake, "try_stretch", return_value=None):
            result = retake.improve(voice_, retake.Budget(4, 20, lambda: 0), dict(turnId="t", provider="fake"),
                                    original, before, english, (cue_frames(line), 0, 4), Path(folder))
        self.assertIsNone(result)
        for request, _, _ in provider.calls:
            self.assertGreaterEqual(request[TARGET_SPEECH_KEY], pacing.squeeze_floor(words) - 1e-9)

    def test_a_retake_or_stretch_faster_than_the_floor_is_refused(self):
        words = "مرحبا بكم"
        floor = pacing.squeeze_floor(words)
        english = ((0.1, 1.1),)
        original = retake_tone(1.2, lead=0.1)  # 1.3 s, at the floor already
        before = measure.compare_runs(english, measure.detect_runs(original))
        line = dict(text=words, speakerId="s", turnId="t", start=0, end=3)
        provider = FixedLengthTone(retake_tone(floor - 0.3, lead=0.05))  # a fast take, as Chatterbox may give
        voice_ = retake.Voice(provider, lambda _: words, None, "egyptian", {"t": (line, "ref", True)})
        speeds = []

        def stretch(audio, speed, path, **kwargs):
            speeds.append(speed)
            fit.write_take(path, measure.Audio(audio.samples[:round(len(audio.samples) / speed)], audio.rate))

        with tempfile.TemporaryDirectory() as folder, patch.object(retake, "stretch", side_effect=stretch):
            result = retake.improve(voice_, retake.Budget(4, 20, lambda: 0), dict(turnId="t", provider="fake"),
                                    original, before, english, (cue_frames(line), 0, 3), Path(folder))
        self.assertIsNone(result)
        duration = len(original.samples) / original.rate
        for speed in speeds:
            self.assertGreaterEqual(duration / speed, floor - 1e-9)


def retake_tone(length, lead=0.1, rate=RATE):
    signal = (10000 * np.sin(2 * np.pi * 200 * np.arange(round(length * rate)) / rate)).astype("int16")
    return measure.Audio(np.r_[np.zeros(round(lead * rate), dtype="int16"), signal], rate)


class FixedLengthTone:
    name = "fake"
    checks_cut_ending = False
    clamp_retake_duration = staticmethod(OmniVoice.clamp_retake_duration)

    def __init__(self, audio):
        self.audio = audio
        self.calls = []

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy):
        self.calls.append((line, reference, strategy))
        fit.write_take(path, self.audio)
        return StopReason.COMPLETE


SHORT_ROOM = review_of((0.0, 1.0, "Listen to yourself breathing."), (1.2, 3.0, "Fine."))
TOO_LONG = "اسمع نفسك وأنت بتتنفس كويس"  # far beyond a 1.2 s slot
SHORTER = "اسمع نفسك"
FINE = "تمام"


def model(*replies, seen=None):
    """A translator that answers each call in turn with {turnId: Arabic} for the requested IDs."""
    answers = iter(replies)

    def translate(dialect, context, targets):
        if seen is not None:
            seen.append((list(targets), [dict(row) for row in context]))
        reply = next(answers)
        return {turn: {"text": reply[turn], "uncertain": False} for turn in targets if turn in reply}
    return translate


def judging_model(verdicts, asked=None, **answer):
    """A fake local model answering the completeness check with verdicts[arabic]; `answer` overrides its reply."""
    def request(endpoint, payload):
        if asked is not None:
            asked.append((endpoint, payload))
        pair = json.loads(payload["messages"][-1]["content"])
        reply = {"done_reason": "stop", "message": {"content": json.dumps({"complete": verdicts[pair["arabic"]]})}}
        return {**reply, **answer}
    return request


def judged(verdicts, asked=None, **answer):
    """Every shorter wording is judged by `judging_model` instead of the real local model."""
    return patch.object(completeness, "request_ollama", side_effect=judging_model(verdicts, asked, **answer))


def complete(english, arabic):
    """A judge that finds every shorter wording complete, for tests about letters and pauses."""
    return True


def asked_arabic(asked):
    return [json.loads(payload["messages"][-1]["content"])["arabic"] for _, payload in asked]


class ShorterLineTests(unittest.TestCase):
    def adapt(self, review, *models, media_end=None, genders=None):
        logged = []
        result = adapt_with_fallback(review, "egyptian", list(models), log=logged.append, genders=genders,
                                     media_end=media_end, judge=complete)
        validate_manifest(result, review, "egyptian")
        return result, logged

    def test_an_over_long_line_is_asked_once_for_a_shorter_wording(self):
        seen = []
        first = model({"t1": TOO_LONG, "t2": FINE}, {"t1": SHORTER}, seen=seen)
        result, logged = self.adapt(SHORT_ROOM, ("jais", first), genders={"a": "male", "b": "female"})
        self.assertEqual([targets for targets, _ in seen], [["t1", "t2"], ["t1"]])
        retry = {row["id"]: row for row in seen[1][1]}["t1"]
        self.assertEqual(retry["maxArabicLetters"], letter_limit(TOO_LONG, 1.2, character_budget(SHORT_ROOM["turns"][0])))
        self.assertLess(retry["maxArabicLetters"], letters(TOO_LONG))
        self.assertNotIn("maxArabicLetters", {row["id"]: row for row in seen[1][1]}["t2"])
        self.assertEqual(retry["tooLongArabic"], TOO_LONG)
        original = {row["id"]: row for row in seen[0][1]}["t1"]
        for field in ("speakerGender", "listenerGender", "characterBudget", "text"):
            self.assertEqual(retry[field], original[field])
        line = result["lines"][0]
        self.assertEqual((line["text"], line["oldWording"]), (SHORTER, TOO_LONG))
        self.assertNotIn("oldWording", result["lines"][1])
        self.assertTrue(any("t1" in message for message in logged))

    def test_a_longer_or_empty_answer_keeps_the_first_wording(self):
        for answer in ({"t1": TOO_LONG + " قوي"}, {"t1": "  "}, {}):
            with self.subTest(answer=answer):
                result, _ = self.adapt(SHORT_ROOM, ("jais", model({"t1": TOO_LONG, "t2": FINE}, answer)))
                self.assertEqual(result["lines"][0]["text"], TOO_LONG)
                self.assertNotIn("oldWording", result["lines"][0])

    def test_the_retry_uses_the_model_that_wrote_the_line(self):
        first_seen, second_seen = [], []
        first = model({"t1": "english words", "t2": FINE}, seen=first_seen)
        second = model({"t1": TOO_LONG}, {"t1": SHORTER}, seen=second_seen)
        result, _ = self.adapt(SHORT_ROOM, ("jais", first), ("qwen", second))
        self.assertEqual([targets for targets, _ in first_seen], [["t1", "t2"]])
        self.assertEqual([targets for targets, _ in second_seen], [["t1"], ["t1"]])
        self.assertEqual(result["lines"][0]["text"], SHORTER)

    def test_a_line_that_fits_or_runs_to_the_video_end_is_not_retried(self):
        seen = []
        review = review_of((0.0, 1.0, "Listen to yourself breathing."))
        self.adapt(review, ("jais", model({"t1": TOO_LONG}, seen=seen)), media_end=6.0)
        self.assertEqual(len(seen), 1, "the last line has the rest of the video")
        seen.clear()
        self.adapt(review, ("jais", model({"t1": TOO_LONG}, {"t1": SHORTER}, seen=seen)))
        self.assertEqual(len(seen), 2, "without the media end the last line keeps only its own cue")

    def test_still_too_long_is_voiced_at_natural_pace_and_unresolved(self):
        shorter_but_long = "اسمع نفسك وأنت بتتنفس"
        result, _ = self.adapt(SHORT_ROOM, ("jais", model({"t1": TOO_LONG, "t2": FINE}, {"t1": shorter_but_long})))
        line = result["lines"][0]
        self.assertEqual(line["text"], TOO_LONG, "a reply over maxArabicLetters is not adopted")
        self.assertNotIn("oldWording", line)
        request = dict(line, end=1.2)
        # Too long even at MAX_SQUEEZE_LAST_RESORT: no take is voiced, so none can overrun the cue.
        self.assertFalse(pacing.fits_last_resort(TOO_LONG, 1.2))
        with self.assertRaisesRegex(TakeError, TOO_LONG_FOR_SLOT):
            omnivoice_options(request, 1, Strategy.DEFAULT)
        result["lines"][0]["oldWording"] = TOO_LONG + " خالص"  # as a shortened line would carry it
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            fit.write_take(job / "a.wav", measure.Audio(np.full(800, 2000, dtype=np.int16), 8000))
            take = dict(turnId="t2", audioPath="a.wav", start=1.2, end=3.0, duration=.1)
            manifest = dict(sourceId="s", reviewRevision=1, dialect="egyptian", takes=[take],
                            failures=[dict(turnId="t1", speakerId="a", attempts=3, reason="take_exceeds_cue")])
            fit.fit_timing(job, SHORT_ROOM, manifest, out=job / "out", adapted=result)
            rows = {row["turnId"]: row for row in json.loads((job / "out" / "timing.json").read_text())["lines"]}
        self.assertEqual((rows["t1"]["unresolved"], rows["t1"]["oldWording"]), (True, TOO_LONG + " خالص"))
        self.assertEqual((rows["t2"]["unresolved"], rows["t2"]["oldWording"]), (False, None))

    def test_an_accepted_take_still_too_long_for_its_slot_is_unresolved(self):
        review = review_of((0.0, 1.0, "Listen."), (1.2, 3.0, "Fine."))
        adapted = adapted_for(review, TOO_LONG, FINE)
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            fit.write_take(job / "a.wav", measure.Audio(np.full(800, 2000, dtype=np.int16), 8000))
            takes = [dict(turnId=turn["id"], audioPath="a.wav", start=turn["start"], end=turn["end"], duration=.1)
                     for turn in review["turns"]]
            manifest = dict(sourceId="s", reviewRevision=1, dialect="egyptian", takes=takes, failures=[])
            fit.fit_timing(job, review, manifest, out=job / "out", adapted=adapted)
            rows = json.loads((job / "out" / "timing.json").read_text())["lines"]
        self.assertEqual([row["unresolved"] for row in rows], [True, False])

    def test_the_timing_report_marks_a_take_voiced_without_its_pause(self):
        """Sol review 4: the dropped-pause note reaches timing.json, not only the take manifest."""
        review = review_of((0.0, 1.0, "Wait — come here."), (1.2, 3.0, "Fine."))
        adapted = adapted_for(review, WAIT_ARABIC, FINE)
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            fit.write_take(job / "a.wav", measure.Audio(np.full(800, 2000, dtype=np.int16), 8000))
            checks = {"t1": ["decoded_pcm", generate.PAUSE_DROPPED], "t2": ["decoded_pcm"]}
            takes = [dict(turnId=turn["id"], audioPath="a.wav", start=turn["start"], end=turn["end"], duration=.1,
                          checks=checks[turn["id"]]) for turn in review["turns"]]
            manifest = dict(sourceId="s", reviewRevision=1, dialect="egyptian", takes=takes,
                            failures=[])
            fit.fit_timing(job, review, manifest, out=job / "out", adapted=adapted)
            rows = json.loads((job / "out" / "timing.json").read_text())["lines"]
        self.assertEqual([row["pauseDropped"] for row in rows], [True, False])
        self.assertFalse(fit.failure_row(dict(turnId="t1"), None)["pauseDropped"], "an unvoiced line paused nothing")

    def test_the_prompts_state_the_maximum_letters(self):
        from app.dialect import local

        context = [{"id": "t1", "speakerId": "a", "text": "Hi", "seconds": 1, "characterBudget": 15,
                    "maxArabicLetters": 15, "tooLongArabic": TOO_LONG}]
        payloads = []

        def request(endpoint, payload):
            payloads.append(payload)
            body = json.dumps({"lines": [{"id": "t1", "text": SHORTER, "uncertain": True}]})
            key = "response" if endpoint == "generate" else "message"
            return {"done_reason": "stop", key: body if key == "response" else {"content": body}}

        with patch.object(local, "request_ollama", side_effect=request):
            local.translate("egyptian", context, ["t1"])
            local.translate("egyptian", context, ["t1"], model=local.QWEN35_MODEL)
        # The system directions, not the scene JSON that carries the fields.
        prompts = [payloads[0]["prompt"].split("im_start|>user")[0], payloads[1]["messages"][0]["content"]]
        for prompt in prompts:
            self.assertIn("maxArabicLetters", prompt)
        plain = [dict(context[0])]
        for key in ("maxArabicLetters", "tooLongArabic"):
            del plain[0][key]
        payloads.clear()
        with patch.object(local, "request_ollama", side_effect=request):
            local.translate("egyptian", plain, ["t1"])
        self.assertNotIn("maxArabicLetters", payloads[0]["prompt"].split("im_start|>user")[0])

    def test_the_manifest_keeps_old_wording_until_a_reviewer_rewrites_the_line(self):
        from app.dialect.adapt import review_line

        review = review_of((0.0, 1.0, "Hi."))
        adapted = adapted_for(review, SHORTER)
        adapted["lines"][0]["oldWording"] = TOO_LONG
        self.assertIs(validate_manifest(adapted, review, "egyptian"), adapted)
        for bad in ("", None, 3):
            broken = json.loads(json.dumps(adapted))
            broken["lines"][0]["oldWording"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_manifest(broken, review, "egyptian")
        confirmed = review_line(adapted, review, "t1", SHORTER)  # as one-click confirms a flagged line
        self.assertEqual(confirmed["lines"][0]["oldWording"], TOO_LONG)
        edited = review_line(adapted, review, "t1", FINE)
        self.assertNotIn("oldWording", edited["lines"][0])

    def test_the_dub_adapt_stage_passes_the_media_end(self):
        from app.dub_jobs import LocalStages

        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "analysis.wav"
            write_silence(wav, 30.0)  # the audio track ends before the video does
            pacing.save_media_end(Path(folder), 40.0)
            stages = LocalStages(Path("/x"), "omnivoice", Path("/x"), None)
            with patch.object(LocalStages, "find_genders", return_value={}), \
                    patch.object(LocalStages, "names", return_value={}), \
                    patch("app.dub_jobs.adapt_with_fallback", return_value="adapted") as adapt:
                self.assertEqual(stages.adapt(SHORT_ROOM, "egyptian", wav=wav), "adapted")
        self.assertEqual(adapt.call_args.kwargs["media_end"], 40.0)


HESITANT = ["You, I mean, we, we could try.", "I mean, it's fine.", "We, we tried.", "Uh, okay.",
            "Um... sure.", "Wait... what?", "I was going to — never mind.", "I—I don't know.", "Well -- no."]
STEADY = ["I mean it.", "We could try.", "Hello, world.", "Well, I think so.", "I know that that is true.",
          "The umbrella is here.", "Huh, really?", "Mean, aren't you?"]


class HesitationTests(unittest.TestCase):
    def test_english_hesitations_and_self_corrections_are_found(self):
        for text in HESITANT:
            with self.subTest(text=text):
                self.assertTrue(pacing.hesitates(text))
        for text in STEADY:
            with self.subTest(text=text):
                self.assertFalse(pacing.hesitates(text))

    def test_arabic_phrases_split_at_the_matching_punctuation(self):
        english = "You, I mean, we, we could try."
        self.assertEqual(pacing.pause_phrases(english, "إنت، قصدي إحنا ممكن نجرب"),
                         ["إنت", "قصدي إحنا ممكن نجرب"])
        self.assertEqual(pacing.pause_phrases("Wait... what?", "استنى... إيه؟"), ["استنى", "إيه؟"])
        self.assertEqual(pacing.pause_phrases("Wait… what?", "استنى… إيه؟"), ["استنى", "إيه؟"])
        self.assertEqual(pacing.pause_phrases("I was — no.", "كنت — لأ."), ["كنت", "لأ."])
        self.assertEqual(pacing.pause_phrases("We, we tried.", "إحنا, إحنا حاولنا"), ["إحنا", "إحنا حاولنا"])
        self.assertIsNone(pacing.pause_phrases("Hello, world.", "أهلا، يا دنيا"), "no hesitation, no pause")
        self.assertIsNone(pacing.pause_phrases(english, "إنت قصدي إحنا"), "nothing to pause at")
        self.assertIsNone(pacing.pause_phrases("Um...", "امم..."), "a trailing mark is not between phrases")

    def test_a_hesitant_line_is_voiced_in_phrases_with_audible_pauses(self):
        review = review_of((0.0, 3.0, "You, I mean, we, we could."), (3.5, 4.0, "Yes."))
        adapted = adapted_for(review, "إنت، قصدي إحنا", "أيوه")
        heard = []
        provider = ToneProvider(0.4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = voice(root, review, adapted, Phrased(provider), heard=heard)
            take = manifest["takes"][0]
            with wave.open(str(root / take["audioPath"]), "rb") as stream:
                rate = stream.getframerate()
                samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        phrases = [call for call in provider.calls if call["turnId"] == "t1"]
        self.assertEqual([call["text"] for call in phrases], ["إنت", "قصدي إحنا"])
        self.assertEqual({(call["reference"], call["attempt"], call[pacing.PHRASE_SEED_KEY]) for call in phrases},
                         {(phrases[0]["reference"], 1, phrases[0][pacing.PHRASE_SEED_KEY])}, "one voice per line")
        self.assertNotIn(pacing.PHRASES_KEY, phrases[0])
        self.assertAlmostEqual(take["duration"], 0.8 + pacing.HESITATION_PAUSE_SECONDS, places=3)
        self.assertEqual(heard.count("1-1.wav"), 1, "screening hears the joined take")
        runs = measure.detect_runs(measure.Audio(samples, rate))
        self.assertEqual(len(runs), 2)
        self.assertGreaterEqual(runs[1][0] - runs[0][1], 0.2)
        self.assertLessEqual(take["start"] + take["duration"], review["turns"][1]["start"])

    def test_phrase_rooms_and_retake_targets_share_the_line_after_the_pauses(self):
        line = dict(turnId="t", speakerId="a", start=1.0, end=4.0, text="إنت، قصدي إحنا",
                    **{pacing.PHRASES_KEY: ["إنت", "قصدي إحنا"], TARGET_SPEECH_KEY: 2.25})
        rows = phrase_lines(line, 2)
        total = sum(cue_frames(row) for row in rows) / EXPORT_RATE
        self.assertLessEqual(total + pacing.HESITATION_PAUSE_SECONDS, 3.0 + 1e-9)
        self.assertAlmostEqual(sum(row[TARGET_SPEECH_KEY] for row in rows), 2.25 - pacing.HESITATION_PAUSE_SECONDS)
        self.assertEqual([row["start"] for row in rows], [1.0, 1.0])
        self.assertIsNone(phrase_lines(dict(line, end=1.9), 1), "no room for pauses: voice the line whole")

    def test_a_line_without_room_for_pauses_is_voiced_whole(self):
        review = review_of((0.0, 0.9, "You, I mean, we."), (1.0, 2.0, "Yes."))
        adapted = adapted_for(review, "إنت، قصدي إحنا", "أيوه")
        provider = ToneProvider(0.4)
        with tempfile.TemporaryDirectory() as folder:
            voice(Path(folder), review, adapted, Phrased(provider))
        self.assertEqual([call["text"] for call in provider.calls if call["turnId"] == "t1"], ["إنت، قصدي إحنا"])

    def test_lines_without_hesitation_are_unchanged(self):
        review = review_of((0.0, 1.0, "Hello, world."), (2.0, 3.0, "We could try."))
        adapted = adapted_for(review, "أهلا، يا دنيا", "ممكن نجرب")
        results = []
        for wrap in (lambda provider: provider, Phrased):
            provider = RoomProvider()
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                manifest = voice(root, review, adapted, wrap(provider))
                audio = [(root / take["audioPath"]).read_bytes() for take in manifest["takes"]]
            for take in manifest["takes"]:
                take.pop("audioPath")
            results.append((provider.calls, manifest, audio))
        self.assertEqual(results[0], results[1])
        self.assertTrue(all(pacing.PHRASES_KEY not in call for call in results[0][0]))

    def test_the_wrapper_passes_a_plain_line_through_untouched(self):
        line = dict(turnId="t", speakerId="a", start=0, end=1, text="أهلا")
        provider = RoomProvider()
        wrapped = Phrased(provider)
        self.assertEqual(wrapped.name, "room")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "take.wav"
            self.assertIs(wrapped.synthesize(line, "ref", "egyptian", 1, path, strategy=Strategy.FIT_CUE),
                          StopReason.COMPLETE)
        self.assertEqual(provider.calls, [dict(line, reference="ref", attempt=1, strategy=Strategy.FIT_CUE)])

    def test_a_failed_phrase_fails_the_line(self):
        class Failing(ToneProvider):
            def synthesize(self, line, *args, **kwargs):
                super().synthesize(line, *args, **kwargs)
                return StopReason.REPETITION_GUARD if line["text"] == "قصدي إحنا" else StopReason.COMPLETE

        line = dict(turnId="t", speakerId="a", start=0, end=3, text="إنت، قصدي إحنا",
                    **{pacing.PHRASES_KEY: ["إنت", "قصدي إحنا"]})
        with tempfile.TemporaryDirectory() as folder:
            stop = Phrased(Failing(0.4)).synthesize(line, "ref", "egyptian", 1, Path(folder) / "take.wav",
                                                    strategy=Strategy.DEFAULT)
        self.assertIs(stop, StopReason.REPETITION_GUARD)


class NoOverlapTests(unittest.TestCase):
    def test_no_take_overlaps_the_next_line_or_runs_past_the_video(self):
        review = review_of((0.0, 2.5, "One, I mean, two."), (3.0, 4.0, "Three."), (4.0, 5.0, "Uh, four."))
        adapted = adapted_for(review, "واحد، قصدي اتنين", "تلاتة", "اممم، أربعة")
        for wrap in (lambda provider: provider, Phrased):
            with self.subTest(wrap=wrap), tempfile.TemporaryDirectory() as folder:
                provider = RoomProvider()
                manifest = voice(Path(folder), review, adapted, wrap(provider), media_end=6.5)
                self.assertEqual(manifest["failures"], [])
                if wrap is Phrased:
                    self.assertEqual(len(provider.calls), 5, "both hesitant lines are voiced in two phrases")
                ends = [turn["start"] for turn in review["turns"][1:]] + [6.5]
                for take, limit in zip(manifest["takes"], ends):
                    self.assertLessEqual(take["start"] + take["duration"], limit + 1e-9)



class DurationProvider(RoomProvider):
    """Speaks for the duration OmniVoice would ask for, plus its padding at both ends, as OmniVoice does."""

    def __init__(self):
        super().__init__()
        self.written = []

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        self.calls.append(dict(line, reference=Path(reference).name, attempt=attempt, strategy=strategy))
        seconds = omnivoice_options(line, attempt, strategy)["duration"]  # raises as OmniVoice would
        write_tone(path, seconds + 2 * take_selection.OMNIVOICE_PADDING_SECONDS)
        self.written.append((line["turnId"], seconds))
        return StopReason.FIXED_LENGTH_COMPLETE


def voice_hearing(root, review, adapted, provider, hear):
    """`voice`, but screening hears `hear(file name, line text)` instead of the exact words."""
    write_tone(root / "a.wav", 0.5)
    write_tone(root / "b.wav", 0.5)
    refs = [{"speakerId": speaker, "start": turn["start"], "end": turn["end"], "audioPath": f"{speaker}.wav"}
            for speaker in ("a", "b") for turn in review["turns"][:2] if turn["speakerId"] == speaker]
    texts = [pacing.spoken_script(line["text"]) for line in adapted["lines"]]

    def transcribe(path):
        name = Path(path).name
        return hear(name, texts[int(name.split("-")[0]) - 1])

    return generate_takes(root, review, "egyptian", adapted, refs, provider, transcribe)


# Elephants Dream on the owner's Mac (#167 at 1fef279): turn-2, a 0.72 s cue with 0.40 s of silence after it.
TURN2 = review_of((5.0, 6.2, "Proog."), (6.48, 7.20, "I just want to"), (7.60, 9.0, "Look."))
TURN2_ARABIC = "أنا بس عايز..."
TURN2_SHORTER = "عايز..."
STAY = "خليك معايا هنا"  # natural 1.5 s: past MAX_SQUEEZE in 1.2 s of speech, within the last resort


def obedient(first, shorter, seen):
    """A model that answers the shorter-wording request with the longest wording within maxArabicLetters."""
    def translate(dialect, context, targets):
        seen.append({row["id"]: dict(row) for row in context})
        rows = {row["id"]: row for row in context}
        answers = {}
        for turn in targets:
            if "maxArabicLetters" not in rows[turn]:
                answers[turn] = first[turn]
                continue
            fitting = [text for text in (first[turn], *shorter.get(turn, ()))
                       if letters(text) <= rows[turn]["maxArabicLetters"]]
            answers[turn] = max(fitting, key=letters) if fitting else first[turn]
        return {turn: {"text": text, "uncertain": False} for turn, text in answers.items()}
    return translate


class LastResortTests(unittest.TestCase):
    """R1: the squeeze floor never turns an Arabic line into English."""

    def test_the_floor_order_squeeze_then_room_down_to_the_last_resort(self):
        self.assertEqual(pacing.MAX_SQUEEZE_LAST_RESORT, 1.35)
        room = pacing.speech_room(1.40)
        self.assertEqual(pacing.speech_floor(FINE, room), pacing.squeeze_floor(FINE))
        self.assertGreater(pacing.squeeze_floor(STAY), room, "it cannot fit at MAX_SQUEEZE")
        self.assertEqual(pacing.speech_floor(STAY, room), room, "so its speech fills the room")
        self.assertTrue(pacing.fits_last_resort(STAY, 1.40))
        self.assertGreater(pacing.speech_floor(TOO_LONG, room), room, "beyond the last resort no take can fit")

    def test_the_shorter_line_retry_triggers_for_turn_2_and_is_recorded(self):
        seen, logged = [], []
        translate = obedient({"t1": FINE, "t2": TURN2_ARABIC, "t3": "بص"}, {"t2": (TURN2_SHORTER,)}, seen)
        result = adapt_with_fallback(TURN2, "egyptian", [("jais", translate)], log=logged.append, judge=complete)
        self.assertEqual(len(seen), 2, "one shorter-wording request")
        retry = seen[1]["t2"]
        # The cue's character budget (11) is above the 10 letters it has: asking for that changes nothing.
        self.assertGreaterEqual(character_budget(TURN2["turns"][1]), letters(TURN2_ARABIC))
        self.assertLess(retry["maxArabicLetters"], letters(TURN2_ARABIC))
        self.assertEqual(retry["tooLongArabic"], TURN2_ARABIC)
        line = result["lines"][1]
        self.assertEqual((line["text"], line["oldWording"]), (TURN2_SHORTER, TURN2_ARABIC))
        self.assertTrue(any("t2" in message and "shortened" in message for message in logged))

    def test_turn_2_still_too_long_falls_back_once_and_is_reported_unresolved(self):
        seen, logged = [], []
        stubborn = obedient({"t1": FINE, "t2": TURN2_ARABIC, "t3": "بص"}, {}, seen)
        adapted = adapt_with_fallback(TURN2, "egyptian", [("jais", stubborn)], log=logged.append)
        self.assertEqual(len(seen), 2, "the shorter line was asked for first")
        self.assertNotIn("oldWording", adapted["lines"][1])
        self.assertTrue(any("t2" in message and "no shorter" in message for message in logged))
        # Its 0.92 s of speech would be 1.63x its natural 1.5 s: past the last resort, measured on speech.
        self.assertFalse(pacing.fits_last_resort(TURN2_ARABIC, 0.72 + 0.40))
        provider = DurationProvider()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = voice(root, TURN2, adapted, provider)
            failure, = manifest["failures"]
            self.assertEqual((failure["turnId"], failure["attempts"]), ("t2", 1), "no identical retries")
            self.assertNotIn("t2", [turn for turn, _ in provider.written])
            fit.fit_timing(root, TURN2, manifest, out=root / "out", adapted=adapted)
            rows = {row["turnId"]: row for row in json.loads((root / "out" / "timing.json").read_text())["lines"]}
        self.assertTrue(rows["t2"]["unresolved"])
        self.assertFalse(rows["t1"]["unresolved"])

    def test_a_line_too_long_even_for_the_last_resort_falls_back_without_a_floor_overrun(self):
        adapted = adapted_for(TURN2, FINE, "أنا بس كنت عايز أقولك حاجة مهمة قوي", "بص")
        provider = DurationProvider()
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), TURN2, adapted, provider)
        failure, = manifest["failures"]
        self.assertEqual(failure["turnId"], "t2")
        self.assertIn(TOO_LONG_FOR_SLOT, failure["reason"])
        self.assertNotIn("take_exceeds_cue", failure["reason"])
        self.assertNotIn("t2", [turn for turn, _ in provider.written], "no take was voiced to be rejected")

    def test_no_omnivoice_request_overruns_the_slot_because_of_the_floor(self):
        for text in (FINE, TURN2_ARABIC, "أنا عايز", TOO_LONG):
            line = dict(text=text, start=6.48, end=7.60)
            for strategy in Strategy:
                for attempt in (1, 2, 3):
                    with self.subTest(text=text, strategy=strategy, attempt=attempt):
                        try:
                            seconds = omnivoice_options(line, attempt, strategy)["duration"]
                        except TakeError as error:
                            self.assertEqual(str(error), TOO_LONG_FOR_SLOT)
                            self.assertFalse(pacing.fits_last_resort(text, 1.12))
                            continue
                        self.assertLessEqual(seconds, pacing.speech_room(1.12) + 1e-9)
            self.assertIsInstance(OmniVoice.clamp_retake_duration(line, 0.3), float, "a retake clamp never raises")


# turn-4: a 2.32 s cue with 2.80 s of silence after it; the English hesitates ("I mean,") after a name.
TURN4 = review_of((7.6, 9.4, "Look."), (9.82, 12.14, "Emo, look. But I mean, listen."), (14.94, 16.0, "No."))
TURN4_ARABIC = "عماد، بص. بس قصدي اسمع."
HESITANT_LINE = review_of((0.0, 3.0, "You, I mean, we could."), (3.5, 4.5, "Yes."))
HESITANT_ARABIC = "إنت، قصدي إحنا ممكن"


def omnivoice_phrase(rate, speech, tail):
    """A phrase as OmniVoice writes it: padding, a word, its quiet release, the decoder's fade, padding."""
    pad = np.zeros(round(take_selection.OMNIVOICE_PADDING_SECONDS * rate))
    word = 8000 * np.sin(2 * np.pi * 180 * np.arange(round(speech * rate)) / rate)
    release = 640 * np.sin(2 * np.pi * 180 * np.arange(round(tail * rate)) / rate)
    voice_ = np.r_[word, release]
    fade = round(0.1 * rate)
    voice_[-fade:] *= np.linspace(1, 0, fade)
    return np.r_[pad, voice_, pad].astype("<i2")


class HesitationFallbackTests(unittest.TestCase):
    """R2: the hesitation path is never worse than a normal take."""

    def test_turn_4_pauses_only_where_the_english_hesitates(self):
        self.assertTrue(pacing.hesitates(TURN4["turns"][1]["text"]))
        # The one Arabic comma follows the name, as "Emo," does; the English hesitation has no Arabic mark.
        self.assertIsNone(pacing.pause_phrases(TURN4["turns"][1]["text"], TURN4_ARABIC))
        self.assertEqual(pacing.pause_phrases("Emo, we, we can go.", "عماد، إحنا، إحنا نقدر نروح"),
                         ["عماد، إحنا", "إحنا نقدر نروح"])
        self.assertEqual(pacing.pause_phrases("Emo, I mean, look.", "عماد، قصدي، بص."), ["عماد", "قصدي", "بص."])
        self.assertEqual(pacing.pause_phrases("Uh, four.", "اممم، أربعة"), ["اممم", "أربعة"])

    def test_turn_4_is_voiced_whole_and_accepted_on_the_first_try(self):
        class Turn4(ToneProvider):
            def synthesize(self, line, *args, **kwargs):
                self.seconds = 2.28 if line["turnId"] == "t2" else 0.5  # the 2.28 s take it had before #167
                return super().synthesize(line, *args, **kwargs)

        adapted = adapted_for(TURN4, "بص", TURN4_ARABIC, "لأ")
        provider = Turn4(0.5)
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), TURN4, adapted, Phrased(provider))
        self.assertEqual(manifest["failures"], [])
        calls = [call for call in provider.calls if call["turnId"] == "t2"]
        self.assertEqual([(call["text"], call["attempt"]) for call in calls], [(TURN4_ARABIC, 1)])

    def test_a_joined_take_is_judged_cut_only_when_its_last_phrase_is(self):
        rate = 24000
        with tempfile.TemporaryDirectory() as folder:
            parts = []
            for index, seconds in enumerate((0.5, 1.2)):
                parts.append(Path(folder) / f"phrase-{index}.wav")
                fit.write_take(parts[-1], measure.Audio(omnivoice_phrase(rate, seconds, 0.4), rate))
            join_phrases(parts, Path(folder) / "joined.wav")
            with wave.open(str(parts[1]), "rb") as stream:
                last = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
            with wave.open(str(Path(folder) / "joined.wav"), "rb") as stream:
                joined = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        self.assertFalse(take_selection.has_cut_ending(last, rate, has_fade=True))
        self.assertFalse(take_selection.has_cut_ending(joined, rate, has_fade=True, phrased=True))
        # The cause on turn-4: the pause's digital silence was taken for the bed under the speech.
        with patch.object(take_selection, "last_phrase_start", return_value=0):
            self.assertTrue(take_selection.has_cut_ending(joined, rate, has_fade=True, phrased=True))
        self.assertGreater(take_selection.last_phrase_start(joined, rate, len(joined)), len(joined) // 3)
        pad = np.zeros(round(take_selection.OMNIVOICE_PADDING_SECONDS * rate), dtype="<i2")
        cut = np.r_[pad, (8000 * np.sin(2 * np.pi * 180 * np.arange(rate) / rate)).astype("<i2"), pad]
        self.assertTrue(take_selection.has_cut_ending(np.r_[last, np.zeros(6000, dtype="<i2"), cut], rate,
                                                      has_fade=True, phrased=True), "a cut last phrase is still a cut")

    def test_a_phrased_take_that_fails_screening_is_retried_whole_before_counting_attempts(self):
        adapted = adapted_for(HESITANT_LINE, HESITANT_ARABIC, "أيوه")
        provider = ToneProvider(0.6)
        heard = []

        def hear(name, text):
            heard.append(name)
            return "إنت" if name == "1-1.wav" else text  # the joined take loses words

        with tempfile.TemporaryDirectory() as folder:
            manifest = voice_hearing(Path(folder), HESITANT_LINE, adapted, Phrased(provider), hear)
        self.assertEqual(manifest["failures"], [])
        take = {take["turnId"]: take for take in manifest["takes"]}["t1"]
        self.assertNotIn("best_effort", take["checks"], "the clean whole take wins over the soft phrased one")
        calls = [call for call in provider.calls if call["turnId"] == "t1"]
        self.assertEqual([call["text"] for call in calls], ["إنت", "قصدي إحنا ممكن", HESITANT_ARABIC])
        whole = calls[-1]
        self.assertEqual((whole["attempt"], whole["strategy"]), (1, Strategy.DEFAULT), "a fresh first attempt")
        self.assertNotIn(pacing.PHRASES_KEY, whole)
        self.assertEqual(take["duration"], 0.6)

    def test_a_phrased_take_that_cannot_be_built_is_retried_whole(self):
        class Failing(ToneProvider):
            def synthesize(self, line, *args, **kwargs):
                super().synthesize(line, *args, **kwargs)
                return StopReason.REPETITION_GUARD if line["text"] == "قصدي إحنا ممكن" else StopReason.COMPLETE

        adapted = adapted_for(HESITANT_LINE, HESITANT_ARABIC, "أيوه")
        provider = Failing(0.6)
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), HESITANT_LINE, adapted, Phrased(provider))
        self.assertEqual(manifest["failures"], [])
        calls = [call for call in provider.calls if call["turnId"] == "t1"]
        self.assertEqual([(call["text"], call["attempt"]) for call in calls],
                         [("إنت", 1), ("قصدي إحنا ممكن", 1), (HESITANT_ARABIC, 1)])

    def test_the_phrased_try_is_not_one_of_the_counted_attempts(self):
        adapted = adapted_for(HESITANT_LINE, HESITANT_ARABIC, "أيوه")
        provider = ToneProvider(0.6)
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice_hearing(Path(folder), HESITANT_LINE, adapted, Phrased(provider),
                                     lambda name, text: text if name.startswith("2-") else "كلام تاني خالص")
        failure, = manifest["failures"]
        self.assertEqual(failure["attempts"], 3)
        whole = [call for call in provider.calls if call["turnId"] == "t1" and call["text"] == HESITANT_ARABIC]
        self.assertEqual([call["attempt"] for call in whole], [1, 2, 3])



class SpeechMeasuredSqueezeTests(unittest.TestCase):
    """Review R1: MAX_SQUEEZE and the last resort are both measured on speech, never on padding."""

    def test_the_last_resort_floor_is_speech_at_the_last_resort_pace(self):
        for text in (FINE, STAY, TURN2_ARABIC, TOO_LONG):
            with self.subTest(text=text):
                self.assertAlmostEqual(pacing.last_resort_floor(text),
                                       pacing.natural_seconds(text) / pacing.MAX_SQUEEZE_LAST_RESORT)

    def test_stay_with_me_in_1_30_s_is_not_forced_below_the_last_resort(self):
        # The review's case: 1.10 s of speech for a natural 1.5 s line is 1.36x, past the last resort.
        line = dict(text=STAY, start=0.0, end=1.30)
        for strategy in Strategy:
            for attempt in (1, 2, 3):
                with self.subTest(strategy=strategy, attempt=attempt), \
                        self.assertRaisesRegex(TakeError, TOO_LONG_FOR_SLOT):
                    omnivoice_options(line, attempt, strategy)

    def test_no_request_is_ever_said_faster_than_the_last_resort(self):
        for text in (FINE, STAY, TURN2_ARABIC, "أنا عايز", TOO_LONG, LONG):
            for end in (0.45, 0.9, 1.12, 1.30, 1.40, 2.0, 4.0):
                line = dict(text=text, start=0.0, end=end)
                for strategy in Strategy:
                    for attempt in (1, 2, 3):
                        try:
                            seconds = omnivoice_options(line, attempt, strategy)["duration"]
                        except TakeError:
                            continue
                        with self.subTest(text=text, end=end, strategy=strategy, attempt=attempt):
                            self.assertLessEqual(pacing.natural_seconds(text) / seconds,
                                                 pacing.MAX_SQUEEZE_LAST_RESORT + 1e-9)
                            self.assertLessEqual(seconds, pacing.speech_room(end) + 1e-9)

    def test_the_last_resort_still_keeps_a_line_arabic_when_its_speech_fits(self):
        review = review_of((0.0, 1.0, "Stay with me here."), (1.4, 2.4, "Fine."))
        adapted = adapted_for(review, STAY, FINE)
        provider = DurationProvider()
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), review, adapted, provider)
        self.assertEqual(manifest["failures"], [])
        speech = dict(provider.written)["t1"]
        self.assertAlmostEqual(speech, pacing.speech_room(1.4))
        self.assertGreater(pacing.natural_seconds(STAY) / speech, pacing.MAX_SQUEEZE)
        self.assertLessEqual(pacing.natural_seconds(STAY) / speech, pacing.MAX_SQUEEZE_LAST_RESORT)

    def test_a_line_no_take_can_fit_is_tried_once_not_three_times(self):
        review = review_of((0.0, 0.45, "Stay with me here."), (0.45, 1.5, "Fine."))
        adapted = adapted_for(review, STAY, FINE)
        provider = DurationProvider()
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), review, adapted, provider)
        failure, = manifest["failures"]
        self.assertEqual((failure["turnId"], failure["attempts"]), ("t1", 1))
        self.assertEqual(failure["reason"].count(TOO_LONG_FOR_SLOT), 1)

    def test_a_timing_retake_or_stretch_keeps_speech_at_max_squeeze_once_padding_is_removed(self):
        words = "مرحبا بكم"
        floors = retake.Floors.of(words)
        self.assertAlmostEqual(floors.take, pacing.squeeze_floor(words)
                               + 2 * take_selection.OMNIVOICE_PADDING_SECONDS)
        english = ((0.1, 1.1),)
        original = retake_tone(1.4, lead=0.1)
        before = measure.compare_runs(english, measure.detect_runs(original))
        line = dict(text=words, speakerId="s", turnId="t", start=0, end=3)
        # A whole take just above the speech floor, yet its speech (take less padding) is below it.
        provider = FixedLengthTone(retake_tone(pacing.squeeze_floor(words) - 0.15, lead=0.05))
        voice_ = retake.Voice(provider, lambda _: words, None, "egyptian", {"t": (line, "ref", True)})
        speeds = []

        def stretch(audio, speed, path, **kwargs):
            speeds.append(speed)
            fit.write_take(path, measure.Audio(audio.samples[:round(len(audio.samples) / speed)], audio.rate))

        with tempfile.TemporaryDirectory() as folder, patch.object(retake, "stretch", side_effect=stretch):
            result = retake.improve(voice_, retake.Budget(4, 20, lambda: 0), dict(turnId="t", provider="fake"),
                                    original, before, english, (cue_frames(line), 0, 3), Path(folder))
        self.assertIsNone(result)
        duration = len(original.samples) / original.rate
        for speed in speeds:
            self.assertGreaterEqual(pacing.speech_room(duration / speed), pacing.squeeze_floor(words) - 1e-9)


def write_cli_inputs(job, review, adapted):
    from app.dialect.manifest import write_manifest as write_adapted
    from app.review import save_review

    save_review(job / "review.json", review)
    write_adapted(job / "adapted.json", adapted, review, "egyptian")
    write_tone(job / "a.wav", 0.5)
    write_tone(job / "b.wav", 0.5)
    refs = [{"speakerId": turn["speakerId"], "start": turn["start"], "end": turn["end"],
             "audioPath": f"{turn['speakerId']}.wav"} for turn in review["turns"]]
    (job / "refs.json").write_text(json.dumps(refs))


class FailureOnlyReportTests(unittest.TestCase):
    """Review R1: a run that kept no take still writes its timing report."""

    def test_the_fit_reports_every_failed_line_when_no_take_was_kept(self):
        from app.voice.__main__ import fit_screened_takes

        review = review_of((0.0, 0.45, "Stay with me here."))
        adapted = adapted_for(review, STAY)
        adapted["lines"][0]["oldWording"] = STAY + " شوية"
        failure = dict(turnId="t1", speakerId="a", attempts=1, reason=TOO_LONG_FOR_SLOT)
        manifest = dict(sourceId=review["sourceId"], reviewRevision=1, dialect="egyptian", takes=[],
                        failures=[failure])
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            result = fit_screened_takes(job, review, manifest, sidecar_path=job / "timing.json", adapted=adapted)
            report = json.loads((job / "timing.json").read_text())
            leftovers = [path.name for path in job.iterdir() if path.name != "timing.json"]
        self.assertEqual(result["failures"], [failure])
        row, = report["lines"]
        self.assertEqual((row["turnId"], row["unresolved"], row["oldWording"]), ("t1", True, STAY + " شوية"))
        self.assertEqual(leftovers, [])

    def test_the_voice_cli_writes_the_failure_only_report(self):
        from app.voice import __main__ as voice_cli

        review = review_of((0.0, 0.45, "Stay with me here."), (0.45, 2.0, "Fine."))
        adapted = adapted_for(review, STAY, FINE)
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            write_cli_inputs(job, review, adapted)
            argv = ["voice", str(job), str(job / "review.json"), "egyptian", str(job / "adapted.json"),
                    "--references", str(job / "refs.json"), "--provider", "omnivoice", "--output", "out.json"]

            def transcribe(path):
                return pacing.spoken_script([STAY, FINE][int(Path(path).name.split("-")[0]) - 1])

            with patch("sys.argv", argv), patch.object(voice_cli, "local_models",
                                                       return_value=(DurationProvider(), transcribe)), \
                    patch("builtins.print"):
                voice_cli.main()
            report = json.loads((job / "timing.json").read_text())
            written = json.loads((job / "out.json").read_text())
        self.assertEqual([take["turnId"] for take in written["takes"]], ["t2"])
        rows = {row["turnId"]: row for row in report["lines"]}
        self.assertTrue(rows["t1"]["unresolved"])
        self.assertFalse(rows["t2"]["unresolved"])

    def test_the_voice_cli_reports_when_every_line_failed(self):
        from app.voice import __main__ as voice_cli

        review = review_of((0.0, 0.45, "Stay with me here."))
        adapted = adapted_for(review, STAY)
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            write_cli_inputs(job, review, adapted)
            argv = ["voice", str(job), str(job / "review.json"), "egyptian", str(job / "adapted.json"),
                    "--references", str(job / "refs.json"), "--provider", "omnivoice", "--output", "out.json"]
            with patch("sys.argv", argv), patch.object(voice_cli, "local_models",
                                                       return_value=(DurationProvider(), lambda _: STAY)), \
                    patch("builtins.print"):
                voice_cli.main()
            report = json.loads((job / "timing.json").read_text())
        row, = report["lines"]
        self.assertEqual((row["turnId"], row["unresolved"]), ("t1", True))
        self.assertEqual(row["before"], {"abstain": fit.NO_TAKE})


VOCATIVE = review_of((0.0, 4.0, "Listen, friend. I mean, leave now."), (4.5, 5.5, "Go."))
VOCATIVE_ARABIC = "اسمع يا صاحبي، قصدي امشي دلوقتي"
WAIT = review_of((0.0, 1.0, "Wait — come here."), (1.6, 2.6, "Fine."))
WAIT_ARABIC = "استنى، تعالى هنا"


class HesitationBudgetTests(unittest.TestCase):
    """Review R2: pauses follow the hesitation, and the once-only retry makes room for them."""

    def test_a_pause_follows_the_hesitation_when_the_arabic_drops_a_vocative_comma(self):
        self.assertEqual(pacing.pause_phrases(VOCATIVE["turns"][0]["text"], VOCATIVE_ARABIC),
                         ["اسمع يا صاحبي", "قصدي امشي دلوقتي"])
        # The other way: a comma the English hesitation lacks is placed by its position, not its index.
        self.assertEqual(pacing.pause_phrases("Uh I think we go.", "يعني، أنا شايف إننا نمشي"),
                         ["يعني", "أنا شايف إننا نمشي"])
        self.assertEqual(pacing.pause_phrases("Wait, friend, uh, leave.", "استنى يا صاحبي، اممم، امشي"),
                         ["استنى يا صاحبي", "اممم", "امشي"])

    def test_the_vocative_line_is_voiced_with_its_pause(self):
        adapted = adapted_for(VOCATIVE, VOCATIVE_ARABIC, "امشي")
        provider = ToneProvider(0.6)
        with tempfile.TemporaryDirectory() as folder:
            voice(Path(folder), VOCATIVE, adapted, Phrased(provider))
        self.assertEqual([call["text"] for call in provider.calls if call["turnId"] == "t1"],
                         ["اسمع يا صاحبي", "قصدي امشي دلوقتي"])

    def test_the_slot_check_counts_the_pauses_a_hesitant_line_needs(self):
        english = WAIT["turns"][0]["text"]
        self.assertTrue(pacing.fits_room(WAIT_ARABIC, 1.6), "the whole line alone fits")
        self.assertFalse(pacing.fits_line(english, WAIT_ARABIC, 1.6), "with its pause it does not")
        self.assertTrue(pacing.fits_line(english, WAIT_ARABIC, 4.0))
        self.assertEqual(pacing.fits_line("Fine.", WAIT_ARABIC, 1.6), pacing.fits_room(WAIT_ARABIC, 1.6))
        self.assertLess(pacing.room_characters(1.6, phrases=2), pacing.room_characters(1.6))
        self.assertEqual(pacing.room_characters(1.6, phrases=1), pacing.room_characters(1.6))

    def test_wait_come_here_is_asked_for_a_shorter_wording_that_leaves_room_for_its_pause(self):
        seen, logged = [], []
        translate = obedient({"t1": WAIT_ARABIC, "t2": FINE}, {"t1": ("استنى، تعالى", "تعالى")}, seen)
        review = review_of((0.0, 1.0, "Wait — come here."), (2.6, 3.6, "Fine."))
        result = adapt_with_fallback(review, "egyptian", [("jais", translate)], log=logged.append, judge=complete)
        self.assertEqual(len(seen), 2, "one shorter-wording request, for the pause")
        retry = seen[1]["t1"]
        self.assertEqual(retry["tooLongArabic"], WAIT_ARABIC)
        self.assertEqual(retry["maxArabicLetters"],
                         letter_limit(WAIT_ARABIC, 2.6, character_budget(review["turns"][0]), phrases=2))
        line = result["lines"][0]
        self.assertEqual((line["text"], line["oldWording"]), ("استنى، تعالى", WAIT_ARABIC))
        self.assertTrue(pacing.fits_line("Wait — come here.", line["text"], 2.6))
        provider = RoomProvider()
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), review, result, Phrased(provider))
        self.assertEqual(manifest["failures"], [])
        self.assertEqual([call["text"] for call in provider.calls if call["turnId"] == "t1"],
                         ["استنى", "تعالى"], "voiced with its pause")

    def test_the_shorter_wording_prompt_asks_to_keep_the_pause_marks(self):
        from app.dialect import local

        context = [{"id": "t1", "text": "Wait — come here.", "maxArabicLetters": 9, "tooLongArabic": WAIT_ARABIC}]
        self.assertIn("pause", local.shorter_wording(context))

    def test_a_line_voiced_without_its_pauses_is_logged_and_screened_as_one_take(self):
        adapted = adapted_for(WAIT, WAIT_ARABIC, FINE)
        provider = RoomProvider()
        with tempfile.TemporaryDirectory() as folder, self.assertLogs("app.voice.generate", "WARNING") as logs:
            manifest = voice(Path(folder), WAIT, adapted, Phrased(provider))
        self.assertEqual(manifest["failures"], [])
        calls = [call for call in provider.calls if call["turnId"] == "t1"]
        self.assertEqual([call["text"] for call in calls], [WAIT_ARABIC])
        self.assertNotIn(pacing.PHRASES_KEY, calls[0], "not marked phrased, so not screened as a joined take")
        self.assertIn("t1", logs.output[0])
        self.assertIn(generate.PAUSE_DROPPED, manifest["takes"][0]["checks"], "and the review is told")


class LetterLimitTests(unittest.TestCase):
    """Review R3: a shorter reply is adopted only within the letters it was asked for."""

    def test_a_reply_over_the_requested_letters_is_refused(self):
        seen, logged = [], []
        over = "لازم نرجع على بيتنا"
        first = model({"t1": TOO_LONG, "t2": FINE}, {"t1": over}, seen=seen)
        result = adapt_with_fallback(SHORT_ROOM, "egyptian", [("jais", first)], log=logged.append,
                                     genders={"a": "male", "b": "female"})
        retry = {row["id"]: row for row in seen[1][1]}["t1"]
        self.assertEqual((retry["speakerGender"], retry["listenerGender"]), ("male", "female"))
        self.assertLess(letters(over), letters(TOO_LONG), "shorter than the original")
        self.assertGreater(letters(over), retry["maxArabicLetters"], "but over what was asked")
        line = result["lines"][0]
        self.assertEqual(line["text"], TOO_LONG)
        self.assertNotIn("oldWording", line)
        self.assertEqual(len(seen), 2, "asked once only")
        self.assertTrue(any("t1" in message and "no shorter" in message for message in logged))

    def test_a_reply_within_the_requested_letters_is_adopted(self):
        seen = []
        first = model({"t1": TOO_LONG, "t2": FINE}, {"t1": SHORTER}, seen=seen)
        result = adapt_with_fallback(SHORT_ROOM, "egyptian", [("jais", first)], judge=complete)
        self.assertLessEqual(letters(SHORTER), {row["id"]: row for row in seen[1][1]}["t1"]["maxArabicLetters"])
        self.assertEqual(result["lines"][0]["oldWording"], TOO_LONG)

    def test_the_review_payload_shows_the_replaced_wording(self):
        from app.dub_jobs import DubJob, script_lines

        review = review_of((0.0, 1.0, "Hi."), (2.0, 3.0, "Bye."))
        adapted = adapted_for(review, SHORTER, FINE)
        adapted["lines"][0]["oldWording"] = TOO_LONG
        rows = script_lines(review, adapted)
        self.assertEqual(rows[0]["oldWording"], TOO_LONG)
        self.assertNotIn("oldWording", rows[1])
        job = DubJob(Path("/tmp"), Path("/tmp"), "/media/u/dub/j", review, "egyptian", stage="review",
                     adapted=adapted)
        self.assertEqual(job.snapshot()["lines"][0]["oldWording"], TOO_LONG)
        static = Path(__file__).resolve().parents[1] / "app/static"
        for name in ("dub.js", "quick.js"):
            with self.subTest(name=name):
                self.assertIn("oldWording", (static / name).read_text())

    def test_old_wording_has_one_name(self):
        root = Path(__file__).resolve().parents[1] / "app"
        for name in ("dialect/adapt.py", "timing/fit.py"):
            with self.subTest(name=name):
                self.assertNotIn('"oldWording"', (root / name).read_text())


class ProbedMediaEndTests(unittest.TestCase):
    """Review R4: voice and timing use the probed video end, not the end of an audio file."""

    def test_upload_keeps_the_probed_video_length(self):
        from app.server import IntakeServer
        from tests.test_upload import UploadWarningTest

        def extract(original, analysis, probe):
            write_silence(analysis, 30.0)  # the audio track stops 10 s before the video
            return 40.004

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "uploads"
            work.mkdir()
            server = IntakeServer(0, work, None, root / "python", root / "cache", root / "reviews")
            from threading import Thread
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                case = UploadWarningTest()
                case.server = server
                with patch("app.server.extract_audio", side_effect=extract), \
                        patch("app.server.sortformer_ready", return_value=True):
                    status, body = case.upload()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            upload, = work.iterdir()
            self.assertEqual(status, 201)
            self.assertEqual(body["duration"], 40.0, "shown rounded")
            self.assertEqual(pacing.read_media_end(upload), 40.004, "kept exact")

    def test_the_voice_stage_is_given_the_video_end_not_the_dialogue_stem(self):
        from app.dub_jobs import DIALOGUE_STEM_NAME, LocalStages

        stages = LocalStages(Path(sys_executable()), "omnivoice", Path(sys_executable()), None)
        with tempfile.TemporaryDirectory() as folder:
            upload = Path(folder)
            job = upload / "job"
            job.mkdir()
            stem = upload / DIALOGUE_STEM_NAME
            write_silence(stem, 30.0)
            pacing.save_media_end(upload, 40.0)
            review = review_of((26.0, 27.0, "Last."))
            with patch.object(LocalStages, "run", side_effect=RuntimeError("stop")) as run, \
                    patch("app.dub_jobs.write_manifest"):
                with self.assertRaises(RuntimeError):
                    stages.screen(job, stem, review, "egyptian", adapted_for(review, "آخر"), {"t1"},
                                  Path(sys_executable()), "omnivoice")
            args = [str(arg) for arg in run.call_args.args]
            self.assertEqual(args[args.index("--media-end") + 1], "40.0")
            (upload / pacing.MEDIA_END_NAME).unlink()
            with patch.object(LocalStages, "run", side_effect=RuntimeError("stop")) as run, \
                    patch("app.dub_jobs.write_manifest"):
                with self.assertRaises(RuntimeError):
                    stages.screen(job, stem, review, "egyptian", adapted_for(review, "آخر"), {"t1"},
                                  Path(sys_executable()), "omnivoice")
            self.assertNotIn("--media-end", [str(arg) for arg in run.call_args.args],
                             "an older upload keeps the last cue")

    def test_the_voice_cli_uses_the_media_end_it_is_given_for_generation_and_timing(self):
        from app.voice import __main__ as voice_cli

        review = review_of((0.0, 1.0, "One."), (27.0, 28.0, "Last."))
        adapted = adapted_for(review, "واحد", "آخر")
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            write_cli_inputs(job, review, adapted)
            write_silence(job / "source.wav", 30.0)
            argv = ["voice", str(job), str(job / "review.json"), "egyptian", str(job / "adapted.json"),
                    "--references", str(job / "refs.json"), "--media-end", "40", "--output", "out.json"]
            from app.dialect.manifest import source_identity
            failed = dict(source_identity(review, "egyptian"), takes=[],
                          failures=[dict(turnId=turn["id"], speakerId=turn["speakerId"], attempts=1,
                                         reason=TOO_LONG_FOR_SLOT) for turn in review["turns"]])
            with patch("sys.argv", argv), \
                    patch.object(voice_cli, "local_models", return_value=(RoomProvider(), None)), \
                    patch.object(voice_cli, "generate_takes", return_value=failed) as generate, \
                    patch.object(voice_cli, "fit_screened_takes", return_value=failed) as timing, \
                    patch("builtins.print"):
                voice_cli.main()
        self.assertEqual(generate.call_args.kwargs["media_end"], 40.0)
        self.assertEqual(timing.call_args.kwargs["media_end"], 40.0)

    def test_unequal_tracks_the_last_take_may_run_to_the_video_end(self):
        # A 30 s audio track, a last cue at 27 s and a 40 s video: the last line has room to 40 s.
        review = review_of((0.0, 1.0, "One."), (27.0, 28.0, "Last."))
        adapted = adapted_for(review, "واحد", "آخر")
        provider = RoomProvider()
        with tempfile.TemporaryDirectory() as folder:
            upload = Path(folder)
            write_silence(upload / "analysis.wav", 30.0)
            pacing.save_media_end(upload, 40.0)
            voice(upload, review, adapted, provider, media_end=pacing.read_media_end(upload))
        self.assertEqual(provider.calls[-1]["end"], 40.0)
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            fit.write_take(job / "a.wav", measure.Audio(np.full(800, 2000, dtype=np.int16), 8000))
            takes = [dict(turnId=turn["id"], audioPath="a.wav", start=turn["start"], end=turn["end"], duration=.1)
                     for turn in review["turns"]]
            lines = list(fit.timed_lines(job, review, takes, None, job, media_end=40.0))
        self.assertEqual(lines[-1].bounds[0], cue_frames(dict(start=27.0, end=40.0)))
        self.assertAlmostEqual(lines[-1].bounds[2], 13.0)


def sys_executable():
    import sys
    return sys.executable


class FakeTorch:
    """A global generator: manual_seed sets it, each draw advances it."""

    def __init__(self):
        from types import SimpleNamespace
        self.state = 1
        self.cuda = SimpleNamespace(is_available=lambda: False)
        self.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    def inference_mode(self):
        from contextlib import nullcontext
        return nullcontext()

    def manual_seed(self, seed):
        self.state = seed

    def get_rng_state(self):
        return self.state

    def set_rng_state(self, state):
        self.state = state

    def draw(self):
        self.state = (self.state * 7919 + 13) % 104729
        return self.state


class FakeOmniModel:
    sampling_rate = RATE

    def __init__(self, torch):
        from types import SimpleNamespace
        self.torch = torch
        self.config = SimpleNamespace(num_audio_codebook=2, audio_mask_id=-1)
        self._decode_and_post_process = lambda tokens, *args, **kwargs: None

    def generate(self, **kwargs):
        value = self.torch.draw()
        self._decode_and_post_process(np.zeros((2, 4), dtype=np.int64))
        return (np.full(200, value / 104729, dtype=np.float32),)


def fake_omnivoice():
    from types import SimpleNamespace
    voice_ = OmniVoice.__new__(OmniVoice)
    voice_.torch = FakeTorch()
    voice_.model = FakeOmniModel(voice_.torch)
    voice_.voices, voice_.prompts = {}, {"ref": "prompt"}
    voice_.numpy = np
    written = []
    voice_.soundfile = SimpleNamespace(write=lambda path, signal, rate, subtype: written.append(signal.copy()))
    return voice_, written


class IsolatedPhraseTests(unittest.TestCase):
    """Review notes: phrase seeding and the splice-aware cut check touch phrased takes only."""

    def test_a_phrase_seed_does_not_change_the_takes_after_it(self):
        plain = dict(turnId="t1", speakerId="a", start=0.0, end=2.0, text="أهلا بيك")
        phrase = dict(plain, turnId="t2", text="إنت", **{pacing.PHRASE_SEED_KEY: 4128})
        runs = []
        for lines in ([plain, plain], [plain, phrase, plain]):
            voice_, written = fake_omnivoice()
            with tempfile.TemporaryDirectory() as folder:
                for index, line in enumerate(lines):
                    voice_.synthesize(line, "ref", "egyptian", 1, Path(folder) / f"{index}.wav")
            runs.append(written)
        self.assertTrue(np.array_equal(runs[0][0], runs[1][0]))
        self.assertTrue(np.array_equal(runs[0][1], runs[1][2]), "the plain take after a phrase is bit-identical")

    def test_every_phrase_of_a_line_draws_from_the_same_seed(self):
        voice_, written = fake_omnivoice()
        phrase = dict(turnId="t", speakerId="a", start=0.0, end=2.0, text="إنت", **{pacing.PHRASE_SEED_KEY: 7})
        with tempfile.TemporaryDirectory() as folder:
            for index in range(2):
                voice_.synthesize(phrase, "ref", "egyptian", 1, Path(folder) / f"{index}.wav")
        self.assertTrue(np.array_equal(written[0], written[1]))

    def joined_take(self, folder):
        rate = 24000
        parts = []
        for index, seconds in enumerate((0.5, 1.2)):
            parts.append(Path(folder) / f"phrase-{index}.wav")
            fit.write_take(parts[-1], measure.Audio(omnivoice_phrase(rate, seconds, 0.4), rate))
        join_phrases(parts, Path(folder) / "joined.wav")
        return Path(folder) / "joined.wav", rate

    def test_an_ordinary_take_with_internal_digital_silence_is_judged_as_before(self):
        with tempfile.TemporaryDirectory() as folder:
            path, rate = self.joined_take(folder)
            with wave.open(str(path), "rb") as stream:
                samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        with patch.object(take_selection, "last_phrase_start", side_effect=AssertionError("phrased only")):
            self.assertTrue(take_selection.has_cut_ending(samples, rate, has_fade=True))
        self.assertFalse(take_selection.has_cut_ending(samples, rate, has_fade=True, phrased=True))

    def test_screening_uses_the_splice_aware_check_only_for_a_phrased_request(self):
        from app.voice.generate import CUT_ENDING, screen_take

        with tempfile.TemporaryDirectory() as folder:
            path, _ = self.joined_take(folder)
            line = dict(turnId="t", speakerId="a", start=0.0, end=4.0, text="إنت قصدي")
            results = {}
            for name, request in (("plain", line), ("phrased", dict(line, **{pacing.PHRASES_KEY: ["إنت", "قصدي"]}))):
                *_, issues = screen_take(path, request, StopReason.FIXED_LENGTH_COMPLETE, lambda _: "إنت قصدي",
                                         cue_frames(line), None, checks_cut_ending=True, has_fade=True)
                results[name] = CUT_ENDING in issues
        self.assertEqual(results, {"plain": True, "phrased": False})


if __name__ == "__main__":
    unittest.main()


WAIT_TIGHT_FIT = 2.84  # Sol's re-check: both phrases and the pause need 2.817 s, so they fit
WAIT_DROPPED_COMMA = "استنى تعالى"  # a shorter wording within the letter limit that loses the pause mark


class PauseReserveTests(unittest.TestCase):
    """Review 3, R2: a pause is kept whenever both phrases fit, and a shorter wording may not lose it."""

    def test_each_phrase_is_given_its_least_room_before_the_spare_time_is_shared(self):
        phrases = pacing.pause_phrases(WAIT["turns"][0]["text"], WAIT_ARABIC)
        rooms = pacing.phrase_rooms(phrases, WAIT_TIGHT_FIT)
        self.assertIsNotNone(rooms, "2.817 s are needed and 2.84 s are there")
        for phrase, room in zip(phrases, rooms):
            self.assertGreaterEqual(pacing.speech_room(room), pacing.squeeze_floor(phrase) - 1e-9)
        self.assertAlmostEqual(sum(rooms) + pacing.HESITATION_PAUSE_SECONDS, WAIT_TIGHT_FIT)
        self.assertGreater(rooms[1] / rooms[0], 1, "the longer phrase still gets the larger share")
        self.assertTrue(pacing.fits_line("Wait — come here.", WAIT_ARABIC, WAIT_TIGHT_FIT))
        self.assertFalse(pacing.fits_line("Wait — come here.", WAIT_ARABIC, 2.80), "below 2.817 s it cannot")

    def test_a_retained_wording_that_fits_with_its_pause_is_not_shortened_and_keeps_the_pause(self):
        seen, logged = [], []
        review = review_of((0.0, 1.0, "Wait — come here."), (WAIT_TIGHT_FIT, WAIT_TIGHT_FIT + 1, "Fine."))
        translate = obedient({"t1": WAIT_ARABIC, "t2": FINE}, {}, seen)
        result = adapt_with_fallback(review, "egyptian", [("jais", translate)], log=logged.append)
        self.assertEqual(len(seen), 1, "no shorter-wording request")
        self.assertNotIn("oldWording", result["lines"][0])
        provider = RoomProvider()
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), review, result, Phrased(provider))
        self.assertEqual([call["text"] for call in provider.calls if call["turnId"] == "t1"], ["استنى", "تعالى هنا"])
        take = {take["turnId"]: take for take in manifest["takes"]}["t1"]
        self.assertNotIn(generate.PAUSE_DROPPED, take["checks"])

    def test_a_shorter_wording_must_keep_its_split_and_fit_it(self):
        english = "Wait — come here."
        self.assertFalse(adaptation.keeps_pauses(english, WAIT_ARABIC, WAIT_DROPPED_COMMA, 2.6), "the pause mark is gone")
        self.assertFalse(adaptation.keeps_pauses(english, WAIT_ARABIC, WAIT_ARABIC + " بسرعة", 2.6), "split kept, not fitting")
        self.assertTrue(adaptation.keeps_pauses(english, WAIT_ARABIC, "استنى، تعالى", 2.6))
        self.assertTrue(adaptation.keeps_pauses("Come here.", WAIT_ARABIC, WAIT_DROPPED_COMMA, 2.6), "no hesitation, no split")

    def test_a_shorter_wording_that_drops_the_pause_is_refused_and_the_drop_is_surfaced(self):
        seen, logged = [], []
        review = review_of((0.0, 1.0, "Wait — come here."), (2.6, 3.6, "Fine."))
        translate = obedient({"t1": WAIT_ARABIC, "t2": FINE}, {"t1": (WAIT_DROPPED_COMMA,)}, seen)
        result = adapt_with_fallback(review, "egyptian", [("jais", translate)], log=logged.append)
        self.assertEqual(len(seen), 2)
        self.assertLessEqual(letters(WAIT_DROPPED_COMMA), seen[1]["t1"]["maxArabicLetters"], "within the limit")
        line = result["lines"][0]
        self.assertEqual(line["text"], WAIT_ARABIC)
        self.assertNotIn("oldWording", line)
        self.assertTrue(any("t1" in message and "pause" in message for message in logged))
        provider = RoomProvider()
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), review, result, Phrased(provider))
        self.assertEqual([call["text"] for call in provider.calls if call["turnId"] == "t1"], [WAIT_ARABIC])
        take = {take["turnId"]: take for take in manifest["takes"]}["t1"]
        self.assertIn(generate.PAUSE_DROPPED, take["checks"], "the lost pause reaches the review, not only the log")

    def test_a_phrased_take_retried_whole_is_marked_as_having_dropped_its_pause(self):
        adapted = adapted_for(HESITANT_LINE, HESITANT_ARABIC, "أيوه")
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice_hearing(Path(folder), HESITANT_LINE, adapted, Phrased(ToneProvider(0.6)),
                                     lambda name, text: "إنت" if name == "1-1.wav" else text)
        takes = {take["turnId"]: take for take in manifest["takes"]}
        self.assertIn(generate.PAUSE_DROPPED, takes["t1"]["checks"])
        self.assertNotIn(generate.PAUSE_DROPPED, takes["t2"]["checks"], "a line that never hesitated lost nothing")

    def test_the_review_lists_a_dropped_pause_beside_any_screening_note(self):
        from app.dub_jobs import review_notes

        takes = [dict(turnId="t1", checks=["decoded_pcm", generate.PAUSE_DROPPED]),
                 dict(turnId="t2", checks=["decoded_pcm", "best_effort", "missing_words", generate.PAUSE_DROPPED]),
                 dict(turnId="t3", checks=["decoded_pcm"])]
        self.assertEqual(review_notes(takes), [{"turnId": "t1", "reason": generate.PAUSE_DROPPED},
                                               {"turnId": "t2", "reason": "missing_words"},
                                               {"turnId": "t2", "reason": generate.PAUSE_DROPPED}])


# Pepper and Carrot on the owner's Mac (2026-12-24): two very short overlapped lines were cut to stubs.
OVERLAPPED = review_of((0.0, 0.38, "Got any?"), (0.30, 1.6, "Yes, a few."), (2.0, 3.9, "How many do you want?"),
                       (3.86, 4.66, "I want eight."), (4.50, 6.0, "Okay."))
OVERLAPPED_ARABIC = {"t1": "عندك", "t2": "أيوه، شوية", "t3": "عايزة كام؟", "t4": "عايزة تمانية", "t5": "ماشي"}


LISTEN = review_of((0.0, 1.2, "Listen."), (1.4, 3.0, "Fine."))
LISTEN_ARABIC = "اسمعني كويس"  # "listen to me well": too long for 1.20 s; "اسمع" alone is a whole word


class MeaningfulShorterTests(unittest.TestCase):
    """Mac finding: a shorter wording is never a stub or a cut word; with no room for one the line stays."""

    def test_no_shorter_wording_is_asked_for_when_the_room_is_below_the_minimum(self):
        seen, logged = [], []
        translate = model(OVERLAPPED_ARABIC, {"t1": "ع", "t4": "عا"}, seen=seen)
        result = adapt_with_fallback(OVERLAPPED, "egyptian", [("jais", translate)], log=logged.append)
        self.assertEqual(len(seen), 1, "neither stub was asked for")
        lines = {line["turnId"]: line for line in result["lines"]}
        for turn in ("t1", "t4"):
            with self.subTest(turn=turn):
                self.assertEqual(lines[turn]["text"], OVERLAPPED_ARABIC[turn])
                self.assertNotIn("oldWording", lines[turn])
                self.assertTrue(any(turn in message and "keeps its wording" in message for message in logged))
        self.assertIsNone(letter_limit("عندك", 0.38, character_budget(OVERLAPPED["turns"][0])))
        self.assertIsNone(letter_limit("عايزة تمانية", 0.8, character_budget(OVERLAPPED["turns"][3])))

    def test_the_kept_wording_is_handled_like_any_other_over_long_line(self):
        adapted = adapted_for(OVERLAPPED, *OVERLAPPED_ARABIC.values())
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), OVERLAPPED, adapted, DurationProvider(),
                             windows={"a": (2.0, 3.0), "b": (0.5, 1.5)})  # clear of the overlaps
        failures = {failure["turnId"]: failure for failure in manifest["failures"]}
        self.assertEqual(sorted(failures), ["t1", "t4"], "the original audio stays, reported unresolved")
        for failure in failures.values():
            self.assertIn(TOO_LONG_FOR_SLOT, failure["reason"])
        self.assertTrue(all(fit.failure_row(failure, None)["unresolved"] for failure in failures.values()))

    def test_a_shorter_reply_that_is_a_stub_or_cuts_a_word_is_refused(self):
        limit = letter_limit(TOO_LONG, 1.2, character_budget(SHORT_ROOM["turns"][0]))
        self.assertGreaterEqual(limit, adaptation.MIN_SHORTER_LETTERS)
        asked = []
        verdicts = {"اسم": True, "اسمع نف": False, "اسمع": True}  # "نف" is the start of "نفسك"
        for stub in ("اسم", "اسمع نف"):
            with self.subTest(stub=stub), judged(verdicts, asked):
                self.assertLessEqual(letters(stub), limit, "within what was asked")
                result = adapt_with_fallback(SHORT_ROOM, "egyptian",
                                             [("jais", model({"t1": TOO_LONG, "t2": FINE}, {"t1": stub}))])
                self.assertEqual(result["lines"][0]["text"], TOO_LONG)
                self.assertNotIn("oldWording", result["lines"][0])
        self.assertEqual(asked_arabic(asked), ["اسمع نف"], "the stub under the minimum is never put to the model")
        with judged(verdicts):
            result = adapt_with_fallback(SHORT_ROOM, "egyptian",
                                         [("jais", model({"t1": TOO_LONG, "t2": FINE}, {"t1": "اسمع"}))])
        self.assertEqual(result["lines"][0]["text"], "اسمع", "a complete phrase at the minimum is a shorter line")

    def test_the_shorter_wording_prompt_asks_for_whole_words(self):
        from app.dialect import local

        context = [{"id": "t1", "text": "I want eight.", "maxArabicLetters": 6, "tooLongArabic": "عايزة تمانية"}]
        self.assertIn("whole words", local.shorter_wording(context))

    def test_a_shorter_complete_word_is_accepted_and_voiced_in_arabic(self):
        """Sol review 4 probe: "اسمعني كويس" in a 1.20 s cue; the retry "اسمع" is a whole word and fits."""
        limit = letter_limit(LISTEN_ARABIC, 1.2, character_budget(LISTEN["turns"][0]))
        self.assertGreaterEqual(limit, letters("اسمع"))
        asked = []
        with judged({"اسمع": True}, asked):
            result = adapt_with_fallback(LISTEN, "egyptian",
                                         [("jais", model({"t1": LISTEN_ARABIC, "t2": FINE}, {"t1": "اسمع"}))])
        self.assertEqual(asked_arabic(asked), ["اسمع"])
        line = result["lines"][0]
        self.assertEqual((line["text"], line["oldWording"]), ("اسمع", LISTEN_ARABIC))
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), LISTEN, result, DurationProvider())
        self.assertEqual(manifest["failures"], [], "no cue falls back to the English voice")
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1", "t2"])


# Sol review 5: a new short word is not a fragment ("مش"), and a long cut word is not a whole one ("تما").
NOT_NOW = review_of((0.0, 1.5, "Not now."), (1.5, 3.0, "Fine."))
NOT_NOW_ARABIC = "الوقت دلوقتي غير مناسب"
NOT_NOW_SHORTER = "مش دلوقتي"  # "مش" is new, two letters, and a complete Egyptian negator
EIGHT = review_of((0.0, 1.5, "I want eight."), (1.5, 3.0, "Fine."))
EIGHT_ARABIC = "أنا عايزة تمانية"
EIGHT_CUT = "عايزة تما"  # "تما" is "تمانية" cut short: long enough to pass any letter count


class CompletePhraseTests(unittest.TestCase):
    """Review 5: code keeps the letter minimum; the local model only says whether the shorter Arabic is complete."""

    def shorten(self, review, first, shorter, verdicts, **answer):
        asked, logged = [], []
        with judged(verdicts, asked, **answer):
            translate = model({"t1": first, "t2": FINE}, {"t1": shorter})
            result = adapt_with_fallback(review, "egyptian", [("jais", translate)], log=logged.append)
        validate_manifest(result, review, "egyptian")
        return result["lines"][0], asked, logged, result

    def test_a_complete_shorter_wording_with_a_new_short_word_is_accepted_and_voiced_in_arabic(self):
        limit = letter_limit(NOT_NOW_ARABIC, 1.5, character_budget(NOT_NOW["turns"][0]))
        self.assertLessEqual(letters(NOT_NOW_SHORTER), limit)
        line, asked, _, result = self.shorten(NOT_NOW, NOT_NOW_ARABIC, NOT_NOW_SHORTER, {NOT_NOW_SHORTER: True})
        self.assertEqual((line["text"], line["oldWording"]), (NOT_NOW_SHORTER, NOT_NOW_ARABIC))
        self.assertEqual(asked_arabic(asked), [NOT_NOW_SHORTER])
        self.assertEqual(json.loads(asked[0][1]["messages"][-1]["content"])["english"], "Not now.")
        with tempfile.TemporaryDirectory() as folder:
            manifest = voice(Path(folder), NOT_NOW, result, DurationProvider())
        self.assertEqual(manifest["failures"], [], "no cue falls back to the English voice")
        self.assertEqual([take["turnId"] for take in manifest["takes"]], ["t1", "t2"])

    def test_a_cut_word_the_model_judges_incomplete_is_refused_and_the_wording_kept(self):
        limit = letter_limit(EIGHT_ARABIC, 1.5, character_budget(EIGHT["turns"][0]))
        self.assertLessEqual(letters(EIGHT_CUT), limit, "the letter count alone would let it through")
        self.assertGreaterEqual(letters(EIGHT_CUT), adaptation.MIN_SHORTER_LETTERS)
        line, asked, logged, _ = self.shorten(EIGHT, EIGHT_ARABIC, EIGHT_CUT, {EIGHT_CUT: False})
        self.assertEqual(line["text"], EIGHT_ARABIC)
        self.assertNotIn("oldWording", line)
        self.assertEqual(asked_arabic(asked), [EIGHT_CUT])
        self.assertTrue(any("t1" in message and "not a complete" in message for message in logged))

    def test_a_stub_under_the_minimum_is_refused_even_when_the_model_would_accept_it(self):
        line, asked, _, _ = self.shorten(SHORT_ROOM, TOO_LONG, "ع", {"ع": True})
        self.assertEqual(line["text"], TOO_LONG)
        self.assertNotIn("oldWording", line)
        self.assertEqual(asked, [], "code refuses it before the model is asked")

    def test_when_the_model_cannot_judge_the_original_wording_is_kept(self):
        verdicts = {NOT_NOW_SHORTER: True}
        failures = {"unreachable": ValueError("Local Ollama could not answer."),
                    "cut short": judging_model(verdicts, done_reason="length"),
                    "unfinished": judging_model(verdicts, done_reason="load"),
                    "not json": judging_model(verdicts, message={"content": "yes"}),
                    "not a boolean": judging_model(verdicts, message={"content": json.dumps({"complete": "true"})}),
                    "no verdict": judging_model(verdicts, message={"content": "{}"})}
        for case, failure in failures.items():
            with self.subTest(case=case):
                logged = []
                with patch.object(completeness, "request_ollama", side_effect=failure):
                    result = adapt_with_fallback(
                        NOT_NOW, "egyptian",
                        [("jais", model({"t1": NOT_NOW_ARABIC, "t2": FINE}, {"t1": NOT_NOW_SHORTER}))],
                        log=logged.append)
                line = result["lines"][0]
                self.assertEqual(line["text"], NOT_NOW_ARABIC, "no stub and no English: the first wording stays")
                self.assertNotIn("oldWording", line)
                self.assertTrue(any("t1" in message and "could not be checked" in message for message in logged))

    def test_the_check_asks_the_local_model_for_a_deterministic_boolean_verdict(self):
        asked = []
        with judged({"اسمع": True}, asked):
            self.assertTrue(completeness.is_complete_phrase("Listen.", "اسمع"))
        endpoint, payload = asked[0]
        self.assertEqual(endpoint, "chat")
        self.assertEqual(payload["model"], completeness.QWEN35_MODEL)
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertIs(payload["think"], False)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["format"], {"type": "object", "required": ["complete"], "additionalProperties": False,
                                             "properties": {"complete": {"type": "boolean"}}})
        with judged({"اسمع": False}):
            self.assertFalse(completeness.is_complete_phrase("Listen.", "اسمع"))
        with judged({"اسمع": True}, done_reason="length"), self.assertRaises(ValueError):
            completeness.is_complete_phrase("Listen.", "اسمع")
