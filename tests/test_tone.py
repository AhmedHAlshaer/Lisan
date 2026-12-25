"""Tone match (#163): each Arabic take is shaped toward the original actor's line under its cue."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from app import dub_jobs
from app.export import actor, render, tone
from app.voice import heard
from app.voice.generate import TakeError

RATE = render.RATE
# Syllable-like bursts: 0.15 s of sound, then 0.15 s of silence.
BURST_SECONDS = 0.3
# Above this the dull fixture has almost no energy and the bright one has most of it.
HIGH_HZ = 4_000
# A speaking pitch between typical male and female voices.
VOICE_HZ = 140
# Fixture pitch moves this much either way, twice a second, as intonation does.
PITCH_SWING, PITCH_RATE_HZ = 0.05, 2
# Syllable rate of the tightly cut fixture, whose level swells and dips but never falls silent.
SWELL_HZ = 4
# Silence some cue windows carry around a line.
PADDING_SECONDS = 0.25
# Electrical hum as the separator can leave it: nine harmonics of the mains or its double, 1/k in amplitude.
HUM_HARMONICS, HUM_AMPLITUDE = 9, 0.04
# The reviewer's alarm: pitch sweeping 220 Hz +/- 45 Hz at 1.4 Hz (14 semitones a second), nine harmonics.
ALARM_HZ, ALARM_SWING_HZ, ALARM_RATE_HZ = 220, 45, 1.4
# No reason to doubt the line is the actor speaking, for tests about the other skip reasons.
CONFIRMED = None
# A speaker-check score well clear of the same-speaker threshold.
SAME_VOICE = 1.0
# Size of the fake speaker embeddings, as ECAPA's.
EMBEDDING_SIZE = 192
# The fake encoder and fake ASR recognise a known recording this closely correlated with what they hear.
RECOGNISED_CORRELATION = 0.9
# Words of a line the ASR heard in full, for unit tests about the speaker check.
HEARD_IN_FULL = {"words": 4, "heard": 4}


def stereo(wave, amplitude):
    return np.repeat((wave * amplitude / np.sqrt(np.mean(wave ** 2)))[:, None], 2, axis=1).astype("float32")


def shaped_noise(count, rng, *, bright=True, color=0):
    """Noise with a bright (flat) or dull (low-passed at 800 Hz) spectrum, tilted down `color` x 3 dB/octave."""
    freqs = np.fft.rfftfreq(count, 1 / RATE)
    shape = (np.ones_like(freqs) if bright else 1 / (1 + (freqs / 800) ** 2)) / np.maximum(freqs, 20) ** (color / 2)
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(count)) * shape, count)


def bursts(count):
    t = np.arange(count) / RATE
    return np.maximum(0, np.sin(2 * np.pi * t / BURST_SECONDS)) ** 2


def speech_like(seconds, *, bright, seed=0, amplitude=0.1):
    """Stereo noise bursts with a bright or dull spectrum: enough for the curve arithmetic, which ignores voicing."""
    count = round(seconds * RATE)
    return stereo(shaped_noise(count, np.random.default_rng(seed), bright=bright) * bursts(count), amplitude)


def harmonics(seconds, *, bright=True, seed=0, f0=VOICE_HZ):
    """A voiced sound: harmonics up to 12 kHz of a pitch moving PITCH_SWING either way.

    Bright harmonics fall 6 dB per octave, as a voice's do; dull ones are also low-passed at 800 Hz.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(f0 * (1 + PITCH_SWING * np.sin(2 * np.pi * PITCH_RATE_HZ * t + seed))) / RATE
    wave = np.zeros_like(t)
    for k in range(1, int(tone.BAND_HIGH_HZ / (f0 * (1 + PITCH_SWING)))):
        gain = (1.0 if bright else 1 / (1 + (k * f0 / 800) ** 2)) / k
        wave += gain * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    return wave


def voice(seconds, *, bright, seed=0, amplitude=0.1):
    """Stereo voiced syllables: bursts of harmonics, as in speech_like, with silence between them."""
    wave = harmonics(seconds, bright=bright, seed=seed)
    return stereo(wave * bursts(len(wave)), amplitude)


def tight_voice(seconds=1.0, *, f0=VOICE_HZ, swell=True):
    """A tightly cut voiced line: its level swells and dips with each syllable (about 9 dB) but has no pause."""
    wave = harmonics(seconds, f0=f0)
    t = np.arange(len(wave)) / RATE
    return stereo(wave * (0.6 + 0.4 * np.sin(2 * np.pi * SWELL_HZ * t)) if swell else wave, 0.1)


def with_noise(line, noise_db, *, seed=7):
    """`line` plus steady pink noise `noise_db` below its RMS, everywhere including its pauses."""
    noise = stereo(shaped_noise(len(line), np.random.default_rng(seed), color=1), 1)
    return line + noise * float(np.sqrt(np.mean(line ** 2))) * 10 ** (-noise_db / 20)


def hum(f0, seconds=1.0):
    """Steady electrical hum on `f0`, then as long again of silence: what is left when the actor is lost."""
    t = np.arange(round(seconds * RATE)) / RATE
    wave = sum(HUM_AMPLITUDE / k * np.sin(2 * np.pi * f0 * k * t) for k in range(1, HUM_HARMONICS + 1))
    return np.repeat(np.concatenate([wave, np.zeros_like(wave)])[:, None], 2, axis=1).astype("float32")


def alarm(seconds=1.0):
    """A sweeping alarm, then as long again of silence: tonal residue whose pitch moves faster than a voice's."""
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(ALARM_HZ + ALARM_SWING_HZ * np.sin(2 * np.pi * ALARM_RATE_HZ * t)) / RATE
    wave = sum(HUM_AMPLITUDE / k * np.sin(k * phase) for k in range(1, HUM_HARMONICS + 1))
    return np.repeat(np.concatenate([wave, np.zeros_like(wave)])[:, None], 2, axis=1).astype("float32")


class FakeEncoder:
    """Stands in for the ECAPA speaker model: a known actor's recording embeds as that actor's voice.

    Anything else (an alarm, hum, another voice) embeds as a voice of its own, unrelated to every actor's,
    and, like a real model, the same input always embeds the same way: a repeated effect matches itself.
    """

    def __init__(self):
        self.rng = np.random.default_rng(11)
        self.voices = []
        self.calls = []

    def actor(self, *recordings, vector=None):
        """Register recordings of one actor (a new one, or the one with `vector`); return their voice vector."""
        vector = self.rng.standard_normal(EMBEDDING_SIZE) if vector is None else vector
        self.voices.extend((actor.resample(recording, RATE), vector) for recording in recordings)
        return vector

    def __call__(self, samples):
        self.calls.append(samples)
        self.assert_encoder_input(samples)
        for recording, vector in self.voices:
            if correlation(samples, recording) >= RECOGNISED_CORRELATION:
                return vector.astype("float32")
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(EMBEDDING_SIZE).astype("float32")

    @staticmethod
    def assert_encoder_input(samples):
        assert samples.ndim == 1 and samples.dtype == np.float32, "ECAPA takes mono float32 samples"


def correlation(heard, recording):
    """Peak normalised cross-correlation of two mono signals at any lag."""
    size = len(heard) + len(recording)
    lags = np.fft.irfft(np.fft.rfft(heard, size) * np.conj(np.fft.rfft(recording, size)), size)
    scale = np.linalg.norm(heard) * np.linalg.norm(recording)
    return float(np.max(np.abs(lags)) / scale) if scale > 0 else 0.0


def mono_pcm16(samples):
    return np.round(np.clip(samples.mean(axis=1), -1, 1) * 32767).astype("<i2")


def write_wav(path, samples, rate=RATE):
    """Write stereo float `samples` as the mono PCM16 WAV a dialogue stem is."""
    import wave

    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(mono_pcm16(samples).tobytes())


class FakeASR:
    """Stands in for the voice stage's speech recognizer: it hears a known recording's words, and nothing in
    anything else (an alarm, hum or noise), as a recognizer hears no words in an effect."""

    def __init__(self):
        self.lines = []
        self.calls = []

    def speaker(self, recording, text):
        self.lines.append((mono_pcm16(recording) / 32768, text))

    def __call__(self, path):
        import wave

        with wave.open(str(path), "rb") as stream:
            samples = np.frombuffer(stream.readframes(stream.getnframes()), "<i2") / 32768
        self.calls.append(len(samples))
        return next((text for recording, text in self.lines
                     if correlation(samples, recording) >= RECOGNISED_CORRELATION), "")


def padded(line, where):
    silence = np.zeros((round(PADDING_SECONDS * RATE), 2), dtype=line.dtype)
    return {"none": line, "after": np.concatenate([line, silence]),
            "both": np.concatenate([silence, line, silence])}[where]


def high_share_db(samples):
    """Energy above HIGH_HZ relative to the whole signal, in dB."""
    power = np.abs(np.fft.rfft(samples.mean(axis=1))) ** 2
    freqs = np.fft.rfftfreq(len(samples), 1 / RATE)
    return 10 * np.log10(power[freqs >= HIGH_HZ].sum() / power.sum())


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class ToneCurveTests(unittest.TestCase):
    def test_the_curve_is_flat_when_the_spectra_already_match(self):
        line = speech_like(2.0, bright=False)
        # A level difference alone is not a tone difference; loudness is anchored separately.
        np.testing.assert_allclose(tone.tone_curve(line * 0.3, line, RATE), 0, atol=1e-6)
        # Different content with the same spectrum only differs by measurement spread (about 1.5 dB).
        other_take = speech_like(2.0, bright=False, seed=1)
        self.assertLess(float(np.max(np.abs(tone.tone_curve(other_take, line, RATE)))), 2)

    def test_the_curve_never_goes_beyond_the_per_band_cap(self):
        curve = tone.tone_curve(speech_like(2.0, bright=False), speech_like(2.0, bright=True, seed=1), RATE)
        self.assertEqual(len(curve), len(tone.BAND_CENTERS))
        self.assertLessEqual(float(np.max(np.abs(curve))), tone.MAX_TONE_DB + 1e-9)
        self.assertAlmostEqual(float(np.max(curve)), tone.MAX_TONE_DB, places=6,
                               msg="a dull take against a bright line reaches the cap in the top bands")
        self.assertEqual(tone.TONE_STRENGTH, 1.0, "the owner chose full strength")
        with patch.object(tone, "TONE_STRENGTH", 0.5):
            half = tone.tone_curve(speech_like(2.0, bright=False), speech_like(2.0, bright=True, seed=1), RATE)
        np.testing.assert_allclose(half, curve / 2, atol=1e-9)

    def test_bands_are_third_octaves_from_about_100_hz_to_12_khz(self):
        centers = np.array(tone.BAND_CENTERS)
        self.assertAlmostEqual(float(centers[0]), 100, delta=1)
        self.assertTrue(10_000 <= centers[-1] <= 12_000)
        np.testing.assert_allclose(centers[1:] / centers[:-1], 2 ** (1 / 3))


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class MatchToneTests(unittest.TestCase):
    def test_a_dull_take_matched_toward_a_bright_line_gains_high_band_energy(self):
        take = speech_like(1.5, bright=False)
        matched, reason = tone.match_tone(take, voice(2.0, bright=True, seed=1), RATE, CONFIRMED)
        self.assertIsNone(reason)
        self.assertGreater(high_share_db(matched) - high_share_db(take), 6)

    def test_length_sample_count_and_timing_are_unchanged(self):
        line = voice(2.0, bright=True, seed=1)
        for count in (RATE + 1, 30_011):  # odd lengths, one shorter than a second
            with self.subTest(count=count):
                take = speech_like(count / RATE, bright=False)
                matched, reason = tone.match_tone(take, line, RATE, CONFIRMED)
                self.assertIsNone(reason)
                self.assertEqual(matched.shape, take.shape)
                self.assertEqual(matched.dtype, take.dtype)
                # Zero-phase EQ: the take lines up with itself at lag 0, so its timing in the cue holds.
                before, after = take.mean(axis=1), matched.mean(axis=1)
                size = 2 * count
                correlation = np.fft.irfft(np.fft.rfft(after, size) * np.conj(np.fft.rfft(before, size)), size)
                self.assertEqual(int(np.argmax(correlation)), 0)

    def test_skips_a_line_with_too_little_active_speech(self):
        take = speech_like(1.5, bright=False)
        short = voice(0.6, bright=True)  # two bursts, about 0.27 s of speech
        for line in (short, np.zeros((RATE, 2), dtype="float32")):
            same, reason = tone.match_tone(take, line, RATE, CONFIRMED)
            self.assertIs(same, take)
            self.assertIn("too little speech", reason)

    def test_skips_a_silent_take(self):
        silent = np.zeros((RATE, 2), dtype="float32")
        same, reason = tone.match_tone(silent, voice(2.0, bright=True), RATE, CONFIRMED)
        self.assertIs(same, silent)
        self.assertIn("silent", reason)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class NoiseCheckTests(unittest.TestCase):
    """Noise is judged from real pauses, and only voiced speech counts as a line to measure (#166 R1)."""

    def setUp(self):
        self.take = speech_like(1.5, bright=False)

    def test_clean_voiced_speech_is_measured_whether_tightly_cut_or_padded_with_silence(self):
        # No pause is no evidence of noise, and silence around a line is not a noisy pause.
        lines = {f"tight {f0} Hz": tight_voice(f0=f0) for f0 in (100, 150, 230)}
        lines["steady vowel"] = tight_voice(swell=False)
        lines["syllables with silent gaps"] = voice(1.5, bright=True)
        for name, line in lines.items():
            for where in ("none", "after", "both"):
                with self.subTest(line=name, padding=where):
                    self.assertIsNone(tone.skip_reason(self.take, padded(line, where), RATE))

    def test_noise_or_an_effect_alone_is_not_voiced_speech_even_with_silence_around_it(self):
        count = round(1.5 * RATE)
        t = np.arange(count) / RATE
        rng = np.random.default_rng(3)
        # Rumble below 150 Hz falling 24 dB per octave: a steep band edge must not pass for a harmonic valley.
        steep = 1 / np.sqrt(1 + (np.fft.rfftfreq(count, 1 / RATE) / 150) ** 8)
        rumble = np.fft.irfft(np.fft.rfft(rng.standard_normal(count)) * steep, count)
        sounds = {"white": shaped_noise(count, rng), "pink": shaped_noise(count, rng, color=1),
                  "brown": shaped_noise(count, rng, color=2), "low rumble": rumble,
                  "dull": shaped_noise(count, rng, bright=False)}
        envelopes = {"steady": np.ones(count), "decaying": np.exp(-6 * t), "in bursts": bursts(count)}
        for sound, wave in sounds.items():
            for shape, envelope in envelopes.items():
                for where in ("none", "after", "both"):
                    with self.subTest(sound=sound, envelope=shape, padding=where):
                        line = padded(stereo(wave * envelope, 0.1), where)
                        same, reason = tone.match_tone(self.take, line, RATE, CONFIRMED)
                        self.assertIs(same, self.take)
                        self.assertIn("no voiced speech", reason)

    def test_pauses_carrying_noise_close_to_the_speech_are_too_noisy(self):
        # Words of 0.5 s with 0.4 s pauses, the way residue under a separated line shows between words.
        word, pause = round(0.5 * RATE), round(0.4 * RATE)
        speech = tight_voice(2.3)
        speech[(np.arange(len(speech)) % (word + pause)) >= word] = 0
        for where in ("none", "both"):
            with self.subTest(padding=where):
                _, reason = tone.match_tone(self.take, padded(with_noise(speech, 10), where), RATE, CONFIRMED)
                self.assertIn("too noisy", reason)
                _, reason = tone.match_tone(self.take, padded(with_noise(speech, 30), where), RATE, CONFIRMED)
                self.assertIsNone(reason, "residue 30 dB down is still measurable")

    def test_the_noise_check_needs_a_pause_to_hear_the_noise_in(self):
        # The same 10 dB residue under a tightly cut line leaves no pause to measure it in;
        # the voice still shows between its harmonics, so the line is matched.
        _, reason = tone.match_tone(self.take, with_noise(tight_voice(), 10), RATE, CONFIRMED)
        self.assertIsNone(reason)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class ActorEvidenceTests(unittest.TestCase):
    """Tone match needs evidence that the line under the cue is its own actor speaking (#166 R1, third round)."""

    def setUp(self):
        self.encode = FakeEncoder()
        self.lines = {"a1": voice(2.0, bright=True, seed=1), "a2": voice(2.0, bright=True, seed=2),
                      "b1": voice(2.0, bright=False, seed=3), "a3": alarm()}
        self.turns = [{"id": key, "speakerId": "s" + key[0], "start": 2.5 * index, "end": 2.5 * index + 2}
                      for index, key in enumerate(self.lines)]
        self.heard = {key: HEARD_IN_FULL for key in self.lines}

    def scores(self, turns=None, encode=None):
        return actor.actor_scores(turns or self.turns, lambda turn: self.lines[turn["id"]], encode or self.encode,
                                  RATE, self.heard)

    def test_a_line_in_its_actors_voice_is_confirmed_against_their_other_lines(self):
        self.encode.actor(self.lines["a1"], self.lines["a2"])
        self.encode.actor(self.lines["b1"])
        scores = self.scores()
        for turn in ("a1", "a2"):
            self.assertGreaterEqual(scores[turn], actor.SAME_SPEAKER_MIN_SCORE)
            self.assertIsNone(actor.missing_evidence(HEARD_IN_FULL, scores[turn]))
        # The alarm under a3 is not the voice of a1 and a2.
        self.assertLess(scores["a3"], actor.SAME_SPEAKER_MIN_SCORE)
        self.assertIn("does not sound like", actor.unconfirmed_reason(scores["a3"]))

    def test_a_line_is_never_its_own_reference(self):
        # b1 is its speaker's only line: nothing else says what their voice is.
        self.encode.actor(self.lines["b1"])
        self.assertIsNone(self.scores()["b1"])
        self.assertIn("could not be confirmed", actor.unconfirmed_reason(None))

    def test_another_actors_voice_under_the_cue_is_not_confirmed(self):
        # The separator kept someone else under a2: a voice, but not this actor's.
        self.encode.actor(self.lines["a1"])
        self.encode.actor(self.lines["a2"])
        self.assertLess(self.scores()["a2"], actor.SAME_SPEAKER_MIN_SCORE)

    def test_only_lines_long_enough_to_hold_a_voice_are_references(self):
        self.encode.actor(self.lines["a1"], self.lines["a2"])
        short = [dict(turn, end=turn["start"] + 1.0) if turn["id"] in ("a2", "a3") else turn for turn in self.turns]
        self.assertIsNone(self.scores(short)["a1"], "a 1 s line is too short to stand for the voice")

    def test_without_a_speaker_model_there_is_no_evidence(self):
        self.assertEqual(actor.actor_scores(self.turns, lambda turn: self.lines[turn["id"]], None, RATE,
                                            self.heard), {})

    def test_a_failing_speaker_model_gives_no_evidence_instead_of_failing_the_export(self):
        def broken(samples):
            raise RuntimeError("model crashed")

        with self.assertLogs("app.export.actor", "WARNING") as logs:
            scores = self.scores(encode=broken)
        self.assertEqual(scores, {})
        self.assertIn("model crashed", logs.output[0])

    def test_the_encoder_hears_mono_16_khz(self):
        self.scores()
        self.assertEqual(len(self.encode.calls[0]), round(2.0 * actor.ENCODER_RATE))
        tone_1k = stereo(np.sin(2 * np.pi * 1000 * np.arange(RATE) / RATE), 0.1)
        resampled = actor.resample(tone_1k, RATE)
        spectrum = np.abs(np.fft.rfft(resampled))
        self.assertAlmostEqual(float(np.fft.rfftfreq(len(resampled), 1 / actor.ENCODER_RATE)[np.argmax(spectrum)]),
                               1000, delta=1)

    def test_the_speaker_model_loads_from_the_analysis_cache_or_not_at_all(self):
        self.assertIsNone(actor.load_encoder(None))
        with patch.object(actor, "load_ecapa", return_value="encoder") as load:
            self.assertEqual(actor.load_encoder(Path("cache")), "encoder")
        load.assert_called_once_with(Path("cache"))
        with patch.object(actor, "load_ecapa", side_effect=ImportError("No module named 'speechbrain'")), \
                self.assertLogs("app.export.actor", "WARNING") as logs:
            self.assertIsNone(actor.load_encoder(Path("cache")))
        self.assertIn("speechbrain", logs.output[0])

    def test_match_tone_leaves_the_take_alone_without_the_actors_voice(self):
        take = speech_like(1.5, bright=False)
        line = voice(2.0, bright=True, seed=1)
        for evidence, score in ((None, SAME_VOICE), (HEARD_IN_FULL, None),
                                (HEARD_IN_FULL, actor.SAME_SPEAKER_MIN_SCORE - 0.01)):
            with self.subTest(evidence=evidence, score=score):
                same, reason = tone.match_tone(take, line, RATE, actor.missing_evidence(evidence, score))
                self.assertIs(same, take)
                self.assertEqual(reason, actor.unheard_reason(evidence) or actor.unconfirmed_reason(score))
        _, reason = tone.match_tone(take, line, RATE,
                                    actor.missing_evidence(HEARD_IN_FULL, actor.SAME_SPEAKER_MIN_SCORE))
        self.assertIsNone(reason)

    def test_a_line_is_heard_when_the_asr_hears_enough_of_its_words(self):
        share, least = actor.MIN_HEARD_SHARE, actor.MIN_HEARD_WORDS
        words = 2 * round(least / share)
        enough = max(least, round(share * words))
        self.assertIsNone(actor.unheard_reason({"words": words, "heard": enough}))
        for evidence in (None, {"words": words, "heard": enough - 1}, {"words": least - 1, "heard": least - 1}):
            with self.subTest(evidence=evidence):
                self.assertIn("speech recognition", actor.unheard_reason(evidence))

    def test_a_repeated_effect_is_never_its_own_reference_without_asr_evidence(self):
        # #166 R1, fourth round: the same alarm under two of an actor's lines embeds identically, so the
        # speaker check alone confirms it against itself. The ASR hears no words in either.
        self.lines["a4"] = alarm()
        self.turns.append({"id": "a4", "speakerId": "sa", "start": 10.0, "end": 12.0})
        self.heard["a4"] = HEARD_IN_FULL
        self.assertGreaterEqual(self.scores()["a3"], actor.SAME_SPEAKER_MIN_SCORE,
                                "the fixture reproduces the reviewer's self-confirming residue")
        self.heard.pop("a3")
        self.heard["a4"] = {"words": 4, "heard": 0}
        scores = self.scores()
        self.assertIsNone(scores["a3"])
        self.assertIsNone(scores["a4"])
        self.assertIn("speech recognition", actor.unheard_reason(self.heard.get("a3")))

    def test_only_lines_the_asr_heard_are_references(self):
        self.encode.actor(self.lines["a1"], self.lines["a2"])
        self.assertIsNotNone(self.scores()["a1"])
        for turn in ("a2", "a3"):
            self.heard.pop(turn)
        self.assertIsNone(self.scores()["a1"], "the ASR heard none of a1's other lines")


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class ExportHarness(unittest.TestCase):
    """An export with fake media tools: a bright English line under t1, silence under t2, and t1's actor
    again under t3, which has no take. A fake speaker model knows the actor's voice."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)
        self.source = self.job / "original.mp4"
        self.source.write_bytes(b"tone source")
        self.model = self.job / "separator.onnx"
        self.model.touch()
        # Two speakers, so each take is anchored to the dialogue level on its own.
        turns = [
            {"id": "t1", "speakerId": "s1", "start": 0.5, "end": 2.5, "overlap": False, "text": "Bright line."},
            {"id": "t2", "speakerId": "s2", "start": 3.0, "end": 4.0, "overlap": False, "text": "Unheard line."},
            {"id": "t3", "speakerId": "s1", "start": 4.5, "end": 6.5, "overlap": False, "text": "Kept line."},
        ]
        self.review = {"version": 1, "sourceId": hashlib.sha256(b"tone source").hexdigest(),
                       "revision": 1, "approved": True, "turns": turns}
        identity = {"version": 1, "sourceId": self.review["sourceId"], "reviewRevision": 1, "dialect": "egyptian"}
        self.audio = {"t1.wav": speech_like(1.5, bright=False, amplitude=0.05),
                      "t2.wav": speech_like(0.5, bright=False, amplitude=0.05, seed=2)}
        takes = []
        for turn, (path, samples) in zip(turns, self.audio.items()):
            (self.job / path).touch()
            takes.append({"turnId": turn["id"], "speakerId": turn["speakerId"], "start": turn["start"],
                          "end": turn["end"], "duration": len(samples) / RATE, "audioPath": path,
                          "provider": "fixture", "checks": ["fixture-screen"]})
        # t3 keeps its English line, so it is only the reference for s1's voice.
        failure = {"turnId": "t3", "speakerId": "s1", "attempts": 1, "reason": "fixture: kept in English"}
        self.takes = {**identity, "takes": takes, "failures": [failure]}
        # The English actor speaks brightly in t1 and t3; nothing is audible under t2.
        self.original = np.zeros((round(self.seconds * RATE), 2), dtype="float32")
        self.place(0.5, voice(2.0, bright=True, seed=1))
        self.place(4.5, voice(2.0, bright=True, seed=4))
        self.encoder = FakeEncoder()
        self.actor_voice = self.encoder.actor(voice(2.0, bright=True, seed=1), voice(2.0, bright=True, seed=4))
        self.model_cache = self.job / "hf-cache"
        # The voice stage's ASR hears the actor's words in t1 and t3 of the dialogue stem.
        self.asr = FakeASR()
        self.asr.speaker(voice(2.0, bright=True, seed=1), "Bright line.")
        self.asr.speaker(voice(2.0, bright=True, seed=4), "Kept line.")
        self.heard = self.hear

    seconds = 7.0

    def place(self, start, line):
        """Put `line` in the original at `start` seconds, over silence."""
        begin = round(start * RATE)
        self.original[begin:begin + len(line)] = line

    def hear(self):
        """What the voice stage's ASR hears in each cue of the dialogue stem (the original minus the bed)."""
        with tempfile.TemporaryDirectory() as folder:
            stem = Path(folder) / "dialogue.wav"
            write_wav(stem, self.original)
            return heard.hear_lines(stem, self.review, self.asr)

    def report(self):
        return json.loads((self.job / render.REPORT_NAME).read_text(encoding="utf-8"))["toneMatch"]

    def skipped(self):
        return {row["turnId"]: row["reason"] for row in self.report()["skipped"]}

    def export(self, call=None):
        """Run the export (or `call`) with fake media tools; return the placed takes by turn ID."""
        seconds = self.seconds
        info = dict(duration=seconds, videoStart=0, videoDuration=seconds, audioStart=0, audioDuration=seconds)
        encoded, placed = {}, []
        real_mix = render.mix_audio

        def write(path, rate, samples):
            with path.open("wb") as stream:
                np.save(stream, samples)

        def run(command, message):
            if command[0] == "/usr/bin/afconvert":
                with command[-2].open("rb") as stream:
                    encoded["mix"] = np.load(stream)
            elif command[1] == "mux":
                command[-1].write_bytes(b"dub")

        def decode(path, *args, **kwargs):
            if path == self.source:
                return self.original, seconds
            if path.name in self.audio:
                return self.audio[path.name], len(self.audio[path.name]) / RATE
            return encoded["mix"], len(encoded["mix"]) / RATE

        def mix(original, bed, takes, kept=()):
            placed.extend(takes)
            return real_mix(original, bed, takes, kept)

        with patch.dict("sys.modules", {
            "scipy.io.wavfile": type("WaveIO", (), {"write": write}),
            "app.export.separate": type("Separator", (), {"background": lambda original, _: np.zeros_like(original)}),
        }), patch.multiple(render, _run=run, _inspect=lambda *args: info, _decode=decode, mix_audio=mix), \
                patch.object(actor, "load_ecapa", self.load_ecapa):
            if call:
                call()
            else:
                render.export_dub(self.source, self.review, self.takes, "egyptian", self.job,
                                  separator_model=self.model, speaker_model_cache=self.model_cache,
                                  heard=self.heard() if callable(self.heard) else self.heard)
        return dict((cue["turnId"], samples) for cue, samples in placed)

    def load_ecapa(self, cache):
        if cache != self.model_cache:
            raise OSError(f"no ECAPA snapshot in {cache}")
        return self.encoder

    def previous_export(self):
        """A prior dub and report the next export must leave alone if it fails."""
        (self.job / render.OUTPUT_NAME).write_bytes(b"previous dub")
        (self.job / render.REPORT_NAME).write_bytes(b"previous report")

    def assert_previous_export_kept(self, report=b"previous report"):
        self.assertEqual((self.job / render.OUTPUT_NAME).read_bytes(), b"previous dub")
        if report is not None:
            self.assertEqual((self.job / render.REPORT_NAME).read_bytes(), report)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class RenderToneTests(ExportHarness):
    """export_dub applies tone match before placing takes, then still anchors loudness."""

    def test_takes_are_tone_matched_then_anchored_to_the_dialogue_level(self):
        placed = self.export()
        windows = [(turn["start"], turn["end"]) for turn in self.review["turns"]]
        anchor = render.dialogue_level(self.original, np.zeros_like(self.original), windows)
        take = self.audio["t1.wav"]
        self.assertEqual(placed["t1"].shape, take.shape)
        self.assertGreater(high_share_db(placed["t1"]) - high_share_db(take), 6)
        self.assertAlmostEqual(render.speech_level(placed["t1"]), anchor, delta=anchor * 0.01)
        # The skipped take is placed unchanged in tone and still anchored.
        self.assertAlmostEqual(high_share_db(placed["t2"]), high_share_db(self.audio["t2.wav"]), places=4)
        self.assertAlmostEqual(render.speech_level(placed["t2"]), anchor, delta=anchor * 0.01)

    def test_the_export_report_lists_skipped_lines_with_the_reason(self):
        self.export()
        report = self.report()
        self.assertEqual(report["matched"], ["t1"])
        (skipped,) = report["skipped"]
        self.assertEqual((skipped["turnId"], skipped["start"]), ("t2", 3.0))
        self.assertIn("too little speech", skipped["reason"])

    def assert_t1_left_alone(self, placed, reason):
        self.assertEqual(self.report()["matched"], [])
        self.assertIn(reason, self.skipped()["t1"])
        self.assertAlmostEqual(high_share_db(placed["t1"]), high_share_db(self.audio["t1.wav"]), places=4)

    def test_tonal_residue_left_where_the_actor_was_leaves_the_take_alone(self):
        # The separator lost the actor under t1 and kept an effect instead: the reviewer's sweeping alarm
        # (#166 R1, third round) or 120 Hz hum (second round). The ASR hears none of the line's words in it.
        for name, residue in (("alarm", alarm()), ("hum", hum(120))):
            with self.subTest(residue=name):
                self.place(0.5, residue)
                self.assert_t1_left_alone(self.export(), "speech recognition heard 0 of the line's 2 words")

    def test_the_same_residue_under_two_of_an_actors_lines_leaves_the_take_alone(self):
        # #166 R1, fourth round: the same effect survives separation under t1 and the actor's reference
        # line t3, with no speech in either. The speaker model hears identical input in both.
        for name, residue in (("alarm", alarm), ("hum", lambda: hum(120))):
            with self.subTest(residue=name):
                self.place(0.5, residue())
                self.place(4.5, residue())
                lines = [render.original_speech(self.original, np.zeros_like(self.original), start, end)
                         for start, end in ((0.5, 2.5), (4.5, 6.5))]
                self.assertTrue(np.array_equal(*(actor.resample(line, RATE) for line in lines)))
                # Without the ASR's evidence, the residue confirms itself and t1 is reshaped.
                self.heard = {turn: {"words": 2, "heard": 2} for turn in ("t1", "t3")}
                placed = self.export()
                self.assertEqual(self.report()["matched"], ["t1"], "the fixture reproduces the reviewer's repro")
                self.assertGreater(abs(high_share_db(placed["t1"]) - high_share_db(self.audio["t1.wav"])), 6)
                # The ASR hears no words under either cue, so neither is evidence of the actor.
                self.heard = self.hear
                self.assert_t1_left_alone(self.export(), "speech recognition heard 0 of the line's 2 words")

    def test_a_reference_line_the_asr_did_not_hear_confirms_nothing(self):
        # t1 is the actor, but the separator kept only an alarm under t3, their one other line.
        self.place(4.5, alarm())
        self.assert_t1_left_alone(self.export(), "could not be confirmed")

    def test_without_asr_evidence_every_take_keeps_its_tone(self):
        self.heard = None
        self.assert_t1_left_alone(self.export(), "speech recognition gave no evidence")

    def test_clean_speech_is_matched_whether_tightly_cut_or_padded_with_silence(self):
        for where in ("none", "after", "both"):
            with self.subTest(padding=where):
                line = padded(tight_voice(1.5), where)
                self.original[round(0.5 * RATE):round(2.5 * RATE)] = 0
                self.place(0.5, line)
                self.encoder.actor(line, vector=self.actor_voice)
                self.asr.speaker(line, "Bright line.")
                placed = self.export()
                self.assertEqual(self.report()["matched"], ["t1"])
                self.assertGreater(high_share_db(placed["t1"]) - high_share_db(self.audio["t1.wav"]), 6)

    def test_without_the_speaker_model_every_take_keeps_its_tone(self):
        self.model_cache = None
        self.assert_t1_left_alone(self.export(), "could not be confirmed")

    def test_an_actor_with_no_other_line_keeps_the_takes_tone(self):
        self.review["turns"].pop()  # t3, the actor's other line
        self.takes["failures"] = []
        self.assert_t1_left_alone(self.export(), "could not be confirmed")


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class SpeakerModelPlumbingTests(ExportHarness):
    """The job and the CLI hand the export the analysis's speaker model cache."""

    def test_the_cli_passes_the_speaker_model_cache(self):
        from app.export import __main__ as command

        argv = ["export", str(self.source), "review.json", "voice.json", "egyptian", str(self.job),
                "--separator-model", str(self.model), "--speaker-model-cache", str(self.model_cache)]
        with patch("sys.argv", argv), patch.object(command, "read_json", return_value={}), \
                patch.object(command, "export_dub", return_value={}) as export, patch("sys.stdout"):
            command.main()
        self.assertEqual(export.call_args.kwargs["speaker_model_cache"], self.model_cache)

    def test_the_dub_job_runs_the_export_with_the_speaker_model_cache(self):
        stages = dub_jobs.LocalStages(Path("/x"), "omnivoice", Path("/x"), self.model,
                                      speaker_model_cache=self.model_cache)
        with patch.object(dub_jobs.LocalStages, "run", side_effect=ValueError("stop")) as run, \
                self.assertRaises(ValueError):
            stages.export(self.job, self.source, self.review, "egyptian", {})
        arguments = [str(argument) for argument in run.call_args.args]
        self.assertEqual(arguments[arguments.index("--speaker-model-cache") + 1], str(self.model_cache))

    def evidence_file(self, review=None):
        path = self.job / heard.HEARD_NAME
        path.write_text(json.dumps(heard.evidence(review or self.review, {"t1": {"words": 2, "heard": 2}})),
                        encoding="utf-8")
        return path

    def run_cli(self, *options):
        from app.export import __main__ as command

        review = self.job / "review.json"
        review.write_text(json.dumps(self.review), encoding="utf-8")
        argv = ["export", str(self.source), str(review), "voice.json", "egyptian", str(self.job),
                "--separator-model", str(self.model), *options]
        with patch("sys.argv", argv), patch.object(command, "read_json", side_effect=[self.review, {}]), \
                patch.object(command, "export_dub", return_value={}) as export, patch("sys.stdout"):
            command.main()
        return export.call_args

    def test_the_cli_passes_the_asr_evidence_and_never_overwrites_it(self):
        path = self.evidence_file()
        call = self.run_cli("--heard", str(path))
        self.assertEqual(call.kwargs["heard"], {"t1": {"words": 2, "heard": 2}})
        self.assertIn(path, call.kwargs["inputs"])
        self.assertIsNone(self.run_cli().kwargs["heard"])

    def test_the_cli_refuses_asr_evidence_from_another_review_revision(self):
        path = self.evidence_file(dict(self.review, revision=self.review["revision"] + 1))
        with patch("sys.stderr"), self.assertRaises(SystemExit) as stopped:
            self.run_cli("--heard", str(path))
        self.assertEqual(stopped.exception.code, 1)

    def test_the_dub_job_passes_the_asr_evidence_saved_by_the_voice_stage(self):
        stages = dub_jobs.LocalStages(Path("/x"), "omnivoice", Path("/x"), self.model)
        for saved in (False, True):
            with self.subTest(saved=saved):
                if saved:
                    self.evidence_file()
                with patch.object(dub_jobs.LocalStages, "run", side_effect=ValueError("stop")) as run, \
                        self.assertRaises(ValueError):
                    stages.export(self.job, self.source, self.review, "egyptian", {})
                arguments = [str(argument) for argument in run.call_args.args]
                if saved:
                    self.assertEqual(arguments[arguments.index("--heard") + 1], str(self.job / heard.HEARD_NAME))
                else:
                    self.assertNotIn("--heard", arguments)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class HeardLinesTests(ExportHarness):
    """The voice stage's ASR listens to each cue of the dialogue stem for the line's English words."""

    def test_the_asr_hears_each_cue_of_the_stem_for_its_words(self):
        self.asr.speaker(voice(2.0, bright=True, seed=4), "kept, LINE and more")
        lines = self.hear()
        self.assertEqual(lines["t1"], {"words": 2, "heard": 2})
        self.assertEqual(lines["t2"], {"words": 2, "heard": 0}, "nothing is audible under t2")
        self.assertEqual(lines["t3"], {"words": 2, "heard": 2})
        cue_frames = [round((turn["end"] - turn["start"]) * RATE) for turn in self.review["turns"]]
        self.assertEqual(self.asr.calls, cue_frames, "each cue is heard on its own")

    def test_a_word_counts_once_for_each_time_the_line_says_it(self):
        self.assertEqual(heard.heard_words("No, no, no!", "no"), 1)
        self.assertEqual(heard.heard_words("Get out now.", "now get OUT"), 3)

    def test_a_line_the_asr_cannot_transcribe_or_with_no_words_has_no_evidence(self):
        self.review["turns"][1]["text"] = "..."

        def failing(path):
            if len(self.asr.calls) == 1:  # the second line with words
                raise TakeError("local_transcription_error")
            return self.asr(path)

        with tempfile.TemporaryDirectory() as folder:
            stem = Path(folder) / "dialogue.wav"
            write_wav(stem, self.original)
            lines = heard.hear_lines(stem, self.review, failing)
        self.assertEqual(lines, {"t1": {"words": 2, "heard": 2}})

    def test_the_command_prints_the_evidence_for_this_review_in_english(self):
        from app.voice import heard as command

        stem, review = self.job / "dialogue.wav", self.job / "review.json"
        write_wav(stem, self.original)
        review.write_text(json.dumps(self.review), encoding="utf-8")
        languages = []

        class Recognizer:
            def transcribe(_, path, language):
                languages.append(language)
                return self.asr(path)

        printed = []
        with patch("sys.argv", ["heard", str(stem), str(review), "--cache", str(self.model_cache)]), \
                patch.object(command, "load_transcriber", return_value=Recognizer()) as load, \
                patch("builtins.print", printed.append):
            command.main()
        load.assert_called_once_with(self.model_cache)
        self.assertEqual(set(languages), {"english"})
        document = json.loads(printed[0])
        self.assertEqual(heard.heard_lines(document, self.review)["t3"], {"words": 2, "heard": 2})

    def test_evidence_for_another_review_or_with_impossible_counts_is_refused(self):
        lines = {"t1": {"words": 2, "heard": 2}}
        self.assertEqual(heard.heard_lines(heard.evidence(self.review, lines), self.review), lines)
        for name, document in (
                ("revision", heard.evidence(dict(self.review, revision=2), lines)),
                ("source", heard.evidence(dict(self.review, sourceId="0" * 64), lines)),
                ("turn", heard.evidence(self.review, {"t9": {"words": 2, "heard": 2}})),
                ("counts", heard.evidence(self.review, {"t1": {"words": 2, "heard": 3}})),
                ("fields", heard.evidence(self.review, {"t1": {"words": 2}})),
                ("shape", [])):
            with self.subTest(wrong=name), self.assertRaises(ValueError):
                heard.heard_lines(document, self.review)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class VoiceStageEvidenceTests(ExportHarness):
    """The dub job saves the voice runtime's ASR evidence from the separated dialogue stem, never the mix."""

    def setUp(self):
        super().setUp()
        self.stages = dub_jobs.LocalStages(Path("/x"), "omnivoice", Path("/x"), self.model)
        self.wav = self.job / "analysis.wav"
        self.stem = self.job / dub_jobs.DIALOGUE_STEM_NAME
        self.target = self.job / heard.HEARD_NAME
        self.document = heard.evidence(self.review, {"t1": {"words": 2, "heard": 2}})

    def save(self, stem, **run):
        with patch.object(dub_jobs.LocalStages, "dialogue_stem", return_value=stem), \
                patch.object(dub_jobs.LocalStages, "run", **run) as runner:
            self.stages.save_heard_lines(self.job, self.wav, self.review)
        return runner

    def test_the_voice_runtime_hears_the_dialogue_stem(self):
        runner = self.save(self.stem, return_value=json.dumps(self.document))
        stage, audio, review = runner.call_args.args[1:4]
        self.assertEqual((stage, audio, review), ("voice.heard", self.stem, self.job / "review.json"))
        self.assertEqual(json.loads(self.target.read_text(encoding="utf-8")), self.document)
        self.save(self.stem, side_effect=AssertionError("evidence for this review is reused"))

    def test_without_a_dialogue_stem_there_is_no_evidence(self):
        # The mix still holds the actor's words wherever the separator lost them.
        self.target.write_text(json.dumps(heard.evidence(dict(self.review, revision=0), {})), encoding="utf-8")
        runner = self.save(self.wav)
        runner.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_the_voice_stage_saves_the_evidence_once_its_takes_are_written(self):
        from app.dialect.manifest import line_identity, source_identity

        adapted = {**source_identity(self.review, "egyptian"), "lines": [
            {**line_identity(turn), "text": "رايح فين", "issues": []} for turn in self.review["turns"]]}
        failures = [{"turnId": turn["id"], "speakerId": turn["speakerId"], "attempts": 1, "reason": "fixture"}
                    for turn in self.review["turns"]]
        with patch.object(dub_jobs.LocalStages, "dialogue_stem", return_value=self.stem), \
                patch.object(dub_jobs.LocalStages, "screen_with_fallback",
                             return_value={"takes": [], "failures": failures}), \
                patch.object(dub_jobs.LocalStages, "save_heard_lines",
                             side_effect=lambda *_: self.assertTrue((self.job / "voice.json").is_file())) as save:
            self.stages.voice(self.job, self.wav, self.review, "egyptian", adapted)
        save.assert_called_once()
        self.assertEqual((save.call_args.args[0], save.call_args.args[2]), (self.job, self.review))

    def test_a_failed_asr_pass_leaves_no_evidence_instead_of_failing_the_dub(self):
        with self.assertLogs(level="WARNING") as logs:
            self.save(self.stem, side_effect=ValueError("Local voice.heard failed."))
        self.assertFalse(self.target.exists())
        self.assertIn("voice.heard failed", logs.output[0])


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class ReportPublishTests(ExportHarness):
    """The report sidecar never destroys a prior output or an input (#166 R2)."""

    def test_a_folder_at_the_report_path_fails_before_the_previous_dub_is_replaced(self):
        (self.job / render.OUTPUT_NAME).write_bytes(b"previous dub")
        (self.job / render.REPORT_NAME).mkdir()
        with self.assertRaisesRegex(ValueError, render.REPORT_NAME):
            self.export()
        self.assert_previous_export_kept(report=None)
        self.assertTrue((self.job / render.REPORT_NAME).is_dir())

    def test_a_failed_publish_keeps_the_previous_dub_and_report(self):
        real_replace = Path.replace
        for failing in (render.REPORT_NAME, render.OUTPUT_NAME):
            with self.subTest(failing=failing):
                self.previous_export()

                def replace(path, target):
                    # Only moving the new file into the job directory fails; putting back the previous one works.
                    if path.name == Path(target).name == failing and path.parent != self.job:
                        raise OSError("disk full")
                    return real_replace(path, target)

                with patch.object(Path, "replace", replace), self.assertRaises(ValueError):
                    self.export()
                self.assert_previous_export_kept()

    def test_a_failed_report_rename_leaves_the_previous_report_entry_untouched(self):
        # Nothing was published, so nothing is rolled back: the same file, not a copy put in its place.
        self.previous_export()
        before = os.stat(self.job / render.REPORT_NAME).st_ino
        real_replace = Path.replace

        def replace(path, target):
            if Path(target) == self.job / render.REPORT_NAME:
                raise OSError("disk full")
            return real_replace(path, target)

        with patch.object(Path, "replace", replace), self.assertRaises(ValueError):
            self.export()
        self.assert_previous_export_kept()
        self.assertEqual(os.stat(self.job / render.REPORT_NAME).st_ino, before)

    def test_a_link_at_an_output_path_fails_before_anything_is_replaced(self):
        # Publishing replaces a link with a file, and a rollback could not put the link back.
        outside = self.job / "elsewhere"
        outside.mkdir()
        for name in (render.REPORT_NAME, render.OUTPUT_NAME):
            with self.subTest(link=name):
                self.previous_export()
                linked = outside / name
                linked.write_bytes(b"linked bytes")
                (self.job / name).unlink()
                (self.job / name).symlink_to(linked)
                with self.assertRaisesRegex(ValueError, name):
                    self.export()
                self.assertTrue((self.job / name).is_symlink())
                self.assertEqual(linked.read_bytes(), b"linked bytes")
                other = render.OUTPUT_NAME if name == render.REPORT_NAME else render.REPORT_NAME
                self.assertEqual((self.job / other).read_bytes(),
                                 b"previous dub" if other == render.OUTPUT_NAME else b"previous report")
                (self.job / name).unlink()

    def test_the_report_path_is_never_an_input(self):
        report = self.job / render.REPORT_NAME
        review, takes = self.job / "review.json", self.job / "voice.json"
        review.write_text(json.dumps(self.review), encoding="utf-8")
        takes.write_text(json.dumps(self.takes), encoding="utf-8")

        evidence = self.job / heard.HEARD_NAME
        lines = {"t1": {"words": 2, "heard": 2}}
        evidence.write_text(json.dumps(heard.evidence(self.review, lines)), encoding="utf-8")

        def cli(review_path, takes_path, model=self.model, heard_path=evidence):
            from app.export import __main__ as command
            argv = ["export", str(self.source), str(review_path), str(takes_path), "egyptian", str(self.job),
                    "--separator-model", str(model), "--heard", str(heard_path)]
            with patch("sys.argv", argv), patch("sys.stdout"), patch("sys.stderr"), \
                    self.assertRaises(SystemExit) as stopped:
                command.main()
            self.assertEqual(stopped.exception.code, 1)

        contents = {self.model: "model bytes", review: json.dumps(self.review), takes: json.dumps(self.takes),
                    evidence: json.dumps(heard.evidence(self.review, lines))}
        for name, moved in (("separator model", self.model), ("review", review), ("takes manifest", takes),
                            ("ASR evidence", evidence)):
            with self.subTest(input=name):
                for path, content in contents.items():
                    path.write_text(content, encoding="utf-8")
                moved.replace(report)
                given = {**{path: path for path in contents}, moved: report}
                self.export(lambda: cli(given[review], given[takes], model=given[self.model],
                                        heard_path=given[evidence]))
                self.assertEqual(report.read_text(encoding="utf-8"), contents[moved], "the input is unchanged")
                self.assertFalse((self.job / render.OUTPUT_NAME).exists())

if __name__ == "__main__":
    unittest.main()
