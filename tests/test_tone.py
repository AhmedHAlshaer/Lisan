"""Tone match (#163): each Arabic take is shaped toward the original actor's line under its cue."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from app.export import render, tone

RATE = render.RATE
# Syllable-like bursts: 0.15 s of sound, then 0.15 s of silence.
BURST_SECONDS = 0.3
# Above this the dull fixture has almost no energy and the bright one has most of it.
HIGH_HZ = 4_000


def speech_like(seconds, *, bright, seed=0, amplitude=0.1, noise=0.0):
    """Stereo noise bursts with a bright (flat) or dull (low-passed at 800 Hz) spectrum."""
    rng = np.random.default_rng(seed)
    count = round(seconds * RATE)
    freqs = np.fft.rfftfreq(count, 1 / RATE)
    shape = np.ones_like(freqs) if bright else 1 / (1 + (freqs / 800) ** 2)
    voice = np.fft.irfft(np.fft.rfft(rng.standard_normal(count)) * shape, count)
    t = np.arange(count) / RATE
    voice *= np.maximum(0, np.sin(2 * np.pi * t / BURST_SECONDS)) ** 2
    voice *= amplitude / np.sqrt(np.mean(voice ** 2))
    voice += noise * rng.standard_normal(count)
    return np.repeat(voice[:, None], 2, axis=1).astype("float32")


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
        matched, reason = tone.match_tone(take, speech_like(2.0, bright=True, seed=1), RATE)
        self.assertIsNone(reason)
        self.assertGreater(high_share_db(matched) - high_share_db(take), 6)

    def test_length_sample_count_and_timing_are_unchanged(self):
        line = speech_like(2.0, bright=True, seed=1)
        for count in (RATE + 1, 30_011):  # odd lengths, one shorter than a second
            with self.subTest(count=count):
                take = speech_like(count / RATE, bright=False)
                matched, reason = tone.match_tone(take, line, RATE)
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
        short = speech_like(0.6, bright=True)  # two bursts, about 0.27 s of speech
        for line in (short, np.zeros((RATE, 2), dtype="float32")):
            same, reason = tone.match_tone(take, line, RATE)
            self.assertIs(same, take)
            self.assertIn("too little speech", reason)

    def test_skips_a_line_too_noisy_to_measure_but_not_a_slightly_noisy_one(self):
        take = speech_like(1.5, bright=False)
        for noise in (0.1, 1.0):  # separation residue as loud as the speech, or a steady hiss
            line = speech_like(2.0, bright=True, noise=noise)
            same, reason = tone.match_tone(take, line, RATE)
            self.assertIs(same, take)
            self.assertIn("too noisy", reason)
        _, reason = tone.match_tone(take, speech_like(2.0, bright=True, noise=0.003), RATE)
        self.assertIsNone(reason, "residue 30 dB down is still measurable")

    def test_skips_a_silent_take(self):
        silent = np.zeros((RATE, 2), dtype="float32")
        same, reason = tone.match_tone(silent, speech_like(2.0, bright=True), RATE)
        self.assertIs(same, silent)
        self.assertIn("silent", reason)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class RenderToneTests(unittest.TestCase):
    """export_dub applies tone match before placing takes, then still anchors loudness."""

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
        self.takes = {**identity, "takes": takes, "failures": []}
        # The English actor speaks brightly in t1; nothing is audible under t2.
        self.original = np.zeros((5 * RATE, 2), dtype="float32")
        self.original[RATE // 2:RATE // 2 + 2 * RATE] = speech_like(2.0, bright=True, seed=1)

    def export(self):
        info = dict(duration=5.0, videoStart=0, videoDuration=5.0, audioStart=0, audioDuration=5.0)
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
                return self.original, 5.0
            if path.name in self.audio:
                return self.audio[path.name], len(self.audio[path.name]) / RATE
            return encoded["mix"], len(encoded["mix"]) / RATE

        def mix(original, bed, takes, kept=()):
            placed.extend(takes)
            return real_mix(original, bed, takes, kept)

        with patch.dict("sys.modules", {
            "scipy.io.wavfile": type("WaveIO", (), {"write": write}),
            "app.export.separate": type("Separator", (), {"background": lambda original, _: np.zeros_like(original)}),
        }), patch.multiple(render, _run=run, _inspect=lambda *args: info, _decode=decode, mix_audio=mix):
            render.export_dub(self.source, self.review, self.takes, "egyptian", self.job, separator_model=self.model)
        return dict((cue["turnId"], samples) for cue, samples in placed)

    def test_takes_are_tone_matched_then_anchored_to_the_dialogue_level(self):
        placed = self.export()
        anchor = render.dialogue_level(self.original, np.zeros_like(self.original), [(0.5, 2.5), (3.0, 4.0)])
        take = self.audio["t1.wav"]
        self.assertEqual(placed["t1"].shape, take.shape)
        self.assertGreater(high_share_db(placed["t1"]) - high_share_db(take), 6)
        self.assertAlmostEqual(render.speech_level(placed["t1"]), anchor, delta=anchor * 0.01)
        # The skipped take is placed unchanged in tone and still anchored.
        self.assertAlmostEqual(high_share_db(placed["t2"]), high_share_db(self.audio["t2.wav"]), places=4)
        self.assertAlmostEqual(render.speech_level(placed["t2"]), anchor, delta=anchor * 0.01)

    def test_the_export_report_lists_skipped_lines_with_the_reason(self):
        self.export()
        report = json.loads((self.job / render.REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(report["toneMatch"]["matched"], ["t1"])
        (skipped,) = report["toneMatch"]["skipped"]
        self.assertEqual((skipped["turnId"], skipped["start"]), ("t2", 3.0))
        self.assertIn("too little speech", skipped["reason"])


if __name__ == "__main__":
    unittest.main()
