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

from app.export import render, tone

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


def harmonics(seconds, *, bright=True, seed=0, f0=VOICE_HZ, swing=PITCH_SWING):
    """A voiced sound: harmonics up to 12 kHz of a pitch moving `swing` either way.

    Bright harmonics fall 6 dB per octave, as a voice's do; dull ones are also low-passed at 800 Hz.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(f0 * (1 + swing * np.sin(2 * np.pi * PITCH_RATE_HZ * t + seed))) / RATE
    wave = np.zeros_like(t)
    for k in range(1, int(tone.BAND_HIGH_HZ / (f0 * (1 + swing)))):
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


def held_notes(seconds=2.0, notes=(220, 247, 262, 294, 330, 294, 262, 247)):
    """A melody of steady notes, each with harmonics: music residue that holds each pitch, then jumps."""
    t = np.arange(round(seconds * RATE / len(notes))) / RATE
    wave = np.concatenate([sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 15)) for f in notes])
    return stereo(wave, 0.1)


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
        matched, reason = tone.match_tone(take, voice(2.0, bright=True, seed=1), RATE)
        self.assertIsNone(reason)
        self.assertGreater(high_share_db(matched) - high_share_db(take), 6)

    def test_length_sample_count_and_timing_are_unchanged(self):
        line = voice(2.0, bright=True, seed=1)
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
        short = voice(0.6, bright=True)  # two bursts, about 0.27 s of speech
        for line in (short, np.zeros((RATE, 2), dtype="float32")):
            same, reason = tone.match_tone(take, line, RATE)
            self.assertIs(same, take)
            self.assertIn("too little speech", reason)

    def test_skips_a_silent_take(self):
        silent = np.zeros((RATE, 2), dtype="float32")
        same, reason = tone.match_tone(silent, voice(2.0, bright=True), RATE)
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
                        same, reason = tone.match_tone(self.take, line, RATE)
                        self.assertIs(same, self.take)
                        self.assertIn("no voiced speech", reason)

    def test_pauses_carrying_noise_close_to_the_speech_are_too_noisy(self):
        # Words of 0.5 s with 0.4 s pauses, the way residue under a separated line shows between words.
        word, pause = round(0.5 * RATE), round(0.4 * RATE)
        speech = tight_voice(2.3)
        speech[(np.arange(len(speech)) % (word + pause)) >= word] = 0
        for where in ("none", "both"):
            with self.subTest(padding=where):
                _, reason = tone.match_tone(self.take, padded(with_noise(speech, 10), where), RATE)
                self.assertIn("too noisy", reason)
                _, reason = tone.match_tone(self.take, padded(with_noise(speech, 30), where), RATE)
                self.assertIsNone(reason, "residue 30 dB down is still measurable")

    def test_tonal_residue_holding_one_pitch_is_not_speech(self):
        # Hum and held notes leave deep valleys between their harmonics, as a voice does,
        # but a voice's pitch keeps gliding with intonation; theirs stands still (#166 R1, second round).
        sounds = {f"{f0} Hz hum": hum(f0) for f0 in (50, 60, 120)}
        # Noise only under the hum: noise filling the silence after it would already fail the harmonic check.
        for noise_db in (15, 5):
            sounds[f"120 Hz hum under noise {noise_db} dB down"] = with_noise(hum(120, 2.0)[:2 * RATE], noise_db)
        sounds["held notes"] = held_notes()
        for sound, line in sounds.items():
            for where in ("none", "after", "both"):
                with self.subTest(sound=sound, padding=where):
                    same, reason = tone.match_tone(self.take, padded(line, where), RATE)
                    self.assertIs(same, self.take)
                    self.assertIn("steady pitch", reason)

    def test_pitch_is_tracked_on_the_fundamental_from_mains_hum_to_a_high_voice(self):
        for f0 in (50, 120, 230, 370):
            with self.subTest(f0=f0):
                pitch = tone.segment_analysis(stereo(harmonics(1.0, f0=f0, swing=0), 0.1), RATE).pitch
                np.testing.assert_allclose(pitch, 12 * np.log2(f0), atol=0.1)

    def test_the_noise_check_needs_a_pause_to_hear_the_noise_in(self):
        # The same 10 dB residue under a tightly cut line leaves no pause to measure it in;
        # the voice still shows between its harmonics, so the line is matched.
        _, reason = tone.match_tone(self.take, with_noise(tight_voice(), 10), RATE)
        self.assertIsNone(reason)


@unittest.skipIf(np is None, "NumPy is unavailable in this Python runtime")
class ExportHarness(unittest.TestCase):
    """A two-line export with fake media tools: a bright English line under t1, silence under t2."""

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
        self.original[RATE // 2:RATE // 2 + 2 * RATE] = voice(2.0, bright=True, seed=1)

    def export(self, call=None):
        """Run the export (or `call`) with fake media tools; return the placed takes by turn ID."""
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
            if call:
                call()
            else:
                render.export_dub(self.source, self.review, self.takes, "egyptian", self.job, separator_model=self.model)
        return dict((cue["turnId"], samples) for cue, samples in placed)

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


    def test_hum_left_where_the_actor_was_leaves_the_take_alone(self):
        # The separator lost the actor under t1 and kept a second of 120 Hz hum instead (#166 R1, second round).
        self.original[:] = 0
        self.original[RATE // 2:RATE // 2 + 2 * RATE] = hum(120)
        placed = self.export()
        report = json.loads((self.job / render.REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(report["toneMatch"]["matched"], [])
        reasons = {skipped["turnId"]: skipped["reason"] for skipped in report["toneMatch"]["skipped"]}
        self.assertIn("steady pitch", reasons["t1"])
        self.assertAlmostEqual(high_share_db(placed["t1"]), high_share_db(self.audio["t1.wav"]), places=4)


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

        def cli(review_path, takes_path, model=self.model):
            from app.export import __main__ as command
            argv = ["export", str(self.source), str(review_path), str(takes_path), "egyptian", str(self.job),
                    "--separator-model", str(model)]
            with patch("sys.argv", argv), patch("sys.stdout"), patch("sys.stderr"), \
                    self.assertRaises(SystemExit) as stopped:
                command.main()
            self.assertEqual(stopped.exception.code, 1)

        contents = {self.model: "model bytes", review: json.dumps(self.review), takes: json.dumps(self.takes)}
        for name, moved in (("separator model", self.model), ("review", review), ("takes manifest", takes)):
            with self.subTest(input=name):
                for path, content in contents.items():
                    path.write_text(content, encoding="utf-8")
                moved.replace(report)
                given = {**{path: path for path in contents}, moved: report}
                self.export(lambda: cli(given[review], given[takes], model=given[self.model]))
                self.assertEqual(report.read_text(encoding="utf-8"), contents[moved], "the input is unchanged")
                self.assertFalse((self.job / render.OUTPUT_NAME).exists())

if __name__ == "__main__":
    unittest.main()
