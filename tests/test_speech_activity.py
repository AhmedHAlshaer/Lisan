"""Characterization of the two frame-energy detectors that share app/audio/activity.py.

`speech_gate` (voice conversion) and `speech_level` (export levelling) must behave exactly as
they did before the shared detector existed. The `legacy_*` functions below are verbatim
copies of both as they were at f83236e; they are the reference these tests hold the
current code to and are never called by the app.
"""

import unittest

try:
    import numpy
except ImportError:
    numpy = None

if numpy is not None:
    from app.export import render
    from app.voice.conversion import speech_gate


def legacy_speech_gate(original, rate):
    """app/voice/conversion.py speech_gate at f83236e."""
    SPEECH_RANGE_DB, SILENCE_DB = 50.0, -96.0
    GATE_FRAME_SECONDS, GATE_PAD_SECONDS, GATE_RAMP_SECONDS = 0.01, 0.04, 0.01
    if len(original) == 0:
        return numpy.zeros(0, dtype="float32")
    frame = max(1, round(GATE_FRAME_SECONDS * rate))
    count = -(-len(original) // frame)
    frames = numpy.pad(original, (0, count * frame - len(original))).reshape(count, frame)
    level = 20 * numpy.log10(numpy.sqrt((frames.astype("float64") ** 2).mean(axis=1)) + 1e-9)
    speech = (level > level.max() - SPEECH_RANGE_DB) & (level > SILENCE_DB)
    reach = round(GATE_PAD_SECONDS / GATE_FRAME_SECONDS)
    widened = numpy.convolve(numpy.pad(speech, reach), numpy.ones(2 * reach + 1), "valid") > 0
    gain = numpy.repeat(widened.astype("float32"), frame)[:len(original)]
    ramp = max(1, round(GATE_RAMP_SECONDS * rate))
    edged = numpy.pad(gain, (ramp // 2, ramp - 1 - ramp // 2), mode="edge")
    return numpy.convolve(edged, numpy.ones(ramp, dtype="float32") / ramp, "valid")


def legacy_speech_level(samples):
    """app/export/render.py speech_level at f83236e."""
    RATE, LEVEL_FRAME_SECONDS, ACTIVE_RANGE_DB = 48_000, 0.02, 30
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    hop = max(1, round(LEVEL_FRAME_SECONDS * RATE))
    frames = len(mono) // hop
    if frames == 0:
        return 0.0
    power = numpy.mean(mono[:frames * hop].reshape(frames, hop).astype(numpy.float64) ** 2, axis=1)
    if power.max() <= 0:
        return 0.0
    active = power >= power.max() * 10 ** (-ACTIVE_RANGE_DB / 10)
    return float(numpy.sqrt(power[active].mean()))


def tone(seconds, rate, amplitude, frequency=220.0):
    times = numpy.arange(round(seconds * rate)) / rate
    return (amplitude * numpy.sin(2 * numpy.pi * frequency * times)).astype("float32")


def silence(seconds, rate):
    return numpy.zeros(round(seconds * rate), dtype="float32")


def decibels(db):
    return 10 ** (db / 20)


def signals(rate):
    """Synthetic takes: tone bursts at levels either side of each detector's range, odd lengths, noise."""
    rng = numpy.random.default_rng(131)
    yield numpy.concatenate([silence(0.13, rate), tone(0.4, rate, 0.5), silence(0.2, rate),
                             tone(0.3, rate, 0.5 * decibels(-45)), silence(0.1, rate),
                             tone(0.3, rate, 0.5 * decibels(-55)), silence(0.0537, rate)])
    yield numpy.concatenate([tone(0.21, rate, 0.3), silence(0.31, rate), tone(0.17, rate, 0.3 * decibels(-25)),
                             silence(0.05, rate), tone(0.29, rate, 0.3 * decibels(-35))])
    yield numpy.concatenate([silence(0.5, rate), tone(0.0123, rate, 0.8)])
    yield (rng.standard_normal(round(0.777 * rate)) * 0.05).astype("float32")
    envelope = numpy.repeat(rng.uniform(0, 0.4, 61), round(0.01 * rate))[:round(0.6 * rate)]
    yield (rng.standard_normal(len(envelope)) * envelope).astype("float32")
    yield numpy.full(round(0.3 * rate), 1e-6, dtype="float32")  # below PCM16's noise floor
    yield silence(0.4, rate)
    yield silence(0.005, rate)


@unittest.skipIf(numpy is None, "NumPy is not installed")
class SpeechGateCharacterizationTests(unittest.TestCase):
    def test_the_gate_is_unchanged_on_synthetic_takes(self):
        for rate in (8_000, 16_000, 22_050, 24_000):
            for index, take in enumerate(signals(rate)):
                with self.subTest(rate=rate, signal=index):
                    numpy.testing.assert_array_equal(speech_gate(take, rate), legacy_speech_gate(take, rate))

    def test_the_gate_keeps_speech_within_fifty_db_of_the_loudest_frame(self):
        rate = 16_000
        take = numpy.concatenate([tone(0.3, rate, 0.5), silence(0.3, rate), tone(0.3, rate, 0.5 * decibels(-45)),
                                  silence(0.3, rate), tone(0.3, rate, 0.5 * decibels(-55)), silence(0.3, rate)])
        gain = speech_gate(take, rate)
        self.assertTrue(numpy.allclose(gain[round(0.65 * rate):round(0.85 * rate)], 1))  # -45 dB passes
        self.assertTrue(numpy.allclose(gain[round(1.25 * rate):round(1.45 * rate)], 0))  # -55 dB muted

    def test_a_take_below_the_pcm16_floor_lets_nothing_through(self):
        self.assertFalse(speech_gate(numpy.full(1600, 1e-6, dtype="float32"), 16_000).any())


@unittest.skipIf(numpy is None, "NumPy is not installed")
class SpeechLevelCharacterizationTests(unittest.TestCase):
    def test_the_level_is_unchanged_on_synthetic_takes(self):
        for index, take in enumerate(signals(render.RATE)):
            for channels in (take, numpy.stack([take, 0.5 * take], axis=1)):
                with self.subTest(signal=index, shape=channels.shape):
                    self.assertEqual(render.speech_level(channels), legacy_speech_level(channels))

    def test_the_level_counts_frames_within_thirty_db_of_the_loudest(self):
        rate = render.RATE
        loud, near, far = (tone(0.4, rate, amplitude) for amplitude in (0.3, 0.3 * decibels(-25),
                                                                         0.3 * decibels(-35)))
        with_far = render.speech_level(numpy.concatenate([loud, silence(0.2, rate), far]))
        with_near = render.speech_level(numpy.concatenate([loud, silence(0.2, rate), near]))
        self.assertAlmostEqual(with_far, render.speech_level(loud), places=6)
        self.assertLess(with_near, render.speech_level(loud) * 0.99)

    def test_a_partial_last_frame_is_left_out(self):
        rate = render.RATE
        quiet = tone(0.4, rate, 0.1)
        self.assertEqual(render.speech_level(numpy.concatenate([quiet, tone(0.019, rate, 0.9)])),
                         render.speech_level(quiet))
        self.assertEqual(render.speech_level(silence(0.019, rate)), 0.0)


if __name__ == "__main__":
    unittest.main()
