"""Shape each Arabic take's tone toward the original actor's line under the same cue (#163).

Both signals' long-term average spectra are measured over their speech (Welch segments
that carry speech), averaged into third-octave bands, and compared. The bounded difference
is applied to the take as a zero-phase EQ, so its length and timing in the cue never change.
Overall level is left to the export's loudness anchoring, which runs after this.
"""

from math import log2

from ..audio.activity import active_frames, frame_length, frame_power, reaches

# Third-octave bands (close to the ear's critical bands) from the lowest voice
# fundamentals to the top of sibilance, where speech tone lives.
BAND_LOW_HZ = 100
BAND_HIGH_HZ = 12_000
BANDS_PER_OCTAVE = 3
BAND_CENTERS = tuple(BAND_LOW_HZ * 2 ** (k / BANDS_PER_OCTAVE)
                     for k in range(int(log2(BAND_HIGH_HZ / BAND_LOW_HZ) * BANDS_PER_OCTAVE) + 1))
# Largest boost or cut per band: enough to seat a voice in the scene, not enough to remake it or lift hiss.
MAX_TONE_DB = 9
# The owner chose full strength in the 2026-12-04..06 listening round (#132 item 1).
TONE_STRENGTH = 1.0
# Welch segments of 4096 samples (85 ms at 48 kHz) give two bins in even the 100 Hz band.
SEGMENT_SECONDS = 4096 / 48_000
# Frames this far below a signal's loudest are pauses, as in export levelling.
SPEECH_RANGE_DB = 30
# Frames quieter than this (mean square, dBFS) are digital silence or dither, never speech.
SILENCE_FLOOR_DB = -70
# Frame for measuring how much speech a line has, as in export levelling.
FRAME_SECONDS = 0.02
# Under half a second of speech, a line's spectrum is a few phonemes, not the actor's tone.
MIN_SPEECH_SECONDS = 0.5
# Pauses closer than this to the speech level mean the separated line is mostly music or effects residue.
MIN_SNR_DB = 15
# The quietest tenth of a line's frames stands for its noise floor.
NOISE_PERCENTILE = 10
# Zero padding around the take while filtering, longer than the narrowest band's ringing (about 40 ms).
FILTER_PAD_SECONDS = 0.1


def _speech_frames(samples, rate, frame_seconds):
    """Frame powers and which frames carry speech."""
    power = frame_power(samples, rate, frame_seconds, whole_frames_only=True)
    return power, active_frames(power, SPEECH_RANGE_DB, SILENCE_FLOOR_DB)


def speech_seconds(samples, rate):
    _, active = _speech_frames(samples, rate, FRAME_SECONDS)
    return int(active.sum()) * frame_length(rate, FRAME_SECONDS) / rate


def speech_to_noise_db(samples, rate):
    """Mean speech-frame power over the noise floor (the quietest frames), in dB; inf in silence."""
    import numpy as np

    power, active = _speech_frames(samples, rate, FRAME_SECONDS)
    floor = np.percentile(power, NOISE_PERCENTILE)
    return float(10 * np.log10(power[active].mean() / floor)) if floor > 0 else float("inf")


def skip_reason(take, line, rate):
    """Why this take cannot be matched to the English `line`, or None when it can."""
    if not speech_seconds(take, rate):
        return "the Arabic take is silent"
    if not reaches(speech_seconds(line, rate), MIN_SPEECH_SECONDS):
        return f"the original line has too little speech to measure (under {MIN_SPEECH_SECONDS} s)"
    if speech_to_noise_db(line, rate) < MIN_SNR_DB:
        return "the original line is too noisy to measure"
    return None


def band_levels(samples, rate):
    """Long-term average spectrum of the speech segments, in dB per band of BAND_CENTERS."""
    import numpy as np

    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    size = frame_length(rate, SEGMENT_SECONDS)
    mono = np.pad(mono.astype(np.float64), (0, max(0, size - len(mono))))
    starts = range(0, len(mono) - size + 1, size // 2)
    segments = np.stack([mono[start:start + size] for start in starts]) * np.hanning(size)
    spectra = np.abs(np.fft.rfft(segments, axis=1)) ** 2
    spectrum = spectra[active_frames(spectra.mean(axis=1), SPEECH_RANGE_DB)].mean(axis=0)
    freqs = np.fft.rfftfreq(size, 1 / rate)
    edge = 2 ** (1 / (2 * BANDS_PER_OCTAVE))
    bands = [spectrum[(freqs >= center / edge) & (freqs < center * edge)].mean() for center in BAND_CENTERS]
    return 10 * np.log10(np.maximum(bands, np.finfo(float).tiny))


def tone_curve(take, line, rate):
    """Per-band gain in dB moving the take's tone toward the line's, level difference removed."""
    import numpy as np

    difference = band_levels(line, rate) - band_levels(take, rate)
    # The median band carries the level difference; a few empty bands cannot skew it.
    difference -= np.median(difference)
    return np.clip(difference, -MAX_TONE_DB, MAX_TONE_DB) * TONE_STRENGTH


def apply_curve(samples, curve, rate):
    """Filter with a zero-phase EQ through the band gains, easing to 0 dB an octave beyond the bands."""
    import numpy as np

    pad = round(FILTER_PAD_SECONDS * rate)
    padding = ((pad, pad),) + ((0, 0),) * (samples.ndim - 1)
    padded = np.pad(samples.astype(np.float64), padding)
    freqs = np.fft.rfftfreq(len(padded), 1 / rate)
    octaves = np.log2(np.maximum(freqs, 1))
    anchors = np.log2([BAND_CENTERS[0] / 2, *BAND_CENTERS, BAND_CENTERS[-1] * 2])
    gain = 10 ** (np.interp(octaves, anchors, [0, *curve, 0]) / 20)
    shape = (-1,) + (1,) * (samples.ndim - 1)
    filtered = np.fft.irfft(np.fft.rfft(padded, axis=0) * gain.reshape(shape), len(padded), axis=0)
    return filtered[pad:pad + len(samples)].astype(samples.dtype)


def match_tone(take, line, rate):
    """Return (take shaped toward `line`, None), or (the take unchanged, the reason it was skipped)."""
    reason = skip_reason(take, line, rate)
    if reason:
        return take, reason
    return apply_curve(take, tone_curve(take, line, rate), rate), None
