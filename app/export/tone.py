"""Shape each Arabic take's tone toward the original actor's line under the same cue (#163).

Both signals' long-term average spectra are measured over their speech (Welch segments
that carry speech), averaged into third-octave bands, and compared. The bounded difference
is applied to the take as a zero-phase EQ, so its length and timing in the cue never change.
Overall level is left to the export's loudness anchoring, which runs after this.
"""

from collections import namedtuple
from math import log, log2

from ..audio.activity import active_frames, frame_length, frame_power, reaches, speech_runs
from .speech import FRAME_SECONDS, SPEECH_RANGE_DB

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
# Frames quieter than this (mean square, dBFS) are digital silence or dither, never speech or noise.
SILENCE_FLOOR_DB = -70
# Under half a second of speech, a line's spectrum is a few phonemes, not the actor's tone.
MIN_SPEECH_SECONDS = 0.5
# Pauses closer than this to the speech level mean the separated line is mostly music or effects residue.
MIN_SNR_DB = 15
# The quietest tenth of a line's frames, or of a spectrum window's bins, stands for its noise.
NOISE_PERCENTILE = 10
# Steady noise stays within a few dB of its quietest frames; a syllable rises well past this.
PAUSE_SPREAD_DB = 6
# Quiet this long is a pause between words, as in timing review; shorter dips are gaps between syllables.
MIN_PAUSE_SECONDS = 0.25
# The highest fundamental of a speaking voice, a high child's or a raised woman's.
VOICE_HIGH_HZ = 375
# Windows for finding the valleys between harmonics, and the flanks either side of each bin:
# wide enough to hold a harmonic of any voice.
VALLEY_WINDOW_HZ = VOICE_HIGH_HZ
# Pitch is searched from below 50 Hz mains, so hum is tracked on its own pitch rather than a stray peak.
PITCH_LOW_HZ = 40
# Pitch is also compared a syllable apart: intonation carries it that far, while noise only jitters each estimate.
SYLLABLE_SECONDS = 0.25
# Intonation keeps a voice's pitch gliding (the clean fixtures glide about 5 semitones a second); hum, beeps
# and held notes stand still, measuring under 0.6 even with noise as loud as the hum.
MIN_PITCH_GLIDE = 1
# A noise bin's power is exponentially distributed, so its NOISE_PERCENTILE is this share of its mean.
NOISE_QUANTILE_SHARE = -log(1 - NOISE_PERCENTILE / 100)
# Voiced speech stands at least this far above its valleys (clean voices measure 4 dB or more);
# noise and effects, which fill them, stay near 0 dB.
MIN_HARMONIC_DB = 2
# Zero padding around the take while filtering, longer than the narrowest band's ringing (about 40 ms).
FILTER_PAD_SECONDS = 0.1


def _speech_frames(samples, rate, frame_seconds):
    """Frame powers and which frames carry speech."""
    power = frame_power(samples, rate, frame_seconds, whole_frames_only=True)
    return power, active_frames(power, SPEECH_RANGE_DB, SILENCE_FLOOR_DB)


def speech_seconds(samples, rate):
    _, active = _speech_frames(samples, rate, FRAME_SECONDS)
    return int(active.sum()) * frame_length(rate, FRAME_SECONDS) / rate


def _segments(samples, rate):
    """Half-overlapping Hann-windowed mono segments of SEGMENT_SECONDS, one per row."""
    import numpy as np

    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    size = frame_length(rate, SEGMENT_SECONDS)
    mono = np.pad(mono.astype(np.float64), (0, max(0, size - len(mono))))
    starts = range(0, len(mono) - size + 1, size // 2)
    return np.stack([mono[start:start + size] for start in starts]) * np.hanning(size)


def _spectra(segments, rate):
    """Power spectra of `segments`, and their frequencies."""
    import numpy as np

    return np.abs(np.fft.rfft(segments, axis=1)) ** 2, np.fft.rfftfreq(segments.shape[1], 1 / rate)


def _segment_spectra(samples, rate):
    return _spectra(_segments(samples, rate), rate)


def _pitch_semitones(segments, rate):
    """Per segment, the strongest periodicity between PITCH_LOW_HZ and VOICE_HIGH_HZ, in semitones above 1 Hz.

    The autocorrelation of a windowed segment tapers with lag, so a periodic sound peaks at its
    own period rather than a multiple of it; a parabola through the peak resolves a fraction of a sample.
    """
    import numpy as np

    size = segments.shape[1]
    lags = np.fft.irfft(np.abs(np.fft.rfft(segments, 2 * size, axis=1)) ** 2, axis=1)
    low, high = int(rate / VOICE_HIGH_HZ), int(np.ceil(rate / PITCH_LOW_HZ))
    window = lags[:, low - 1:high + 2]
    peak = 1 + np.argmax(window[:, 1:-1], axis=1)
    rows = np.arange(len(window))
    before, at, after = window[rows, peak - 1], window[rows, peak], window[rows, peak + 1]
    curve = before - 2 * at + after
    shift = np.clip(0.5 * (before - after) / np.where(curve < 0, curve, -np.inf), -0.5, 0.5)
    return 12 * np.log2(rate / (low - 1 + peak + shift))


def _flank_level(spectra, width):
    """Per bin, the lower of the mean powers of the `width` bins on either side of it.

    A valley between harmonics has a harmonic on both sides, so it sits far below this level;
    beyond a band edge one side is empty, so the edge does not pass for a valley.
    """
    import numpy as np

    count = spectra.shape[1]
    sums = np.cumsum(np.pad(spectra, ((0, 0), (1, 0))), axis=1)
    bins = np.arange(count)
    low, high = np.maximum(bins - width, 0), np.minimum(bins + 1 + width, count)
    below = (sums[:, bins] - sums[:, low]) / np.maximum(bins - low, 1)
    above = (sums[:, high] - sums[:, bins + 1]) / np.maximum(high - bins - 1, 1)
    return np.minimum(below, above)


def _harmonic_ratio(spectra, freqs):
    """Per segment: power in the speech bands, and how far it stands above the noise between harmonics (dB).

    In each VALLEY_WINDOW_HZ window, the quietest bins relative to their flanks, scaled by
    NOISE_QUANTILE_SHARE, show how far below the flanks steady noise would sit. A voice leaves
    deep valleys between its harmonics; noise and effects fill them however they rise and fall,
    so they measure about 0 dB.
    """
    import numpy as np

    width = round(VALLEY_WINDOW_HZ / freqs[1])
    flank = _flank_level(spectra, width)
    in_range = (freqs >= BAND_LOW_HZ) & (freqs < BAND_HIGH_HZ)
    spectra, flank = spectra[:, in_range], flank[:, in_range]
    count = spectra.shape[1] // width * width

    def windows(values):
        return values[:, :count].reshape(len(values), -1, width)

    tiny = np.finfo(float).tiny
    depth = np.percentile(windows(spectra / np.maximum(flank, tiny)), NOISE_PERCENTILE, axis=2) / NOISE_QUANTILE_SHARE
    noise = (depth * windows(flank).sum(axis=2)).sum(axis=1)
    power = windows(spectra).sum(axis=(1, 2))
    return power, 10 * np.log10(np.maximum(power, tiny) / np.maximum(noise, tiny))


Segments = namedtuple("Segments", "power harmonic_db sounding hop_seconds pitch")


def segment_analysis(samples, rate):
    """Per Welch segment: speech-band power, harmonic ratio in dB, whether it is louder than digital
    silence, and its pitch in semitones."""
    import numpy as np

    segments = _segments(samples, rate)
    spectra, freqs = _spectra(segments, rate)
    size = segments.shape[1]
    # Parseval: a Hann-windowed segment's mean square is its one-sided spectrum's sum over this scale.
    mean_square = spectra.sum(axis=1) / (size * np.sum(np.hanning(size) ** 2) / 2)
    power, harmonic = _harmonic_ratio(spectra, freqs)
    return Segments(power, harmonic, mean_square > 10 ** (SILENCE_FLOOR_DB / 10), (size // 2) / rate,
                    _pitch_semitones(segments, rate))


def _speech(segments):
    """Which segments carry speech-level sound, digital silence aside."""
    return active_frames(segments.power, SPEECH_RANGE_DB) & segments.sounding


def harmonic_db(segments):
    """How far the median speech segment stands above the noise between its harmonics, in dB."""
    import numpy as np

    speech = _speech(segments)
    return float(np.median(segments.harmonic_db[speech])) if speech.any() else float("-inf")


def _glide_over(segments, span):
    """Median pitch movement between voiced speech segments `span` hops apart, in semitones a second; 0 without a pair."""
    import numpy as np

    voiced = _speech(segments) & (segments.harmonic_db >= MIN_HARMONIC_DB)
    pairs = voiced[span:] & voiced[:-span]
    if not pairs.any():
        return 0.0
    moves = np.abs(segments.pitch[span:] - segments.pitch[:-span])[pairs]
    return float(np.median(moves) / (span * segments.hop_seconds))


def pitch_glide(segments):
    """How fast the pitch glides, in semitones a second, from one segment to the next and across a syllable.

    A voice glides at both. Held notes stand still from segment to segment and only jump between
    notes; noise over a steady hum jitters neighbouring estimates but cannot carry them a syllable.
    """
    syllable = max(1, round(SYLLABLE_SECONDS / segments.hop_seconds))
    return min(_glide_over(segments, 1), _glide_over(segments, syllable))


def pause_snr_db(segments):
    """Mean speech-segment power over the mean power of the line's pauses, in dB; None without pauses.

    A pause lasts at least MIN_PAUSE_SECONDS, is unvoiced, and stays near the line's quietest
    segments. Digital silence is not a pause, syllable dips are too short, and a steady vowel is
    voiced, so a tightly cut line, or one padded with silence, gives no evidence of noise either way.
    """
    import numpy as np

    sounding = segments.sounding
    speech = _speech(segments)
    if not speech.any():
        return None
    floor = np.percentile(segments.power[sounding], NOISE_PERCENTILE)
    near_floor = segments.power <= floor * 10 ** (PAUSE_SPREAD_DB / 10)
    quiet = sounding & near_floor & (segments.harmonic_db < MIN_HARMONIC_DB)
    hop = segments.hop_seconds
    pauses = np.zeros_like(quiet)
    for start, end in speech_runs(quiet, hop, 0):
        # Each segment spans two hops, so a run of n segments covers n + 1 hops.
        if reaches(end - start + hop, MIN_PAUSE_SECONDS):
            pauses[round(start / hop):round(end / hop)] = True
    if not pauses.any():
        return None
    return float(10 * np.log10(segments.power[speech].mean() / segments.power[pauses].mean()))


def skip_reason(take, line, rate):
    """Why this take cannot be matched to the English `line`, or None when it can."""
    if not speech_seconds(take, rate):
        return "the Arabic take is silent"
    if not reaches(speech_seconds(line, rate), MIN_SPEECH_SECONDS):
        return f"the original line has too little speech to measure (under {MIN_SPEECH_SECONDS} s)"
    segments = segment_analysis(line, rate)
    if harmonic_db(segments) < MIN_HARMONIC_DB:
        return "the original line has no voiced speech, only noise or effects"
    if pitch_glide(segments) < MIN_PITCH_GLIDE:
        return "the original line holds a steady pitch, as hum or a tone does, not speech"
    snr = pause_snr_db(segments)
    if snr is not None and snr < MIN_SNR_DB:
        return "the original line is too noisy to measure"
    return None


def band_levels(samples, rate):
    """Long-term average spectrum of the speech segments, in dB per band of BAND_CENTERS."""
    import numpy as np

    spectra, freqs = _segment_spectra(samples, rate)
    spectrum = spectra[active_frames(spectra.mean(axis=1), SPEECH_RANGE_DB)].mean(axis=0)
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
