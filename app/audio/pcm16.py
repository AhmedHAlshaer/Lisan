"""Read and write complete mono PCM16 WAV files."""

import wave

RATE = 16_000
SAMPLE_BYTES = 2  # PCM16
PARAMS = (1, SAMPLE_BYTES, RATE, 0, "NONE", "not compressed")


def read_pcm16(path):
    """The file's raw samples; raise ValueError unless it is 16 kHz mono PCM16 with every declared sample."""
    samples, _ = read_pcm16_at_rates(path, (RATE,))
    return samples


def read_pcm16_at_rates(path, rates):
    """Return the samples and sample rate of a complete WAV at an allowed rate."""
    try:
        with wave.open(str(path), "rb") as stream:
            rate = stream.getframerate()
            if (stream.getnchannels(), stream.getsampwidth()) != PARAMS[:2] or rate not in rates:
                supported = " or ".join(f"{value // 1000} kHz" for value in rates)
                raise ValueError(f"The audio must be {supported} mono PCM16.")
            declared = stream.getnframes() * SAMPLE_BYTES
            raw = stream.readframes(stream.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError("The audio could not be read as a WAV file.") from error
    if len(raw) != declared:
        raise ValueError("The audio is truncated: it holds fewer samples than its header declares.")
    return raw, rate


def write_pcm16(target, raw, *, rate=RATE):
    """Write raw mono PCM16 samples as a WAV file to a path or binary stream."""
    with wave.open(target if hasattr(target, "write") else str(target), "wb") as stream:
        stream.setparams((*PARAMS[:2], rate, *PARAMS[3:]))
        stream.writeframes(raw)
