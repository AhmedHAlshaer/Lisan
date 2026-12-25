"""The 16 kHz mono PCM16 format of the analysis audio and its dialogue stem, read and written whole."""

import wave

RATE = 16_000  # analysis audio, the dialogue stem and the gender model's clips all use this rate
SAMPLE_BYTES = 2  # PCM16
PARAMS = (1, SAMPLE_BYTES, RATE, 0, "NONE", "not compressed")


def read_pcm16(path):
    """The file's raw samples; raise ValueError unless it is 16 kHz mono PCM16 with every declared sample."""
    try:
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != PARAMS[:3]:
                raise ValueError("The audio must be 16 kHz mono PCM16.")
            declared = stream.getnframes() * SAMPLE_BYTES
            raw = stream.readframes(stream.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError("The audio could not be read as a WAV file.") from error
    if len(raw) != declared:
        raise ValueError("The audio is truncated: it holds fewer samples than its header declares.")
    return raw


def write_pcm16(target, raw):
    """Write raw 16 kHz mono PCM16 samples as a WAV file to a path or binary stream."""
    with wave.open(target if hasattr(target, "write") else str(target), "wb") as stream:
        stream.setparams(PARAMS)
        stream.writeframes(raw)
