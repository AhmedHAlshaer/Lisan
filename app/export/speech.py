"""The export's speech-activity settings, shared by loudness levelling and tone match."""

# A 20 ms frame is shorter than a syllable, so pauses between syllables show as quiet frames.
FRAME_SECONDS = 0.02
# Frames this far below a signal's loudest frame are pauses, not speech.
SPEECH_RANGE_DB = 30
