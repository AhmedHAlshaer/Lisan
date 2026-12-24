"""Shared speech pacing: how long an Arabic line takes to say, how fast it may be said, and its slot.

Dialect adaptation, voice generation and timing fit all read these, so the line the
translator is told fits is the line the voice stage can say in the same room.
"""

import re
import unicodedata
import wave

from tools.take_selection import OMNIVOICE_PADDING_SECONDS

NATURAL_LEAD_SECONDS = 0.35  # Allow for the start and release of the line.
NATURAL_CHARS_PER_SECOND = 13  # Preserve the existing pace for longer scripts.
SYLLABLE_SECONDS = 0.28  # Give short Arabic syllables time to articulate.
HEAVY_SYLLABLE_EXTRA = 0.35  # Long vowels, tanween and gemination take extra time.
SHORT_LINE_FLOOR_LIMIT = 1.5  # Don't change normal pacing once the character budget reaches this.
_ARABIC_WORD = re.compile(r"[ء-غف-يٱ][ء-غف-يٱً-ْٰ]*")  # Arabic letters plus vowel marks.
# The owner's liked Sintel dub peaked at 1.25x on 1 line of 13 and the rushed Elephants line was 1.96x;
# 1.15 keeps every line clearly below the liked dub's worst, leaving room for the estimate's error.
MAX_SQUEEZE = 1.15
HESITATION_PAUSE_SECONDS = 0.25  # The timing detector's own pause length: audible, yet no stall.
PHRASES_KEY = "pausePhrases"  # provider input: Arabic phrases to voice with a pause between them
PHRASE_SEED_KEY = "phraseSeed"  # provider input: one seed for every phrase of a line, so one voice
_HESITATION = re.compile(
    r",\s*I mean\b|\bI mean\s*,"  # a self-correction set off by commas
    r"|\b(\w+)\s*(?:,|—|–|--?)\s*\1\b"  # a repeated word: "we, we", "I—I"
    r"|\b(?:uh+|um+|uhm+)\b"  # spoken fillers
    r"|\.\.\.|…|—|--",  # trailing off or breaking off
    re.IGNORECASE)
_ARABIC_PAUSE = re.compile(r"[،,…—–]|\.{2,}")  # Arabic and Latin commas, ellipses and dashes


def spoken_script(text):
    """Drop bracketed reviewer notes such as [غير واضح] so the voice never reads them aloud."""
    return " ".join(re.sub(r"\[[^\]]*\]", " ", text).split())


def _syllable_units(word):
    """Approximate nuclei in partly vocalized Arabic, not a pronunciation dictionary."""
    letters = [c for c in word if not unicodedata.combining(c)]
    short = sum(c in "ًٌٍَُِ" for c in word)
    vowel_letters = "اأإآٱويى"
    long = word.count("ٰ")
    for i, c in enumerate(letters[1:], 1):
        if c in "اىآ" or (c in "وي" and letters[i - 1] not in vowel_letters
                           and (i + 1 == len(letters) or letters[i + 1] not in vowel_letters)):
            long += 1
    heavy = long + sum(c in "ًٌٍّ" for c in word)
    # Unwritten short vowels are common; budget roughly one nucleus per three letters.
    nuclei = max((len(letters) + 2) // 3, short, long)
    # Closed consonant-heavy spellings often hide a second short vowel in speech.
    if not short and not long and len(letters) >= 3:
        nuclei = max(nuclei, 2)
    return nuclei + HEAVY_SYLLABLE_EXTRA * heavy


def syllable_floor(text):
    units = sum(_syllable_units(word) for word in _ARABIC_WORD.findall(unicodedata.normalize("NFC", text)))
    return min(SHORT_LINE_FLOOR_LIMIT, NATURAL_LEAD_SECONDS + SYLLABLE_SECONDS * units) if units else 0.0


def natural_seconds(text):
    """Estimate unhurried spoken length without making short lines fill long cues."""
    return max(syllable_floor(text), NATURAL_LEAD_SECONDS + len(text.strip()) / NATURAL_CHARS_PER_SECOND)


def squeeze_floor(text):
    """The shortest time `text` may be given: its natural length spoken MAX_SQUEEZE times faster."""
    return natural_seconds(text) / MAX_SQUEEZE


def speech_room(seconds):
    """Speech that fits a slot of `seconds` once the provider's padding is left at both ends."""
    return max(0.0, seconds - 2 * OMNIVOICE_PADDING_SECONDS)


def fits_room(text, seconds):
    """True when `text` can be said within a slot of `seconds` without passing MAX_SQUEEZE."""
    return squeeze_floor(spoken_script(text)) <= speech_room(seconds)


def slot_ends(turns, media_end=None):
    """Each line may run on into the silence before the next line, and the last to the media's end.

    Without a known `media_end` the last line keeps its own end.
    """
    following = [turn["start"] for turn in turns[1:]] + [turns[-1]["end"] if media_end is None else media_end]
    return {turn["id"]: max(turn["end"], end) for turn, end in zip(turns, following)}


def media_seconds(path):
    """The length of a PCM WAV in seconds, or None when it cannot be read (the last slot then keeps its cue)."""
    try:
        with wave.open(str(path), "rb") as stream:
            return stream.getnframes() / stream.getframerate()
    except (OSError, EOFError, wave.Error, ZeroDivisionError):
        return None


def hesitates(english):
    """True when an English line hesitates or corrects itself ("You, I mean, we, we could...")."""
    return bool(_HESITATION.search(english))


def pause_phrases(english, arabic):
    """The Arabic phrases to voice with a pause between them, or None for a line spoken in one go.

    Pauses go only where the Arabic itself has pause punctuation, and only when the English hesitates.
    """
    if not hesitates(english):
        return None
    phrases = [phrase for phrase in _ARABIC_PAUSE.split(arabic) if phrase.strip()]
    return [phrase.strip() for phrase in phrases] if len(phrases) > 1 else None
