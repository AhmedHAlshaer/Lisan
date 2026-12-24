"""Shared speech pacing: how long an Arabic line takes to say, how fast it may be said, and its slot.

Dialect adaptation, voice generation and timing fit all read these, so the line the
translator is told fits is the line the voice stage can say in the same room.
"""

import re
import unicodedata

NATURAL_LEAD_SECONDS = 0.35  # Allow for the start and release of the line.
NATURAL_CHARS_PER_SECOND = 13  # Preserve the existing pace for longer scripts.
SYLLABLE_SECONDS = 0.28  # Give short Arabic syllables time to articulate.
HEAVY_SYLLABLE_EXTRA = 0.35  # Long vowels, tanween and gemination take extra time.
SHORT_LINE_FLOOR_LIMIT = 1.5  # Don't change normal pacing once the character budget reaches this.
_ARABIC_WORD = re.compile(r"[ء-غف-يٱ][ء-غف-يٱً-ْٰ]*")  # Arabic letters plus vowel marks.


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


def slot_ends(turns, media_end=None):
    """A take may run on into the silence before the next reviewed line starts."""
    return {turn["id"]: max(turn["end"], turns[index + 1]["start"]) if index + 1 < len(turns) else turn["end"]
            for index, turn in enumerate(turns)}


MAX_SQUEEZE = None
HESITATION_PAUSE_SECONDS = None
PHRASES_KEY = "pausePhrases"
PHRASE_SEED_KEY = "phraseSeed"


def squeeze_floor(text):
    raise NotImplementedError


def media_seconds(path):
    raise NotImplementedError


def hesitates(english):
    raise NotImplementedError


def pause_phrases(english, arabic):
    raise NotImplementedError
