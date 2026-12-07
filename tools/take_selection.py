"""Screen generated dialogue before timing or mixing modifies the audio."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum

_ARABIC_VARIANTS = str.maketrans("أإآٱىؤئگة", "اااايويکه")
_WORDS = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)
_FILLERS = {
    "ah": re.compile(r"(?:ا+ه+|a+h+)"),
    "oh": re.compile(r"(?:ا+و+ه+|o+h+)"),
    "hmm": re.compile(r"(?:ه*م{2,}|h+m+|m{2,})"),
    "ugh": re.compile(r"(?:ا+[غخ]+|u+g+h+)"),
    "um": re.compile(r"(?:ا+م{2,}|u+[mh]+)"),
}
_RUN = re.compile(r"(.)\1+")


class StopReason(str, Enum):
    COMPLETE = "complete"
    FIXED_LENGTH_COMPLETE = "fixed_length_complete"
    TOKEN_LIMIT = "token_limit"
    REPETITION_GUARD = "repetition_guard"
    TAIL_GUARD = "tail_guard"
    UNKNOWN = "unknown"


COMPLETION_CHECKS = {StopReason.COMPLETE: "natural_eos",
                     StopReason.FIXED_LENGTH_COMPLETE: "fixed_length_decode_complete"}


def generation_stop(*, token_count: int, token_limit: int, eos: bool,
                    guard: StopReason | None = None) -> StopReason:
    """Classify the end of a take using the unfiltered generated tokens."""
    if guard in (StopReason.REPETITION_GUARD, StopReason.TAIL_GUARD):
        return guard
    if eos:
        return StopReason.COMPLETE
    if token_count >= token_limit:
        return StopReason.TOKEN_LIMIT
    return StopReason.UNKNOWN


# Speech recognition often writes spoken numbers as digits; compare them as words.
_NUMBER_WORDS = ("صفر", "واحد", "اتنين", "تلاته", "اربعه", "خمسه", "سته", "سبعه", "تمانيه", "تسعه", "عشره")


def normalized_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().translate(_ARABIC_VARIANTS)
    letters = "".join(c for c in text if not unicodedata.combining(c) and c != "ـ")
    return [_NUMBER_WORDS[int(word)] if word.isdigit() and int(word) <= 10 else word
            for word in _WORDS.findall(letters)]


def _similarity(expected: str, actual: str) -> float:
    return SequenceMatcher(None, expected, actual, autojunk=False).ratio()


def _filler_kind(word: str) -> str | None:
    return next((kind for kind, pattern in _FILLERS.items() if pattern.fullmatch(word)), None)


def _canonical_word(word: str) -> str:
    return _RUN.sub(r"\1", word) if _filler_kind(word) else word


def _filler_counts(words: list[str]) -> Counter:
    return Counter(kind for word in words if (kind := _filler_kind(word)))


def _unexpected_repeat(expected: list[str], spoken: list[str]) -> bool:
    target = "".join(expected)
    heard = "".join(spoken)
    baseline = _similarity(target, heard)
    for width in range(1, min(4, len(spoken) // 2) + 1):
        for start in range(len(spoken) - 2 * width + 1):
            after = start + width
            phrase = spoken[start:after]
            # ASR can join the first vocative to another word in one occurrence.
            link = int(after < len(spoken) and spoken[after] == "يا")
            for repeat_start in range(after, after + link + 1):
                if phrase == spoken[repeat_start:repeat_start + width]:
                    shorter = "".join(spoken[:after] + spoken[repeat_start + width:])
                    if _similarity(target, shorter) > baseline + 0.04:
                        return True
    return False


@dataclass(frozen=True)
class Review:
    similarity: float
    issues: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return not self.issues


def review_take(expected: str, transcript: str | None, stop: StopReason) -> Review:
    """Return conservative screening results. Dialect pronunciation needs listening."""
    issues = [] if stop in COMPLETION_CHECKS else [stop.value]
    words = normalized_words(expected)
    if not words:
        raise ValueError("A take requires a nonempty script")
    spoken = normalized_words(transcript or "")
    if not spoken:
        return Review(0.0, (*issues, "no_verified_speech"))

    if _filler_counts(spoken) - _filler_counts(words):
        issues.append("unexpected_filler")
    words = [_canonical_word(word) for word in words]
    spoken = [_canonical_word(word) for word in spoken]

    target = "".join(words)
    heard = "".join(spoken)
    similarity = _similarity(target, heard)
    if _unexpected_repeat(words, spoken):
        issues.append("unexpected_repeat")
    # Exact word deletion can keep the character score high on a long line.
    remaining = iter(words)
    if len(spoken) < len(words) and all(word in remaining for word in spoken):
        issues.append("missing_words")
    if similarity < 0.74:
        issues.append("transcript_mismatch")
    # ASR may join a prefix to the last word or spell an Arabic vowel differently.
    ending = words[-1]
    lower = max(1, len(ending) - 1)
    upper = min(len(heard), len(ending) + 1)
    ending_score = max((_similarity(ending, heard[-n:]) for n in range(lower, upper + 1)), default=0.0)
    if ending_score < (0.75 if len(ending) <= 3 else 0.66):
        issues.append("ending_unconfirmed")
    return Review(similarity, tuple(issues))
