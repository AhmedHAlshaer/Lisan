"""Screen generated dialogue before timing or mixing modifies the audio."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum

_ARABIC_VARIANTS = str.maketrans("أإآٱىؤئگة", "اااايويکه")
_HELD_LETTER = re.compile(r"(.)\1{2,}")
_WORDS = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)
_FILLERS = {
    "ah": re.compile(r"(?:ا+ه+|a+h+)"),
    "oh": re.compile(r"(?:ا+(?:و+ه+|و{2,})|o+h+)"),
    "hmm": re.compile(r"(?:ه*م{2,}|h+m+|m{2,})"),
    "ugh": re.compile(r"(?:ا+[غخ]+|u+g+h+)"),
    "um": re.compile(r"(?:ا+م{2,}|u+[mh]+)"),
}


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


def _word_matches(expected: str, spoken: str) -> bool:
    if expected == spoken:
        return True
    if len(expected) <= 3:
        return False
    # ASR may spell a held sound with many copies of one letter. Keep the
    # unmodified text for the line similarity and repetition checks.
    return max(_similarity(expected, spoken),
               _similarity(expected, _HELD_LETTER.sub(r"\1", spoken))) >= 0.75


def _joined_end(word: str, tokens: list[str], start: int) -> int | None:
    """Return the end of an exact spelling across token boundaries."""
    offset = 0
    for index in range(start, len(tokens)):
        token = tokens[index]
        if not word.startswith(token, offset):
            return None
        offset += len(token)
        if offset == len(word):
            return index + 1
    return None


def _all_words_covered(expected: list[str], spoken: list[str], *, confirm_yeh=False) -> bool:
    # Each state is a pair of consumed prefixes. Explore alternatives so a
    # fuzzy match cannot steal a token needed by a better later alignment.
    reachable = [set() for _ in range(len(expected) + 1)]
    reachable[0].add(0)
    for i, word in enumerate(expected):
        for j, heard in enumerate(spoken):
            if j not in reachable[i]:
                continue
            reachable[i].add(j + 1)  # Ignore insertions here; other gates check them.
            # Exact joins/splits cannot lose a letter. For fuzzy pairs, distinguish
            # a dropped final yeh from a wholly missing word.
            drops_yeh = word.endswith("ي") and heard == word[:-1]
            if _word_matches(word, heard) and not (confirm_yeh and drops_yeh):
                reachable[i + 1].add(j + 1)
            # Fuzzy matching applies only to individual words: a fuzzy group
            # match could cover up an entire omitted short word.
            split = _joined_end(word, spoken, j)
            if split is not None:
                reachable[i + 1].add(split)
            joined = _joined_end(heard, expected, i)
            if joined is not None:
                reachable[joined].add(j + 1)
    return bool(reachable[-1])


def _word_ending_confirmed(ending: str, heard: str) -> bool:
    if ending[-1] != heard[-1]:
        return False
    lower = max(1, len(ending) - 1)
    upper = min(len(heard), len(ending) + 1)
    threshold = 0.75 if len(ending) <= 3 else 0.66
    return any(_similarity(ending, heard[-n:]) >= threshold for n in range(lower, upper + 1))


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

    expected_kinds = [_filler_kind(word) for word in words]
    spoken_kinds = [_filler_kind(word) for word in spoken]
    if Counter(filter(None, spoken_kinds)) - Counter(filter(None, expected_kinds)):
        issues.append("unexpected_filler")
    words = [kind or word for word, kind in zip(words, expected_kinds)]
    spoken = [kind or word for word, kind in zip(spoken, spoken_kinds)]

    target = "".join(words)
    heard = "".join(spoken)
    similarity = _similarity(target, heard)
    if _unexpected_repeat(words, spoken):
        issues.append("unexpected_repeat")
    covered = _all_words_covered(words, spoken)
    if not covered:
        issues.append("missing_words")
    if similarity < 0.74:
        issues.append("transcript_mismatch")
    ending_kind = expected_kinds[-1]
    ending_confirmed = (ending_kind == spoken_kinds[-1] if ending_kind else
                        _word_ending_confirmed(words[-1], heard))
    # ASR may spell definite nouns with or without the weak feminine ending.
    shorter, longer = sorted((words[-1], spoken[-1]), key=len)
    if shorter.startswith("ال") and longer == shorter + "ه":
        ending_confirmed = True
    drops_yeh = (covered and any(word.endswith("ي") for word in words)
                 and not _all_words_covered(words, spoken, confirm_yeh=True))
    if not ending_confirmed or drops_yeh:
        issues.append("ending_unconfirmed")
    return Review(similarity, tuple(issues))
