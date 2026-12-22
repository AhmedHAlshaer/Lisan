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


ENDING_UNCONFIRMED = "ending_unconfirmed"
SOFT_SCREENING_ISSUES = ("missing_words", "transcript_mismatch", ENDING_UNCONFIRMED)
_NEGATION_PARTICLES = frozenset(("مش", "لا", "ما", "مفيش", "لم", "لن", "ليس"))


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


def _number_words(word: str) -> list[str]:
    if not word.isdecimal():
        return [word]
    digits = "".join(str(unicodedata.decimal(c)) for c in word).lstrip("0") or "0"
    if len(digits) > 2:
        return [digits]
    number = int(digits)
    if number <= 10:
        return [_NUMBER_WORDS[number]]
    tens, units = divmod(number, 10)
    if tens == 1:
        if units in (1, 2):
            return ["حداشر" if units == 1 else "اتناشر"]
        stem = "تمن" if units == 8 else _NUMBER_WORDS[units].removesuffix("ه")
        return [stem + "تاشر"]
    stem = {2: "عشر", 3: "تلات", 4: "اربع", 8: "تمان"}.get(
        tens, _NUMBER_WORDS[tens].removesuffix("ه"))
    return ([_NUMBER_WORDS[units], "و"] if units else []) + [stem + "ين"]


# Derive exact vocabulary and construct forms from the same numeral expansion.
_EXPANDED_NUMBERS = frozenset(
    part for number in range(100) for part in _number_words(str(number)) if part != "و")
_CONSTRUCT_NUMBERS = {word[:-1]: word for word in _NUMBER_WORDS if word.endswith("ه")}
_CONSTRUCT_NUMBERS["تمن"] = _NUMBER_WORDS[8]


def _exact_word(word: str) -> bool:
    return word in _EXPANDED_NUMBERS or word.isdecimal() or word in _NEGATION_PARTICLES


def normalized_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().translate(_ARABIC_VARIANTS)
    letters = "".join(c for c in text if not unicodedata.combining(c) and c != "ـ")
    return [part for word in _WORDS.findall(letters) for part in _number_words(word)]


_PREPOSITION = re.compile(r"([فعب])(?:[اي]|لي)?(?=ال)")


def _short_spelling(word: str) -> str:
    if _exact_word(word) or not re.fullmatch(r"[ء-ي]{2,4}", word):
        return word
    # In short words, tolerate a hamza after yeh, optional alef after
    # waw/yeh, and a single medial long-vowel spelling.
    word = re.sub(r"(?<=ي)ء$", "", word)
    word = re.sub(r"^(.+[وي])ا$", r"\1", word)
    # Tolerate a weak medial vowel before a labial, without erasing
    # contrasts before other consonants (e.g. مين vs من).
    before_yeh = word
    word = re.sub(r"^([^اوي])ي([بفم])$", r"\g<1>\g<2>", word)
    word = re.sub(r"^(.{1,2})ا([^اوي]ا)$", r"\g<1>\g<2>", word)
    # Weak final heh can represent alef after an oral stop in short
    # spellings. Don't stack the fold with medial yeh deletion.
    if word == before_yeh and re.fullmatch(r".?[بتدطضكق]ه", word):
        return word[:-1] + "ا"
    return word


def _is_negation_circumfix(word: str) -> bool:
    return len(word) >= 4 and word.startswith("م") and word.endswith("ش")


def _coverage_spellings(words: list[str]) -> list[str]:
    result = []
    for i, word in enumerate(words):
        next_word = words[i + 1] if i + 1 < len(words) else ""
        if word[:1] in ("و", "ف"):
            rest = word[1:]
            if rest in _NEGATION_PARTICLES or _is_negation_circumfix(rest):
                result.append(word[0])
                word = rest
        if (word in _CONSTRUCT_NUMBERS and re.fullmatch(r"[ء-ي]+", next_word)
                and not _exact_word(next_word) and next_word != "و"):
            result.append(_CONSTRUCT_NUMBERS[word])
        elif next_word.startswith("ال") and re.fullmatch(r"[فعب](?:[اي]|لي)?", word):
            result.append(word[0])
        else:
            attached = _PREPOSITION.match(word)
            if attached and word[attached.end():].startswith("ال") and len(word) > attached.end() + 2:
                result.extend((word[0], word[attached.end():]))
            elif _is_negation_circumfix(word):
                # Preserve the negative prefix as a token in the Egyptian circumfix.
                result.extend(("ما", word[2 if word.startswith("ما") else 1:]))
            else:
                result.append(word)
    return [_short_spelling(word) for word in result]


def _negations(words: list[str]) -> Counter:
    # _coverage_spellings turns joined مـ…ش into the same tokens as ما …ش.
    counts = Counter(word for word in words if word in _NEGATION_PARTICLES)
    counts["circumfix"] = sum(
        prefix == "ما" and len(stem) >= 2 and stem.endswith("ش") and stem not in _NEGATION_PARTICLES
        for prefix, stem in zip(words, words[1:]))
    return counts


def _definite_ending_variant(left: str, right: str) -> bool:
    shorter, longer = sorted((left, right), key=len)
    return shorter.startswith("ال") and longer == shorter + "ه"


def _similarity(expected: str, actual: str) -> float:
    return SequenceMatcher(None, expected, actual, autojunk=False).ratio()


def _filler_kind(word: str) -> str | None:
    return next((kind for kind, pattern in _FILLERS.items() if pattern.fullmatch(word)), None)


def _word_matches(expected: str, spoken: str) -> bool:
    if expected == spoken:
        return True
    if len(expected) <= 3 or _exact_word(expected) or _exact_word(spoken):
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


def _coverage(expected: list[str], spoken: list[str]) -> tuple[bool, bool]:
    """Return whether all words align, and whether an alignment preserves endings."""
    reachable: list[dict[int, bool]] = [{} for _ in range(len(expected) + 1)]
    reachable[0][0] = True

    def advance(i: int, j: int, intact: bool) -> None:
        reachable[i][j] = reachable[i].get(j, False) or intact

    for i, word in enumerate(expected):
        for j, heard in enumerate(spoken):
            if j not in reachable[i]:
                continue
            intact = reachable[i][j]
            advance(i, j + 1, intact)  # Ignore insertions; other gates check them.
            # Short final heh was folded into alef by _short_spelling.
            weak_ending = word.endswith(("ي", "ه")) or (len(word) == 3 and word.endswith("ا"))
            drops_ending = (weak_ending and not _exact_word(word) and not _exact_word(heard)
                            and len(heard) >= 2 and heard == word[:-1])
            variant = _definite_ending_variant(word, heard)
            if _word_matches(word, heard) or drops_ending or variant:
                advance(i + 1, j + 1, intact and (variant or not drops_ending))
            # Approximate matches never span token boundaries.
            split = _joined_end(word, spoken, j)
            if split is not None:
                advance(i + 1, split, intact)
            joined = _joined_end(heard, expected, i)
            if joined is not None:
                advance(joined, j + 1, intact)
    return bool(reachable[-1]), any(reachable[-1].values())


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
    changes_negation: bool = False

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

    words = _coverage_spellings(words)
    spoken = _coverage_spellings(spoken)
    target = "".join(words)
    heard = "".join(spoken)
    similarity = _similarity(target, heard)
    if _unexpected_repeat(words, spoken):
        issues.append("unexpected_repeat")
    covered, intact_endings = _coverage(words, spoken)
    expected_negations, spoken_negations = _negations(words), _negations(spoken)
    changes_negation = spoken_negations != expected_negations
    if not covered or expected_negations - spoken_negations:
        issues.append("missing_words")
    if similarity < 0.74 or spoken_negations - expected_negations:
        issues.append("transcript_mismatch")
    ending_kind = expected_kinds[-1]
    ending_confirmed = (ending_kind == spoken_kinds[-1] if ending_kind else
                        (_definite_ending_variant(words[-1], spoken[-1]) or
                         _word_ending_confirmed(words[-1], heard)))
    if not ending_confirmed or (covered and not intact_endings):
        issues.append(ENDING_UNCONFIRMED)
    return Review(similarity, tuple(issues), changes_negation)
