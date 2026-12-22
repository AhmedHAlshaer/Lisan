"""Screen generated dialogue before timing or mixing modifies the audio."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum

from app.audio.activity import active_frames, frame_length, frame_power

OMNIVOICE_PADDING_SECONDS = 0.1  # The provider appends this much padding even without postprocessing.
_END_FRAME_SECONDS = 0.02  # 20 ms measures speech energy without tracking individual pitch cycles.
_END_WINDOW_FRAMES = 3  # Inspect 40 ms before padding plus one frame for boundary drift.
_END_RANGE_DB = 15  # Fixture cuts retain speech near the take peak; clean endings decay below it.


def ending_powers(samples, rate):
    """Return frame powers ending at the nominal padding boundary and its tail slice."""
    stop = len(samples) - frame_length(rate, OMNIVOICE_PADDING_SECONDS)
    hop = frame_length(rate, _END_FRAME_SECONDS)
    if stop < (_END_WINDOW_FRAMES + 1) * hop:
        return frame_power(samples[:0], rate, _END_FRAME_SECONDS), slice(0, 0)
    power = frame_power(samples[stop % hop:stop], rate, _END_FRAME_SECONDS)
    return power, slice(-_END_WINDOW_FRAMES, None)


def has_cut_ending(samples, rate):
    power, tail = ending_powers(samples, rate)
    active = active_frames(power, _END_RANGE_DB)
    # An isolated loud frame may be a stop release; require sustained speech.
    return bool((active[1:] & active[:-1])[tail].any())


_ARABIC_VARIANTS = str.maketrans("أإآٱىؤئگة", "اااايويکه")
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


def _word_ending_confirmed(ending: str, heard: str) -> bool:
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
    # Exact word deletion can keep the character score high on a long line.
    remaining = iter(words)
    if len(spoken) < len(words) and all(word in remaining for word in spoken):
        issues.append("missing_words")
    if similarity < 0.74:
        issues.append("transcript_mismatch")
    ending_kind = expected_kinds[-1]
    ending_confirmed = (ending_kind == spoken_kinds[-1] if ending_kind else
                        _word_ending_confirmed(words[-1], heard))
    if not ending_confirmed:
        issues.append("ending_unconfirmed")
    return Review(similarity, tuple(issues))
