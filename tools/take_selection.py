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
_END_RANGE_DB = 20  # Midpoint of the peak-relative gap between fixture cuts and clean tails.
_OMNIVOICE_FADE_SECONDS = 0.1  # Raw output fades linearly over this much speech before padding.
_FADED_END_RANGE_DB = 8  # Allow the linear fade's loss without accepting the clean fixture decays.
_FADE_REFERENCE_RANGE_DB = 35  # Reject references too quiet relative to the loudest word.
_NOISE_FLOOR_PERCENTILE = 10  # Quiet pre-fade frames estimate the bed without using padding.
_FADE_REFERENCE_SNR_DB = 15  # Require the reference to stand above steady room tone or music.
# A take joined from phrases has digital silence at least this long between them (the 0.25 s hesitation
# pause plus padding). Only takes marked as joined are searched for it; any other is judged whole.
_SPLICE_SILENCE_SECONDS = 0.2


def ending_powers(samples, rate):
    """Return frame powers ending at the nominal padding boundary and its tail slice."""
    stop = len(samples) - frame_length(rate, OMNIVOICE_PADDING_SECONDS)
    hop = frame_length(rate, _END_FRAME_SECONDS)
    if stop < (_END_WINDOW_FRAMES + 1) * hop:
        return frame_power(samples[:0], rate, _END_FRAME_SECONDS), slice(0, 0)
    power = frame_power(samples[stop % hop:stop], rate, _END_FRAME_SECONDS)
    return power, slice(-_END_WINDOW_FRAMES, None)


def last_phrase_start(samples, rate, stop):
    """The first sample after the last digital-silence run of _SPLICE_SILENCE_SECONDS before `stop`, or 0."""
    import numpy

    sounding = numpy.flatnonzero(samples[:stop])
    gaps = numpy.flatnonzero(numpy.diff(sounding) > frame_length(rate, _SPLICE_SILENCE_SECONDS))
    return int(sounding[gaps[-1] + 1]) if len(gaps) else 0


def has_cut_ending(samples, rate, *, has_fade, phrased=False):
    """Detect a sustained cut, compensating for the decoder fade only when present.

    `phrased` marks a take joined from phrases: it is judged on its last phrase alone.
    """
    import numpy

    power, tail = ending_powers(samples, rate)
    active = active_frames(power, _END_RANGE_DB)
    # An isolated loud frame may be a stop release; require sustained speech.
    if (active[1:] & active[:-1])[tail].any():
        return True

    if not has_fade:
        return False

    # Compare against the two frames immediately before the decoder fade, not a
    # louder word elsewhere in the take. Keep a peak-relative guard against noise.
    fade_frames = round(_OMNIVOICE_FADE_SECONDS / _END_FRAME_SECONDS)
    if len(power) < fade_frames + 2:
        return False
    reference = power[-fade_frames - 2:-fade_frames].max()
    if reference <= 0 or reference < power.max() * 10 ** (-_FADE_REFERENCE_RANGE_DB / 10):
        return False
    # Skip frames touching the leading pad as well as the trailing fade. A take joined from
    # phrases is judged on its last phrase, as that phrase's own take would be: the joins'
    # digital silence is not the bed under the speech.
    hop = frame_length(rate, _END_FRAME_SECONDS)
    pad = frame_length(rate, OMNIVOICE_PADDING_SECONDS)
    stop = len(samples) - pad
    begin = (last_phrase_start(samples, rate, stop) if phrased else 0) + pad
    first = max(0, (begin - stop % hop + hop - 1) // hop)
    floor_frames = power[first:-fade_frames]
    if not len(floor_frames):
        return False
    noise_floor = numpy.percentile(floor_frames, _NOISE_FLOOR_PERCENTILE)
    if reference < noise_floor * 10 ** (_FADE_REFERENCE_SNR_DB / 10):
        return False
    active = power >= reference * 10 ** (-_FADED_END_RANGE_DB / 10)
    return bool((active[1:] & active[:-1])[tail].any())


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


CUT_ENDING = "cut_ending"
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


def _joined_ma_stem(word: str) -> str | None:
    return word[2:] if re.fullmatch(r"ما[ء-ي]+", word) else None


def _coverage_spellings(words: list[str]) -> tuple[list[str], dict[int, tuple[int, str]], list[str | None]]:
    result = []
    spans = {}
    labels = []
    for i, word in enumerate(words):
        start, original = len(result), word
        next_word = words[i + 1] if i + 1 < len(words) else ""
        if word[:1] in ("و", "ف"):
            rest = word[1:]
            if rest == "ولا":
                result.append(word[0])
                word, rest = rest, "لا"
            if (rest in _NEGATION_PARTICLES or _is_negation_circumfix(rest)
                    or _joined_ma_stem(rest)):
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
            elif stem := _joined_ma_stem(word):
                result.extend(("ما", stem))
            elif _is_negation_circumfix(word):
                # Keep the suffix on the stem for ending review.
                result.extend(("ما", word[1:]))
            else:
                result.append(word)
        spans[start] = (len(result), original)
        labels.extend(token if token in _NEGATION_PARTICLES else None
                      for token in result[start:])
        if len(result) - start >= 2 and result[-2] == "ما":
            labels[-1] = None  # A generated stem is not a standalone particle.
    return [_short_spelling(word) for word in result], spans, labels


def _lookalike_variant(left: str, right: str) -> str | None:
    """Compare whole words before coverage expands an apparent circumfix."""
    if left[0] == right[0] and left[0] in "وف":
        left, right = left[1:], right[1:]
    shorter, longer = sorted((left, right), key=len)
    if _is_negation_circumfix(shorter):
        if longer == "ال" + shorter:
            return "article"
        suffix = longer[len(shorter):]
        if longer.startswith(shorter) and (suffix in ("ه", "ي") or len(suffix) > 1):
            return "ending"
    if shorter == "مش" and longer in (shorter + "ه", shorter + "ي"):
        return "ending"
    return None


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


def _word_alignment(word: str, heard: str) -> tuple[bool, bool]:
    # Short final heh was folded into alef by _short_spelling.
    weak_ending = word.endswith(("ي", "ه")) or (len(word) == 3 and word.endswith("ا"))
    drops_ending = (weak_ending and not _exact_word(word) and not _exact_word(heard)
                    and len(heard) >= 2 and heard == word[:-1])
    variant = _definite_ending_variant(word, heard)
    return _word_matches(word, heard) or drops_ending or variant, variant or not drops_ending


def _ma_stem_spelling(word: str) -> str:
    # Levantine ASR can spell the heh pronoun with waw. The existential
    # particle also has an unextended spelling.
    if word == "فيه":
        return "في"
    return word[:-1] + "ه" if word.endswith("و") and len(word) >= 2 else word


def _whole_word_variant(left: str, right: str) -> tuple[bool, bool]:
    """Keep ordinary ما-initial words eligible for ordinary word review."""
    if left[0] == right[0] and left[0] in "وف":
        left, right = left[1:], right[1:]
    bare_left = left[1:] if left[:1] in ("و", "ف") else left
    bare_right = right[1:] if right[:1] in ("و", "ف") else right
    if not (_joined_ma_stem(bare_left) or _joined_ma_stem(bare_right)):
        return False, False
    if not left or not right or any(_exact_word(word) for word in (left, right, bare_left, bare_right)):
        return False, False
    # A leading waw/fa on the other word may belong to the stem, not be
    # a conjunction. Check the unstripped spelling as well.
    candidates = [(bare_left, bare_right), (bare_right, bare_left)]
    if right != bare_right:
        candidates.append((bare_left, right))
    if left != bare_left:
        candidates.append((bare_right, left))
    for joined, bare in candidates:
        stem = _joined_ma_stem(joined)
        if not stem or _joined_ma_stem(bare):
            continue
        # A clipped meem can leave the initial alef behind. As with losing
        # all of ما (R18), this also catches ordinary words of that shape.
        if bare == "ا" + stem:
            return False, False
        a, b = _short_spelling(stem), _short_spelling(bare)
        if _word_alignment(a, b)[0] or _word_alignment(b, a)[0]:
            return False, False
    return _word_alignment(_short_spelling(left), _short_spelling(right))


def _whole_word_edit_matches(left: str, right: str) -> bool:
    # A reverse or article-folded match can settle negation without
    # confirming coverage in the requested direction.
    if _whole_word_variant(right, left)[0]:
        return True
    for article, bare in ((left, right), (right, left)):
        if article.startswith("ال") and _joined_ma_stem(bare):
            base = article[2:]
            if base == bare or _whole_word_variant(bare, base)[0]:
                return True
    return False


def _coverage(expected: list[str], spoken: list[str],
              expected_spans: dict[int, tuple[int, str]],
              spoken_spans: dict[int, tuple[int, str]],
              left_labels: list[str | None], right_labels: list[str | None]) -> tuple[bool, bool, bool, bool]:
    """Align words; report coverage, intact endings, and dropped/added negations."""
    reachable: list[dict[int, bool]] = [{} for _ in range(len(expected) + 1)]
    reachable[0][0] = True
    # Coverage may skip insertions but not deletions. Also keep a best edit
    # path that can skip either, so soft takes still get a negation check.
    edits = {(0, 0): (0, 0, 0, 0)}
    def advance(i, j, end_i, end_j, *, cost=0, intact=True, equivalent=False, covers=True):
        if covers and j in reachable[i] and end_j > j:
            reachable[end_i][end_j] = (reachable[end_i].get(end_j, False)
                                       or (reachable[i][j] and intact))
        left = Counter(filter(None, left_labels[i:end_i]))
        right = Counter(filter(None, right_labels[j:end_j]))
        dropped = 0 if equivalent else sum((left - right).values())
        added = 0 if equivalent else sum((right - left).values())
        previous = edits[i, j]
        candidate = (previous[0] + cost, previous[1] + dropped + added,
                     previous[2] + dropped, previous[3] + added)
        key = (end_i, end_j)
        if key not in edits or candidate < edits[key]:
            edits[key] = candidate

    for i in range(len(expected) + 1):
        for j in range(len(spoken) + 1):
            if j < len(spoken):
                advance(i, j, i, j + 1, cost=len(spoken[j]) + 1)
            if i < len(expected):
                advance(i, j, i + 1, j, cost=len(expected[i]) + 1)
            if i == len(expected) or j == len(spoken):
                continue
            word, heard = expected[i], spoken[j]
            if i in expected_spans and j in spoken_spans:
                end_i, original = expected_spans[i]
                end_j, original_heard = spoken_spans[j]
                lookalike = _lookalike_variant(original, original_heard)
                if lookalike:
                    advance(i, j, end_i, end_j, cost=1, intact=lookalike == "article",
                            equivalent=True)
                    continue
                matches, intact = _whole_word_variant(original, original_heard)
                if matches:
                    advance(i, j, end_i, end_j, cost=int(original != original_heard),
                            intact=intact, equivalent=True)
                elif _whole_word_edit_matches(original, original_heard):
                    advance(i, j, end_i, end_j, cost=1, equivalent=True, covers=False)
            matches, intact = _word_alignment(word, heard)
            if matches:
                advance(i, j, i + 1, j + 1, cost=int(word != heard), intact=intact)
            if (left_labels[i] == right_labels[j] == "ما"
                    and i + 1 < len(expected) and j + 1 < len(spoken)
                    and left_labels[i + 1] is None and right_labels[j + 1] is None):
                stem, heard_stem = map(_ma_stem_spelling, (expected[i + 1], spoken[j + 1]))
                matches, intact = _word_alignment(stem, heard_stem)
                if stem.endswith("ش") != heard_stem.endswith("ش"):
                    matches, _ = _word_alignment(stem.removesuffix("ش"), heard_stem.removesuffix("ش"))
                    intact = False
                if matches:
                    advance(i, j, i + 2, j + 2, cost=int(stem != heard_stem), intact=intact)
            # Approximate matches never span token boundaries.
            split = _joined_end(word, spoken, j)
            if split is not None and split > j + 1:
                advance(i, j, i + 1, split)
            joined = _joined_end(heard, expected, i)
            if joined is not None and joined > i + 1:
                advance(i, j, joined, j + 1)
    _, _, dropped, added = edits[len(expected), len(spoken)]
    return bool(reachable[-1]), any(reachable[-1].values()), bool(dropped), bool(added)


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

    words, expected_spans, left_labels = _coverage_spellings(words)
    spoken, spoken_spans, right_labels = _coverage_spellings(spoken)
    target = "".join(words)
    heard = "".join(spoken)
    similarity = _similarity(target, heard)
    if _unexpected_repeat(words, spoken):
        issues.append("unexpected_repeat")
    covered, intact_endings, dropped, added = _coverage(
        words, spoken, expected_spans, spoken_spans, left_labels, right_labels)
    if not covered or dropped:
        issues.append("missing_words")
    if similarity < 0.74 or added:
        issues.append("transcript_mismatch")
    ending_kind = expected_kinds[-1]
    ending_confirmed = (ending_kind == spoken_kinds[-1] if ending_kind else
                        (_definite_ending_variant(words[-1], spoken[-1]) or
                         _word_ending_confirmed(words[-1], heard)))
    if (not ending_kind and len(words) >= 2 and len(spoken) >= 2
            and left_labels[-2] == right_labels[-2] == "ما"
            and left_labels[-1] is None and right_labels[-1] is None):
        ending_confirmed |= _ma_stem_spelling(words[-1]) == _ma_stem_spelling(spoken[-1])
    if not ending_confirmed or (covered and not intact_endings):
        issues.append(ENDING_UNCONFIRMED)
    return Review(similarity, tuple(issues), dropped or added)
