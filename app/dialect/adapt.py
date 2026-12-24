"""Adapt approved English dialogue and retain the source timeline for dubbing."""

import re
from copy import deepcopy
from difflib import SequenceMatcher
from math import ceil
from unicodedata import category, name

from .names import says_name
from .manifest import line_identity, source_identity, validate_manifest

# A shorter shared run is a deliberate echo ("No, no.", a name), not a borrowed line.
MIN_BORROWED_WORDS = 3


# A longer pause breaks the exchange; don't infer an addressee across that break.
EXCHANGE_PAUSE_SECONDS = 3


def exchanges(turns):
    start = 0
    for index in range(1, len(turns)):
        if turns[index]["start"] - turns[index - 1]["end"] > EXCHANGE_PAUSE_SECONDS:
            yield turns[start:index]
            start = index
    yield turns[start:]


def translation_context(turns, genders):
    for exchange in exchanges(turns):
        # Consecutive cues from one speaker are part of the same leg of the exchange.
        speakers = {turn["speakerId"] for turn in exchange}
        listeners = {}
        if len(speakers) == 2:
            first, second = speakers
            listeners = {speaker: genders[other] for speaker, other in ((first, second), (second, first))
                         if other in genders}
        for turn in exchange:
            speaker = turn["speakerId"]
            line = {"id": turn["id"], "speakerId": speaker, "text": turn["text"],
                    "seconds": round(turn["end"] - turn["start"], 2), "characterBudget": character_budget(turn)}
            if speaker in genders:
                line["speakerGender"] = genders[speaker]
            if speaker in listeners:
                line["listenerGender"] = listeners[speaker]
            yield line


def character_budget(turn):
    # First-pass estimate. Generated speech duration is checked later.
    return max(8, ceil((turn["end"] - turn["start"]) * 15))


def adapted_text(candidate, turn):
    if not isinstance(candidate, dict) or not isinstance(candidate.get("text"), str):
        return None, ["missing"]
    text = candidate["text"].strip()
    if not text:
        return None, ["missing"]
    issues = []
    if sum(char.isalnum() for char in text) > character_budget(turn):
        issues.append("overlong")
    if candidate.get("uncertain") is not False or repeated_run(text, 3) or mechanical_failure(text):
        issues.append("uncertain")
    return text, issues


def spoken_words(text):
    """Words of any script, with diacritics removed."""
    unmarked = "".join(char for char in text if not category(char).startswith("M"))
    return re.findall(r"[^\W_]+", unmarked)


def repeated_run(text, length):
    words = spoken_words(text)
    return any(len(set(words[i:i + length])) == 1 for i in range(len(words) - length + 1))


def mechanical_failure(text):
    """True when a model's output is unusable on its face: empty, not Arabic, or looping.

    Three repeats ("Go, go, go!") can be real dialogue and only ask for review; four or
    more is treated as a model stuck in a loop.
    """
    if text is None or not text.strip():
        return True
    return repeated_run(text, 4) or not any(char.isalpha() and name(char, "").startswith("ARABIC ") for char in text)


def adapt(review, dialect, translator, *, previous=None, retry=None, genders=None):
    identity = source_identity(review, dialect)
    turns = review["turns"]
    base_lines = [line_identity(turn) for turn in turns]
    ids = [line["turnId"] for line in base_lines]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The transcript needs nonempty, unique turns.")
    if retry is not None and previous is None:
        raise ValueError("A retry needs the previous manifest.")
    if previous is not None:
        validate_manifest(previous, review, dialect)
    targets = set(ids if retry is None else retry)
    if not targets or targets.difference(ids):
        raise ValueError("Choose known turn IDs to adapt.")

    context = list(translation_context(turns, genders or {}))
    results = translator(dialect, context, [turn_id for turn_id in ids if turn_id in targets])
    lines = []
    for index, (identity_line, turn) in enumerate(zip(base_lines, turns)):
        if turn["id"] in targets:
            text, issues = adapted_text(results.get(turn["id"]), turn)
            lines.append({**identity_line, "text": text, "issues": issues})
        else:
            lines.append(deepcopy(previous["lines"][index]))
    return {**identity, "lines": lines}


def review_line(manifest, review, turn_id, text):
    """Record a human wording correction and keep any script warning.

    The length warning is only an estimate; confirming the line lets the voice stage
    measure the real take against the cue and retry shorter.
    """
    validate_manifest(manifest, review, manifest["dialect"])
    updated = deepcopy(manifest)
    for turn, line in zip(review["turns"], updated["lines"]):
        if line["turnId"] == turn_id:
            corrected, issues = adapted_text({"text": text, "uncertain": False}, turn)
            if corrected is None:
                raise ValueError("Enter dialogue before confirming the line.")
            # Confirming accepts a deliberate repeat; only text that is not Arabic stays flagged.
            line.update(text=corrected, issues=["uncertain"] if mechanical_failure(corrected) else [])
            return updated
    raise ValueError("That turn ID does not exist.")


def needs_fallback(line):
    # A model's own "uncertain" asks for a human look, not another model; only output
    # that is unusable on its face moves down the chain.
    return mechanical_failure(line["text"])


def contains_most_of(text, other):
    """True when one unbroken run of `text`'s words holds most of `other`'s words.

    A line no shorter than its neighbour that repeats more than half of it, in order, has
    taken that line's words; a run under MIN_BORROWED_WORDS is a deliberate echo.
    """
    mine, theirs = spoken_words(text.casefold()), spoken_words(other.casefold())
    shared = SequenceMatcher(None, mine, theirs, autojunk=False).find_longest_match().size
    return shared >= MIN_BORROWED_WORDS and shared * 2 > len(theirs) and len(mine) >= len(theirs)


def borrows_neighbour(lines, turns, index):
    """True when a line repeats its neighbouring line's translation and the English does not."""
    text = lines[index]["text"]
    if not isinstance(text, str):
        return False
    return any(isinstance(lines[other]["text"], str)
               and contains_most_of(text, lines[other]["text"])
               and not contains_most_of(turns[index]["text"], turns[other]["text"])
               for other in (index - 1, index + 1) if 0 <= other < len(lines))


def missing_names(line, required):
    """True when a line drops an Arabic character name its English source carried."""
    wanted = required.get(line["turnId"], ())
    return bool(wanted) and isinstance(line["text"], str) and not all(says_name(line["text"], name) for name in wanted)


def adapt_with_fallback(review, dialect, translators, *, log=lambda message: None, required=None, genders=None):
    """Adapt with the first model, then retry only unusable lines with each next model.

    `translators` is an ordered list of (name, translator). A model that cannot run is
    skipped. A line is unusable when it is missing, not Arabic or looping, when it drops
    an Arabic character name listed for it in `required` (turn ID -> names), or when it holds
    its neighbouring line's translation (see `borrows_neighbour`). A later model's
    line replaces it only when usable (or when the earlier line had no text at all). Review
    flags such as `uncertain` and `overlong` stay on every line for confirmation.
    """
    required = required or {}

    def unusable(lines, index):
        line = lines[index]
        return needs_fallback(line) or missing_names(line, required) or borrows_neighbour(lines, review["turns"], index)

    manifest, failure = None, None
    for name, translator in translators:
        flagged = [] if manifest is None else [
            line["turnId"] for index, line in enumerate(manifest["lines"]) if unusable(manifest["lines"], index)]
        if manifest is not None and not flagged:
            break
        try:
            candidate = adapt(review, dialect, translator, previous=manifest,
                              retry=flagged if manifest is not None else None, genders=genders)
        except Exception as error:  # noqa: BLE001 - a model runtime may fail in many ways; try the next
            log(f"Translation model {name} was skipped: {error}")
            failure = error
            continue
        if manifest is None:
            manifest = candidate
            continue
        lines = []
        for index, (current, proposed) in enumerate(zip(manifest["lines"], candidate["lines"])):
            # Usable output replaces unusable output; text replaces a missing line.
            better = unusable(manifest["lines"], index) and proposed["text"] is not None and (
                not unusable(candidate["lines"], index) or current["text"] is None)
            lines.append(proposed if better else current)
        manifest = {**manifest, "lines": lines}
        log(f"Translation model {name} retried {len(flagged)} flagged line(s).")
    if manifest is None:
        raise failure or ValueError("No translation model is available.")
    lines = []
    for index, line in enumerate(manifest["lines"]):
        # Every model borrowed a neighbour's words: keep the line for screening as before, and say so.
        if borrows_neighbour(manifest["lines"], review["turns"], index):
            log(f"Line {line['turnId']} still repeats a neighbouring line's words in every model.")
        # Every model dropped a character name: keep the line but send it for review, naming the gap.
        if missing_names(line, required):
            log(f"Line {line['turnId']} lost the name {', '.join(required[line['turnId']])} in every model.")
            line = {**line, "issues": sorted({*line["issues"], "missing_name"})}
        lines.append(line)
    return {**manifest, "lines": lines}
