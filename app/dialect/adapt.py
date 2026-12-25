"""Adapt approved English dialogue and retain the source timeline for dubbing."""

import re
from copy import deepcopy
from difflib import SequenceMatcher
from math import ceil, floor
from unicodedata import category, name

from app.pacing import fits_line, line_phrases, room_characters, slot_ends

from .completeness import is_complete_phrase
from .names import says_name
from .manifest import OLD_WORDING, line_identity, source_identity, validate_manifest

# A shorter shared run is a deliberate echo ("No, no.", a name), not a borrowed line.
MIN_BORROWED_WORDS = 3


# A shorter wording below this many letters is a stub ("ع" for "عندك"), not a line: never ask for or accept one.
MIN_SHORTER_LETTERS = 4
# Why a shorter answer that is missing, a stub, too long or unusable did not replace the line.
NO_SHORTER = "gave no shorter usable wording"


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
    if letters(text) > character_budget(turn):
        issues.append("overlong")
    if candidate.get("uncertain") is not False or repeated_run(text, 3) or mechanical_failure(text):
        issues.append("uncertain")
    return text, issues


def letters(text):
    """Letters and digits, as characterBudget counts them."""
    return sum(char.isalnum() for char in text)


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
            if corrected != line["text"]:
                line.pop(OLD_WORDING, None)  # a reviewer's own wording replaces any machine shortening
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


def adapt_with_fallback(review, dialect, translators, *, log=lambda message: None, required=None, genders=None,
                        media_end=None, judge=is_complete_phrase):
    """Adapt with the first model, then retry only unusable lines with each next model.

    `translators` is an ordered list of (name, translator). A model that cannot run is
    skipped. A line is unusable when it is missing, not Arabic or looping, when it drops
    an Arabic character name listed for it in `required` (turn ID -> names), or when it holds
    its neighbouring line's translation (see `borrows_neighbour`). A later model's
    line replaces it only when usable (or when the earlier line had no text at all). Review
    flags such as `uncertain` and `overlong` stay on every line for confirmation.

    A line that cannot be said in its slot without passing MAX_SQUEEZE then goes back once
    to the model that wrote it for a shorter wording (see `shorten_overlong`); `media_end`
    lets the last line's slot run to the end of the video, and `judge(english, arabic)` says
    whether a shorter wording is still a complete line (the local model by default).
    """
    required = required or {}

    def unusable(lines, index):
        line = lines[index]
        return needs_fallback(line) or missing_names(line, required) or borrows_neighbour(lines, review["turns"], index)

    manifest, failure, writers = None, None, {}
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
            writers = {line["turnId"]: name for line in candidate["lines"]}
            continue
        lines = []
        for index, (current, proposed) in enumerate(zip(manifest["lines"], candidate["lines"])):
            # Usable output replaces unusable output; text replaces a missing line.
            better = unusable(manifest["lines"], index) and proposed["text"] is not None and (
                not unusable(candidate["lines"], index) or current["text"] is None)
            lines.append(proposed if better else current)
            if better:
                writers[current["turnId"]] = name
        manifest = {**manifest, "lines": lines}
        log(f"Translation model {name} retried {len(flagged)} flagged line(s).")
    if manifest is None:
        raise failure or ValueError("No translation model is available.")
    manifest = shorten_overlong(review, dialect, manifest, dict(translators), writers, unusable,
                                genders=genders, media_end=media_end, log=log, judge=judge)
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


def overlong(lines, turns, media_end):
    """Turn IDs whose wording cannot be said in its slot without passing MAX_SQUEEZE, with their slot seconds.

    The slot is the room screening fits the take to: the cue plus the silence before the next line.
    A line whose English hesitates must also leave room for the pauses it is voiced with.
    """
    slots = slot_ends(turns, media_end)
    english = {turn["id"]: turn["text"] for turn in turns}
    rooms = {line["turnId"]: slots[line["turnId"]] - line["start"] for line in lines}
    return {line["turnId"]: rooms[line["turnId"]] for line in lines
            if line["text"] is not None
            and not fits_line(english[line["turnId"]], line["text"], rooms[line["turnId"]])}


def letter_limit(text, seconds, budget, phrases=1):
    """Letters a shorter wording of `text` may have to be said in `seconds` at MAX_SQUEEZE, or None.

    `phrases` is how many phrases it is voiced in, so the pauses between them are left free.
    Scaled from the wording's own letters per character, never above its character budget,
    and always fewer letters than it has: a limit it already meets would ask for no change.
    None when that leaves fewer than MIN_SHORTER_LETTERS: there is no room for a real shorter line.
    """
    count = letters(text)
    fitting = floor(count * room_characters(seconds, phrases) / max(1, len(text.strip())))
    limit = min(budget, count - 1, fitting)
    return limit if limit >= MIN_SHORTER_LETTERS else None


def line_limit(line, turn, seconds):
    """`letter_limit` for an adapted line in its turn, counting the phrases its English hesitation needs."""
    phrases = len(line_phrases(turn["text"], line["text"]))
    return letter_limit(line["text"], seconds, character_budget(turn), phrases)


def keeps_pauses(english, old, text, seconds):
    """True unless `old` is voiced with hesitation pauses and `text` loses one or cannot fit them in `seconds`."""
    split = len(line_phrases(english, old))
    return split == 1 or (len(line_phrases(english, text)) == split and fits_line(english, text, seconds))


def is_shorter_wording(text, old, limit, english, seconds):
    """True when `text` is short enough to replace the over-long `old`: MIN_SHORTER_LETTERS to `limit` letters,
    and any pauses `old` is voiced with kept and fitting (see `keeps_pauses`). Whether it is a whole line is
    the judge's call (see `shorter_refusal`)."""
    return (text is not None and MIN_SHORTER_LETTERS <= letters(text) <= limit
            and keeps_pauses(english, old, text, seconds))


def shorter_refusal(text, old, limit, english, seconds, judge):
    """Why `text` may not replace `old`, or None when it may.

    Code checks the letters and pauses first (see `is_shorter_wording`); only a wording that passes is put
    to `judge`, and only its plain True — a complete phrase that keeps `english`'s meaning — accepts it.
    """
    if text is not None and not keeps_pauses(english, old, text, seconds):
        return "gave a shorter wording that lost its pause"
    if not is_shorter_wording(text, old, limit, english, seconds):
        return NO_SHORTER
    try:
        complete = judge(english, text)
    except ValueError as error:
        return f"gave a shorter wording that could not be checked ({error})"
    return None if complete is True else "gave a shorter wording that is not a complete line"


def shorter_request(context, lines, limits):
    """The scene again; each target carries its over-long wording and the letters that fit its slot."""
    wording = {line["turnId"]: line["text"] for line in lines}
    return [dict(row, maxArabicLetters=limits[row["id"]], tooLongArabic=wording[row["id"]])
            if row["id"] in limits else row for row in context]


def shorten_overlong(review, dialect, manifest, translators, writers, unusable, *, genders, media_end, log,
                     judge):
    """Ask each over-long line's own model once for a shorter wording.

    Each request states, as `maxArabicLetters`, the letters that fit the line's slot (see
    `letter_limit`); the answer replaces the line only when it is usable and a real shorter
    wording of it that `judge` finds complete (see `shorter_refusal`). The replaced wording stays on
    the line as OLD_WORDING for review. A line with no room for MIN_SHORTER_LETTERS is not asked. A line still too long is
    voiced at up to MAX_SQUEEZE_LAST_RESORT, or falls back to the original audio, and the
    timing fit reports it unresolved.
    """
    turns = review["turns"]
    lines = list(manifest["lines"])
    rooms = overlong(lines, turns, media_end)
    context = list(translation_context(turns, genders or {}))
    positions = {line["turnId"]: index for index, line in enumerate(lines)}
    limits = {turn_id: line_limit(lines[positions[turn_id]], turns[positions[turn_id]], seconds)
              for turn_id, seconds in rooms.items()}
    for turn_id in [turn_id for turn_id, limit in limits.items() if limit is None]:
        log(f"Line {turn_id} is too long for its time but has no room for a shorter line; it keeps its wording.")
        del rooms[turn_id]
    for name in dict.fromkeys(writers[turn_id] for turn_id in rooms):
        wanted = [turn_id for turn_id in rooms if writers[turn_id] == name]
        try:
            asked = {turn_id: limits[turn_id] for turn_id in wanted}
            results = translators[name](dialect, shorter_request(context, lines, asked), wanted)
        except Exception as error:  # noqa: BLE001 - a model runtime may fail in many ways; keep the wording
            log(f"Translation model {name} could not shorten {len(wanted)} line(s): {error}")
            continue
        for turn_id in wanted:
            index = positions[turn_id]
            old = lines[index]
            text, issues = adapted_text(results.get(turn_id), turns[index])
            trial = [*lines[:index], {**old, "text": text, "issues": issues, OLD_WORDING: old["text"]},
                     *lines[index + 1:]]
            if unusable(trial, index):
                refusal = NO_SHORTER
            else:
                refusal = shorter_refusal(text, old["text"], limits[turn_id], turns[index]["text"], rooms[turn_id],
                                          judge)
            if refusal is None:
                lines = trial
                log(f"Line {turn_id} was too long for its time; {name} shortened it.")
            else:
                log(f"Line {turn_id} is too long for its time; {name} {refusal}, so it keeps its wording.")
    return {**manifest, "lines": lines}
