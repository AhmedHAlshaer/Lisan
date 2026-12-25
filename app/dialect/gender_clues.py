"""Decide speaker genders from gendered address and self words in the English lines.

The local model only lists clue words. Code keeps a clue only when its word is really in its
line, and decides whom it points at, so the model never picks the speaker it describes.
"""

import json
import logging
import re

from app.gender_labels import GENDERS

from .local import QWEN35_MODEL, request_ollama

CLUE_KINDS = ("address", "self")
# Typographic apostrophes that transcripts and subtitles write in place of ' (ma’am, maʼam).
APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})
# Ollama's only done_reason for an answer that finished on its own; any other answer may be cut short.
FINISHED = "stop"
# Gendered words that say who is addressed or speaking even when written in lowercase.
TITLE_WORDS = {
    "sir", "ma'am", "maam", "madam", "mister", "mr", "mrs", "miss", "ms", "lady", "ladies", "gentleman",
    "gentlemen", "man", "dude", "bro", "brother", "sis", "sister", "girl", "boy", "guy", "son", "daughter",
    "mom", "mommy", "mum", "mother", "dad", "daddy", "father", "grandma", "grandpa", "granny", "uncle", "aunt",
    "auntie", "lad", "lass", "king", "queen", "prince", "princess", "lord", "sire", "husband", "wife",
}
# Capitalised words that are pronouns, not names: they name nobody's gender by themselves.
PRONOUNS = {"i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
            "we", "us", "our", "they", "them", "their"}
CLUE_SCHEMA = {
    "type": "object", "required": ["clues"], "additionalProperties": False,
    "properties": {"clues": {"type": "array", "items": {
        "type": "object", "required": ["line", "word", "kind", "gender"], "additionalProperties": False,
        "properties": {"line": {"type": "integer"}, "word": {"type": "string"},
                       "kind": {"type": "string", "enum": list(CLUE_KINDS)},
                       "gender": {"type": "string", "enum": list(GENDERS)}},
    }}},
}
CLUE_DIRECTIONS = (
    "Find words in the numbered dialogue lines that show the gender of the SPEAKER of a line or of the "
    "PERSON THE LINE IS SPOKEN TO. Only two kinds count. address: the line speaks directly to someone with a "
    "gendered title or word (sir, ma'am, madam, Mr, Mrs, Miss, man, dude, bro, girl, lady, son, mom, dad...) "
    "or calls them by a first name that is clearly male or clearly female. self: the speaker names or "
    "describes themselves with such a word (\"My name is John\", \"I'm a mother\"). A name or he/she that only "
    "talks ABOUT someone is not a clue. Names that are not clearly male or female are not clues. Return an "
    "empty list when there are none. Copy the clue word exactly as written in the line."
)


def ask_for_clues(texts):
    """List the model's raw clues for 1-numbered lines; raise ValueError on any failure."""
    numbered = "\n".join(f"{number}. {text}" for number, text in enumerate(texts, 1))
    answer = request_ollama("chat", {
        "model": QWEN35_MODEL, "stream": False, "think": False, "keep_alive": 0, "format": CLUE_SCHEMA,
        "options": {"temperature": 0, "seed": 17},
        "messages": [{"role": "system", "content": CLUE_DIRECTIONS}, {"role": "user", "content": numbered}],
    })
    if not isinstance(answer, dict) or answer.get("done_reason") != FINISHED:
        raise ValueError("The local model did not finish listing gender clues.")
    try:
        clues = json.loads(answer["message"]["content"])["clues"]
    except (TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("The local model returned invalid gender clues.") from error
    if not isinstance(clues, list):
        raise ValueError("The local model returned invalid gender clues.")
    return clues


def bare(word):
    """The clue word with plain apostrophes and without the punctuation around it."""
    return re.sub(r"^\W+|\W+$", "", word.translate(APOSTROPHES))


def occurrences(word, text):
    """Every case-insensitive whole-word match of the word in the text."""
    return re.findall(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE)


def is_title(word):
    return word.lower() in TITLE_WORDS


def is_name(word, found):
    """A name has no pronoun in it and is capitalised where the line writes it."""
    pronoun = any(part.lower() in PRONOUNS for part in re.findall(r"[\w']+", word))
    return not pronoun and any(match[:1].isupper() for match in found)


def kept_clue(clue, texts):
    if not isinstance(clue, dict) or clue.get("kind") not in CLUE_KINDS or clue.get("gender") not in GENDERS:
        return False
    line, word = clue.get("line"), clue.get("word")
    if type(line) is not int or not 1 <= line <= len(texts) or not isinstance(word, str) or not bare(word):
        return False
    word = bare(word)
    found = occurrences(word, texts[line - 1].translate(APOSTROPHES))
    return bool(found) and (is_title(word) or is_name(word, found))


def kept_clues(clues, texts):
    """Keep clues whose word is really in their line and is a title word or a capitalised name."""
    return [clue for clue in clues if kept_clue(clue, texts)]


def addressee(turns, index):
    """The nearest other speaker by line distance, skipping overlapped turns; None on a tie."""
    speaker = turns[index]["speakerId"]
    others = [(abs(other - index), turn["speakerId"]) for other, turn in enumerate(turns)
              if turn["speakerId"] != speaker and not turn.get("overlap")]
    if not others:
        return None
    nearest = min(distance for distance, _ in others)
    candidates = {other for distance, other in others if distance == nearest}
    return candidates.pop() if len(candidates) == 1 else None


def clue_speaker(clue, turns):
    index = clue["line"] - 1
    return turns[index]["speakerId"] if clue["kind"] == "self" else addressee(turns, index)


def decide_from_clues(clues, turns):
    """Give a speaker a gender only when every clue pointing at them agrees."""
    votes = {}
    for clue in clues:
        if (speaker := clue_speaker(clue, turns)) is not None:
            votes.setdefault(speaker, set()).add(clue["gender"])
    return {speaker: genders.pop() for speaker, genders in votes.items() if len(genders) == 1}


def text_genders(turns):
    """Return {speakerId: gender} from clues in the words, or None when the model could not answer."""
    texts = [turn["text"] for turn in turns]
    try:
        clues = ask_for_clues(texts)
    except ValueError as error:
        logging.warning("Gender clues in the words could not be found; using the voice alone: %s", error)
        return None
    return decide_from_clues(kept_clues(clues, texts), turns)
