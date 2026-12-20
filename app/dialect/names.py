"""Give each English character name one Arabic name, so every dialect says it the same way.

A local model lists the people named in the English dialogue. Each name then gets a
real Arabic name of the same gender that starts with the same sound (Frank -> فارس),
chosen deterministically, so the same transcript always yields the same names.
The model also groups the spellings of one person's name (misheard, corrected or split
by speech-to-text); each grouped spelling that passes the checks here shares that choice.
The Arabic name is written into the English source before translation, so every
translation model carries it over instead of translating it (Barley -> "beer").
"""

import copy
from collections import Counter
import hashlib
import json
import re

# English initial sound -> (male names, female names), most familiar first.
_BY_SOUND = {
    "ch": (("شادي", "شريف"), ("شهد", "شيماء")),
    "sh": (("شادي", "شريف"), ("شهد", "شيماء")),
    "th": (("ثامر", "طارق"), ("ثريا", "تالا")),
    "a": (("أمير", "أنس", "أيمن"), ("أمل", "آية", "أسماء")),
    "b": (("بلال", "باسل", "بدر"), ("بسمة", "بيان", "بشرى")),
    "d": (("داود", "ضياء"), ("دعاء", "دانة", "ديما")),
    "e": (("عماد", "عصام"), ("إيمان", "إسراء")),
    "f": (("فارس", "فادي", "فهد"), ("فرح", "فاطمة", "فدوى")),
    "g": (("غسان", "جمال"), ("غادة", "جنى")),
    "h": (("هاني", "هشام", "حسام"), ("هالة", "هند", "هدى")),
    "i": (("إياد", "إسلام"), ("إيمان", "إلهام")),
    "j": (("جمال", "جاسم"), ("جنى", "جميلة")),
    "k": (("كريم", "كمال", "خالد"), ("كوثر", "كريمة")),
    "l": (("ليث", "لؤي"), ("ليلى", "لينا")),
    "m": (("مازن", "مراد", "محمد"), ("مريم", "منى", "مها")),
    "n": (("نبيل", "نادر", "ناصر"), ("نور", "نادية", "نجلاء")),
    "o": (("عمر", "عثمان"), ("علا", "عبير")),
    "p": (("باسل", "بلال"), ("بيان", "بسمة")),
    "q": (("قاسم", "قيس"), ("قمر", "كوثر")),
    "r": (("رامي", "رائد", "رشيد"), ("ريم", "رنا", "رهف")),
    "s": (("سامي", "سليم", "سعيد"), ("سارة", "سلمى", "سناء")),
    "t": (("طارق", "تامر", "طلال"), ("تالا", "تسنيم")),
    "u": (("عمر", "عثمان"), ("علا", "عبير")),
    "v": (("فيصل", "فراس"), ("فرح", "فدوى")),
    "w": (("وليد", "وائل", "وسيم"), ("وفاء", "وعد")),
    "x": (("زياد", "زيد"), ("زينب", "زينة")),
    "y": (("يوسف", "ياسر", "يزن"), ("ياسمين", "يارا")),
    "z": (("زياد", "زيد"), ("زينب", "زينة")),
}
_FALLBACK = (("سامي", "رامي", "كريم", "نبيل"), ("سارة", "ريم", "نور", "ليلى"))
# Forms of address and other capitalized words a model may wrongly list as names.
_NOT_NAMES = {"Mister", "Mr", "Mrs", "Ms", "Miss", "Sir", "Madam", "God", "Lord", "Doctor", "Dr",
              "Captain", "Boss", "Mom", "Dad", "Mum", "Okay", "Hey", "Yes", "No"}
NAME_PATTERN = re.compile(r"^[A-Z][a-z]+(?:-[A-Z][a-z]+)?$")
# Names that are also ordinary English words; capitalized at a sentence start they are words.
_ALSO_WORDS = {"Will", "Mark", "Rose", "Bill", "May", "June", "April", "Hope", "Grace", "Joy", "Faith",
               "Pat", "Sue", "Art", "Frank", "Jack", "Jay", "Ray", "Rich", "Lily", "Iris", "Summer",
               "Dawn", "Eve", "Max", "Penny", "Ruby", "Sky", "Rob", "Don", "Dean", "Gene", "Holly"}
# Words that follow the ordinary word, not the name, at a sentence start: "Will it rain?",
# "Will I go?", "Mark my words", "Rose to the occasion". Anything else ("Will is my friend.",
# "Rose took the key.") is the name.
_AFTER_WORD = {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my",
               "your", "his", "its", "our", "their", "the", "a", "an", "this", "that", "these", "those",
               "to", "not", "there", "all", "some", "any", "no", "every", "up", "out", "down", "on", "off",
               "someone", "anyone", "everyone", "somebody", "anybody", "everybody", "nobody", "one",
               "each", "both", "either", "neither", "such", "what", "who", "which", "anything",
               "something", "everything", "nothing"}
# Names that can also open a question as a modal verb ("Will someone answer?", "May I?").
_MODALS = {"Will", "May"}
# Verbs that make a sentence-initial name the subject even in a question ("Will is coming?").
_NAME_VERBS = {"is", "was", "has", "had", "does", "did", "said", "says", "knows", "thinks", "wants"}
# Arabic short-vowel marks, tatweel and dagger alef: ignored when checking that a name was said.
_ARABIC_MARKS = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
# One-letter Arabic prefixes a name may carry: and, so, with, for, like.
_ARABIC_PREFIX = "وفبلك"
_ARABIC_LETTER = "\u0621-\u064A"


def english_text_hash(review):
    return hashlib.sha256(json.dumps([turn["text"] for turn in review["turns"]]).encode()).hexdigest()


def _occurrences(name, text):
    """Spans where `name` is used as a name: whole word, and not a sentence-initial common word."""
    spans = []
    for match in re.finditer(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", text):
        before = text[:match.start()].rstrip()
        sentence_start = not before or before[-1] in ".!?\"“"
        rest = text[match.end():]
        following = re.match(r" ([A-Za-z']+)", rest)
        word = following.group(1).lower() if following else None
        ending = re.search(r"[.!?]", rest)
        is_question = ending is not None and ending.group() == "?"
        # "Will someone answer?": a sentence-initial modal question is the word, not the name.
        modal_question = name in _MODALS and is_question and word not in _NAME_VERBS
        used_as_word = word is not None and (word in _AFTER_WORD or modal_question)
        if name in _ALSO_WORDS and sentence_start and used_as_word:
            continue  # "Will it rain?" is a word; "Will is here.", "Will, come." and "Frank's" are names
        spans.append(match.span())
    return spans


def appears(name, text):
    return bool(_occurrences(name, text))


def _is_spoken_name(name, text):
    return NAME_PATTERN.fullmatch(name) is not None and name not in _NOT_NAMES and appears(name, text)


def _without_address(name):
    """Strip leading forms of address a model may include ("Miss Safran" -> "Safran", "Sir" -> "")."""
    words = name.split()
    while words and words[0].rstrip(".") in _NOT_NAMES:
        words.pop(0)
    return " ".join(words)


def _spoken_spellings(name, spellings, text):
    """The model's other spellings of `name` that are spoken as names and start with its sound."""
    if not isinstance(spellings, list):
        return []
    words = dict.fromkeys(_without_address(word) for word in spellings if isinstance(word, str))
    return [word for word in words if word != name and _is_spoken_name(word, text)
            and first_sound(word) == first_sound(name)]


def _unshared(found):
    """Drop each spelling that is also another person's name or spelling: it is not clearly theirs."""
    claims = Counter(word for row in found for word in {row["name"], *row["spellings"]})
    return [{**row, "spellings": [word for word in row["spellings"] if claims[word] == 1]} for row in found]


def valid_names(candidates, review):
    """Keep model-listed names, and their spellings, that are capitalized words really spoken."""
    text = "\n".join(turn["text"] for turn in review["turns"])
    found, seen = [], set()
    for row in candidates if isinstance(candidates, list) else []:
        if not isinstance(row, dict):
            continue
        name, gender = row.get("name"), row.get("gender")
        name = _without_address(name) if isinstance(name, str) else None
        if name is None or name in seen or not _is_spoken_name(name, text):
            continue
        seen.add(name)
        found.append({"name": name, "gender": "female" if gender == "female" else "male",
                      "spellings": _spoken_spellings(name, row.get("spellings"), text)})
    return _unshared(found)


def first_sound(name):
    """Return the key for the name's first sound, not its first letter (Chloe -> k, George -> j).

    Spellings of one sound share a key (Catherine and Katherine -> k, Philip and Filip -> f).
    """
    lower = name.lower()
    if lower[:3] in ("chr", "chl"):
        return "k"
    if lower.startswith(("thom", "thai")):
        return "t"
    if lower[:2] == "ph":
        return "f"
    if lower[:2] in ("ch", "sh", "th"):
        return lower[:2]
    if lower[0] == "c":
        return "s" if lower[1:2] in ("e", "i", "y") else "k"
    if lower[0] == "g" and lower[1:2] in ("e", "i", "y"):
        return "j"
    return lower[0]


def says_name(text, arabic):
    """True when `arabic` is a whole word of `text`, alone or after a one-letter prefix (وفارس)."""
    if not isinstance(text, str):
        return False
    text, arabic = _ARABIC_MARKS.sub("", text), _ARABIC_MARKS.sub("", arabic)
    pattern = rf"(?<![{_ARABIC_LETTER}])[{_ARABIC_PREFIX}]?{re.escape(arabic)}(?![{_ARABIC_LETTER}])"
    return re.search(pattern, text) is not None


def arabic_name(name, gender, taken):
    """Pick an untaken name with the same first sound, then the same first letter, then any."""
    side = 1 if gender == "female" else 0
    options = _BY_SOUND.get(first_sound(name))
    same_sound = options[side] if options else ()
    letters = {choice[0] for choice in same_sound}
    same_letter = tuple(dict.fromkeys(choice for row in _BY_SOUND.values() for choice in row[side]
                                      if choice[0] in letters))
    pool = same_sound + same_letter + _FALLBACK[side]
    return next((choice for choice in pool if choice not in taken), pool[0])


def with_overrides(found, overrides, review):
    """Add spoken reviewer names; each found name's spellings follow it unless the reviewer named one."""
    overrides = overrides or {}
    text = "\n".join(turn["text"] for turn in review["turns"])
    listed = {row["name"] for row in found}
    extra = [{"name": name, "gender": "male"} for name in overrides
             if name not in listed and NAME_PATTERN.match(name) and appears(name, text)]
    return [{"name": row["name"], "gender": row["gender"],
             "variants": [word for word in row.get("spellings", ()) if word not in overrides]}
            for row in list(found) + extra]


def choose_names(found, overrides=None):
    """Map each found name and its variants to one Arabic name; reviewer overrides win."""
    overrides = overrides or {}
    names, taken = {}, set(overrides.values())
    for row in found:
        chosen = overrides.get(row["name"]) or arabic_name(row["name"], row["gender"], taken)
        names[row["name"]] = chosen
        names.update(dict.fromkeys(row.get("variants", ()), chosen))
        taken.add(chosen)
    return names


def editable_names(people, overrides=None):
    """One Arabic name per person for the reviewer to edit; the spellings that follow it are left out."""
    names = choose_names(people, overrides)
    return {row["name"]: names[row["name"]] for row in people}


def with_arabic_names(review, names):
    """Return a copy of the review whose English text carries the Arabic names."""
    named = copy.deepcopy(review)
    for turn in named["turns"]:
        for english, arabic in sorted(names.items(), key=lambda item: -len(item[0])):
            text = turn["text"]
            for start, end in reversed(_occurrences(english, text)):
                text = text[:start] + arabic + text[end:]  # literal: no regex escapes in a name
            turn["text"] = text
    return named


def required_names(review, names):
    """Map each turn ID to the Arabic names its translation must contain."""
    required = {}
    for turn in review["turns"]:
        wanted = dict.fromkeys(arabic for english, arabic in names.items() if appears(english, turn["text"]))
        if wanted:
            required[turn["id"]] = list(wanted)
    return required


def cache_name(review):
    """The file name for the names found in this transcript; v2 answers carry each name's spellings."""
    return f"{review['sourceId']}-{english_text_hash(review)}-v2.json"


def ask_model_for_names(review, request, model):
    """Ask a local Ollama model who is named and how each name is spelled; returns raw candidate rows."""
    schema = {
        "type": "object", "required": ["names"], "additionalProperties": False,
        "properties": {"names": {"type": "array", "items": {
            "type": "object", "required": ["name", "gender", "spellings"], "additionalProperties": False,
            "properties": {"name": {"type": "string"}, "gender": {"type": "string", "enum": ["male", "female"]},
                           "spellings": {"type": "array", "items": {"type": "string"}}},
        }}},
    }
    directions = ("List each person or character named in this video dialogue once, by first name exactly as "
                  "written, with their likely gender. This dialogue was transcribed by speech-to-text, so one "
                  "person's name may be written several ways: misheard, corrected by the speaker, split into "
                  "two words, or garbled. Under spellings, give every way this person's name is written in "
                  "the dialogue, exactly as written, including the name itself. Only include a spelling when "
                  "it clearly names this same person; never include ordinary words, even capitalized ones at "
                  "the start of a sentence, or another person's name. Do not list forms of address such as "
                  "Sir or Mister, places, or ordinary words. Return an empty list when nobody is named.")
    answer = request("chat", {
        "model": model, "stream": False, "format": schema, "keep_alive": 0, "think": False,
        "options": {"temperature": 0, "seed": 17, "num_ctx": 8192, "num_predict": 1024},
        "messages": [{"role": "system", "content": directions},
                     {"role": "user", "content": "\n".join(turn["text"] for turn in review["turns"])}],
    })
    try:
        return json.loads(answer["message"]["content"])["names"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return []
