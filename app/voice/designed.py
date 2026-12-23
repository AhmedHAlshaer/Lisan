"""Give every speaker a clean designed voice of their own gender instead of copying the actor.

Copying an actor from a few seconds of separated dialogue gave muffled, odd voices.
OmniVoice can design a voice from a description, so each speaker gets one designed
sample (right gender, varied age and pitch) and every line is spoken from it.
"""

import json
import os
import tempfile
from pathlib import Path

# OmniVoice voice-design ages and pitches, most natural for a lead first.
_STYLES = {
    "male": [("middle-aged", "low"), ("young adult", "moderate"), ("elderly", "low"), ("young adult", "low"),
             ("middle-aged", "moderate"), ("elderly", "moderate"), ("young adult", "high"),
             ("middle-aged", "very low"), ("elderly", "very low")],
    "female": [("young adult", "moderate"), ("middle-aged", "moderate"), ("young adult", "high"),
               ("elderly", "moderate"), ("middle-aged", "low"), ("young adult", "low"), ("middle-aged", "high"),
               ("elderly", "low"), ("elderly", "high")],
}
_PITCH_ORDER = ("very low", "low", "moderate", "high")
# Every description differs, so no two speakers of one gender share one.
VARIANTS = {gender: tuple(f"{gender}, {age}, {pitch} pitch" for age, pitch in styles)
            for gender, styles in _STYLES.items()}
FEMALE_OVERRIDE_HZ = 200
MALE_OVERRIDE_HZ = 135
PITCH_BANDS_HZ = {"male": (105, 155), "female": (185, 235)}


def design_gender(label, pitch):
    if pitch is not None and pitch > FEMALE_OVERRIDE_HZ:
        return "female"
    if pitch is not None and pitch < MALE_OVERRIDE_HZ:
        return "male"
    return label


def pitch_band(gender, pitch):
    low, high = PITCH_BANDS_HZ[gender]
    return "low" if pitch < low else "high" if pitch > high else "moderate"


# A gender is chosen only when at least this share of the weighted vote agrees.
MIN_GENDER_SHARE = 0.65
# A dialect-neutral greeting long enough (about 5 s) to carry a voice.
SAMPLE_TEXT = "أهلاً وسهلاً، كيف حالك اليوم؟ إن شاء الله تكون بخير وكل أمورك طيبة."
MIN_TURN_SECONDS = 0.5
VOICES_FILE = "designed-voices.json"
VOICES_DIR = "designed-voices"


def validate_genders(genders, review):
    speakers = {turn["speakerId"] for turn in review["turns"]}
    if (not isinstance(genders, dict) or not genders.keys() <= speakers
            or any(gender not in ("male", "female") for gender in genders.values())):
        raise ValueError("Invalid speaker genders for this transcript.")
    return genders


def speaker_gender_shares(signal, rate, turns, classify):
    """Return each speaker's duration-weighted classifier probabilities.

    Overlapping turns (another voice may be louder) and turns too short to judge do not vote.
    """
    votes = {}
    for turn in turns:
        seconds = turn["end"] - turn["start"]
        samples = signal[round(turn["start"] * rate):round(turn["end"] * rate)]
        if turn.get("overlap") or seconds < MIN_TURN_SECONDS or len(samples) < MIN_TURN_SECONDS * rate:
            continue
        scores = classify(samples, rate) or {}
        tally = votes.setdefault(turn["speakerId"], {"male": 0.0, "female": 0.0})
        for label in tally:
            tally[label] += max(0.0, float(scores.get(label, 0.0))) * seconds
    return {speaker: {label: score / total for label, score in tally.items()}
            for speaker, tally in votes.items() if (total := sum(tally.values())) > 0}


def gender_vote(shares, minimum):
    if shares:
        winner = max(shares, key=shares.get)
        if shares[winner] >= minimum:
            return winner
    return None


def speaker_genders(signal, rate, turns, classify):
    """Return only decisive labels; leave other speakers to their copied actor voice."""
    shares = speaker_gender_shares(signal, rate, turns, classify)
    return {speaker: label for speaker, scores in shares.items()
            if (label := gender_vote(scores, MIN_GENDER_SHARE)) is not None}


def voice_descriptions(genders, turns, pitches=None):
    """Give each speaker a distinct description; whoever talks most gets their gender's first.

    Speakers beyond the available descriptions are left out and keep their copied actor voice.
    """
    talk = {}
    for turn in turns:
        talk[turn["speakerId"]] = talk.get(turn["speakerId"], 0.0) + turn["end"] - turn["start"]
    pitches = pitches or {}
    unused = {gender: list(variants) for gender, variants in VARIANTS.items()}
    descriptions = {}
    for speaker in sorted(genders, key=lambda s: (-talk.get(s, 0.0), s)):
        pitch = pitches.get(speaker)
        gender = genders[speaker]
        choices = unused[gender]
        if not choices:
            continue
        choice = choices[0]
        if pitch is not None:
            preferred = _PITCH_ORDER.index(pitch_band(gender, pitch))
            bands = sorted(_PITCH_ORDER, key=lambda band: abs(_PITCH_ORDER.index(band) - preferred))
            choice = next(variant for band in bands for variant in choices if variant.endswith(f", {band} pitch"))
        descriptions[speaker] = choice
        choices.remove(choice)
    return descriptions


def voices_decided(job_dir):
    """True once a pass has settled this job's voices, even as "copy every actor" ({})."""
    return (Path(job_dir) / VOICES_FILE).exists()


def save_voices(job_dir, voices):
    """Record {speakerId: {"audioPath", "text", "description", "gender"}} for later passes.

    Written once per job, complete or not at all, and never over an existing file: a pass
    that loses a race to another raises FileExistsError and must use the saved voices.
    """
    target = Path(job_dir) / VOICES_FILE
    descriptor, partial = tempfile.mkstemp(prefix=f".{VOICES_FILE}.", dir=job_dir)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps(voices, ensure_ascii=False, indent=1))
        os.link(partial, target)  # fails if the file exists; never replaces it
    finally:
        os.unlink(partial)


def load_voices(job_dir):
    """Return the designed voices a previous pass saved, with paths inside the job, or {}."""
    root = Path(job_dir).resolve()
    try:
        voices = json.loads((root / VOICES_FILE).read_text())
    except (OSError, ValueError):
        return {}
    result = {}
    for speaker, voice in voices.items() if isinstance(voices, dict) else ():
        try:
            path = (root / voice["audioPath"]).resolve()
            if path.is_relative_to(root) and path.is_file() and isinstance(voice["text"], str):
                result[speaker] = dict(voice, path=path)
        except (KeyError, TypeError):
            continue
    return result
