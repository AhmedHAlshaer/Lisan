"""Generate screened Arabic takes with the installed local voice runtime."""

import argparse
import logging
import os
import signal
import tempfile
import wave
from pathlib import Path
from time import perf_counter

from app.dialect.manifest import DIALECTS, read_manifest as read_adapted
from app.timing.policy import DISABLE_ENV, EXTRA_WALL_FRACTION, SIDECAR_NAME, STAGE_MARGIN_SECONDS

from .designed import (MIN_TURN_SECONDS, SAMPLE_TEXT, VARIANTS, VOICES_DIR, VOICES_FILE, load_voices, save_voices,
                       validate_genders, voice_descriptions, voices_decided)
from .cleaning import clean_references
from .conversion import ConvertToActor, says_its_line
from .generate import VOICE_NOT_MATCHED, TakeError, generate_takes, transcribe_once
from .genders import classify_speakers, dialogue_pitches, read_mono_pcm16
from .local import CACHE, VOICE_HOME, load_gender_classifier, local_models
from .phrases import Phrased
from .manifest import confirmed_lines, job_path, read_json, validate_references, write_manifest
from .references import (MIN_ACTOR_SECONDS, extract_reference_sets, join_references,
                         speakers_with_readable_references)

# A take is rejected only when the classifier is this sure it has the other gender's voice.
WRONG_GENDER_SHARE = 0.8


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("dialect", choices=DIALECTS)
    parser.add_argument("adapted", type=Path)
    references = parser.add_mutually_exclusive_group(required=True)
    references.add_argument("--references", type=Path, help="JSON array of v1 speaker references")
    references.add_argument("--source-wav", type=Path, help="Extract references from this source PCM16 WAV")
    parser.add_argument("--separated-dialogue", action="store_true", help="The source WAV is a separated dialogue stem")
    parser.add_argument("--media-end", type=float,
                        help="the video's length in seconds; the last line may run on to it (default: its cue)")
    parser.add_argument("--speaker-genders", type=Path, help="Saved JSON speaker genders ({} means unknown)")
    parser.add_argument("--stage-timeout", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--no-timing-fit", action="store_true", help="Leave screened takes unchanged")
    parser.add_argument("--provider", choices=("chatterbox", "omnivoice"), default="chatterbox")
    parser.add_argument("--output", default="voice.json", help="manifest path relative to the job directory")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--voices", choices=("actors", "designed"), default="designed",
                        help="actors: copy each original actor, with a designed voice for a speaker who has "
                             "too little clean speech; designed: a clean voice of each speaker's gender")
    parser.add_argument("--clean-references", action="store_true",
                        help="remove music and noise from the actors' samples with ClearerVoice first")
    parser.add_argument("--enhance-python", type=Path, default=VOICE_HOME / "enhance-venv/bin/python",
                        help="Python in the ClearerVoice runtime")
    parser.add_argument("--enhance-models", type=Path, default=VOICE_HOME / "clearvoice",
                        help="where ClearerVoice keeps its checkpoints")
    parser.add_argument("--convert-to-actor", action="store_true",
                        help="convert every take's voice to its actor's with Seed-VC (wording stays)")
    parser.add_argument("--seedvc-python", type=Path, default=VOICE_HOME / "seedvc-venv/bin/python",
                        help="Python in the Seed-VC runtime")
    parser.add_argument("--seed-vc", type=Path, default=VOICE_HOME / "seed-vc-src",
                        help="the Seed-VC source checkout")
    return parser


def main():
    stage_started = perf_counter()
    logging.basicConfig()
    logging.getLogger("app.timing").setLevel(logging.INFO)
    parser = make_parser()
    args = parser.parse_args()
    try:
        review = read_json(args.review)
        adapted = read_adapted(args.adapted, review, args.dialect)
        output = job_path(args.job_dir, args.output)
        confirmed_lines(adapted, review, args.dialect)
        if args.references:
            references, alternates = read_json(args.references), []
        else:
            references, alternates = extract_reference_sets(args.job_dir, args.source_wav, review, count=2)
        too_little = set()
        # The actors' samples are used when copying them, and as the target of a conversion.
        uses_actors = args.voices == "actors" or args.convert_to_actor
        if uses_actors and args.source_wav:
            references, clean_seconds = join_references(args.job_dir, args.source_wav, review, references)
            if args.voices == "actors":
                too_little = {speaker for speaker, seconds in clean_seconds.items()
                              if seconds < MIN_ACTOR_SECONDS}
        paths = validate_references(references, review, args.job_dir)
        alternate_paths = validate_references(alternates, review, args.job_dir)
        inputs = [args.review, args.adapted, args.references, args.source_wav, args.speaker_genders,
                  *paths.values(), *alternate_paths.values()]
        if any(output.resolve() == path.resolve() for path in inputs if path is not None):
            raise ValueError("Choose an output path separate from the voice inputs.")
        if not timing_disabled(args) and output.resolve() == (args.job_dir / SIDECAR_NAME).resolve():
            raise ValueError(f"{SIDECAR_NAME} is reserved for timing fit.")
        reserved = [args.job_dir / VOICES_FILE, args.job_dir / VOICES_DIR]
        if any(path.resolve() == spot.resolve() or path.resolve().is_relative_to(spot.resolve())
               for path in [output, *(p for p in inputs if p is not None)] for spot in reserved):
            raise ValueError(f"{VOICES_FILE} and {VOICES_DIR}/ are kept for designed voices; "
                             "choose other paths.")
        try:
            provider, transcribe = local_models(args.cache, args.checkpoint, args.provider, dialect=args.dialect)
        except (ImportError, OSError, RuntimeError, ValueError):
            parser.exit(1, "Could not load the local voice model and speech recognizer. Check the voice runtime and model cache.\n")
        transcribe = transcribe_once(transcribe)  # a converted take is checked, then screened
        provider = Phrased(provider)  # below conversion, so a hesitant line's phrases convert as one take
        media_end = args.media_end
        genders = saved_genders(args.speaker_genders, review)
        classify = None
        if args.voices == "actors" and args.source_wav is not None and genders != {}:
            classify = optional_classifier(args.cache)
            if genders is None:
                # Standalone invocations without a cache still classify once for both uses.
                genders = source_genders(args.source_wav, review, classify, separated_dialogue=args.separated_dialogue)
        missing_references = set()
        if hasattr(provider, "design"):
            missing_references = ({turn["speakerId"] for turn in review["turns"]}
                                  - speakers_with_readable_references(paths, alternate_paths))
        only = None if args.voices == "designed" else too_little | missing_references
        if args.source_wav is None:
            only = missing_references
        voices = designed_voices(args, review, provider, genders=genders, missing_references=missing_references,
                                 only=only)
        if not hasattr(provider, "use_voices"):
            voices = {}
        if voices:
            provider.use_voices(voices)
        if args.clean_references and uses_actors:
            # A designed voice needs no actor sample, unless conversion turns it into its actor.
            references, alternates = clean_references([references, alternates], args.job_dir,
                                                      args.enhance_python, args.enhance_models,
                                                      skip=() if args.convert_to_actor else set(voices))
            validate_references(references, review, args.job_dir)
            validate_references(alternates, review, args.job_dir)
        matches_voice = None
        if classify is not None and genders:
            matches_voice = voice_check(args.source_wav, review, classify, skip=set(voices), genders=genders)
        converter = None
        if args.convert_to_actor:
            try:
                converter = provider = ConvertToActor(provider, args.seedvc_python, args.seed_vc,
                                                      job_path(args.job_dir, "conversion.log"),
                                                      keeps_words=says_its_line(transcribe))
            except (OSError, RuntimeError) as error:
                print(f"Voice conversion unavailable ({error}); unconverted takes will be marked voice not matched.")
        enabled = not timing_disabled(args)
        retake_inputs = {} if enabled else None
        try:
            generation_started = perf_counter()
            manifest = generate_takes(args.job_dir, review, args.dialect, adapted, references, provider,
                                      transcribe, alternate_references=alternates,
                                      voiced_speakers=set(voices), matches_voice=matches_voice,
                                      conversion_unavailable=args.convert_to_actor and converter is None,
                                      retake_inputs=retake_inputs, media_end=media_end)
            screened_at = perf_counter()
            first_pass = screened_at - stage_started
            managed = args.stage_timeout is not None
            sidecar_path = output.with_name(SIDECAR_NAME) if managed else None
            if manifest["failures"] and not manifest["takes"] and enabled:
                # Nothing to fit, but every failed line is still reported unresolved.
                manifest = fit_screened_takes(args.job_dir, review, manifest, sidecar_path=sidecar_path,
                                              media_end=media_end, adapted=adapted)
            if manifest["takes"] and enabled:
                if managed:
                    # The parent can recover this even if inference never returns to Python.
                    write_manifest(output.with_name("screened.json"), manifest, review,
                                   args.dialect, adapted, args.job_dir)
                elapsed = perf_counter() - stage_started
                allowance = fit_allowance(first_pass, args.stage_timeout, elapsed)
                if allowance > 0:
                    screened_lines = len(manifest["takes"]) + len(manifest["failures"])
                    manifest = fit_screened_takes(
                        args.job_dir, review, manifest, provider=provider, transcribe=transcribe,
                        matches_voice=matches_voice, inputs=retake_inputs, first_pass=first_pass,
                        deadline=stage_started + elapsed + allowance, hard_stop=managed,
                        folder=args.job_dir / ("timing-" + output.parent.name) if managed else None,
                        sidecar_path=sidecar_path,
                        designed_without_conversion=frozenset(voices) if converter is None else frozenset(),
                        initial_take_seconds=(screened_at - generation_started) / screened_lines,
                        media_end=media_end, adapted=adapted)
        finally:
            if converter is not None:
                converter.close()
        write_manifest(output, manifest, review, args.dialect, adapted, args.job_dir)
    except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError) as error:
        parser.exit(1, f"{error}\n")
    unmatched = sum(VOICE_NOT_MATCHED in take["checks"] for take in manifest["takes"])
    print(f"{len(manifest['takes'])} accepted, {len(manifest['failures'])} need attention, "
          f"{unmatched} voice not matched.")


def timing_disabled(args):
    return args.no_timing_fit or os.environ.get(DISABLE_ENV) == "1"


def fit_allowance(first_pass, stage_timeout, elapsed):
    limit = EXTRA_WALL_FRACTION * first_pass
    if stage_timeout is not None:
        limit = min(limit, stage_timeout - elapsed - STAGE_MARGIN_SECONDS)
    return max(0, limit)


class FitDeadline(BaseException):
    """Bypass provider and per-line exception handlers."""

    def __init__(self):
        super().__init__("deadline reached")


def interrupt_fit(_signal, _frame):
    raise FitDeadline()


def fit_screened_takes(job, review, manifest, *, provider=None, transcribe=None, matches_voice=None,
                       inputs=None, first_pass=0, deadline=None, hard_stop=False, folder=None,
                       sidecar_path=None, designed_without_conversion=frozenset(), initial_take_seconds=0,
                       media_end=None, adapted=None):
    previous = None
    try:
        if deadline is not None:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return manifest
            # In the managed process, the kernel stops even a native model call that
            # never yields to a Python signal handler. dub_jobs reads the checkpoint.
            previous = signal.signal(signal.SIGALRM, signal.SIG_DFL if hard_stop else interrupt_fit)
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, deadline - perf_counter()))
        from app.timing.fit import fit_timing
        from app.timing.retake import Voice

        voice = (Voice(provider, transcribe, matches_voice, manifest["dialect"], inputs,
                       designed_without_conversion) if inputs else None)
        return fit_timing(job, review, manifest, voice=voice, first_pass=first_pass, deadline=deadline,
                          folder=folder, sidecar_path=sidecar_path, initial_take_seconds=initial_take_seconds,
                          media_end=media_end, adapted=adapted)
    except (FitDeadline, Exception) as error:  # an optional fit must not stop the dub
        logging.warning("Timing fit unavailable (%s); keeping screened takes.", error)
        return manifest
    finally:
        if previous is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def saved_genders(path, review):
    if path is None:
        return None  # standalone voice CLI: no cache was supplied
    try:
        return validate_genders(read_json(path), review)
    except (OSError, ValueError) as error:
        logging.warning("Could not read saved speaker genders; using unknown genders: %s", error)
        return {}


def optional_classifier(cache):
    try:
        return load_gender_classifier(cache)
    except Exception as error:  # an optional model must not stop voice generation
        logging.warning("Gender classifier unavailable: %s", error)
        return None


def source_genders(source_wav, review, classify, *, separated_dialogue=False):
    if classify is None:
        return {}
    try:
        return classify_speakers(source_wav, review, classify, separated_dialogue=separated_dialogue)
    except Exception as error:  # allow the dub to proceed with copied actors
        logging.warning("Speaker genders could not be found: %s", error)
        return {}


def designed_voices(args, review, provider, *, only=None, classify=None, genders=None, missing_references=()):
    """Return this job's voices, settling them on the first pass.

    The first pass decides once for the whole job: designed voices when the provider can
    design them, otherwise {} (copy every actor). With `only`, just those speakers (the
    ones with too little clean speech to copy) are designed and everyone else copies
    their actor. Later passes, including the fallback model, reuse that decision, so a
    speaker never changes voice mid-dub. A speaker whose gender cannot be judged keeps
    the copied actor voice when a readable reference exists and defaults to male otherwise.
    """
    if voices_decided(args.job_dir):
        return load_voices(args.job_dir)
    if only is not None and not only:
        return settle(args.job_dir, {})
    if not hasattr(provider, "design") or (args.source_wav is None and not missing_references):
        return settle(args.job_dir, {})
    if genders is None:
        genders = {}
        if args.source_wav is not None:
            genders = source_genders(args.source_wav, review, classify or optional_classifier(args.cache),
                                     separated_dialogue=getattr(args, "separated_dialogue", False))
    genders = {**dict.fromkeys(missing_references, "male"), **genders}
    if only is not None:
        genders = {speaker: gender for speaker, gender in genders.items() if speaker in only}
    if not genders:
        return settle(args.job_dir, {})
    (Path(args.job_dir) / VOICES_DIR).mkdir(exist_ok=True)
    # A fresh folder per design pass, so no existing sample is ever overwritten.
    folder = Path(tempfile.mkdtemp(prefix="pass-", dir=Path(args.job_dir) / VOICES_DIR))
    try:
        pitches = (dialogue_pitches(args.source_wav, review)
                   if args.source_wav is not None and getattr(args, "separated_dialogue", False) else {})
    except (OSError, ValueError, wave.Error, EOFError) as error:
        logging.warning("Actor pitch could not be measured: %s", error)
        pitches = {}
    saved = {}
    descriptions = voice_descriptions(genders, review["turns"], pitches)
    # A speaker without a reference still needs a sample when all distinct styles are used.
    for speaker in sorted(set(missing_references).intersection(genders).difference(descriptions)):
        descriptions[speaker] = VARIANTS[genders[speaker]][0]
    for index, (speaker, description) in enumerate(descriptions.items()):
        path = folder / f"voice-{index + 1}.wav"
        try:
            provider.design(description, SAMPLE_TEXT, args.dialect, path, seed=1000 + index)
        except TakeError:
            continue  # this speaker keeps the copied actor voice
        saved[speaker] = {"audioPath": path.relative_to(args.job_dir).as_posix(), "text": SAMPLE_TEXT,
                          "description": description, "gender": description.split(",", 1)[0]}
    return settle(args.job_dir, saved)


def voice_check(source_wav, review, classify, *, skip=(), genders=None):
    """Return matches(path, speakerId): False when a take clearly has the other gender's voice.

    Each speaker's expected gender comes from their own turns. Speakers nobody can judge,
    speakers in `skip` (designed voices already have the right gender), takes too short
    to judge and unsure verdicts all pass.
    """
    if genders is None:
        genders = source_genders(source_wav, review, classify)

    def matches(path, speaker):
        if speaker in skip or speaker not in genders:
            return True
        samples, take_rate = read_mono_pcm16(path)
        if len(samples) < MIN_TURN_SECONDS * take_rate:
            return True
        other = "female" if genders[speaker] == "male" else "male"
        try:
            return float((classify(samples, take_rate) or {}).get(other, 0.0)) < WRONG_GENDER_SHARE
        except Exception as error:  # this check is optional when the classifier cannot judge a take
            logging.warning("Voice gender check unavailable: %s", error)
            return True

    return matches


def settle(job_dir, voices):
    """Save this pass's decision unless another pass already did; return the job's voices."""
    try:
        save_voices(job_dir, voices)
    except FileExistsError:
        pass  # another pass settled first; its voices win
    return load_voices(job_dir)


if __name__ == "__main__":
    main()
