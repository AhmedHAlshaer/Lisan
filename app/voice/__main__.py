"""Generate screened Arabic takes with the installed local voice runtime."""

import argparse
import tempfile
import wave
from pathlib import Path

from app.dialect.manifest import DIALECTS, read_manifest as read_adapted

from .designed import (SAMPLE_TEXT, VOICES_DIR, VOICES_FILE, load_voices, save_voices, speaker_genders,
                       voice_descriptions, voices_decided)
from .generate import TakeError, generate_takes
from .local import CACHE, load_gender_classifier, local_models
from .manifest import confirmed_lines, job_path, read_json, validate_references, write_manifest
from .references import extract_reference_sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("dialect", choices=DIALECTS)
    parser.add_argument("adapted", type=Path)
    references = parser.add_mutually_exclusive_group(required=True)
    references.add_argument("--references", type=Path, help="JSON array of v1 speaker references")
    references.add_argument("--source-wav", type=Path, help="Extract references from this source PCM16 WAV")
    parser.add_argument("--provider", choices=("chatterbox", "omnivoice"), default="chatterbox")
    parser.add_argument("--output", default="voice.json", help="manifest path relative to the job directory")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--voices", choices=("designed", "actors"), default="designed",
                        help="designed: a clean voice of each speaker's gender; actors: copy the source voices")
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
        paths = validate_references(references, review, args.job_dir)
        alternate_paths = validate_references(alternates, review, args.job_dir)
        inputs = [args.review, args.adapted, args.references, args.source_wav,
                  *paths.values(), *alternate_paths.values()]
        if any(output.resolve() == path.resolve() for path in inputs if path is not None):
            raise ValueError("Choose an output path separate from the voice inputs.")
        if args.voices == "designed":
            reserved = [args.job_dir / VOICES_FILE, args.job_dir / VOICES_DIR]
            if any(path.resolve() == spot.resolve() or path.resolve().is_relative_to(spot.resolve())
                   for path in [output, *(p for p in inputs if p is not None)] for spot in reserved):
                raise ValueError(f"{VOICES_FILE} and {VOICES_DIR}/ are kept for designed voices; "
                                 "choose other paths.")
        try:
            provider, transcribe = local_models(args.cache, args.checkpoint, args.provider)
        except (ImportError, OSError, RuntimeError, ValueError):
            parser.exit(1, "Could not load local Lahgtna and the speech recognizer (Cohere Transcribe Arabic or Whisper). Check the voice runtime and model cache.\n")
        if args.voices == "designed":
            voices = designed_voices(args, review, provider)
            if voices and hasattr(provider, "use_voices"):
                provider.use_voices(voices)
        manifest = generate_takes(args.job_dir, review, args.dialect, adapted, references, provider,
                                  transcribe, alternate_references=alternates)
        write_manifest(output, manifest, review, args.dialect, adapted, args.job_dir)
    except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{len(manifest['takes'])} accepted, {len(manifest['failures'])} need attention.")


def read_mono_pcm16(path):
    """Return (samples as floats in [-1, 1], rate) from the mono PCM16 source timeline."""
    from array import array

    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError("Designed voices need the source timeline as mono PCM16 WAV.")
        samples = array("h", stream.readframes(stream.getnframes()))
        return [value / 32768 for value in samples], stream.getframerate()


def designed_voices(args, review, provider):
    """Return this job's voices, settling them on the first pass.

    The first pass decides once for the whole job: designed voices when the provider can
    design them, otherwise {} (copy every actor). Later passes, including the fallback
    model, reuse that decision, so a speaker never changes voice mid-dub. A speaker whose
    gender cannot be judged keeps the copied actor voice, so a designed voice never has
    the wrong gender.
    """
    if voices_decided(args.job_dir):
        return load_voices(args.job_dir)
    classify = None
    if hasattr(provider, "design") and args.source_wav is not None:
        classify = load_gender_classifier(args.cache)
    if classify is None:
        return settle(args.job_dir, {})
    signal, rate = read_mono_pcm16(args.source_wav)
    genders = speaker_genders(signal, rate, review["turns"], classify)
    (Path(args.job_dir) / VOICES_DIR).mkdir(exist_ok=True)
    # A fresh folder per design pass, so no existing sample is ever overwritten.
    folder = Path(tempfile.mkdtemp(prefix="pass-", dir=Path(args.job_dir) / VOICES_DIR))
    saved = {}
    for index, (speaker, description) in enumerate(voice_descriptions(genders, review["turns"]).items()):
        path = folder / f"voice-{index + 1}.wav"
        try:
            provider.design(description, SAMPLE_TEXT, args.dialect, path, seed=1000 + index)
        except TakeError:
            continue  # this speaker keeps the copied actor voice
        saved[speaker] = {"audioPath": path.relative_to(args.job_dir).as_posix(), "text": SAMPLE_TEXT,
                          "description": description, "gender": genders[speaker]}
    return settle(args.job_dir, saved)


def settle(job_dir, voices):
    """Save this pass's decision unless another pass already did; return the job's voices."""
    try:
        save_voices(job_dir, voices)
    except FileExistsError:
        pass  # another pass settled first; its voices win
    return load_voices(job_dir)


if __name__ == "__main__":
    main()
