"""Local voice providers and take screening (Cohere Transcribe Arabic, else Whisper)."""

import logging
import os
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from tools.take_selection import OMNIVOICE_PADDING_SECONDS, StopReason, generation_stop

from app.timing.policy import TARGET_SPEECH_KEY

from .generate import EXPORT_RATE, Strategy, TakeError, cue_frames

VOICE_HOME = Path.home() / "Library/Application Support/Language Converter/Voice Test"
CACHE = VOICE_HOME / "hf-cache"
CHATTERBOX = ("hub/models--oddadmix--lahgtna-chatterbox-v1/snapshots/"
              "6b37e50d1952f07306dc9ff3f3d4ff4ddaf32541")
OMNIVOICE = ("hub/models--oddadmix--lahgtna-omnivoice-v2/snapshots/"
             "55c38a613e316499829eef60b006edc6da9499e2")
REPLICA_HARF_EG = ("hub/models--tokenaii--Replica-Harf-EG/snapshots/"
                   "85ea014605425bb41a9936e07909dc9118005565")
REPLICA_HARF_EG_FILES = ("config.json", "inference_config.json", "chat_template.jinja",
                         "tokenizer.json", "tokenizer_config.json", "model.safetensors")
AUDIO_TOKENIZER = ("hub/models--eustlb--higgs-audio-v2-tokenizer/snapshots/"
                   "0e3a9177c2991016b8e5e17d23aa474ee665bef2")
COHERE = "CohereLabs/cohere-transcribe-arabic-07-2026"
# Cohere marks silence and noise with tags such as @@@فراغ; music comes back as a note sign.
_NON_SPEECH = re.compile(r"@@@\S*|[♪♫]")
LANGUAGES = {"palestinian": "he", "egyptian": "ms", "saudi": "sv"}
ALIGNMENT_LOG = "chatterbox.models.t3.inference.alignment_stream_analyzer"
_INFERENCE_LOCK = Lock()


class ForcedStop(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.guard = None

    def emit(self, record):
        message = record.getMessage()
        if "forcing EOS token" in message:
            if "alignment_repetition=tensor(True)" in message or "token_repetition=True" in message:
                self.guard = StopReason.REPETITION_GUARD
            elif self.guard is None:
                self.guard = StopReason.TAIL_GUARD


NATURAL_LEAD_SECONDS = 0.35  # Allow for the start and release of the line.
NATURAL_CHARS_PER_SECOND = 13  # Preserve the existing pace for longer scripts.
SYLLABLE_SECONDS = 0.28  # Give short Arabic syllables time to articulate.
HEAVY_SYLLABLE_EXTRA = 0.35  # Long vowels, tanween and gemination take extra time.
SHORT_LINE_FLOOR_LIMIT = 1.5  # Don't change normal pacing once the character budget reaches this.
CUT_RETRY_SECONDS = 0.25  # Give a clipped syllable room to finish on each retry.
FIT_CUE_SCALES = (0.95, 0.9)  # Leave headroom for decoder frame rounding on overruns.
_ARABIC_WORD = re.compile(r"[ء-غف-يٱ][ء-غف-يٱً-ْٰ]*")  # Arabic letters plus vowel marks.


class RejectedStop(Exception):
    def __init__(self, reason):
        self.reason = reason


def chatterbox_settings(line, strategy):
    """Return the token budget, temperature and repetition penalty for one attempt."""
    budget = round(25 * max(7, (line["end"] - line["start"]) * 2 + 0.75))
    if strategy is Strategy.FIT_CUE:
        budget = min(budget, max(12, round(25 * line.get(TARGET_SPEECH_KEY, cue_frames(line) / EXPORT_RATE)) + 8))
    temperature = 0.64 if strategy is Strategy.DEFAULT else 0.54
    repetition_penalty = 2.8 if strategy is Strategy.STABLE_DECODE else 2.55
    return budget, temperature, repetition_penalty


def _syllable_units(word):
    """Approximate nuclei in partly vocalized Arabic, not a pronunciation dictionary."""
    letters = [c for c in word if not unicodedata.combining(c)]
    short = sum(c in "ًٌٍَُِ" for c in word)
    vowel_letters = "اأإآٱويى"
    long = word.count("ٰ")
    for i, c in enumerate(letters[1:], 1):
        if c in "اىآ" or (c in "وي" and letters[i - 1] not in vowel_letters
                           and (i + 1 == len(letters) or letters[i + 1] not in vowel_letters)):
            long += 1
    heavy = long + sum(c in "ًٌٍّ" for c in word)
    # Unwritten short vowels are common; budget roughly one nucleus per three letters.
    nuclei = max((len(letters) + 2) // 3, short, long)
    # Closed consonant-heavy spellings often hide a second short vowel in speech.
    if not short and not long and len(letters) >= 3:
        nuclei = max(nuclei, 2)
    return nuclei + HEAVY_SYLLABLE_EXTRA * heavy


def syllable_floor(text):
    units = sum(_syllable_units(word) for word in _ARABIC_WORD.findall(unicodedata.normalize("NFC", text)))
    return min(SHORT_LINE_FLOOR_LIMIT, NATURAL_LEAD_SECONDS + SYLLABLE_SECONDS * units) if units else 0.0


def natural_seconds(text):
    """Estimate unhurried spoken length without making short lines fill long cues."""
    return max(syllable_floor(text), NATURAL_LEAD_SECONDS + len(text.strip()) / NATURAL_CHARS_PER_SECOND)


def omnivoice_duration(line, requested):
    """Clamp any requested speech duration (including a timing retake) to the same bounds."""
    room = max(0.0, cue_frames(line) / EXPORT_RATE - 2 * OMNIVOICE_PADDING_SECONDS)
    return min(room, max(syllable_floor(line["text"]), requested))


def omnivoice_options(line, attempt, strategy):
    """Return OmniVoice generation options for one attempt."""
    target = omnivoice_duration(line, natural_seconds(line["text"]))
    options = {"num_step": 32, "duration": target}
    if strategy is Strategy.FIT_CUE:
        scale = FIT_CUE_SCALES[0 if attempt == 2 else 1]
        options["duration"] = omnivoice_duration(line, line.get(TARGET_SPEECH_KEY, target * scale))
    elif strategy is Strategy.EXTEND_ENDING:
        options.update(num_step=40, duration=omnivoice_duration(line, target + (attempt - 1) * CUT_RETRY_SECONDS))
    elif strategy is Strategy.CLEAR_SPEECH:
        # Unforced pacing can loop for many seconds; keep an estimated natural length.
        options.update(num_step=40)
    elif strategy is Strategy.STABLE_DECODE:
        options.update(num_step=40, position_temperature=2.0)
    return options


class Chatterbox:
    name = "lahgtna-chatterbox-v1"

    def __init__(self, checkpoint):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        import numpy
        import soundfile
        import torch

        self.numpy, self.soundfile, self.torch = numpy, soundfile, torch
        self.model = ChatterboxMultilingualTTS.from_local(Path(checkpoint), "cpu")
        self.conditions = {}
        self.voices = {}

    def use_voices(self, voices):
        """Speak each listed speaker from their designed sample instead of the actor clip."""
        self.voices = dict(voices)

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        model = self.model
        voice = self.voices.get(line.get("speakerId"))
        if voice is not None:
            reference = voice["path"]
        # This hook sees raw sampling output before Chatterbox filters special tokens.
        handler = ForcedStop()
        logger = logging.getLogger(ALIGNMENT_LOG)
        budget, temperature, repetition_penalty = chatterbox_settings(line, strategy)
        speech_limit = model.s3gen.flow.input_embedding.num_embeddings

        with _INFERENCE_LOCK:
            if not model.t3.hp.is_multilingual or logger.disabled or logger.manager.disable >= logging.WARNING:
                raise TakeError("alignment_guard_unavailable")
            level = logger.level
            inference = model.t3.inference

            def bounded(*args, **kwargs):
                limit = min(budget, kwargs["max_new_tokens"])
                kwargs["max_new_tokens"] = limit
                tokens = inference(*args, **kwargs)
                count = tokens.shape[-1]
                stop = generation_stop(token_count=count, token_limit=limit,
                                       eos=bool(count and tokens[0, -1].item() == model.t3.hp.stop_speech_token),
                                       guard=handler.guard)
                if stop is not StopReason.COMPLETE:
                    raise RejectedStop(stop)
                speech = tokens[0, :-1]
                if speech.numel() == 0 or ((speech < 0) | (speech >= speech_limit)).any().item():
                    raise TakeError("invalid_generated_tokens")
                return tokens

            model.t3.inference = bounded
            logger.setLevel(logging.WARNING)
            logger.addHandler(handler)
            try:
                with self.torch.random.fork_rng(devices=[]):
                    self.torch.default_generator.manual_seed(7247 + 500 * attempt)
                    if reference not in self.conditions:
                        model.prepare_conditionals(str(reference), exaggeration=0.44)
                        self.conditions[reference] = model.conds
                    model.conds = self.conditions[reference]
                    signal = model.generate(
                        line["text"], language_id=LANGUAGES[dialect], exaggeration=0.44,
                        cfg_weight=0.48, temperature=temperature, repetition_penalty=repetition_penalty, top_p=0.93,
                    ).detach().cpu().numpy().reshape(-1)
            except RejectedStop as failure:
                return failure.reason
            except (ValueError, IndexError, RuntimeError, TypeError, OSError):
                raise TakeError("local_synthesis_error") from None
            finally:
                logger.removeHandler(handler)
                logger.setLevel(level)
                model.t3.inference = inference

        if not self.numpy.isfinite(signal).all() or signal.size == 0:
            raise TakeError("invalid_generated_audio")
        self.soundfile.write(path, signal, model.sr, subtype="PCM_16")
        return StopReason.COMPLETE


class Whisper:
    def __init__(self, cache):
        import numpy
        import soundfile
        from scipy.signal import resample_poly
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        self.numpy, self.soundfile, self.resample = numpy, soundfile, resample_poly
        options = {"cache_dir": str(Path(cache) / "hub"), "local_files_only": True}
        checkpoint = "openai/whisper-base"
        processor = AutoProcessor.from_pretrained(checkpoint, **options)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            checkpoint, use_safetensors=True, attn_implementation="eager", **options,
        )
        self.recognize = pipeline("automatic-speech-recognition", model=model,
                                  tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor,
                                  device=-1)

    def __call__(self, path):
        return self.transcribe(path, "arabic")

    def transcribe(self, path, language):
        try:
            signal, rate = self.soundfile.read(path, dtype="float32")
            divisor = self.numpy.gcd(rate, 16000)
            signal = self.resample(signal, 16000 // divisor, rate // divisor)
            result = self.recognize(
                {"raw": signal, "sampling_rate": 16000},
                return_timestamps=True if len(signal) > 30 * 16000 else None,
                generate_kwargs={"language": language, "task": "transcribe", "num_beams": 2},
            )
            return result["text"]
        except (ValueError, RuntimeError, OSError):
            raise TakeError("local_transcription_error") from None


def spoken_text(text):
    """Drop Cohere's silence, noise and music tags so they never count as words."""
    return " ".join(_NON_SPEECH.sub(" ", text).split())


class CohereArabic:
    """Cohere Transcribe Arabic: reads dialect speech well and is fast on the Mac GPU."""

    languages = {"arabic": "ar", "english": "en"}

    def __init__(self, cache):
        import numpy
        import soundfile
        import torch
        import transformers
        from scipy.signal import resample_poly

        if not hasattr(transformers, "CohereAsrForConditionalGeneration"):
            raise ImportError(f"transformers {transformers.__version__} lacks Cohere ASR")
        self.numpy, self.soundfile, self.resample, self.torch = numpy, soundfile, resample_poly, torch
        options = {"cache_dir": str(Path(cache) / "hub"), "local_files_only": True}
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = transformers.AutoProcessor.from_pretrained(COHERE, **options)
        self.model = transformers.CohereAsrForConditionalGeneration.from_pretrained(
            COHERE, dtype=torch.float16 if device == "mps" else torch.float32, **options,
        ).to(device).eval()

    def __call__(self, path):
        return self.transcribe(path, "arabic")

    def transcribe(self, path, language):
        try:
            signal, rate = self.soundfile.read(path, dtype="float32")
            if signal.ndim > 1:
                signal = signal.mean(axis=1)
            divisor = self.numpy.gcd(rate, 16000)
            signal = self.resample(signal, 16000 // divisor, rate // divisor).astype("float32")
            inputs = self.processor(signal, sampling_rate=16000, return_tensors="pt",
                                    language=self.languages[language])
            chunks = inputs.get("audio_chunk_index")
            inputs.to(self.model.device, dtype=self.model.dtype)
            with self.torch.no_grad():
                output = self.model.generate(**inputs, max_new_tokens=256)
            options = {"audio_chunk_index": chunks, "language": self.languages[language]} if chunks is not None else {}
            text = self.processor.decode(output, skip_special_tokens=True, **options)
            text = text[0] if isinstance(text, list) else text
            return spoken_text(text)
        except (ValueError, RuntimeError, OSError):
            raise TakeError("local_transcription_error") from None


def load_transcriber(cache):
    """Prefer Cohere; fall back to Whisper when its runtime or download is missing."""
    try:
        return CohereArabic(cache)
    except (ImportError, OSError) as error:  # old runtime, or model not downloaded
        logging.getLogger(__name__).warning("Cohere Transcribe Arabic unavailable (%s); using Whisper.", error)
        return Whisper(cache)


class OmniVoice:
    checks_cut_ending = True
    clamp_retake_duration = staticmethod(omnivoice_duration)
    name = "lahgtna-omnivoice-v2"
    languages = {"palestinian": "Palestinian Lahgtna", "egyptian": "Egyptian Lahgtna",
                 "saudi": "Saudi Lahgtna"}
    language_ids = ["ps", "eg", "sa"]
    use_mps_half_precision = True

    def __init__(self, checkpoint, tokenizer, transcribe):
        import numpy
        import soundfile
        import torch
        from omnivoice import OmniVoice as Model
        from omnivoice.utils.lang_map import LANG_NAME_TO_ID

        if [LANG_NAME_TO_ID.get(name.lower()) for name in self.languages.values()] != self.language_ids:
            raise RuntimeError(f"The local OmniVoice runtime lacks the {self.name} dialect map.")
        self.numpy, self.soundfile, self.torch = numpy, soundfile, torch
        self.transcribe = transcribe
        self.prompts = {}
        self.voices = {}
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" and self.use_mps_half_precision else torch.float32
        checkpoint = Path(checkpoint).resolve(strict=True)
        with _INFERENCE_LOCK, TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for file in checkpoint.iterdir():
                if file.name.startswith("."):
                    continue
                (folder / file.name).symlink_to(file)
            if not (folder / "audio_tokenizer").is_dir():
                (folder / "audio_tokenizer").symlink_to(Path(tokenizer).resolve(strict=True),
                                                        target_is_directory=True)
            self.model = Model.from_pretrained(str(folder), device_map=device, dtype=dtype, local_files_only=True)

    def use_voices(self, voices):
        """Speak each listed speaker from their designed sample instead of the actor clip."""
        self.voices = dict(voices)

    def design(self, description, text, dialect, path, *, seed):
        """Write one designed voice sample (e.g. "female, young adult, moderate pitch")."""
        with _INFERENCE_LOCK, self.torch.inference_mode():
            self.torch.manual_seed(seed)
            try:
                signal, = self.model.generate(text=text, language=self.languages[dialect], instruct=description)
            except (ValueError, IndexError, RuntimeError, TypeError, OSError):
                raise TakeError("local_synthesis_error") from None
        if not self.numpy.isfinite(signal).all() or signal.size == 0:
            raise TakeError("invalid_generated_audio")
        self.soundfile.write(path, signal, self.model.sampling_rate, subtype="PCM_16")

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        model = self.model
        voice = self.voices.get(line.get("speakerId"))
        with _INFERENCE_LOCK, self.torch.inference_mode():
            observed = []
            decode = model._decode_and_post_process

            def checked_decode(tokens, *args, **kwargs):
                # The non-autoregressive decoder has no EOS token. Inspect the raw codebooks.
                codebooks = tokens if isinstance(tokens, list) else [tokens]
                if not codebooks or any(
                    item.ndim != 2 or item.shape[0] != model.config.num_audio_codebook
                    or item.shape[1] == 0 or (item == model.config.audio_mask_id).any().item()
                    for item in codebooks
                ):
                    raise RejectedStop(StopReason.UNKNOWN)
                observed.append(True)
                return decode(tokens, *args, **kwargs)

            model._decode_and_post_process = checked_decode
            try:
                if voice is not None:
                    # A designed sample comes with its own Arabic script; no transcription needed.
                    reference = voice["path"]
                    if reference not in self.prompts:
                        signal, rate = self.soundfile.read(reference, dtype="float32")
                        self.prompts[reference] = model.create_voice_clone_prompt(
                            (signal, rate), ref_text=voice["text"],
                        )
                if reference not in self.prompts:
                    signal, rate = self.soundfile.read(reference, dtype="float32")
                    prompt_text = self.transcribe(reference, "english").strip()
                    if not prompt_text:
                        raise TakeError("unconfirmed_reference_speech")
                    self.prompts[reference] = model.create_voice_clone_prompt(
                        (signal, rate), ref_text=prompt_text,
                    )
                options = omnivoice_options(line, attempt, strategy)
                signal, = model.generate(
                    text=line["text"], language=self.languages[dialect],
                    voice_clone_prompt=self.prompts[reference], postprocess_output=False, **options,
                )
            except RejectedStop as failure:
                return failure.reason
            except (ValueError, IndexError, RuntimeError, TypeError, OSError):
                raise TakeError("local_synthesis_error") from None
            finally:
                model._decode_and_post_process = decode

        if len(observed) != 1:
            return StopReason.UNKNOWN
        if not self.numpy.isfinite(signal).all() or signal.size == 0:
            raise TakeError("invalid_generated_audio")
        self.soundfile.write(path, signal, model.sampling_rate, subtype="PCM_16")
        return StopReason.FIXED_LENGTH_COMPLETE


class ReplicaHarfEG(OmniVoice):
    name = "replica-harf-eg"
    languages = {"egyptian": "Egyptian Arabic"}
    language_ids = ["arz"]
    # The audition checkpoint produced non-finite samples in float16 on MPS.
    use_mps_half_precision = False


GENDER_MODEL = "prithivMLmods/Common-Voice-Gender-Detection"


def load_gender_classifier(cache):
    """Return classify(samples, rate) -> {"male": p, "female": p}, or None when unavailable."""
    try:
        from scipy.signal import resample_poly
        import numpy
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, pipeline

        options = {"cache_dir": str(Path(cache) / "hub"), "local_files_only": True}
        recognize = pipeline("audio-classification", device="cpu",
                             model=AutoModelForAudioClassification.from_pretrained(GENDER_MODEL, **options),
                             feature_extractor=AutoFeatureExtractor.from_pretrained(GENDER_MODEL, **options))
    except (ImportError, OSError, ValueError) as error:
        logging.getLogger(__name__).warning("Gender classifier unavailable (%s); copying actors instead.", error)
        return None

    def classify(samples, rate):
        samples = numpy.asarray(samples, dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        divisor = numpy.gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor).astype("float32")
        return {row["label"]: row["score"] for row in recognize({"raw": samples, "sampling_rate": 16000})}

    return classify


def replica_installed(checkpoint):
    """True only when the pinned Replica snapshot carries every file its loader needs."""
    missing = [name for name in REPLICA_HARF_EG_FILES if not (checkpoint / name).is_file()]
    if missing:
        logging.getLogger(__name__).warning(
            "Replica Harf EG at %s is incomplete (missing %s); using Lahgtna.",
            checkpoint, ", ".join(missing),
        )
        return False
    return True


def local_models(cache, checkpoint=None, provider="chatterbox", *, dialect=None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch

    torch.set_num_threads(5)
    cache = Path(cache)
    transcribe = load_transcriber(cache)
    if provider == "omnivoice":
        replica = cache / REPLICA_HARF_EG
        if dialect == "egyptian" and checkpoint is None and replica_installed(replica):
            return ReplicaHarfEG(replica, cache / AUDIO_TOKENIZER, transcribe.transcribe), transcribe
        return OmniVoice(checkpoint or cache / OMNIVOICE, cache / AUDIO_TOKENIZER,
                         transcribe.transcribe), transcribe
    if provider != "chatterbox":
        raise ValueError("Choose chatterbox or omnivoice.")
    return Chatterbox(checkpoint or cache / CHATTERBOX), transcribe
