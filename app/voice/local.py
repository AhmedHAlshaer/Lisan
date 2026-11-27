"""Local Lahgtna voice providers and Whisper screening."""

import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from tools.take_selection import StopReason, generation_stop

from .generate import EXPORT_RATE, Strategy, TakeError, cue_frames

VOICE_HOME = Path.home() / "Library/Application Support/Language Converter/Voice Test"
CACHE = VOICE_HOME / "hf-cache"
CHATTERBOX = ("hub/models--oddadmix--lahgtna-chatterbox-v1/snapshots/"
              "6b37e50d1952f07306dc9ff3f3d4ff4ddaf32541")
OMNIVOICE = ("hub/models--oddadmix--lahgtna-omnivoice-v2/snapshots/"
             "55c38a613e316499829eef60b006edc6da9499e2")
AUDIO_TOKENIZER = ("hub/models--eustlb--higgs-audio-v2-tokenizer/snapshots/"
                   "0e3a9177c2991016b8e5e17d23aa474ee665bef2")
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


NATURAL_LEAD_SECONDS = 0.35
NATURAL_CHARS_PER_SECOND = 13


class RejectedStop(Exception):
    def __init__(self, reason):
        self.reason = reason


def chatterbox_settings(line, strategy):
    """Return the token budget, temperature and repetition penalty for one attempt."""
    budget = round(25 * max(7, (line["end"] - line["start"]) * 2 + 0.75))
    if strategy is Strategy.FIT_CUE:
        budget = min(budget, max(12, round(25 * cue_frames(line) / EXPORT_RATE) + 8))
    temperature = 0.64 if strategy is Strategy.DEFAULT else 0.54
    repetition_penalty = 2.8 if strategy is Strategy.STABLE_DECODE else 2.55
    return budget, temperature, repetition_penalty


def natural_seconds(text):
    """Estimate unhurried spoken length; forcing a short line to fill a long cue makes it drone."""
    return NATURAL_LEAD_SECONDS + len(text.strip()) / NATURAL_CHARS_PER_SECOND


def omnivoice_options(line, attempt, strategy):
    """Return OmniVoice generation options for one attempt."""
    # OmniVoice adds 100 ms of padding to each edge even with postprocessing off.
    room = max(0.0, cue_frames(line) / EXPORT_RATE - 0.2)
    target = min(room, natural_seconds(line["text"]))
    options = {"num_step": 32, "duration": target}
    if strategy is Strategy.FIT_CUE:
        options["duration"] = target * (0.95 if attempt == 2 else 0.9)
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

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        model = self.model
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


class OmniVoice:
    name = "lahgtna-omnivoice-v2"
    languages = {"palestinian": "Palestinian Lahgtna", "egyptian": "Egyptian Lahgtna",
                 "saudi": "Saudi Lahgtna"}

    def __init__(self, checkpoint, tokenizer, transcribe):
        import numpy
        import soundfile
        import torch
        from omnivoice import OmniVoice as Model
        from omnivoice.utils.lang_map import LANG_NAME_TO_ID

        if [LANG_NAME_TO_ID.get(name.lower()) for name in self.languages.values()] != ["ps", "eg", "sa"]:
            raise RuntimeError("The local OmniVoice runtime lacks the Lahgtna dialect map.")
        self.numpy, self.soundfile, self.torch = numpy, soundfile, torch
        self.transcribe = transcribe
        self.prompts = {}
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        checkpoint = Path(checkpoint).resolve(strict=True)
        with _INFERENCE_LOCK, TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for file in checkpoint.iterdir():
                (folder / file.name).symlink_to(file)
            if not (folder / "audio_tokenizer").is_dir():
                (folder / "audio_tokenizer").symlink_to(Path(tokenizer).resolve(strict=True),
                                                        target_is_directory=True)
            self.model = Model.from_pretrained(str(folder), device_map=device, dtype=dtype, local_files_only=True)

    def synthesize(self, line, reference, dialect, attempt, path, *, strategy=Strategy.DEFAULT):
        model = self.model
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


def local_models(cache, checkpoint=None, provider="chatterbox"):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch

    torch.set_num_threads(5)
    cache = Path(cache)
    transcribe = Whisper(cache)
    if provider == "omnivoice":
        return OmniVoice(checkpoint or cache / OMNIVOICE, cache / AUDIO_TOKENIZER,
                         transcribe.transcribe), transcribe
    if provider != "chatterbox":
        raise ValueError("Choose chatterbox or omnivoice.")
    return Chatterbox(checkpoint or cache / CHATTERBOX), transcribe
