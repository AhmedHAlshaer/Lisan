"""Run the verified AraT5v2 checkpoint offline."""

from pathlib import Path


MODEL_ID = "NAMAA-Space/alexandriax-arat5v2-base"
REVISION = "4e31b2aa8429f474ab11b7171dbfe7af141813e8"
MODEL_DIR = (
    Path.home() / "Library/Application Support/Language Converter/Translation Models"
    / f"alexandriax-arat5v2-base-{REVISION}"
)


def translate_arat5(dialect, context, targets):
    if not (MODEL_DIR / "pytorch_model.bin").is_file():
        raise ValueError("AraT5v2 weights are missing. See app/dialect/README.md for local setup.")
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as error:
        raise ValueError("Run AraT5v2 with the local speech-analysis Python environment.") from error

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_DIR, local_files_only=True, dtype=torch.float32, weights_only=True,
    ).eval()
    # This checkpoint ships a distinct output head. Forcing a tie corrupts generation.
    # Its fixed task prefix translates each source line in isolation, not a scene with
    # speaker/listener metadata. Keep it as an unconfirmed, context-free fallback.
    source = {turn["id"]: turn["text"] for turn in context}
    prompts = [f"translate English to {dialect.title()} Arabic: {source[turn_id]}" for turn_id in targets]
    lines = {}
    for offset in range(0, len(prompts), 12):
        batch = prompts[offset:offset + 12]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.inference_mode():
            output = model.generate(**encoded, num_beams=5, max_new_tokens=128, length_penalty=1.0)
        translated = tokenizer.batch_decode(output, skip_special_tokens=True)
        for turn_id, text in zip(targets[offset:offset + len(batch)], translated, strict=True):
            lines[turn_id] = {"text": text, "uncertain": True}
    return lines
