# Local dialect adaptation

This stage reads an approved v1 transcript review and produces the adapted-line
manifest defined in [dub-v1.md](../../docs/contracts/dub-v1.md).
[Jais 3 7B, Q4_K_M](https://huggingface.co/IFM/Jais-3-7B-GGUF) is the default.
It reads the full reviewed scene and generates draft lines through local Ollama.
Only the initial download needs internet access.

## Run

Start Ollama locally before running the translation command.

```sh
ollama pull hf.co/IFM/Jais-3-7B-GGUF:Q4_K_M
python3 -m app.dialect approved-review.json palestinian adapted-palestinian.json
python3 -m app.dialect approved-review.json egyptian adapted-egyptian.json
python3 -m app.dialect approved-review.json saudi adapted-saudi.json
```

To use [NAMAA AraT5v2-base](https://huggingface.co/NAMAA-Space/alexandriax-arat5v2-base)
as a fallback, use the speech-analysis Python environment and select it explicitly.
If its checkpoint is missing, first download the pinned weights from the repository root.

```sh
dialect_python="$HOME/Library/Application Support/Language Converter/Voice Test/omnivoice-venv/bin/python"
"$dialect_python" - <<'PY'
from huggingface_hub import snapshot_download
from app.dialect.arat5 import MODEL_DIR, MODEL_ID, REVISION

snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_DIR,
                  allow_patterns=["*.json", "pytorch_model.bin"])
PY
"$dialect_python" -m app.dialect approved-review.json palestinian adapted-palestinian.json \
  --model NAMAA-Space/alexandriax-arat5v2-base
```

Pass `--model qwen3:4b-instruct`, `--model qwen3.5:4b-q4_K_M`, or
`--model llama3.2:latest` to use an alternative already installed in local Ollama.

Generated lines are drafts and carry `uncertain` until a human reviews them.
Use `--retry turn-5` with the same review, dialect and output file to rerun one or
more turns. Other turns in the file keep their existing wording. Use
`--edit turn-5 'النص اللي بدّك تعتمده'` to save a human correction. An edit keeps
any length or script warning that still applies. No line timing can be changed
by adaptation or review.

AraT5v2 translates each turn independently. Jais targets four turns per batch
and reads neighboring dialogue for context. A batch can contain multiple speakers,
with a separate output line for each turn ID. If a same-speaker sentence spans
several turns, Jais translates those turns together in one batch. The length check
counts letters and digits, with an initial
ceiling of about 15 per second and a minimum of eight for very short reactions.
This is a wording check. Measured speech fit belongs to the voice stage.

Use `read_manifest(path, approved_review, dialect)` in downstream code to
validate source, revision, dialect, IDs and timing before consuming the output.
An adapted line with an entry in `issues` needs review before voice generation.

## Candidate comparison

On a 39-second dialogue clip, Jais 3 produced all eight turns in each dialect.
The drafts sounded more conversational than AraT5v2 and Qwen3.5 9B in this
comparison, especially in Palestinian and Egyptian. Jais handled the request
for silence but changed the meaning of “get wasted” and lost the English pun.
The comparison uses one clip, and generated wording still requires human review.

- [Qwen3 4B Instruct model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Ollama Qwen3 4B distribution](https://ollama.com/library/qwen3:4b-instruct)
- [Ollama Qwen3.5 4B distribution](https://ollama.com/library/qwen3.5:4b-q4_K_M)

The earlier Qwen and Llama trials used the same reviewed clip, length budget
and response schema. For the Llama 3.2 baseline, all eight turns in
each dialect were returned with uncertainty flags. Inspection found changed
meaning in several lines and inconsistent colloquial register. Speaker labels,
timing, and source content for the local clip are kept outside the repository.

Qwen3 4B Instruct also returned eight turns per dialect. The wording checks
flagged four Palestinian, four Egyptian, and two Saudi turns. Reading the
output revealed mistranslations among the unflagged turns, including changed
actions and idioms. Retrying two turns individually kept all untouched rows
and timing intact. It did not reliably recover the original meaning. These
results were recorded before requiring human confirmation for all model drafts.

Qwen3.5 4B ran nine focused translations across the three dialects using the
same three source lines and context as Qwen3. Its Arabic was more readable,
but idioms still changed meaning and all three dialects shared the same formal
rendering of a brief interruption. In the full-clip test it returned eight
Palestinian lines and the Egyptian request returned HTTP 500. The Saudi batch
was skipped after that error. The newer model remains an experimental option
via `--model qwen3.5:4b-q4_K_M`. A fluent review is pending.

## Model fallback

The dub runs a translation chain: Jais 3 7B first, then Qwen 3.5 4B, then AraT5 v2.
Each later model retranslates only the lines that are unusable on their face:
missing, not Arabic, or looping. A later line replaces one only when it is usable,
or when the earlier line had no text. A model's own `uncertain` flag asks for a
human look, not another model, and stays on the line for confirmation. A model that
cannot run or crashes is skipped. Translation provenance per line is not recorded
yet; the server log names each model that retried lines.

After the chain, a line that cannot be said in its slot without speaking faster than
`MAX_SQUEEZE` (`app/pacing.py`; the slot runs into the gap before the next line, and
the last line's to the end of the video as probed at upload) goes back once to the
model that wrote it, with the same scene and gender fields. A line whose English
hesitates must also leave room for the pauses it is voiced with (see the voice
README), so it is checked, and its limit counted, phrase by phrase after the pauses.
`maxArabicLetters` gives the letters that fit that slot at `MAX_SQUEEZE`. It is never
more than the `characterBudget` and always fewer than the wording already has, because
a limit the line already met would ask for no change. The answer replaces the line
only when it is usable, within `maxArabicLetters` and at least `MIN_SHORTER_LETTERS`,
keeps any pause it is voiced with, and the local Qwen 3.5 4B model
(`app/dialect/completeness.py`, temperature 0, a `{complete: bool}` schema) answers that
it is a complete, natural phrase with no cut-off word that keeps the English line's
meaning. The model only judges: code asks it only about a wording that already passed
the letter and pause checks, and accepts nothing but a finished `true`. So "مش دلوقتي"
for "Not now." and "اسمع" for "Listen." are kept, while "عايزة تما" (a cut "تمانية") is
refused. If the model cannot answer, stops early or answers anything else, the line
keeps its first wording. The replaced wording stays on
the line as `oldWording`, which the review screen and script rows show. A line still
too long is voiced at up to `MAX_SQUEEZE_LAST_RESORT`, or keeps its original audio,
and is reported unresolved in `timing.json`.

## Character names

Before translating, a local model (Qwen 3.5 4B) lists the people named in the English
transcript. `app/dialect/names.py` keeps only capitalized names that really appear,
and gives each one a real Arabic name of the same gender starting with the same sound
(Frank → فارس, Barley → بلال). The choice is deterministic and cached per transcript
text under `<review dir>/names/`, so every dialect and rerun uses the same names. The
Arabic name is written into the English source before translation, and a line whose
Arabic drops the name goes to the next model in the chain. Reviewers can override a
name from the Dub it card; that saves `names` on the review as an ordinary edit. If the
model cannot run, the dub continues without name substitution.
