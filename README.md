# Language-Converter

## Local speaker assignment

On the Mac running Language Converter, install the offline NVIDIA Sortformer v2.1 runtime once with `tools/install-sortformer.sh` (Swift 6.2+). New analyses then use it automatically. It can label up to four speakers per clip. The model and audio stay on the Mac during analysis.

### Speaker gender model

Dubs decide each speaker's gender (for Arabic gendered forms) with a local multimodal model in Ollama
that hears each line of the dialogue and looks at the video frame in its middle. Install it once:

```sh
ollama pull gemma4:12b-it-qat
```

The model hears only the separated dialogue stem, so it needs `--separator-model` too. The server notes at
start when the model is missing. Until it is installed, or when it fails, gives a cut-off answer, or has no
complete dialogue stem (separation missing or failed, or a truncated stem), each dub uses the voice
classifier for that run and does not save its decision, so a later run decides again.

### Optional voice-similarity check

Install **SpeechBrain 1.1.2** into the Python environment used by `--analysis-python`.
Then, while online, download the pinned ECAPA model (about 89 MB) into the same
Hugging Face cache used by `--model-cache`. From the repo root, set
`ANALYSIS_PYTHON` and `MODEL_CACHE` to those paths and run:

```sh
"$ANALYSIS_PYTHON" -m pip install 'speechbrain==1.1.2'
"$ANALYSIS_PYTHON" -c '
import sys
from huggingface_hub import snapshot_download
from app.speaker_check import MODEL_FILES, MODEL_ID, MODEL_REVISION

snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=sys.argv[1],
                  allow_patterns=MODEL_FILES)
' "$MODEL_CACHE"
```

New drafts use the cached model offline. Strong matches are moved automatically
and can be undone in Edit details; weaker matches are marked “Check speaker.”
If the optional dependency or weights are missing, analysis logs a skip and
continues. Existing drafts and reviews are not rechecked.
