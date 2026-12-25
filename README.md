# Language-Converter

## Local speaker assignment

On the Mac running Language Converter, install the offline NVIDIA Sortformer v2.1 runtime once with `tools/install-sortformer.sh` (Swift 6.2+). New analyses then use it automatically. It can label up to four speakers per clip. The model and audio stay on the Mac during analysis.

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

The export uses the same cached model to confirm that each English line is its
actor's voice before matching the Arabic take's tone to it. Install
`speechbrain==1.1.2` into the `--export-python` environment too (the server
passes it `--model-cache`). A line also needs speech evidence: after voicing,
the voice runtime's speech recognizer listens to each cue of the separated
dialogue stem, and the export matches only lines where it heard at least half
of the English words (and at least two). Without the model, the stem or the
recognizer, the export still finishes, but every take keeps its own tone and
`export-report.json` says why.
