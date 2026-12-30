# Lisan

Offline English-to-Arabic video dubbing on macOS across **Egyptian**, **Palestinian**, and **Saudi** dialects — keeping each actor's voice, emotional delivery, and the original music and sound effects.

## Pipeline

```mermaid
flowchart LR
    A["MP4 Video"] --> B["1. Listen & Diarize<br/>Sortformer v2.1 · CAM++ · Gemma 4"]
    B --> C["2. Adapt Dialect<br/>Jais 3 7B · Qwen 3.5"]
    C --> D["3. Voice & Sync<br/>OmniVoice · Seed-VC F0 · Timing Fit"]
    D --> E["4. Mix & Export<br/>48 kHz Separation · ECAPA Tone Match"]
    E --> F["Dubbed MP4"]
```

## Dialect & Voice Architecture

```mermaid
flowchart TD
    S["Separated 48 kHz Dialogue Stem"] --> R["Per-Speaker Clean References + RMVPE Cue Pitch"]
    R --> E["Egyptian<br/>Replica-Harf-EG"]
    R --> P["Palestinian<br/>Lahgtna"]
    R --> K["Saudi<br/>Replica-Harf-SA"]
    E --> V1["Designed Voices + 44.1 kHz Seed-VC<br/>Tracks baseline pitch + cue emotion"]
    P --> V2["Direct Actor Cloning<br/>ClearerVoice-cleaned references"]
    K --> V2
    V1 --> M["ASR + Duration Screening & Remix"]
    V2 --> M
```

## Local Model Stack

| Stage | Models | Purpose |
| --- | --- | --- |
| Diarization & Gender | `Sortformer v2.1`, `CAM++`, `Gemma 4 12B` | Speaker turns, hidden/moved speaker checks, audiovisual gender |
| Translation | `Jais 3 7B`, `Qwen 3.5 4B`, `AraT5v2` | Dialect adaptation, name consistency, cue-length rewrites |
| Voice & Conversion | `Replica-Harf-EG`, `Replica-Harf-SA`, `Lahgtna`, `Seed-VC` (`RMVPE`) | Dialect synthesis and pitch-locked F0 voice conversion |
| Screening & Export | `Cohere Transcribe` / `Whisper`, `ONNX Separator`, `SpeechBrain ECAPA` | Word verification, 48 kHz music/SFX retention, EQ matching |

## Quick Start

1. Pull the required local Ollama models:

```sh
ollama pull hf.co/IFM/Jais-3-7B-GGUF:Q4_K_M
ollama pull qwen3.5:4b-q4_K_M
ollama pull gemma4:12b-it-qat
```

2. Start the local web app:

```sh
python3 -m app.server \
  --port 8765 \
  --separator-model "$HOME/Library/Application Support/Language Converter/Voice Test/voice-separator.onnx" \
  --export-python "$(which python3)"
```

3. Open `http://127.0.0.1:8765`, drop an English MP4, choose **Egyptian**, **Palestinian**, or **Saudi**, and compare English vs. Arabic live in the player.

## Tests

```sh
python3 -B -m unittest discover -s tests
node tests/test_screen_state.js
```

<details>
<summary>Stage guides &amp; optional local setup notes</summary>

- Stage guides: [Dialect Adaptation](app/dialect/README.md) · [Voice Stage](app/voice/README.md) · [Export & Mixing](app/export/README.md)
- **Sortformer v2.1:** Install the offline Swift diarization runtime once with `tools/install-sortformer.sh` (Swift 6.2+).
- **Speaker gender (`gemma4:12b-it-qat`):** Uses the separated dialogue stem (`--separator-model`) plus each turn's midpoint frame; falls back to the voice classifier if missing.
- **Voice checks (`CAM++` & `ECAPA`):** Analysis reuses `funasr/campplus` from `--seed-vc` (`Voice Test/seed-vc-src` by default) to catch moved or hidden speakers; export uses `speechbrain==1.1.2` (`spkrec-ecapa-voxceleb`) plus `Cohere Transcribe` / `Whisper` to match line EQ when the original actor's speech is confirmed.

</details>
