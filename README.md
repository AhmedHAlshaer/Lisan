# Lisan

Local English-to-Arabic video dubbing for macOS across **Egyptian**, **Palestinian**, and **Saudi** dialects — preserving each actor's voice and emotional delivery while keeping the original music and sound effects untouched.

## Local speaker assignment

On the Mac running Lisan, install the offline NVIDIA Sortformer v2.1 runtime once with `tools/install-sortformer.sh` (Swift 6.2+). New analyses then use it automatically. It can label up to four speakers per clip. The model and audio stay on the Mac during analysis.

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

### Optional voice checks

Analysis compares the voices of a clip's turns with CAM++ (`funasr/campplus`). It uses
the copy that Seed-VC already downloaded into its checkout for voice conversion
(`--seed-vc`, by default `Voice Test/seed-vc-src`), so there is nothing extra to
download. The `--analysis-python` environment needs `torchaudio`.

- **Moved speaker.** When a turn's voice clearly matches another speaker, it moves to
  that speaker; a closer call is marked “Check speaker.”
- **Hidden speaker.** Sortformer sometimes hears a second voice below its own
  threshold and leaves the turn with the main speaker. Such a turn gets a new speaker
  when a Sortformer channel that never became a speaker is active in it and its voice
  is unlike the rest of its speaker's turns (cosine below 0.4 to the centroid of all
  its speaker's other clean turns). Turns that point at the same hidden channel share
  one new speaker.

Both checks judge the speakers as diarization assigned them. A turn that gets a hidden
speaker keeps only that change, even if its voice also resembles another speaker.
Moved turns show “Moved from …” and can be undone back to their original speaker in
Edit details. If CAM++, its weights or the Seed-VC checkout are missing, analysis logs
“Speaker check skipped: …” with the path it looked in, and continues. Existing drafts
and reviews are not rechecked.

For optional tone matching, install `speechbrain==1.1.2` in the export Python
environment and make the pinned SpeechBrain ECAPA snapshot available in
`--model-cache`. After separating the source for export, the voice runtime
listens to that same dialogue estimate. The export matches a line only when
both the recognizer and the speaker model confirm it. If either model is
unavailable, the export still finishes and records why tone matching was skipped.
