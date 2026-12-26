# Local dub export

The browser job can call `app.export.render.export_dub(source, review,
takes_manifest, dialect, job_dir, separator_model=...)`. Pass the exact
uploaded MP4, an approved review snapshot, the voice result from
`docs/contracts/dub-v1.md`, and the path to the installed ONNX voice separator.
Use a separate job directory for each export. All accepted-take paths and the
returned `videoPath` are relative to that directory.

If the server uses a different Python environment, invoke the export runtime
as a subprocess from the repository root.

```sh
python3 -B -m app.export ORIGINAL.mp4 REVIEW.json TAKES.json palestinian JOB_DIR \
  --separator-model VOICE_SEPARATOR.onnx --speaker-model-cache MODEL_CACHE --speech-python VOICE_PYTHON
```

`--soundtrack SOUNDTRACK.wav` reuses a separation of the same original with the
same model instead of separating again; one that does not fit is ignored. The
dub job makes it with the 48 kHz dialogue stem the voices copy actors from:

```sh
python3 -B -m app.export.stem ORIGINAL.mp4 DIALOGUE.wav --soundtrack SOUNDTRACK.wav \
  --separator-model VOICE_SEPARATOR.onnx
```

Without `--soundtrack`, `app.export.stem` separates a 16 kHz analysis WAV, the
dub job's fallback when the original cannot be separated.

`--speech-python` runs the existing local voice recognizer against the dialogue
estimate from this export's exact separation. It receives a temporary mono
16 kHz copy on the playback timeline. The voice-stage dialogue stem and any
earlier recognition results are not used for tone matching.

The runtime uses the installed NumPy, SciPy, PyTorch, ONNX Runtime, and macOS
Swift and Core Audio tools. It loads the model from disk and runs offline.
Success returns the v1 manifest (one JSON object on stdout for the CLI).
`app.export.manifest.read_manifest(path, review, dialect, job_dir)` checks a
saved export manifest. Serve the returned MP4 path from the job directory for
preview and download.

Failed validation or rendering raises a `ValueError` the browser job can
surface. The CLI writes the error to stderr and exits nonzero. The export
writes `dubbed.mp4` only after checking playback timing and decoded audio.
A failed retry leaves a previous successful file intact. Use the manifest
returned by the current successful job when choosing which file to serve.

The mix uses the estimated stereo background for the whole clip, so English
the transcript missed (a line that starts late, an unlisted word, a trailing
"thank you") never plays under the Arabic. A reviewed line without an accepted
take keeps its source audio, crossfaded in and out. Non-speech vocal sounds such
as grunts are part of the speech estimate and are removed with it.

Before levelling, each take's tone is matched to the original actor's line
under the same cue (`tone.py`, `match_tone`). Both long-term average spectra
are measured over their speech frames, averaged into third-octave bands from
100 Hz to about 10 kHz, and compared with the level difference removed. The
difference, capped at 9 dB per band and applied at full strength, becomes a
zero-phase EQ, so the take keeps its length and timing. A line is left as is
when the Arabic take is silent, when the English line has under 0.5 s of
speech, when it has no voiced speech (only noise or effects), when its
pauses are within 15 dB of its speech (too noisy to measure), or when it is
not confirmed as the actor speaking.

Confirming the actor takes two independent checks (`actor.py`). First, speech
recognition (`--speech-python`) must have heard at least half of the line's English
words, and at least two, in the dialogue stem under its cue. An alarm, hum or
other effect the separator kept yields no words, even when the same effect
sits under several of the actor's lines and sounds identical in each, which a
speaker model alone would confirm against itself. Second, among the heard
lines only, the cached ECAPA speaker model, loaded offline from
`--speaker-model-cache`, embeds each line's separated English audio, resampled
to 16 kHz, and compares it with its speaker's reference: the centroid of their
other heard lines of at least 1.5 s, as in the analysis's speaker check. A line
is confirmed at a cosine of 0.25 or more, SpeechBrain's verification threshold
for this model; another actor left by the separator falls below it. Without
speech evidence or the model, or for a speaker with no other heard line to
compare with, the take keeps its own tone and the report says so.

Voiced speech is recognised by the valleys between its harmonics: in each
375 Hz window of every 85 ms segment, the quietest tenth of the bins, measured
against the mean level on either side, shows how far below the harmonics
steady noise would sit. Noise and effects fill the valleys, whether steady,
decaying or in bursts, and measure about 0 dB; a line whose median speech
segment is under 2 dB is not voiced. Noise is judged only from real pauses:
unvoiced stretches of at least 0.25 s near the line's quietest level. Digital
silence is not a pause, gaps between syllables are too short to be one, and
a steady vowel is voiced, so a tightly cut line, or one padded with silence,
gives no evidence of noise either way.

The export writes `export-report.json` next to `dubbed.mp4` with the
source identity and `toneMatch`: the `matched` turn IDs and the `skipped`
lines, each with `turnId`, `start` and `reason`. The report is refused if its
path is an input (source, takes, separator model, review, takes manifest or speech evidence)
or a folder, and it is saved before the MP4: if either cannot be saved, the
previous dub and report stay as they were.

Each speaker's median take loudness is anchored to the original dialogue in the
reviewed windows. Individual takes are corrected toward that anchored median
when they differ by more than 0.5 dB, subject to the gain limits and peak headroom. Loudness is measured as RMS
over frames within 30 dB of the take's loudest frame. Takes may be turned down
by up to 30 dB but up by at most 12 dB, since a boost also raises noise.
Peak headroom can further limit a boost. Loud cues can receive up to
1.5 dB of gain reduction, eased in and out over the soundtrack just outside the
cue, to leave room for AAC overshoot. When the mix still reaches the peak limit,
as with an already clipped film soundtrack, the whole mix is lowered evenly
to -2 dBFS. The decoded export must still pass the peak limit. A take may run
on into the silence after its cue, never into the next reviewed line.
Separation can leave some speech or remove sounds that resemble speech.
