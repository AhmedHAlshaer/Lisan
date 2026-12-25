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
  --separator-model VOICE_SEPARATOR.onnx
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
