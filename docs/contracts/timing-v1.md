# Timing sidecar v1

The voice CLI writes `timing.json` in the job directory after screening. This
sidecar is diagnostic: export still consumes the dub-v1 voice manifest and
does not depend on the sidecar. In a retry or fallback it describes the latest
successful fit invocation, not the combined job checkpoint.

- `version`: integer `1`. `sourceId`, `reviewRevision` and `dialect` identify
  the same approved dub as the voice manifest.
- `lines`: one entry per accepted input take, in reviewed timeline order.
  A voice failure has no take to measure and is not included.
- Each entry has `turnId`, `before` and `after` (see below), `rungs` (accepted
  check names in ladder order), `oldWording` (null in v1 since neither rung
  changes words), and `unresolved` (true when measured and still out of sync).
- An abstention contains only `abstain` (a reason string) in each metrics
  object, has no accepted rungs, and is not unresolved.
- Metrics use seconds from the cue start: signed `onsetError` and
  `endError`, `pausesMatched`, signed `pauseErrors` in phrase order (empty
  if counts differ), `strayPauses` (durations), `cost` (total tolerance
  violations in seconds), `inSync`, and `english` and `arabic` objects
  containing `start`, `end` and `pauses` (count).
- `extraSeconds` is elapsed timing-pass wall time through audio output,
  excluding sidecar serialization. `extraTtsCalls` is always zero.

Changed takes get new mono PCM16 WAV files, updated manifest durations, and
`timing_placed` and/or `timing_pauses` appended to their existing checks. A
silence splice copies all detector-active speech samples without gains,
resampling, fades or conversion. The originals are not overwritten. Set
`DUB_DISABLE_TIMING_FIT=1` for the whole dub, or pass `--no-timing-fit` to
the voice CLI, to skip the pass entirely (no audio or manifest changes and no
sidecar write; existing artifacts are not deleted).

## Offline

Run from the repository with NumPy installed:

```sh
python3 -m app.timing.fit /path/to/clip/job --out /path/to/new-output
```

The clip directory supplies `dialogue.wav` if present. The job supplies
`review.json`, `voice.json` and the input WAVs. The output must be a new
directory outside the input upload; it receives the fitted manifest and WAVs,
byte-for-byte copies of unchanged WAVs, `review.json` and `timing.json`.
