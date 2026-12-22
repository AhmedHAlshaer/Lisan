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
  check names in ladder order), `oldWording` (null in v1 because these rungs do not
  change words), and `unresolved` (true when measured and still out of sync).
- An abstention contains only `abstain` (a reason string) in each metrics
  object, has no accepted rungs, and is not unresolved.
- Metrics use seconds from the cue start: signed `onsetError` and
  `endError`, `pausesMatched`, signed `pauseErrors` in phrase order (empty
  if counts differ), `strayPauses` (durations), `cost` (total tolerance
  violations in seconds), `inSync`, and `english` and `arabic` objects
  containing `start`, `end` and `pauses` (count).
- `extraSeconds` is elapsed timing-pass wall time through audio output,
  excluding sidecar serialization. `extraTtsCalls` counts synthesis attempts,
  including refused candidates. `attempts` lists paid-rung attempts as
  `{turnId, rung, seconds}`; seconds include screening.
- With a resident voice runtime, `budget` records `firstPassSeconds`,
  `maxTtsCalls` (0.75 times the number of screened takes in the provider pass,
  rounded down), and `maxExtraSeconds` (half of first-pass voice wall time).
  Provider passes screen disjoint accepted lines, so these allowances do not
  multiply across fallback providers. Each pass spends its allowance on the
  highest remaining costs first. The clock stops admission of new paid work
  and rejects a candidate returned after the deadline. Resident inference is
  synchronous and cannot be preempted safely, so one in-flight attempt can
  overrun the deadline; the measured seconds include that overrun.
- Budget-limited and rejected lines remain `unresolved` if still outside the
  tolerances. An already accepted lower rung is retained.

Changed takes get new mono PCM16 WAV files, updated manifest durations, and
the accepted `timing_placed`, `timing_pauses`, `timing_retake` and/or
`timing_stretch` checks. A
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
byte-for-byte copies of unchanged WAVs, `review.json`, `screened.json` (when
present) and `timing.json`. Offline fitting only runs rungs 1–2.
