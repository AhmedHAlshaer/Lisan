# Automatic timing-first sync

Status: design only, no code. Inputs: research #124 and #125, spec #4,
`docs/contracts/dub-v1.md`, and the owner's blind pilot of 2026-12-20.

**Goal.** Each Arabic take starts, stops and pauses when the English line did,
using the least harmful fix that works. The picture is never touched.

**Generality.** Every rule is a global constant applied to every line of every
video. Nothing names a clip or a line. Constants are calibrated once, then
frozen. A manual override may come later as an extra, never as the main flow.

**Pilot lesson.** Faster is not always better. A take in tolerance stays
untouched at its natural pace. A take is replaced only when a measured rule
shows it is out of tolerance and the candidate improves it without losing
words, pauses or voice.

## 1. The measurable goal per line

Cues are padded by 0.2 s (`SPEECH_PAD` in `analyze.py`), so a cue edge is not
the speech edge. We measure speech itself, the same way on both sides: one
shared energy detector (10 ms frames, active within a fixed dB range of the
line's loudest frame, gaps under 0.12 s merged). English comes from the
dialogue stem `dub_jobs` already makes; Arabic comes from the take WAV. A
**pause** is a gap of 0.25 s or more inside a line.

With the take placed at `cue.start` as the export does, per line:
- **onset error** = Arabic speech start minus English speech start.
- **end error** = Arabic speech end minus English speech end.
- **pause error** = Arabic minus English position of each matched pause
  (phrases matched in order, only when both sides have the same count).
- **stray pause** = an Arabic pause of 0.35 s or more over continuous English.

**In sync** means: onset within ±0.12 s (about three frames at 24 fps), end
between −0.30 s and +0.12 s (stopping early is less noticeable), pause errors
within 0.25 s, no stray pause. **Cost** = sum of the violations in seconds.

The measurement **abstains** (line left as today) when there is no dialogue
stem, the line overlaps another speaker, or the stem is too noisy to find
edges. The English side is one interface, so a mouth-open track from the
picture could later supply the same runs.

## 2. The ladder

Re-measure after each rung; stop when in sync.

| # | Fix | Tried when | Cost |
| --- | --- | --- | --- |
| 1 | **Place.** Trim or pad the take's leading silence. Shift at most 0.40 s, keep 30 ms of lead and 0.08 s from neighbouring takes. | Out of sync | CPU, ms |
| 2 | **Move pauses.** Resize the take's own silences so phrases start with their English phrases. Keep each pause at least 0.15 s, change at most 0.5 s per line. Speech samples untouched. | Phrase counts match, pause error remains | CPU, ms |
| 3 | **Faster retake, same words.** Ask the provider for the English speech length, never below 0.80 times the original speech and never above 17 characters per second. | Arabic more than 0.10 s longer than English and the end is still late | 1 take + ASR, at most 2 tries |
| 4 | **Bounded stretch** of at most 8 %, pitch kept. | Late end of 0.25 s or less remains | CPU + ASR |
| 5 | **Length-fitted rewording** of only the failing lines, target length from the line's own measured speech rate, then rungs 1 to 4 on the new take. Also the "long variant" when the take is under 0.65 times the English (English at least 1.5 s). | Rungs 1 to 4 failed | 1 batched model call per dub + at most 2 takes per line |

**Acceptance (all rungs).** The take decodes and fits its slot (the export's
own frame check). Rungs 3 to 5 pass the strict `review_take` screening again,
no `best_effort`, so the word check holds; `matches_voice` and actor
conversion still apply because retakes use the same provider object. Cost
drops by at least 0.10 s, **no metric that was in tolerance leaves it** (this
stops a faster take squeezing the pauses of a multi-sentence line), and total
speed-up against the original take is at most 1.30 times. Rewording also keeps
required names (`missing_names`), numbers and negations, is not
`mechanical_failure` or `uncertain`, and the old wording is kept in
`timing.json`. If nothing passes, the original stays, the line is marked
`unresolved`, and the dub finishes as today.

Order is a single list in `policy.py`; the evaluation may swap rungs 4 and 5.

## 3. Where it plugs in

- `app/voice/__main__.py`: after `generate_takes`, call `fit_timing(...)` with
  the same provider, transcriber and `matches_voice`. No model is loaded twice.
- New `app/timing/`: `measure.py`, `policy.py` (all constants), `fit.py`.
- New `app/audio/activity.py`: the frame-energy logic now duplicated in
  `conversion.speech_gate` and `render.speech_level`, shared, behavior kept.
- `app/voice/generate.py`: lift the inline "export frames versus available
  frames" check into a helper used by both.
- `app/voice/local.py`: `omnivoice_options` and `chatterbox_settings` accept a
  target length on `line`, reusing `FIT_CUE`. Today `natural_seconds` guesses
  from character count; the retake uses the measured English length.
- `app/dialect/adapt.py`, `local.py`: the existing `retry=` path gets an
  optional per-line length target. Models that cannot use it are skipped.
- `app/dub_jobs.py`: read `timing.json`; if lines asked for rewording, run one
  `adapt(retry=...)` then `voice(invalidated=...)`, which already reuses
  unchanged takes. Rewording stays outside the voice process so the
  translation and voice models are never resident together (MPS out-of-memory
  seen before).
- **Contracts.** `dub-v1` take fields do not change. A fitted take is a normal
  take with a new file, new `duration` and extra `checks` strings
  (`timing_placed`, `timing_pauses`, `timing_retake`, `timing_stretch`,
  `timing_reworded`). New `docs/contracts/timing-v1.md` for the `timing.json`
  sidecar (identity, per turn: metrics before and after, rung, old wording,
  `unresolved`). Export is unchanged and stays the last guard.

## 4. Cost on an Apple Silicon Mac

Rungs 1, 2, 4 are CPU array work; in-sync lines cost only the measurement.
Only rungs 3 and 5 use model time, and only on lines the free fixes left out
of sync. Bounds: at most 2 extra takes per line at rung 3 and 2 after
rewording; a per-dub budget of 0.75 extra takes per line, worst cost first
(past it, lines keep their take, marked `unresolved`); one batched rewording
call and one round; extra wall-clock capped at half the first-pass voice time;
no new model; extra ASR checks use the resident transcriber under
`_INFERENCE_LOCK`. Seconds per take are not measured here: ticket 3 logs them
and sets the budget numbers from the log.

## 5. Evaluation

**Metrics, per clip, never pooled:** share of lines in sync; median and p90
absolute onset and end error; pause error; stray pauses; lines changed per
rung; speed-up ratios; characters per second; word-check pass rate (must not
drop); extra takes per line; extra seconds.

**Self-tests:** measuring a copy of English shifted by a known amount returns
the shift within 10 ms; noise makes the measurement abstain; rungs 1 and 2
leave speech bit-identical; detector p90 error against hand-marked edges on
about 10 lines per clip (evaluation labels only) is under 60 ms.

**Calibration and holdout:** the three test clips and pilot lines set the
constants once. At least one new clip, never used for tuning, must meet the
same targets with no constant changed.

**Blind listening:** each changed line in scene, same mix and voice, as a
randomized pair, today's take versus fitted take, plus identical-take pairs
as a noise check. Raters pick which matches the speaker's timing, which sounds
more natural, which they prefer, "can't tell" allowed. Unchanged lines are
identical and not played. Report wins, ties, losses with intervals per rung;
a rung that loses on naturalness is switched off globally.

**Pilot results to reproduce** (no per-line settings): line 1 original has
better timing, so it stays untouched. Line 2 original is out of tolerance and
the faster take improves it, so rung 3 accepts it. Line 3 (several sentences
with pauses): a faster take worsens pause error and is refused; at most rung 2
nudges silence and the original pace is kept. If the starting constants miss
this, change global constants and re-check the holdout; never add a line
exception.

## 6. Tickets

| # | Ticket | Owned paths | Proof |
| --- | --- | --- | --- |
| 1 | **Measure and report** (baseline of today's pipeline) | `app/timing/measure.py`, `report.py`, `app/audio/activity.py`, `tests/test_timing_measure.py`, helper use in `conversion.py`, `render.py` | Known-shift and abstain tests, existing suites green, report on the three clips and pilot lines, detector versus labels |
| 2 | **Place and move pauses** (rungs 1, 2) with `timing.json` | `app/timing/policy.py`, `fit.py`, `app/voice/__main__.py`, `app/voice/generate.py` (helper only), `docs/contracts/timing-v1.md`, `tests/test_timing_fit.py` | Speech bit-identical, no take newly fails export fit, in-sync rate up and nothing worse, zero extra TTS time |
| 3 | **Faster retake and bounded stretch** (rungs 3, 4) with the budget | `app/timing/fit.py`, `app/voice/local.py`, `app/voice/generate.py`, `tests/test_timing_retake.py` | Pilot lines classified as above, word check on every accepted take, caps respected, seconds per take logged, first blind round |
| 4 | **Length-fitted rewording** (rung 5), only if tickets 1 to 3 leave failures worth fixing | `app/dialect/adapt.py`, `local.py`, `app/dub_jobs.py`, `tests/test_timing_reword.py` | Names, numbers, negations kept; one round; unchanged takes reused; holdout clip and blind round |

Each ticket merges alone; with timing fit off, a dub behaves exactly as today.

## Open questions for the owner

1. **Tolerances.** Are ±0.12 s onset and −0.30 s / +0.12 s end the right start, or stricter?
2. **Naturalness versus timing.** Pilot line 1: the faster take sounded more natural but timed worse; this design keeps the original. Test a separate "droning take" rule later?
3. **Automatic rewording.** Straight into the dub with a read-only note (proposed), or ask for a glance first?
4. **Stretch tool.** The repo has none: ffmpeg `atempo` (new Homebrew dependency), an in-process library, or a Swift helper beside `media.swift`. Ticket 3 picks by listening.
5. **Time budget.** Is up to half again the voice time acceptable?
6. **Test sets.** Which three clips and which new clip are calibration and holdout, where are the pilot takes, and who are the blind raters?
