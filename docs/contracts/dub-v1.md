# Local dub pipeline manifests v1

These interfaces define the handoffs for the adaptation, voice, export and
browser jobs. All timestamps and durations are finite seconds. Each manifest
has `version: 1`, the approved review's `sourceId` and `reviewRevision`, and
`dialect` equal to `palestinian`, `egyptian` or `saudi`. Every stage checks those
fields against its input. Relative file paths resolve within the local job
directory and cannot escape it.

## Adapted lines

The `lines` array has one row per reviewed turn in source order. Each row has
`turnId`, `speakerId`, `start`, `end`, `overlap`, `text` (Arabic string or null
if missing), and `issues` (short strings such as `missing`, `overlong` or
`uncertain`). A row may also have `oldWording`, the longer Arabic it replaced
when the translator was asked once for a wording that fits its time. Copy
identity and timing from the reviewed turn on every retry.
A confirmed line has nonempty text and no unresolved issues. Voice generation
uses only confirmed lines.

## Voice references and takes

The voice job receives `references`, an array with one entry per referenced
speaker. Each entry has `speakerId`, `start`, `end` from the original source,
and `audioPath` for the extracted reference. Keep reference identity tied to
the same speaker across the clip. A reference's audio may join several clean
turns of its speaker; its window then names the first of them.

The voice result includes `takes` and `failures`. Each confirmed adapted line
must have exactly one accepted take or one failure for its `turnId`. Both
carry `speakerId`. A take also has `start`, `end` (the original cue window),
`audioPath`, `duration` (decoded audio length), `provider`, and `checks`
(strings naming the passed screening checks). A failure has `attempts` (an
integer) and `reason` (an actionable string). Reruns keep turn identity.

## Export

The export job takes the exact original MP4, the approved reviewed timeline,
and the accepted takes. It rejects mismatched manifests and missing required
takes before writing the final file. Its success manifest also has `videoPath`
(the playable dubbed MP4) and `duration`. Next to the MP4 it writes `export-report.json`,
which lists the lines whose tone was matched to the original actor and the
lines skipped, with a reason for each. A tone is matched only when speech
recognition heard the line's English words in the dialogue estimate from that export's separation and a speaker model
confirms the English line is that actor's voice. Neither file ever overwrites an input,
and a failure to save either leaves the previous dub and report in place. On failure, the browser receives an
actionable error and the reviewed transcript remains available. The browser
serves the finished file for preview and download.
