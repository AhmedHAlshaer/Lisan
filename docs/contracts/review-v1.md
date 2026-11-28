# Reviewed transcript v1

The app stores one UTF-8 JSON review per source at
`~/Library/Application Support/Language Converter/Reviews/<sourceId>.json`.
`sourceId` is the lowercase SHA-256 hex digest of the exact uploaded MP4 bytes.
Uploading those bytes again restores the review, even after renaming the file.
The stored review contains dialogue and speaker labels. The uploaded MP4 and
analysis WAV live in the server's temporary upload directory.

| Field | Shape |
| --- | --- |
| `version` | Integer `1` |
| `sourceId` | 64-character lowercase SHA-256 hex string |
| `revision` | Nonnegative integer, incremented once per saved dialogue, speaker (assignment or merge), overlap, split, join or timing edit |
| `approved` | Boolean, initially false and cleared by each edit |
| `names` | Optional object mapping an English character name (capitalized word) to the reviewer's Arabic name; dubs use it instead of the chosen name |
| `speakers` | Array of `{id, name}` with unique string IDs scoped to this source |
| `retiredSpeakerIds` | Optional array of speaker IDs removed by merges and reserved against reuse |
| `turns` | Array of reviewed turns in source order |
| `originalDraft` | The analysis snapshot with its own `version`, `speakers`, and `turns` |

A turn contains the following fields.

| Field | Shape |
| --- | --- |
| `id` | Stable string, unique within the source |
| `start`, `end` | Seconds from clip start, with `0 <= start < end` within the analysis timeline |
| `text` | English dialogue. Edits are trimmed and limited to 1,000 characters. A new split row is blank until edited |
| `speakerId` | A speaker ID from the containing snapshot, or null when unassigned |
| `overlap` | User-editable boolean flag for simultaneous speech, initially set by analysis |
| `speakerSuggested` | Boolean flag for an inferred boundary assignment. An assignment or merge clears it on the affected turns |
| `originalTurnId` | Optional original draft turn ID on a new split row |

Text and speaker edits keep the turn's ID, time bounds, and overlap flag.
An overlap edit changes only the selected turn's flag and leaves `originalDraft` intact.
Splitting keeps the left ID and inserts a new stable right ID. Both halves keep
the turn's reviewed overlap flag. Retiming preserves row order and rejects overlap
with a neighboring row. Adding a speaker uses the first available `speaker-N`
ID, skipping IDs listed in the reviewed and original speakers and turns, as
well as retired IDs. The editor exposes the original wording and label for each
turn. Reviews saved by the earlier speaker-only prototype keep their edits.
Restoring their missing draft runs the local models on the same source and stores
that analysis alongside the existing turns.

## Local HTTP

`POST /upload?name=<filename>` takes raw MP4 bytes. A successful response includes
`name`, `duration` in seconds, `videoUrl`, `analysisUrl`, `reviewUrl`, and
`savedReview` (object or null). `videoUrl` serves exact source bytes and supports
single byte ranges. URLs are scoped to the upload session.

`POST` to `analysisUrl` returns the review, restoring a saved copy before running
models when available. This also recovers the original draft for older saved
reviews. `POST` to `reviewUrl` accepts one JSON action and returns the updated review.

- `{"turnId":"turn-1","text":"See the bear."}` saves the English dialogue.
- `{"turnId":"turn-1","speakerId":"speaker-2"}` assigns a speaker. Use `null` to clear it or `"new"` to create and assign a speaker.
- `{"mergeSpeaker":"speaker-3","into":"speaker-1"}` moves every reviewed turn from Speaker 3 to Speaker 1, clears `speakerSuggested` on those turns, and retires Speaker 3 from the current speaker list. Both IDs must be distinct and exist in the current list, or the action returns HTTP 400 and saves nothing. The merge clears approval, increments the revision once, and preserves `originalDraft`.
- `{"turnId":"turn-1","overlap":false}` clears the reviewed overlap flag. Use `true` to mark the turn as overlapping. A non-boolean value returns HTTP 400 and saves nothing.
- `{"turnId":"turn-1","joinNext":true}` joins the turn with the next one: the texts are joined with a space, the turn ends at the later of the two ends, keeps its ID and speaker (taking the next turn's speaker when it has none), and is flagged as overlapping if either was. The next turn is removed. Joining the last turn, or any value other than `true`, returns HTTP 400 and saves nothing.
- `{"turnId":"turn-1","splitAt":1.2}` splits strictly inside the turn at the specified time in seconds. The left row keeps its text and speaker. Fill in the new row's text and speaker before reapproval. A split later than the next row's start is refused with HTTP 400 and saves nothing, because the new row would break source order; retime the overlapping rows first.
- `{"turnId":"turn-1","start":0.75,"end":1.2}` saves new bounds in seconds on the uploaded analysis timeline.
- `{"names":{"Frank":"فهد"}}` saves the reviewer's Arabic name for each English character name. Keys are capitalized names and values are 1 to 30 Arabic letters and spaces, or the action returns HTTP 400 and saves nothing. It replaces any earlier `names`, clears approval and increments the revision once.
- `{"approveRevision":2}` approves exactly that revision, provided the transcript has at least one turn and every turn has dialogue and a speaker.

Invalid actions return HTTP 400 and a JSON `error`. Conflicts such as stale
approval or missing original draft return HTTP 409. Successful writes replace
the local review atomically.

## Dubbing input

Use an immutable snapshot of an approved review and the exact source bytes
identified by `sourceId`. Read reviewed `turns`, including the text, speaker IDs,
timing, and overlap flags. The original draft is available for comparison.
The overlap flag is a review note: dubbing reads it but does not refuse it.
Dubbing refuses a turn that starts before the previous turn's end, and a turn
with less than 0.3 s before the next turn starts (or before its own end, for the
last turn), naming the line by its start time. Keep `sourceId` and `revision` with every downstream
manifest.
