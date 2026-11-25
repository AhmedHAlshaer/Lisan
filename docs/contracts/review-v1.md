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
| `revision` | Nonnegative integer, incremented by each saved dialogue or speaker edit |
| `approved` | Boolean, initially false and cleared by each edit |
| `speakers` | Array of `{id, name}` with unique string IDs scoped to this source |
| `turns` | Array of reviewed turns in source order |
| `originalDraft` | The analysis snapshot with its own `version`, `speakers`, and `turns` |

A turn contains the following fields.

| Field | Shape |
| --- | --- |
| `id` | Stable string, unique within the source |
| `start`, `end` | Seconds from clip start, with `0 <= start < end` within the analysis timeline |
| `text` | English dialogue. Edits are trimmed and limited to 1,000 characters |
| `speakerId` | A speaker ID from the containing snapshot, or null when unassigned |
| `overlap` | Boolean flag for detected simultaneous speech |
| `speakerSuggested` | Boolean flag for an inferred boundary assignment. A manual assignment clears it |

Text and speaker edits keep the turn's ID, time bounds, and overlap flag.
Adding a speaker creates a stable new ID. The editor exposes the original
wording and label for each turn. Reviews saved by the earlier speaker-only
prototype keep their edits. Restoring their missing draft runs the local models
on the same source and stores that analysis alongside the existing turns.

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
- `{"approveRevision":2}` approves exactly that revision, provided the transcript has at least one turn and every turn has a speaker.

Invalid actions return HTTP 400 and a JSON `error`. Conflicts such as stale
approval or missing original draft return HTTP 409. Successful writes replace
the local review atomically.

## Dubbing input

Use an immutable snapshot of an approved review and the exact source bytes
identified by `sourceId`. Read reviewed `turns`, including the text, speaker IDs,
and timing. The original draft is available for comparison. Keep overlap
visible to the dubbing job and reject ambiguous processing when the next stage
cannot handle it. Keep `sourceId` and `revision` with every downstream manifest.
