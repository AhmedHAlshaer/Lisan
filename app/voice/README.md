# Local Arabic voice stage

Run from the repository root with the existing isolated Chatterbox runtime.
Put inputs and results in a private local job directory.

```sh
voice_home="$HOME/Library/Application Support/Language Converter/Voice Test"
"$voice_home/chatterbox-venv/bin/python" -B -m app.voice \
  "$job_dir" "$job_dir/review.json" palestinian "$job_dir/adapted.json" \
  --source-wav "$job_dir/analysis.wav"
```

`--source-wav` uses mono PCM16 audio on the source timeline. For each speaker it
chooses the longest calm turn without overlap: no "!" in the reviewed English and
no clipped samples, because the voice model copies a shouted sample into every
line. It falls back to a shouted turn only when the speaker has nothing calmer,
and never uses a turn more than 25 dB below the speaker's loudest one (near
silence). It also extracts a second clean turn of at least 1 s for retry when
available. A dialogue
stem on the same timeline can improve the reference; samples keep the source's
rate, so the dub passes the 48 kHz stem it separates from the original media
(the actor's voice above 8 kHz is in the sample) and models that need 16 kHz
resample it themselves. Use
`--references "$job_dir/references.json"` with already extracted clean WAVs.
The JSON is the v1 array of rows with `speakerId`, `start`, `end`, and
`audioPath`. Each reference window must be inside a reviewed, non-overlapping
turn of that speaker. Check the reference by ear if music, noise or another
speaker may have bled into its audio.

For the faster candidate, use `"$voice_home/omnivoice-venv/bin/python"` and add
`--provider omnivoice`. Chatterbox samples on CPU. OmniVoice uses MPS when
available and otherwise CPU. OmniVoice prefers the installed
[Replica Harf EG checkpoint](https://huggingface.co/tokenaii/Replica-Harf-EG/tree/85ea014605425bb41a9936e07909dc9118005565)
for Egyptian Arabic and the installed
[Replica Harf SA checkpoint](https://huggingface.co/tokenaii/Replica-Harf-SA/tree/f7f8ce850894738f97a8b818f660d09f6a02b351)
for Saudi Arabic. Install the corresponding revision in the Hugging Face cache
under `$voice_home/hf-cache/hub`. OmniVoice uses Lahgtna for Palestinian Arabic
and falls back to it when the matching Replica snapshot is missing or incomplete.
Chatterbox uses its Lahgtna checkpoint. Screening and the English transcript of
the reference that OmniVoice conditions on use Cohere Transcribe Arabic
(`CohereLabs/cohere-transcribe-arabic-07-2026`, gated: accept its terms on
Hugging Face, then download it into the cache) on MPS when available. Without
it, or in a runtime whose transformers lacks it (today the Chatterbox venv),
screening falls back to local Whisper Base. Cohere's silence, noise and music
tags never count as words. The cache defaults to `$voice_home/hf-cache` and can be
set with `--cache`. `--checkpoint` selects a compatible local checkpoint
directory. Keep the dialect choice consistent with the adapted manifest.

Bracketed reviewer notes such as `[غير واضح]` stay in the review text but are
dropped from what is voiced and screened.

The stage tries each confirmed line up to three times with the same approved
words and speaker. On a cue overrun, OmniVoice targets a shorter duration and
Chatterbox uses a smaller token budget. Retries keep the primary reference and
vary seed and sampling strategy. Only unconfirmed reference speech triggers a
switch to the alternate; the same error there switches back to the primary. Once a line has
overrun, later attempts keep the shorter cue target. With explicit `--references`, a retry
uses the supplied reference.

OmniVoice uses a syllable-based duration floor for short Arabic lines, even on
cue-fit retries, unless the available room is shorter. If speech stays loud
right before the decoder padding, screening reports `cut_ending` and retries
with more speech time when the cue has room. Cut endings are never kept as
best-effort takes.

Each attempt screens decoded mono PCM, word coverage, unexpected
repetition and the ending from the Arabic transcript. Chatterbox also requires a
natural EOS without a forced stop. OmniVoice checks that its fixed-length
decoder filled the codec tokens. Its fixed-length check records decoder
completion. The tests for spoken completeness are still based on ASR.
The decoded take must fit between its cue start and the next line's start (the
silence after a cue is usable; the last line runs on to the end of the video),
after rounding to 48 kHz frames and accounting for the export resampler's output
length. An overlong take triggers a retry. OmniVoice targets the shorter of that
room and an estimated natural length for the text (0.35 s plus 13 characters per
second), so a one-word line is not stretched across a long cue, and budgets for
its built-in padding. A forced duration (first pass, cue-fit and ending retries,
timing retakes) is never shorter than that natural length divided by
`MAX_SQUEEZE` (`app/pacing.py`). A line too long for its room at that pace, even
after the shorter-wording request, fills its room as a last resort, but its speech
is never faster than `MAX_SQUEEZE_LAST_RESORT` (1.35; a bounded pace the owner keeps
for now so a line stays Arabic, pending their policy decision). Both paces are
measured on speech: the provider's padding is never counted as room to speak in.
`timing.json` reports that line unresolved. A line too long even for that is not
voiced: its one attempt fails as `too_long_for_slot` (the slot is the same on every
attempt, so it is not retried), never as a `take_exceeds_cue` the floor caused, and
the original audio stays. `timing.json` lists it unresolved, and is written even
when no line kept a take. Timing retakes and stretches keep the speech (the take
less its padding) at or above the `MAX_SQUEEZE` floor. Screening compares digits 0
to 99 as Arabic number words.

The last line's slot ends at the video's end as probed at upload (`media-end` in
the upload folder, passed as `--media-end`), not where an audio file ends: an MP4's
audio track, and so its analysis WAV and dialogue stem, may stop before its video.
An upload without that file (older uploads) keeps the last line within its cue.

When the English line hesitates or corrects itself (commas around "I mean", a
repeated word, "uh"/"um", an ellipsis or a dash) and the Arabic has pause
punctuation (، , … — –), OmniVoice and Chatterbox voice the line phrase by
phrase with the same voice, reference and seed, joined with
`HESITATION_PAUSE_SECONDS` of silence. Each Arabic mark takes the nearest English
pause mark (or unmarked hesitation) by how far into the line it falls, counted in
words, so a comma the Arabic drops or adds does not shift the others. A mark nearest
English punctuation outside the hesitation, such as the comma after "Emo" in "Emo,
look. But I mean, listen.", gets no pause; in "Listen, friend. I mean, leave now."
the one Arabic comma, at the self-correction, pauses even though the Arabic drops the
vocative comma. The joined take is screened, converted and timed as one take. Only a
joined take's ending check looks at its last phrase alone, so the joins' digital
silence is not taken for background noise; any other take is judged whole. Each
phrase is seeded alike, and the generators are restored afterwards, so the takes
after it draw as they would have. When the phrases cannot fit their share of the
room at `MAX_SQUEEZE` (the same check adaptation used to ask for a shorter wording),
the line is not marked as phrased: it is voiced and screened whole, and the log says
its pauses were dropped. The phrased try comes first and is not counted as an
attempt. If it fails screening or cannot be built, the line gets its usual attempts,
spoken in one go.

When all attempts fail strict screening, the stage keeps the closest attempt
whose only issues are missing words, transcript mismatch, or an unconfirmed
ending, provided it preserves all negations. It marks that take as
`best_effort` for line review. If no such take exists, the original audio stays.

`voice.json` is the v1 result. `takes` preserve the reviewed cue windows and list
the decoded WAV duration. A take can be shorter than its cue. `failures`
record why each unsuccessful turn needs attention. Zero attempts means the
stage needs a usable reference or spoken script before it can synthesize.
An unresolved adapted line stays in the adaptation manifest. After resolving
the input or choosing another provider, rerun the command. The new manifest is
written atomically and prior audio remains available.

For callers, `extract_references`, `generate_takes`, and the manifest reader
and writer can also be imported directly. The result describes automated
screening. Listen to the source and each accepted take to check speaker
resemblance, emotion, continuity, dialect pronunciation and any ASR errors.

## Speech evidence for tone match

Export runs `app.voice.heard` with the local voice runtime over the dialogue
estimate produced by the export's separation. The recognizer counts how many
reviewed English words it hears under each cue. A line without sufficient
evidence keeps its own tone. See `app/export/README.md`.

## Voice model fallback

The dub server runs the provider chosen with `--voice-provider` (default `omnivoice`) first. Lines that
provider could not voice after its retries are sent to the other installed provider
(OmniVoice and Chatterbox back each other up). A line that both providers fail keeps
its original audio in the export and is listed as kept English, as long as at
least one line was voiced; with no voiced line at all the dub fails. A provider whose runtime is
missing or cannot start is skipped, so a machine with only one runtime still dubs.

## Actor voices

With `--voices actors` each speaker is voiced from a copy of the original
actor. The default is `--voices designed` converted to the actor (below), which
kept the Egyptian delivery better by ear on 2026-12-20. With `--source-wav`, a speaker with two or more calm, audible,
non-overlapping turns gets one sample of up to 12 s of them, longest first, with
0.25 s gaps between. One turn is often mostly silence, and a voice copied from one
drifts. The joined sample's window names its first turn. A speaker with one calm
turn keeps the reference above.

A speaker with less than 3 s of calm, clean speech gets a designed voice instead
(see below), when OmniVoice and the gender classifier are available. Every other
speaker keeps their actor. The decision is saved in `designed-voices.json` like any
designed voice, so `{}` there means every speaker copies their actor.

The gender classifier also screens each take of a copied actor. A take is rejected
as `wrong_voice` when the classifier is at least 80% sure it has the other gender's
voice. The retry keeps the reference, and such a take is never kept as best effort. Speakers whose gender is unclear, designed voices and takes
under 0.5 s are not screened.

### Cleaning the actors' samples

`--clean-references` removes music and noise from each copied actor's samples with
ClearerVoice (`MossFormer2_SE_48K`) before they are used. It is off by default until
a listening test shows it helps. The server takes the same `--clean-references`
setting and passes it to every voice run. Designed voices are never cleaned.

ClearerVoice runs in its own runtime, `$voice_home/enhance-venv` by default
(`--enhance-python`), with its checkpoints in `$voice_home/clearvoice`
(`--enhance-models`). Each cleaned copy is written beside its sample as
`<name>-clean.wav` at the sample's own rate and keeps the sample's source window.
If the runtime is missing, fails, or takes longer than 15 minutes, the stage logs a
warning, removes any partial copies and uses the uncleaned samples, so the dub
still finishes. The app runs the voice stage offline, so download the checkpoint
once by running the voice stage with `--clean-references` from a terminal.

### Converting takes to the actor

`--convert-to-actor` changes each take's voice to its actor's with Seed-VC, keeping
the wording, timing and pronunciation the voice model gave it. Screening checks the
converted take, and its `provider` reads, for example, `omnivoice+seed-vc`. The voice
CLI leaves it off unless asked; the server turns it on (`--no-convert-to-actor` turns
it off).

Seed-VC invents sound where a take is silent, such as a burst just after the last
word, so a converted take keeps the original's length and only sounds within 40 ms
of the original's speech (10 ms frames within 50 dB of its loudest, with 10 ms
fades). Seed-VC can also blur a short line, such as a one-word greeting or a name,
past recognition. Each converted take is therefore transcribed and screened like any
take, but judged against its own unconverted take, not a perfect transcript.
A best-effort take can stay converted. A conversion that loses words or negations,
introduces hard issues, or drops similarity by more than 0.05 is rejected.
Plain takes with hard screening failures skip conversion. Other takes get up to
two Seed-VC attempts with different seeds. A failed conversion can trigger fresh
synthesis only while the worker is running and an actor sample is available.

Seed-VC runs in its own runtime, `$voice_home/seedvc-venv` by default
(`--seedvc-python`), from a Seed-VC checkout in `$voice_home/seed-vc-src`
(`--seed-vc`), and writes its log to `conversion.log` in the job directory. If it
doesn't start within 10 minutes, or a conversion takes longer than 2 minutes,
the stage stops waiting for Seed-VC. Any accepted take left unconverted when
conversion was requested (including missing actor samples) has the
`voice not matched` manifest check and appears under “Check this line” in the
dub. The run summary counts these exceptions, and a rerun screens flagged
lines again rather than reusing them. On 2026-12-20, Replica Harf EG takes converted this way were preferred by
ear over both plain designed voices and copied actors, on two Egyptian clips.

### Comparing the approaches by ear

Copying the actor directly can carry the English accent of the sample into the
Arabic. Speaking with a designed dialect voice and converting it to the actor may
avoid that. To compare them on one clip, copy the job directory once per approach
(the choice of designed voices is saved per job) and run, from the repository root:

```sh
py="$voice_home/omnivoice-venv/bin/python"
voice() {  # voice <job copy> [settings...]
  "$py" -B -m app.voice "$1" "$1/review.json" saudi "$1/adapted.json" \
    --source-wav "$1/analysis.wav" --provider omnivoice "${@:2}"
}
voice "$job_dir-designed"
voice "$job_dir-direct" --voices actors
voice "$job_dir-convert" --convert-to-actor
```

Each run lists its takes in its `voice.json`. Listen for likeness to the actor,
accent, complete lines and each speaker keeping one voice, in each dialect, on at
least two clips.

## Designed voices

With `--voices designed` (the default) every speaker is voiced from a clean designed
voice instead of a copy of the actor. In the dub server, each speaker's gender comes
from `gemma4:12b-it-qat` in Ollama (`app/gender_model.py`): every non-overlapped line
of at least 0.6 s gives a voice vote (its 16 kHz mono audio: man, woman, child or
unclear) and a frame vote (the video frame at its middle: male, female or unclear);
a speaker is decided when there are at least two male or female votes and the winner
has at least 60% of them. Only a one-word answer votes; a longer or hedged reply
abstains. Clues in the words still override it. When that model is missing or fails,
stops an answer at its token limit, or has no complete separated dialogue stem
covering every line, the classifier below decides for that run only and its decision
is not saved. A gender classifier
(`prithivMLmods/Common-Voice-Gender-Detection`, in the model cache) votes over each
speaker's non-overlapping turns of at least 0.5 s, weighted by length; a
decisive vote needs at least 65% agreement. On separated dialogue only,
median F0 above 200 Hz chooses female and below 135 Hz chooses male, overriding
a conflicting vote. Within the inclusive 135–200 Hz band, a decisive vote stands.
Otherwise, relative pitch can decide female only above the band midpoint (167.5 Hz)
and at least 1.5× the highest decided male's F0. It can decide male only below
the midpoint and at most 1/1.5× the lowest decided female's F0. A relative
decision requires a measured opposite-gender anchor and cannot override a
classifier leaning (at least 55%). Pitch alone may decide when there is no
classifier vote (for example, all turns are too short or overlapped), with the
same ratio and midpoint requirements for relative pitch. With no dialogue stem,
the classifier alone decides. Unknown speakers' lines get a visible,
non-blocking review note and count toward `genderUnknownCount` in the run summary.
Translation and voice design use the same gender decision;
pitch also helps select a distinct description within that gender.
For standalone voice runs, pass `--separated-dialogue` only when the source WAV
is a dialogue stem. OmniVoice designs one sample per description, reused across
that speaker's lines.

The first voice pass of a job settles its voices once in `designed-voices.json`
(created only if absent, never replaced; a pass that loses a race uses the winner's voices) with each pass's samples in a fresh folder under `designed-voices/`; those
two paths are reserved. Every later pass and the fallback provider reuse that decision,
so a speaker never changes voice mid-dub. That is why the dub server runs
OmniVoice first: a first pass by Chatterbox, which cannot design, settles the job on
copied actors. A speaker whose gender is unclear, a speaker beyond the nine
descriptions per gender, a missing classifier, or a failed design keeps the copied
actor voice.
