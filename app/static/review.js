const draftSection = document.querySelector("#transcript");
const analyzeButton = document.querySelector("#analyze-button");
const analysisStatus = document.querySelector("#analysis-status");
const dialogueTurns = document.querySelector("#dialogue-turns");
const originalVideo = document.querySelector("#preview-video");
const reviewActions = document.querySelector("#review-actions");
const approveButton = document.querySelector("#approve-button");
const approvalStatus = document.querySelector("#approval-status");

let analysisUrl = null;
let reviewUrl = null;
let currentDraft = null;
let playbackEnd = null;
let saving = false;
const pendingText = new Map();

originalVideo.addEventListener("timeupdate", () => {
  if (playbackEnd !== null && originalVideo.currentTime >= playbackEnd) {
    playbackEnd = null;
    originalVideo.pause();
  }
});
originalVideo.addEventListener("pause", () => { playbackEnd = null; });

function analysisMessage(message, error = false) {
  analysisStatus.textContent = message;
  analysisStatus.classList.toggle("error", error);
}

function updateApproval() {
  const ready = Boolean(currentDraft?.originalDraft && currentDraft.turns.length);
  reviewActions.hidden = !ready;
  if (!ready) return;
  const unassigned = currentDraft.turns.filter((turn) => turn.speakerId === null).length;
  approveButton.disabled = saving || currentDraft.approved || pendingText.size > 0 || unassigned > 0;
  if (currentDraft.approved) approvalStatus.textContent = "Transcript approved for dubbing.";
  else if (pendingText.size) approvalStatus.textContent = "Save your text edits before approving.";
  else if (unassigned) approvalStatus.textContent = "Assign a speaker to each line before approving.";
  else approvalStatus.textContent = "Approve once the dialogue and speakers are correct.";
}

function showDraft(draft, message, focusTarget) {
  dialogueTurns.replaceChildren();
  const canEdit = Boolean(reviewUrl && draft.originalDraft);
  analyzeButton.hidden = canEdit;
  const originals = new Map(draft.originalDraft?.turns.map((turn) => [turn.id, turn]));
  const originalSpeakers = new Map(draft.originalDraft?.speakers.map((speaker) => [speaker.id, speaker.name]));
  for (const turn of draft.turns) {
    const row = document.createElement("li");
    const seek = document.createElement("button");
    const start = turn.start.toFixed(2);
    seek.type = "button";
    seek.textContent = start + " s";
    seek.setAttribute("aria-label", "Play dialogue at " + start + " seconds");
    seek.addEventListener("click", () => {
      playbackEnd = turn.end;
      originalVideo.currentTime = turn.start;
      originalVideo.scrollIntoView({ block: "nearest" });
      originalVideo.play().catch(() => {
        playbackEnd = null;
        analysisMessage("Use the original preview controls to play this line.", true);
      });
    });
    const dialogue = document.createElement("div");
    const speaker = document.createElement("select");
    speaker.disabled = !canEdit;
    speaker.setAttribute("aria-label", "Speaker for dialogue at " + start + " seconds");
    speaker.add(new Option("Unassigned", ""));
    for (const entry of draft.speakers) speaker.add(new Option(entry.name, entry.id));
    speaker.add(new Option("Add new speaker", "new"));
    speaker.value = turn.speakerId ?? "";
    const caption = document.createElement("span");
    const updateCaption = () => {
      const notes = [];
      if (turn.speakerSuggested) notes.push("Includes a suggested assignment");
      if (!turn.speakerId) notes.push("Needs speaker review");
      if (turn.overlap) notes.push("Overlapping speech");
      caption.textContent = notes.join(" · ");
      caption.hidden = notes.length === 0;
    };
    updateCaption();
    speaker.addEventListener("change", () => saveReview(
      { turnId: turn.id, speakerId: speaker.value || null }, speaker.id, "Speaker edit saved on this Mac.",
    ));
    speaker.id = turn.id + "-speaker";
    const text = document.createElement("textarea");
    text.id = turn.id + "-text";
    text.setAttribute("aria-label", "English dialogue at " + start + " seconds");
    text.rows = 2;
    text.maxLength = 1000;
    text.readOnly = !canEdit;
    text.value = pendingText.get(turn.id) ?? turn.text;
    const save = document.createElement("button");
    save.type = "button";
    save.className = "save-line";
    save.id = turn.id + "-save";
    save.textContent = "Save line";
    save.hidden = !canEdit || !pendingText.has(turn.id);
    save.setAttribute("aria-label", "Save dialogue at " + start + " seconds");
    text.addEventListener("input", () => {
      if (text.value === turn.text) pendingText.delete(turn.id);
      else pendingText.set(turn.id, text.value);
      save.hidden = !pendingText.has(turn.id);
      updateApproval();
    });
    save.addEventListener("click", () => {
      if (!text.value.trim()) {
        analysisMessage("Enter dialogue before saving this line.", true);
        text.focus();
        return;
      }
      saveReview({ turnId: turn.id, text: text.value }, text.id, "Dialogue edit saved on this Mac.");
    });
    dialogue.append(speaker, caption, text);
    const original = originals.get(turn.id);
    if (original) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Original draft";
      const transcription = document.createElement("p");
      const name = originalSpeakers.get(original.speakerId) ?? "Unassigned";
      transcription.textContent = name + " · " + original.text;
      details.append(summary, transcription);
      dialogue.append(details);
    }
    dialogue.append(save);
    row.append(seek, dialogue);
    dialogueTurns.append(row);
  }
  if (focusTarget) document.getElementById(focusTarget)?.focus({ preventScroll: true });
  updateApproval();
  const summary = draft.turns.length
    ? draft.turns.length + " dialogue turns. Check the draft against the original."
    : "No dialogue was found in this clip.";
  analysisMessage(message || summary);
}

async function saveReview(edit, focusTarget, successMessage) {
  if (saving || !reviewUrl) return;
  const requested = reviewUrl;
  saving = true;
  analyzeButton.disabled = true;
  for (const control of dialogueTurns.querySelectorAll("select, textarea, .save-line")) control.disabled = true;
  updateApproval();
  analysisMessage("Saving review…");
  let message = successMessage;
  let failed = false;
  try {
    const response = await fetch(requested, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(edit),
    });
    const saved = await response.json();
    if (!response.ok) {
      message = saved.error;
      failed = true;
    } else if (requested === reviewUrl) {
      if ("text" in edit) pendingText.delete(edit.turnId);
      currentDraft = saved;
    }
  } catch {
    message = "Could not confirm the review was saved. Check that the app is running and try again.";
    failed = true;
  } finally {
    if (requested === reviewUrl) {
      saving = false;
      analyzeButton.disabled = false;
      showDraft(currentDraft, message, focusTarget);
      if (failed) analysisMessage(message, true);
    }
  }
}

approveButton.addEventListener("click", () => {
  if (!approveButton.disabled) {
    saveReview({ approveRevision: currentDraft.revision }, approvalStatus.id, "Transcript approved and saved on this Mac.");
  }
});

document.addEventListener("video-prepared", (event) => {
  analysisUrl = event.detail.analysisUrl;
  reviewUrl = event.detail.reviewUrl;
  currentDraft = event.detail.savedReview;
  saving = false;
  pendingText.clear();
  playbackEnd = null;
  dialogueTurns.replaceChildren();
  draftSection.hidden = false;
  analyzeButton.disabled = false;
  analyzeButton.hidden = false;
  analyzeButton.textContent = "Analyze dialogue";
  updateApproval();
  if (currentDraft) {
    if (!currentDraft.originalDraft) analyzeButton.textContent = "Restore original draft";
    showDraft(currentDraft, currentDraft.originalDraft
      ? "Restored the saved transcript review."
      : "Speaker edits restored. Restore the original draft to continue reviewing.");
  } else {
    analysisMessage("Generate draft text and speaker labels on this Mac.");
  }
});

analyzeButton.addEventListener("click", async () => {
  if (analyzeButton.disabled || !analysisUrl) return;
  const requested = analysisUrl;
  analyzeButton.disabled = true;
  analysisMessage("Transcribing and identifying speakers…");
  try {
    const response = await fetch(requested, { method: "POST" });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Dialogue analysis failed. Try again.");
    if (requested === analysisUrl) {
      currentDraft = result;
      analyzeButton.textContent = "Analyze dialogue";
      showDraft(currentDraft);
    }
  } catch (error) {
    if (requested === analysisUrl) {
      const message = error instanceof TypeError || error instanceof SyntaxError
        ? "The local server stopped responding. Try again." : error.message;
      analysisMessage(message, true);
    }
  } finally {
    if (requested === analysisUrl) analyzeButton.disabled = false;
  }
});
