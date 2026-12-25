const draftSection = document.querySelector("#transcript");
const analyzeButton = document.querySelector("#analyze-button");
const analysisStatus = document.querySelector("#analysis-status");
const speakersSection = document.querySelector("#review-speakers");
const speakersTitle = document.querySelector("#review-speakers-title");
const speakerList = document.querySelector("#speaker-list");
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
const pendingTiming = new Map();

originalVideo.addEventListener("timeupdate", () => {
  if (playbackEnd !== null && originalVideo.currentTime >= playbackEnd) {
    playbackEnd = null;
    originalVideo.pause();
  }
});
originalVideo.addEventListener("pause", () => { playbackEnd = null; });

let rowNotice = null;

function turnNotice(controls, turn) {
  // Show a refusal beside the pressed row, where it can't be scrolled out of view.
  controls.querySelector(".turn-notice")?.remove();
  if (rowNotice?.turnId !== turn.id) return;
  const notice = document.createElement("p");
  notice.className = "message error turn-notice";
  notice.setAttribute("role", "alert");
  notice.textContent = rowNotice.message;
  controls.append(notice);
}

function refuseOnRow(controls, turn, message) {
  rowNotice = { turnId: turn.id, message };
  analysisMessage(message, true);
  // Only the latest refusal stays on screen.
  for (const notice of dialogueTurns.querySelectorAll(".turn-notice")) notice.remove();
  turnNotice(controls, turn);
}

function analysisMessage(message, error = false) {
  analysisStatus.textContent = message;
  analysisStatus.classList.toggle("error", error);
}

function updateApproval() {
  const ready = Boolean(currentDraft?.originalDraft && currentDraft.turns.length);
  reviewActions.hidden = !ready;
  if (!ready) return;
  const unassigned = currentDraft.turns.filter((turn) => turn.speakerId === null).length;
  const missingText = currentDraft.turns.some((turn) => !turn.text.trim());
  approveButton.disabled = saving || currentDraft.approved || Boolean(pendingText.size || pendingTiming.size
    || unassigned || missingText);
  if (currentDraft.approved) approvalStatus.textContent = "Transcript approved for dubbing.";
  else if (pendingText.size || pendingTiming.size) approvalStatus.textContent = "Save your edits before approving.";
  else if (unassigned) approvalStatus.textContent = "Assign a speaker to each line before approving.";
  else if (missingText) approvalStatus.textContent = "Enter dialogue for each line before approving.";
  else approvalStatus.textContent = "Approve once the dialogue and speakers are correct.";
}

function timingControls(turn, hasNext) {
  const controls = document.createElement("div");
  controls.className = "turn-tools";
  const split = document.createElement("button");
  split.type = "button";
  split.textContent = "Split at playhead";
  split.setAttribute("aria-label", `Split at playhead for dialogue at ${turn.start.toFixed(2)} seconds`);
  split.id = turn.id + "-split";
  split.addEventListener("click", () => {
    if (pendingText.has(turn.id) || pendingTiming.has(turn.id)) {
      refuseOnRow(controls, turn, "Save this line’s edits before splitting it.");
      return;
    }
    const point = Math.round(originalVideo.currentTime * 1000) / 1000;
    if (!(turn.start < point && point < turn.end)) {
      refuseOnRow(controls, turn, "Move the playhead inside this dialogue turn before splitting.");
      return;
    }
    originalVideo.pause();
    saveReview({ turnId: turn.id, splitAt: point }, split.id, "Turn split. Correct the text and speaker for both rows.");
  });
  const join = document.createElement("button");
  join.type = "button";
  join.textContent = "Join with next line";
  join.hidden = !hasNext;
  join.setAttribute("aria-label", `Join with next line for dialogue at ${turn.start.toFixed(2)} seconds`);
  join.id = turn.id + "-join";
  join.addEventListener("click", () => {
    if (pendingText.size || pendingTiming.size) {
      refuseOnRow(controls, turn, "Save or undo your unsaved edits before joining lines.");
      return;
    }
    saveReview({ turnId: turn.id, joinNext: true }, join.id, "Lines joined. Check the text and speaker.");
  });
  const timing = document.createElement("details");
  timing.open = pendingTiming.has(turn.id);
  const summary = document.createElement("summary");
  const at = `for dialogue at ${turn.start.toFixed(2)} seconds`;
  summary.textContent = "Edit timing";
  summary.setAttribute("aria-label", `Edit timing ${at}`);
  const form = document.createElement("form");
  form.className = "turn-timing";
  const fields = ["start", "end"].map((key) => {
    const label = document.createElement("label");
    label.textContent = key === "start" ? "Start (s)" : "End (s)";
    const field = document.createElement("input");
    field.className = "field";
    field.id = turn.id + "-" + key;
    field.setAttribute("aria-label", `${key === "start" ? "Start" : "End"} in seconds ${at}`);
    field.type = "number";
    field.required = true;
    field.min = 0;
    field.step = "any";
    field.value = pendingTiming.get(turn.id)?.[key] ?? turn[key];
    label.append(field);
    form.append(label);
    return field;
  });
  const [start, end] = fields;
  const save = document.createElement("button");
  save.type = "submit";
  save.textContent = "Save timing";
  save.setAttribute("aria-label", `Save timing ${at}`);
  save.disabled = !pendingTiming.has(turn.id);
  form.addEventListener("input", () => {
    const changed = start.valueAsNumber !== turn.start || end.valueAsNumber !== turn.end;
    if (changed) pendingTiming.set(turn.id, { start: start.value, end: end.value });
    else pendingTiming.delete(turn.id);
    save.disabled = !changed;
    updateApproval();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (save.disabled) return;
    saveReview({ turnId: turn.id, start: start.valueAsNumber, end: end.valueAsNumber },
      summary.id, "Timing saved on this Mac.");
  });
  summary.id = turn.id + "-timing";
  form.append(save);
  timing.append(summary, form);
  controls.append(split, join, timing);
  turnNotice(controls, turn);
  return controls;
}

function showSpeakers(speakers, canEdit) {
  speakerList.replaceChildren();
  speakersSection.hidden = speakers.length === 0;
  for (const source of speakers) {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = source.name;
    const merge = document.createElement("select");
    merge.id = source.id + "-merge";
    merge.setAttribute("aria-label", `Merge ${source.name} into another speaker`);
    merge.disabled = !canEdit || saving || speakers.length < 2;
    merge.add(new Option("Merge into…", ""));
    for (const target of speakers) {
      if (target.id !== source.id) merge.add(new Option(target.name, target.id));
    }
    merge.addEventListener("change", () => {
      const target = speakers.find((speaker) => speaker.id === merge.value);
      merge.value = "";
      if (merge.disabled || !target) return;
      if (!window.confirm(`Merge ${source.name} into ${target.name}? All of ${source.name}'s lines move to ${target.name}.`)) return;
      speakersTitle.focus({ preventScroll: true });
      saveReview({ mergeSpeaker: source.id, into: target.id }, merge.id,
        `Merged ${source.name} into ${target.name}.`);
    });
    row.append(name, merge);
    speakerList.append(row);
  }
}

function speakerCheckNotice(turn, check, speakers, canEdit, originalSpeakers = new Map()) {
  // A split gives a hidden second voice a new speaker; it shows and undoes like a move.
  const moved = ["move", "split"].includes(check?.kind);
  if (!check || turn.speakerId !== (moved ? check.to : check.from)) return null;
  const notice = document.createElement("span");
  const previous = speakers.find(({ id }) => id === check.from);
  const previousName = previous?.name ?? originalSpeakers.get(check.from) ?? check.from;
  notice.textContent = moved ? `Moved from ${previousName}` : (check.reason ?? "Check speaker");
  if (moved && canEdit && previous) {
    const undo = document.createElement("button");
    undo.type = "button";
    undo.textContent = "Undo";
    undo.disabled = saving;
    undo.setAttribute("aria-label", `Undo speaker move for dialogue at ${turn.start.toFixed(2)} seconds`);
    undo.addEventListener("click", () => saveReview(
      { turnId: turn.id, speakerId: check.from }, turn.id + "-speaker", "Original speaker restored.",
    ));
    notice.append(" · ", undo);
  }
  return notice;
}

function showDraft(draft, message, focusTarget) {
  dialogueTurns.replaceChildren();
  const canEdit = Boolean(reviewUrl && draft.originalDraft);
  showSpeakers(draft.speakers, canEdit);
  analyzeButton.hidden = canEdit;
  const checks = new Map();
  for (const check of draft.speakerChecks ?? []) {
    if (!checks.has(check.turnId)) checks.set(check.turnId, []);
    checks.get(check.turnId).push(check);
  }
  const originals = new Map(draft.originalDraft?.turns.map((turn) => [turn.id, turn]));
  const originalSpeakers = new Map(draft.originalDraft?.speakers.map((speaker) => [speaker.id, speaker.name]));
  for (const [index, turn] of draft.turns.entries()) {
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
    text.className = "field";
    text.id = turn.id + "-text";
    text.setAttribute("aria-label", "English dialogue at " + start + " seconds");
    text.rows = 2;
    text.maxLength = 1000;
    text.readOnly = !canEdit;
    text.value = pendingText.get(turn.id) ?? turn.text;
    if (!turn.text) text.placeholder = "Enter English dialogue";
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
    dialogue.append(speaker, caption);
    for (const check of checks.get(turn.id) ?? []) {
      const notice = speakerCheckNotice(turn, check, draft.speakers, canEdit, originalSpeakers);
      if (notice) dialogue.append(notice);
    }
    const original = originals.get(turn.originalTurnId ?? turn.id);
    if (turn.overlap || original?.overlap) {
      const overlap = document.createElement("button");
      overlap.type = "button";
      overlap.className = "overlap-toggle";
      overlap.id = turn.id + "-overlap";
      overlap.disabled = !canEdit || saving;
      overlap.textContent = turn.overlap ? "Speakers take turns here" : "Mark as overlapping";
      overlap.setAttribute("aria-label", `${overlap.textContent} for dialogue at ${start} seconds`);
      overlap.addEventListener("click", () => saveReview(
        { turnId: turn.id, overlap: !turn.overlap }, overlap.id, "Overlap edit saved on this Mac.",
      ));
      dialogue.append(overlap);
    }
    dialogue.append(text);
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
    if (canEdit) dialogue.append(timingControls(turn, index + 1 < draft.turns.length));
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
  for (const select of speakerList.querySelectorAll("select")) select.disabled = true;
  for (const control of dialogueTurns.querySelectorAll("select, textarea, input, button")) control.disabled = true;
  updateApproval();
  rowNotice = null;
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
      if ("start" in edit) pendingTiming.delete(edit.turnId);
      if ("splitAt" in edit) {
        const left = saved.turns.findIndex((turn) => turn.id === edit.turnId);
        focusTarget = saved.turns[left + 1].id + "-text";
      }
      if ("mergeSpeaker" in edit) {
        focusTarget = saved.speakers.length > 1 ? edit.into + "-merge" : speakersTitle.id;
      }
      currentDraft = saved;
      document.dispatchEvent(new CustomEvent("review-changed"));
    }
  } catch {
    message = "Could not confirm the review was saved. Check that the app is running and try again.";
    failed = true;
  } finally {
    if (requested === reviewUrl) {
      saving = false;
      analyzeButton.disabled = false;
      if (failed && typeof edit.turnId === "string") rowNotice = { turnId: edit.turnId, message };
      showDraft(currentDraft, message, focusTarget);
      if (failed) analysisMessage(message, true);
    }
  }
}

document.addEventListener("review-replaced", (event) => {
  // Another panel (Dub it's names editor) saved this review; show the new revision.
  if (!currentDraft || !event.detail || event.detail.sourceId !== currentDraft.sourceId) return;
  currentDraft = event.detail;
  showDraft(currentDraft, "Names saved. The transcript needs approval again before a manual dub.");
});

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
  pendingTiming.clear();
  rowNotice = null;
  playbackEnd = null;
  dialogueTurns.replaceChildren();
  speakerList.replaceChildren();
  speakersSection.hidden = true;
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
