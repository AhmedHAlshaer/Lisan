const dubStudio = document.querySelector("#dub-studio");
const dubDialect = document.querySelector("#dub-dialect");
const dubGenerate = document.querySelector("#dub-generate");
const dubStatus = document.querySelector("#dub-status");
const dubLines = document.querySelector("#dub-lines");
const dubControls = document.querySelector("#dub-preview-controls");
const dubEnglish = document.querySelector("#dub-english");
const dubArabic = document.querySelector("#dub-arabic");
const dubDownload = document.querySelector("#dub-download");
const dubVideo = document.querySelector("#dub-video");
const dubPlaybackError = document.querySelector("#dub-playback-error");
const previewTitle = document.querySelector("#preview-title");

const stageMessages = {
  adapting: "Adapting the approved dialogue…",
  review: "Check the Arabic wording against the reviewed English and confirm each flagged line.",
  voice: "Generating and screening speaker voices…",
  exporting: "Mixing the soundtrack and exporting MP4…",
  done: "Dub ready. Switch previews or download the MP4 above.",
};
const taskStages = new Set(["adapting", "voice", "exporting"]);
const dubJobs = new Map();
let dubUrl = null;
let dubRevision = null;
let dubPoll = null;
let videoTransfer = null;

function populateManualDialects() {
  dubDialect.replaceChildren(...window.LC.DIALECTS.map((dialect) => {
    const label = dialect.ready ? dialect.fullName : `${dialect.fullName} (Coming next)`;
    const option = new Option(label, dialect.id);
    option.disabled = !dialect.ready;
    return option;
  }));
  dubDialect.value = window.LC.selectedDialect().id;
}

function switchDubPreview(target, sync = true) {
  const from = dubVideo.hidden ? originalVideo : dubVideo;
  if (target === from) return;
  const position = videoTransfer?.position ?? from.currentTime;
  const playing = videoTransfer?.playing ?? !from.paused;
  videoTransfer?.controller.abort();
  videoTransfer = null;
  from.pause();
  playbackEnd = null;
  from.hidden = true;
  target.hidden = false;
  dubEnglish.setAttribute("aria-pressed", String(target === originalVideo));
  dubArabic.setAttribute("aria-pressed", String(target === dubVideo));
  previewTitle.textContent = target === dubVideo ? "Arabic preview" : "Original preview";
  dubPlaybackError.hidden = true;
  if (!sync) return;
  target.volume = from.volume;
  target.muted = from.muted;
  target.playbackRate = from.playbackRate;
  const restore = () => {
    videoTransfer = null;
    target.currentTime = Math.min(position, target.duration);
    if (playing) target.play().catch(() => {
      if (!target.hidden) {
        dubPlaybackError.textContent = "Use the preview controls to resume playback.";
        dubPlaybackError.hidden = false;
      }
    });
  };
  if (target.readyState) restore();
  else {
    const controller = new AbortController();
    videoTransfer = { position, playing, controller };
    target.addEventListener("loadedmetadata", restore, { once: true, signal: controller.signal });
  }
}

function showDubOutput(result) {
  const previous = dubVideo.getAttribute("src");
  if (previous !== (result?.videoUrl ?? null)) {
    switchDubPreview(originalVideo);
    if (result) dubVideo.src = result.videoUrl;
    else if (previous) {
      dubVideo.removeAttribute("src");
      dubVideo.load();
    }
  }
  dubControls.hidden = !result;
  if (result) dubDownload.href = result.downloadUrl;
  else dubDownload.removeAttribute("href");
}

dubEnglish.addEventListener("click", () => switchDubPreview(originalVideo));
dubArabic.addEventListener("click", () => switchDubPreview(dubVideo));
dubVideo.addEventListener("error", () => {
  if (!dubControls.hidden) {
    dubPlaybackError.textContent = "The Arabic preview could not be played. Try downloading the MP4.";
    dubPlaybackError.hidden = false;
  }
});
dialogueTurns.addEventListener("click", (event) => {
  if (event.target.closest("li > button")) switchDubPreview(originalVideo, false);
}, true);

function selectedDub() {
  const dialect = dubDialect.value;
  if (!dubJobs.has(dialect)) dubJobs.set(dialect, { draft: new Map() });
  return dubJobs.get(dialect);
}

function canUseDub() {
  return dubRevision !== null && !saving && !pendingText.size;
}

function dubMessage(message, error = false) {
  dubStatus.textContent = message;
  dubStatus.classList.toggle("error", error);
}

function renderDubLines(job) {
  dubLines.replaceChildren();
  for (const line of job.result?.lines ?? []) {
    const row = document.createElement("li");
    const english = document.createElement("p");
    const turn = currentDraft.turns.find((item) => item.id === line.turnId);
    english.textContent = `${line.start.toFixed(2)} s · ${turn?.text ?? line.turnId}`;
    const form = document.createElement("form");
    const field = document.createElement("textarea");
    field.className = "field ar";
    field.lang = "ar";
    field.dir = "rtl";
    field.rows = 2;
    field.maxLength = 1000;
    field.required = true;
    field.setAttribute("aria-label", `Arabic dialogue at ${line.start.toFixed(2)} seconds`);
    field.value = job.draft.get(line.turnId) ?? line.text ?? "";
    const confirm = document.createElement("button");
    confirm.type = "submit";
    confirm.className = "btn btn-sm";
    const feedback = document.createElement("p");
    feedback.className = "message";
    feedback.textContent = line.issues.map((issue) => ({
      missing: "Enter the missing dialogue.",
      overlong: "This may be too long for its cue. Shorten it, or confirm to try it as written.",
      uncertain: "Check the wording and confirm it.",
      missing_name: "The Arabic character name was lost. Add it back, then confirm.",
    })[issue]).join(" ") || "Confirmed";
    const updateConfirm = () => {
      confirm.textContent = line.issues.length || job.draft.has(line.turnId) ? "Confirm line" : "Confirmed";
      confirm.disabled = !canUseDub() || job.sending || (!line.issues.length && !job.draft.has(line.turnId));
    };
    field.disabled = !canUseDub() || Boolean(job.sending);
    field.addEventListener("input", () => {
      if (field.value === (line.text ?? "")) job.draft.delete(line.turnId);
      else job.draft.set(line.turnId, field.value);
      updateConfirm();
      updateDubGenerate(job);
    });
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (confirm.disabled) return;
      dubStatus.focus({ preventScroll: true });
      sendDub(job, job.result.statusUrl, { turnId: line.turnId, text: field.value });
    });
    updateConfirm();
    form.append(field, confirm);
    row.append(english, form, feedback);
    if (line.oldWording) row.append(window.LC.makeOldWording(line.oldWording));
    dubLines.append(row);
  }
}

function updateDubGenerate(job) {
  const stage = job.result?.stage;
  const blocked = job.result?.lines?.some((line) => line.issues.length) || job.draft.size > 0;
  const kept = stage === "done" && job.result?.keptOriginal?.length > 0;
  dubGenerate.textContent = job.lost ? "Check progress" : kept ? "Retry English lines"
    : stage === "review" ? "Generate dub"
    : stage === "failed" ? "Retry dub" : taskStages.has(stage) ? "Processing…" : "Adapt dialogue";
  dubGenerate.disabled = !canUseDub() || Boolean(job.sending) || (!job.lost && !kept &&
    (taskStages.has(stage) || stage === "done" || blocked));
  dubGenerate.hidden = stage === "done" && !kept;
}

function renderDub(job) {
  const result = job.result;
  const stage = result?.stage;
  updateDubGenerate(job);
  const kept = stage === "done" ? result?.keptOriginal ?? [] : [];
  const keptNote = kept.length
    ? ` ${kept.length === 1 ? "One line keeps" : kept.length + " lines keep"} the original English voice (at `
      + kept.map((line) => line.start.toFixed(2) + " s").join(", ")
      + ") because no Arabic take passed screening. Choose Retry English lines to try them again."
    : "";
  // Accepted takes that still need a listen (a dropped hesitation pause, a best-effort take, …).
  const reviewNote = stage === "done" ? window.LCScreenState.reviewSummary(result?.needsReview, result?.script) : "";
  dubMessage((job.error || result?.error || stageMessages[stage] || "Choose a dialect to adapt the approved dialogue.")
    + keptNote + (reviewNote && " " + reviewNote), Boolean(job.error || result?.error));
  renderDubLines(job);
  showDubOutput(result?.videoUrl ? result : null);
}

function activeDub(job) {
  return dubRevision !== null && selectedDub() === job;
}

function pollDub(job) {
  clearTimeout(dubPoll);
  if (activeDub(job) && taskStages.has(job.result?.stage)) {
    dubPoll = setTimeout(() => sendDub(job, job.result.statusUrl), 500);
  }
}

async function sendDub(job, url, data) {
  if (job.sending) return;
  const update = data !== undefined;
  if (update) {
    job.sending = true;
    updateDubGenerate(job);
    for (const control of dubLines.querySelectorAll("textarea, button")) control.disabled = true;
  }
  let response;
  try {
    response = await fetch(url, update ? {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    } : {});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    if (data?.turnId) job.draft.delete(data.turnId);
    job.result = result;
    job.error = null;
    job.lost = false;
  } catch (error) {
    job.error = error instanceof TypeError || error instanceof SyntaxError
      ? "The local server did not respond. Check that it is running and try again." : error.message;
    job.lost = Boolean(job.result && (!update ? (!response || response.status >= 500) : !response));
    if (response?.status === 404) {
      job.result = null;
      job.draft.clear();
    }
  } finally {
    if (update) job.sending = false;
    if (activeDub(job)) {
      renderDub(job);
      if (!job.error) pollDub(job);
    }
  }
}

dubGenerate.addEventListener("click", () => {
  if (dubGenerate.disabled) return;
  const job = selectedDub();
  if (job.lost) sendDub(job, job.result.statusUrl);
  else {
    dubStatus.focus({ preventScroll: true });
    if (job.result) sendDub(job, job.result.statusUrl, {});
    else sendDub(job, dubUrl, { dialect: dubDialect.value, reviewRevision: dubRevision });
  }
});

function handleDialectChange() {
  if (dubRevision === null) return;
  const job = selectedDub();
  renderDub(job);
  if (job.result && taskStages.has(job.result.stage)) pollDub(job);
  else clearTimeout(dubPoll);
}

dubDialect.addEventListener("change", handleDialectChange);
document.addEventListener("dialect-changed", (event) => {
  if (!event.detail?.ready) return;
  dubDialect.value = event.detail.id;
  handleDialectChange();
});

function refreshDubReview() {
  const revision = dubUrl && currentDraft?.approved ? currentDraft.revision : null;
  if (revision !== dubRevision) {
    clearTimeout(dubPoll);
    dubJobs.clear();
    dubRevision = revision;
    dubStatus.textContent = "";
    dubLines.replaceChildren();
  }
  dubStudio.hidden = revision === null;
  if (dubStudio.hidden) showDubOutput(null);
  else {
    const job = selectedDub();
    updateDubGenerate(job);
    if (!dubStatus.textContent) renderDub(job);
    for (const control of dubLines.querySelectorAll("textarea, button")) {
      if (control.tagName === "TEXTAREA") control.disabled = !canUseDub() || Boolean(job.sending);
      else control.disabled = !canUseDub() || Boolean(job.sending) || control.textContent === "Confirmed";
    }
  }
}

const dubReviewObserver = new MutationObserver(refreshDubReview);
dubReviewObserver.observe(approvalStatus, { childList: true });
dubReviewObserver.observe(approveButton, { attributes: true, attributeFilter: ["disabled"] });

document.addEventListener("video-prepared", (event) => {
  clearTimeout(dubPoll);
  dubJobs.clear();
  dubRevision = null;
  dubStatus.textContent = "";
  dubLines.replaceChildren();
  switchDubPreview(originalVideo, false);
  videoTransfer?.controller.abort();
  videoTransfer = null;
  showDubOutput(null);
  dubPlaybackError.hidden = true;
  dubUrl = event.detail.dubUrl;
  refreshDubReview();
});

populateManualDialects();
