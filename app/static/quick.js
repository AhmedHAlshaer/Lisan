// Dub it: one button from an uploaded video to finished Arabic dubs.
const quickCard = document.querySelector("#quick");
const quickDialect = document.querySelector("#quick-dialect");
const quickStart = document.querySelector("#quick-start");
const quickStatus = document.querySelector("#quick-status");
const quickProgress = document.querySelector("#quick-progress");
const quickPlayer = document.querySelector("#quick-player");
const originalPlayer = document.querySelector("#preview-video");
const manualDubPlayer = document.querySelector("#dub-video");
const quickVideo = document.querySelector("#quick-video");

const DIALECT_NAMES = { saudi: "Saudi", palestinian: "Palestinian", egyptian: "Egyptian" };
const STEPS = ["listening", "translating", "voicing", "mixing", "done"];
const STEP_NAMES = { listening: "Listening", translating: "Translating", voicing: "Voicing", mixing: "Mixing", done: "Done" };

const quickNames = document.querySelector("#quick-names");
const quickNameList = document.querySelector("#quick-name-list");
const quickNamesStatus = document.querySelector("#quick-names-status");

let quickUrl = null;
let quickReviewUrl = null;
let shownNames = "";
let englishUrl = null;
let pollTimer = null;
let playing = "english";
let generation = 0; // bumps on each upload so late responses for an older one are ignored
let hasRun = false;

function quickMessage(text, error = false) {
  quickStatus.textContent = text;
  quickStatus.classList.toggle("error", error);
}

function chosenDialects() {
  return quickDialect.value === "all" ? ["saudi", "palestinian", "egyptian"] : [quickDialect.value];
}

function renderProgress(snapshot) {
  quickProgress.replaceChildren(...snapshot.dialects.map((run) => {
    const item = document.createElement("li");
    item.className = `quick-run ${run.step}`;
    const name = document.createElement("strong");
    name.textContent = DIALECT_NAMES[run.dialect];
    const steps = document.createElement("ol");
    steps.className = "quick-steps";
    // Every dialect listens to the same English first.
    const step = run.step === "waiting" ? (snapshot.step === "listening" ? "listening" : "waiting") : run.step;
    const reached = step === "failed" ? -1 : STEPS.indexOf(step);
    for (const [index, key] of STEPS.entries()) {
      const chip = document.createElement("li");
      chip.textContent = STEP_NAMES[key];
      chip.className = index < reached || step === "done" ? "passed" : index === reached ? "current" : "";
      if (index === reached && step !== "done") chip.setAttribute("aria-current", "step");
      steps.append(chip);
    }
    item.append(name, steps);
    if (run.error) {
      const note = document.createElement("p");
      note.className = "message error";
      note.textContent = run.error;
      item.append(note);
    } else if (run.keptOriginal && run.keptOriginal.length) {
      const note = document.createElement("p");
      note.className = "message";
      note.textContent = `${run.keptOriginal.length} line(s) kept the original English.`;
      item.append(note);
    }
    if (!run.error && run.lostNames && run.lostNames.length) {
      const note = document.createElement("p");
      note.className = "message";
      const times = run.lostNames.map((start) => `${start.toFixed(1)} s`).join(", ");
      note.textContent = `A character name was left out at ${times}. Fix it in Edit details if it matters.`;
      item.append(note);
    }
    return item;
  }));
}

function visiblePlayer() {
  return [quickVideo, manualDubPlayer, originalPlayer].find((player) => !player.hidden) || originalPlayer;
}

function markPressed() {
  for (const button of quickPlayer.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.label === playing));
  }
}

function play(label, url) {
  const from = visiblePlayer();
  const time = from.currentTime || 0;
  const wasPlaying = !from.paused;
  // English always plays the untouched original, which transcript cues also use.
  const target = label === "english" ? originalPlayer : quickVideo;
  playing = label;
  for (const player of [quickVideo, manualDubPlayer, originalPlayer]) {
    if (player !== target) {
      player.pause();
      player.hidden = true;
    }
  }
  target.hidden = false;
  const resume = () => {
    target.currentTime = Math.min(time, target.duration || time);
    if (wasPlaying) target.play().catch(() => {});
  };
  if (target === quickVideo && !quickVideo.src.endsWith(url)) {
    quickVideo.src = url;
    quickVideo.addEventListener("loadedmetadata", resume, { once: true });
  } else {
    resume();
  }
  markPressed();
}

function leaveQuickPlayer() {
  // The manual preview or a transcript cue took over the screen.
  if (quickVideo.hidden) return;
  quickVideo.pause();
  quickVideo.hidden = true;
  // The manual English control sees English as already showing and does nothing,
  // so never leave the player blank.
  if (manualDubPlayer.hidden) originalPlayer.hidden = false;
  playing = "english";
  markPressed();
}

originalPlayer.addEventListener("play", () => {
  if (!quickVideo.hidden) {
    leaveQuickPlayer();
    originalPlayer.hidden = false;
  }
});
manualDubPlayer.addEventListener("play", leaveQuickPlayer);
for (const control of document.querySelectorAll("#dub-english, #dub-arabic")) {
  control.addEventListener("click", leaveQuickPlayer);
}

function renderPlayer(snapshot) {
  const finished = snapshot.dialects.filter((run) => run.videoUrl);
  quickPlayer.hidden = finished.length === 0;
  const controls = [];
  const english = document.createElement("button");
  english.type = "button";
  english.dataset.label = "english";
  english.textContent = "English";
  english.addEventListener("click", () => play("english", englishUrl));
  controls.push(english);
  for (const run of finished) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.label = run.dialect;
    button.textContent = DIALECT_NAMES[run.dialect];
    button.addEventListener("click", () => play(run.dialect, run.videoUrl));
    const download = document.createElement("a");
    download.href = run.downloadUrl;
    download.download = `dub-${run.dialect}.mp4`;
    download.textContent = `Download ${DIALECT_NAMES[run.dialect]}`;
    controls.push(button, download);
  }
  quickPlayer.replaceChildren(...controls);
  if (playing !== "english" && !finished.some((run) => run.dialect === playing)) {
    play("english", englishUrl); // that dub was retired by a transcript edit
  }
  markPressed();
}

function renderNames(snapshot) {
  const names = snapshot.names || {};
  const key = JSON.stringify(names);
  quickNames.hidden = snapshot.running || Object.keys(names).length === 0;
  if (key === shownNames) return; // keep what the user is typing
  shownNames = key;
  quickNameList.replaceChildren(...Object.entries(names).map(([english, arabic], index) => {
    const item = document.createElement("li");
    const label = document.createElement("label");
    label.htmlFor = `quick-name-${index}`;
    label.textContent = english;
    const input = document.createElement("input");
    input.id = `quick-name-${index}`;
    input.dir = "rtl";
    input.lang = "ar";
    input.maxLength = 30;
    input.value = arabic;
    input.dataset.english = english;
    item.append(label, input);
    return item;
  }));
}

quickNames.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!quickReviewUrl) return;
  const names = {};
  for (const input of quickNameList.querySelectorAll("input")) names[input.dataset.english] = input.value.trim();
  const asked = generation;
  quickNamesStatus.textContent = "Saving…";
  quickNamesStatus.classList.remove("error");
  try {
    const response = await fetch(quickReviewUrl, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ names }),
    });
    const saved = await response.json();
    if (asked !== generation) return;
    if (!response.ok) throw new Error(saved.error || "The names could not be saved.");
    shownNames = JSON.stringify(saved.names || names);
    quickNamesStatus.textContent = "Saved. Press Dub it to use these names.";
    document.dispatchEvent(new CustomEvent("review-replaced", { detail: saved }));
    document.dispatchEvent(new CustomEvent("review-changed"));
  } catch (error) {
    if (asked !== generation) return;
    quickNamesStatus.textContent = error instanceof TypeError ? "The local server could not save the names." : error.message;
    quickNamesStatus.classList.add("error");
  }
});

function summary(snapshot) {
  if (snapshot.running) {
    const active = snapshot.dialects.find((run) => !["waiting", "done", "failed"].includes(run.step));
    return active ? `${STEP_NAMES[active.step] || "Working"} · ${DIALECT_NAMES[active.dialect]}…`
                  : "Listening to the English dialogue…";
  }
  const done = snapshot.dialects.filter((run) => run.step === "done").length;
  if (snapshot.error) return snapshot.error;
  if (done === snapshot.dialects.length) return "Done. Switch languages above the video.";
  return `${done} of ${snapshot.dialects.length} dubs finished. Use Edit below to fix the rest, then press Dub it again.`;
}

async function poll() {
  const asked = generation;
  try {
    const response = await fetch(quickUrl);
    const snapshot = await response.json();
    if (asked !== generation) return;
    if (!response.ok) throw new Error(snapshot.error || "The dub status could not be read.");
    renderProgress(snapshot);
    renderPlayer(snapshot);
    renderNames(snapshot);
    const failed = !snapshot.running && snapshot.step !== "done";
    quickMessage(summary(snapshot), failed || Boolean(snapshot.error));
    if (snapshot.running) {
      pollTimer = setTimeout(poll, 1500);
    } else {
      quickStart.disabled = quickDialect.disabled = false;
    }
  } catch (error) {
    if (asked !== generation) return;
    quickMessage(error instanceof TypeError ? "The local server stopped responding. Make sure it is running." : error.message, true);
    quickStart.disabled = quickDialect.disabled = false;
  }
}

quickStart.addEventListener("click", async () => {
  if (!quickUrl) return;
  quickStart.disabled = quickDialect.disabled = true;
  quickMessage("Starting…");
  const asked = generation;
  try {
    const response = await fetch(quickUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dialects: chosenDialects() }),
    });
    const snapshot = await response.json();
    if (asked !== generation) return;
    if (!response.ok) throw new Error(snapshot.error || "Dub it could not start.");
    hasRun = true;
    renderProgress(snapshot);
    clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, 500);
  } catch (error) {
    if (asked !== generation) return;
    quickMessage(error instanceof TypeError ? "The local server could not start the dub. Make sure it is running." : error.message, true);
    quickStart.disabled = quickDialect.disabled = false;
  }
});

document.addEventListener("review-changed", () => {
  // A saved edit can retire finished dubs; refresh so their links disappear.
  if (hasRun && quickStart.disabled === false) poll();
});

document.addEventListener("video-prepared", (event) => {
  generation += 1;
  hasRun = false;
  clearTimeout(pollTimer);
  leaveQuickPlayer();
  quickVideo.removeAttribute("src");
  quickUrl = event.detail.quickUrl;
  quickReviewUrl = event.detail.reviewUrl;
  shownNames = "";
  quickNames.hidden = true;
  quickNamesStatus.textContent = "";
  englishUrl = event.detail.videoUrl;
  playing = "english";
  quickCard.hidden = false;
  quickProgress.replaceChildren();
  quickPlayer.hidden = true;
  quickStart.disabled = quickDialect.disabled = false;
  quickMessage("Pick a dialect and press Dub it. Everything runs on this Mac.");
});
