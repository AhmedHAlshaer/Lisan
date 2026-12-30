// Screens 2 & 3: Dub it progress, live script, result player, timeline, script sync, stats, and names.
const {
  STEPS,
  decideScreenState,
  linePresentation,
  groupedReasons,
  reviewNoteText,
  genderUnknownSummary,
  nextLastActiveStep,
  pollErrorMessage,
  stepStates,
} = window.LCScreenState;
const STEP_LABELS = {
  listening: "Listening",
  translating: "Translating",
  voicing: "Voicing in each actor's voice",
  mixing: "Mixing",
};
const SPEAKER_COLORS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)"];

const screenUpload = document.querySelector("#screen-upload");
const screenDubbing = document.querySelector("#screen-dubbing");
const screenResult = document.querySelector("#screen-result");
const brandHome = document.querySelector("#brand-home");

const quickStart = document.querySelector("#quick-start");
const quickStatus = document.querySelector("#quick-status");
const dubbingTitle = document.querySelector("#dubbing-title");
const dubbingSub = document.querySelector("#dubbing-sub");
const dubbingSteps = document.querySelector("#dubbing-steps");
const dubbingErrorActions = document.querySelector("#dubbing-error-actions");
const dubbingRetry = document.querySelector("#dubbing-retry");
const dubbingBack = document.querySelector("#dubbing-back");
const dubbingNamesSlot = document.querySelector("#dubbing-names-slot");
const liveLangChip = document.querySelector("#live-lang-chip");
const liveEmpty = document.querySelector("#live-empty");
const liveScript = document.querySelector("#live-script");

const resultHeadingText = document.querySelector("#result-heading-text");
const resultDialectEl = document.querySelector("#result-dialect");
const resultMeta = document.querySelector("#result-meta");
const compareToggle = document.querySelector("#compare-toggle");
const resultDownload = document.querySelector("#result-download");
const resultVideoStage = document.querySelector("#result-video-stage");
const resultOriginalVideo = document.querySelector("#result-original-video");
const quickVideo = document.querySelector("#quick-video");
const videoSpeaking = document.querySelector("#video-speaking");
const speakingAv = document.querySelector("#speaking-av");
const speakingName = document.querySelector("#speaking-name");
const speakingNote = document.querySelector("#speaking-note");
const videoSubtitle = document.querySelector("#video-subtitle");
const playerPlay = document.querySelector("#player-play");
const playerCurrent = document.querySelector("#player-current");
const playerDuration = document.querySelector("#player-duration");
const playerTimeline = document.querySelector("#player-timeline");
const timelineSegments = document.querySelector("#timeline-segments");
const timelinePlayed = document.querySelector("#timeline-played");
const timelineKnob = document.querySelector("#timeline-knob");
const quickPlayer = document.querySelector("#quick-player");
const resultNotes = document.querySelector("#result-notes");
const resultPlaybackError = document.querySelector("#result-playback-error");
const resultRedub = document.querySelector("#result-redub");
const resultNewVideo = document.querySelector("#result-new-video");
const scriptSpeakerCount = document.querySelector("#script-speaker-count");
const resultScript = document.querySelector("#result-script");
const statLines = document.querySelector("#stat-lines");
const statVoices = document.querySelector("#stat-voices");
const statRuntime = document.querySelector("#stat-runtime");

const resultNamesSlot = document.querySelector("#result-names-slot");
const quickNamesCard = document.querySelector("#quick-names-card");
const quickNamesToggle = document.querySelector("#quick-names-toggle");
const quickNameChips = document.querySelector("#quick-name-chips");
const quickNames = document.querySelector("#quick-names");
const quickNameList = document.querySelector("#quick-name-list");
const quickNamesCancel = document.querySelector("#quick-names-cancel");
const quickNamesStatus = document.querySelector("#quick-names-status");

const manualOriginal = document.querySelector("#preview-video");
const manualDub = document.querySelector("#dub-video");

let quickUrl = null;
let quickReviewUrl = null;
let englishUrl = null;
let clipName = "";
let clipDuration = 0;
let pollTimer = null;
let generation = 0;
let hasRun = false;
let currentScreen = "upload";
let polling = false;
let pollFailed = false;
let pollStatus = null;
let lastSnapshot = null;
let activeResultDialect = null;
let requestedDialect = null;
const finishedDialects = new Map();
let playing = "english";
let shownNames = "";
let savedNames = {};
let namesSavedNotice = false;
let lastScriptKey = "";
let lastLiveKey = "";
let activeLineIndex = -1;
let stepClock = new Map();
let currentStepKey = null;
let lastActiveStep = "listening";
let draggingTimeline = false;

function currentScreenState(snapshot = lastSnapshot, preserveScreen = false) {
  return decideScreenState({
    snapshot,
    currentScreen,
    preserveScreen,
    polling,
    pollFailed,
    pollStatus,
  });
}

function showScreen(name) {
  currentScreen = name;
  screenUpload.hidden = name !== "upload";
  screenDubbing.hidden = name !== "dubbing";
  screenResult.hidden = name !== "result";
  if (name !== "result") pauseResultVideos();
}

function pauseResultVideos() {
  resultOriginalVideo.pause();
  quickVideo.pause();
  updatePlayButton();
}

function pauseManualVideos() {
  manualOriginal?.pause();
  manualDub?.pause();
}

function stripExtension(name) {
  return name.replace(/\.mp4$/i, "");
}

function speakerOrder(speakers, script) {
  const ids = [];
  for (const speaker of speakers || []) {
    if (speaker?.id && !ids.includes(speaker.id)) ids.push(speaker.id);
  }
  for (const line of script || []) {
    if (line?.speakerId && !ids.includes(line.speakerId)) ids.push(line.speakerId);
  }
  return ids;
}

function speakerBadge(line, order) {
  const name = line.speaker || line.speakerId || "Speaker";
  const index = Math.max(0, order.indexOf(line.speakerId));
  const color = SPEAKER_COLORS[index % SPEAKER_COLORS.length];
  const numbered = /^Speaker\s+(\d+)$/i.exec(name);
  const initial = numbered ? numbered[1] : (name.trim().charAt(0) || "?").toUpperCase();
  return { name, color, initial };
}

function makeAvatar(badge) {
  const av = document.createElement("span");
  av.className = "av";
  av.style.background = badge.color;
  av.setAttribute("aria-hidden", "true");
  av.textContent = badge.initial;
  return av;
}

function makeSpeaker(badge, tag = "div") {
  const who = document.createElement(tag);
  who.className = "who";
  const name = document.createElement("span");
  name.textContent = badge.name;
  who.append(makeAvatar(badge), name);
  return who;
}

function makeEnglish(text) {
  const en = document.createElement("div");
  en.className = "en";
  en.textContent = text || "";
  return en;
}

function makeLineArabic(line, pendingText = "") {
  if (line.arabic) return window.LC.makeArabic(line.arabic, "div");
  if (pendingText) {
    const pending = document.createElement("div");
    pending.className = "ar-pending";
    pending.textContent = pendingText;
    return pending;
  }
  return window.LC.makeArabic("", "div");
}

function scrollRowIntoContainer(container, row) {
  const containerRect = container.getBoundingClientRect();
  const rowRect = row.getBoundingClientRect();
  const topDelta = rowRect.top - containerRect.top;
  const bottomDelta = rowRect.bottom - containerRect.bottom;
  if (topDelta < 0) {
    container.scrollTop += topDelta;
  } else if (bottomDelta > 0) {
    container.scrollTop += bottomDelta;
  }
}

function activeMedia() {
  return playing === "english" ? resultOriginalVideo : quickVideo;
}

function currentDuration() {
  const media = activeMedia();
  if (Number.isFinite(media.duration) && media.duration > 0) return media.duration;
  return clipDuration;
}

function activeRun(snapshot) {
  if (!snapshot?.dialects?.length) return null;
  if (currentScreen === "dubbing") {
    const requestedRun = snapshot.dialects.find((run) => run.dialect === requestedDialect);
    if (requestedRun) return requestedRun;
  }
  if (activeResultDialect) {
    const match = snapshot.dialects.find((run) => run.dialect === activeResultDialect && run.videoUrl);
    if (match) return match;
  }
  return snapshot.dialects.find((run) => run.videoUrl)
    || snapshot.dialects.find((run) => !["waiting", "done", "failed"].includes(run.step))
    || snapshot.dialects[0];
}

function activeScript(snapshot) {
  const run = activeRun(snapshot);
  if (run?.script?.length) return run.script;
  return snapshot?.script || [];
}

function quickMessage(text, error = false) {
  quickStatus.textContent = text;
  quickStatus.classList.toggle("error", error);
}

function trackStepClock(step, running) {
  const now = Date.now();
  if (currentStepKey && currentStepKey !== step) {
    const entry = stepClock.get(currentStepKey);
    if (entry && !entry.end) entry.end = now;
  }
  if (running && STEPS.includes(step)) {
    if (!stepClock.has(step)) stepClock.set(step, { start: now, end: null });
    currentStepKey = step;
  } else if (!running && currentStepKey) {
    const entry = stepClock.get(currentStepKey);
    if (entry && !entry.end) entry.end = now;
    currentStepKey = null;
  }
}

function stepElapsedText(key) {
  const entry = stepClock.get(key);
  if (!entry) return "";
  const elapsed = ((entry.end ?? Date.now()) - entry.start) / 1000;
  if (entry.end != null && elapsed < 1) return "";
  return window.LC.formatClock(elapsed);
}

function stepDetail(key, snapshot, dialect, state) {
  if (key === "listening") {
    const lines = (snapshot.script || []).length;
    const speakers = (snapshot.speakers || []).length || speakerOrder([], snapshot.script).length;
    if (state === "done" && lines > 0) {
      const lineWord = lines === 1 ? "line" : "lines";
      const speakerWord = speakers === 1 ? "speaker" : "speakers";
      return `${lines} ${lineWord} transcribed · ${speakers} ${speakerWord} told apart`;
    }
    return "Transcribing dialogue and separating speakers";
  }
  if (key === "translating") return dialect.detail;
  if (key === "voicing") return "Cloning each speaker's voice · every take checked";
  return "Music and effects kept from the original";
}

function setDirectionalChip(chip, english, arabic) {
  const source = document.createElement("span");
  source.dir = "ltr";
  source.textContent = english;
  const arrow = document.createElement("span");
  arrow.className = "chip-arrow";
  arrow.setAttribute("aria-hidden", "true");
  arrow.textContent = "→";
  chip.replaceChildren(source, arrow, window.LC.makeArabic(arabic));
}

function renderDubbing(snapshot, screenState) {
  const run = activeRun(snapshot);
  const dialect = window.LC.findDialect(run?.dialect || window.LC.selectedDialect().id);
  const progress = stepStates(snapshot, run, lastActiveStep, { pollFailed });
  const step = progress.effectiveStep;
  lastActiveStep = nextLastActiveStep(lastActiveStep, step);

  const active = Boolean(snapshot.running) && !pollFailed;
  trackStepClock(step, active);

  dubbingTitle.textContent = `Dubbing into ${dialect.fullName}`;
  dubbingSub.textContent = active
    ? `${clipName} · Running on this Mac`
    : `${clipName} · Stopped`;
  setDirectionalChip(liveLangChip, "English", dialect.arabic);

  dubbingSteps.replaceChildren(...progress.states.map(({ key, state }, index) => {
    const row = document.createElement("div");
    row.className = `step ${state}`;
    row.setAttribute("role", "listitem");
    if (state === "now") row.setAttribute("aria-current", "step");

    const tick = document.createElement("span");
    tick.className = "tick";
    tick.setAttribute("aria-hidden", "true");
    tick.textContent = state === "done" ? "✓" : state === "fail" ? "!" : state === "wait" ? String(index + 1) : "";

    const body = document.createElement("div");
    const title = document.createElement("b");
    title.textContent = STEP_LABELS[key];
    const desc = document.createElement("p");
    desc.textContent = stepDetail(key, snapshot, dialect, state);
    body.append(title, desc);
    if (state === "now" && key === "voicing") {
      const bar = document.createElement("div");
      bar.className = "bar";
      bar.append(document.createElement("i"));
      body.append(bar);
    }

    const timeEl = document.createElement("time");
    timeEl.textContent = state === "wait" ? "" : stepElapsedText(key);
    row.append(tick, body, timeEl);
    return row;
  }));

  renderLiveScript(snapshot, active);

  dubbingErrorActions.hidden = !screenState.showErrorActions;
  if (!pollFailed) {
    const errorText = snapshot.stale
      ? "The transcript changed since this dub. Press Try again."
      : (snapshot.error || run?.error || "");
    if (screenState.showErrorActions) {
      quickMessage(errorText || "The dub could not finish. Check Edit details or try again.", true);
    } else {
      quickMessage(`${STEP_LABELS[step] || "Working"} · ${dialect.name}…`, false);
    }
  }
}

function renderLiveScript(snapshot, active = false) {
  const script = activeScript(snapshot);
  const pendingText = active ? "Translating…" : "";
  const key = JSON.stringify({ pendingText, script });
  if (key === lastLiveKey) return;
  lastLiveKey = key;

  liveEmpty.hidden = script.length > 0;
  liveScript.hidden = script.length === 0;
  if (!script.length) {
    liveScript.replaceChildren();
    return;
  }

  const order = speakerOrder(snapshot.speakers, script);
  liveScript.replaceChildren(...script.map((line) => {
    const badge = speakerBadge(line, order);
    const row = document.createElement("div");
    row.className = "line";
    row.setAttribute("role", "listitem");
    row.append(
      makeSpeaker(badge, "div"),
      makeEnglish(line.english),
      makeLineArabic(line, pendingText),
    );
    return row;
  }));
}

function updatePlayButton() {
  const media = activeMedia();
  const isPlaying = !media.paused && !media.ended;
  playerPlay.textContent = isPlaying ? "❚❚" : "▶";
  playerPlay.setAttribute("aria-label", isPlaying ? "Pause" : "Play");
}

function markLanguageSwitch() {
  for (const button of quickPlayer.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.label === playing));
  }
  const dialect = window.LC.findDialect(activeResultDialect || window.LC.selectedDialect().id);
  compareToggle.textContent = playing === "english"
    ? `⇄ Back to ${dialect.name}`
    : "⇄ Compare with English";
}

function switchLanguage(label, url) {
  const from = activeMedia();
  const time = from.currentTime || 0;
  const wasPlaying = !from.paused;
  const target = label === "english" ? resultOriginalVideo : quickVideo;

  pauseManualVideos();
  playing = label;
  if (label !== "english") activeResultDialect = label;

  for (const videoEl of [resultOriginalVideo, quickVideo]) {
    if (videoEl !== target) {
      videoEl.pause();
      videoEl.hidden = true;
    }
  }
  target.hidden = false;
  target.volume = from.volume;
  target.muted = from.muted;
  target.playbackRate = from.playbackRate;
  resultPlaybackError.hidden = true;

  const resume = () => {
    const limit = Number.isFinite(target.duration) && target.duration > 0 ? target.duration : time;
    target.currentTime = Math.min(time, limit);
    syncPlayhead();
    if (wasPlaying) {
      target.play().catch(() => {
        resultPlaybackError.textContent = "Press play to resume playback.";
        resultPlaybackError.hidden = false;
      });
    }
    updatePlayButton();
  };

  if (target.getAttribute("src") !== url) {
    target.src = url;
    target.addEventListener("loadedmetadata", resume, { once: true });
  } else {
    resume();
  }

  markLanguageSwitch();
  if (lastSnapshot && label !== "english") {
    renderResultDetails(lastSnapshot, currentScreenState());
  }
}

function renderTimelineSegments(script, speakers, duration) {
  if (!script.length || !duration) {
    timelineSegments.replaceChildren();
    return;
  }
  const order = speakerOrder(speakers, script);
  timelineSegments.replaceChildren(...script.map((line) => {
    const seg = document.createElement("div");
    seg.className = "seg";
    const left = Math.max(0, Math.min(100, (line.start / duration) * 100));
    const width = Math.max(0.8, Math.min(100 - left, ((line.end - line.start) / duration) * 100));
    seg.style.left = `${left}%`;
    seg.style.width = `${width}%`;
    seg.style.background = speakerBadge(line, order).color;
    return seg;
  }));
}

function renderResultScript(script, speakers, needsReview = []) {
  const key = JSON.stringify({ speakers, script, needsReview });
  if (key === lastScriptKey) return;
  lastScriptKey = key;
  activeLineIndex = -1;

  const order = speakerOrder(speakers, script);
  const voiceCount = order.length;
  scriptSpeakerCount.textContent = `${voiceCount} ${voiceCount === 1 ? "speaker" : "speakers"}`;
  scriptSpeakerCount.hidden = voiceCount === 0;

  const flagged = groupedReasons(needsReview);
  resultScript.replaceChildren(...script.map((line, index) => {
    const badge = speakerBadge(line, order);
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "row";
    button.dataset.index = String(index);

    const top = document.createElement("div");
    top.className = "row-top";
    const timeSpan = document.createElement("span");
    timeSpan.className = "row-time";
    timeSpan.dataset.time = window.LC.formatClock(line.start);
    timeSpan.textContent = timeSpan.dataset.time;
    top.append(makeSpeaker(badge, "span"), timeSpan);

    button.append(top, makeEnglish(line.english), makeLineArabic(line));
    if (line.oldWording) button.append(window.LC.makeOldWording(line.oldWording));
    if (flagged.has(line.turnId)) {
      const note = document.createElement("small");
      note.textContent = reviewNoteText(flagged.get(line.turnId));
      button.append(note);
    }
    button.addEventListener("click", () => seekTo(line.start));
    item.append(button);
    return item;
  }));
}

function seekTo(seconds) {
  const media = activeMedia();
  const duration = currentDuration();
  const clamped = Math.max(0, Math.min(duration || seconds, seconds));
  media.currentTime = clamped;
  syncPlayhead();
}

function findLineAt(script, time) {
  for (let i = 0; i < script.length; i += 1) {
    const line = script[i];
    if (time >= line.start && time < line.end) return i;
  }
  return -1;
}

function syncPlayhead() {
  const media = activeMedia();
  const time = media.currentTime || 0;
  const duration = currentDuration();
  const pct = duration > 0 ? Math.max(0, Math.min(100, (time / duration) * 100)) : 0;

  playerCurrent.textContent = window.LC.formatClock(time);
  playerDuration.textContent = window.LC.formatClock(duration);
  timelinePlayed.style.width = `${pct}%`;
  timelineKnob.style.left = `${pct}%`;
  playerTimeline.setAttribute("aria-valuenow", String(Math.round(pct)));

  if (!lastSnapshot) return;
  const script = activeScript(lastSnapshot);
  const index = findLineAt(script, time);
  const rows = resultScript.querySelectorAll(".row");

  if (index !== activeLineIndex) {
    if (activeLineIndex >= 0 && rows[activeLineIndex]) {
      const prev = rows[activeLineIndex];
      prev.classList.remove("cur");
      const prevTime = prev.querySelector(".row-time");
      if (prevTime) prevTime.textContent = prevTime.dataset.time;
    }
    activeLineIndex = index;
    if (index >= 0 && rows[index]) {
      const cur = rows[index];
      cur.classList.add("cur");
      const curTime = cur.querySelector(".row-time");
      if (curTime) curTime.textContent = `● ${curTime.dataset.time}`;
      scrollRowIntoContainer(resultScript, cur);
    }
  }

  if (index >= 0 && script[index]) {
    const line = script[index];
    const run = activeRun(lastSnapshot);
    const order = speakerOrder(lastSnapshot.speakers, script);
    const badge = speakerBadge(line, order);
    const dialect = window.LC.findDialect(activeResultDialect || window.LC.selectedDialect().id);
    const presentation = linePresentation(line, {
      playing,
      dialectName: dialect.name,
      keptOriginal: run?.keptOriginal,
    });
    speakingAv.style.background = badge.color;
    speakingAv.textContent = badge.initial;
    speakingName.textContent = badge.name;
    speakingNote.textContent = presentation.note;
    videoSpeaking.hidden = false;

    if (presentation.subtitle) {
      videoSubtitle.textContent = presentation.subtitle;
      videoSubtitle.className = presentation.isArabic ? "sub-ar ar" : "sub-ar";
      videoSubtitle.dir = presentation.isArabic ? "rtl" : "ltr";
      videoSubtitle.lang = presentation.isArabic ? "ar" : "en";
      videoSubtitle.hidden = false;
    } else {
      videoSubtitle.hidden = true;
    }
  } else {
    videoSpeaking.hidden = true;
    videoSubtitle.hidden = true;
  }
}

function renderResultNotes(snapshot) {
  const notes = [];
  if (snapshot.error) {
    notes.push({ text: snapshot.error, error: true });
  }
  for (const run of snapshot.dialects || []) {
    const dialectName = window.LC.findDialect(run.dialect).name;
    const prefix = snapshot.dialects.length > 1 ? `${dialectName}: ` : "";
    if (run.error) {
      notes.push({ text: `${prefix}${run.error}`, error: true });
    } else {
      if (run.keptOriginal?.length) {
        const count = run.keptOriginal.length;
        notes.push({
          text: `${prefix}${count} ${count === 1 ? "line" : "lines"} kept the original English.`,
          error: false,
        });
      }
      if (run.lostNames?.length) {
        const times = run.lostNames.map((start) => `${start.toFixed(1)} s`).join(", ");
        notes.push({
          text: `${prefix}A character name was left out at ${times}. Fix it in Edit details if it matters.`,
          error: false,
        });
      }
    }
  }
  resultNotes.hidden = notes.length === 0;
  resultNotes.replaceChildren(...notes.map((note) => {
    const p = document.createElement("p");
    if (note.error) p.className = "error";
    p.textContent = note.text;
    return p;
  }));
  resultRedub.hidden = !(snapshot.stale || notes.some((note) => note.error));
}

function renderResultDetails(snapshot, screenState) {
  const run = activeRun(snapshot);
  const dialect = window.LC.findDialect(run?.dialect || window.LC.selectedDialect().id);
  const script = activeScript(snapshot);
  const duration = currentDuration();
  const order = speakerOrder(snapshot.speakers, script);
  const voiceCount = order.length;
  const totalLines = script.length;
  const keptCount = run?.keptOriginal?.length || 0;
  const dubbedLines = screenState.countDubbedLines ? Math.max(0, totalLines - keptCount) : 0;

  resultHeadingText.textContent = screenState.resultTitle;
  resultDialectEl.textContent = dialect.fullName;
  const metaParts = [stripExtension(clipName)];
  if (duration > 0) metaParts.push(window.LC.formatSeconds(duration));
  if (voiceCount > 0) metaParts.push(`${voiceCount} ${voiceCount === 1 ? "voice" : "voices"}`);
  const unknownGender = genderUnknownSummary(run);
  if (unknownGender) metaParts.push(unknownGender);
  metaParts.push("made on this Mac");
  resultMeta.textContent = metaParts.join(" · ");

  if (run?.downloadUrl) {
    resultDownload.href = run.downloadUrl;
    resultDownload.download = `dub-${run.dialect}.mp4`;
    resultDownload.hidden = false;
  } else {
    resultDownload.removeAttribute("href");
    resultDownload.hidden = true;
  }

  compareToggle.hidden = !run?.videoUrl;

  statLines.textContent = totalLines > 0 ? `${dubbedLines} / ${totalLines}` : "0 / 0";
  statVoices.textContent = String(voiceCount);
  statRuntime.textContent = window.LC.formatClock(duration);

  renderTimelineSegments(script, snapshot.speakers, duration);
  renderResultScript(script, snapshot.speakers, run?.needsReview);
  renderResultNotes(snapshot);
  syncPlayhead();
}

function renderResultPlayer(snapshot, screenState) {
  const finished = (snapshot.dialects || []).filter((run) => run.videoUrl);
  const buttons = [];

  const englishBtn = document.createElement("button");
  englishBtn.type = "button";
  englishBtn.dataset.label = "english";
  englishBtn.textContent = "English";
  englishBtn.addEventListener("click", () => switchLanguage("english", englishUrl));
  buttons.push(englishBtn);

  for (const run of finished) {
    const dialect = window.LC.findDialect(run.dialect);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.label = run.dialect;
    btn.textContent = dialect.name;
    btn.addEventListener("click", () => switchLanguage(run.dialect, run.videoUrl));
    buttons.push(btn);
  }

  quickPlayer.replaceChildren(...buttons);
  quickPlayer.hidden = finished.length === 0;

  if (finished.length > 0) {
    const targetRun = finished.find((run) => run.dialect === activeResultDialect) || finished[0];
    if (playing !== "english" && !finished.some((run) => run.dialect === playing)) {
      switchLanguage(targetRun.dialect, targetRun.videoUrl);
    } else if (playing === "english" && !resultOriginalVideo.getAttribute("src") && englishUrl) {
      resultOriginalVideo.src = englishUrl;
    } else if (playing === targetRun.dialect && quickVideo.getAttribute("src") !== targetRun.videoUrl) {
      switchLanguage(targetRun.dialect, targetRun.videoUrl);
    }
  } else {
    quickVideo.removeAttribute("src");
    switchLanguage("english", englishUrl);
  }
  markLanguageSwitch();
  renderResultDetails(snapshot, screenState);
}

function restoreSavedNameInputs() {
  for (const field of quickNameList.querySelectorAll("input")) {
    field.value = savedNames[field.dataset.english] ?? "";
  }
}

function openNamesEditor(open) {
  if (!open) restoreSavedNameInputs();
  quickNames.hidden = !open;
  quickNamesToggle.textContent = open ? "Close" : "Edit";
  if (open) quickNameList.querySelector("input")?.focus();
}

function renderNames(snapshot, screenState) {
  const targetSlot = screenState.screen === "dubbing" ? dubbingNamesSlot : resultNamesSlot;
  if (quickNamesCard.parentElement !== targetSlot) targetSlot.append(quickNamesCard);

  const names = snapshot?.names || {};
  const entries = Object.entries(names);
  const key = JSON.stringify(names);
  quickNamesCard.hidden = !screenState.showNamesCard;
  if (namesSavedNotice) {
    quickNamesStatus.textContent = screenState.screen === "dubbing"
      ? "Saved. Press Try again to use these names."
      : "Saved. Press Dub it again to use these names.";
    quickNamesStatus.classList.remove("error");
  }
  if (key === shownNames) return;
  shownNames = key;
  savedNames = { ...names };

  quickNameChips.replaceChildren(...entries.map(([english, arabic]) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip chip-btn";
    chip.title = `Edit Arabic name for ${english}`;
    setDirectionalChip(chip, english, arabic);
    chip.addEventListener("click", () => openNamesEditor(true));
    return chip;
  }));

  quickNameList.replaceChildren(...entries.map(([english, arabic], index) => {
    const item = document.createElement("li");
    const label = document.createElement("label");
    label.htmlFor = `quick-name-${index}`;
    label.textContent = english;
    const field = document.createElement("input");
    field.className = "field ar";
    field.id = `quick-name-${index}`;
    field.dir = "rtl";
    field.lang = "ar";
    field.maxLength = 30;
    field.value = arabic;
    field.dataset.english = english;
    item.append(label, field);
    return item;
  }));
}

quickNamesToggle.addEventListener("click", () => openNamesEditor(quickNames.hidden));
quickNamesCancel.addEventListener("click", () => openNamesEditor(false));

quickNames.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!quickReviewUrl) return;
  const names = {};
  for (const field of quickNameList.querySelectorAll("input")) {
    names[field.dataset.english] = field.value.trim();
  }
  const asked = generation;
  namesSavedNotice = false;
  quickNamesStatus.textContent = "Saving…";
  quickNamesStatus.classList.remove("error");
  try {
    const response = await fetch(quickReviewUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names }),
    });
    const saved = await response.json();
    if (asked !== generation) return;
    if (!response.ok) throw new Error(saved.error || "The names could not be saved.");
    shownNames = "";
    namesSavedNotice = true;
    const updatedNames = saved.names || names;
    const updatedSnapshot = { ...(lastSnapshot || { running: false }), names: updatedNames };
    renderNames(updatedSnapshot, currentScreenState(updatedSnapshot, true));
    resultRedub.hidden = false;
    document.dispatchEvent(new CustomEvent("review-replaced", { detail: saved }));
    document.dispatchEvent(new CustomEvent("review-changed"));
  } catch (error) {
    if (asked !== generation) return;
    namesSavedNotice = false;
    quickNamesStatus.textContent = error instanceof TypeError
      ? "The local server could not save the names."
      : error.message;
    quickNamesStatus.classList.add("error");
  }
});

function applySnapshot(snapshot, { preserveScreen = false } = {}) {
  if (snapshot.stale) finishedDialects.clear();
  for (const run of snapshot.dialects || []) {
    if (run.videoUrl) finishedDialects.set(run.dialect, run);
  }
  pollFailed = false;
  pollStatus = null;
  polling = Boolean(snapshot.running);
  const screenState = currentScreenState(snapshot, preserveScreen);
  if (screenState.screen === "result" && screenState.producedVideo && !snapshot.stale) {
    const dialects = new Map(finishedDialects);
    for (const run of snapshot.dialects || []) dialects.set(run.dialect, run);
    snapshot = {
      ...snapshot,
      dialects: window.LC.DIALECTS.map(({ id }) => dialects.get(id)).filter(Boolean),
    };
  }
  lastSnapshot = snapshot;
  showScreen(screenState.screen);
  renderNames(snapshot, screenState);

  if (screenState.screen === "result") {
    const finished = (snapshot.dialects || []).filter((run) => run.videoUrl);
    const target = finished.find((run) => run.dialect === requestedDialect) || finished[0];
    if (target && playing === "english" && !activeResultDialect) {
      switchLanguage(target.dialect, target.videoUrl);
    }
    renderResultPlayer(snapshot, screenState);
  } else if (screenState.screen === "dubbing") {
    renderDubbing(snapshot, screenState);
  }
}

async function poll({ preserveScreen = false } = {}) {
  const asked = generation;
  let status = null;
  try {
    const response = await fetch(quickUrl);
    status = response.status;
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      if (asked !== generation) return;
      throw new Error(pollErrorMessage(response.status, body.error));
    }
    const snapshot = await response.json();
    if (asked !== generation) return;
    applySnapshot(snapshot, { preserveScreen });
    if (snapshot.running) {
      pollTimer = setTimeout(() => poll(), 1500);
    } else {
      quickStart.disabled = false;
    }
  } catch (error) {
    if (asked !== generation) return;
    polling = false;
    pollFailed = true;
    pollStatus = status;
    const message = error instanceof TypeError
      ? "The local server stopped responding. Make sure it is running."
      : error.message;
    quickMessage(message, true);
    const screenState = currentScreenState();
    if (lastSnapshot && currentScreen === "dubbing") {
      renderDubbing(lastSnapshot, screenState);
    } else if (currentScreen === "dubbing") {
      dubbingErrorActions.hidden = !screenState.showErrorActions;
    }
    quickStart.disabled = false;
    if (lastSnapshot) renderNames(lastSnapshot, screenState);
  }
}

function resumePoll() {
  if (!quickUrl) return;
  clearTimeout(pollTimer);
  polling = true;
  pollFailed = false;
  pollStatus = null;
  quickStart.disabled = true;
  dubbingErrorActions.hidden = true;
  quickMessage("Checking progress…");
  poll();
}

async function startQuickDub() {
  if (!quickUrl) return;
  const dialect = window.LC.selectedDialect();
  requestedDialect = dialect.id;
  clearTimeout(pollTimer);
  polling = true;
  pollFailed = false;
  pollStatus = null;
  namesSavedNotice = false;
  quickNamesStatus.textContent = "";
  quickNamesStatus.classList.remove("error");
  quickStart.disabled = true;
  dubbingErrorActions.hidden = true;
  stepClock = new Map();
  currentStepKey = null;
  lastActiveStep = "listening";
  lastLiveKey = "";
  lastScriptKey = "";
  activeResultDialect = null;
  playing = "english";
  quickMessage("Starting…");
  showScreen("dubbing");

  const asked = generation;
  try {
    const response = await fetch(quickUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dialects: [dialect.id] }),
    });
    const snapshot = await response.json();
    if (asked !== generation) return;
    if (response.status === 409 && snapshot.error?.includes("already being dubbed")) {
      hasRun = true;
      resumePoll();
      return;
    }
    if (!response.ok) throw new Error(snapshot.error || "Dub it could not start.");
    hasRun = true;
    applySnapshot(snapshot);
    clearTimeout(pollTimer);
    if (snapshot.running) {
      pollTimer = setTimeout(() => poll(), 500);
    } else {
      quickStart.disabled = false;
    }
  } catch (error) {
    if (asked !== generation) return;
    polling = false;
    const message = error instanceof TypeError
      ? "The local server could not start the dub. Make sure it is running."
      : error.message;
    quickMessage(message, true);
    dubbingErrorActions.hidden = false;
    quickStart.disabled = false;
  }
}

function togglePlayback() {
  const media = activeMedia();
  resultPlaybackError.hidden = true;
  if (media.paused || media.ended) {
    pauseManualVideos();
    media.play().catch(() => {
      resultPlaybackError.textContent = "This browser could not play the video. Try downloading the MP4.";
      resultPlaybackError.hidden = false;
    });
  } else {
    media.pause();
  }
}

function scrubFromPointer(event) {
  const rect = playerTimeline.getBoundingClientRect();
  if (!rect.width) return;
  const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
  seekTo(ratio * currentDuration());
}

quickStart.addEventListener("click", startQuickDub);
dubbingRetry.addEventListener("click", () => {
  if (currentScreenState().retryAction === "poll") resumePoll();
  else startQuickDub();
});
resultRedub.addEventListener("click", startQuickDub);

for (const backButton of [dubbingBack, resultNewVideo, brandHome]) {
  backButton.addEventListener("click", () => {
    if (currentScreenState().canGoBack) showScreen("upload");
  });
}

compareToggle.addEventListener("click", () => {
  if (!lastSnapshot) return;
  if (playing === "english") {
    const run = activeRun(lastSnapshot);
    if (run?.videoUrl) switchLanguage(run.dialect, run.videoUrl);
  } else {
    switchLanguage("english", englishUrl);
  }
});

playerPlay.addEventListener("click", togglePlayback);
resultVideoStage.addEventListener("click", togglePlayback);

playerTimeline.addEventListener("pointerdown", (event) => {
  draggingTimeline = true;
  playerTimeline.setPointerCapture(event.pointerId);
  scrubFromPointer(event);
});
playerTimeline.addEventListener("pointermove", (event) => {
  if (draggingTimeline) scrubFromPointer(event);
});
playerTimeline.addEventListener("pointerup", () => { draggingTimeline = false; });
playerTimeline.addEventListener("pointercancel", () => { draggingTimeline = false; });
playerTimeline.addEventListener("keydown", (event) => {
  const media = activeMedia();
  const duration = currentDuration();
  if (event.key === "ArrowRight") {
    event.preventDefault();
    seekTo((media.currentTime || 0) + 2);
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    seekTo((media.currentTime || 0) - 2);
  } else if (event.key === "Home") {
    event.preventDefault();
    seekTo(0);
  } else if (event.key === "End") {
    event.preventDefault();
    seekTo(duration);
  } else if (event.key === " ") {
    event.preventDefault();
    togglePlayback();
  }
});

for (const videoEl of [resultOriginalVideo, quickVideo]) {
  videoEl.addEventListener("timeupdate", syncPlayhead);
  videoEl.addEventListener("seeked", syncPlayhead);
  videoEl.addEventListener("loadedmetadata", () => {
    if (lastSnapshot && !screenResult.hidden) renderResultDetails(lastSnapshot, currentScreenState());
    else syncPlayhead();
  });
  videoEl.addEventListener("play", () => {
    pauseManualVideos();
    updatePlayButton();
  });
  videoEl.addEventListener("pause", updatePlayButton);
  videoEl.addEventListener("ended", updatePlayButton);
  videoEl.addEventListener("error", () => {
    if (!videoEl.hidden && !screenResult.hidden) {
      resultPlaybackError.textContent = "This browser could not play the video. Try downloading the MP4.";
      resultPlaybackError.hidden = false;
    }
  });
}

for (const manualVideo of [manualOriginal, manualDub]) {
  manualVideo?.addEventListener("play", pauseResultVideos);
}

document.addEventListener("review-changed", () => {
  if (hasRun && !polling) poll({ preserveScreen: true });
});

document.addEventListener("video-prepared", (event) => {
  generation += 1;
  hasRun = false;
  polling = false;
  pollFailed = false;
  pollStatus = null;
  namesSavedNotice = false;
  clearTimeout(pollTimer);
  pauseResultVideos();
  quickVideo.removeAttribute("src");
  resultOriginalVideo.src = event.detail.videoUrl;
  quickUrl = event.detail.quickUrl;
  quickReviewUrl = event.detail.reviewUrl;
  englishUrl = event.detail.videoUrl;
  clipName = event.detail.name || "";
  clipDuration = event.detail.duration || 0;
  lastSnapshot = null;
  requestedDialect = null;
  finishedDialects.clear();
  activeResultDialect = null;
  playing = "english";
  shownNames = "";
  savedNames = {};
  lastScriptKey = "";
  lastLiveKey = "";
  activeLineIndex = -1;
  stepClock = new Map();
  currentStepKey = null;
  lastActiveStep = "listening";
  quickNamesCard.hidden = true;
  openNamesEditor(false);
  quickNamesStatus.textContent = "";
  quickNamesStatus.classList.remove("error");
  quickStart.disabled = false;
  showScreen("upload");
});
