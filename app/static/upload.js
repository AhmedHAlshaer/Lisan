// Screen 1: dialect catalog, file drop/selection, thumbnail preview, and upload.
const LC_DIALECTS = Object.freeze([
  Object.freeze({
    id: "egyptian",
    name: "Egyptian",
    fullName: "Egyptian Arabic",
    arabic: "مصري",
    detail: "Everyday Egyptian · names kept · gender-aware",
    ready: true,
  }),
  Object.freeze({
    id: "palestinian",
    name: "Palestinian",
    fullName: "Palestinian Arabic",
    arabic: "فلسطيني",
    detail: "Everyday Palestinian · names kept · gender-aware",
    ready: true,
  }),
  Object.freeze({
    id: "saudi",
    name: "Saudi",
    fullName: "Saudi Arabic",
    arabic: "سعودي",
    detail: "Everyday Saudi · names kept · gender-aware",
    ready: true,
  }),
]);

function findDialect(id) {
  return LC_DIALECTS.find((item) => item.id === id) || LC_DIALECTS[0];
}

function formatClock(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  const mb = bytes / (1024 * 1024);
  return mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

function formatSeconds(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  return `${Math.round(seconds)} s`;
}

function makeOldWording(text) {
  const note = document.createElement("small");
  note.className = "old-wording";
  note.append("Shortened to fit its time. It was: ", makeArabic(text));
  return note;
}

function makeArabic(text, tag = "span") {
  const el = document.createElement(tag);
  el.className = "ar";
  el.dir = "rtl";
  el.lang = "ar";
  el.textContent = text;
  return el;
}

let activeDialectId = (LC_DIALECTS.find((item) => item.ready) || LC_DIALECTS[0]).id;

window.LC = {
  DIALECTS: LC_DIALECTS,
  makeOldWording,
  findDialect,
  selectedDialect: () => findDialect(activeDialectId),
  formatClock,
  formatSeconds,
  makeArabic,
};

const input = document.querySelector("#video-file");
const dropArea = document.querySelector("#drop-area");
const dropEmpty = document.querySelector("#drop-empty");
const uploadThumb = document.querySelector("#upload-thumb");
const thumbBadge = document.querySelector("#thumb-badge");
const thumbReplace = document.querySelector("#thumb-replace");
const fileRow = document.querySelector("#file-row");
const selectedFile = document.querySelector("#selected-file");
const fileMeta = document.querySelector("#file-meta");
const readyBadge = document.querySelector("#ready-badge");
const uploadRetry = document.querySelector("#upload-retry");
const uploadStatus = document.querySelector("#upload-status");
const heroDialect = document.querySelector("#hero-dialect");
const dialectCards = document.querySelector("#dialect-cards");
const quickStartButton = document.querySelector("#quick-start");
const editTools = document.querySelector("#edit-tools");

const manualOriginalVideo = document.querySelector("#preview-video");
const durationLabel = document.querySelector("#duration");
const previewName = document.querySelector("#preview-name");
const playbackError = document.querySelector("#playback-error");

let file = null;
let thumbObjectUrl = null;
let thumbnailSeek = null;
let busy = false;

function setUploadStatus(message, error = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error", error);
  uploadStatus.hidden = !message;
}

function setReadyState(mode) {
  readyBadge.hidden = mode === "none" || mode === "error";
  uploadRetry.hidden = mode !== "error";
  if (mode === "preparing") {
    readyBadge.classList.add("preparing");
    readyBadge.textContent = "Preparing…";
  } else if (mode === "ready") {
    readyBadge.classList.remove("preparing");
    readyBadge.innerHTML = '<span aria-hidden="true">&bull;</span> Ready';
  }
}

function updateDialectUi() {
  const dialect = findDialect(activeDialectId);
  heroDialect.textContent = dialect.fullName;
  quickStartButton.textContent = `Dub it into ${dialect.fullName} →`;
  for (const card of dialectCards.querySelectorAll("button[data-dialect]")) {
    const selected = card.dataset.dialect === dialect.id;
    card.classList.toggle("on", selected);
    card.setAttribute("aria-pressed", String(selected));
  }
}

function renderDialectCards() {
  dialectCards.replaceChildren(...LC_DIALECTS.map((dialect) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.dialect = dialect.id;
    button.className = dialect.ready ? "dialect" : "dialect soon";
    if (!dialect.ready) {
      button.disabled = true;
      button.setAttribute("aria-disabled", "true");
    }
    const name = document.createElement("b");
    name.textContent = dialect.name;
    button.append(name, makeArabic(dialect.arabic));
    if (!dialect.ready) {
      const tag = document.createElement("span");
      tag.className = "soon-tag";
      tag.textContent = "Coming next";
      button.append(tag);
    } else {
      button.addEventListener("click", () => {
        activeDialectId = dialect.id;
        updateDialectUi();
        document.dispatchEvent(new CustomEvent("dialect-changed", { detail: dialect }));
      });
    }
    return button;
  }));
  updateDialectUi();
}

function showThumbnail(src, duration, speakerCount) {
  dropEmpty.hidden = true;
  uploadThumb.hidden = false;
  thumbReplace.hidden = false;
  const current = uploadThumb.getAttribute("src");
  // Keep the decoded local frame when the upload finishes.
  const hasLocalFrame = current?.startsWith("blob:") && src.startsWith("/media/")
    && uploadThumb.readyState >= 2 && !uploadThumb.seeking && uploadThumb.currentTime > 0;
  if (current !== src && !hasLocalFrame) {
    thumbnailSeek?.abort();
    const controller = new AbortController();
    thumbnailSeek = controller;
    const seekFrame = () => {
      const length = uploadThumb.duration;
      if (uploadThumb.readyState < 1 || !Number.isFinite(length) || length <= 0) return;
      controller.abort();
      uploadThumb.currentTime = Math.min(
        2.5, Math.max(0.5, length * 0.12), length - Math.min(0.101, length / 2),
      );
    };
    uploadThumb.addEventListener("loadedmetadata", seekFrame, { signal: controller.signal });
    uploadThumb.addEventListener("loadeddata", seekFrame, { signal: controller.signal });
    uploadThumb.src = src;
  }
  const badgeParts = [];
  if (Number.isFinite(duration) && duration > 0) badgeParts.push(formatClock(duration));
  if (speakerCount > 0) badgeParts.push(`${speakerCount} ${speakerCount === 1 ? "speaker" : "speakers"}`);
  thumbBadge.textContent = badgeParts.join(" · ");
  thumbBadge.hidden = badgeParts.length === 0;
}

function showFileMeta(name, duration, size) {
  fileRow.hidden = false;
  selectedFile.textContent = name;
  const parts = ["English"];
  if (Number.isFinite(duration) && duration > 0) parts.push(formatSeconds(duration));
  if (Number.isFinite(size) && size > 0) parts.push(formatBytes(size));
  fileMeta.textContent = parts.join(" · ");
}

async function prepareFile(candidate) {
  if (!candidate || busy) return;
  busy = input.disabled = true;
  quickStartButton.disabled = true;
  setReadyState("preparing");
  setUploadStatus("");

  try {
    const response = await fetch(`/upload?name=${encodeURIComponent(candidate.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: candidate,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The video could not be prepared.");

    const speakers = result.savedReview?.speakers?.length || 0;
    showThumbnail(result.videoUrl, result.duration, speakers);
    showFileMeta(result.name, result.duration, candidate.size);
    setReadyState("ready");

    playbackError.hidden = true;
    manualOriginalVideo.src = result.videoUrl;
    durationLabel.textContent = `${result.duration.toFixed(1)} s`;
    durationLabel.hidden = false;
    previewName.textContent = result.name;
    previewName.hidden = false;
    editTools.hidden = false;

    if (result.warning) {
      setUploadStatus(result.warning, true);
    } else {
      setUploadStatus("");
    }
    document.dispatchEvent(new CustomEvent("video-prepared", { detail: result }));
  } catch (error) {
    const message = error instanceof TypeError || error instanceof SyntaxError
      ? "The local server could not finish the upload. Make sure it is running and try again."
      : error.message;
    setReadyState("error");
    setUploadStatus(message, true);
  } finally {
    busy = input.disabled = false;
  }
}

function selectFile(candidate) {
  if (busy || !candidate) return;
  if (!candidate.name.toLowerCase().endsWith(".mp4")) {
    setUploadStatus("Choose an MP4 file.", true);
    return;
  }
  if (candidate.size === 0 || candidate.size > 150 * 1024 * 1024) {
    setUploadStatus("Choose a nonempty MP4 under 150 MB.", true);
    return;
  }
  file = candidate;
  if (thumbObjectUrl) URL.revokeObjectURL(thumbObjectUrl);
  thumbObjectUrl = URL.createObjectURL(candidate);
  showThumbnail(thumbObjectUrl, 0, 0);
  showFileMeta(candidate.name, 0, candidate.size);
  prepareFile(candidate);
}

input.addEventListener("change", () => {
  selectFile(input.files[0]);
  input.value = "";
});

dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) dropArea.classList.add("dragging");
});
dropArea.addEventListener("dragleave", (event) => {
  if (!dropArea.contains(event.relatedTarget)) dropArea.classList.remove("dragging");
});
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("dragging");
  selectFile(event.dataTransfer.files[0]);
});

uploadRetry.addEventListener("click", () => {
  if (file && !busy) prepareFile(file);
});

manualOriginalVideo.addEventListener("error", () => {
  playbackError.hidden = false;
  playbackError.textContent = "This browser could not play the original. Try an MP4 exported with H.264 video and AAC audio.";
});

renderDialectCards();
