const input = document.querySelector("#video-file");
const dropArea = document.querySelector("#drop-area");
const selectedFile = document.querySelector("#selected-file");
const uploadButton = document.querySelector("#upload-button");
const uploadStatus = document.querySelector("#upload-status");
const emptyPreview = document.querySelector("#empty-preview");
const video = document.querySelector("#preview-video");
const durationLabel = document.querySelector("#duration");
const previewName = document.querySelector("#preview-name");
const playbackError = document.querySelector("#playback-error");

let file = null;
let busy = false;

function status(message, error = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error", error);
}

function selectFile(candidate) {
  if (busy || !candidate) return;
  file = null;
  selectedFile.hidden = true;
  uploadButton.disabled = true;
  if (!candidate.name.toLowerCase().endsWith(".mp4")) {
    status("Choose an MP4 file.", true);
    return;
  }
  if (candidate.size === 0 || candidate.size > 150 * 1024 * 1024) {
    status("Choose a nonempty MP4 under 150 MB.", true);
    return;
  }
  file = candidate;
  selectedFile.textContent = candidate.name;
  selectedFile.hidden = false;
  uploadButton.disabled = false;
  status("Ready to prepare.");
}

input.addEventListener("change", () => {
  selectFile(input.files[0]);
  input.value = "";
});
dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) dropArea.classList.add("dragging");
});
dropArea.addEventListener("dragleave", () => dropArea.classList.remove("dragging"));
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("dragging");
  selectFile(event.dataTransfer.files[0]);
});

video.addEventListener("error", () => {
  playbackError.hidden = false;
  playbackError.textContent = "This browser could not play the original. Try an MP4 exported with H.264 video and AAC audio.";
});

uploadButton.addEventListener("click", async () => {
  if (!file || busy) return;
  busy = input.disabled = uploadButton.disabled = true;
  status("Preparing the video and extracting audio…");
  try {
    const response = await fetch(`/upload?name=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The video could not be prepared.");

    playbackError.hidden = true;
    emptyPreview.hidden = true;
    video.hidden = false;
    video.src = result.videoUrl;
    durationLabel.textContent = `${result.duration.toFixed(1)} s`;
    durationLabel.hidden = false;
    previewName.textContent = result.name;
    previewName.hidden = false;
    if (result.warning) {
      status(result.warning, true);
    } else {
      status("Audio is ready. You can play and seek the original.");
    }
    document.dispatchEvent(new CustomEvent("video-prepared", { detail: result }));
  } catch (error) {
    const message = error instanceof TypeError || error instanceof SyntaxError
      ? "The local server could not finish the upload. Make sure it is running and try again."
      : error.message;
    status(message, true);
  } finally {
    busy = input.disabled = uploadButton.disabled = false;
  }
});
