// Pure UI state helpers shared between quick.js and Node tests.
(function initScreenState(root) {
  const STEPS = Object.freeze(["listening", "translating", "voicing", "mixing"]);

  function effectiveStep(snapshot, run) {
    if (!run || run.step === "waiting") {
      if (snapshot?.step === "listening") return "listening";
      if (snapshot?.step === "failed") return "failed";
      return "waiting";
    }
    return run.step;
  }

  function nextLastActiveStep(previous, step) {
    return STEPS.includes(step) ? step : (previous || "listening");
  }

  function hasCompleteTranslation(script) {
    return Array.isArray(script)
      && script.length > 0
      && script.every((line) => typeof line?.arabic === "string" && line.arabic.trim().length > 0);
  }

  function failedStepIndex(snapshot, run, lastActiveStep) {
    const tracked = STEPS.includes(lastActiveStep) ? STEPS.indexOf(lastActiveStep) : 0;
    let inferred = 0;
    if (hasCompleteTranslation(run?.script)) inferred = STEPS.indexOf("voicing");
    else if (run?.script?.length || snapshot?.script?.length) inferred = STEPS.indexOf("translating");
    return Math.max(tracked, inferred);
  }

  function stepStates(snapshot, run, lastActiveStep, { pollFailed = false } = {}) {
    const rawStep = effectiveStep(snapshot, run);
    const step = pollFailed && snapshot?.running ? "failed" : rawStep;
    const active = nextLastActiveStep(lastActiveStep, rawStep);
    const reached = step === "done"
      ? STEPS.length
      : step === "failed"
        ? failedStepIndex(snapshot, run, active)
        : STEPS.indexOf(step);
    const states = STEPS.map((key, index) => {
      const state = step === "failed" && index === reached
        ? "fail"
        : index < reached
          ? "done"
          : index === reached
            ? "now"
            : "wait";
      return { key, state };
    });
    return { effectiveStep: step, states };
  }

  function pollErrorMessage(status, serverError) {
    if (status === 404) return "Prepare the video again before dubbing it.";
    return serverError || "The dub status could not be read.";
  }

  function decideScreenState({
    snapshot,
    currentScreen = "upload",
    preserveScreen = false,
    polling = false,
    pollFailed = false,
    pollStatus = null,
  }) {
    const dialects = snapshot?.dialects || [];
    const finished = dialects.filter((run) => Boolean(run.videoUrl));
    const producedVideo = finished.length > 0
      || Boolean(snapshot?.stale && dialects.some((run) => run.step === "done"));
    const retired = Boolean(snapshot?.stale && producedVideo && finished.length === 0);
    const activeRun = Boolean(snapshot?.running) && !pollFailed;

    let screen;
    if (!snapshot) {
      screen = currentScreen || "upload";
    } else if (activeRun) {
      screen = "dubbing";
    } else if (preserveScreen && (currentScreen === "upload" || currentScreen === "result")) {
      screen = currentScreen;
    } else if (producedVideo) {
      screen = "result";
    } else {
      screen = "dubbing";
    }

    const nameCount = Object.keys(snapshot?.names || {}).length;
    return {
      screen,
      producedVideo,
      retired,
      resultTitle: retired ? "Your dub is out of date" : "Your dub is ready",
      countDubbedLines: finished.length > 0 && !snapshot?.stale,
      canGoBack: !polling,
      showErrorActions: Boolean(pollFailed) || Boolean(snapshot && !snapshot.running && !producedVideo),
      retryAction: pollFailed && snapshot?.running && pollStatus !== 404 ? "poll" : "start",
      showNamesCard: !polling && !activeRun && nameCount > 0,
    };
  }

  function linePresentation(line, { playing, dialectName, keptOriginal }) {
    if (playing === "english") {
      return {
        note: "original voice, in English",
        subtitle: line?.english || "",
        isArabic: false,
      };
    }
    const kept = Boolean(
      line?.turnId && (keptOriginal || []).some((item) => item.turnId === line.turnId),
    );
    if (kept) {
      return {
        note: "original voice, kept in English",
        subtitle: line?.english || "",
        isArabic: false,
      };
    }
    return {
      note: `own voice, in ${dialectName}`,
      subtitle: line?.arabic || "",
      isArabic: true,
    };
  }

  function reviewNoteText(reasons) {
    return `Check this line: ${reasons.join("; ")}`;
  }

  // needsReview rows ({ turnId, reason }) as a Map of turnId to its reasons, in arrival order.
  function groupedReasons(needsReview = []) {
    const grouped = new Map();
    for (const { turnId, reason } of needsReview) grouped.set(turnId, [...(grouped.get(turnId) ?? []), reason]);
    return grouped;
  }

  // One sentence per line that needs review, located by its start time in `script`.
  function reviewSummary(needsReview, script = []) {
    const starts = new Map(script.map((line) => [line.turnId, line.start]));
    return [...groupedReasons(needsReview)].map(([turnId, reasons]) =>
      `Check this line at ${Number(starts.get(turnId)).toFixed(2)} s: ${reasons.join("; ")}.`).join(" ");
  }

  function genderUnknownSummary(run) {
    const count = run?.genderUnknownCount;
    return Number.isInteger(count) ? `${count} ${count === 1 ? "speaker" : "speakers"} with unknown gender` : "";
  }

  const api = Object.freeze({
    STEPS,
    effectiveStep,
    nextLastActiveStep,
    failedStepIndex,
    pollErrorMessage,
    stepStates,
    decideScreenState,
    linePresentation,
    reviewNoteText,
    groupedReasons,
    reviewSummary,
    genderUnknownSummary,
  });

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.LCScreenState = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
