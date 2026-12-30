const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {
  STEPS,
  decideScreenState,
  effectiveStep,
  failedStepIndex,
  genderUnknownSummary,
  groupedReasons,
  linePresentation,
  nextLastActiveStep,
  pollErrorMessage,
  reviewNoteText,
  reviewSummary,
  stepStates,
} = require("../app/static/screen-state.js");

const SAMPLE_SCRIPT = [
  { turnId: "t1", speakerId: "s1", speaker: "Pepper", start: 0, end: 2, english: "Hello.", arabic: "أهلاً." },
  { turnId: "t2", speakerId: "s2", speaker: "Saffron", start: 2, end: 4, english: "Hi!", arabic: "إزيك!" },
];

function runTest(name, fn) {
  try {
    fn();
  } catch (error) {
    console.error(`FAIL ${name}: ${error.message}`);
    process.exitCode = 1;
  }
}

runTest("running snapshot stays on dubbing screen with active step and blocks Back", () => {
  const snapshot = {
    running: true,
    step: "voicing",
    script: SAMPLE_SCRIPT,
    dialects: [{ dialect: "egyptian", step: "voicing", script: SAMPLE_SCRIPT }],
    names: { Pepper: "بيان" },
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: false,
    polling: true,
    pollFailed: false,
    lastActiveStep: "voicing",
  });
  assert.equal(state.screen, "dubbing");
  assert.equal(state.canGoBack, false);
  assert.equal(state.showErrorActions, false);
  assert.equal(state.showNamesCard, false);

  const steps = stepStates(snapshot, snapshot.dialects[0], "voicing");
  assert.deepEqual(
    steps.states.map((s) => `${s.key}:${s.state}`),
    ["listening:done", "translating:done", "voicing:now", "mixing:wait"],
  );
});

runTest("done snapshot with video shows result screen as ready and counts dubbed lines", () => {
  const snapshot = {
    running: false,
    step: "done",
    script: SAMPLE_SCRIPT,
    dialects: [{
      dialect: "egyptian",
      step: "done",
      videoUrl: "/media/u/dub/j/preview?v=1",
      downloadUrl: "/media/u/dub/j/download?v=1",
      script: SAMPLE_SCRIPT,
      keptOriginal: [],
    }],
    names: { Pepper: "بيان" },
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: false,
    polling: false,
    pollFailed: false,
    lastActiveStep: "mixing",
  });
  assert.equal(state.screen, "result");
  assert.equal(state.producedVideo, true);
  assert.equal(state.retired, false);
  assert.equal(state.resultTitle, "Your dub is ready");
  assert.equal(state.countDubbedLines, true);
  assert.equal(state.canGoBack, true);
  assert.equal(state.showNamesCard, true);
});

runTest("R2 + R13: failed voicing shows Voicing failed (not Listening) and allows editing names", () => {
  const snapshot = {
    running: false,
    step: "failed",
    script: SAMPLE_SCRIPT,
    dialects: [{
      dialect: "egyptian",
      step: "failed",
      script: SAMPLE_SCRIPT,
      error: "Local voice failed",
    }],
    names: { Pepper: "بيان" },
  };
  assert.equal(nextLastActiveStep("voicing", "failed"), "voicing");
  assert.equal(failedStepIndex(snapshot, snapshot.dialects[0], "voicing"), STEPS.indexOf("voicing"));
  // Even if polling missed the voicing tick, translated script proves listening & translating finished.
  assert.equal(failedStepIndex(snapshot, snapshot.dialects[0], "listening"), STEPS.indexOf("voicing"));

  const steps = stepStates(snapshot, snapshot.dialects[0], "voicing");
  assert.deepEqual(
    steps.states.map((s) => `${s.key}:${s.state}`),
    ["listening:done", "translating:done", "voicing:fail", "mixing:wait"],
  );

  const state = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: false,
    polling: false,
    pollFailed: false,
    lastActiveStep: "voicing",
  });
  assert.equal(state.screen, "dubbing");
  assert.equal(state.producedVideo, false);
  assert.equal(state.showErrorActions, true);
  assert.equal(state.retryAction, "start");
  assert.equal(state.showNamesCard, true);
});

runTest("R1: stale failed run without video stays on dubbing screen, never Result", () => {
  const snapshot = {
    running: false,
    step: "failed",
    stale: true,
    error: "The transcript changed since this dub. Press Dub it again.",
    script: SAMPLE_SCRIPT,
    dialects: [{
      dialect: "egyptian",
      step: "failed",
      script: SAMPLE_SCRIPT,
      error: "Local voice failed",
    }],
    names: { Pepper: "بيان" },
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: true,
    polling: false,
    pollFailed: false,
    lastActiveStep: "voicing",
  });
  assert.equal(state.screen, "dubbing");
  assert.equal(state.producedVideo, false);
  assert.equal(state.retired, false);
  assert.equal(state.showErrorActions, true);
  assert.equal(state.countDubbedLines, false);

  // Even without preserveScreen, a stale failed run never opens the result screen.
  const direct = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: false,
    polling: false,
    pollFailed: false,
    lastActiveStep: "voicing",
  });
  assert.equal(direct.screen, "dubbing");
});

runTest("R1: stale retired good dub gets out-of-date title and does not count dubbed lines", () => {
  const snapshot = {
    running: false,
    step: "done",
    stale: true,
    error: "The transcript changed since this dub. Press Dub it again.",
    script: SAMPLE_SCRIPT,
    dialects: [{
      dialect: "egyptian",
      step: "done",
      script: SAMPLE_SCRIPT,
      keptOriginal: [],
    }],
    names: { Pepper: "فلفل" },
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "result",
    preserveScreen: true,
    polling: false,
    pollFailed: false,
    lastActiveStep: "mixing",
  });
  assert.equal(state.screen, "result");
  assert.equal(state.producedVideo, true);
  assert.equal(state.retired, true);
  assert.equal(state.resultTitle, "Your dub is out of date");
  assert.equal(state.countDubbedLines, false);
});

runTest("R1: review-changed refresh on upload screen never pulls user back to result", () => {
  const snapshot = {
    running: false,
    step: "done",
    stale: true,
    error: "The transcript changed since this dub. Press Dub it again.",
    dialects: [{ dialect: "egyptian", step: "done", script: SAMPLE_SCRIPT }],
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "upload",
    preserveScreen: true,
    polling: false,
    pollFailed: false,
    lastActiveStep: "mixing",
  });
  assert.equal(state.screen, "upload");
});

runTest("R3: lost connection allows Back to upload and makes Try again resume polling", () => {
  const snapshot = {
    running: true,
    step: "voicing",
    dialects: [{ dialect: "egyptian", step: "voicing", script: SAMPLE_SCRIPT }],
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: false,
    polling: false,
    pollFailed: true,
    lastActiveStep: "voicing",
  });
  assert.equal(state.screen, "dubbing");
  assert.equal(state.canGoBack, true);
  assert.equal(state.showErrorActions, true);
  assert.equal(state.retryAction, "poll");
});

runTest("R12: line kept in English shows English note and subtitle instead of Egyptian", () => {
  const kept = [{ turnId: "t2", start: 2, reason: "Voice screening failed" }];

  const dubbed = linePresentation(SAMPLE_SCRIPT[0], {
    playing: "egyptian",
    dialectName: "Egyptian",
    keptOriginal: kept,
  });
  assert.deepEqual(dubbed, {
    note: "own voice, in Egyptian",
    subtitle: "أهلاً.",
    isArabic: true,
  });

  const keptLine = linePresentation(SAMPLE_SCRIPT[1], {
    playing: "egyptian",
    dialectName: "Egyptian",
    keptOriginal: kept,
  });
  assert.deepEqual(keptLine, {
    note: "original voice, kept in English",
    subtitle: "Hi!",
    isArabic: false,
  });

  const englishAudio = linePresentation(SAMPLE_SCRIPT[0], {
    playing: "english",
    dialectName: "Egyptian",
    keptOriginal: kept,
  });
  assert.deepEqual(englishAudio, {
    note: "original voice, in English",
    subtitle: "Hello.",
    isArabic: false,
  });
});

runTest("effectiveStep handles waiting, listening, and failed", () => {
  assert.equal(effectiveStep({ step: "listening" }, { step: "waiting" }), "listening");
  assert.equal(effectiveStep({ step: "failed" }, { step: "waiting" }), "failed");
  assert.equal(effectiveStep({ step: "voicing" }, { step: "voicing" }), "voicing");
});

runTest("R17: stopped run with a video leaves dubbing for result even with preserveScreen", () => {
  const finishedWithVideo = {
    running: false,
    step: "done",
    script: SAMPLE_SCRIPT,
    dialects: [{
      dialect: "egyptian",
      step: "done",
      videoUrl: "/media/u/dub/j/preview?v=1",
      downloadUrl: "/media/u/dub/j/download?v=1",
      script: SAMPLE_SCRIPT,
    }],
  };
  const direct = decideScreenState({
    snapshot: finishedWithVideo,
    currentScreen: "dubbing",
    preserveScreen: true,
    polling: false,
    pollFailed: false,
  });
  assert.equal(direct.screen, "result");
  assert.equal(direct.producedVideo, true);

  const retiredAfterEdit = {
    running: false,
    step: "done",
    stale: true,
    error: "The transcript changed since this dub. Press Dub it again.",
    script: SAMPLE_SCRIPT,
    dialects: [{ dialect: "egyptian", step: "done", script: SAMPLE_SCRIPT }],
  };
  const retired = decideScreenState({
    snapshot: retiredAfterEdit,
    currentScreen: "dubbing",
    preserveScreen: true,
    polling: false,
    pollFailed: false,
  });
  assert.equal(retired.screen, "result");
  assert.equal(retired.retired, true);
});

runTest("R18: lost connection during voicing marks Voicing failed instead of active", () => {
  const snapshot = {
    running: true,
    step: "voicing",
    script: SAMPLE_SCRIPT,
    dialects: [{ dialect: "egyptian", step: "voicing", script: SAMPLE_SCRIPT }],
  };
  const steps = stepStates(snapshot, snapshot.dialects[0], "voicing", { pollFailed: true });
  assert.deepEqual(
    steps.states.map((s) => `${s.key}:${s.state}`),
    ["listening:done", "translating:done", "voicing:fail", "mixing:wait"],
  );
  assert.equal("reached" in steps, false);
});

runTest("R19: failed run where a script line lacks Arabic shows Translating failed", () => {
  const partialScript = [
    { turnId: "t1", speakerId: "s1", speaker: "Pepper", start: 0, end: 2, english: "Hello.", arabic: "أهلاً." },
    { turnId: "t2", speakerId: "s2", speaker: "Saffron", start: 2, end: 4, english: "Hi!", arabic: "" },
  ];
  const snapshot = {
    running: false,
    step: "failed",
    script: partialScript,
    dialects: [{
      dialect: "egyptian",
      step: "failed",
      script: partialScript,
      error: "No model produced usable Arabic for the line at 2.00 s.",
    }],
  };
  assert.equal(failedStepIndex(snapshot, snapshot.dialects[0], "translating"), STEPS.indexOf("translating"));
  const steps = stepStates(snapshot, snapshot.dialects[0], "translating");
  assert.deepEqual(
    steps.states.map((s) => `${s.key}:${s.state}`),
    ["listening:done", "translating:fail", "voicing:wait", "mixing:wait"],
  );
});

runTest("R20: 404 poll asks to prepare the video again and stops re-polling", () => {
  assert.equal(typeof pollErrorMessage, "function");
  assert.equal(
    pollErrorMessage(404, "Press Dub it to start."),
    "Prepare the video again before dubbing it.",
  );
  assert.equal(pollErrorMessage(500, "Server error"), "Server error");

  const snapshot = {
    running: true,
    step: "voicing",
    dialects: [{ dialect: "egyptian", step: "voicing", script: SAMPLE_SCRIPT }],
  };
  const state = decideScreenState({
    snapshot,
    currentScreen: "dubbing",
    preserveScreen: false,
    polling: false,
    pollFailed: true,
    pollStatus: 404,
  });
  assert.equal(state.retryAction, "start");
  assert.equal(state.showErrorActions, true);
  assert.equal(state.canGoBack, true);
});

runTest("gender review reason is included in visible note text", () => {
  const reason = "gender unknown, Arabic may use masculine forms";
  assert.equal(reviewNoteText([reason, "voice not matched"]),
    "Check this line: gender unknown, Arabic may use masculine forms; voice not matched");
});

runTest("result summary reports the active run's unknown-gender line count", () => {
  assert.equal(genderUnknownSummary({ genderUnknownCount: 2 }), "2 speakers with unknown gender");
  assert.equal(genderUnknownSummary({ genderUnknownCount: 1 }), "1 speaker with unknown gender");
  assert.equal(genderUnknownSummary({ genderUnknownCount: 0 }), "0 speakers with unknown gender");
  assert.equal(genderUnknownSummary({}), "");
});

runTest("review notes are grouped per line in the order they arrive", () => {
  const grouped = groupedReasons([
    { turnId: "t2", reason: "missing_words" },
    { turnId: "t1", reason: "hesitation pause dropped" },
    { turnId: "t2", reason: "hesitation pause dropped" },
  ]);
  assert.deepEqual([...grouped], [["t2", ["missing_words", "hesitation pause dropped"]],
    ["t1", ["hesitation pause dropped"]]]);
});

runTest("manual dub result names each accepted line that needs review, with its time", () => {
  // Sol review 4: an accepted take voiced without its pause is not in keptOriginal, so it needs its own note.
  const needsReview = [
    { turnId: "t2", reason: "hesitation pause dropped" },
    { turnId: "t1", reason: "gender unknown, Arabic may use masculine forms" },
  ];
  assert.equal(reviewSummary(needsReview, SAMPLE_SCRIPT),
    "Check this line at 2.00 s: hesitation pause dropped. "
    + "Check this line at 0.00 s: gender unknown, Arabic may use masculine forms.");
  assert.equal(reviewSummary([], SAMPLE_SCRIPT), "");
  assert.equal(reviewSummary(undefined, SAMPLE_SCRIPT), "");
});

runTest("demo UI enables all dialects and uses an isolated language chip", () => {
  const readStatic = (name) => readFileSync(path.join(__dirname, "../app/static", name), "utf8");
  const element = () => ({
    addEventListener() {},
    append() {},
    replaceChildren() {},
    querySelectorAll() { return []; },
    dataset: {},
  });
  const context = vm.createContext({
    document: {
      addEventListener() {},
      querySelector: element,
      createElement: element,
    },
    window: { LCScreenState: require("../app/static/screen-state.js") },
  });
  vm.runInContext(readStatic("upload.js"), context);
  assert.equal(vm.runInContext(
    'window.LC.DIALECTS.filter(({ready}) => ready).map(({id}) => id).join(",")',
    context,
  ), "egyptian,palestinian,saudi");
  const html = readStatic("index.html");
  assert.match(html, /<title>Lisan<\/title>/);
  assert.match(html, /<span>Lisan<\/span>/);
  assert.match(html, /id="hero-dialect">Arabic<\/em>/);
  assert.match(html, /id="upload-thumb"[^>]*preload="auto"/);
  assert.match(html, /id="live-lang-chip"><span dir="ltr">English<\/span> .*aria-hidden="true".*dir="rtl" lang="ar"/);
  assert.match(html, /id="result-new-video">&larr; Try another dialect or video/);

  vm.runInContext(readStatic("quick.js"), context);
  vm.runInContext(`
    stepClock.set("listening", { start: 1000, end: 1999 });
    stepClock.set("voicing", { start: 1000, end: 2000 });
  `, context);
  assert.equal(vm.runInContext('stepElapsedText("listening")', context), "");
  assert.equal(vm.runInContext('stepElapsedText("voicing")', context), "0:01");

  vm.runInContext(`
    const switches = [];
    let renderedDialects;
    showScreen = (screen) => { currentScreen = screen; };
    renderNames = () => {};
    switchLanguage = (dialect) => {
      switches.push(dialect);
      activeResultDialect = playing = dialect;
    };
    renderResultPlayer = (snapshot) => {
      renderedDialects = snapshot.dialects.map(({ dialect }) => dialect).join(",");
    };
    for (const dialect of ["egyptian", "palestinian", "saudi"]) {
      requestedDialect = dialect;
      currentScreen = "dubbing";
      playing = "english";
      activeResultDialect = null;
      applySnapshot({
        step: "done",
        dialects: [{ dialect, step: "done", videoUrl: "/media/" + dialect }],
      });
    }
  `, context);
  assert.equal(vm.runInContext('switches.join(",")', context), "egyptian,palestinian,saudi");
  assert.equal(vm.runInContext('renderedDialects', context), "egyptian,palestinian,saudi");
});

if (!process.exitCode) {
  console.log("screen-state tests passed");
}
