const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

test("review renders every applicable speaker notice on its own turn", () => {
  // Minimal DOM surface needed to run the real review renderer.
  const element = (tagName) => ({
    tagName,
    children: [],
    classList: { toggle() {} },
    addEventListener() {},
    setAttribute() {},
    add() {},
    append(...children) { this.children.push(...children); },
    replaceChildren() { this.children = []; },
  });
  const nodes = new Map();
  const document = {
    createElement: element,
    addEventListener() {},
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, element(selector));
      return nodes.get(selector);
    },
  };
  const draft = {
    speakers: [{ id: "s1", name: "One" }, { id: "s2", name: "Two" }, { id: "s3", name: "Three" }],
    turns: [
      { id: "t1", speakerId: "s1", start: 0, end: 1, text: "Hello" },
      { id: "t2", speakerId: "s2", start: 1, end: 2, text: "Hi" },
      { id: "t3", speakerId: "s3", start: 2, end: 3, text: "Answer the phone" },
    ],
    speakerChecks: [
      { turnId: "t1", kind: "note", from: "s1" },
      { turnId: "t2", kind: "move", from: "s1", to: "s2" },
      { turnId: "t1", kind: "note", from: "s1", reason: "speaker changed mid-sentence" },
      { turnId: "t1", kind: "note", from: "s2", reason: "stale notice" },
      { turnId: "t3", kind: "split", from: "s1", to: "s3" },
    ],
  };
  const script = fs.readFileSync(path.join(__dirname, "../app/static/review.js"), "utf8");
  vm.runInNewContext(script + "\nshowDraft(draft);", { document, draft, Option: function () {} });
  const notices = nodes.get("#dialogue-turns").children.map((row) =>
    row.children[1].children.filter((child) => child.tagName === "span" && !child.hidden)
      .map((child) => child.textContent));
  assert.deepEqual(notices, [["Check speaker", "speaker changed mid-sentence"], ["Moved from One"], ["Moved from One"]]);
});
