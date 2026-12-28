// Run with: node --test "tests/*.test.mjs"
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

import { analyze, createModel, splitContract, tokenize } from "../site/clauselens.js";

const at = (path) => new URL(path, import.meta.url);
const json = async (path) => JSON.parse(await readFile(at(path), "utf8"));

const [meta, vocab, weights, sample, expected] = await Promise.all([
    json("../site/model/model.json"),
    readFile(at("../site/model/vocab.txt"), "utf8"),
    readFile(at("../site/model/weights.dat")),
    json("../site/sample-contract.json"),
    json("./expected-probabilities.json"),
]);
const model = createModel(meta, vocab, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));
const analyzeText = (m, text) => analyze(m, text).segments;
const sampleText = sample.segments.map((s) => s.text).join("\n\n");

test("tokenize matches scikit-learn: lowercase words of two or more characters", () => {
    assert.deepEqual(tokenize("The Party's A/B test_1, café 7 10%").map((t) => t.word), ["the", "party", "test_1", "café", "10"]);
});

test("browser probabilities match the Python model on every sample segment", () => {
    assert.equal(expected.length, sample.segments.length);
    sample.segments.forEach((segment, i) => {
        model.predict(segment.text).forEach((p, c) => {
            assert.ok(Math.abs(p - expected[i][c]) < 0.002, `segment ${i}, ${meta.classes[c]}: ${p} instead of ${expected[i][c]}`);
        });
    });
});

const pieces = (text) => splitContract(text).segments.map((s) => s.text);
const CLAUSES = [
    "Either party may terminate this Agreement at any time without cause upon thirty (30) days prior written notice to the other party.",
    "This Agreement shall be governed by and construed in accordance with the laws of the State of New York, without regard to conflicts.",
    "The Supplier shall deliver the goods to the address named in the order within ten business days after it accepts the order in writing.",
];
const wrap = (text, width) => text.split(" ").reduce((lines, word) => {
    const last = lines.at(-1);
    if (last && `${last} ${word}`.length <= width) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
    return lines;
}, []).join("\n");

test("splitting the sample contract gives back its original segments and their positions", () => {
    const { segments, skipped } = splitContract(sampleText);
    assert.deepEqual(segments.map((s) => s.text), sample.segments.map((s) => s.text));
    assert.equal(skipped, 0);
    for (const { text, from, to } of segments) assert.equal(sampleText.slice(from, to), text);
});

test("long paragraphs are cut at a sentence end and stay under 1,200 characters", () => {
    const parts = pieces("This sentence is filler for a long paragraph. ".repeat(80));
    assert.ok(parts.length > 1);
    assert.ok(parts.every((p) => p.length <= 1200 && p.endsWith(".")));
});

test("text pasted from Word, one paragraph per line, is split per paragraph", () => {
    assert.deepEqual(pieces(CLAUSES.join("\n")), CLAUSES);
});

test("one blank line elsewhere does not change how the other lines are split", () => {
    const closing = "Signed by the parties through their authorized representatives on the date first written above.";
    assert.deepEqual(pieces(`${CLAUSES.join("\n")}\n\n${closing}`), [...CLAUSES, closing]);
});

test("lines wrapped by a PDF stay together at any width", () => {
    const paragraph = `${CLAUSES[0]} ${CLAUSES[2]} ${CLAUSES[1]}`;
    for (const width of [60, 80, 125, 160]) assert.equal(pieces(wrap(paragraph, width)).length, 1, `width ${width}`);
});

test("wrapped paragraphs without blank lines are split where a paragraph ends", () => {
    const text = CLAUSES.map((clause) => wrap(clause, 80)).join("\n");
    assert.equal(pieces(text).length, 3);
});

test("a short clause on its own is read, and short pieces in a longer text are counted", () => {
    assert.deepEqual(pieces("Governed by New York law."), ["Governed by New York law."]);
    const { segments, skipped } = splitContract(`GOVERNING LAW\n\n${CLAUSES[1]}`);
    assert.equal(segments.length, 1);
    assert.equal(skipped, 1);
});

test("the demo leaves out Uncapped Liability, which the model often gets backwards", () => {
    assert.equal(meta.classes.length, 7);
    assert.ok(!meta.classes.includes("Uncapped Liability"));
});

test("a finding points at real words in the text", () => {
    const text = "This Agreement shall be governed by and construed in accordance with the laws of the State of New York.";
    const [segment] = analyzeText(model, text);
    const finding = segment.findings.find((f) => f.type === "Governing Law");
    assert.ok(finding, "Governing Law not found");
    assert.ok(finding.words.length > 0);
    for (const [from, to] of finding.words) assert.match(segment.text.slice(from, to), /^[\p{L}\p{N}_]+$/u);
    assert.ok(finding.words.some(([from, to]) => /governed|laws/i.test(segment.text.slice(from, to))));
});

test("text without any clause gives no finding, and empty text gives no segment", () => {
    const [segment] = analyzeText(model, "The weather was pleasant this morning and we walked to the market to buy fresh bread and fruit.");
    assert.deepEqual(segment.findings, []);
    assert.deepEqual(analyzeText(model, "  \n "), []);
});
