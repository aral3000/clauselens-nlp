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

test("splitting the sample contract gives back its original segments", () => {
    assert.deepEqual(splitContract(sampleText).map((s) => s.text), sample.segments.map((s) => s.text));
});

test("long paragraphs are cut at a sentence end and stay under 1,200 characters", () => {
    const parts = splitContract("This sentence is filler for a long paragraph. ".repeat(80));
    assert.ok(parts.length > 1);
    assert.ok(parts.every((p) => p.text.length <= 1200 && p.text.endsWith(".")));
});

test("text pasted from Word, one paragraph per line, is split per paragraph", () => {
    const paragraph = "The supplier shall keep complete records and shall make them available for inspection on request by the customer at any time.";
    assert.equal(splitContract([paragraph, paragraph, paragraph].join("\n")).length, 3);
});

test("lines wrapped by a PDF stay together", () => {
    const wrapped = "The supplier shall keep complete records and shall make\nthem available for inspection on request by the\ncustomer at any time during the term.";
    assert.equal(splitContract(wrapped).length, 1);
});

test("a finding points at real words in the text", () => {
    const text = "This Agreement shall be governed by and construed in accordance with the laws of the State of New York.";
    const [segment] = analyze(model, text);
    const finding = segment.findings.find((f) => f.type === "Governing Law");
    assert.ok(finding, "Governing Law not found");
    assert.ok(finding.words.length > 0);
    for (const [from, to] of finding.words) assert.match(segment.text.slice(from, to), /^[\p{L}\p{N}_]+$/u);
    assert.ok(finding.words.some(([from, to]) => /governed|laws/i.test(segment.text.slice(from, to))));
});

test("text without any clause gives no finding, and empty text gives no segment", () => {
    const [segment] = analyze(model, "The weather was pleasant this morning and we walked to the market to buy fresh bread and fruit.");
    assert.deepEqual(segment.findings, []);
    assert.deepEqual(analyze(model, "  \n "), []);
});
