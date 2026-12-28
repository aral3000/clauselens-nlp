// Compares the browser model with the Python model on every test segment.
// Needs the output of ml/export_web.py: node tests/full-parity.mjs [ml/artifacts/web_parity.json]
import { readFile } from "node:fs/promises";

import { createModel } from "../site/clauselens.js";

const site = (name) => new URL(`../site/model/${name}`, import.meta.url);
const [meta, vocab, weights, rows] = await Promise.all([
    readFile(site("model.json"), "utf8").then(JSON.parse),
    readFile(site("vocab.txt"), "utf8"),
    readFile(site("weights.dat")),
    readFile(process.argv[2] ?? "ml/artifacts/web_parity.json", "utf8").then(JSON.parse),
]);
const model = createModel(meta, vocab, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));

let largest = 0;
let different = 0;
for (const { text, p } of rows) {
    model.predict(text).forEach((score, c) => {
        largest = Math.max(largest, Math.abs(score - p[c]));
        if (score >= meta.cutoffs[c] !== p[c] >= meta.cutoffs[c]) different += 1;
    });
}
console.log(`${rows.length} segments, ${different} different decisions, largest score difference ${largest.toFixed(6)}`);
process.exitCode = different ? 1 : 0;
