import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { pagesToText, readPdf } from "../site/pdf.js";

// One line of text as PDF.js reports it: y counts up from the bottom of the page.
const line = (str, y, { x = 72, size = 11, width = 450 } = {}) => [
    { str, transform: [size, 0, 0, size, x, y], width, height: size, hasEOL: false },
    { str: "", transform: [size, 0, 0, size, x, y], width: 0, height: 0, hasEOL: true },
];
const page = (...lines) => lines.flat();
const fixture = async (name) => new Uint8Array(await readFile(new URL(`fixtures/${name}`, import.meta.url)));

test("lines of one paragraph are joined, and a larger gap starts a new paragraph", () => {
    const text = pagesToText([page(
        line("This Agreement shall be governed by the laws of", 700),
        line("the State of New York.", 686, { width: 150 }),
        line("Either party may terminate this Agreement at any", 660),
        line("time without cause.", 646, { width: 130 }),
    )]);
    assert.equal(text, "This Agreement shall be governed by the laws of the State of New York.\n\nEither party may terminate this Agreement at any time without cause.");
});

test("without extra gaps, a short line that ends a sentence closes the paragraph", () => {
    const text = pagesToText([page(
        line("This Agreement shall be governed by the laws of", 700),
        line("the State of New York.", 686, { width: 150 }),
        line("Either party may terminate this Agreement at any", 672),
        line("time without cause.", 658, { width: 130 }),
    )]);
    assert.equal(text.split("\n\n").length, 2);
});

test("an indented line after a finished sentence starts a new paragraph", () => {
    const text = pagesToText([page(
        line("This Agreement shall be governed by the laws of", 700, { x: 100, width: 422 }),
        line("the State of New York, and by no other law at all.", 686),
        line("Either party may terminate this Agreement at any", 672, { x: 100, width: 422 }),
        line("time without cause, after it gives written notice.", 658),
    )]);
    assert.equal(text.split("\n\n").length, 2);
});

test("a paragraph that runs over a page break stays whole, without page numbers and repeated headers", () => {
    const text = pagesToText([
        page(line("Consulting Agreement", 760), line("The Consultant shall not compete with the", 700), line("1", 40, { width: 6 })),
        page(line("Consulting Agreement", 760), line("Company for one year.", 700, { width: 140 }), line("Page 2 of 3", 40, { width: 50 })),
        page(line("Consulting Agreement", 760), line("All notices must be in writing.", 700, { width: 200 }), line("- 3 -", 40, { width: 20 })),
    ]);
    assert.equal(text, "The Consultant shall not compete with the Company for one year.\n\nAll notices must be in writing.");
});

test("words split over several text items keep their spaces, and vertical text is left out", () => {
    const at = (str, x, width) => ({ str, transform: [11, 0, 0, 11, x, 700], width, height: 11, hasEOL: false });
    const side = { str: "DRAFT", transform: [0, 11, -11, 0, 20, 300], width: 40, height: 11, hasEOL: true };
    assert.equal(pagesToText([[at("Govern", 72, 34), at("ing", 106, 16), at("Law", 126, 20), side]]), "Governing Law");
});

test("a real PDF is read page by page", async () => {
    const { text, pages, emptyPages } = await readPdf(await fixture("contract.pdf"));
    assert.equal(pages, 2);
    assert.equal(emptyPages, 0);
    assert.match(text, /governed by and construed in accordance with the laws of the State of New York/);
    assert.match(text, /shall not compete with the Company or provide services to any competitor/);
    assert.doesNotMatch(text, /[^\n]\n[^\n]/);
});

test("a PDF without text reports its empty pages", async () => {
    const { text, pages, emptyPages } = await readPdf(await fixture("no-text.pdf"));
    assert.equal(text, "");
    assert.equal(emptyPages, pages);
});

test("a file that is not a PDF is refused", async () => {
    await assert.rejects(readPdf(new TextEncoder().encode("Just a text file")), { name: "InvalidPDFException" });
});
