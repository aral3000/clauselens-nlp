// Reads the text of a PDF in the browser with PDF.js. The file never leaves the page.

const ENDS = /[.;:!?]["'\u201d\u2019)]*$/;
const NUMBERED = /^(\(?[a-z0-9]{1,3}[.)]|\d+(\.\d+)+\.?|section \d|article [\divx])/i;
const PAGE_NUMBER = /^(page\s*)?[-\u2013\u2014]?\s*\d{1,4}\s*[-\u2013\u2014]?(\s*(of|\/)\s*\d{1,4})?$/i;

/** Joins the text items of one page into lines. */
function pageLines(items) {
    const lines = [];
    let line = null;
    for (const { str, transform, width, height, hasEOL } of items) {
        const [a, b, , , x, y] = transform;
        const upright = Math.abs(b) <= Math.abs(a) * 0.1;
        if (upright && str) {
            const size = height || Math.abs(a);
            if (line && Math.abs(line.y - y) > Math.max(size, line.size) * 0.5) line = null;
            if (!line) lines.push(line = { text: "", x, y, right: x, size });
            // PDF.js adds most spaces itself; a visible gap without one is still a space.
            if (line.text && x - line.right > size * 0.2 && !/\s$/.test(line.text) && !/^\s/.test(str)) line.text += " ";
            line.text += str;
            line.right = Math.max(line.right, x + width);
        }
        if (hasEOL && upright) line = null;
    }
    return lines.map((l) => ({ ...l, text: l.text.replace(/\s+/g, " ").trim() })).filter((l) => l.text);
}

/** Removes page numbers, and headers or footers that repeat on most pages. */
function withoutMargins(pages) {
    const key = (line) => line.text.replace(/\d+/g, "#").toLowerCase();
    const strip = (edge) => {
        const counts = new Map();
        for (const lines of pages) if (lines.length) counts.set(key(lines.at(edge)), (counts.get(key(lines.at(edge))) ?? 0) + 1);
        const repeated = (line) => counts.get(key(line)) >= 3 && counts.get(key(line)) > pages.length / 2;
        pages = pages.map((lines) => {
            if (!lines.length || !(PAGE_NUMBER.test(lines.at(edge).text) || repeated(lines.at(edge)))) return lines;
            return edge ? lines.slice(0, -1) : lines.slice(1);
        });
    };
    // Twice, because a page number often sits next to a header or footer.
    for (const edge of [0, -1, 0, -1]) strip(edge);
    return pages;
}

/** Text with one paragraph per line and a blank line between paragraphs, from the text items of each page. */
export function pagesToText(pages) {
    const lines = withoutMargins(pages.map(pageLines)).flatMap((page, number) => page.map((line) => ({ ...line, page: number })));
    const gaps = lines.slice(1).map((line, i) => (line.page === lines[i].page ? lines[i].y - line.y : 0)).filter((gap) => gap > 0).sort((a, b) => a - b);
    const normalGap = gaps[Math.floor(gaps.length / 4)] ?? Infinity;
    const left = lines.reduce((min, line) => Math.min(min, line.x), Infinity);
    const right = lines.reduce((max, line) => Math.max(max, line.right), 0);

    const startsParagraph = (line, before) => {
        const ended = ENDS.test(before.text);
        const gap = before.y - line.y;
        // On a new page or column the distance says nothing, so only a finished sentence closes the paragraph.
        if (line.page !== before.page || gap <= 0) return ended;
        return gap > normalGap * 1.35 || (ended && (before.right < right - (right - left) * 0.2 || NUMBERED.test(line.text) || line.x - before.x > line.size));
    };

    let text = "";
    lines.forEach((line, i) => {
        if (i && startsParagraph(line, lines[i - 1])) text += "\n\n";
        else if (text.endsWith("\u00ad")) text = text.slice(0, -1);
        else if (i && !/\p{L}-$/u.test(text)) text += " ";
        text += line.text;
    });
    return text.replace(/\u00ad/g, "");
}

let library;
/** PDF.js is large, so it is only downloaded when someone opens a PDF. */
const loadLibrary = () => (library ??= import("./vendor/pdfjs/pdf.min.mjs").then((pdfjs) => {
    pdfjs.GlobalWorkerOptions.workerSrc = new URL("vendor/pdfjs/pdf.worker.min.mjs", import.meta.url).href;
    return pdfjs;
}).catch((error) => { library = undefined; throw error; }));

/** Reads all pages. Throws PasswordException or InvalidPDFException (see error.name) when that is not possible. */
export async function readPdf(data) {
    const pdfjs = await loadLibrary();
    const task = pdfjs.getDocument({ data, disableFontFace: true, verbosity: 0 });
    try {
        const pdf = await task.promise;
        const pages = [];
        for (let number = 1; number <= pdf.numPages; number += 1) {
            const page = await pdf.getPage(number);
            pages.push((await page.getTextContent()).items);
            page.cleanup();
        }
        return { text: pagesToText(pages), pages: pages.length, emptyPages: pages.filter((items) => !items.some((item) => /\S/.test(item.str))).length };
    } finally {
        await task.destroy();
    }
}
