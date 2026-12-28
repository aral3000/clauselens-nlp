// The ClauseLens TF-IDF model, run in the browser. The text never leaves the page.

const WORD = /[\p{L}\p{N}_]{2,}/gu;
const MAX_CHARS = 1200;
const MIN_CHARS = 40;

/** Words as scikit-learn sees them, with their position in the original text. */
export function tokenize(text) {
    return Array.from(text.matchAll(WORD), (m) => ({ word: m[0].toLowerCase(), from: m.index, to: m.index + m[0].length }));
}

/** Positions of the paragraphs in a block that has no blank line inside. */
function linesToParagraphs(text, from, to) {
    const lines = Array.from(text.slice(from, to).matchAll(/[^\n]*\S[^\n]*/g), (m) => ({ from: from + m.index, to: from + m.index + m[0].length, text: m[0].trim() }));
    if (lines.length < 2) return [[from, to]];
    const ends = (line) => /[.;:!?]["'\u201d\u2019)]*$/.test(line.text);
    const total = lines.reduce((sum, line) => sum + line.text.length, 0);
    const complete = lines.reduce((sum, line) => sum + (ends(line) ? line.text.length : 0), 0);
    // Word puts a whole paragraph on one line, so most lines end a sentence. A PDF wraps lines at a fixed width.
    const onePerLine = complete / total > 0.6;
    const longest = Math.max(...lines.map((line) => line.text.length));

    const paragraphs = [];
    let start = lines[0].from;
    lines.forEach((line, i) => {
        const last = i === lines.length - 1;
        if (last || onePerLine || (ends(line) && line.text.length < longest * 0.8)) {
            paragraphs.push([start, line.to]);
            if (!last) start = lines[i + 1].from;
        }
    });
    return paragraphs;
}

/**
 * Same splitting rules as ml/prepare_cuad.py, so the model sees text shaped like its training data.
 * CUAD almost never has a line break inside a paragraph; pasted text often does, and linesToParagraphs handles that.
 */
export function splitContract(input) {
    const text = input.replace(/\r\n?/g, "\n");
    const segments = [];
    let skipped = 0;

    const add = (from, to) => {
        const raw = text.slice(from, to);
        const part = raw.trim();
        if (!part) return;
        const start = from + raw.length - raw.trimStart().length;
        if (part.length >= MIN_CHARS) segments.push({ text: part, from: start, to: start + part.length });
        else skipped += 1;
    };
    const addParagraph = (from, to) => {
        const raw = text.slice(from, to);
        let pos = from + (raw.length - raw.trimStart().length);
        const end = pos + raw.trim().length;
        if (end - pos <= MAX_CHARS) return add(pos, end);
        while (pos < end) {
            let limit = Math.min(pos + MAX_CHARS, end);
            if (limit < end) {
                const window = text.slice(pos + MIN_CHARS, limit);
                const sentence = window.lastIndexOf(". ");
                const space = window.lastIndexOf(" ");
                if (sentence !== -1) limit = pos + MIN_CHARS + sentence + 1;
                else if (space !== -1) limit = pos + MIN_CHARS + space;
            }
            add(pos, limit);
            pos = limit;
        }
    };
    const addBlock = (from, to) => linesToParagraphs(text, from, to).forEach(([a, b]) => addParagraph(a, b));

    let cursor = 0;
    for (const gap of text.matchAll(/\n\s*\n+/g)) {
        addBlock(cursor, gap.index);
        cursor = gap.index + gap[0].length;
    }
    addBlock(cursor, text.length);

    // A single short clause is still worth reading when it is all there is.
    const whole = text.trim();
    if (!segments.length && tokenize(whole).length >= 3) {
        const from = text.indexOf(whole);
        return { segments: [{ text: whole, from, to: from + whole.length }], skipped: 0 };
    }
    return { segments, skipped };
}

export function createModel(meta, vocabText, buffer) {
    const { classes, cutoffs, intercept, scale, terms: size } = meta;
    const index = new Map(vocabText.split("\n").map((term, i) => [term, i]));
    const idf = new Float32Array(buffer, 0, size);
    const weights = new Int16Array(buffer, size * 4, size * classes.length);

    /** Known terms in the text: their TF-IDF value and the words they cover. */
    function features(text) {
        const tokens = tokenize(text);
        const found = new Map();
        const count = (term, covered) => {
            const id = index.get(term);
            if (id === undefined) return;
            if (!found.has(id)) found.set(id, { count: 0, tokens: [] });
            const entry = found.get(id);
            entry.count += 1;
            entry.tokens.push(...covered);
        };
        tokens.forEach((token, i) => {
            count(token.word, [token]);
            if (i + 1 < tokens.length) count(`${token.word} ${tokens[i + 1].word}`, [token, tokens[i + 1]]);
        });
        let sumOfSquares = 0;
        for (const [id, entry] of found) {
            entry.value = (1 + Math.log(entry.count)) * idf[id];
            sumOfSquares += entry.value ** 2;
        }
        const norm = Math.sqrt(sumOfSquares) || 1;
        for (const entry of found.values()) entry.value /= norm;
        return found;
    }

    const effect = (c, id, value) => weights[c * size + id] * scale[c] * value;

    function score(found) {
        return classes.map((_, c) => {
            let logit = intercept[c];
            for (const [id, { value }] of found) logit += effect(c, id, value);
            return 1 / (1 + Math.exp(-logit));
        });
    }

    /** The words that raised the score of one clause type the most, as [from, to] positions. */
    function topWords(found, c, limit = 6) {
        const byWord = new Map();
        for (const [id, { value, tokens }] of found) {
            const share = effect(c, id, value) / tokens.length;
            for (const { from, to } of tokens) {
                const word = byWord.get(from) ?? { from, to, gain: 0 };
                word.gain += share;
                byWord.set(from, word);
            }
        }
        return [...byWord.values()]
            .filter((w) => w.gain > 0)
            .sort((a, b) => b.gain - a.gain)
            .slice(0, limit)
            .sort((a, b) => a.from - b.from)
            .map(({ from, to }) => [from, to]);
    }

    return { classes, cutoffs, features, score, topWords, predict: (text) => score(features(text)) };
}

/** Splits a contract and lists the clause types found in each segment. */
export function analyze(model, contract) {
    const { segments, skipped } = splitContract(contract);
    return {
        skipped,
        segments: segments.map((segment) => {
            const found = model.features(segment.text);
            const scores = model.score(found);
            const findings = model.classes
                .map((type, c) => ({ type, score: scores[c], cutoff: model.cutoffs[c], c }))
                .filter((f) => f.score >= f.cutoff)
                .map(({ c, ...finding }) => ({ ...finding, words: model.topWords(found, c) }));
            return { ...segment, findings };
        }),
    };
}

export async function loadModel(base = "model/") {
    const get = async (name) => {
        const response = await fetch(base + name);
        if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
        return response;
    };
    const [meta, vocab, weights] = await Promise.all([
        get("model.json").then((r) => r.json()),
        get("vocab.txt").then((r) => r.text()),
        get("weights.dat").then((r) => r.arrayBuffer()),
    ]);
    return createModel(meta, vocab, weights);
}
