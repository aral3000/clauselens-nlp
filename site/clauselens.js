// The ClauseLens TF-IDF model, run in the browser. The text never leaves the page.

const WORD = /[\p{L}\p{N}_]{2,}/gu;
const MAX_CHARS = 1200;
const MIN_CHARS = 40;

/** Words as scikit-learn sees them, with their position in the original text. */
export function tokenize(text) {
    return Array.from(text.matchAll(WORD), (m) => ({ word: m[0].toLowerCase(), from: m.index, to: m.index + m[0].length }));
}

/** Where one paragraph ends and the next begins. */
function paragraphBreak(text) {
    if (/\S\s*\n\s*\n+\s*\S/.test(text)) return /\n\s*\n+/g;
    // Word puts each paragraph on one long line. Lines wrapped by a PDF are short and belong together.
    const lines = text.split("\n").filter((line) => line.trim());
    const average = lines.reduce((sum, line) => sum + line.length, 0) / (lines.length || 1);
    return average > 110 ? /\n+/g : /\n\s*\n+/g;
}

/** Same splitting rules as ml/prepare_cuad.py, so the model sees text shaped like its training data. */
export function splitContract(input) {
    const text = input.replace(/\r\n?/g, "\n");
    const segments = [];

    const add = (from, to) => {
        const part = text.slice(from, to).trim();
        if (part.length >= MIN_CHARS) segments.push({ text: part });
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

    let cursor = 0;
    for (const gap of text.matchAll(paragraphBreak(text))) {
        addParagraph(cursor, gap.index);
        cursor = gap.index + gap[0].length;
    }
    addParagraph(cursor, text.length);
    return segments;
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
    return splitContract(contract).map(({ text }) => {
        const found = model.features(text);
        const scores = model.score(found);
        const findings = model.classes
            .map((type, c) => ({ type, score: scores[c], cutoff: model.cutoffs[c], c }))
            .filter((f) => f.score >= f.cutoff)
            .map(({ c, ...finding }) => ({ ...finding, words: model.topWords(found, c) }));
        return { text, findings };
    });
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
