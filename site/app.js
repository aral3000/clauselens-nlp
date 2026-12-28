import { analyze, loadModel, splitContract } from "./clauselens.js";

const MEANING = {
    "Uncapped Liability": "One side's liability may have no upper limit.",
    "Auto-Renewal / Renewal Term": "The contract can be extended, sometimes automatically.",
    "Termination for Convenience": "A side can end the contract without giving a reason.",
    "Non-Compete / Exclusivity": "Limits who a side may work with or compete against.",
    "IP Ownership Assignment": "Decides who owns the work or ideas created under the contract.",
    "Liquidated Damages": "Sets an amount in advance that is owed if a side breaks the contract.",
    "Audit Rights": "One side may inspect the other side's records.",
    "Governing Law": "Says which state's or country's law applies.",
};
// Test F1 of about 0.50 or lower, see the score table on the page.
const WEAK = new Set(["Uncapped Liability", "Non-Compete / Exclusivity"]);

const $ = (id) => document.getElementById(id);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function element(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

let modelPromise;
let samplePromise;
const getModel = () => (modelPromise ??= loadModel().catch((error) => { modelPromise = undefined; throw error; }));
const getSample = () => (samplePromise ??= fetch("sample-contract.json").then((response) => {
    if (!response.ok) throw new Error(`sample-contract.json: HTTP ${response.status}`);
    return response.json();
}).catch((error) => { samplePromise = undefined; throw error; }));
const sampleText = (sample) => sample.segments.map((segment) => segment.text).join("\n\n");

function marked(text, words) {
    const parts = [];
    let at = 0;
    for (const [from, to] of words) {
        parts.push(text.slice(at, from), element("mark", { textContent: text.slice(from, to) }));
        at = to;
    }
    return element("p", { className: "text" }, ...parts, text.slice(at));
}

function resultItem({ type, words, text, falseAlarm }) {
    const item = element("li", {}, element("h3", { textContent: type }), element("p", { className: "meaning", textContent: MEANING[type] }));
    if (falseAlarm) item.append(element("p", { className: "warn false", textContent: "False alarm: the people who labelled this contract did not mark this clause here." }));
    else if (WEAK.has(type)) item.append(element("p", { className: "warn", textContent: "Read this one carefully: the model is often wrong on this type." }));
    item.append(marked(text, words));
    return item;
}

function show(results, type) {
    document.querySelectorAll("#filters button").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.type === type)));
    $("segments").replaceChildren(...results.filter((r) => !type || r.type === type).map(resultItem));
}

function render(model, segments, labels) {
    const results = segments.flatMap(({ text, findings }, i) => findings.map((finding) => ({
        ...finding, text, falseAlarm: Boolean(labels) && !labels[i].includes(finding.type),
    })));
    const missing = model.classes.filter((type) => !results.some((r) => r.type === type));

    $("summary").className = "summary";
    $("summary").textContent = results.length
        ? `${plural(results.length, "result")} in ${plural(segments.length, "part")} of the text. Highlighted words raised the score the most.`
        : "No clause found in this text. The model only reads English contracts.";
    if (labels) {
        const total = labels.flat().length;
        const hits = results.filter((r) => !r.falseAlarm).length;
        $("check").textContent = `Compared with the labels made by people: ${hits} of ${total} found, ${plural(results.length - hits, "false alarm")}. This contract is easier than most, see the scores below.`;
    } else {
        $("check").textContent = results.length && missing.length ? `Nothing found for: ${missing.join(", ")}. The model can miss clauses, so this does not prove they are absent.` : "";
    }

    const types = model.classes.filter((type) => !missing.includes(type));
    const filter = (label, type) => {
        const button = element("button", { type: "button", textContent: label });
        button.dataset.type = type;
        button.addEventListener("click", () => show(results, type));
        return button;
    };
    $("filters").replaceChildren(...(types.length > 1
        ? [filter(`All (${results.length})`, ""), ...types.map((type) => filter(`${type} (${results.filter((r) => r.type === type).length})`, type))]
        : []));
    show(results, "");
}

function message(text, isError = false) {
    $("summary").className = isError ? "summary error" : "summary";
    $("summary").textContent = text;
    $("check").textContent = "";
    $("filters").replaceChildren();
    $("segments").replaceChildren();
}

let latest = 0;
async function run() {
    const turn = ++latest;
    const text = $("contract").value;
    if (!splitContract(text).length) return message("Paste at least one full sentence (40 characters or more).", true);
    message("Reading the contract...");
    try {
        const model = await getModel();
        const sample = await samplePromise?.catch(() => null);
        if (turn !== latest) return;
        const labels = sample && text === sampleText(sample) ? sample.segments.map((s) => s.labels.map((i) => sample.types[i])) : null;
        render(model, analyze(model, text), labels);
    } catch {
        if (turn === latest) message("The model could not be loaded. Check your connection, then press Find clauses again.", true);
    }
}

function setSwap() {
    $("swap").textContent = $("contract").value ? "Clear and paste my own" : "Load the sample contract";
}

async function loadSample() {
    const turn = ++latest;
    try {
        const sample = await getSample();
        // Keep what the visitor typed while the sample was loading.
        if (turn !== latest || $("contract").value) return;
        $("contract").value = sampleText(sample);
        setSwap();
        await run();
    } catch {
        if (turn === latest) message("The sample could not be loaded. You can still paste your own text.", true);
    }
}

$("form").addEventListener("submit", async (event) => {
    event.preventDefault();
    await run();
    // On a phone the results sit below the form, outside the screen.
    if ($("results").getBoundingClientRect().top > innerHeight * 0.6) $("results").scrollIntoView();
});
$("contract").addEventListener("input", setSwap);
$("swap").addEventListener("click", () => {
    if (!$("contract").value) return loadSample();
    latest += 1;
    $("contract").value = "";
    setSwap();
    message("Paste a contract, then press Find clauses.");
    $("contract").focus();
});

if ($("contract").value) { setSwap(); run(); } else loadSample();
