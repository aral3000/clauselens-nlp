import { analyze, loadModel, splitContract } from "./clauselens.js";
import { readPdf } from "./pdf.js";

const MEANING = {
    "Auto-Renewal / Renewal Term": "The contract can be extended, sometimes automatically.",
    "Termination for Convenience": "A side can end the contract without giving a reason.",
    "Non-Compete / Exclusivity": "Limits who a side may work with or compete against.",
    "IP Ownership Assignment": "Decides who owns the work or ideas created under the contract.",
    "Liquidated Damages": "Sets an amount in advance that is owed if a side breaks the contract.",
    "Audit Rights": "One side may inspect the other side's records.",
    "Governing Law": "Says which state's or country's law applies.",
};
// Test F1 of about 0.50, see the score table on the page.
const WEAK = new Set(["Non-Compete / Exclusivity"]);
// From ml/eval_reports/web_model_report.json, over the test contracts that contain a clause.
const MEDIAN_F1 = 0.80;
const MAX_PDF_MB = 25;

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

/** Selects a segment in the text box and scrolls the box to it. */
function showInContract({ from, to }) {
    const box = $("contract");
    // The height of the text before the segment, measured in an invisible copy of the box.
    const copy = box.cloneNode();
    copy.removeAttribute("id");
    copy.style.cssText = `position: absolute; visibility: hidden; height: 0; width: ${box.offsetWidth}px`;
    copy.value = box.value.slice(0, from);
    box.after(copy);
    const top = copy.scrollHeight;
    copy.remove();
    box.focus({ preventScroll: true });
    box.setSelectionRange(from, to);
    box.scrollTop = Math.max(0, top - 80);
    box.scrollIntoView({ block: "center" });
}

function resultItem({ type, words, text, falseAlarm, part, parts, from, to }) {
    const jump = element("button", { type: "button", textContent: "Show in contract" });
    jump.setAttribute("aria-label", `Show part ${part} in the contract, ${type}`);
    jump.addEventListener("click", () => showInContract({ from, to }));
    const where = element("p", { className: "where" }, element("span", { textContent: `Part ${part} of ${parts}` }), jump);
    const item = element("li", {}, where, element("h3", { textContent: type }), element("p", { className: "meaning", textContent: MEANING[type] }));
    if (falseAlarm) item.append(element("p", { className: "warn false", textContent: "False alarm: the people who labelled this contract did not mark this clause here." }));
    else if (WEAK.has(type)) item.append(element("p", { className: "warn", textContent: "Read this one carefully: the model is often wrong on this type." }));
    item.append(marked(text, words));
    return item;
}

function show(results, type) {
    document.querySelectorAll("#filters button").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.type === type)));
    $("segments").replaceChildren(...results.filter((r) => !type || r.type === type).map(resultItem));
}

function render(model, { segments, skipped }, labels, note) {
    $("results").classList.remove("stale");
    const results = segments.flatMap(({ text, from, to, findings }, i) => findings.map((finding) => ({
        ...finding, text, from, to, part: i + 1, parts: segments.length, falseAlarm: Boolean(labels) && !labels[i].includes(finding.type),
    })));
    const missing = model.classes.filter((type) => !results.some((r) => r.type === type));

    $("summary").className = "summary";
    $("summary").textContent = results.length
        ? `${plural(results.length, "result")} in ${plural(segments.length, "part")} of the text. Highlighted words raised the score the most.`
        : `None of the ${model.classes.length} clause types was found. The model can miss clauses, and it only reads English.`;
    if (labels) {
        const total = labels.flat().length;
        const hits = results.filter((r) => !r.falseAlarm).length;
        $("check").textContent = `Compared with the labels made by people: ${hits} of ${total} found, ${plural(results.length - hits, "false alarm")}. This contract is easier than most: its F1 score is ${(2 * hits / (results.length + total)).toFixed(2)}, against ${MEDIAN_F1.toFixed(2)} for the middle test contract.`;
    } else {
        $("check").textContent = [
            note,
            results.length && missing.length ? `Nothing found for: ${missing.join(", ")}. The model can miss clauses, so this does not prove they are absent.` : "",
            skipped ? `${plural(skipped, "piece")} under 40 characters, such as headings or very short clauses, ${skipped === 1 ? "was" : "were"} skipped.` : "",
        ].filter(Boolean).join(" ");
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
    $("results").classList.remove("stale");
    $("summary").className = isError ? "summary error" : "summary";
    $("summary").textContent = text;
    $("check").textContent = "";
    $("filters").replaceChildren();
    $("segments").replaceChildren();
}

let latest = 0;
async function run(note = "") {
    const turn = ++latest;
    const text = $("contract").value;
    if (!splitContract(text).segments.length) return message("Upload a PDF, or paste a clause or a contract first.", true);
    message("Reading the contract...");
    try {
        const model = await getModel();
        const sample = await samplePromise?.catch(() => null);
        if (turn !== latest) return;
        const labels = sample && text === sampleText(sample) ? sample.segments.map((s) => s.labels.map((i) => sample.types[i]).filter((type) => model.classes.includes(type))) : null;
        render(model, analyze(model, text), labels, note);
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

/** On a phone the results sit below the form, outside the screen. */
function showResults() {
    if ($("results").getBoundingClientRect().top > innerHeight * 0.6) $("results").scrollIntoView();
}

const PDF_ERRORS = {
    PasswordException: "This PDF is locked with a password. Save a copy without the password, or paste the text.",
    InvalidPDFException: "This file could not be read as a PDF. It may be damaged. You can paste the text instead.",
};

async function openPdf(file) {
    const turn = ++latest;
    // Whatever happens next, the box should not keep the text of another contract.
    $("contract").value = "";
    setSwap();
    const fail = (text) => { message(text, true); showResults(); };
    if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") return fail("Only PDF files can be opened. Save a Word file as PDF first, or paste the text.");
    if (file.size > MAX_PDF_MB * 1e6) return fail(`This PDF is larger than ${MAX_PDF_MB} MB. Paste the text instead.`);
    message(`Reading ${file.name}...`);
    try {
        const { text, pages, emptyPages } = await readPdf(new Uint8Array(await file.arrayBuffer()));
        if (turn !== latest) return;
        if (!splitContract(text).segments.length) return fail("No text was found in this PDF. It is probably a scan, and this demo cannot read pictures of text.");
        $("contract").value = text;
        $("contract").scrollTop = 0;
        setSwap();
        await run([
            `Read ${plural(pages, "page")} from ${file.name}.`,
            emptyPages ? `${plural(emptyPages, "page")} had no text, probably ${emptyPages === 1 ? "a scan" : "scans"}, so clauses there are missed.` : "",
        ].filter(Boolean).join(" "));
        showResults();
    } catch (error) {
        if (turn === latest) fail(PDF_ERRORS[error.name] ?? "The PDF could not be opened. Check your connection and try again, or paste the text.");
    }
}

$("form").addEventListener("submit", async (event) => {
    event.preventDefault();
    await run();
    showResults();
});
$("upload").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => {
    const [file] = $("file").files;
    if (file) openPdf(file);
    // Lets the same file be chosen again.
    $("file").value = "";
});
// A file dropped anywhere on the page would otherwise replace the page.
const hasFile = (event) => event.dataTransfer?.types.includes("Files");
addEventListener("dragover", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    $("form").classList.add("dragging");
});
addEventListener("dragleave", (event) => { if (!event.relatedTarget) $("form").classList.remove("dragging"); });
addEventListener("drop", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    $("form").classList.remove("dragging");
    if (event.dataTransfer.files[0]) openPdf(event.dataTransfer.files[0]);
});
$("contract").addEventListener("input", () => {
    setSwap();
    latest += 1;
    if ($("results").classList.contains("stale")) return;
    $("results").classList.add("stale");
    $("summary").className = "summary";
    $("summary").textContent = "The text has changed. Press Find clauses to read it again.";
    $("check").textContent = "";
});
$("swap").addEventListener("click", () => {
    if (!$("contract").value) return loadSample();
    latest += 1;
    $("contract").value = "";
    setSwap();
    message("Paste a contract, then press Find clauses.");
    $("contract").focus();
});

if ($("contract").value) { setSwap(); run(); } else loadSample();
