# ClauseLens NLP

Contract Clause Comprehension & Risk-Aware Redline Generator built with a hybrid local-first NLP pipeline:
- **Local Comprehension (CPU):** Fine-tuned `microsoft/deberta-v3-small` quantized to **ONNX Runtime INT8** (8 high-risk CUAD classes).
- **Controlled Redline Generation:** PII-redacted clauses routed to Gemini API (structured JSON) with deterministic template fallback when rate-limited/offline.
- **Factuality Verification:** Local `cross-encoder/nli-deberta-v3-xsmall` (**ONNX Runtime INT8**) + deterministic numeric/temporal diff checker.
- **Stack:** FastAPI, PostgreSQL (Neon Free Tier), React + TypeScript + Vite + Tailwind CSS (Vercel Free Tier), Docker + GCP Cloud Run blueprint.

> **Disclaimer:** ClauseLens NLP is an automated triaging and drafting assistant, not formal legal advice.

## Architecture

```mermaid
flowchart LR
    UI["React + TS Workspace (Vercel)"] --> API["FastAPI Gateway"]
    API --> PII["PII Masker + Prompt Injection Guard"]
    PII --> ONNX["DeBERTa-v3-small (ONNX INT8, CPU)"]
    ONNX --> RISK["Deterministic Risk Scoring (0-100)"]
    RISK --> DB["PostgreSQL (Neon)"]
    UI -- "Generate Redline" --> GEN["Gemini Structured JSON / Template Fallback"]
    GEN --> VER["NLI Cross-Encoder (ONNX INT8) + Numeric Diff"]
    VER --> DB
```

## Status

- **Phase 1 (Data Pipeline, Fine-Tuning, ONNX INT8 & Benchmarks):** Scripts and Colab/Kaggle T4 runner ready (`ml/`). Awaiting T4 run and Hugging Face Hub upload. No estimated metrics are committed here; real numbers will populate from `ml/eval_reports/benchmark_summary.json`.
- **Phase 2–5:** Pending Phase 1 Gate (`Macro-F1 >= 0.80`, CPU INT8 latency drop `>= 40%`, F1 drop `<= 1.5 pp`).
