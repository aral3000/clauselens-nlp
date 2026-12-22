"""Shared label taxonomy and CUAD question mapping for ClauseLens NLP."""

from __future__ import annotations

TARGET_CLASSES: list[str] = [
    "Uncapped Liability",
    "Auto-Renewal / Renewal Term",
    "Termination for Convenience",
    "Non-Compete / Exclusivity",
    "IP Ownership Assignment",
    "Liquidated Damages",
    "Audit Rights",
    "Governing Law / Indemnification",
]

LABEL2ID: dict[str, int] = {name: idx for idx, name in enumerate(TARGET_CLASSES)}
ID2LABEL: dict[int, str] = {idx: name for idx, name in enumerate(TARGET_CLASSES)}

# Maps CUAD QA category substrings (quoted inside each question string) to our 8 high-risk classes.
# Checked case-insensitively against the quoted category name extracted from CUAD's `question` field.
CUAD_CATEGORY_TO_CLASS: dict[str, str] = {
    "uncapped liability": "Uncapped Liability",
    "renewal term": "Auto-Renewal / Renewal Term",
    "notice period to terminate renewal": "Auto-Renewal / Renewal Term",
    "termination for convenience": "Termination for Convenience",
    "non-compete": "Non-Compete / Exclusivity",
    "exclusivity": "Non-Compete / Exclusivity",
    "exclusive dealing": "Non-Compete / Exclusivity",
    "ip ownership assignment": "IP Ownership Assignment",
    "ownership of ip": "IP Ownership Assignment",
    "liquidated damages": "Liquidated Damages",
    "audit rights": "Audit Rights",
    "governing law": "Governing Law / Indemnification",
    "indemnification": "Governing Law / Indemnification",
}

RISK_WEIGHTS: dict[str, int] = {
    "Uncapped Liability": 28,
    "Auto-Renewal / Renewal Term": 16,
    "Termination for Convenience": 14,
    "Non-Compete / Exclusivity": 20,
    "IP Ownership Assignment": 22,
    "Liquidated Damages": 18,
    "Audit Rights": 10,
    "Governing Law / Indemnification": 15,
}
