# ClauseLens NLP

**Try it: [clauselens-nlp.vercel.app](https://clauselens-nlp.vercel.app)**. Upload an English contract as a PDF, or paste its text, and see the clauses it finds. The demo runs in the browser, so the file and text are not sent anywhere.

An experiment that finds 8 types of contract clauses, trained on the public [CUAD](https://www.atticusprojectai.org/cuad) dataset. It combines a fine-tuned DeBERTa-v3 model with a TF-IDF model, then compresses DeBERTa to INT8 to make it smaller and faster on a CPU.

**Status:** the model came close to its accuracy target but missed two of its three goals, so the full application planned around it has not been built. The working code is in `ml/`. The demo in `site/` runs the light TF-IDF model only.

> **Disclaimer:** This is a learning project, not legal advice.

## Results

The 510 contracts were split 357 / 76 / 77 into train, validation and test, and no contract appears in more than one split. The goals were measured on a **sampled test set**: 2,060 text segments from 76 contracts, with 4 segments without a target clause for every segment that has one.

| Goal | Result | Met? |
| :--- | :--- | :--- |
| Macro F1 of at least 0.80 | 0.789 (95% interval 0.736 to 0.840) | No |
| INT8 loses at most 1.5 points of F1 | 0.8 or 1.4 points, depending on the CPU | Yes |
| INT8 lowers p95 latency by at least 40% | 0.3% to 33% in four measurements | No |

### Accuracy

A real contract has far more segments without a target clause than the sampled test set. The "all segments" column (10,141 segments from 77 contracts) is closer to real use.

| Model | Macro F1, sampled segments | Macro F1, all segments |
| :--- | ---: | ---: |
| TF-IDF only | 0.768 | 0.645 |
| DeBERTa-v3-base only | 0.759 | 0.681 |
| **Both combined (60% DeBERTa, 40% TF-IDF)** | **0.789** | **0.699** |

TF-IDF is a strong baseline here. On the sampled set the combined model scores 2.1 points higher, but the 95% interval of that gain (-1.2 to 5.1 points) includes zero. On all segments the gain is 5.4 points (1.9 to 9.1), which is clearer.

F1 of the combined model per clause type, on the sampled test set:

| Clause type | Test examples | F1 |
| :--- | ---: | ---: |
| Governing Law | 70 | 0.98 |
| Audit Rights | 80 | 0.86 |
| Auto-Renewal / Renewal Term | 37 | 0.82 |
| Non-Compete / Exclusivity | 98 | 0.80 |
| Liquidated Damages | 19 | 0.75 |
| IP Ownership Assignment | 46 | 0.73 |
| Termination for Convenience | 38 | 0.72 |
| Uncapped Liability | 28 | 0.65 |

"Auto-Renewal / Renewal Term" also covers ordinary renewal terms, not only automatic renewal.

### The model in the demo

The demo uses the TF-IDF model with 50,000 terms instead of 200,000. On whole validation contracts it scored the same within noise, and the download is about 1 MB.

**Uncapped Liability is left out of the demo.** The model missed plain sentences such as "The Contractor's liability under this Agreement is unlimited" and sometimes flagged liability caps instead. On all test segments its F1 for this type was only 0.36.

| Demo model | Macro F1, sampled segments | Macro F1, all segments |
| :--- | ---: | ---: |
| All 8 clause types | 0.752 | 0.651 |
| The 7 types in the demo | 0.779 | 0.692 |

The combined model scores 0.724 on the same 7 types over all segments. The goals above were set for 8 types, so the 7-type scores do not count towards them.

`site/clauselens.js` repeats the scikit-learn steps in JavaScript. On all 10,141 test segments its decisions were identical to the Python model; `tests/full-parity.mjs` repeats this check. Pasted text also gets a rule for line breaks inside a paragraph. Only 1 of the 77 test contracts has such a break, so there is no real test score for that part.

`site/pdf.js` reads PDFs with [PDF.js](https://mozilla.github.io/pdf.js/), which is only downloaded when someone opens a PDF. It joins wrapped lines into paragraphs and removes page numbers and repeated headers. As a small check, I turned 8 test contracts into PDFs with three layouts and compared the results with those from the plain text, which had 26 findings. With space between paragraphs, single or double spaced, all 26 were the same. Without that space, 23 were the same, 3 were missing and 1 was new. These PDFs were made from clean text, so real ones can do worse.

### Size and speed

INT8 reduced the DeBERTa model from 738 MB to 329 MB. Time per text segment for DeBERTa alone, on a 4-core Kaggle CPU (Intel Xeon 2.20 GHz). Each of 100 segments was timed 3 times and the median was used. Tokenization and TF-IDF are not included.

| Version | Mean | p95 |
| :--- | ---: | ---: |
| PyTorch | 387 ms | 665 ms |
| ONNX Runtime | 215 ms | 515 ms |
| ONNX Runtime INT8 | 193 ms | 449 ms |

In this run ONNX Runtime lowered p95 by 23%, and INT8 took a further 13% off that. **The speed gain is not stable.** All four measurements of p95. They were not timed in exactly the same way, so compare the reductions, not the milliseconds:

| Run | Also timed | PyTorch | ONNX Runtime INT8 | Reduction |
| :--- | :--- | ---: | ---: | ---: |
| 23 December 2026, one pass (`benchmark_summary_2026-12-23.json`) | TF-IDF | 380 ms | 379 ms | 0.3% |
| 23 December 2026, 3 passes (`latency_repeats.json`) | nothing | 581 ms | 388 ms | 33% |
| 24 December 2026, 3 passes (`latency_repeats.json`) | tokenization | 357 ms | 253 ms | 29% |
| 24 December 2026, 3 passes (`benchmark_summary.json`) | nothing | 665 ms | 449 ms | 32% |

In the first run INT8 was even slower than ONNX Runtime without INT8 (379 ms against 290 ms). Compared with ONNX Runtime alone, the smaller file is the only gain from INT8 that showed up every time.

INT8 also costs some accuracy, and the cost changes with the CPU:

| Run | Combined model | After INT8 | Drop |
| :--- | ---: | ---: | ---: |
| 23 December 2026, CPU model not recorded | 0.789 | 0.781 | 0.8 points |
| 24 December 2026, Intel Xeon 2.20 GHz | 0.789 | 0.775 | 1.4 points |

The TF-IDF model hides part of the loss. DeBERTa alone dropped by 3.1 points (0.759 to 0.728) in the second run.

### Other attempts

- **Smaller model:** `deberta-v3-xsmall`, trained on the averaged predictions of two large models and the original labels. On the same Xeon CPU, its INT8 version is 109 MB and takes 75 ms per segment on average, with a Macro F1 of 0.776 on the sampled test set.
- **Large model trained the same way:** scored lower than the combined model on validation, so it was not used.

The training scripts for these two attempts are not in this repository.

## How it works

1. `prepare_cuad.py` splits contracts into segments and maps CUAD categories to 8 clause types. No contract appears in more than one split.
2. `train_deberta.py` fine-tunes DeBERTa-v3-base. `tfidf_model.py` trains the simpler model.
3. `blend.py` picks the model, the blend weight and the decision thresholds on validation data, then scores the test set.
4. `export_onnx_int8.py` converts the model to ONNX INT8 and checks its outputs against the original.
5. `benchmark.py` compares F1, latency and size.
6. `export_web.py` trains the smaller TF-IDF model and writes the files the demo loads.

The recorded results are in `ml/eval_reports/`. The benchmark reports from 24 December also list the CPU and package versions.

## Limitations

- Some clause types have few test examples, so the intervals are wide.
- The same test set was used to report several experiments, so the scores may be slightly optimistic.
- The thresholds were chosen on a small validation set (76 contracts).
- The models look at wording more than meaning. The demo marks "shall not automatically renew" as a renewal clause and "no right to audit" as audit rights.
- The demo misses many clauses. On all test segments it found 25 of 46 for IP Ownership Assignment and 42 of 98 for Non-Compete / Exclusivity.
- The demo cannot read scanned PDFs, and PDFs with columns or tables may come out in the wrong order.
- There is no saved validation record for some settings: the TF-IDF regularisation (`C=20`), the 8 to 1 negative ratio, the INT8 recipe and the choice of 50,000 terms for the demo.
- Near-identical clauses shared between different contracts were not checked.
- CUAD contains English commercial contracts. Other languages and contract types were not tested.

## Run it

Python 3.11 or newer is recommended.

```bash
pip install -r ml/requirements.txt
python -m unittest discover -s ml/tests
node --test "tests/*.test.mjs"
```

The TF-IDF model trains on a CPU:

```bash
python ml/prepare_cuad.py --out-dir ml/data/processed --max-neg-ratio 8
python ml/prepare_cuad.py --out-dir ml/data/processed_all --max-neg-ratio 0
python ml/tfidf_model.py
python ml/export_web.py
node tests/full-parity.mjs
```

The full run, including DeBERTa, uses a Kaggle T4 GPU: `ml/kaggle_phase1.py`.

## Data

[CUAD v1](https://www.atticusprojectai.org/cuad) by The Atticus Project, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I changed it by splitting contracts into segments and grouping its categories into 8 clause types. The data and the DeBERTa weights are not stored in this repository. `site/` holds the small TF-IDF model and one sample contract, split into segments and with addresses and signatures removed. `site/vendor/pdfjs/` holds PDF.js 6.5.438 by Mozilla, unchanged, under the Apache License 2.0.
