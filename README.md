# ClauseLens NLP

An experiment that finds 8 types of risky clauses in contracts, trained on the public [CUAD](https://www.atticusprojectai.org/cuad) dataset. It combines a fine-tuned DeBERTa-v3 model with a TF-IDF model, then compresses DeBERTa to INT8 so it runs faster on a CPU.

**Status:** the model came close to its accuracy target but missed two of its three goals, so the application planned around it has not been built. The working code is in `ml/`. The `backend/`, `frontend/` and `deploy/` folders are empty placeholders.

> **Disclaimer:** This is a learning project, not legal advice.

## Results

Measured on 2,060 text segments from 76 contracts that were kept out of training and tuning. Contracts were split 353 / 75 / 76 into train, validation and test.

| Goal | Result | Met? |
| :--- | :--- | :--- |
| Macro F1 of at least 0.80 | 0.789 (95% interval 0.736 to 0.840) | No |
| INT8 loses at most 1.5 points of F1 | 0.8 points (0.789 to 0.781) | Yes |
| INT8 lowers p95 latency by at least 40% | About 30% in repeated measurements | No |

### Accuracy

| Model | Macro F1, sampled segments | Macro F1, all segments |
| :--- | ---: | ---: |
| TF-IDF only | 0.768 | 0.645 |
| DeBERTa-v3-base only | 0.759 | 0.681 |
| **Both combined (60% DeBERTa, 40% TF-IDF)** | **0.789** | **0.699** |

The sampled test set keeps 4 segments without a target clause for every segment that has one. A real contract contains far more of them, so the "all segments" column (10,141 segments from 77 contracts) is closer to real use.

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

### Size and speed

INT8 reduced the DeBERTa model from 738 MB to 329 MB. Time per text segment on a 4-core Kaggle CPU, using the median of 3 passes over the same segments:

| Version | Mean | p95 |
| :--- | ---: | ---: |
| PyTorch | 211 ms | 357 ms |
| ONNX Runtime | 126 ms | 279 ms |
| ONNX Runtime INT8 | 110 ms | 253 ms |

That is a 29% lower p95. A second set of 3 passes on another machine gave 33%. Single passes were too noisy to trust: the first one, saved in `benchmark_summary.json`, showed almost no difference.

### Other attempts

- **Smaller model:** `deberta-v3-xsmall`, trained on the averaged predictions of two large models and the original labels. Its INT8 version is 109 MB and takes 47 ms per segment on average, with a Macro F1 of 0.774.
- **Large model trained the same way:** scored lower than the combined model on validation, so it was not used.

The scripts for these two attempts are not in this repository.

## How it works

1. `prepare_cuad.py` splits contracts into segments and maps CUAD categories to 8 clause types. No contract appears in more than one split.
2. `train_deberta.py` fine-tunes DeBERTa-v3-base. `tfidf_model.py` trains the simpler model.
3. `blend.py` picks the model, the blend weight and the decision thresholds on validation data, then scores the test set.
4. `export_onnx_int8.py` converts the model to ONNX INT8 and checks its outputs against the original.
5. `benchmark.py` compares F1, latency, size and memory.

The recorded results are in `ml/eval_reports/`.

## Limitations

- Some clause types have few test examples, so the intervals are wide.
- The same test set was used to report several experiments, so the scores may be slightly optimistic.
- Near-identical clauses shared between different contracts were not checked.
- CUAD contains English commercial contracts. Other languages and contract types were not tested.

## Run it

Python 3.11 or newer is recommended.

```bash
pip install -r ml/requirements.txt
python -m unittest discover -s ml/tests
```

The TF-IDF model trains on a CPU:

```bash
python ml/prepare_cuad.py --out-dir ml/data/processed --max-neg-ratio 8
python ml/prepare_cuad.py --out-dir ml/data/processed_all --max-neg-ratio 0
python ml/tfidf_model.py
```

The full run, including DeBERTa, uses a Kaggle T4 GPU: `ml/kaggle_phase1.py`.

## Data

CUAD v1 by The Atticus Project, licensed under CC BY 4.0. The data and model weights are not stored in this repository.
