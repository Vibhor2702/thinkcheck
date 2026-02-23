# ThinkCheck-Tutor — Structured Reasoning with Gemma 2B-IT

Fine-tuning **Gemma 2B-IT** to produce explicit, structured reasoning using XML-formatted `<thinking>` / `<answer>` blocks.

> **Origin:** This project started as a Kaggle TPU fine-tuning experiment and was refactored into a reproducible ML engineering pipeline focused on structured reasoning generation.

---

## Objective

Train a small language model to **show its work** — every response contains:

```xml
<thinking>
step-by-step reasoning …
</thinking>
<answer>
final answer …
</answer>
```

This makes model outputs auditable, gradeable, and suitable for downstream tutoring applications.

---

## Project Structure

```
thinkcheck-tutor/
├── notebook/
│   └── thinkcheck_pipeline.ipynb   # Interactive walkthrough
├── src/
│   ├── data_pipeline.py            # Load, validate, profile JSONL data
│   ├── formatter.py                # XML chat-template formatting & validation
│   ├── trainer.py                  # HuggingFace Trainer wrapper with device auto-detect
│   ├── evaluator.py                # Prediction generation, XML-validity metrics
│   └── utils.py                    # Logging, seed control, config, metadata
├── outputs/                        # Auto-generated artifacts per run
│   ├── data_stats.json
│   ├── training_log.json
│   ├── metrics.json
│   ├── sample_predictions.json
│   └── run_metadata.json
├── run_pipeline.py                 # CLI entry point
└── README.md
```

---

## Pipeline Steps

```
dataset (JSONL)  →  validation & profiling  →  XML formatting  →  tokenization  →  training  →  evaluation
```

| Step | Module | Output |
|------|--------|--------|
| Data ingestion | `data_pipeline.py` | `data_stats.json` |
| Formatting | `formatter.py` | Gemma chat-template strings |
| Training | `trainer.py` | `training_log.json`, model checkpoint |
| Evaluation | `evaluator.py` | `metrics.json`, `sample_predictions.json` |
| Metadata | `utils.py` | `run_metadata.json` |

---

## Quick Start

### Full pipeline

```bash
cd thinkcheck-tutor
python run_pipeline.py
```

### Data profiling only

```bash
python run_pipeline.py --data-only
```

### Inference demo (after training)

```bash
python run_pipeline.py --demo-only
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Full fine-tuning (no LoRA) | Maximises TPU throughput; avoids adapter overhead on small 2B model |
| XML output format | Deterministic structure for automated grading and downstream parsing |
| HuggingFace Trainer | Battle-tested loop; handles gradient accumulation, mixed precision, checkpointing |
| Device auto-detection | Seamlessly runs on TPU (Kaggle), CUDA, or CPU without code changes |
| Single-epoch sessions | Multi-session Kaggle workflow — checkpoint, upload, resume |

---

## Configuration

All hyperparameters live in a single `CONFIG` dict at the top of `run_pipeline.py` (and `src/utils.py:DEFAULT_CONFIG`):

```python
{
    "model_name": "google/gemma-2b-it",
    "max_length": 1024,
    "batch_size": 4,
    "learning_rate": 2e-5,
    "epochs": 1,
    "seed": 42,
    ...
}
```

Override values directly or extend with CLI flags as needed.

---

## Evaluation Metrics

After training, the evaluator generates predictions on a held-out sample and reports:

- **% XML-valid outputs** — both `<thinking>` and `<answer>` blocks present
- **% missing `<thinking>`** — model skipped the reasoning step
- **% missing `<answer>`** — model failed to produce a final answer

Results are saved to `outputs/metrics.json`.

---

## Requirements

- Python 3.9+
- PyTorch
- Transformers
- Datasets
- NumPy

```bash
pip install torch transformers datasets numpy
```

For TPU support (Kaggle): `torch_xla` is detected automatically.

---

## License

MIT
