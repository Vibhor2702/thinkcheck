"""
data_pipeline.py — Load, validate, and profile JSONL training data.
"""

import json
import os
import re
from typing import Dict, List, Optional

from src.utils import get_logger, save_json

logger = get_logger("data_pipeline")

REQUIRED_FIELDS = {"prompt", "thinking", "answer"}

_THINKING_RE = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> List[dict]:
    """Read a JSONL file and return a list of dicts."""
    if not os.path.exists(path):
        logger.error("File not found: %s", path)
        raise FileNotFoundError(path)

    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSON at line %d", i + 1)
    logger.info("Loaded %d records from %s", len(records), path)
    return records


# ---------------------------------------------------------------------------
# Schema normalisation  (instruction/input/output → prompt/thinking/answer)
# ---------------------------------------------------------------------------

def _normalize_sample(sample: dict) -> dict:
    """Auto-detect and convert alternative JSONL schemas to canonical form.

    Supported input schemas:
      1. {prompt, thinking, answer}        → already canonical, returned as-is.
      2. {instruction, input, output}      → output contains <thinking>/<answer>
         XML blocks; these are extracted and mapped to the canonical fields.
    """
    # Already canonical?
    if all(sample.get(f) for f in REQUIRED_FIELDS):
        return sample

    # instruction / output schema
    instruction = sample.get("instruction", "").strip()
    extra_input = sample.get("input", "").strip()
    output = sample.get("output", "")

    if not instruction or not output:
        return sample  # let validation drop it

    prompt = f"{instruction}\n{extra_input}".strip() if extra_input else instruction

    thinking_m = _THINKING_RE.search(output)
    answer_m = _ANSWER_RE.search(output)

    return {
        "prompt": prompt,
        "thinking": thinking_m.group(1).strip() if thinking_m else "",
        "answer": answer_m.group(1).strip() if answer_m else "",
    }


def normalize_dataset(data: List[dict]) -> List[dict]:
    """Normalise every sample to the canonical {prompt, thinking, answer} schema."""
    normalised = [_normalize_sample(s) for s in data]
    # Detect if conversion happened
    if data and "instruction" in data[0] and "prompt" not in data[0]:
        logger.info("Auto-converted instruction/output schema → prompt/thinking/answer")
    return normalised


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_sample(sample: dict) -> bool:
    """Return True if all required fields are present and non-empty."""
    return all(sample.get(f) for f in REQUIRED_FIELDS)


def validate_dataset(data: List[dict]) -> List[dict]:
    """Drop invalid samples and log statistics."""
    valid = [s for s in data if validate_sample(s)]
    dropped = len(data) - len(valid)
    if dropped:
        logger.warning("Dropped %d invalid samples (missing fields)", dropped)
    logger.info("Valid samples: %d / %d", len(valid), len(data))
    return valid


# ---------------------------------------------------------------------------
# Profiling / statistics
# ---------------------------------------------------------------------------

def compute_stats(data: List[dict]) -> dict:
    """Compute dataset-level statistics."""
    if not data:
        return {"sample_count": 0}

    text_lengths = []
    token_estimates = []

    for s in data:
        full_text = f"{s['prompt']} {s['thinking']} {s['answer']}"
        text_lengths.append(len(full_text))
        # rough token estimate: ~4 chars per token for English
        token_estimates.append(len(full_text) // 4)

    stats = {
        "sample_count": len(data),
        "avg_text_length_chars": round(sum(text_lengths) / len(text_lengths), 1),
        "max_text_length_chars": max(text_lengths),
        "min_text_length_chars": min(text_lengths),
        "avg_token_estimate": round(sum(token_estimates) / len(token_estimates)),
        "max_token_estimate": max(token_estimates),
        "fields_present": list(REQUIRED_FIELDS),
    }
    return stats


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_data_pipeline(
    train_path: str,
    test_path: Optional[str] = None,
    output_dir: str = "outputs",
) -> Dict[str, List[dict]]:
    """
    Full data pipeline: load → validate → profile → save stats.

    Returns dict with 'train' (and optionally 'test') validated lists.
    """
    logger.info("=== Data Pipeline ===")

    # --- Train ---
    train_raw = load_jsonl(train_path)
    train_norm = normalize_dataset(train_raw)
    train_valid = validate_dataset(train_norm)
    train_stats = compute_stats(train_valid)

    result: Dict[str, List[dict]] = {"train": train_valid}
    combined_stats = {"train": train_stats}

    # --- Test (optional) ---
    if test_path and os.path.exists(test_path):
        test_raw = load_jsonl(test_path)
        test_norm = normalize_dataset(test_raw)
        test_valid = validate_dataset(test_norm)
        test_stats = compute_stats(test_valid)
        result["test"] = test_valid
        combined_stats["test"] = test_stats

    # --- Save & print ---
    save_json(combined_stats, os.path.join(output_dir, "data_stats.json"))
    logger.info("Dataset statistics saved → %s/data_stats.json", output_dir)

    _print_stats(combined_stats)
    return result


def _print_stats(stats: dict) -> None:
    """Pretty-print dataset stats."""
    for split, s in stats.items():
        logger.info(
            "[%s]  samples=%d  avg_len=%s chars  max_tokens≈%s",
            split,
            s["sample_count"],
            s.get("avg_text_length_chars", "?"),
            s.get("max_token_estimate", "?"),
        )
