#!/usr/bin/env python3
"""
run_pipeline.py — End-to-end structured-reasoning fine-tuning pipeline.

Usage:
    python run_pipeline.py                  # full pipeline
    python run_pipeline.py --demo           # quick inference demo
    python run_pipeline.py --data-only      # data profiling only
"""

import argparse
import os
import sys

# Ensure project root is on the path so `src.*` imports work.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    DEFAULT_CONFIG,
    detect_device,
    generate_run_id,
    get_logger,
    save_json,
    save_run_metadata,
    set_seed,
)
from src.data_pipeline import run_data_pipeline
from src.formatter import format_training_example
from src.trainer import run_training
from src.evaluator import evaluate, run_demo

logger = get_logger("pipeline")


# ───────────────────────────────────────────────────────────────────
# Pipeline config (override DEFAULT_CONFIG as needed)
# ───────────────────────────────────────────────────────────────────
CONFIG = {
    **DEFAULT_CONFIG,
    "run_id": generate_run_id(),
    "device": detect_device(),
    "train_data_path": "data/train_1.jsonl",
    "test_data_path": "data/test_1.jsonl",
}


def main(args):
    set_seed(CONFIG["seed"])
    output_dir = CONFIG["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    logger.info("━━━  ThinkCheck-Tutor Pipeline  ━━━")
    logger.info("Run ID : %s", CONFIG["run_id"])
    logger.info("Device : %s", CONFIG["device"])

    # ── Step 1: Data Pipeline ──────────────────────────────────────
    logger.info("[1/4] Data Pipeline")
    datasets = run_data_pipeline(
        train_path=CONFIG["train_data_path"],
        test_path=CONFIG.get("test_data_path"),
        output_dir=output_dir,
    )
    train_data = datasets["train"]
    test_data = datasets.get("test", train_data[:20])  # fallback slice

    CONFIG["dataset_size"] = len(train_data)

    if args.data_only:
        logger.info("--data-only flag set. Stopping after data profiling.")
        save_run_metadata(CONFIG, output_dir)
        return

    # ── Step 2: Training ───────────────────────────────────────────
    logger.info("[2/4] Training")
    result = run_training(train_data=train_data, config=CONFIG)
    model = result["model"]
    tokenizer = result["tokenizer"]

    # ── Step 3: Evaluation ─────────────────────────────────────────
    logger.info("[3/4] Evaluation")
    evaluate(model, tokenizer, test_data, output_dir=output_dir)

    # ── Step 4: Metadata ───────────────────────────────────────────
    logger.info("[4/4] Saving run metadata")
    save_run_metadata(CONFIG, output_dir)

    logger.info("━━━  Pipeline complete. Artifacts → %s/  ━━━", output_dir)

    # ── Optional demo ──────────────────────────────────────────────
    if args.demo:
        _run_demo_prompts(model, tokenizer)


def _run_demo_prompts(model, tokenizer):
    """Fire a few demo prompts for quick recruiter-friendly output."""
    prompts = [
        "Solve: If 3x + 7 = 22, what is x?",
        "Write a Python function to check if a number is prime.",
        "Grade this student answer — Q: What is photosynthesis? A: Plants make food from sunlight.",
    ]
    for p in prompts:
        run_demo(model, tokenizer, p)


def demo_only():
    """Standalone demo: loads checkpoint and runs inference."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    ckpt = os.path.join(CONFIG["output_dir"], "checkpoints", "final")
    if not os.path.exists(ckpt):
        logger.error("No checkpoint found at %s — run the full pipeline first.", ckpt)
        sys.exit(1)

    logger.info("Loading checkpoint from %s", ckpt)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.float32)
    model.eval()

    _run_demo_prompts(model, tokenizer)


# ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ThinkCheck-Tutor Pipeline")
    parser.add_argument("--demo", action="store_true", help="Run demo prompts after training")
    parser.add_argument("--data-only", action="store_true", help="Only run data profiling")
    parser.add_argument("--demo-only", action="store_true", help="Load saved model and run demo")
    args = parser.parse_args()

    if args.demo_only:
        demo_only()
    else:
        main(args)
