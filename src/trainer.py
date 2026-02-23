"""
trainer.py — Minimal training pipeline for Gemma structured-reasoning fine-tuning.
"""

import os
import time
from typing import Dict, List, Optional

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.formatter import format_training_example
from src.utils import (
    detect_device,
    get_logger,
    get_torch_device,
    save_json,
    set_seed,
)

logger = get_logger("trainer")


# ---------------------------------------------------------------------------
# Tokenization helpers
# ---------------------------------------------------------------------------

def _build_hf_dataset(samples: List[dict]) -> Dataset:
    """Format raw samples and wrap in a HuggingFace Dataset."""
    texts = [format_training_example(s) for s in samples]
    return Dataset.from_dict({"text": texts})


def _tokenize(dataset: Dataset, tokenizer, max_length: int) -> Dataset:
    """Tokenize a text dataset for causal LM training."""

    def tok_fn(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors=None,
        )

    tokenized = dataset.map(tok_fn, batched=True, remove_columns=["text"])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return tokenized


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def run_training(
    train_data: List[dict],
    config: dict,
    model=None,
    tokenizer=None,
) -> Dict:
    """
    Execute the training loop.

    Parameters
    ----------
    train_data : validated training samples (list of dicts).
    config     : pipeline config dict (see utils.DEFAULT_CONFIG).
    model      : optional pre-loaded model (useful for notebook reuse).
    tokenizer  : optional pre-loaded tokenizer.

    Returns
    -------
    dict with training_log entries and metadata.
    """
    set_seed(config.get("seed", 42))
    device_name = detect_device()
    device = get_torch_device()
    output_dir = config.get("output_dir", "outputs")
    model_name = config.get("model_name", "google/gemma-2b-it")

    logger.info("=== Training Pipeline ===")
    logger.info("Device: %s | Model: %s", device_name, model_name)

    # ---- Load model & tokenizer (if not supplied) ----
    if tokenizer is None:
        logger.info("Loading tokenizer: %s", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    if model is None:
        logger.info("Loading model: %s", model_name)
        dtype = torch.bfloat16 if device_name in ("tpu", "cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            use_cache=False,
        )

    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Parameters: %s", f"{total_params:,}")

    # ---- Prepare data ----
    logger.info("Formatting & tokenizing %d samples…", len(train_data))
    ds = _build_hf_dataset(train_data)
    tok_ds = _tokenize(ds, tokenizer, config.get("max_length", 1024))

    # ---- HuggingFace Trainer ----
    epochs = config.get("epochs", 1)
    batch_size = config.get("batch_size", 4)
    grad_accum = config.get("gradient_accumulation_steps", 2)
    lr = config.get("learning_rate", 2e-5)

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        weight_decay=config.get("weight_decay", 0.01),
        warmup_ratio=config.get("warmup_ratio", 0.1),
        lr_scheduler_type="cosine",
        logging_steps=max(1, len(tok_ds) // (batch_size * 10)),
        save_strategy="epoch",
        save_total_limit=1,
        bf16=(device_name in ("tpu", "cuda")),
        dataloader_drop_last=True,
        report_to="none",
        push_to_hub=False,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_ds,
        data_collator=data_collator,
    )

    # ---- Train ----
    logger.info(
        "Starting training — epochs=%d  batch=%d  grad_accum=%d  lr=%s",
        epochs, batch_size, grad_accum, lr,
    )
    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0

    # ---- Build training log ----
    log_history = [
        {k: v for k, v in entry.items()}
        for entry in trainer.state.log_history
    ]

    training_log = {
        "device": device_name,
        "dtype": str(model.dtype),
        "batch_size": batch_size,
        "effective_batch_size": batch_size * grad_accum,
        "epochs": epochs,
        "learning_rate": lr,
        "total_steps": trainer.state.global_step,
        "training_time_sec": round(elapsed, 2),
        "final_loss": train_result.training_loss,
        "log_history": log_history,
    }

    save_json(training_log, os.path.join(output_dir, "training_log.json"))
    logger.info(
        "Training complete — loss=%.4f  time=%.1fs", train_result.training_loss, elapsed
    )

    # ---- Save model checkpoint ----
    ckpt_dir = os.path.join(output_dir, "checkpoints", "final")
    trainer.save_model(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    logger.info("Checkpoint saved → %s", ckpt_dir)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "training_log": training_log,
    }
