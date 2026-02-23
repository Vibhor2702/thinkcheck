"""
evaluator.py — Generate predictions, compute XML-validity metrics, save artifacts.
"""

import os
from typing import Dict, List, Optional

import torch

from src.formatter import extract_xml_sections, format_inference_prompt, validate_xml_output
from src.utils import get_logger, save_json

logger = get_logger("evaluator")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def generate_prediction(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Run a single inference pass and return the raw model output string."""
    formatted = format_inference_prompt(prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=False)
    # Extract only the model turn
    model_text = full_text.split("<start_of_turn>model\n")[-1]
    model_text = model_text.replace("<end_of_turn>", "").strip()
    return model_text


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model,
    tokenizer,
    test_samples: List[dict],
    output_dir: str = "outputs",
    max_samples: int = 20,
) -> Dict:
    """
    Generate predictions on a sample of the test set & compute metrics.

    Saves:
        outputs/sample_predictions.json
        outputs/metrics.json

    Returns:
        dict of computed metrics.
    """
    logger.info("=== Evaluation ===")
    samples = test_samples[:max_samples]
    logger.info("Evaluating on %d samples", len(samples))

    predictions: List[dict] = []
    xml_valid_count = 0
    missing_thinking = 0
    missing_answer = 0

    for i, sample in enumerate(samples):
        prompt = sample["prompt"]
        pred_text = generate_prediction(model, tokenizer, prompt)
        validity = validate_xml_output(pred_text)
        sections = extract_xml_sections(pred_text)

        if validity["is_valid"]:
            xml_valid_count += 1
        if not validity["has_thinking"]:
            missing_thinking += 1
        if not validity["has_answer"]:
            missing_answer += 1

        predictions.append({
            "index": i,
            "prompt": prompt,
            "predicted_output": pred_text,
            "thinking_excerpt": (sections["thinking"] or "")[:200],
            "answer_excerpt": (sections["answer"] or "")[:200],
            "xml_valid": validity["is_valid"],
        })

        if (i + 1) % 5 == 0:
            logger.info("  … evaluated %d / %d", i + 1, len(samples))

    n = len(samples)
    metrics = {
        "total_samples": n,
        "xml_valid_pct": round(xml_valid_count / n * 100, 1) if n else 0,
        "missing_thinking_pct": round(missing_thinking / n * 100, 1) if n else 0,
        "missing_answer_pct": round(missing_answer / n * 100, 1) if n else 0,
    }

    # Persist artifacts
    save_json(predictions, os.path.join(output_dir, "sample_predictions.json"))
    save_json(metrics, os.path.join(output_dir, "metrics.json"))

    _print_metrics(metrics)
    return metrics


def _print_metrics(m: dict) -> None:
    """Nicely log evaluation metrics."""
    logger.info("─── Evaluation Metrics ───")
    logger.info("  XML-valid outputs:    %s%%", m["xml_valid_pct"])
    logger.info("  Missing <thinking>:   %s%%", m["missing_thinking_pct"])
    logger.info("  Missing <answer>:     %s%%", m["missing_answer_pct"])
    logger.info("──────────────────────────")


# ---------------------------------------------------------------------------
# Demo helper
# ---------------------------------------------------------------------------

def run_demo(model, tokenizer, prompt: str) -> None:
    """Quick single-prompt demo with pretty-printed output."""
    logger.info("=== Demo Inference ===")
    logger.info("Prompt: %s", prompt)

    pred = generate_prediction(model, tokenizer, prompt)
    sections = extract_xml_sections(pred)

    print("\n" + "=" * 60)
    print(f"PROMPT:\n{prompt}")
    print("-" * 60)
    print(f"THINKING:\n{sections.get('thinking') or '(none)'}")
    print("-" * 60)
    print(f"ANSWER:\n{sections.get('answer') or '(none)'}")
    print("=" * 60)

    validity = validate_xml_output(pred)
    status = "VALID" if validity["is_valid"] else "INVALID"
    logger.info("XML structure: %s", status)
