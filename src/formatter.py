"""
formatter.py — Format training data into Gemma chat-template with XML reasoning blocks.
"""

import re
from typing import Dict, Optional

from src.utils import get_logger

logger = get_logger("formatter")


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_training_example(sample: dict) -> str:
    """
    Convert a raw sample into the Gemma chat-template with XML structure.

    Output format:
        <start_of_turn>user
        {prompt}
        <start_of_turn>model
        <thinking>
        {thinking}
        </thinking>
        <answer>
        {answer}
        </answer>
    """
    prompt = sample.get("prompt", "").strip()
    thinking = sample.get("thinking", "").strip()
    answer = sample.get("answer", "").strip()

    return (
        f"<start_of_turn>user\n{prompt}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"<thinking>\n{thinking}\n</thinking>\n\n"
        f"<answer>\n{answer}\n</answer><end_of_turn>"
    )


def format_inference_prompt(prompt: str) -> str:
    """Build prompt string for inference (no model turn yet)."""
    return f"<start_of_turn>user\n{prompt.strip()}<end_of_turn>\n<start_of_turn>model\n"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_THINKING_RE = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def extract_xml_sections(text: str) -> Dict[str, Optional[str]]:
    """Extract <thinking> and <answer> blocks from model output."""
    thinking_match = _THINKING_RE.search(text)
    answer_match = _ANSWER_RE.search(text)
    return {
        "thinking": thinking_match.group(1).strip() if thinking_match else None,
        "answer": answer_match.group(1).strip() if answer_match else None,
    }


def validate_xml_output(text: str) -> Dict[str, bool]:
    """
    Check structural validity of model output.

    Returns:
        dict with 'has_thinking', 'has_answer', 'is_valid' flags.
    """
    sections = extract_xml_sections(text)
    has_thinking = sections["thinking"] is not None and len(sections["thinking"]) > 0
    has_answer = sections["answer"] is not None and len(sections["answer"]) > 0
    return {
        "has_thinking": has_thinking,
        "has_answer": has_answer,
        "is_valid": has_thinking and has_answer,
    }
