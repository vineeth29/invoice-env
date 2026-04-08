"""
Task Definitions for the Invoice Processing Environment.

Defines the 3 tasks with increasing difficulty:
1. Basic Validation (Easy) — Verify invoice totals
2. Error Detection (Medium) — Find calculation errors
3. Anomaly Detection (Hard) — Detect fraud patterns
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class TaskConfig:
    """Configuration for a single task."""

    name: str
    description: str
    difficulty: str  # "easy", "medium", "hard"
    max_steps: int
    allowed_actions: Set[str]
    scoring_weights: Dict[str, float]
    expected_workflow: List[str]  # Ideal action sequence


# =============================================================================
# Task Definitions
# =============================================================================

TASKS: Dict[str, TaskConfig] = {
    # -----------------------------------------------------------------
    # Task 1: Basic Validation
    # -----------------------------------------------------------------
    "basic_validation": TaskConfig(
        name="basic_validation",
        description=(
            "Verify if the total amount on an invoice is correct. "
            "Calculate the subtotal from line items, compute the tax, "
            "and check if the given total matches."
        ),
        difficulty="easy",
        max_steps=5,
        allowed_actions={
            "calculate_subtotal",
            "calculate_tax",
            "calculate_total",
            "submit",
        },
        scoring_weights={
            "subtotal_correct": 0.30,
            "tax_correct": 0.30,
            "total_correct": 0.40,
        },
        expected_workflow=[
            "calculate_subtotal",
            "calculate_tax",
            "calculate_total",
            "submit",
        ],
    ),

    # -----------------------------------------------------------------
    # Task 2: Error Detection
    # -----------------------------------------------------------------
    "error_detection": TaskConfig(
        name="error_detection",
        description=(
            "Identify errors in an invoice including incorrect subtotals, "
            "wrong tax calculations, mismatched totals, and swapped values. "
            "Detect and classify each error type found."
        ),
        difficulty="medium",
        max_steps=8,
        allowed_actions={
            "calculate_subtotal",
            "calculate_tax",
            "calculate_total",
            "detect_error",
            "submit",
        },
        scoring_weights={
            "errors_detected": 0.40,       # Proportion of errors found
            "error_types_correct": 0.20,    # Correct classification
            "no_false_positives": 0.10,     # No wrong error reports
            "correct_values": 0.10,         # Computed correct subtotal/tax
            "final_submission": 0.20,       # Correct submit
        },
        expected_workflow=[
            "calculate_subtotal",
            "calculate_tax",
            "detect_error",  # may repeat
            "submit",
        ],
    ),

    # -----------------------------------------------------------------
    # Task 3: Anomaly Detection
    # -----------------------------------------------------------------
    "anomaly_detection": TaskConfig(
        name="anomaly_detection",
        description=(
            "Detect suspicious invoice patterns including unusually high "
            "prices, duplicate line items, abnormal tax rates, and round "
            "number fraud. Flag the invoice if fraud is detected."
        ),
        difficulty="hard",
        max_steps=10,
        allowed_actions={
            "calculate_subtotal",
            "calculate_tax",
            "calculate_total",
            "detect_anomaly",
            "flag_invoice",
            "submit",
        },
        scoring_weights={
            "anomalies_detected": 0.35,     # Proportion of anomalies found
            "anomaly_types_correct": 0.15,   # Correct classification
            "false_positive_penalty": -0.15, # Per false positive
            "flag_correct": 0.20,            # Correct fraud flag
            "final_submission": 0.15,        # Correct submit
            "computation_bonus": 0.15,       # Did calculations first
        },
        expected_workflow=[
            "calculate_subtotal",
            "calculate_tax",
            "detect_anomaly",  # may repeat
            "flag_invoice",
            "submit",
        ],
    ),
}


def get_task(task_name: str) -> TaskConfig:
    """Get task configuration by name."""
    if task_name not in TASKS:
        raise ValueError(
            f"Unknown task: '{task_name}'. "
            f"Available tasks: {list(TASKS.keys())}"
        )
    return TASKS[task_name]


def list_tasks() -> List[str]:
    """List all available task names."""
    return list(TASKS.keys())
