"""
Deterministic Grader for the Invoice Processing Environment.

Each task has a grading function that evaluates the agent's performance
and returns a score between 0.0 and 1.0.

Grading is:
- Deterministic (same inputs → same score)
- Dense (partial credit for intermediate steps)
- Reproducible (no randomness in scoring)
"""

from typing import Any, Dict, List, Optional

from .tasks import TaskConfig, get_task


# Tolerance for floating point comparisons
FLOAT_TOLERANCE = 0.01


def _values_match(a: Optional[float], b: float, tolerance: float = FLOAT_TOLERANCE) -> bool:
    """Check if two float values match within tolerance."""
    if a is None:
        return False
    return abs(a - b) <= tolerance


# =============================================================================
# Task 1: Basic Validation Grader
# =============================================================================

def grade_basic_validation(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Grade Task 1: Basic Validation.

    Scoring:
    - Correct subtotal computed: +0.30
    - Correct tax computed: +0.30
    - Correct total submitted: +0.40
    - Step efficiency bonus: up to +0.05 (clamped)

    Returns:
        dict with score, breakdown, and explanation
    """
    breakdown = {}
    score = 0.0

    # Check subtotal
    subtotal_correct = _values_match(
        state.get("computed_subtotal"), state["true_subtotal"]
    )
    breakdown["subtotal_correct"] = 0.30 if subtotal_correct else 0.0
    score += breakdown["subtotal_correct"]

    # Check tax
    tax_correct = _values_match(
        state.get("computed_tax"), state["true_tax"]
    )
    breakdown["tax_correct"] = 0.30 if tax_correct else 0.0
    score += breakdown["tax_correct"]

    # Check total submission
    total_correct = _values_match(
        state.get("submitted_answer"), state["true_total"]
    )
    breakdown["total_correct"] = 0.40 if total_correct else 0.0
    score += breakdown["total_correct"]

    # Step efficiency bonus (fewer steps = slightly better)
    steps_used = state.get("step_count", 0)
    max_steps = state.get("max_steps", 5)
    if steps_used <= 4 and state.get("is_submitted"):
        # Minimal steps used — small bonus
        efficiency = max(0, 1 - (steps_used - 3) / max_steps)
        breakdown["efficiency_bonus"] = round(efficiency * 0.05, 4)
        score += breakdown["efficiency_bonus"]

    score = max(0.0, min(1.0, round(score, 4)))

    return {
        "score": score,
        "breakdown": breakdown,
        "explanation": _explain_basic(breakdown, state),
    }


def _explain_basic(breakdown: Dict[str, float], state: Dict[str, Any]) -> str:
    """Generate human-readable explanation for Task 1 grading."""
    parts = []
    if breakdown.get("subtotal_correct", 0) > 0:
        parts.append("✓ Subtotal correctly computed")
    else:
        parts.append(
            f"✗ Subtotal incorrect: computed={state.get('computed_subtotal')}, "
            f"expected={state['true_subtotal']}"
        )
    if breakdown.get("tax_correct", 0) > 0:
        parts.append("✓ Tax correctly computed")
    else:
        parts.append(
            f"✗ Tax incorrect: computed={state.get('computed_tax')}, "
            f"expected={state['true_tax']}"
        )
    if breakdown.get("total_correct", 0) > 0:
        parts.append("✓ Total correctly submitted")
    else:
        parts.append(
            f"✗ Total incorrect: submitted={state.get('submitted_answer')}, "
            f"expected={state['true_total']}"
        )
    return " | ".join(parts)


# =============================================================================
# Task 2: Error Detection Grader
# =============================================================================

def grade_error_detection(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Grade Task 2: Error Detection.

    Scoring:
    - Each error correctly detected: split of 0.40
    - Correct error type classifications: split of 0.20
    - No false positives: +0.10
    - Computed correct values: +0.10
    - Correct final submission: +0.20

    Returns:
        dict with score, breakdown, and explanation
    """
    breakdown = {}
    score = 0.0

    seeded_errors = set(state.get("seeded_errors", []))
    found_errors = set(state.get("errors_found", []))

    # Errors detected (true positives)
    if seeded_errors:
        true_positives = seeded_errors & found_errors
        detection_rate = len(true_positives) / len(seeded_errors)
        breakdown["errors_detected"] = round(detection_rate * 0.40, 4)
    else:
        # No errors to find — full credit if agent didn't report any
        breakdown["errors_detected"] = 0.40 if not found_errors else 0.0

    score += breakdown["errors_detected"]

    # Error type classification accuracy
    if seeded_errors:
        correct_types = seeded_errors & found_errors
        type_accuracy = len(correct_types) / len(seeded_errors)
        breakdown["error_types_correct"] = round(type_accuracy * 0.20, 4)
    else:
        breakdown["error_types_correct"] = 0.20 if not found_errors else 0.0

    score += breakdown["error_types_correct"]

    # False positives
    false_positives = found_errors - seeded_errors
    if not false_positives:
        breakdown["no_false_positives"] = 0.10
    else:
        # Penalty per false positive
        penalty = min(0.10, len(false_positives) * 0.05)
        breakdown["no_false_positives"] = round(-penalty, 4)

    score += breakdown["no_false_positives"]

    # Correct intermediate computations
    subtotal_ok = _values_match(
        state.get("computed_subtotal"), state["true_subtotal"]
    )
    tax_ok = _values_match(state.get("computed_tax"), state["true_tax"])
    computation_score = (0.05 if subtotal_ok else 0.0) + (0.05 if tax_ok else 0.0)
    breakdown["correct_values"] = round(computation_score, 4)
    score += breakdown["correct_values"]

    # Final submission
    if state.get("is_submitted"):
        # For error detection, submission should include all found errors
        if seeded_errors and found_errors >= seeded_errors:
            breakdown["final_submission"] = 0.20
        elif not seeded_errors and not found_errors:
            breakdown["final_submission"] = 0.20
        else:
            # Partial credit for submitting
            breakdown["final_submission"] = 0.10
    else:
        breakdown["final_submission"] = 0.0

    score += breakdown["final_submission"]

    score = max(0.0, min(1.0, round(score, 4)))

    return {
        "score": score,
        "breakdown": breakdown,
        "explanation": _explain_errors(breakdown, seeded_errors, found_errors),
    }


def _explain_errors(
    breakdown: Dict[str, float],
    seeded: set,
    found: set,
) -> str:
    """Generate human-readable explanation for Task 2 grading."""
    parts = []
    true_pos = seeded & found
    false_pos = found - seeded
    missed = seeded - found

    if true_pos:
        parts.append(f"✓ Detected: {', '.join(sorted(true_pos))}")
    if missed:
        parts.append(f"✗ Missed: {', '.join(sorted(missed))}")
    if false_pos:
        parts.append(f"⚠ False positives: {', '.join(sorted(false_pos))}")
    if not seeded:
        parts.append("ℹ No errors were seeded in this invoice")

    return " | ".join(parts) if parts else "No evaluation data"


# =============================================================================
# Task 3: Anomaly Detection Grader
# =============================================================================

def grade_anomaly_detection(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Grade Task 3: Anomaly Detection.

    Scoring:
    - Each anomaly correctly detected: split of 0.35
    - Correct anomaly type classification: split of 0.15
    - False positive penalty: -0.15 each
    - Correct fraud flag: +0.20
    - Correct final submission: +0.15
    - Did computations bonus: +0.15

    Returns:
        dict with score, breakdown, and explanation
    """
    breakdown = {}
    score = 0.0

    seeded_anomalies = set(state.get("seeded_anomalies", []))
    found_anomalies = set(state.get("anomalies_found", []))

    # Anomalies detected (true positives)
    if seeded_anomalies:
        true_positives = seeded_anomalies & found_anomalies
        detection_rate = len(true_positives) / len(seeded_anomalies)
        breakdown["anomalies_detected"] = round(detection_rate * 0.35, 4)
    else:
        breakdown["anomalies_detected"] = 0.35 if not found_anomalies else 0.0

    score += breakdown["anomalies_detected"]

    # Anomaly type classification
    if seeded_anomalies:
        correct_types = seeded_anomalies & found_anomalies
        type_accuracy = len(correct_types) / len(seeded_anomalies)
        breakdown["anomaly_types_correct"] = round(type_accuracy * 0.15, 4)
    else:
        breakdown["anomaly_types_correct"] = 0.15 if not found_anomalies else 0.0

    score += breakdown["anomaly_types_correct"]

    # False positive penalty
    false_positives = found_anomalies - seeded_anomalies
    fp_penalty = len(false_positives) * 0.15
    breakdown["false_positive_penalty"] = round(-fp_penalty, 4) if fp_penalty > 0 else 0.0
    score += breakdown["false_positive_penalty"]

    # Fraud flag accuracy
    has_anomalies = len(seeded_anomalies) > 0
    agent_flagged = state.get("flagged_as_fraud")

    if agent_flagged is not None:
        if agent_flagged == has_anomalies:
            breakdown["flag_correct"] = 0.20
        else:
            breakdown["flag_correct"] = 0.0
    else:
        breakdown["flag_correct"] = 0.0  # Didn't flag at all

    score += breakdown["flag_correct"]

    # Final submission
    if state.get("is_submitted"):
        breakdown["final_submission"] = 0.15
    else:
        breakdown["final_submission"] = 0.0

    score += breakdown["final_submission"]

    # Computation bonus (did the agent compute subtotal/tax?)
    did_compute = (
        state.get("computed_subtotal") is not None
        and state.get("computed_tax") is not None
    )
    breakdown["computation_bonus"] = 0.15 if did_compute else 0.0
    score += breakdown["computation_bonus"]

    score = max(0.0, min(1.0, round(score, 4)))

    return {
        "score": score,
        "breakdown": breakdown,
        "explanation": _explain_anomalies(
            breakdown, seeded_anomalies, found_anomalies, agent_flagged
        ),
    }


def _explain_anomalies(
    breakdown: Dict[str, float],
    seeded: set,
    found: set,
    flagged: Optional[bool],
) -> str:
    """Generate human-readable explanation for Task 3 grading."""
    parts = []
    true_pos = seeded & found
    false_pos = found - seeded
    missed = seeded - found

    if true_pos:
        parts.append(f"✓ Detected: {', '.join(sorted(true_pos))}")
    if missed:
        parts.append(f"✗ Missed: {', '.join(sorted(missed))}")
    if false_pos:
        parts.append(f"⚠ False positives: {', '.join(sorted(false_pos))}")
    if flagged is not None:
        status = "fraudulent" if flagged else "clean"
        parts.append(f"🚩 Flagged as: {status}")
    else:
        parts.append("🚩 Not flagged")

    return " | ".join(parts) if parts else "No evaluation data"


# =============================================================================
# Public API
# =============================================================================

GRADERS = {
    "basic_validation": grade_basic_validation,
    "error_detection": grade_error_detection,
    "anomaly_detection": grade_anomaly_detection,
}


def grade(task_name: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Grade the agent's performance on a task.

    Args:
        task_name: Name of the task to grade
        state: Full environment state dict

    Returns:
        dict with 'score' (0.0-1.0), 'breakdown', and 'explanation'
    """
    if task_name not in GRADERS:
        raise ValueError(
            f"No grader for task '{task_name}'. "
            f"Available: {list(GRADERS.keys())}"
        )
    return GRADERS[task_name](state)
