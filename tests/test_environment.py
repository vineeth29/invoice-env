"""
Unit Tests for the Invoice Processing Environment.

Tests cover:
- Environment reset/step/state lifecycle
- All 3 tasks produce valid observations
- Grader scores are deterministic and in [0, 1]
- Dense rewards work correctly
- Edge cases (max steps, invalid actions, repeated actions)
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from models import InvoiceAction, InvoiceObservation, InvoiceState
from server.env import InvoiceEnvironment
from server.grader import grade, grade_basic_validation, grade_error_detection, grade_anomaly_detection
from server.invoice_generator import InvoiceGenerator
from server.tasks import get_task, list_tasks


# =============================================================================
# Invoice Generator Tests
# =============================================================================

class TestInvoiceGenerator:
    """Tests for synthetic invoice generation."""

    def test_basic_generation(self):
        gen = InvoiceGenerator(seed=42)
        invoice = gen.generate_basic()
        assert invoice.invoice_id.startswith("INV-")
        assert len(invoice.items) >= 3
        assert invoice.true_subtotal > 0
        assert invoice.true_total > 0
        assert invoice.seeded_errors == []
        assert invoice.seeded_anomalies == []

    def test_error_generation(self):
        gen = InvoiceGenerator(seed=42)
        invoice = gen.generate_with_errors()
        assert len(invoice.seeded_errors) >= 1
        assert len(invoice.seeded_errors) <= 3

    def test_anomaly_generation(self):
        gen = InvoiceGenerator(seed=42)
        invoice = gen.generate_with_anomalies()
        assert len(invoice.seeded_anomalies) >= 1
        assert len(invoice.seeded_anomalies) <= 3

    def test_reproducibility(self):
        gen1 = InvoiceGenerator(seed=42)
        gen2 = InvoiceGenerator(seed=42)
        inv1 = gen1.generate_basic()
        inv2 = gen2.generate_basic()
        assert inv1.items == inv2.items
        assert inv1.true_total == inv2.true_total

    def test_task_dispatch(self):
        gen = InvoiceGenerator(seed=42)
        for task in ["basic_validation", "error_detection", "anomaly_detection"]:
            invoice = gen.generate(task)
            assert invoice is not None

    def test_invalid_task(self):
        gen = InvoiceGenerator(seed=42)
        with pytest.raises(ValueError):
            gen.generate("invalid_task")


# =============================================================================
# Environment Lifecycle Tests
# =============================================================================

class TestEnvironmentLifecycle:
    """Tests for reset/step/state cycle."""

    def setup_method(self):
        self.env = InvoiceEnvironment()

    def test_reset_returns_observation(self):
        obs = self.env.reset(seed=42, task_name="basic_validation")
        assert isinstance(obs, InvoiceObservation)
        assert not obs.done
        assert obs.reward == 0.0
        assert obs.invoice_id != ""
        assert len(obs.items) >= 3
        assert obs.current_task == "basic_validation"

    def test_state_after_reset(self):
        self.env.reset(seed=42, task_name="basic_validation")
        state = self.env.state
        assert isinstance(state, InvoiceState)
        assert state.step_count == 0
        assert state.task_name == "basic_validation"
        assert not state.is_submitted

    def test_step_increments_count(self):
        self.env.reset(seed=42, task_name="basic_validation")
        action = InvoiceAction(action_type="calculate_subtotal")
        obs = self.env.step(action)
        assert self.env.state.step_count == 1
        assert obs.step_number == 1

    def test_multiple_resets(self):
        for i in range(5):
            obs = self.env.reset(seed=i, task_name="basic_validation")
            assert not obs.done
            assert self.env.state.step_count == 0

    def test_all_tasks_reset(self):
        for task in list_tasks():
            obs = self.env.reset(seed=42, task_name=task)
            assert obs.current_task == task
            assert not obs.done


# =============================================================================
# Task 1: Basic Validation Tests
# =============================================================================

class TestBasicValidation:
    """Tests for Task 1: Basic invoice total validation."""

    def setup_method(self):
        self.env = InvoiceEnvironment()
        self.env.reset(seed=42, task_name="basic_validation")

    def test_full_correct_workflow(self):
        """Test: subtotal → tax → total → submit gives high score."""
        # Step 1: Calculate subtotal
        obs = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        assert obs.reward > 0
        assert not obs.done

        # Step 2: Calculate tax
        obs = self.env.step(InvoiceAction(action_type="calculate_tax"))
        assert obs.reward > 0
        assert not obs.done

        # Step 3: Calculate total
        obs = self.env.step(InvoiceAction(action_type="calculate_total"))
        assert not obs.done

        # Step 4: Submit
        total = self.env.state.computed_total
        obs = self.env.step(InvoiceAction(action_type="submit", answer=total))
        assert obs.done

        # Check final score
        score_result = self.env.get_final_score()
        assert 0.0 <= score_result["score"] <= 1.0
        assert score_result["score"] >= 0.8  # Should be high

    def test_subtotal_reward(self):
        obs = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        assert obs.reward == 0.3  # Correct subtotal = +0.3

    def test_tax_without_subtotal(self):
        obs = self.env.step(InvoiceAction(action_type="calculate_tax"))
        assert obs.reward < 0  # Penalty for wrong order


# =============================================================================
# Task 2: Error Detection Tests
# =============================================================================

class TestErrorDetection:
    """Tests for Task 2: Error detection."""

    def setup_method(self):
        self.env = InvoiceEnvironment()
        self.env.reset(seed=42, task_name="error_detection")

    def test_has_seeded_errors(self):
        assert len(self.env.state.seeded_errors) >= 1

    def test_detect_real_error(self):
        # First compute subtotal and tax
        self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        self.env.step(InvoiceAction(action_type="calculate_tax"))

        # Try to detect a seeded error
        error_type = self.env.state.seeded_errors[0]
        obs = self.env.step(InvoiceAction(
            action_type="detect_error",
            error_type=error_type,
        ))
        assert obs.reward > 0  # Correctly found

    def test_detect_false_positive(self):
        # Report an error that doesn't exist
        # Find an error type that's NOT seeded
        seeded = set(self.env.state.seeded_errors)
        fake_error = "missing_item"
        if fake_error in seeded:
            fake_error = "duplicate_charge"

        obs = self.env.step(InvoiceAction(
            action_type="detect_error",
            error_type=fake_error,
        ))
        assert obs.reward < 0  # False positive penalty

    def test_grader_score_range(self):
        # Run through a workflow and check score is bounded
        self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        self.env.step(InvoiceAction(action_type="calculate_tax"))
        self.env.step(InvoiceAction(action_type="submit"))

        score_result = self.env.get_final_score()
        assert 0.0 <= score_result["score"] <= 1.0


# =============================================================================
# Task 3: Anomaly Detection Tests
# =============================================================================

class TestAnomalyDetection:
    """Tests for Task 3: Anomaly/fraud detection."""

    def setup_method(self):
        self.env = InvoiceEnvironment()
        self.env.reset(seed=42, task_name="anomaly_detection")

    def test_has_seeded_anomalies(self):
        assert len(self.env.state.seeded_anomalies) >= 1

    def test_flag_invoice(self):
        self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        self.env.step(InvoiceAction(action_type="calculate_tax"))
        obs = self.env.step(InvoiceAction(
            action_type="flag_invoice",
            is_fraudulent=True,
        ))
        assert self.env.state.flagged_as_fraud is True

    def test_full_workflow(self):
        self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        self.env.step(InvoiceAction(action_type="calculate_tax"))
        self.env.step(InvoiceAction(action_type="calculate_total"))

        # Detect anomalies
        for anomaly in self.env.state.seeded_anomalies:
            self.env.step(InvoiceAction(
                action_type="detect_anomaly",
                anomaly_type=anomaly,
            ))

        # Flag
        self.env.step(InvoiceAction(
            action_type="flag_invoice",
            is_fraudulent=True,
        ))

        # Submit
        obs = self.env.step(InvoiceAction(action_type="submit"))
        assert obs.done

        score_result = self.env.get_final_score()
        assert score_result["score"] >= 0.5


# =============================================================================
# Edge Case Tests
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def setup_method(self):
        self.env = InvoiceEnvironment()

    def test_invalid_action_for_task(self):
        self.env.reset(seed=42, task_name="basic_validation")
        # detect_anomaly is not allowed in basic_validation
        obs = self.env.step(InvoiceAction(
            action_type="detect_anomaly",
            anomaly_type="price_anomaly",
        ))
        assert obs.reward < 0  # Penalty

    def test_max_steps_termination(self):
        self.env.reset(seed=42, task_name="basic_validation")
        # Max steps for basic_validation is 5
        for _ in range(6):
            obs = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        assert obs.done

    def test_done_is_explicit(self):
        """Test that done = is_submitted OR steps >= max_steps."""
        self.env.reset(seed=42, task_name="basic_validation")

        # Submit immediately
        obs = self.env.step(InvoiceAction(action_type="submit"))
        assert obs.done
        assert self.env.state.is_submitted

    def test_step_after_done(self):
        self.env.reset(seed=42, task_name="basic_validation")
        self.env.step(InvoiceAction(action_type="submit"))

        # Try stepping after done
        obs = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        assert obs.done
        assert obs.reward == 0.0

    def test_repeat_penalty(self):
        self.env.reset(seed=42, task_name="basic_validation")
        # Do the same action 3 times
        self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        obs2 = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        obs3 = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        # Should have repeat penalties
        assert obs2.reward < 0.3  # Less than first time due to penalty
        assert obs3.reward <= obs2.reward  # Escalating penalty

    def test_observation_has_explanation(self):
        self.env.reset(seed=42, task_name="basic_validation")
        obs = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        assert len(obs.explanation) > 0

    def test_observation_has_confidence(self):
        self.env.reset(seed=42, task_name="basic_validation")
        obs = self.env.step(InvoiceAction(action_type="calculate_subtotal"))
        assert obs.confidence_hint is not None
        assert 0.0 <= obs.confidence_hint <= 1.0


# =============================================================================
# Grader Tests
# =============================================================================

class TestGrader:
    """Tests for deterministic grading."""

    def test_grader_deterministic(self):
        """Same input → same output."""
        state = {
            "computed_subtotal": 100.0,
            "computed_tax": 10.0,
            "submitted_answer": 110.0,
            "true_subtotal": 100.0,
            "true_tax": 10.0,
            "true_total": 110.0,
            "step_count": 4,
            "max_steps": 5,
            "is_submitted": True,
        }
        result1 = grade_basic_validation(state)
        result2 = grade_basic_validation(state)
        assert result1["score"] == result2["score"]

    def test_perfect_basic_score(self):
        state = {
            "computed_subtotal": 100.0,
            "computed_tax": 10.0,
            "submitted_answer": 110.0,
            "true_subtotal": 100.0,
            "true_tax": 10.0,
            "true_total": 110.0,
            "step_count": 3,
            "max_steps": 5,
            "is_submitted": True,
        }
        result = grade_basic_validation(state)
        assert result["score"] >= 0.95  # Near perfect

    def test_zero_score_no_work(self):
        state = {
            "computed_subtotal": None,
            "computed_tax": None,
            "submitted_answer": None,
            "true_subtotal": 100.0,
            "true_tax": 10.0,
            "true_total": 110.0,
            "step_count": 0,
            "max_steps": 5,
            "is_submitted": False,
        }
        result = grade_basic_validation(state)
        assert result["score"] == 0.0

    def test_error_detection_grader(self):
        state = {
            "computed_subtotal": 100.0,
            "computed_tax": 10.0,
            "true_subtotal": 100.0,
            "true_tax": 10.0,
            "true_total": 110.0,
            "seeded_errors": ["tax_mismatch"],
            "errors_found": ["tax_mismatch"],
            "is_submitted": True,
        }
        result = grade_error_detection(state)
        assert result["score"] > 0.5

    def test_anomaly_detection_grader(self):
        state = {
            "computed_subtotal": 100.0,
            "computed_tax": 50.0,
            "true_subtotal": 100.0,
            "true_tax": 50.0,
            "true_total": 150.0,
            "seeded_anomalies": ["abnormal_tax"],
            "anomalies_found": ["abnormal_tax"],
            "flagged_as_fraud": True,
            "is_submitted": True,
        }
        result = grade_anomaly_detection(state)
        assert result["score"] > 0.5

    def test_score_always_bounded(self):
        """Score is always between 0 and 1."""
        test_states = [
            {"computed_subtotal": None, "computed_tax": None,
             "submitted_answer": None, "true_subtotal": 100, "true_tax": 10,
             "true_total": 110, "step_count": 0, "max_steps": 5,
             "is_submitted": False},
            {"computed_subtotal": 999, "computed_tax": 999,
             "submitted_answer": 999, "true_subtotal": 100, "true_tax": 10,
             "true_total": 110, "step_count": 5, "max_steps": 5,
             "is_submitted": True},
        ]
        for state in test_states:
            result = grade_basic_validation(state)
            assert 0.0 <= result["score"] <= 1.0


# =============================================================================
# Model Validation Tests
# =============================================================================

class TestModels:
    """Tests for Pydantic model validation."""

    def test_valid_action(self):
        action = InvoiceAction(action_type="calculate_subtotal")
        assert action.action_type == "calculate_subtotal"

    def test_invalid_action_type(self):
        with pytest.raises(Exception):
            InvoiceAction(action_type="invalid_action")

    def test_submit_with_answer(self):
        action = InvoiceAction(action_type="submit", answer=123.45)
        assert action.answer == 123.45

    def test_detect_error_with_type(self):
        action = InvoiceAction(
            action_type="detect_error",
            error_type="tax_mismatch",
        )
        assert action.error_type == "tax_mismatch"

    def test_invalid_error_type(self):
        with pytest.raises(Exception):
            InvoiceAction(
                action_type="detect_error",
                error_type="nonexistent_error",
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
