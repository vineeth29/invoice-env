"""
Invoice Processing Environment — Core Environment Logic.

Implements the OpenEnv Environment interface with:
- reset() → initial observation
- step(action) → observation with reward and done flag
- state → full internal state

Features:
- Dense reward signals at each step
- Explicit done logic (submitted OR max steps)
- Explanation feedback in observations
- Multi-task support (basic_validation, error_detection, anomaly_detection)
"""

from typing import Any, Dict, List, Optional
from uuid import uuid4

try:
    from models import InvoiceAction, InvoiceItem, InvoiceObservation, InvoiceState
except ImportError:
    from ..models import InvoiceAction, InvoiceItem, InvoiceObservation, InvoiceState

try:
    from server.grader import grade, _values_match, FLOAT_TOLERANCE
    from server.invoice_generator import InvoiceGenerator
    from server.tasks import get_task, list_tasks, TaskConfig
except ImportError:
    from .grader import grade, _values_match, FLOAT_TOLERANCE
    from .invoice_generator import InvoiceGenerator
    from .tasks import get_task, list_tasks, TaskConfig


class InvoiceEnvironment:
    """
    OpenEnv-compatible environment for invoice processing.
    
    The agent interacts step-by-step to:
    1. Calculate invoice totals (basic)
    2. Detect errors in invoices (medium)
    3. Identify anomalies/fraud (hard)
    """

    def __init__(self):
        """Initialize the environment."""
        self._state = InvoiceState()
        self._generator: Optional[InvoiceGenerator] = None
        self._task_config: Optional[TaskConfig] = None
        self._invoice_data: Dict[str, Any] = {}
        self._items: List[InvoiceItem] = []
        self._reset_count = 0

    # =========================================================================
    # OpenEnv Interface: reset()
    # =========================================================================

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_name: str = "basic_validation",
        **kwargs: Any,
    ) -> InvoiceObservation:
        """
        Reset the environment for a new episode.

        Args:
            seed: Random seed for reproducible invoice generation
            episode_id: Custom episode identifier
            task_name: Task to run ("basic_validation", "error_detection", "anomaly_detection")

        Returns:
            Initial InvoiceObservation
        """
        # Validate task
        self._task_config = get_task(task_name)

        # Create generator with seed
        effective_seed = seed if seed is not None else self._reset_count
        self._generator = InvoiceGenerator(seed=effective_seed)
        self._reset_count += 1

        # Generate invoice for this task
        invoice = self._generator.generate(task_name)

        # Build item models
        self._items = [
            InvoiceItem(
                name=item["name"],
                quantity=item["quantity"],
                unit_price=item["unit_price"],
                description=item.get("description"),
            )
            for item in invoice.items
        ]

        # Store raw invoice data for reference
        self._invoice_data = {
            "invoice_id": invoice.invoice_id,
            "vendor_name": invoice.vendor_name,
            "items_raw": invoice.items,
            "tax_percent": invoice.tax_percent,
            "total_given": invoice.total_given,
        }

        # Initialize internal state
        self._state = InvoiceState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            task_name=task_name,
            max_steps=self._task_config.max_steps,
            invoice_data=self._invoice_data,
            true_subtotal=invoice.true_subtotal,
            true_tax=invoice.true_tax,
            true_total=invoice.true_total,
            computed_subtotal=None,
            computed_tax=None,
            computed_total=None,
            seeded_errors=invoice.seeded_errors,
            seeded_anomalies=invoice.seeded_anomalies,
            errors_found=[],
            anomalies_found=[],
            flagged_as_fraud=None,
            accumulated_reward=0.0,
            reward_history=[],
            action_history=[],
            is_submitted=False,
            submitted_answer=None,
        )

        # Build initial observation
        return self._build_observation(
            reward=0.0,
            done=False,
            explanation=self._get_task_intro(task_name),
        )

    # =========================================================================
    # OpenEnv Interface: step()
    # =========================================================================

    def step(
        self,
        action: InvoiceAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> InvoiceObservation:
        """
        Execute an action in the environment.

        Args:
            action: The InvoiceAction to execute
            timeout_s: Optional timeout (unused)

        Returns:
            InvoiceObservation with reward and done flag
        """
        # Check if episode is already done
        if self._is_done():
            return self._build_observation(
                reward=0.0,
                done=True,
                explanation="Episode has already ended. Call reset() to start a new episode.",
            )

        # Increment step count
        self._state.step_count += 1

        # Validate action is allowed for this task
        if action.action_type not in self._task_config.allowed_actions:
            reward = -0.1
            self._state.accumulated_reward += reward
            self._state.reward_history.append(reward)
            self._state.action_history.append({
                "step": self._state.step_count,
                "action": action.action_type,
                "result": "invalid_action",
                "reward": reward,
            })
            return self._build_observation(
                reward=reward,
                done=self._is_done(),
                explanation=(
                    f"Action '{action.action_type}' is not allowed in task "
                    f"'{self._state.task_name}'. "
                    f"Allowed: {sorted(self._task_config.allowed_actions)}"
                ),
            )

        # Check for repeated useless actions
        repeat_penalty = self._check_repeat_penalty(action.action_type)

        # Dispatch to action handler
        reward, explanation = self._execute_action(action)

        # Apply repeat penalty
        reward += repeat_penalty

        # Clamp step reward
        reward = round(reward, 4)

        # Track reward
        self._state.accumulated_reward += reward
        self._state.reward_history.append(reward)
        self._state.action_history.append({
            "step": self._state.step_count,
            "action": action.action_type,
            "parameters": {
                k: v for k, v in action.model_dump().items()
                if k not in ("action_type", "metadata") and v is not None
            },
            "reward": reward,
            "result": "success",
        })

        if repeat_penalty < 0:
            explanation += f" (repeat penalty: {repeat_penalty:.2f})"

        done = self._is_done()

        # If done due to max steps (not submission), add note
        if done and not self._state.is_submitted:
            explanation += " | ⚠ Max steps reached. Episode ending."

        return self._build_observation(
            reward=reward,
            done=done,
            explanation=explanation,
        )

    # =========================================================================
    # OpenEnv Interface: state
    # =========================================================================

    @property
    def state(self) -> InvoiceState:
        """Get the current internal environment state."""
        return self._state

    # =========================================================================
    # Action Handlers
    # =========================================================================

    def _execute_action(self, action: InvoiceAction) -> tuple:
        """
        Execute the action and return (reward, explanation).
        
        Returns:
            Tuple of (step_reward, explanation_string)
        """
        handlers = {
            "calculate_subtotal": self._action_calculate_subtotal,
            "calculate_tax": self._action_calculate_tax,
            "calculate_total": self._action_calculate_total,
            "detect_error": self._action_detect_error,
            "detect_anomaly": self._action_detect_anomaly,
            "flag_invoice": self._action_flag_invoice,
            "submit": self._action_submit,
        }

        handler = handlers.get(action.action_type)
        if handler is None:
            return -0.1, f"Unknown action type: {action.action_type}"

        return handler(action)

    def _action_calculate_subtotal(self, action: InvoiceAction) -> tuple:
        """Calculate subtotal from line items."""
        items_raw = self._invoice_data.get("items_raw", [])
        computed = sum(
            item["quantity"] * item["unit_price"] for item in items_raw
        )
        computed = round(computed, 2)
        self._state.computed_subtotal = computed

        # Reward: check if it matches ground truth
        if _values_match(computed, self._state.true_subtotal):
            reward = 0.3
            explanation = (
                f"Subtotal calculated: ${computed:.2f} ✓ "
                f"Matches expected value."
            )
        else:
            reward = 0.05  # Small reward for attempting
            explanation = (
                f"Subtotal calculated: ${computed:.2f}. "
                f"Note: This may differ from the invoice's claimed values."
            )

        return reward, explanation

    def _action_calculate_tax(self, action: InvoiceAction) -> tuple:
        """Calculate tax based on subtotal and tax rate."""
        if self._state.computed_subtotal is None:
            return -0.05, "Cannot calculate tax without computing subtotal first."

        tax_rate = self._invoice_data.get("tax_percent", 0)
        computed_tax = round(self._state.computed_subtotal * tax_rate / 100, 2)
        self._state.computed_tax = computed_tax

        if _values_match(computed_tax, self._state.true_tax):
            reward = 0.3
            explanation = (
                f"Tax calculated: ${computed_tax:.2f} "
                f"({tax_rate}% of ${self._state.computed_subtotal:.2f}) ✓"
            )
        else:
            reward = 0.05
            explanation = (
                f"Tax calculated: ${computed_tax:.2f} "
                f"({tax_rate}% of ${self._state.computed_subtotal:.2f}). "
                f"Review if tax rate seems appropriate."
            )

        return reward, explanation

    def _action_calculate_total(self, action: InvoiceAction) -> tuple:
        """Calculate total = subtotal + tax."""
        if self._state.computed_subtotal is None or self._state.computed_tax is None:
            return -0.05, "Compute subtotal and tax before calculating total."

        computed_total = round(
            self._state.computed_subtotal + self._state.computed_tax, 2
        )
        self._state.computed_total = computed_total

        total_given = self._invoice_data.get("total_given", 0)

        if _values_match(computed_total, total_given):
            explanation = (
                f"Total calculated: ${computed_total:.2f} — "
                f"matches invoice total of ${total_given:.2f} ✓"
            )
        else:
            explanation = (
                f"Total calculated: ${computed_total:.2f} — "
                f"DIFFERS from invoice total of ${total_given:.2f} ⚠ "
                f"Difference: ${abs(computed_total - total_given):.2f}"
            )

        reward = 0.1  # Moderate reward for computing
        return reward, explanation

    def _action_detect_error(self, action: InvoiceAction) -> tuple:
        """Report a detected error in the invoice."""
        error_type = action.error_type
        if error_type is None:
            return -0.1, "Must specify error_type when detecting an error."

        # Check for duplicate reporting
        if error_type in self._state.errors_found:
            return -0.05, f"Error '{error_type}' was already reported."

        self._state.errors_found.append(error_type)

        # Check if this is a real error
        if error_type in self._state.seeded_errors:
            reward = 0.25
            explanation = f"✓ Correctly identified error: {error_type}"
        else:
            reward = -0.1
            explanation = (
                f"⚠ '{error_type}' reported but may not be a real error. "
                f"False positives are penalized."
            )

        return reward, explanation

    def _action_detect_anomaly(self, action: InvoiceAction) -> tuple:
        """Report a detected anomaly/fraud pattern."""
        anomaly_type = action.anomaly_type
        if anomaly_type is None:
            return -0.1, "Must specify anomaly_type when detecting an anomaly."

        # Check for duplicate reporting
        if anomaly_type in self._state.anomalies_found:
            return -0.05, f"Anomaly '{anomaly_type}' was already reported."

        self._state.anomalies_found.append(anomaly_type)

        # Check if this is a real anomaly
        if anomaly_type in self._state.seeded_anomalies:
            reward = 0.2
            explanation = f"✓ Correctly identified anomaly: {anomaly_type}"
            if action.item_index is not None:
                explanation += f" (item #{action.item_index})"
        else:
            reward = -0.15
            explanation = (
                f"⚠ '{anomaly_type}' reported but may not be a real anomaly. "
                f"False positives are penalized."
            )

        return reward, explanation

    def _action_flag_invoice(self, action: InvoiceAction) -> tuple:
        """Flag the invoice as fraudulent or clean."""
        if action.is_fraudulent is None:
            return -0.1, "Must specify is_fraudulent when flagging an invoice."

        self._state.flagged_as_fraud = action.is_fraudulent

        has_anomalies = len(self._state.seeded_anomalies) > 0

        if action.is_fraudulent == has_anomalies:
            reward = 0.15
            if action.is_fraudulent:
                explanation = "✓ Invoice correctly flagged as fraudulent."
            else:
                explanation = "✓ Invoice correctly marked as clean."
        else:
            reward = -0.1
            if action.is_fraudulent:
                explanation = "✗ Invoice flagged as fraudulent, but it appears clean."
            else:
                explanation = "✗ Invoice marked as clean, but anomalies exist."

        return reward, explanation

    def _action_submit(self, action: InvoiceAction) -> tuple:
        """Submit final answer and end the episode."""
        self._state.is_submitted = True
        self._state.submitted_answer = action.answer

        # Run the deterministic grader
        state_dict = self._state.model_dump()
        grade_result = grade(self._state.task_name, state_dict)

        final_score = grade_result["score"]

        # Reward is the final score minus accumulated (so total stays bounded)
        # But we want per-step reward for the submit action
        reward = max(0.0, min(0.4, final_score * 0.4))

        explanation = (
            f"📋 Submitted. Final Score: {final_score:.2f}/1.00 | "
            f"{grade_result['explanation']}"
        )

        return reward, explanation

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _is_done(self) -> bool:
        """
        Explicit done logic.
        
        Episode ends when:
        - Agent has submitted (is_submitted = True), OR
        - Step count >= max_steps
        """
        return (
            self._state.is_submitted
            or self._state.step_count >= self._state.max_steps
        )

    def _check_repeat_penalty(self, action_type: str) -> float:
        """
        Apply penalty for repeated useless actions.
        
        Returns negative penalty if action was recently repeated
        without new information.
        """
        recent_actions = [
            a["action"] for a in self._state.action_history[-3:]
        ]

        if action_type in recent_actions:
            # Already did this recently
            repeat_count = recent_actions.count(action_type)
            if repeat_count >= 2:
                return -0.05 * repeat_count  # Escalating penalty
            return -0.05

        return 0.0

    def _build_observation(
        self,
        reward: float,
        done: bool,
        explanation: str,
    ) -> InvoiceObservation:
        """Build an observation from current state."""
        # Compute confidence hint based on progress
        confidence = self._compute_confidence()

        return InvoiceObservation(
            done=done,
            reward=round(reward, 4),
            invoice_id=self._invoice_data.get("invoice_id", ""),
            vendor_name=self._invoice_data.get("vendor_name", ""),
            items=self._items,
            tax_percent=self._invoice_data.get("tax_percent", 0.0),
            total_given=self._invoice_data.get("total_given", 0.0),
            current_task=self._state.task_name,
            action_history=[
                {
                    "step": a["step"],
                    "action": a["action"],
                    "reward": a["reward"],
                }
                for a in self._state.action_history
            ],
            computed_values={
                "subtotal": self._state.computed_subtotal,
                "tax": self._state.computed_tax,
                "total": self._state.computed_total,
            },
            explanation=explanation,
            confidence_hint=confidence,
            step_number=self._state.step_count,
            max_steps=self._state.max_steps,
        )

    def _compute_confidence(self) -> float:
        """Compute a confidence score based on progress."""
        score = 0.0
        if self._state.computed_subtotal is not None:
            score += 0.25
        if self._state.computed_tax is not None:
            score += 0.25
        if self._state.computed_total is not None:
            score += 0.20

        # Task-specific bonuses
        if self._state.task_name == "error_detection":
            if self._state.errors_found:
                score += min(0.30, len(self._state.errors_found) * 0.10)
        elif self._state.task_name == "anomaly_detection":
            if self._state.anomalies_found:
                score += min(0.20, len(self._state.anomalies_found) * 0.10)
            if self._state.flagged_as_fraud is not None:
                score += 0.10

        return round(min(1.0, score), 2)

    def _get_task_intro(self, task_name: str) -> str:
        """Get introductory explanation for a task."""
        intros = {
            "basic_validation": (
                "Welcome to Invoice Validation. Your task is to verify the "
                "invoice total by computing the subtotal from line items, "
                "calculating the tax, and checking if the total matches. "
                "Use: calculate_subtotal → calculate_tax → calculate_total → submit"
            ),
            "error_detection": (
                "Welcome to Error Detection. This invoice may contain errors "
                "such as incorrect subtotals, wrong tax calculations, or "
                "mismatched totals. Compute values, identify any errors, and "
                "classify them. Use: calculate_subtotal → calculate_tax → "
                "detect_error (for each error found) → submit"
            ),
            "anomaly_detection": (
                "Welcome to Anomaly Detection. This invoice may contain fraud "
                "patterns such as inflated prices, duplicate items, or abnormal "
                "tax rates. Analyze the invoice, detect anomalies, flag if "
                "fraudulent, and submit. Use: calculate_subtotal → calculate_tax → "
                "detect_anomaly → flag_invoice → submit"
            ),
        }
        return intros.get(task_name, "Unknown task. Please reset with a valid task name.")

    # =========================================================================
    # Utility
    # =========================================================================

    def get_final_score(self) -> Dict[str, Any]:
        """Get the final grading result for the current episode."""
        state_dict = self._state.model_dump()
        return grade(self._state.task_name, state_dict)
