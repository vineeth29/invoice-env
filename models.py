"""
Invoice Processing Environment — Pydantic Models.

Defines all typed models for actions, observations, and state
used across the invoice processing RL environment.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# =============================================================================
# Item Model
# =============================================================================

class InvoiceItem(BaseModel):
    """A single line item on an invoice."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Product/service name")
    quantity: int = Field(ge=1, description="Quantity ordered")
    unit_price: float = Field(ge=0.0, description="Price per unit")
    description: Optional[str] = Field(
        default=None, description="Optional item description"
    )


# =============================================================================
# Action Model (Structured — Literal constrained)
# =============================================================================

class InvoiceAction(BaseModel):
    """
    Structured action for the invoice processing environment.

    Uses Literal types for strict validation. Each action_type has
    specific optional parameters that are relevant to it.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    action_type: Literal[
        "calculate_subtotal",
        "calculate_tax",
        "calculate_total",
        "detect_error",
        "detect_anomaly",
        "flag_invoice",
        "submit",
    ] = Field(description="The type of action to perform")

    # For 'submit' action — the computed answer
    answer: Optional[float] = Field(
        default=None,
        description="Numeric answer for submission (e.g., computed total)",
    )

    # For 'detect_error' action — the type of error found
    error_type: Optional[Literal[
        "subtotal_error",
        "tax_mismatch",
        "total_error",
        "quantity_price_swap",
        "missing_item",
        "duplicate_charge",
    ]] = Field(
        default=None,
        description="Type of error detected in the invoice",
    )

    # For 'detect_anomaly' action — the type of anomaly found
    anomaly_type: Optional[Literal[
        "price_anomaly",
        "duplicate_items",
        "abnormal_tax",
        "round_number_fraud",
        "suspicious_vendor",
        "quantity_anomaly",
    ]] = Field(
        default=None,
        description="Type of anomaly/fraud pattern detected",
    )

    # For 'detect_anomaly' — which item is suspicious
    item_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Index of the suspicious item (0-based)",
    )

    # For 'flag_invoice' — whether to flag as fraudulent
    is_fraudulent: Optional[bool] = Field(
        default=None,
        description="Whether to flag the invoice as fraudulent",
    )

    # Generic metadata
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata for the action",
    )


# =============================================================================
# Observation Model
# =============================================================================

class InvoiceObservation(BaseModel):
    """
    Observation returned to the agent after each step.

    Contains the full visible state of the invoice being processed,
    along with action history and computed intermediate values.
    """

    model_config = ConfigDict(extra="forbid")

    # Episode state
    done: bool = Field(default=False, description="Whether the episode has terminated")
    reward: float = Field(default=0.0, description="Reward from the last action")

    # Invoice data
    invoice_id: str = Field(description="Unique identifier for this invoice")
    vendor_name: str = Field(default="", description="Name of the vendor/supplier")
    items: List[InvoiceItem] = Field(
        default_factory=list, description="Line items on the invoice"
    )
    tax_percent: float = Field(description="Stated tax percentage")
    total_given: float = Field(description="The invoice's claimed total amount")

    # Task context
    current_task: str = Field(
        description="Current task: basic_validation | error_detection | anomaly_detection"
    )

    # Agent workspace
    action_history: List[Dict[str, Any]] = Field(
        default_factory=list, description="History of actions taken and their results"
    )
    computed_values: Dict[str, Any] = Field(
        default_factory=dict,
        description="Intermediate computed values (subtotal, tax, total)",
    )

    # Guidance & feedback
    explanation: str = Field(
        default="",
        description="Human-readable feedback or guidance for the agent",
    )
    confidence_hint: Optional[float] = Field(
        default=None,
        description="Confidence score hint (0.0-1.0) for the current state",
    )

    # Metadata
    step_number: int = Field(default=0, description="Current step number")
    max_steps: int = Field(default=10, description="Maximum steps allowed")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional observation metadata"
    )


# =============================================================================
# State Model (Internal)
# =============================================================================

class InvoiceState(BaseModel):
    """
    Full internal state of the environment.

    This is richer than the observation — it includes ground truth
    values that are hidden from the agent.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    # OpenEnv required fields
    episode_id: Optional[str] = Field(
        default=None, description="Unique episode identifier"
    )
    step_count: int = Field(default=0, ge=0, description="Steps taken this episode")

    # Task config
    task_name: str = Field(default="basic_validation", description="Current task name")
    max_steps: int = Field(default=10, description="Maximum steps for this task")

    # Invoice ground truth
    invoice_data: Dict[str, Any] = Field(
        default_factory=dict, description="Raw invoice data"
    )
    true_subtotal: float = Field(default=0.0, description="Ground truth subtotal")
    true_tax: float = Field(default=0.0, description="Ground truth tax amount")
    true_total: float = Field(default=0.0, description="Ground truth total")

    # Agent's computed values
    computed_subtotal: Optional[float] = Field(
        default=None, description="Agent's computed subtotal"
    )
    computed_tax: Optional[float] = Field(
        default=None, description="Agent's computed tax"
    )
    computed_total: Optional[float] = Field(
        default=None, description="Agent's computed total"
    )

    # Error / anomaly tracking
    seeded_errors: List[str] = Field(
        default_factory=list, description="Errors seeded into the invoice (ground truth)"
    )
    seeded_anomalies: List[str] = Field(
        default_factory=list,
        description="Anomalies seeded into the invoice (ground truth)",
    )
    errors_found: List[str] = Field(
        default_factory=list, description="Errors detected by the agent"
    )
    anomalies_found: List[str] = Field(
        default_factory=list, description="Anomalies detected by the agent"
    )
    flagged_as_fraud: Optional[bool] = Field(
        default=None, description="Agent's fraud flag decision"
    )

    # Reward tracking
    accumulated_reward: float = Field(
        default=0.0, description="Total reward accumulated"
    )
    reward_history: List[float] = Field(
        default_factory=list, description="Reward at each step"
    )
    action_history: List[Dict[str, Any]] = Field(
        default_factory=list, description="Full action history"
    )

    # Episode lifecycle
    is_submitted: bool = Field(default=False, description="Whether agent has submitted")
    submitted_answer: Optional[float] = Field(
        default=None, description="Agent's submitted answer"
    )
