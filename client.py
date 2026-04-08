"""
Invoice Environment Client.

Provides a Python client for interacting with the Invoice Processing
Environment server over HTTP.
"""

import requests
from typing import Any, Dict, Optional

from .models import InvoiceAction, InvoiceObservation, InvoiceState


class InvoiceEnvClient:
    """
    HTTP client for the Invoice Processing Environment.

    Usage:
        client = InvoiceEnvClient(base_url="http://localhost:8000")

        # Reset
        obs = client.reset(task_name="basic_validation")

        # Step
        obs = client.step(InvoiceAction(action_type="calculate_subtotal"))

        # State
        state = client.state()
    """

    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize the client.

        Args:
            base_url: URL of the environment server
        """
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def health(self) -> Dict[str, Any]:
        """Check if the server is healthy."""
        resp = self.session.get(f"{self.base_url}/health")
        resp.raise_for_status()
        return resp.json()

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_name: str = "basic_validation",
    ) -> InvoiceObservation:
        """
        Reset the environment.

        Args:
            seed: Random seed for reproducibility
            episode_id: Custom episode ID
            task_name: Task to run

        Returns:
            Initial InvoiceObservation
        """
        payload = {"task_name": task_name}
        if seed is not None:
            payload["seed"] = seed
        if episode_id is not None:
            payload["episode_id"] = episode_id

        resp = self.session.post(f"{self.base_url}/reset", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return InvoiceObservation(**data["observation"])

    def step(self, action: InvoiceAction) -> InvoiceObservation:
        """
        Execute an action.

        Args:
            action: The action to execute

        Returns:
            Resulting InvoiceObservation
        """
        payload = {"action": action.model_dump(exclude_none=True)}
        resp = self.session.post(f"{self.base_url}/step", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return InvoiceObservation(**data["observation"])

    def state(self) -> InvoiceState:
        """
        Get the current environment state.

        Returns:
            Current InvoiceState
        """
        resp = self.session.get(f"{self.base_url}/state")
        resp.raise_for_status()
        return InvoiceState(**resp.json())

    def get_schema(self) -> Dict[str, Any]:
        """Get action/observation/state JSON schemas."""
        resp = self.session.get(f"{self.base_url}/schema")
        resp.raise_for_status()
        return resp.json()

    def get_tasks(self) -> Dict[str, Any]:
        """List available tasks."""
        resp = self.session.get(f"{self.base_url}/tasks")
        resp.raise_for_status()
        return resp.json()

    def get_score(self) -> Dict[str, Any]:
        """Get the final score for the current episode."""
        resp = self.session.get(f"{self.base_url}/score")
        resp.raise_for_status()
        return resp.json()

    def close(self):
        """Close the HTTP session."""
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
