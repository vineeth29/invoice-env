"""
Inference Script for the Invoice Processing Environment.

Uses an OpenAI-compatible LLM to act as the invoice processing agent.
Follows STRICT output format required by OpenEnv hackathon.

Required environment variables:
    API_BASE_URL  — OpenAI-compatible API endpoint (injected by hackathon LiteLLM proxy)
    API_KEY       — API key for the LiteLLM proxy (injected by hackathon)
    MODEL_NAME    — Model identifier (e.g., meta-llama/Llama-3-8B-Instruct)
    HF_TOKEN      — Hugging Face token (fallback if API_KEY not set)

Output format (EXACT — format errors = disqualification):
    [START] task=<task_name> env=<env_name> model=<model_name>
    [STEP] step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
    [END] success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...>
"""

import json
import os
import sys
import traceback

# Fix Windows console encoding
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from typing import Any, Dict, List, Optional

import requests

# Try to import OpenAI client
try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai")
    sys.exit(1)


# =============================================================================
# Configuration
# =============================================================================

ENV_NAME = "invoice_env"
ENV_BASE_URL = os.environ.get("ENV_BASE_URL", "http://localhost:8000")
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.environ.get("API_KEY", "")  # Hackathon LiteLLM proxy key
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

TASKS = ["basic_validation", "error_detection", "anomaly_detection"]


# =============================================================================
# LLM Agent
# =============================================================================

class InvoiceAgent:
    """LLM-powered agent for invoice processing."""

    def __init__(self):
        """Initialize the agent with OpenAI client."""
        # Priority: API_KEY (hackathon proxy) > HF_TOKEN > OPENAI_API_KEY > dummy
        api_key = (
            API_KEY
            or HF_TOKEN
            or os.environ.get("OPENAI_API_KEY", "dummy")
        )
        self.client = OpenAI(
            base_url=API_BASE_URL,
            api_key=api_key,
        )
        print(f"[CONFIG] api_key={'set (' + api_key[:8] + '...)' if api_key and api_key != 'dummy' else 'NOT SET'}")
        print(f"[CONFIG] base_url={API_BASE_URL}")
        self.model = MODEL_NAME

    def decide_action(
        self,
        observation: Dict[str, Any],
        task_name: str,
    ) -> Dict[str, Any]:
        """
        Use LLM to decide the next action based on current observation.

        Args:
            observation: Current environment observation
            task_name: Current task name

        Returns:
            Action dict to send to the environment
        """
        system_prompt = self._build_system_prompt(task_name)
        user_prompt = self._build_user_prompt(observation)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=512,
            )

            content = response.choices[0].message.content.strip()
            action = self._parse_action(content, observation)
            return action

        except Exception as e:
            # Fallback: use heuristic if LLM fails
            print(f"[LLM_ERROR] {type(e).__name__}: {e}", file=sys.stderr)
            return self._heuristic_action(observation, task_name)

    def _build_system_prompt(self, task_name: str) -> str:
        """Build the system prompt for the LLM."""
        return f"""You are an expert financial auditor processing invoices.
Your task: {task_name}

You must respond with a valid JSON action. Available action types:
- "calculate_subtotal": Compute the subtotal from line items
- "calculate_tax": Compute the tax amount
- "calculate_total": Compute the final total  
- "detect_error": Report an error (requires error_type)
- "detect_anomaly": Report an anomaly (requires anomaly_type)
- "flag_invoice": Flag invoice as fraudulent or clean (requires is_fraudulent)
- "submit": Submit final answer (optional: answer field)

Error types: subtotal_error, tax_mismatch, total_error, quantity_price_swap, missing_item, duplicate_charge
Anomaly types: price_anomaly, duplicate_items, abnormal_tax, round_number_fraud, suspicious_vendor, quantity_anomaly

Respond ONLY with a JSON object like:
{{"action_type": "calculate_subtotal"}}
or
{{"action_type": "detect_error", "error_type": "tax_mismatch"}}
or
{{"action_type": "submit", "answer": 1234.56}}

Think step by step. First compute values, then check for issues, then submit."""

    def _build_user_prompt(self, observation: Dict[str, Any]) -> str:
        """Build the user prompt with current observation."""
        items_str = ""
        for i, item in enumerate(observation.get("items", [])):
            name = item.get("name", "Unknown")
            qty = item.get("quantity", 0)
            price = item.get("unit_price", 0.0)
            items_str += f"  [{i}] {name}: qty={qty} × ${price:.2f} = ${qty * price:.2f}\n"

        computed = observation.get("computed_values", {})
        history = observation.get("action_history", [])

        history_str = ""
        if history:
            for h in history[-5:]:  # Last 5 actions
                history_str += f"  Step {h['step']}: {h['action']} → reward={h['reward']}\n"

        return f"""Invoice: {observation.get('invoice_id', 'N/A')}
Vendor: {observation.get('vendor_name', 'N/A')}
Tax Rate: {observation.get('tax_percent', 0)}%
Claimed Total: ${observation.get('total_given', 0):.2f}

Items:
{items_str}
Computed So Far:
  Subtotal: {computed.get('subtotal', 'not computed')}
  Tax: {computed.get('tax', 'not computed')}
  Total: {computed.get('total', 'not computed')}

Action History:
{history_str if history_str else '  (none)'}

Step {observation.get('step_number', 0)}/{observation.get('max_steps', 10)}
Feedback: {observation.get('explanation', '')}

What is your next action? Respond with JSON only."""

    def _parse_action(self, content: str, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Parse LLM response into an action dict."""
        # Try to extract JSON from the response
        content = content.strip()

        # Handle markdown code blocks
        if "```" in content:
            parts = content.split("```")
            for part in parts:
                part = part.strip()
                if part.startswith("json"):
                    part = part[4:].strip()
                if part.startswith("{"):
                    try:
                        return json.loads(part)
                    except json.JSONDecodeError:
                        continue

        # Try direct JSON parse
        try:
            # Find the first { and last }
            start = content.index("{")
            end = content.rindex("}") + 1
            return json.loads(content[start:end])
        except (ValueError, json.JSONDecodeError):
            pass

        # Fallback to heuristic
        return self._heuristic_action(
            observation,
            observation.get("current_task", "basic_validation"),
        )

    def _heuristic_action(
        self, observation: Dict[str, Any], task_name: str
    ) -> Dict[str, Any]:
        """
        Fallback heuristic agent when LLM is unavailable.

        Follows the expected workflow for each task.
        """
        computed = observation.get("computed_values", {})
        step = observation.get("step_number", 0)

        # Step 1: always compute subtotal
        if computed.get("subtotal") is None:
            return {"action_type": "calculate_subtotal"}

        # Step 2: always compute tax
        if computed.get("tax") is None:
            return {"action_type": "calculate_tax"}

        # Task-specific logic
        if task_name == "basic_validation":
            if computed.get("total") is None:
                return {"action_type": "calculate_total"}
            return {
                "action_type": "submit",
                "answer": computed.get("total"),
            }

        elif task_name == "error_detection":
            if computed.get("total") is None:
                return {"action_type": "calculate_total"}

            # Check for errors by comparing computed vs given
            total_given = observation.get("total_given", 0)
            computed_total = computed.get("total", 0)

            history_actions = [
                h.get("action") for h in observation.get("action_history", [])
            ]

            if (
                abs(computed_total - total_given) > 0.01
                and "detect_error" not in history_actions
            ):
                return {
                    "action_type": "detect_error",
                    "error_type": "total_error",
                }

            return {"action_type": "submit", "answer": computed_total}

        elif task_name == "anomaly_detection":
            if computed.get("total") is None:
                return {"action_type": "calculate_total"}

            history_actions = [
                h.get("action") for h in observation.get("action_history", [])
            ]

            # Check for price anomalies
            items = observation.get("items", [])
            prices = [i.get("unit_price", 0) for i in items]
            if prices:
                avg_price = sum(prices) / len(prices)
                for i, p in enumerate(prices):
                    if p > avg_price * 5 and "detect_anomaly" not in history_actions:
                        return {
                            "action_type": "detect_anomaly",
                            "anomaly_type": "price_anomaly",
                            "item_index": i,
                        }

            # Check for abnormal tax
            tax_pct = observation.get("tax_percent", 0)
            if tax_pct > 20 and "detect_anomaly" not in history_actions:
                return {
                    "action_type": "detect_anomaly",
                    "anomaly_type": "abnormal_tax",
                }

            # Check for duplicates
            names = [i.get("name") for i in items]
            if len(names) != len(set(names)) and "detect_anomaly" not in history_actions:
                return {
                    "action_type": "detect_anomaly",
                    "anomaly_type": "duplicate_items",
                }

            # Flag if anomalies found
            if "flag_invoice" not in history_actions:
                anomalies_found = any(
                    h.get("action") == "detect_anomaly"
                    for h in observation.get("action_history", [])
                )
                return {
                    "action_type": "flag_invoice",
                    "is_fraudulent": anomalies_found,
                }

            return {"action_type": "submit"}

        # Default fallback
        return {"action_type": "submit"}


# =============================================================================
# Environment HTTP Client (lightweight)
# =============================================================================

class EnvHTTPClient:
    """Lightweight HTTP client for the environment."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def reset(self, task_name: str, seed: int = 42) -> Dict[str, Any]:
        resp = self.session.post(
            f"{self.base_url}/reset",
            json={"task_name": task_name, "seed": seed},
        )
        resp.raise_for_status()
        return resp.json()

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        resp = self.session.post(
            f"{self.base_url}/step",
            json={"action": action},
        )
        resp.raise_for_status()
        return resp.json()

    def get_score(self) -> Dict[str, Any]:
        resp = self.session.get(f"{self.base_url}/score")
        resp.raise_for_status()
        return resp.json()


# =============================================================================
# Main Inference Loop
# =============================================================================

def run_task(
    env_client: EnvHTTPClient,
    agent: InvoiceAgent,
    task_name: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run a single task episode.

    Outputs STRICT format to stdout.
    """
    # [START]
    print(f"[START] task={task_name} env={ENV_NAME} model={MODEL_NAME}")

    rewards: List[float] = []
    step_num = 0
    success = False
    final_score = 0.0

    try:
        # Reset environment
        reset_result = env_client.reset(task_name=task_name, seed=seed)
        observation = reset_result["observation"]

        done = False
        while not done:
            step_num += 1

            # Agent decides action
            action = agent.decide_action(observation, task_name)
            action_type = action.get("action_type", "unknown")

            # Execute action
            try:
                step_result = env_client.step(action)
                observation = step_result["observation"]
                reward = step_result.get("reward", 0.0)
                done = step_result.get("done", False)
                error_msg = "null"

            except Exception as e:
                reward = 0.0
                done = True
                error_msg = str(e).replace("\n", " ")[:100]

            rewards.append(reward)

            # [STEP] — EXACT FORMAT
            done_str = "true" if done else "false"
            print(
                f"[STEP] step={step_num} action={action_type} "
                f"reward={reward:.2f} done={done_str} error={error_msg}"
            )

        # Get final score
        try:
            score_result = env_client.get_score()
            final_score = score_result.get("score", 0.0)
        except Exception:
            # Estimate from rewards
            final_score = max(0.0, min(1.0, sum(rewards)))

        success = final_score > 0.5

    except Exception as e:
        error_detail = str(e).replace("\n", " ")[:100]
        print(
            f"[STEP] step={step_num + 1} action=error "
            f"reward=0.00 done=true error={error_detail}"
        )

    # [END] — EXACT FORMAT (rewards without brackets!)
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    success_str = "true" if success else "false"
    print(
        f"[END] success={success_str} steps={step_num} "
        f"score={final_score:.2f} rewards={rewards_str}"
    )

    return {
        "task": task_name,
        "success": success,
        "steps": step_num,
        "score": final_score,
        "rewards": rewards,
    }


def main():
    """
    Main entry point — runs all 3 tasks sequentially.
    """
    print(f"{'=' * 60}")
    print(f"Invoice Processing Environment - Inference")
    print(f"Model: {MODEL_NAME}")
    print(f"API: {API_BASE_URL}")
    print(f"Env: {ENV_BASE_URL}")
    print(f"{'=' * 60}")
    print()

    env_client = EnvHTTPClient(ENV_BASE_URL)
    agent = InvoiceAgent()

    results = []
    for task in TASKS:
        print(f"\n--- Task: {task} ---")
        result = run_task(env_client, agent, task, seed=42)
        results.append(result)
        print()

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        print(
            f"  {status} {r['task']}: score={r['score']:.2f} "
            f"steps={r['steps']}"
        )

    avg_score = sum(r["score"] for r in results) / len(results) if results else 0
    print(f"\n  Average Score: {avg_score:.2f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
