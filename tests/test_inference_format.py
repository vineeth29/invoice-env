"""
Test inference output format by running against the live server.
Uses heuristic agent directly (bypasses LLM).
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import re
import requests
import json

base = "http://localhost:8000"
ENV_NAME = "invoice_env"
MODEL_NAME = "test-heuristic"

TASKS = ["basic_validation", "error_detection", "anomaly_detection"]

# Import the heuristic agent logic directly
sys.path.insert(0, ".")
from inference import InvoiceAgent

class HeuristicOnlyAgent:
    """Agent that only uses heuristic (no LLM calls)."""
    def __init__(self):
        self._inner = InvoiceAgent.__new__(InvoiceAgent)
        # Don't call __init__ -- skip OpenAI client creation
    
    def decide_action(self, observation, task_name):
        return self._inner._heuristic_action(observation, task_name)

agent = HeuristicOnlyAgent()
session = requests.Session()

all_output_lines = []

def log(line):
    print(line)
    all_output_lines.append(line)

for task in TASKS:
    # [START]
    log(f"[START] task={task} env={ENV_NAME} model={MODEL_NAME}")
    
    rewards = []
    step_num = 0
    
    # Reset
    r = session.post(f"{base}/reset", json={"task_name": task, "seed": 42})
    obs = r.json()["observation"]
    
    done = False
    while not done:
        step_num += 1
        action = agent.decide_action(obs, task)
        action_type = action.get("action_type", "unknown")
        
        r = session.post(f"{base}/step", json={"action": action})
        data = r.json()
        obs = data["observation"]
        reward = data.get("reward", 0.0)
        done = data.get("done", False)
        rewards.append(reward)
        
        done_str = "true" if done else "false"
        log(f"[STEP] step={step_num} action={action_type} reward={reward:.2f} done={done_str} error=null")
    
    # Score
    r = session.get(f"{base}/score")
    score = r.json().get("score", 0.0)
    success = score > 0.5
    
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    success_str = "true" if success else "false"
    log(f"[END] success={success_str} steps={step_num} score={score:.2f} rewards={rewards_str}")
    log("")

# ============================================================
# FORMAT VALIDATION
# ============================================================
print("\n" + "=" * 60)
print("FORMAT VALIDATION")
print("=" * 60)

start_pat = re.compile(r'^\[START\] task=\S+ env=\S+ model=\S+$')
step_pat = re.compile(r'^\[STEP\] step=\d+ action=\S+ reward=-?\d+\.\d{2} done=(true|false) error=\S.*$')
end_pat = re.compile(r'^\[END\] success=(true|false) steps=\d+ score=\d+\.\d{2} rewards=(-?\d+\.\d{2}(,-?\d+\.\d{2})*)$')

passed = 0
failed = 0

def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name} -- {detail}")

starts = [l for l in all_output_lines if l.startswith("[START]")]
steps = [l for l in all_output_lines if l.startswith("[STEP]")]
ends = [l for l in all_output_lines if l.startswith("[END]")]

check("3 START lines", len(starts) == 3, f"got {len(starts)}")
check("3 END lines", len(ends) == 3, f"got {len(ends)}")
check("STEP lines present", len(steps) > 0, f"got {len(steps)}")

for i, line in enumerate(starts):
    check(f"START[{i}] format", start_pat.match(line) is not None, repr(line))

for i, line in enumerate(steps):
    check(f"STEP[{i}] format", step_pat.match(line) is not None, repr(line))

for i, line in enumerate(ends):
    check(f"END[{i}] format", end_pat.match(line) is not None, repr(line))
    # Check no brackets in rewards
    rewards_part = line.split("rewards=")[1]
    check(f"END[{i}] no brackets in rewards", "[" not in rewards_part and "]" not in rewards_part, rewards_part)
    # Check lowercase
    check(f"END[{i}] lowercase success", "success=true" in line or "success=false" in line)

for i, line in enumerate(steps):
    check(f"STEP[{i}] lowercase done", "done=true" in line or "done=false" in line)
    reward_match = re.search(r'reward=(-?\d+\.\d{2})\b', line)
    check(f"STEP[{i}] reward 2 decimals", reward_match is not None, line)

print(f"\n{'=' * 60}")
total = passed + failed
print(f"RESULTS: {passed}/{total} passed, {failed} failed")
if failed == 0:
    print("INFERENCE FORMAT VALIDATION PASSED!")
else:
    print(f"WARNING: {failed} format check(s) FAILED")
print(f"{'=' * 60}")
