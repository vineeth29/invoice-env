"""Comprehensive endpoint test for all FastAPI routes."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import requests
import json

base = "http://127.0.0.1:8000"
passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name} -- {detail}")

# =====================================================================
# 1. GET /health
# =====================================================================
print("\n=== 1. GET /health ===")
r = requests.get(f"{base}/health")
check("status code 200", r.status_code == 200, f"got {r.status_code}")
data = r.json()
check("status=healthy", data["status"] == "healthy")
check("has environment field", "environment" in data)
check("has version field", "version" in data)

# =====================================================================
# 2. GET /tasks
# =====================================================================
print("\n=== 2. GET /tasks ===")
r = requests.get(f"{base}/tasks")
check("status code 200", r.status_code == 200)
tasks = r.json()["tasks"]
task_names = [t["name"] for t in tasks]
check("has 3 tasks", len(tasks) == 3, f"got {len(tasks)}")
check("basic_validation present", "basic_validation" in task_names)
check("error_detection present", "error_detection" in task_names)
check("anomaly_detection present", "anomaly_detection" in task_names)

# =====================================================================
# 3. GET /schema
# =====================================================================
print("\n=== 3. GET /schema ===")
r = requests.get(f"{base}/schema")
check("status code 200", r.status_code == 200)
schema = r.json()
check("has action schema", "action" in schema)
check("has observation schema", "observation" in schema)
check("has state schema", "state" in schema)
check("action has properties", "properties" in schema["action"])

# =====================================================================
# 4. POST /reset (default — no body)
# =====================================================================
print("\n=== 4. POST /reset (default) ===")
r = requests.post(f"{base}/reset")
check("status code 200", r.status_code == 200)
data = r.json()
check("has observation", "observation" in data)
check("has reward", "reward" in data)
check("has done", "done" in data)
check("done is false", data["done"] == False)
obs = data["observation"]
check("obs has invoice_id", "invoice_id" in obs)
check("obs has items", "items" in obs)
check("obs has current_task", obs.get("current_task") == "basic_validation")

# =====================================================================
# 5. POST /reset (with task_name and seed)
# =====================================================================
print("\n=== 5. POST /reset (with params) ===")
r = requests.post(f"{base}/reset", json={"task_name": "error_detection", "seed": 42})
check("status code 200", r.status_code == 200)
obs = r.json()["observation"]
check("task is error_detection", obs["current_task"] == "error_detection")
check("has explanation", len(obs.get("explanation", "")) > 0)

# =====================================================================
# 6. POST /step — full basic_validation workflow
# =====================================================================
print("\n=== 6. POST /step — basic_validation workflow ===")
r = requests.post(f"{base}/reset", json={"task_name": "basic_validation", "seed": 42})
obs = r.json()["observation"]
check("reset ok", r.status_code == 200)

# Step 1: calculate_subtotal
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_subtotal"}})
check("step status 200", r.status_code == 200)
data = r.json()
check("has reward", "reward" in data)
check("subtotal reward > 0", data["reward"] > 0, f"got {data['reward']}")
check("done is false", data["done"] == False)
obs = data["observation"]
check("computed subtotal set", obs["computed_values"]["subtotal"] is not None)

# Step 2: calculate_tax
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_tax"}})
data = r.json()
check("tax reward > 0", data["reward"] > 0)
check("computed tax set", data["observation"]["computed_values"]["tax"] is not None)

# Step 3: calculate_total
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_total"}})
data = r.json()
check("total reward > 0", data["reward"] > 0)
check("computed total set", data["observation"]["computed_values"]["total"] is not None)

# Step 4: submit
r = requests.post(f"{base}/step", json={"action": {"action_type": "submit", "answer": data["observation"]["computed_values"]["total"]}})
data = r.json()
check("submit reward > 0", data["reward"] > 0)
check("done is true after submit", data["done"] == True)

# =====================================================================
# 7. GET /score
# =====================================================================
print("\n=== 7. GET /score ===")
r = requests.get(f"{base}/score")
check("status code 200", r.status_code == 200)
score_data = r.json()
check("has score", "score" in score_data)
check("score is 1.0", score_data["score"] == 1.0, f"got {score_data['score']}")
check("has breakdown", "breakdown" in score_data)
check("has explanation", "explanation" in score_data)

# =====================================================================
# 8. GET /state
# =====================================================================
print("\n=== 8. GET /state ===")
r = requests.get(f"{base}/state")
check("status code 200", r.status_code == 200)
state = r.json()
check("has episode_id", "episode_id" in state)
check("has step_count", "step_count" in state)
check("is_submitted is True", state["is_submitted"] == True)
check("has accumulated_reward", "accumulated_reward" in state)

# =====================================================================
# 9. Edge: invalid action for task
# =====================================================================
print("\n=== 9. Edge: invalid action for task ===")
r = requests.post(f"{base}/reset", json={"task_name": "basic_validation", "seed": 1})
r = requests.post(f"{base}/step", json={"action": {"action_type": "detect_anomaly", "anomaly_type": "price_anomaly"}})
check("returns 200 (not crash)", r.status_code == 200)
data = r.json()
check("negative reward for invalid", data["reward"] < 0, f"got {data['reward']}")

# =====================================================================
# 10. Edge: step after done
# =====================================================================
print("\n=== 10. Edge: step after done ===")
# First complete an episode
r = requests.post(f"{base}/reset", json={"task_name": "basic_validation", "seed": 99})
for act in ["calculate_subtotal", "calculate_tax", "calculate_total"]:
    requests.post(f"{base}/step", json={"action": {"action_type": act}})
requests.post(f"{base}/step", json={"action": {"action_type": "submit"}})
# Now try stepping after done
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_subtotal"}})
data = r.json()
check("step after done returns done=true", data["done"] == True)
check("reward is 0 after done", data["reward"] == 0.0)

# =====================================================================
# 11. Error detection full workflow
# =====================================================================
print("\n=== 11. Error detection workflow ===")
r = requests.post(f"{base}/reset", json={"task_name": "error_detection", "seed": 42})
obs = r.json()["observation"]
check("error_detection reset ok", r.status_code == 200)

for act in [
    {"action_type": "calculate_subtotal"},
    {"action_type": "calculate_tax"},
    {"action_type": "calculate_total"},
]:
    r = requests.post(f"{base}/step", json={"action": act})
check("steps ok", r.status_code == 200)

# Try detecting an error
r = requests.post(f"{base}/step", json={"action": {"action_type": "detect_error", "error_type": "total_error"}})
check("detect_error works", r.status_code == 200)

r = requests.post(f"{base}/step", json={"action": {"action_type": "submit"}})
check("submit works", r.status_code == 200)
check("episode done", r.json()["done"] == True)

r = requests.get(f"{base}/score")
score = r.json()["score"]
check("score in [0, 1]", 0 <= score <= 1, f"got {score}")

# =====================================================================
# 12. Anomaly detection full workflow
# =====================================================================
print("\n=== 12. Anomaly detection workflow ===")
r = requests.post(f"{base}/reset", json={"task_name": "anomaly_detection", "seed": 42})
check("anomaly reset ok", r.status_code == 200)

for act in [
    {"action_type": "calculate_subtotal"},
    {"action_type": "calculate_tax"},
    {"action_type": "calculate_total"},
    {"action_type": "detect_anomaly", "anomaly_type": "price_anomaly", "item_index": 0},
    {"action_type": "flag_invoice", "is_fraudulent": True},
    {"action_type": "submit"},
]:
    r = requests.post(f"{base}/step", json={"action": act})
check("anomaly workflow completes", r.status_code == 200)
check("anomaly episode done", r.json()["done"] == True)

r = requests.get(f"{base}/score")
score = r.json()["score"]
check("anomaly score in [0, 1]", 0 <= score <= 1, f"got {score}")

# =====================================================================
# 13. POST /reset with invalid task
# =====================================================================
print("\n=== 13. POST /reset (invalid task) ===")
r = requests.post(f"{base}/reset", json={"task_name": "nonexistent_task"})
check("returns 400", r.status_code == 400, f"got {r.status_code}")

# =====================================================================
# SUMMARY
# =====================================================================
print(f"\n{'=' * 60}")
total = passed + failed
print(f"RESULTS: {passed}/{total} passed, {failed} failed")
if failed == 0:
    print("ALL ENDPOINT TESTS PASSED!")
else:
    print(f"WARNING: {failed} test(s) FAILED")
print(f"{'=' * 60}")
