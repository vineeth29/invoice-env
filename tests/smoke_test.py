"""Quick smoke test for the FastAPI server endpoints."""
import sys
import os
sys.stdout.reconfigure(encoding='utf-8')
import requests
import json

base = "http://127.0.0.1:8000"

# 1. Health check
print("=== HEALTH ===")
r = requests.get(f"{base}/health")
print(f"Status: {r.status_code}")
print(json.dumps(r.json(), indent=2))

# 2. Tasks
print("\n=== TASKS ===")
r = requests.get(f"{base}/tasks")
for t in r.json()["tasks"]:
    print(f"  {t['name']} ({t['difficulty']}) - max_steps={t['max_steps']}")

# 3. Schema
print("\n=== SCHEMA ===")
r = requests.get(f"{base}/schema")
schema = r.json()
print(f"Action fields: {list(schema['action']['properties'].keys())}")
print(f"Observation fields: {list(schema['observation']['properties'].keys())}")

# 4. Reset
print("\n=== RESET (basic_validation) ===")
r = requests.post(f"{base}/reset", json={"task_name": "basic_validation", "seed": 42})
data = r.json()
obs = data["observation"]
print(f"Invoice: {obs['invoice_id']}")
print(f"Vendor: {obs['vendor_name']}")
print(f"Items: {len(obs['items'])}")
print(f"Tax: {obs['tax_percent']}%")
print(f"Total Given: ${obs['total_given']:.2f}")
print(f"Done: {obs['done']}")

# 5. Step: calculate_subtotal
print("\n=== STEP: calculate_subtotal ===")
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_subtotal"}})
data = r.json()
print(f"Reward: {data['reward']}")
print(f"Computed subtotal: {data['observation']['computed_values']['subtotal']}")
print(f"Explanation: {data['observation']['explanation']}")

# 6. Step: calculate_tax
print("\n=== STEP: calculate_tax ===")
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_tax"}})
data = r.json()
print(f"Reward: {data['reward']}")
print(f"Computed tax: {data['observation']['computed_values']['tax']}")

# 7. Step: calculate_total
print("\n=== STEP: calculate_total ===")
r = requests.post(f"{base}/step", json={"action": {"action_type": "calculate_total"}})
data = r.json()
print(f"Reward: {data['reward']}")
print(f"Computed total: {data['observation']['computed_values']['total']}")

# 8. Step: submit
print("\n=== STEP: submit ===")
total = data["observation"]["computed_values"]["total"]
r = requests.post(f"{base}/step", json={"action": {"action_type": "submit", "answer": total}})
data = r.json()
print(f"Reward: {data['reward']}")
print(f"Done: {data['done']}")
print(f"Explanation: {data['observation']['explanation']}")

# 9. Score
print("\n=== FINAL SCORE ===")
r = requests.get(f"{base}/score")
score_data = r.json()
print(f"Score: {score_data['score']}")
print(f"Breakdown: {json.dumps(score_data['breakdown'], indent=2)}")

# 10. State
print("\n=== FINAL STATE ===")
r = requests.get(f"{base}/state")
state = r.json()
print(f"Steps: {state['step_count']}")
print(f"Submitted: {state['is_submitted']}")
print(f"Accumulated Reward: {state['accumulated_reward']}")

print("\n✅ ALL ENDPOINTS WORKING!")
