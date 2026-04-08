---
title: Invoice Processing Environment
emoji: 🧾
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# 🧾 Invoice Processing Environment

An OpenEnv-compatible reinforcement learning environment that simulates real-world financial workflows. Agents learn to process, validate, and audit invoices through increasingly complex tasks.

## 🌍 Real-World Motivation

Invoice processing is a critical yet error-prone workflow in financial operations. Companies process millions of invoices annually, and errors in calculation, classification, and fraud detection cost billions of dollars. This environment models these challenges:

- **Basic Validation**: Verifying invoice arithmetic — a task performed by accounts payable teams daily
- **Error Detection**: Finding discrepancies in invoices — catching vendor or system errors before payment
- **Anomaly Detection**: Identifying fraudulent patterns — a key challenge in financial compliance and audit

By training RL agents on these tasks, we can build AI systems that assist or automate invoice processing with measurable accuracy.

---

## 🏗️ Architecture

```
invoice_env/
├── models.py                 # Pydantic Action/Observation/State models
├── client.py                 # HTTP client for remote interaction
├── inference.py              # LLM-powered inference agent
├── openenv.yaml              # OpenEnv manifest
├── Dockerfile                # Container definition
│
├── server/
│   ├── app.py                # FastAPI server (HTTP endpoints)
│   ├── env.py                # Core environment logic
│   ├── invoice_generator.py  # Synthetic invoice generation
│   ├── tasks.py              # Task definitions (3 tasks)
│   └── grader.py             # Deterministic grading
│
└── tests/
    └── test_environment.py   # Unit tests
```

---

## 🎮 Action Space

The agent can perform 7 structured actions:

| Action | Description | Required Parameters |
|--------|-------------|-------------------|
| `calculate_subtotal` | Compute sum of (qty × price) for all items | None |
| `calculate_tax` | Compute tax based on subtotal and rate | None |
| `calculate_total` | Compute subtotal + tax | None |
| `detect_error` | Report a calculation error | `error_type` |
| `detect_anomaly` | Report a fraud pattern | `anomaly_type`, `item_index` |
| `flag_invoice` | Flag invoice as fraudulent/clean | `is_fraudulent` |
| `submit` | Submit final answer and end episode | `answer` (optional) |

### Error Types
`subtotal_error`, `tax_mismatch`, `total_error`, `quantity_price_swap`, `missing_item`, `duplicate_charge`

### Anomaly Types
`price_anomaly`, `duplicate_items`, `abnormal_tax`, `round_number_fraud`, `suspicious_vendor`, `quantity_anomaly`

---

## 📊 Observation Space

Each observation includes:

| Field | Type | Description |
|-------|------|-------------|
| `invoice_id` | string | Unique invoice identifier |
| `vendor_name` | string | Vendor/supplier name |
| `items` | list | Line items (name, quantity, unit_price) |
| `tax_percent` | float | Stated tax percentage |
| `total_given` | float | Invoice's claimed total |
| `current_task` | string | Active task name |
| `action_history` | list | Previous actions and rewards |
| `computed_values` | dict | Intermediate calculations |
| `explanation` | string | Human-readable feedback |
| `confidence_hint` | float | Progress confidence (0-1) |
| `step_number` | int | Current step |
| `max_steps` | int | Maximum allowed steps |
| `done` | bool | Whether episode ended |
| `reward` | float | Reward from last action |

---

## 📋 Tasks

### Task 1: Basic Validation (Easy)
- **Objective**: Verify invoice total is mathematically correct
- **Max Steps**: 5
- **Workflow**: `calculate_subtotal → calculate_tax → calculate_total → submit`
- **Scoring**: Subtotal (+0.30) + Tax (+0.30) + Total (+0.40)

### Task 2: Error Detection (Medium)
- **Objective**: Find and classify calculation errors
- **Max Steps**: 8
- **Error Types**: subtotal\_error, tax\_mismatch, total\_error, quantity\_price\_swap
- **Scoring**: Detection accuracy (0.40) + Classification (0.20) + No false positives (0.10) + Computation (0.10) + Submission (0.20)

### Task 3: Anomaly Detection (Hard)
- **Objective**: Detect fraud patterns and flag suspicious invoices
- **Max Steps**: 10
- **Anomaly Types**: price\_anomaly, duplicate\_items, abnormal\_tax, round\_number\_fraud
- **Scoring**: Detection (0.35) + Classification (0.15) + False positive penalty (-0.15 each) + Flag accuracy (0.20) + Submission (0.15) + Computation (0.15)

---

## 🏆 Reward Design

Rewards are **dense** (not sparse) — the agent gets feedback at every step:

| Action Result | Reward |
|--------------|--------|
| Correct subtotal | +0.30 |
| Correct tax | +0.30 |
| Compute total | +0.10 |
| Correct error detection | +0.25 |
| Correct anomaly detection | +0.20 |
| Correct flag | +0.15 |
| Submit (graded) | +0.00 to +0.40 |
| Wrong/invalid action | -0.10 |
| Repeated useless action | -0.05 (escalating) |
| False positive | -0.10 to -0.15 |

All final scores are clamped to **[0.0, 1.0]**.

---

## 🚀 Setup & Installation

### Local Development

```bash
# Clone and enter directory
cd invoice_env

# Install dependencies
pip install -r requirements.txt

# Run server (local dev)
uvicorn server.app:app --host 0.0.0.0 --port 7860

# Run tests
pytest tests/ -v
```

### Docker

```bash
# Build
docker build -t invoice-env .

# Run
docker run -p 7860:7860 invoice-env

# Verify
curl http://localhost:7860/health
```

### Run Inference

```bash
# Set environment variables
export API_BASE_URL="https://api-inference.huggingface.co/v1"
export MODEL_NAME="meta-llama/Llama-3-8B-Instruct"
export HF_TOKEN="your_token_here"
export ENV_BASE_URL="http://localhost:7860"

# Run
python inference.py
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/reset` | POST | Reset environment (accepts `task_name`, `seed`) |
| `/step` | POST | Execute action (accepts `action` dict) |
| `/state` | GET | Get internal state |
| `/schema` | GET | Get Action/Observation/State JSON schemas |
| `/tasks` | GET | List available tasks |
| `/score` | GET | Get final episode score |

---

## 📈 Baseline Scores

Scores achieved by the heuristic fallback agent (no LLM):

| Task | Baseline Score | Steps Used |
|------|---------------|------------|
| Basic Validation | ~0.95 | 4 |
| Error Detection | ~0.60 | 5-7 |
| Anomaly Detection | ~0.50 | 6-9 |

With an LLM agent (GPT-4 class), expected scores:

| Task | Expected Score | Steps Used |
|------|---------------|------------|
| Basic Validation | ~1.00 | 4 |
| Error Detection | ~0.85 | 5-6 |
| Anomaly Detection | ~0.75 | 6-8 |

---

## ⚙️ Resource Requirements

- **CPU**: 2 vCPU (sufficient)
- **RAM**: < 256MB (lightweight — no ML models)
- **Disk**: < 50MB
- **No external datasets** — all invoices generated synthetically

---

## 📜 License

MIT License
