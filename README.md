---
title: Hospital Env Environment Server
emoji: 🏥
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - hospital-simulation
  - fastapi
---

# 🏥 Hospital Management OpenEnv

> A reinforcement learning environment for hospital resource management — built on the [OpenEnv](https://github.com/meta-pytorch/openenv) framework for the Meta PyTorch × Scaler Hackathon.

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compatible-blue)](https://github.com/meta-pytorch/openenv)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)](https://fastapi.tiangolo.com)
[![HF Space](https://img.shields.io/badge/🤗%20HuggingFace-Space-yellow)](https://huggingface.co/spaces/kuldeepkpandit/hospital_openenv)

---

## 🎯 Overview

The **Hospital Management OpenEnv** is a fully functional reinforcement learning environment where an AI agent must intelligently manage a hospital over 50 time steps. The agent controls patient admissions, staff scheduling, infection control, and resource allocation — all under realistic constraints and dynamic patient surges.

The agent earns rewards for correctly triaging patients, maintaining staff wellness, and keeping the hospital operational. Poor decisions (ignoring critical patients, overstressing staff, allowing infection outbreaks) result in penalties.

---

## 🧠 State Space (16 Dimensions)

| Index | Dimension | Description |
|-------|-----------|-------------|
| 0 | `waiting_critical` | Critical patients in queue |
| 1 | `waiting_serious` | Serious patients in queue |
| 2 | `waiting_normal` | Normal patients in queue |
| 3 | *(reserved)* | Waiting time critical (disabled) |
| 4 | `icu_beds_occupied` | ICU beds in use (max 5) |
| 5 | `general_beds_occupied` | General ward beds in use (max 15) |
| 6 | `doctors_available` | Available doctors |
| 7 | `doctors_on_duty` | Doctors actively working |
| 8 | `doctor_fatigue` | Doctor fatigue level (0–1) |
| 9 | `nurses_available` | Available nurses |
| 10 | `nurse_fatigue` | Nurse fatigue level (0–1) |
| 11 | `incoming_surge` | Patient surge indicator (0 or 1) |
| 12 | `time_of_day` | Current step count |
| 13 | `infection_risk` | Ward infection risk (0–1) |
| 14 | `equipment_status` | Equipment operational status (0–1) |
| 15 | `icu_ratio` | ICU occupancy ratio |

---

## ⚡ Action Space (12 Discrete Actions)

| ID | Action | Reward |
|----|--------|--------|
| 0 | Admit critical patient to ICU | +30 |
| 1 | Admit critical patient to General ward | +10 |
| 2 | Admit serious patient to General ward | +15 |
| 3 | Admit normal patient to General ward | +10 |
| 4 | Discharge from ICU | +5 per patient |
| 5 | Discharge from General ward | +3 per patient |
| 6 | Hire extra doctor | +5 |
| 7 | Send doctor on break | +10 (if fatigued) |
| 8 | Hire extra nurse | +5 |
| 9 | Send nurse on break | +10 (if fatigued) |
| 10 | Sanitize ward | +5 (if high infection risk) |
| 11 | Do nothing | +1 (if idle) / -10 (if avoidable) |

---

## 🏆 Tasks

Three graded tasks of increasing difficulty are provided:

| Task | Difficulty | Seed | Description |
|------|-----------|------|-------------|
| `task1` | 🟢 Easy | 42 | Low patient acuity, calm conditions |
| `task2` | 🟡 Medium | 99 | Moderate surges, staff fatigue challenges |
| `task3` | 🔴 Hard | 7 | High critical load, infection risk, limited resources |

Each task runs for **50 steps**. Scores are normalized strictly between `(0.0, 1.0)`.

---

## 🚀 Quick Start

### Option 1: Connect to Deployed Space

```python
from client import HospitalEnv
from models import HospitalAction

# Connect to the Hugging Face Space
env = HospitalEnv(base_url="https://kuldeepkpandit-hospital-openenv.hf.space")

obs = env.reset()
print(f"Initial state: {obs.observation.state}")

result = env.step(HospitalAction(action=0))  # Admit critical patient to ICU
print(f"Reward: {result.reward}")
```

### Option 2: Run Locally

```bash
# Clone the repository
git clone https://huggingface.co/spaces/kuldeepkpandit/hospital_openenv
cd hospital_openenv

# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn server.app:app --reload --port 7860
```

Then open `http://localhost:7860/web` for the interactive UI.

### Option 3: Run Inference Agent

```bash
# Set required environment variables
export API_BASE_URL="https://router.huggingface.co/v1"
export API_KEY="your-hf-token"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"

# Run the LLM-powered agent across all 3 tasks
python inference.py
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/web` | GET | Interactive web UI for exploring the environment |
| `/docs` | GET | Full OpenAPI / Swagger documentation |
| `/reset` | POST | Start a new episode |
| `/step` | POST | Submit an action and receive observation |
| `/state` | GET | Get the current environment state |
| `/health` | GET | Container health check |
| `/schema` | GET | Action and observation schemas |
| `/grader/{episode_id}` | GET | Grade a completed episode |
| `/tasks` | GET | List all available tasks |

---

## 🤖 Inference Agent

The included `inference.py` runs an LLM-powered agent using the hackathon's LiteLLM proxy. It:

1. Reads `API_BASE_URL` and `API_KEY` from environment variables
2. Runs 3 full task episodes (`task1` → `task2` → `task3`)
3. Makes real LLM calls via the OpenAI-compatible proxy on every step
4. Falls back to a deterministic rule-based policy if the LLM fails
5. Emits structured `[START]` / `[STEP]` / `[END]` logs for the grader

```python
# Structured logging format
[START] task=task1 env=hospital_env model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action=0 reward=30.00 done=false error=null
[END] success=true steps=50 score=0.742 rewards=30.00,15.00,...
```

---

## 📁 Project Structure

```
hospital_openenv/
├── README.md                        # This file
├── openenv.yaml                     # OpenEnv manifest (tasks + grader config)
├── pyproject.toml                   # Project metadata and dependencies
├── uv.lock                          # Locked dependency tree
├── requirements.txt                 # Pip-compatible dependencies
├── Dockerfile                       # Container image definition
├── inference.py                     # LLM agent — runs all 3 tasks
├── client.py                        # HospitalEnv client for remote connection
├── models.py                        # HospitalAction + HospitalObservation models
└── server/
    ├── __init__.py                  # Server module exports
    ├── app.py                       # FastAPI app (endpoints + grader route)
    ├── grader.py                    # Task grader functions (grade_task_1/2/3)
    └── hospital_env_environment.py  # Core RL environment logic
```

---

## 🔬 Reward Design

The reward structure balances patient care, staff wellness, and operational efficiency:

```
Per step:
  - Waiting critical patients:  -1.0 each
  - Waiting serious patients:   -0.5 each
  - Waiting normal patients:    -0.1 each
  - Doctor fatigue > 0.8:       -5.0
  - Infection risk > 0.8:       -5.0

Patient surges occur every 15 steps, adding 1–4 critical, 1–3 serious, 0–5 normal patients.
```

---

## 🛠️ Development

### Run Tests Locally

```bash
# Verify environment logic
python -c "
from server.hospital_env_environment import HospitalEnv, HospitalAction
env = HospitalEnv(seed=42, task_id='task1')
obs = env.reset()
for _ in range(50):
    obs = env.step(HospitalAction(action=0))
print('Score:', env.get_episode_score())
"
```

### Deploy to Hugging Face

```bash
# Authenticate and push
$env:PYTHONUTF8=1; openenv push --repo-id kuldeepkpandit/hospital_openenv
```

---

## 📜 License

This project is submitted as part of the **Meta PyTorch × Scaler OpenEnv Hackathon**.

---

*Built with ❤️ using [OpenEnv](https://github.com/meta-pytorch/openenv) · [FastAPI](https://fastapi.tiangolo.com) · [Hugging Face Spaces](https://huggingface.co/spaces)*
