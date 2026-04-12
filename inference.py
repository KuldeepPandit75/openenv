"""
Baseline Inference Script for Hospital OpenEnv Environment.

Requires HF_TOKEN, API_BASE_URL, and MODEL_NAME environment variables to be set before running.

DO NOT hardcode API keys in this file.
"""
import os
import re
import time
from typing import List, Optional
from openai import OpenAI, RateLimitError, APIError

# Load .env file automatically if present (safe — doesn't override existing env vars)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ============================================================
# SECURITY: API key is ONLY read from environment variables.
# ============================================================
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
# Optional - if you use from_docker_image():
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

openai_client = OpenAI(
    api_key=API_KEY,
    base_url=API_BASE_URL,
)

TASK_NAME = os.getenv("TASK_NAME", "hospital_management")
BENCHMARK = os.getenv("BENCHMARK", "hospital_env")
MAX_STEPS = 50

SYSTEM_PROMPT = """You are a Hospital Management AI Agent.
Your goal is to efficiently manage hospital resources: admit patients, manage staff, and prevent infection outbreaks.

You will receive the current state of the hospital and must respond with EXACTLY one integer — no other text.

Actions available:
0: Admit Critical patient to ICU
1: Admit Critical patient to General ward
2: Admit Serious patient to General ward
3: Admit Normal patient to General ward
4: Discharge from ICU
5: Discharge from General ward
6: Hire Doctor
7: Send Doctor on break
8: Hire Nurse
9: Send Nurse on break
10: Sanitize Ward
11: Do Nothing

Rules:
1. Prioritize critical patients first.
2. Manage staff fatigue — send to break if fatigue > 0.6.
3. Sanitize when infection risk is high.
4. Free up beds by discharging when wards are full.
Respond ONLY with an integer 0-11.
"""


def get_action(obs: tuple) -> int:
    """
    Deterministic rule-based policy for hospital environment.
    Used as fallback when LLM fails.
    """
    (
        waiting_critical,
        waiting_serious,
        waiting_normal,
        _,
        icu_beds_occupied,
        general_beds_occupied,
        doctors_available,
        doctors_on_duty,
        doctor_fatigue,
        nurses_available,
        nurse_fatigue,
        incoming_surge,
        time_of_day,
        infection_risk,
        equipment_status,
        icu_ratio
    ) = obs

    ICU_TOTAL = 5
    GENERAL_TOTAL = 15

    if doctor_fatigue > 0.6 and doctors_on_duty > 1:
        return 7
    if nurse_fatigue > 0.6 and nurses_available > 1:
        return 9
    if infection_risk > 0.5 and nurses_available > 0:
        return 10
    if waiting_critical > 0:
        if icu_beds_occupied < ICU_TOTAL and doctors_on_duty > 0:
            return 0
        elif general_beds_occupied < GENERAL_TOTAL and doctors_on_duty > 0:
            return 1
    if waiting_serious > 0:
        if general_beds_occupied < GENERAL_TOTAL and doctors_on_duty > 0:
            return 2
    if waiting_normal > 0:
        if general_beds_occupied < GENERAL_TOTAL and doctors_on_duty > 0:
            return 3
    if icu_beds_occupied >= ICU_TOTAL or (icu_beds_occupied > 0 and waiting_critical == 0):
        return 4
    if general_beds_occupied >= GENERAL_TOTAL or (general_beds_occupied > 0 and waiting_critical == 0 and waiting_serious == 0 and waiting_normal == 0):
        return 5
    if doctors_on_duty < 4:
        return 6
    if nurses_available < 6:
        return 8
    if equipment_status < 0.9 and nurses_available > 0:
        return 10
    return 11


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def build_user_prompt(obs: tuple) -> str:
    (
        waiting_critical, waiting_serious, waiting_normal, _,
        icu_beds_occupied, general_beds_occupied,
        doctors_available, doctors_on_duty, doctor_fatigue,
        nurses_available, nurse_fatigue, incoming_surge,
        time_of_day, infection_risk, equipment_status, icu_ratio
    ) = obs

    return f"""=== Hospital State ===
Patient Queues: Critical={waiting_critical}, Serious={waiting_serious}, Normal={waiting_normal}
ICU Beds: {icu_beds_occupied}/5, General Beds: {general_beds_occupied}/15
Staff: Doctors on duty={doctors_on_duty} (fatigue={doctor_fatigue:.2f}), Nurses={nurses_available} (fatigue={nurse_fatigue:.2f})
Infection Risk: {infection_risk:.2f}, Equipment Status: {equipment_status:.2f}, Incoming Surge: {incoming_surge}

Decide your next action (integer 0-11 only):
"""


def call_llm_with_retry(prompt: str, max_retries: int = 3) -> Optional[int]:
    """Call LLM via the hackathon proxy with retry logic."""
    for attempt in range(max_retries):
        try:
            resp = openai_client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=5,
                temperature=0.0,
            )
            raw = resp.choices[0].message.content.strip()
            match = re.search(r'\d+', raw)
            if match:
                action = int(match.group(0))
                if 0 <= action <= 11:
                    return action
        except RateLimitError:
            wait_time = 2 ** attempt
            print(f"[DEBUG] Rate limit hit. Retrying in {wait_time}s...", flush=True)
            time.sleep(wait_time)
        except APIError as e:
            print(f"[DEBUG] API Error on attempt {attempt + 1}: {e}", flush=True)
            time.sleep(1)
        except Exception as e:
            print(f"[DEBUG] LLM Error: {e}", flush=True)
    return None


def main() -> None:
    is_client = False

    if API_BASE_URL:
        from client import HospitalEnv
        from models import HospitalAction
        env = HospitalEnv(base_url=API_BASE_URL)
        is_client = True
    elif LOCAL_IMAGE_NAME:
        from client import HospitalEnv
        from models import HospitalAction
        env = HospitalEnv.from_docker_image(LOCAL_IMAGE_NAME)
        is_client = True
    else:
        from server.hospital_env_environment import HospitalEnv, HospitalAction
        env = HospitalEnv()

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs_obj = env.reset()
        if is_client:
            obs = obs_obj.observation.state
            done = obs_obj.done
        else:
            obs = obs_obj.state
            done = obs_obj.done

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            # Try LLM first, fall back to deterministic rule-based agent
            prompt = build_user_prompt(obs)
            action_idx = call_llm_with_retry(prompt)
            if action_idx is None:
                print(f"[DEBUG] [FALLBACK] Step {step}: using deterministic policy", flush=True)
                action_idx = get_action(obs)

            # Build action object
            if is_client:
                from models import HospitalAction
            else:
                from server.hospital_env_environment import HospitalAction

            act = HospitalAction(action=action_idx)
            obs_obj = env.step(act)

            if is_client:
                obs = obs_obj.observation.state
                reward = obs_obj.reward or 0.0
                done = obs_obj.done
                error = getattr(obs_obj, "error", None)
            else:
                obs = obs_obj.state
                reward = obs_obj.reward or 0.0
                done = obs_obj.done
                error = getattr(obs_obj, "error", None)

            rewards.append(reward)
            steps_taken = step

            log_step(step=step, action=str(action_idx), reward=reward, done=done, error=error)

            if done:
                break

        total = sum(rewards)
        min_r = min(rewards) if rewards else 0
        max_r = max(rewards) if rewards else 1
        range_r = max(max_r - min_r, 1e-6)
        score_val = (total - min_r) / range_r
        score = min(max(score_val, 0.0), 1.0)
        success = score > 0.0

    except Exception as e:
        print(f"[DEBUG] Runtime error: {e}", flush=True)
        score = 0.0
        success = False
    finally:
        if hasattr(env, "close"):
            try:
                env.close()
            except Exception:
                pass
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    main()
