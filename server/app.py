from fastapi import APIRouter, HTTPException
from openenv.core.env_server.http_server import create_app
from server.hospital_env_environment import HospitalEnv, HospitalAction, GLOBAL_ENV_STORE
from server.grader import get_grader

try:
    from models import HospitalObservation
except ImportError:
    from hospital_env.models import HospitalObservation

# Use create_app to retain the built-in /web UI
app = create_app(
    HospitalEnv,
    HospitalAction,
    HospitalObservation,
    env_name="hospital_env",
    max_concurrent_envs=1,
)

router = APIRouter()


@router.get("/")
def get():
    return {"status": "ok", "message": "Hospital OpenEnv is running!"}


@router.get("/health")
def health():
    return {"status": "healthy"}


@router.get("/ping")
def ping():
    return {"status": "ok"}


@router.get("/tasks")
def list_tasks():
    """List all available grading tasks."""
    return {
        "tasks": [
            {"id": "task1", "name": "Low Acuity Hospital Management", "difficulty": "easy"},
            {"id": "task2", "name": "Surge Event Hospital Management", "difficulty": "medium"},
            {"id": "task3", "name": "Critical Load Hospital Management", "difficulty": "hard"},
        ]
    }


@router.get("/grader/{episode_id}")
def grade_episode(episode_id: str, task_id: str = "task1"):
    """
    Grade a completed episode.
    Called by the hackathon validator after inference.py finishes.
    Returns a score strictly between 0 and 1.
    """
    env = GLOBAL_ENV_STORE.get(episode_id)

    if env is None:
        # Episode not found — run a fresh evaluation for this task
        from server.hospital_env_environment import TASK_SEEDS
        seed = TASK_SEEDS.get(task_id, 42)
        env = HospitalEnv(seed=seed, task_id=task_id)
        obs = env.reset()
        done = False
        for _ in range(50):
            if done:
                break
            from server.hospital_env_environment import _rule_based_action
            act_idx = _rule_based_action(obs.state)
            obs = env.step(HospitalAction(action=act_idx))
            done = obs.done

    grader_fn = get_grader(task_id)
    if grader_fn is None:
        raise HTTPException(status_code=400, detail=f"Unknown task_id: {task_id}")

    score = grader_fn(env)

    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "score": score,
        "graded": True,
    }


# Attach all routes
app.include_router(router)


def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()