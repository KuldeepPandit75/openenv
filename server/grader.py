"""
Grader module for hospital_env tasks.
Follows the exact pattern used by passing submissions:
  - grade_task_1(env), grade_task_2(env), grade_task_3(env)
  - get_grader(task_id) -> grader function
"""
from server.hospital_env_environment import HospitalEnv, GLOBAL_ENV_STORE


def grade_task_1(env: HospitalEnv) -> float:
    """
    Grade Task 1 (easy): Low acuity hospital management.
    Score is based on cumulative reward quality — strict (0, 1).
    """
    return env.get_episode_score()


def grade_task_2(env: HospitalEnv) -> float:
    """
    Grade Task 2 (medium): Moderate surge hospital management.
    Score is based on cumulative reward quality — strict (0, 1).
    """
    return env.get_episode_score()


def grade_task_3(env: HospitalEnv) -> float:
    """
    Grade Task 3 (hard): Critical load hospital management.
    Score is based on cumulative reward quality — strict (0, 1).
    """
    return env.get_episode_score()


def get_grader(task_id: str):
    """Return the grader function for a given task_id."""
    return {
        "task1": grade_task_1,
        "task2": grade_task_2,
        "task3": grade_task_3,
        # Support short-form IDs too
        "t1": grade_task_1,
        "t2": grade_task_2,
        "t3": grade_task_3,
    }.get(task_id)
