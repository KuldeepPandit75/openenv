from uuid import uuid4
import random
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from models import HospitalAction, HospitalObservation
except ImportError:
    from ..models import HospitalAction, HospitalObservation

# Global episode store: episode_id -> HospitalEnv instance
# Used by the /grader/{episode_id} endpoint
GLOBAL_ENV_STORE: dict = {}

# Task seed mapping for reproducible grading
TASK_SEEDS = {
    "task1": 42,
    "task2": 99,
    "task3": 7,
}


def _rule_based_action(obs: tuple) -> int:
    """Deterministic policy used for fallback grading."""
    (
        waiting_critical, waiting_serious, waiting_normal, _,
        icu_beds_occupied, general_beds_occupied,
        doctors_available, doctors_on_duty, doctor_fatigue,
        nurses_available, nurse_fatigue, incoming_surge,
        time_of_day, infection_risk, equipment_status, icu_ratio
    ) = obs
    if doctor_fatigue > 0.6 and doctors_on_duty > 1:
        return 7
    if nurse_fatigue > 0.6 and nurses_available > 1:
        return 9
    if infection_risk > 0.5 and nurses_available > 0:
        return 10
    if waiting_critical > 0:
        if icu_beds_occupied < 5 and doctors_on_duty > 0:
            return 0
        elif general_beds_occupied < 15 and doctors_on_duty > 0:
            return 1
    if waiting_serious > 0 and general_beds_occupied < 15 and doctors_on_duty > 0:
        return 2
    if waiting_normal > 0 and general_beds_occupied < 15 and doctors_on_duty > 0:
        return 3
    if icu_beds_occupied >= 5 or (icu_beds_occupied > 0 and waiting_critical == 0):
        return 4
    if general_beds_occupied >= 15:
        return 5
    if doctors_on_duty < 4:
        return 6
    if nurses_available < 6:
        return 8
    return 11

class HospitalEnv(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, seed=None, task_id=None):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.random = random.Random(seed)
        self.max_steps = 50
        self.task_id = task_id or "task1"
        self.goal = "Maximize patient survival over 50 steps and maintain hospital stability without overload."
        self._rewards_history: list = []
        self._init_state()

    def _init_state(self):
        self.waiting_critical       = 0
        self.waiting_serious        = 0
        self.waiting_normal         = 0
        self.icu_beds_occupied      = 0
        self.icu_beds_total         = 5
        self.general_beds_occupied  = 0
        self.general_beds_total     = 15
        self.doctors_available      = 4
        self.doctors_on_duty        = 4
        self.doctor_fatigue         = 0.0
        self.nurses_available       = 6
        self.nurse_fatigue          = 0.0
        self.incoming_surge         = 0
        self.time_of_day            = 0
        self.infection_risk         = 0.0
        self.equipment_status       = 1.0

    def reset(self) -> HospitalObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._rewards_history = []
        self._init_state()
        # Register in global store for grader access
        GLOBAL_ENV_STORE[self._state.episode_id] = self
        return HospitalObservation(
            state=self._get_state(),
            reward=0.0,
            done=False,
            metadata={"step": 0, "goal": self.goal, "episode_id": self._state.episode_id, "task_id": self.task_id}
        )

    def _get_state(self):
        return (
            float(self.waiting_critical),
            float(self.waiting_serious),
            float(self.waiting_normal),
            float(0),                          # waiting_time_critical disabled
            float(self.icu_beds_occupied),
            float(self.general_beds_occupied),
            float(self.doctors_available),
            float(self.doctors_on_duty),
            float(self.doctor_fatigue),
            float(self.nurses_available),
            float(self.nurse_fatigue),
            float(self.incoming_surge),
            float(self.time_of_day),
            float(self.infection_risk),
            float(self.equipment_status),
            float(self.icu_beds_occupied / self.icu_beds_total if self.icu_beds_total else 0)
        )

    def step(self, action: HospitalAction) -> HospitalObservation:
        self._state.step_count += 1
        act = action.action

        reward = 0.0
        patients_treated = 0
        tasks_assigned   = 0
        doctors_on_break = 0
        nurses_on_break  = 0
        sanitizing       = False

        # ── ACTIONS ──────────────────────────────────────────

        if act == 0:  # admit_critical_to_icu
            if self.waiting_critical > 0 and self.icu_beds_occupied < self.icu_beds_total and self.doctors_on_duty > 0:
                self.waiting_critical  -= 1
                self.icu_beds_occupied += 1
                patients_treated += 1
                tasks_assigned   += 1
                reward += 30  # High reward for saving critical
            else:
                if self.waiting_critical == 0:
                    reward -= 5  # No patient
                elif self.icu_beds_occupied >= self.icu_beds_total:
                    reward -= 10 # Overcrowding ICU
                elif self.doctors_on_duty == 0:
                    reward -= 5  # No staff

        elif act == 1:  # admit_critical_to_general
            if self.waiting_critical > 0 and self.general_beds_occupied < self.general_beds_total and self.doctors_on_duty > 0:
                self.waiting_critical      -= 1
                self.general_beds_occupied += 1
                patients_treated += 1
                tasks_assigned   += 1
                reward += 10  # Acceptable fallback
            else:
                reward -= 5

        elif act == 2:  # admit_serious_to_general
            if self.waiting_serious > 0 and self.general_beds_occupied < self.general_beds_total and self.doctors_on_duty > 0:
                self.waiting_serious       -= 1
                self.general_beds_occupied += 1
                patients_treated += 1
                tasks_assigned   += 1
                reward += 15
            else:
                reward -= 5

        elif act == 3:  # admit_normal_to_general
            if self.waiting_normal > 0 and self.general_beds_occupied < self.general_beds_total and self.doctors_on_duty > 0:
                self.waiting_normal        -= 1
                self.general_beds_occupied += 1
                patients_treated += 1
                tasks_assigned   += 1
                reward += 10
            else:
                reward -= 5

        elif act == 4:  # discharge_icu
            if self.icu_beds_occupied > 0:
                discharged = min(2, self.icu_beds_occupied)
                self.icu_beds_occupied -= discharged
                reward += 5 * discharged # Efficient resource usage
            else:
                reward -= 5

        elif act == 5:  # discharge_general
            if self.general_beds_occupied > 0:
                discharged = min(3, self.general_beds_occupied)
                self.general_beds_occupied -= discharged
                reward += 3 * discharged # Efficient resource usage
            else:
                reward -= 5

        elif act == 6:  # call_extra_doctor
            if self.doctors_on_duty < 8:
                self.doctors_on_duty   += 1
                self.doctors_available += 1
                reward += 5
            else:
                reward -= 5 # Can't call more

        elif act == 7:  # send_doctor_on_break
            if self.doctors_on_duty > 1:
                doctors_on_break += 1
                self.doctors_on_duty -= 1
                if self.doctor_fatigue > 0.5:
                    reward += 10
                else:
                    reward -= 2
            else:
                reward -= 5 # Can't leave ward empty

        elif act == 8:  # call_extra_nurse
            if self.nurses_available < 10:
                self.nurses_available += 1
                reward += 5
            else:
                reward -= 5

        elif act == 9:  # send_nurse_on_break
            if self.nurses_available > 1:
                nurses_on_break += 1
                if self.nurse_fatigue > 0.5:
                    reward += 10
                else:
                    reward -= 2
            else:
                reward -= 5

        elif act == 10:  # sanitize_ward
            if self.nurses_available > 0:
                sanitizing     = True
                tasks_assigned += 1
                self.equipment_status = min(1.0, self.equipment_status + 0.1)
                reward += 5 if self.infection_risk > 0.3 else 1
            else:
                reward -= 5

        elif act == 11:  # do_nothing
            total_waiting = self.waiting_critical + self.waiting_serious + self.waiting_normal
            beds_free     = self.general_beds_total - self.general_beds_occupied
            if total_waiting > 0 and beds_free > 0:
                reward -= 10 # severely punishing idle steps when work is available
            else:
                reward += 1  # Fine to idle if no patients or no beds

        else:
            reward -= 10 # Invalid action

        # ── DYNAMICS ─────────────────────────────────────────

        # Surge (every 15 steps only)
        if self._state.step_count % 15 == 0:
            self.incoming_surge = 1
        else:
            self.incoming_surge = 0

        # Patient arrivals
        if self.incoming_surge == 1:
            self.waiting_critical += self.random.randint(1, 4)
            self.waiting_serious  += self.random.randint(1, 3)
            self.waiting_normal   += self.random.randint(0, 5)
        else:
            self.waiting_critical += 1 if self.random.random() < 0.1 else 0
            self.waiting_serious  += 1 if self.random.random() < 0.2 else 0
            self.waiting_normal   += 1 if self.random.random() < 0.3 else 0

        # Cap queues
        self.waiting_critical = min(15, self.waiting_critical)
        self.waiting_serious  = min(15, self.waiting_serious)
        self.waiting_normal   = min(20, self.waiting_normal)

        # Fatigue dynamics
        if patients_treated > 0:
            self.doctor_fatigue += 0.05 * patients_treated
        else:
            self.doctor_fatigue -= 0.01
            
        if tasks_assigned > 0:
            self.nurse_fatigue  += 0.04 * tasks_assigned
        else:
            self.nurse_fatigue  -= 0.01

        self.doctor_fatigue -= 0.1 * doctors_on_break
        self.doctor_fatigue  = max(0.0, min(1.0, self.doctor_fatigue))
        self.nurse_fatigue  -= 0.1 * nurses_on_break
        self.nurse_fatigue   = max(0.0, min(1.0, self.nurse_fatigue))

        # Infection risk
        icu_ratio = self.icu_beds_occupied / self.icu_beds_total if self.icu_beds_total > 0 else 0
        self.infection_risk += 0.01 * icu_ratio
        self.infection_risk -= 0.1 if sanitizing else 0
        self.infection_risk  = max(0.0, min(1.0, self.infection_risk))

        # Equipment limits
        self.equipment_status -= 0.005
        self.equipment_status  = max(0.3, min(1.0, self.equipment_status))

        # ── STEP PENALTIES ────────────────────────────────────

        reward -= 1.0 * self.waiting_critical
        reward -= 0.5 * self.waiting_serious
        reward -= 0.1 * self.waiting_normal

        if self.doctor_fatigue > 0.8:
            reward -= 5.0

        if self.infection_risk > 0.8:
            reward -= 5.0

        done = self._state.step_count >= self.max_steps

        self._rewards_history.append(reward)

        return HospitalObservation(
            state=self._get_state(),
            reward=reward,
            done=done,
            metadata={"step": self._state.step_count, "goal": self.goal, "episode_id": self._state.episode_id}
        )

    def get_episode_rewards(self) -> list:
        """Return the rewards history for the current episode."""
        return list(self._rewards_history)

    def get_episode_score(self) -> float:
        """Compute a normalized score from rewards history, strictly between 0 and 1."""
        rewards = self._rewards_history
        if not rewards:
            return 0.5
        total = sum(rewards)
        min_r = min(rewards)
        max_r = max(rewards)
        range_r = max(max_r - min_r, 1e-6)
        raw = (total - min_r) / range_r
        return round(min(max(float(raw), 0.01), 0.99), 4)

    @property
    def state(self) -> State:
        return self._state