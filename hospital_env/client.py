# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hospital Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import HospitalAction, HospitalObservation


class HospitalEnv(
    EnvClient[HospitalAction, HospitalObservation, State]
):
    """
    Client for the Hospital Env Environment.
    """

    def _step_payload(self, action: HospitalAction) -> Dict:
        """
        Convert HospitalAction to JSON payload for step message.
        """
        return {
            "action": action.action,
        }

    def _parse_result(self, payload: Dict) -> StepResult[HospitalObservation]:
        """
        Parse server response into StepResult[HospitalObservation].
        """
        obs_data = payload.get("observation", {})
        
        # openenv's server response places the inner Observation properties under `observation` key
        observation = HospitalObservation(
            state=obs_data.get("state", (0, 0, 0, 0, 0)),
            reward=obs_data.get("reward", 0.0),
            done=obs_data.get("done", False),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
