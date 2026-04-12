# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Hospital Env Environment.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field
from typing import Tuple


class HospitalAction(Action):
    """Action for the Hospital Env environment."""

    action: int = Field(..., description="0-11: Various hospital management actions")


class HospitalObservation(Observation):
    """Observation from the Hospital Env environment."""

    state: Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, float] = Field(..., description="Tuple of 16 state variables")
    reward: float = Field(default=0.0)
    done: bool = Field(default=False)
