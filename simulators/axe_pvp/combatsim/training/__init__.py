"""The training layer on top of the physics: rewards, trackers, fight phases, strategy letters and a fast environment.

The physics package (combatsim) never imports this one. See TRAINING.md at the root of the repository.
"""

from .env import SimVecEnv, sim_env
from .fast import FastSimVecEnv
from .reward import WEIGHTS
from .strategies import FAMILIES, Variant

__all__ = ["FAMILIES", "FastSimVecEnv", "SimVecEnv", "Variant", "WEIGHTS", "sim_env"]
