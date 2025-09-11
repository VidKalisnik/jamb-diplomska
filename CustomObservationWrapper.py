import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CustomObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env, scorecard=None, component=None, action_mask=False):
        super().__init__(env)
        self.original_observation_space = env.observation_space
        self.observation_space = self.original_observation_space
        self.action_mask = action_mask

        if scorecard is None or component is None:
            self.mode = 'original'
        else:
            self.mode = 'custom'
            self.switch_mode('custom', scorecard, component)

    def switch_mode(self, mode, scorecard=None, component=None):
        """Switch observation mode. Mode can be 'original' or 'custom'."""
        self.mode = mode
        if mode == 'original':
            self.observation_space = self.original_observation_space
            self.scorecard = None
            self.component = None
        elif mode == 'custom':
            self.scorecard = scorecard
            self.component = component
            self.observation_space = self._create_custom_space()
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _create_custom_space(self):
        """Create custom observation space based on component."""
        if not isinstance(self.original_observation_space, spaces.Dict):
            return self.original_observation_space

        new_spaces = {}
        for key, space in self.original_observation_space.spaces.items():
            if key in ['dice_count', 'roll_number']:
                new_spaces[key] = space

            if self.action_mask and key == "action_mask":
                new_spaces["action_mask"] = space

        new_spaces["number_of_available_fields"] = spaces.Box(low=0, high=52, shape=(1,), dtype=np.int8)

        # Set shape based on component
        if self.component == "upper":
            shape = (6,)
        elif self.component == "lower":
            shape = (5,)
        elif self.component == "maxmin":
            shape = (3,)
        else:
            shape = (6,)  # default

        new_spaces["scorecards"] = spaces.Box(low=-1, high=100, shape=shape, dtype=np.int16)
        new_spaces["possible_scores"] = spaces.Box(low=-1, high=100, shape=shape, dtype=np.int16)

        return spaces.Dict(new_spaces)

    def observation(self, obs):
        """Return observation based on current mode."""
        if self.mode == 'original':
            return obs
        elif self.mode == 'custom' and self.scorecard and self.component:
            return self._modify_observation(obs)
        else:
            return obs

    def _get_obs(self):
        """Get the current observation."""
        if self.mode == 'original':
            return self.env._get_obs()
        elif self.mode == 'custom' and self.scorecard and self.component:
            return self._modify_observation(self.env._get_obs())
        else:
            return self.env._get_obs()

    def _modify_observation(self, obs):
        """Create custom observation based on scorecard and component."""
        new_obs = {
            "dice_count": obs["dice_count"],
            "roll_number": obs["roll_number"],
            "scorecards": [],
            "possible_scores": []
        }

        if self.action_mask:
            new_obs["action_mask"] = obs["action_mask"]

        # Count available fields
        scorecards_array = np.array(obs["scorecards"])
        new_obs["number_of_available_fields"] = np.array([np.sum(scorecards_array == -1)], dtype=np.int8)

        # Get indices
        scorecard_idx = {"down": 0, "up": 1, "free": 2, "choose": 3}.get(self.scorecard, 0)
        component_idxes = {"upper": [0,1,2,3,4,5], "lower": [8,9,10,11,12], "maxmin": [0,6,7]}.get(self.component, [])

        # Extract relevant data
        for cat_idx in component_idxes:
            new_obs["scorecards"].append(obs["scorecards"][scorecard_idx][cat_idx])
            new_obs["possible_scores"].append(obs["possible_scores"][scorecard_idx][cat_idx])

        # Convert to arrays
        new_obs["scorecards"] = np.array(new_obs["scorecards"], dtype=np.int16)
        new_obs["possible_scores"] = np.array(new_obs["possible_scores"], dtype=np.int16)

        return new_obs