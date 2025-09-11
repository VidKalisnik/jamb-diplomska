import gymnasium as gym
from gymnasium import spaces
import numpy as np

class BetterObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.original_observation_space = env.observation_space

        self.observation_space = spaces.Dict({
            "dice_count": spaces.Box(low=0, high=5, shape=(6,), dtype=np.int8),
            "roll_number": spaces.Discrete(4),
            "available_categories": spaces.Box(low=0, high=1, shape=(4, 13), dtype=np.float32),
            "upper_sums": spaces.Box(low=0, high=105, shape=(4,), dtype=np.float32),
            "ones": spaces.Box(low=-1, high=5, shape=(4,), dtype=np.float32),
            "max_scores": spaces.Box(low=-1, high=30, shape=(4,), dtype=np.float32),  # Changed from "max" to "max_scores"
            "min_scores": spaces.Box(low=-1, high=30, shape=(4,), dtype=np.float32),  # Changed from "min" to "min_scores"
            "possible_scores": spaces.Box(low=-1, high=100, shape=(4, 13), dtype=np.float32)
        })

    def observation(self, obs):
        
        new_obs = {
            "dice_count": obs['dice_count'],
            "roll_number": obs['roll_number'],
        }

        available_categories = (obs['possible_scores'] != -1).astype(np.float32)

        new_obs['available_categories'] = available_categories

        upper_sums = np.zeros((4,), dtype=np.float32)
        ones = np.zeros((4,), dtype=np.float32)
        max_scores = np.zeros((4,), dtype=np.float32)
        min_scores = np.zeros((4,), dtype=np.float32)


        scorecards = np.array(obs['scorecards'], dtype=np.float32)

        # Extract the first column for 'ones'
        ones[:] = scorecards[:, 0]

        # Add the values from index 0 to 5 (inclusive) to 'upper_sums' where the category is not -1
        upper_sums[:] = np.sum(np.where(scorecards[:, 0:6] != -1, scorecards[:, 0:6], 0), axis=1)

        # Extract the 7th column for 'max_scores'
        max_scores[:] = scorecards[:, 6]

        # Extract the 8th column for 'min_scores'
        min_scores[:] = scorecards[:, 7]

        new_obs['upper_sums'] = upper_sums
        new_obs['ones'] = ones
        new_obs['max_scores'] = max_scores
        new_obs['min_scores'] = min_scores

        new_obs['possible_scores'] = obs['possible_scores']

        return new_obs

    def _get_obs(self):
        return self.observation(self.env._get_obs())