import gymnasium as gym
from typing import Optional, Any, Dict
import numpy as np
from game.Jamb import Jamb
from gymnasium import spaces
import numpy as np
from best_dice_keep import best_dice_keep
import copy
from game.specificScorecards import ChooseScorecard

from game.scorecard import Scorecard

class JambEnv(gym.Env):

    def __init__(self, auto_roll=True) -> None:
        super().__init__()

        self.auto_roll = auto_roll

        self.game = Jamb()

        self.num_categories = 13  # Number of categories in each scorecard
        self.num_scorecards = 4   # down, up, free, choose
        self.max_rolls = 3       # Max rolls per turn


        self.action_space = spaces.Discrete(
            self.num_scorecards*self.num_categories
        )

        # Observation space
        self.observation_space = spaces.Dict({
            "dice_count": spaces.Box(low=0, high=5, shape=(6,), dtype=np.int8),
            "scorecards": spaces.Box(low=-1, high=100, shape=(self.num_scorecards, self.num_categories), dtype=np.int16),
            "possible_scores": spaces.Box(low=-1, high=100, shape=(self.num_scorecards, self.num_categories), dtype=np.int16),
            #"choose_locked": spaces.Discrete(self.num_categories + 1),  # -1 if not chosen, else index of chosen category
            "roll_number": spaces.Discrete(self.max_rolls + 1),  # Current roll number (0 to max_rolls)
            "upper_section_score": spaces.Box(low=0, high=135, shape=(4,), dtype=np.int16),
            "max_min_score": spaces.Box(low=0, high=150, shape=(4,), dtype=np.int16),
            "lower_section_score": spaces.Box(low=0, high=500, shape=(4,), dtype=np.int16)
        })

        self.done = False
        self.choose_locked = False  # Whether a category has been chosen in 'choose' scorecard
 
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.game.reset()
        self.choose_locked = False
        return self._get_obs(), {}
    
    def step(self, action: Any):
        reward = 0
        done = False
        info = {}
        truncated = False

        scorecard_name, category_name, scorecard_idx, category_idx = self._transform_action(action)

        if self.game.dice.roll_count == 1 and scorecard_name == "choose" and not self.choose_locked:
            choose_sc = self.game.scorecards["choose"]
            if choose_sc._chosen is not None:
                # Already chosen a category, cannot choose again 
                raise ValueError("Category already chosen in 'choose' scorecard.")
            else:
                self.game.scorecards["choose"].select(category_name, self.game.dice)
                self.choose_locked = True

                if self.auto_roll:
                    dice_count = self._get_obs()["dice_count"]
                    keep = best_dice_keep(dice_count.tolist(), category_idx)
                    self.game.roll(keep)

                    dice_count = self._get_obs()["dice_count"]
                    keep = best_dice_keep(dice_count.tolist(), category_idx)
                    self.game.roll(keep)

                    score = self.game.scorecards[scorecard_name].fill(category_name, self.game.dice)
                    self.choose_locked = False  # Reset choose lock after scoring


        elif self.game.dice.roll_count < self.max_rolls:
            if self.auto_roll:
                dice_count = self._get_obs()["dice_count"]
                keep = best_dice_keep(dice_count.tolist(), category_idx)
                self.game.roll(keep)
            else:
                raise ValueError("Cannot fill a category before max rolls unless auto_roll is enabled.")
        elif self.game.dice.roll_count == self.max_rolls:
            # Must fill a category
            try:
                score = self.game.scorecards[scorecard_name].fill(category_name, self.game.dice)
    
                if scorecard_name == "choose":
                    self.choose_locked = False  # Reset choose lock after scoring

                reward = score

                #if category_name in ["twos", "threes", "fours", "fives", "sixes"]: 
                #    reward += (score/60)*30

                #if category_name == "ones":
                #    reward = reward * 10

                #if category_name == 'max':
                #    reward = reward

                if category_name == "min":
                   reward = 30-reward


            except ValueError as e:
                raise ValueError(f"Invalid action: {e}")

        done = all(sc.completed for sc in self.game.scorecards.values())  

        # If the game is done, we can compute the final reward

        if done:
            info["score_components"] = self.game.sums()

        return self._get_obs(), reward, done, truncated, info
    
    def get_roll_suggestion(self, category_idx: int):
        if self.game.dice.roll_count >= self.max_rolls:
            raise ValueError("No more rolls allowed this turn.")
        dice_count = self._get_obs()["dice_count"]
        # Use 'free' scorecard (index 2) for suggestion
        keep = best_dice_keep(dice_count.tolist(), category_idx)
        return keep

    def manual_roll(self, keep: list):
        if self.auto_roll:
            raise ValueError("manual_roll cannot be used when auto_roll is enabled.")
        if self.game.dice.roll_count >= self.max_rolls:
            raise ValueError("Maximum rolls reached; cannot roll again.")
        self.game.roll(keep)

        return self._get_obs()

    def _get_obs(self) -> Dict[str, Any]:

        # Count occurrences of each dice face (1-6) in self.game.dice.values
        dice_count = np.zeros(6, dtype=np.int8)
        for val in self.game.dice.values:
            if 1 <= val <= 6:
                dice_count[val - 1] += 1
        roll_count = self.game.dice.roll_count

        scorecards_array = np.full((self.num_scorecards, self.num_categories), -1, dtype=np.int16)
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                val = sc.get_value(cat_name)
                scorecards_array[sc_idx, cat_idx] = val if val is not None else -1

        # Compute possible scores for each category in each scorecard
        possible_scores_array = np.zeros((self.num_scorecards, self.num_categories), dtype=np.int16)
        allowed = self.game.allowed_scores()
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    possible_scores_array[sc_idx, cat_idx] = sc.score(cat_name, self.game.dice)
                else:
                    possible_scores_array[sc_idx, cat_idx] = -1

        choose_sc = self.game.scorecards["choose"]
        if choose_sc._chosen is not None:
            chosen_idx = list(choose_sc.categories.keys()).index(choose_sc._chosen)
        else:
            chosen_idx = -1

        upper_scores = []

        for sc_name in ["down", "up", "free", "choose"]:
            sc = self.game.scorecards[sc_name]
            upper_sum = 0
            for cat in ['ones', 'twos', 'threes', 'fours', 'fives', 'sixes']:
                val = sc.get_value(cat)
                if val is not None:
                    upper_sum += val
            if upper_sum >= 60:
                upper_sum += 30
            upper_scores.append(upper_sum)

        max_min_scores = []
        for sc_name in ["down", "up", "free", "choose"]:
            sc = self.game.scorecards[sc_name]
            ones = sc.get_value('ones') or 0
            max_val = sc.get_value('max') or 0
            min_val = sc.get_value('min') or 0
            max_min_score = (max_val - min_val) * ones
            max_min_scores.append(max_min_score)

        lower_scores = []
        for sc_name in ["down", "up", "free", "choose"]:
            sc = self.game.scorecards[sc_name]
            twos = sc.get_value('twos') or 0
            max_val = sc.get_value('max') or 0
            min_val = sc.get_value('min') or 0
            max_min_score = (max_val - min_val) * twos
            lower_scores.append(max_min_score)

        return {
            "dice_count": dice_count,
            "scorecards": scorecards_array,
            "possible_scores": possible_scores_array,
            #"choose_locked": chosen_idx + 1,  # +1 to make it non-negative
            "roll_number": roll_count,
            "upper_section_score": np.array(upper_scores, dtype=np.int16),
            "max_min_score": np.array(max_min_scores, dtype=np.int16),
            "lower_section_score": np.array(lower_scores, dtype=np.int16)
        }

    def _transform_action(self, action):
        scorecard_idx = action // self.num_categories
        category_idx = action % self.num_categories

        scorecard_map = {0: "down", 1: "up", 2: "free", 3: "choose"}
        scorecard_name = scorecard_map.get(scorecard_idx, None)
        if scorecard_name is None:
            raise ValueError("Invalid action: scorecard index out of range")

        category_name = list(self.game.scorecards[scorecard_name].categories.keys())[category_idx]

        return scorecard_name, category_name, scorecard_idx, category_idx
  
    def action_masks(self):

        masks = []

        allowed = self.game.allowed_scores()
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            sc_mask = np.zeros(self.num_categories, dtype=bool)
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    sc_mask[cat_idx] = True
            masks.append(sc_mask)

        #flatten it
        masks = np.concatenate(masks)

        return masks

    def action_masks_in_state(self, state):
        # Get action masks for a specific state
        temp_env = JambEnv(auto_roll=True)
        temp_env.set_state_from_obs(state)
        return temp_env.action_masks()

    def set_state_from_obs(self, obs):
        # Set dice from dice_count
        dice_count = obs['dice_count']
        dice_values = []
        for face in range(1, 7):
            dice_values.extend([face] * dice_count[face - 1])
        # Ensure 5 dice
        while len(dice_values) < 5:
            dice_values.append(1)  # or any
        self.game.dice.values = dice_values[:5]
        self.game.dice.roll_count = obs['roll_number']
        
        # Set scorecards values
        scorecards_array = obs['scorecards']
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                val = scorecards_array[sc_idx, cat_idx]
                if val != -1:
                    sc.categories[cat_name].value = val
            sc._update_sums()
            sc.completed = all(cat.value is not None for cat in sc.categories.values())

        self.done = all(sc.completed for sc in self.game.scorecards.values())

    def simulate(self, obs, action):
        temp_env = JambEnv(auto_roll=self.auto_roll)
        temp_env.set_state_from_obs(obs)
        try:
            new_obs, reward, done, truncated, info = temp_env.step(action)
        except ValueError as e:
            # Invalid action, return current obs with no reward
            return obs, 0, False, False, {}
        return new_obs, reward, done, truncated, info    
            