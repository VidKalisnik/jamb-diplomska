import gymnasium as gym
from typing import Optional, Any, Dict
import numpy as np
from game.Jamb import Jamb
from gymnasium import spaces
import numpy as np
from best_dice_keep import best_dice_keep

class JambEnv(gym.Env):

    def __init__(self, auto_roll=True) -> None:
        super().__init__()

        self.auto_roll = auto_roll

        self.game = Jamb()

        self.scorecards = self.game.scorecards

        self.num_categories = 13  # Number of categories in each scorecard
        self.num_scorecards = 4   # down, up, free, choose
        self.max_rolls = 3       # Max rolls per turn


        self.action_space = spaces.Discrete(
            self.num_scorecards*self.num_categories
        )

        # Observation space
        self.observation_space = spaces.Box(low=-1, high=500, shape=(179,), dtype=np.int16)

        self.done = False
        self.choose_locked = False  # Whether a category has been chosen in 'choose' scorecard
 
        self.upper_bonus_given = [False]*4  # Track if upper bonus has been given for each scorecard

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
                    obs = self._get_obs()
                    dice_count = obs[172:178]
                    keep = best_dice_keep(dice_count.tolist(), category_idx)
                    self.game.roll(keep)

                    obs = self._get_obs()
                    dice_count = obs[172:178]
                    keep = best_dice_keep(dice_count.tolist(), category_idx)
                    self.game.roll(keep)

                    score = self.game.scorecards[scorecard_name].fill(category_name, self.game.dice)
                    reward = score
                    
                    if category_name == "min":
                        reward = 30-reward

                    if category_name in ["ones", "twos", "threes", "fours", "fives", "sixes"] and not self.upper_bonus_given[scorecard_idx]:
                        #get upper bonus sum of that scorecard from obs, just need the right index
                        obs = self._get_obs()
                        upper_sum = obs[156 + scorecard_idx]  # Upper sums start at index 156 in the observation
                        if upper_sum >= 60:
                            reward += 30
                            self.upper_bonus_given[scorecard_idx] = True

                    if category_name =="max" or category_name =="min" or category_name == 'ones':
                        #get all these scores from that scorecard
                        obs = self._get_obs()
                        scores = obs[104:156]  # Scores start at index 104 in the
                        ones = scores[scorecard_idx*13 + 0]
                        max_score = scores[scorecard_idx*13 + 6]
                        min_score = scores[scorecard_idx*13 + 7]

                        if category_name == 'ones' and max_score is not None and min_score is not None:
                            reward += (max_score - min_score) * ones

                        if category_name == 'max' and ones is not None and min_score is not None:
                            reward += (max_score - min_score) * ones

                        if category_name == 'min' and ones is not None and max_score is not None:
                            reward += (max_score - min_score) * ones


                    self.choose_locked = False  # Reset choose lock after scoring


        elif self.game.dice.roll_count < self.max_rolls:
            if self.auto_roll:
                obs = self._get_obs()
                dice_count = obs[172:178]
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

                if category_name == "min":
                   reward = 30-reward

                if category_name in ["ones", "twos", "threes", "fours", "fives", "sixes"] and not self.upper_bonus_given[scorecard_idx]:
                    #get upper bonus sum of that scorecard from obs, just need the right index
                    obs = self._get_obs()
                    upper_sum = obs[156 + scorecard_idx]  # Upper sums start at index 156 in the observation
                    if upper_sum >= 60:
                        reward += 30
                        self.upper_bonus_given[scorecard_idx] = True

                if category_name =="max" or category_name =="min" or category_name == 'ones':
                    #get all these scores from that scorecard
                    obs = self._get_obs()
                    scores = obs[104:156]  # Scores start at index 104 in the
                    ones = scores[scorecard_idx*13 + 0]
                    max_score = scores[scorecard_idx*13 + 6]
                    min_score = scores[scorecard_idx*13 + 7]

                    if category_name == 'ones' and max_score is not None and min_score is not None:
                        reward += (max_score - min_score) * ones

                    if category_name == 'max' and ones is not None and min_score is not None:
                        reward += (max_score - min_score) * ones

                    if category_name == 'min' and ones is not None and max_score is not None:
                        reward += (max_score - min_score) * ones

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
        obs = self._get_obs()
        dice_count = obs[172:178]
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

    def _get_obs(self):

        # Count occurrences of each dice face (1-6) in self.game.dice.values
        dice_count = np.zeros(6, dtype=np.int8)
        for val in self.game.dice.values:
            if 1 <= val <= 6:
                dice_count[val - 1] += 1

        valid_actions = self.action_masks().astype(int)

        scores = np.array(self._get_scorecards_array()).flatten().astype(np.int16)

        possible_scores_array = np.zeros((4, 13), dtype=np.int16)
        allowed = self.game.allowed_scores()
        for sc_idx, (sc_name, sc) in enumerate(self.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    possible_scores_array[sc_idx, cat_idx] = sc.score(cat_name, self.game.dice)
                else:
                    possible_scores_array[sc_idx, cat_idx] = -1

        upper_sums = [0] * 4
        one_sums = [0] * 4
        max_sums = [0] * 4
        min_sums = [0] * 4

        for sc_idx, sc in enumerate(self.scorecards.values()):
            cats = list(sc.categories.values())
            upper_sums[sc_idx] = sum(c.value for c in cats[:6] if c.value is not None) or 0
            one_sums[sc_idx] = cats[0].value or 0
            max_sums[sc_idx] = cats[6].value or 0
            min_sums[sc_idx] = cats[7].value or 0

        # Flatten all arrays and concatenate into a single 1D array
        flat_valid = valid_actions  # 52
        possible_scores = possible_scores_array.flatten()  # 52
        scores = scores  # 52
        flat_upper = np.array(upper_sums)  # 4
        flat_one = np.array(one_sums)  # 4
        flat_max = np.array(max_sums)  # 4
        flat_min = np.array(min_sums)  # 4
        flat_dice = dice_count  # 6
        flat_roll = np.array([self.game.dice.roll_count])  # 1

        return np.concatenate([flat_valid, possible_scores, scores, flat_upper, flat_one, flat_max, flat_min, flat_dice, flat_roll])  # 179

    def _get_scorecards_array(self):
        scorecards_array = np.full((self.num_scorecards, self.num_categories), -1, dtype=np.int16)
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                val = sc.get_value(cat_name)
                scorecards_array[sc_idx, cat_idx] = val if val is not None else -1
        return scorecards_array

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
            

if __name__ == "__main__":
    env = JambEnv(auto_roll=True)
    obs, info = env.reset()
    done = False

    while not done:
        print("Observation:", obs)
        print("Choose an action (0-51):")
        action = int(input())
        obs, reward, done, truncated, info = env.step(action)
        print(f"Reward: {reward}, Done: {done}, Info: {info}")

    print("Game over!")
    print("Final Observation:", obs)
    print("Final Info:", info)