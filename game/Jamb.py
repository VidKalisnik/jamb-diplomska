from typing import Dict, List
from game.dice import Dice
from game.specificScorecards import ChooseScorecard, DownScorecard, FreeScorecard, UpScorecard
from best_dice_keep import best_dice_keep
from .categories import categories
import numpy as np
from gymnasium import spaces

class Jamb:

    def __init__(self):

        self.dice = Dice()

        self.scorecards = {
            'down': DownScorecard(),
            'up': UpScorecard(),
            'free': FreeScorecard(),
            'choose': ChooseScorecard()
        }

    def state(self):
        return {
            "scorecards": [sc.get_scores_arr() for sc in self.scorecards.values()],
            "dice_count": self.dice.count(),
            "roll_number": self.dice.roll_count
        }

    def reset(self):
        self.dice = Dice()

        self.scorecards = {
            'down': DownScorecard(),
            'up': UpScorecard(),
            'free': FreeScorecard(),
            'choose': ChooseScorecard()
        }

    def roll(self, keep=None):

        #dont allow roll if only choose categories are left to score
        if all(sc.completed for name, sc in self.scorecards.items() if name != 'choose') and self.scorecards["choose"]._chosen is None:
            choose_sc = self.scorecards.get('choose')
            if choose_sc and choose_sc.completed:
                raise ValueError("All scorecards are completed; cannot roll")
            elif choose_sc and not choose_sc.completed:
                raise ValueError("Rolling is disabled because only 'choose' scorecard remains to be scored")

        return self.dice.roll(keep)
    
    def score(self, category: str, scorecard_type: str) -> int:
        if scorecard_type not in self.scorecards:
            raise ValueError("Invalid scorecard type")
        
        if self.scorecards['choose']._chosen is not None and scorecard_type != 'choose':
            raise ValueError("Must score the chosen category in 'choose' scorecard before scoring others")

        return self.scorecards[scorecard_type].fill(category, self.dice)
    
    def allowed_scores(self) -> Dict[str, List[str]]:
        # Return a dict of scorecard type to list of allowed categories
        allowed = {stype: sc.allowed_scores(self.dice) for stype, sc in self.scorecards.items()}
        # If a category has been chosen for the 'choose' scorecard, other scorecards cannot be scored until it is resolved
        choose_sc = self.scorecards.get('choose')
        if choose_sc and getattr(choose_sc, '_chosen', None) is not None:
            for stype in list(allowed.keys()):
                if stype != 'choose':
                    allowed[stype] = []
            # ensure choose only allows the chosen category
            allowed['choose'] = [choose_sc._chosen]
        return allowed

    def valid_actions(self) -> List[bool]:
        # Return a list of 52 booleans indicating if each action (0-51) is allowed
        allowed = [False] * 52
        allowed_scores = self.allowed_scores()
        scorecard_names = list(self.scorecards.keys())  # ['down', 'up', 'free', 'choose']
        for sc_idx, sc_name in enumerate(scorecard_names):
            for cat_idx, cat in enumerate(categories):
                if cat in allowed_scores[sc_name]:
                    action_idx = sc_idx * 13 + cat_idx
                    allowed[action_idx] = True
 
        return allowed

    def total_score(self, state = None) -> int:
        if state is not None:
            self.set_game_state(state)  
        return sum(
            (sc.sum1 or 0) + (sc.sum2 or 0) + (sc.sum3 or 0)
            for sc in self.scorecards.values()
        )
    
    def sums(self) -> Dict[str, Dict[str, int]]:
        return {
            stype: {
                'upper': sc.sum1 or 0,
                'maxmin': sc.sum2 or 0,
                'lower': sc.sum3 or 0
            }
            for stype, sc in self.scorecards.items()
        }

    def total_scores(self):

        total_upper = 0
        total_maxmin = 0
        total_lower = 0

        for sc in self.scorecards.values():
            total_upper += sc.sum1 or 0
            total_maxmin += sc.sum2 or 0
            total_lower += sc.sum3 or 0

        return total_upper, total_maxmin, total_lower

    def set_game_state(self, state):
        # Restore the game state from a dictionary
        self.dice.set_dice(state["dice_count"], state["roll_number"])
        for sc, scores in zip(self.scorecards.values(), state["scorecards"]):
            sc.set_values(scores)

    def act(self,state, action):
        self.set_game_state(state)

        scorecard_idx, category_idx = self.transform_action(action)

        score = 0

        # as we will choose already we can just end this turn
        if self.dice.roll_count == 1 and scorecard_idx == 3:
            #we choose the category in choose scorecard
            self.scorecards['choose'].select(categories[category_idx], self.dice)

            #we roll twice
            best_keep = best_dice_keep(self.dice.count(), category_idx)
            self.dice.roll(best_keep)
            best_keep = best_dice_keep(self.dice.count(), category_idx)
            self.dice.roll(best_keep)

            score = self.scorecards['choose'].fill(categories[category_idx], self.dice)
        elif self.dice.roll_count < 3:
            best_keep = best_dice_keep(self.dice.count(), category_idx)
            self.dice.roll(best_keep)
        else:
            scorecard_names = list(self.scorecards.keys())
            score = self.scorecards[scorecard_names[scorecard_idx]].fill(categories[category_idx], self.dice)

        return self.state(), score

    def transform_action(self,action):
        # action is a int from 0 to 51, we just need to map it to the corresponding scorecard and category
        scorecard_idx = action // 13
        category_idx = action % 13
        return scorecard_idx, category_idx

    def check_if_done(self, state):
        #if all scorecards are filled
        self.set_game_state(state)
        for sc in self.scorecards.values():
            for cat in sc.categories.keys():
                if sc.categories[cat].value == None:
                    return False
        return True

    def encode_state(self, state):
        self.set_game_state(state)
        
        # we add 2 matrices like scorecards, one with 0,1 if action is valid
        # another will be possible scores, if we cant score there anymore we set it to -1
        valid_actions = self.valid_actions()
        valid_actions = np.array(valid_actions).reshape(4, 13).astype(int)
               
        possible_scores_array = np.zeros((4, 13), dtype=np.int16)
        allowed = self.allowed_scores()
        for sc_idx, (sc_name, sc) in enumerate(self.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    possible_scores_array[sc_idx, cat_idx] = sc.score(cat_name, self.dice)
                else:
                    possible_scores_array[sc_idx, cat_idx] = -1

        return (np.stack([np.array(state["scorecards"]), valid_actions, possible_scores_array], axis=0),
            np.array(state["dice_count"]),
            np.array(state["roll_number"]))
    
    def encode_state2(self, state):
        self.set_game_state(state)
        
        # we add 2 matrices like scorecards, one with 0,1 if action is valid
        # another will be possible scores, if we cant score there anymore we set it to -1
        valid_actions = self.valid_actions()
        valid_actions = np.array(valid_actions).astype(int)
        
        scores = np.array(state["scorecards"]).flatten().astype(np.int16)

        possible_scores_array = np.zeros((4, 13), dtype=np.int16)
        allowed = self.allowed_scores()
        for sc_idx, (sc_name, sc) in enumerate(self.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    possible_scores_array[sc_idx, cat_idx] = sc.score(cat_name, self.dice)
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
        flat_valid = valid_actions.flatten() # 52
        possible_scores = possible_scores_array.flatten() # 52
        flat_upper = np.array(upper_sums) # 4
        flat_one = np.array(one_sums) # 4
        flat_max = np.array(max_sums) # 4
        flat_min = np.array(min_sums) # 4
        flat_dice = np.array(state["dice_count"]) # 6
        flat_roll = np.array([state["roll_number"]]) # 1

        return np.concatenate([flat_valid, possible_scores, scores, flat_upper, flat_one, flat_max, flat_min, flat_dice, flat_roll]) # 179
