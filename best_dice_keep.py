import itertools
from functools import lru_cache
from math import factorial
import numpy as np
from collections import Counter
from game import scorecard as scorecard_module
from game.categories import categories

scorecard = scorecard_module.Scorecard()

@lru_cache(maxsize=None)
def num_unique_permutations(tup):
    item_count = Counter(tup)
    norm_factor = 1
    for count in item_count.values():
        norm_factor *= factorial(count)
    return factorial(len(tup)) // norm_factor

@lru_cache(maxsize=None)
def _memoized_best_dice_keep(dice, category_idx):

    category = categories[category_idx]

    # Ensure category is always a string
    if not isinstance(category, str):
        category = str(category)

    expected_reward = {}

    for keep_dice in itertools.product((0, 1), repeat=5):
        kept_dice = tuple(die for die, kept in zip(dice, keep_dice) if kept)
        num_rerolled = len(dice) - len(kept_dice)

        count = 0
        expected_reward[keep_dice] = 0
        for final_roll in itertools.combinations_with_replacement(range(1, 7), num_rerolled):
            final_dice = tuple(sorted(kept_dice + final_roll))
            possible_combinations = num_unique_permutations(final_roll)
            score = scorecard.score(category, final_dice)
            if category == "min": # if score is min, we want the lowest score
                score = 30 - score
            expected_reward[keep_dice] += possible_combinations * score
            count += possible_combinations

        expected_reward[keep_dice] /= count
        
    return expected_reward


def best_dice_keep(dice_count: list, category_idx: int):
    expected_rewards = best_dice_keep_expected_rewards(dice_count, category_idx)
    best_keep = max(expected_rewards, key=lambda k: expected_rewards[k])

    return list(best_keep)

def best_dice_keep_expected_rewards(dice_count: list, category_idx: int):
    dice = []
    for face_value, count in enumerate(dice_count, start=1):
        dice.extend([face_value] * count)

    expected_rewards = _memoized_best_dice_keep(tuple(sorted(dice)), category_idx)
    return expected_rewards

if __name__ == "__main__":
    # Example usage
    dice_count = [0, 1, 1, 2, 1, 0]  # Represents the dice [2, 2, 3, 5, 5]
    category_idx = 3  # Example category index
    best_keep = best_dice_keep(dice_count, category_idx)
    expected_rewards = best_dice_keep_expected_rewards(dice_count, category_idx)

    print("Best Dice Keep:", best_keep)
    print("Expected Rewards for all keeps:")
    for keep, reward in sorted(expected_rewards.items(), key=lambda x: x[1], reverse=False):
        print(f"Keep: {keep}, Expected Reward: {reward:.2f}")


