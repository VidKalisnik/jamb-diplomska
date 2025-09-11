from typing import Optional, Callable, Dict
from .dice import Dice

class Category:
    """Represents a scoring category."""
    def __init__(self, name: str, scorer: Callable[[Dice], int]):
        self.name = name
        self._scorer = scorer
        self.value: Optional[int] = None

    def compute(self, dice: Dice) -> int:
        """Compute the score for the given dice without changing stored value."""
        return self._scorer(dice)

    def fill(self, dice: Dice) -> int:
        """Compute the score and store it in this category."""
        self.value = self.compute(dice)
        return self.value


# Scorer helper functions
def _sum_of(dice: Dice, face: int) -> int:
    return sum(d for d in dice.values if d == face)


def _sum_all(dice: Dice) -> int:
    return sum(dice.values)


def _triple_scorer(dice: Dice) -> int:
    for value in set(dice.values):
        if dice.values.count(value) >= 3:
            return value * 3 + 10
    return 0


def _full_house_scorer(dice: Dice) -> int:
    unique_values = set(dice.values)
    if len(unique_values) == 2:
        a, b = unique_values
        if (dice.values.count(a) == 3 and dice.values.count(b) == 2) or \
           (dice.values.count(a) == 2 and dice.values.count(b) == 3):
            return sum(dice.values) + 20
    return 0


def _ladder_scorer(dice: Dice) -> int:
    sorted_vals = sorted(dice.values)
    if sorted_vals == [1, 2, 3, 4, 5] or sorted_vals == [2, 3, 4, 5, 6]:
        return sum(dice.values) + 30
    return 0


def _poker_scorer(dice: Dice) -> int:
    for value in set(dice.values):
        if dice.values.count(value) >= 4:
            return value * 4 + 40
    return 0


def _jamb_scorer(dice: Dice) -> int:
    if len(set(dice.values)) == 1:
        return dice.values[0] * 5 + 50
    return 0


# Create the categories dictionary using Category instances
def _build_categories() -> Dict[str, Category]:
    return {
        "ones": Category("ones", lambda d: _sum_of(d, 1)),
        "twos": Category("twos", lambda d: _sum_of(d, 2)),
        "threes": Category("threes", lambda d: _sum_of(d, 3)),
        "fours": Category("fours", lambda d: _sum_of(d, 4)),
        "fives": Category("fives", lambda d: _sum_of(d, 5)),
        "sixes": Category("sixes", lambda d: _sum_of(d, 6)),
        "max": Category("max", _sum_all),
        "min": Category("min", _sum_all),
        "triple": Category("triple", _triple_scorer),
        "full_house": Category("full_house", _full_house_scorer),
        "ladder": Category("ladder", _ladder_scorer),
        "poker": Category("poker", _poker_scorer),
        "jamb": Category("jamb", _jamb_scorer),
    }


# Public list of category names for validation / iteration
categories = list(_build_categories().keys())
