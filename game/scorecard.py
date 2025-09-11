from typing import Optional, Dict
from .dice import Dice
from .categories import Category, categories as category_names, _build_categories

class Scorecard:

    def __init__(self):
        self.categories: Dict[str, Category] = _build_categories()

        self.sum1 = None
        self.sum2 = None
        self.sum3 = None

        self.completed = False


    def score(self, category: str, dice) -> int:
        """Compute (but do not store) the score for a category given dice."""
        if category not in self.categories:
            raise ValueError("Invalid category")
        if not isinstance(dice, Dice):
            d = Dice()
            d.values = list(dice)
            dice = d
        return self.categories[category].compute(dice)

    def fill(self, category: str, dice: Dice) -> int:
        """Compute and store the score for a category. Returns the stored value."""
        if category not in self.categories:
            raise ValueError("Invalid category")
        
        value = self.categories[category].fill(dice)
        dice.reset()
        self._update_sums()

        if all(cat.value is not None for cat in self.categories.values()):
            self.completed = True

        return value

    def get_value(self, category: str) -> Optional[int]:
        """Return the stored value (int) or None if not filled."""
        if category not in self.categories:
            raise ValueError("Invalid category")
        return self.categories[category].value

    # Optional convenience to access categories as attributes, e.g. scorecard.ones.value
    def __getattr__(self, name: str):
        if name in self.categories:
            return self.categories[name]
        raise AttributeError(name)
    
    def _update_sums(self):
        #first sum is sum of ones to sixes and if we hit more than 60 points we add 30 bonus
        sum1 = 0
        for cat in ['ones', 'twos', 'threes', 'fours', 'fives', 'sixes']:
            val = self.get_value(cat)
            if val is not None:
                sum1 += val
        if sum1 >= 60:
            sum1 += 30
        self.sum1 = sum1

        #second sum is (max - min) * ones
        ones = self.get_value('ones')
        max_val = self.get_value('max')
        min_val = self.get_value('min')
        if ones is not None and max_val is not None and min_val is not None:
            self.sum2 = (max_val - min_val) * ones
        else:
            self.sum2 = None

        #third sum is sum of triple, poker, full house, ladder and jamb
        sum3 = 0
        for cat in ['triple', 'poker', 'full_house', 'ladder', 'jamb']:
            val = self.get_value(cat)
            if val is not None:
                sum3 += val
        self.sum3 = sum3

    def get_scores_arr(self):
        return [cat.value if cat.value is not None else -1 for cat in self.categories.values()]

    def set_values(self, values):
        if len(values) != len(self.categories):
            raise ValueError("Invalid number of values")
        for cat, value in zip(self.categories.values(), values):
            if value != -1:
                cat.value = value
            else:
                cat.value = None

        self._update_sums()