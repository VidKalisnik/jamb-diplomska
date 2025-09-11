from typing import Optional, List
from game.dice import Dice
from game.scorecard import Scorecard
from game.categories import categories as CATEGORY_ORDER


class DownScorecard(Scorecard):
    def __init__(self):
        super().__init__()

    def _next_allowed(self) -> Optional[str]:
        for name in CATEGORY_ORDER:
            if self.get_value(name) is None:
                return name
        return None

    def allowed_scores(self, dice: Dice) -> List[str]:
        """Return the single category that may be scored now (or empty list)."""
        nxt = self._next_allowed()
        return [nxt] if nxt is not None else []

    def fill(self, category: str, dice: Dice):
        allowed = self.allowed_scores(dice)
        if not allowed:
            raise ValueError("All categories already filled")
        if category not in allowed:
            raise ValueError(f"Cannot score '{category}' now; next allowed is '{allowed[0]}'")
        return super().fill(category, dice)


class UpScorecard(Scorecard):
    def __init__(self):
        super().__init__()

    def _next_allowed(self) -> Optional[str]:
        for name in reversed(CATEGORY_ORDER):
            if self.get_value(name) is None:
                return name
        return None

    def allowed_scores(self, dice: Dice) -> List[str]:
        """Return the single category that may be scored now (or empty list)."""
        nxt = self._next_allowed()
        return [nxt] if nxt is not None else []

    def fill(self, category: str, dice: Dice):
        allowed = self.allowed_scores(dice)
        if not allowed:
            raise ValueError("All categories already filled")
        if category not in allowed:
            raise ValueError(f"Cannot score '{category}' now; next allowed is '{allowed[0]}'")
        return super().fill(category, dice)


class FreeScorecard(Scorecard):
    def __init__(self):
        super().__init__()

    def allowed_scores(self, dice: Dice) -> List[str]:
        """Return all unfilled categories."""
        return [name for name in self.categories if self.get_value(name) is None]

    def fill(self, category: str, dice: Dice):
        allowed = self.allowed_scores(dice)
        if category not in allowed:
            raise ValueError("Category not allowed or already filled")
        return super().fill(category, dice)


class ChooseScorecard(Scorecard):
    def __init__(self):
        super().__init__()
        self._chosen: Optional[str] = None

    def select(self, category: str, dice: Dice) -> None:
        """Select the category for this turn. Must be called during the first two rolls."""
        if dice.roll_count not in (1, 2):
            raise ValueError("Category must be selected during the first two rolls (roll_count 1 or 2)")
        if category not in self.categories:
            raise ValueError("Invalid category")
        if self.get_value(category) is not None:
            raise ValueError("Category already filled")
        self._chosen = category

    def allowed_scores(self, dice: Dice) -> List[str]:
        """Return free categories if roll_count is 1, or the chosen category if one was selected; otherwise empty."""
        if self._chosen is not None:
            return [self._chosen]
        if dice.roll_count == 1:
            return [name for name in self.categories if self.get_value(name) is None]
        return []

    def fill(self, category: str, dice: Dice):
        allowed = self.allowed_scores(dice)
        if category not in allowed:
            if self._chosen is None:
                # no chosen category and not in allowed (likely because roll_count != 1)
                raise ValueError("No category was selected during roll 1; cannot score this turn")
            else:
                # chosen exists but doesn't match
                raise ValueError(f"You selected '{self._chosen}' for this turn; cannot score '{category}'")

        result = super().fill(category, dice)
        # reset choice for next turn
        self._chosen = None
        return result