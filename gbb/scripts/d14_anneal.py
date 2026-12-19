"""Training-only D14 scheduler. No evaluation data or ground truth."""
from math import isfinite


class Anneal:
    def __init__(self, patience, tolerance, target=None):
        if patience < 1 or not 0 < tolerance < 1:
            raise ValueError("Require positive patience and loss tolerance in (0,1)")
        if target is not None and not (isfinite(target) and target > 0):
            raise ValueError("Loss target must be finite and positive")
        self.patience = patience
        self.tolerance = tolerance
        self.target = target
        self.streak = 0
        self.start = None
        self.reference = None
        self.reason = None

    def check(self, step, ready, loss, best):
        if not (isfinite(loss) and isfinite(best)):
            raise FloatingPointError("Nonfinite Adam loss")
        if self.start is None:
            self.streak = self.streak + 1 if ready else 0
            if self.streak == 2:
                self.start = step + 1
                self.reference = best
                self.streak = 0
            return False

        # Accumulate small improvements until they exceed the tolerance.
        reached = self.target is not None and loss <= self.target
        improved = best < self.reference * (1 - self.tolerance)
        if improved or not ready:
            self.reference = best
        if self.target is None:
            valid = ready and not improved
        else:
            valid = ready and reached
        self.streak = self.streak + 1 if valid else 0
        if self.streak >= self.patience:
            self.reason = "loss_target" if self.target is not None else "best_plateau"
        return valid
