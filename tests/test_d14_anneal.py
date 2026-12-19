import unittest

from gbb.scripts.d14_anneal import Anneal


class TestAnneal(unittest.TestCase):
    def controller(self, target=None):
        c = Anneal(3, 0.005, target)
        for step in (5500, 6000):
            self.assertFalse(c.check(step, True, 1, 1))
        self.assertEqual(c.start, 6001)
        return c

    def test_plateau(self):
        c = self.controller()
        for step in (6500, 7000, 7500):
            self.assertTrue(c.check(step, True, 2, 1))
        self.assertEqual(c.reason, "best_plateau")
        self.assertEqual(c.start, 6001)

    def test_cumulative_progress(self):
        c = self.controller()
        self.assertTrue(c.check(6500, True, 1, .997))
        self.assertFalse(c.check(7000, True, 1, .994))
        self.assertEqual(c.streak, 0)

    def test_target_needs_sustained_loss_and_stability(self):
        c = self.controller(.1)
        for step, ready, loss in [(6500, True, .09), (7000, True, .11),
                                  (7500, True, .09), (8000, False, .09)]:
            c.check(step, ready, loss, .09)
        self.assertEqual(c.streak, 0)
        for step in (8500, 9000, 9500):
            c.check(step, True, .1, .09)
        self.assertEqual(c.reason, "loss_target")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.controller(-1)
        with self.assertRaises(FloatingPointError):
            self.controller().check(6500, True, float("nan"), 1)
