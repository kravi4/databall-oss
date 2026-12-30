import unittest, numpy as np
from .models import conditional
from .validation import assign


class FailureTests(unittest.TestCase):
    def test_exclusive(self):
        self.assertTrue(conditional([1, 1], [0.99, 0.99]).sum() < 1)
        self.assertTrue(np.isfinite(conditional([1, 1], [0, 1])).all())

    def test_duplicate_package(self):
        self.assertEqual(sum(assign(np.array([[1], [1]])) >= 0), 1)

    def test_abstention(self):
        self.assertEqual(assign(np.array([[-1, -2]]))[0], -1)

    def test_assignment(self):
        self.assertEqual(list(assign(np.array([[1, 2], [2, -1]]))), [1, 0])


class TemporalTests(unittest.TestCase):
    def test_future_cannot_change_past(self):
        from .state import infer

        a = infer([1, None, 0, 0, 0])
        b = infer([1, None, 1, 1, 1])
        self.assertTrue(np.allclose(a[0][:2], b[0][:2]))
        self.assertFalse(np.allclose(a[1][:2], b[1][:2]))

    def test_ties(self):
        self.assertTrue(np.all(conditional([1, 1], [0.999, 0.999]) < 0.5))
