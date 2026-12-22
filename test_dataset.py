import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from generate_training_set import get_dataset


class DatasetTest(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(tmp.name)
    Path("data").mkdir()
    Path("data/game.pgn").write_text('[Result "1-0"]\n\n1. e4 e5 2. Nf3 Nc6 1-0\n')

  def test_limit_inside_game(self):
    x, y = get_dataset(2)
    self.assertEqual(len(x), 2)
    self.assertEqual(x.shape, (2, 5, 8, 8))
    np.testing.assert_array_equal(y, [1, 1])

  def test_zero_limit(self):
    x, y = get_dataset(0)
    self.assertEqual(len(x), 0)
    self.assertEqual(len(y), 0)

  def test_full_game(self):
    Path("data/archive").mkdir()
    x, y = get_dataset()
    self.assertEqual(x.shape, (4, 5, 8, 8))
    self.assertEqual(y.shape, (4,))
