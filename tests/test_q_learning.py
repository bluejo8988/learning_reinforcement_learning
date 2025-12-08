import unittest
import numpy as np
from src.agents.q_learning import QLearn, QTrain
from src.environments.grid_world import GridWorld

class TestQLearn(unittest.TestCase):
    def setUp(self):
        self.states = 5
        self.actions = 3
        self.qlearn = QLearn(self.states, self.actions)

    def test_bellman_update(self):
        self.qlearn.bellman_update(0, 1, 2, 10.0)
        self.assertNotEqual(self.qlearn.q_grid[0, 2], 0)

    def test_choose_action(self):
        action = self.qlearn.choose_action(0, 0.5)
        self.assertIn(action, range(self.actions))

class TestQTrain(unittest.TestCase):
    def setUp(self):
        self.grid_world = GridWorld(5, (4, 4))
        self.qlearn = QLearn(25, 4)
        self.qtrain = QTrain(self.grid_world, self.qlearn)

    def test_initialization(self):
        self.assertEqual(self.qtrain.episodes, 100)

if __name__ == "__main__":
    unittest.main()