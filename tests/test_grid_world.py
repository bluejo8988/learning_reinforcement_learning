import unittest
from src.environments.grid_world import GridWorld

class TestGridWorld(unittest.TestCase):
    def setUp(self):
        self.grid_world = GridWorld(5, (4, 4))

    def test_initialization(self):
        self.assertEqual(self.grid_world.size, 5)
        self.assertEqual(self.grid_world.goal, (4, 4))

    def test_state_is_valid(self):
        self.assertTrue(self.grid_world.state_is_valid())

if __name__ == "__main__":
    unittest.main()