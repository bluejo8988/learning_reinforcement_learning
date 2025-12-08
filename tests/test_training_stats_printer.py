import unittest
from src.eval.pprint_stats import TrainingStatsPrinter

class TestTrainingStatsPrinter(unittest.TestCase):
    def setUp(self):
        self.printer = TrainingStatsPrinter()

    def test_calculate_block_stats(self):
        block = [
            {"iterations": 10, "time": 5, "goal_reached": True},
            {"iterations": 20, "time": 10, "goal_reached": False}
        ]
        stats = self.printer._calculate_block_stats(block)
        self.assertEqual(len(stats), 3)

if __name__ == "__main__":
    unittest.main()