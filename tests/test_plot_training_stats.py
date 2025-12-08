import unittest
from src.eval.plot_stats import PlotTrainingStats

class TestPlotTrainingStats(unittest.TestCase):
    def setUp(self):
        self.plotter = PlotTrainingStats()

    def test_plot_episodes_vs_iterations(self):
        # Example test for plot_episodes_vs_iterations
        episode_data = [
            {"goal_reached": True},
            {"goal_reached": False}
        ]
        try:
            self.plotter.plot_episodes_vs_iterations(episode_data, "Q-Learning")
        except Exception as e:
            self.fail(f"plot_episodes_vs_iterations raised an exception: {e}")

if __name__ == "__main__":
    unittest.main()