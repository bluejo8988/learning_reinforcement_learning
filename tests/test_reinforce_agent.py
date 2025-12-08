import unittest
import torch
import torch.nn as nn
import torch.optim as optim
from src.agents.reinforce import ReinforceAgent
from src.models.policy_network import PolicyNetwork

class TestReinforceAgent(unittest.TestCase):
    def setUp(self):
        self.network = PolicyNetwork(4, 2)
        self.optimizer = optim.Adam(self.network.parameters())
        self.agent = ReinforceAgent(self.network, self.optimizer)

    def test_initialization(self):
        self.assertEqual(self.agent.gamma, 0.9)
        self.assertEqual(self.agent.epsilon, 0.6)

if __name__ == "__main__":
    unittest.main()