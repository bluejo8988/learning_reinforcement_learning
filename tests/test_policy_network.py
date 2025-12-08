import unittest
import torch
import torch.nn.functional as F
from src.models.policy_network import PolicyNetwork

class TestPolicyNetwork(unittest.TestCase):
    def setUp(self):
        self.input_dims = 4
        self.output_dims = 2
        self.policy_net = PolicyNetwork(
            input_dims=self.input_dims,
            output_dims=self.output_dims,
            num_nn_layers=3,
            dims_start=64,
            dims_method="constant",
            activation_fn=F.relu
        )

    def test_initialization(self):
        self.assertEqual(self.policy_net.input_dims, self.input_dims)
        self.assertEqual(self.policy_net.output_dims, self.output_dims)

if __name__ == "__main__":
    unittest.main()