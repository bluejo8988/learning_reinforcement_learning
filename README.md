### GridWorld Reinforcement Learning: Q-Learning vs REINFORCE
A comparative implementation of two fundamental reinforcement learning algorithms—Q-Learning (value-based) and REINFORCE (policy-based)—applied to a custom GridWorld environment.

📋 Overview
This project implements and compares two reinforcement learning approaches for navigating a grid-based environment:
Q-Learning: A value-based method that learns optimal state-action values through the Bellman equation
REINFORCE: A policy gradient method that directly optimizes the policy using Monte Carlo returns

🎯 Key Features

Environment

GridWorld: Customizable grid environment with configurable size, start position, and goal location
Supports 4-directional movement (left, right, up, down)
Reward structure: +1 for reaching goal, -0.04 for each step
Built-in state validation and action mapping
Q-Learning Implementation

QLearn: Q-table based learning with Bellman updates

QTrain: Training loop with epsilon-greedy exploration

Configurable learning rate (α), discount factor (γ), and exploration rate (ε)
Episode tracking with performance metrics
REINFORCE Implementation

PolicyNetwork: Configurable multi-layer neural network with:

Dynamic layer sizing (constant, halving, or quartering dimensions)
Multiple activation function support (ReLU, Leaky ReLU, GELU, etc.)
Proper gradient flow using F.softmax()
ReinforceAgent: Policy gradient agent with:

Stochastic and argmax action selection
Epsilon-greedy exploration with decay
Discounted returns with normalization for stability
Automatic gradient computation and backpropagation
RPNLearn: Training orchestrator for REINFORCE agent

🔧 Technical Details
PolicyNetwork Architecture

PolicyNetwork(
    input_dims=9,        # State space size
    output_dims=4,       # Action space size  
    num_nn_layers=5,     # Network depth
    dims_start=128,      # Initial hidden layer size
    dims_method="constant",  # Dimension reduction method
    activation_fn=F.relu     # Activation function
)
Key Components
Q-Learning Update Rule:
Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
REINFORCE Gradient:
∇J(θ) = E[∑ᵗ ∇log π(aₜ|sₜ) · Gₜ]
Where Gₜ is the discounted return normalized for stability.

📊 Training Metrics
Both implementations track:
Success rate (% of episodes reaching goal)
Average iterations per episode
Performance improvement (first 10 vs last 10 episodes)
Training time per episode

🚀 Usage

# Q-Learning
grid_world = GridWorld(size=3, goal=(2,2))
q_learn = QLearn(states=9, actions=4)
q_train = QTrain(grid_world, q_learn, episodes=200)
q_train.train(max_iterations=200)
q_train.get_training_stats()

# REINFORCE
policy_network = PolicyNetwork(
    input_dims=9,
    output_dims=4,
    num_nn_layers=5,
    dims_start=128
)
optimizer = optim.Adam(policy_network.parameters(), lr=0.01)
reinforce_agent = ReinforceAgent(network=policy_network, optimizer=optimizer)
rpn_learn = RPNLearn(agent=reinforce_agent, environment=grid_world, episodes=1000)
rpn_learn.train()
🔍 Key Learnings
Critical Implementation Details:
Gradient Flow: Use F.softmax() instead of manual softmax to maintain computation graph
Tensor Creation: Use torch.as_tensor() over torch.tensor() to preserve gradients
No-Grad Context: Avoid torch.no_grad() during action selection in training—gradients are needed for backprop
Normalization: Normalize discounted returns for numerical stability
State Representation: Use one-hot encoding for state vectors
Common Pitfalls Fixed:
Variable shadowing between global and local network references
Breaking gradient flow with manual tensor operations
Incorrect loss calculation using total rewards instead of individual returns
Dimension mismatches in state vector updates

📈 Results
Q-Learning (200 episodes):
Success rate: 100%
Improvement: ~52% reduction in steps (9.0 → 4.2 avg iterations)
REINFORCE (1000 episodes):
Success rate: High convergence
Demonstrates policy gradient learning on discrete action space

🛠️ Dependencies
numpy
torch
torch.nn
torch.optim
torch.nn.functional

📝 File Structure
TrainYourFirstQLearningandREINFORCEAgents.ipynb
├── GridWorld (Environment)
├── QLearn (Q-Learning Agent)
├── QTrain (Q-Learning Trainer)
├── PolicyNetwork (Neural Network)
├── ReinforceAgent (Policy Gradient Agent)
└── RPNLearn (REINFORCE Trainer)

🎓 Educational Value
This implementation serves as a hands-on comparison of:
Value-based learning (Q-Learning) vs Policy-based learning (REINFORCE)
Tabular methods vs Function approximation with neural networks
Discrete action spaces in simple environments
Exploration strategies (epsilon-greedy, stochastic sampling)
Perfect for understanding the fundamentals of reinforcement learning before tackling more complex algorithms like DQN, A3C, or PPO.
Note: This implementation prioritizes educational clarity over performance optimization. For production RL systems, consider using established libraries like Stable-Baselines3 or RLlib.
