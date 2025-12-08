import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
from typing import Any, Dict, List, Optional, Tuple

# Relative imports from other modules
from ..environments.grid_world import GridWorld 
from ..models.policy_network import PolicyNetwork 

class ReinforceAgent:
    def __init__(
        self,
        network: nn.Module,
        optimizer: optim.Optimizer,
        gamma: float = .9,
        epsilon_start: float = .6,
        epsilon_end: float = .05,
        epsilon_decay: float = .95,
    ):
        self.network = network
        self.optimizer = optimizer
        self.gamma = gamma

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay


    def choose_action(self, state: torch.Tensor, method: str = "stochastic") -> Tuple[int, torch.Tensor]:
        # Compute probabilities of actions given the state
        probs = self.network(state)
        probs = probs.squeeze(0) # Remove batch dimension if present
        
        # Check for epsilon-greedy exploration
        if np.random.uniform(0, 1) < self.epsilon:
            action_idx = np.random.choice(len(probs))
            log_prob = torch.log(probs[action_idx])
        else:
            if method == "argmax":
                action_idx = torch.argmax(probs).item()
                log_prob = torch.log(probs[action_idx]) # Use log-prob of chosen action
            elif method == "stochastic":
                action_dist = torch.distributions.Categorical(probs=probs)
                action_idx_tensor = action_dist.sample()
                log_prob = action_dist.log_prob(action_idx_tensor)
                action_idx = action_idx_tensor.item()
            else:
                raise ValueError(f"Unknown selection method: {method}")

        return (action_idx, log_prob)


    def _compute_discounted_returns(
        self,
        rewards: List[float],
        discount: float = .99,
    ) -> torch.Tensor:
        discounted_returns = []
        G = 0
        # Calculate discounted return (G_t) for each step
        for r in reversed(rewards):
            G = r + discount * G
            discounted_returns.insert(0, G)
        
        discounted_returns = torch.tensor(discounted_returns, dtype=torch.float32)
        # normalize discounted returns for stability (Baseline subtraction)
        r_mean = discounted_returns.mean()
        r_std = discounted_returns.std()
        # Add a small epsilon (1e-8) to std for numerical stability
        discounted_returns = (discounted_returns - r_mean) / (r_std + 1e-8)
        return discounted_returns


    def reinforce(
        self,
        rewards: List[float],
        log_probs: List[torch.Tensor],
        discount: float = .99,
    ) -> torch.Tensor:
        if len(rewards) != len(log_probs):
            raise Exception(f"Mismatching list lengths in rewards: {len(rewards)} and log_probs: {len(log_probs)}")
        
        self.optimizer.zero_grad()
        
        # 1. Compute discounted returns (G_t)
        future_returns = self._compute_discounted_returns(rewards, discount)
        
        # 2. Compute the Policy Loss: - Sum(log(pi(a_t|s_t)) * G_t)
        policy_loss = []
        for discounted_return, log_prob in zip(future_returns, log_probs):
            policy_loss.append(-log_prob * discounted_return)

        total_loss = torch.stack(policy_loss).sum()
        
        # 3. Backpropagation and Optimization
        total_loss.backward()
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=.5)
    
        self.optimizer.step()
        
        # Decay epsilon for exploration
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return total_loss


class RPNLearn:
    def __init__(
        self,
        agent: ReinforceAgent,
        environment: GridWorld,
        episodes: int = 1000,
        selection_fn: str = "stochastic",
        iterations: int = 100,
    ):
        self.agent = agent
        self.environment = environment
        self.episodes = episodes
        self.selection_fn = selection_fn
        self.iterations = iterations
        self.episode_data: List[Dict[str, Any]] = []

    def _get_episode_obj(
        self,
        iterations: int,
        goal_reached: bool,
        time: float,
    ) -> Dict[str, Any]:
        return {
            "iterations": iterations,
            "goal_reached": goal_reached,
            "time": time,
        }

    def _initialize_input_start(self) -> Tuple[torch.Tensor, int]:
        # State (0, 0) as one-hot vector: [1, 0, 0, ...]
        x = torch.zeros(self.environment.states)
        x[0] = 1
        return x, 0

    def _update_state_vec(self, next_state: int) -> torch.Tensor:
        # Create one-hot encoded state
        state_tensor = torch.zeros(self.environment.states)
        state_tensor[next_state] = 1
        return state_tensor

    def run_episode(self, episode: int) -> None:
        i = 0

        trajectory_log_probs = []
        rewards = []
        start_time = time.time()
        self.environment.reset()
        state_vec, next_state = self._initialize_input_start()
        
        while not self.environment.goal_is_reached() and i < self.iterations:
            try:
                action_idx, log_prob = self.agent.choose_action(state_vec, method=self.selection_fn)
            except Exception as e:
                print(f"Failed to choose action at iteration {i} in episode {episode}: {e}")
                break
            
            # The original notebook handled a potential issue where log_prob could be None, 
            # though the method should always return one. We proceed assuming one is returned.
            
            try:
                # Step the environment
                _, reward = self.environment.step(action_idx)
                next_state = self.environment.get_state_as_int()
                state_vec = self._update_state_vec(next_state=next_state)
            except Exception:
                # Large penalty for hitting boundary
                reward = -1.0 
            
            trajectory_log_probs.append(log_prob)
            rewards.append(reward)
            i += 1
        
        # Update the policy network with the episode's trajectory
        self.agent.reinforce(rewards=rewards, log_probs=trajectory_log_probs, discount=self.agent.gamma)
        end_time = time.time()

        # Record episode stats
        self.episode_data.append(self._get_episode_obj(
            iterations=i, 
            goal_reached=self.environment.goal_is_reached(),
            time=end_time-start_time
        ))

    def get_training_data(self) -> List[Dict[str, Any]]:
        return self.episode_data

    def train(self) -> None:
        for e in range(self.episodes):
            self.run_episode(episode=e)
