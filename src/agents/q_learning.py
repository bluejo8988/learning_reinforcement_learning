import numpy as np
import time
from typing import Any, Dict, List, Optional, Tuple
from ..environments.grid_world import GridWorld # Relative import

class QLearn:
    def __init__(self, states: int, actions: int):
        self.states = states
        self.actions = actions
        self.q_grid = np.zeros((self.states, self.actions))

    def bellman_update(
        self, 
        state: int,
        next_state: int,
        action: int,
        reward_incremental: float,
        alpha: float = .1,
        gamma: float = .9,
    ) -> None:
        curr_state_reward = self.q_grid[state, action]
        # Q(s,a) = Q(s,a) + alpha * (R + gamma * max(Q(s', a')) - Q(s,a))
        new_reward = reward_incremental + gamma * np.max(self.q_grid[next_state, :])
        final_reward = curr_state_reward + alpha * (new_reward - curr_state_reward)
        self.q_grid[state, action] = final_reward


    def is_list_empty(self, l: np.ndarray) -> bool:
        # Check if all values are 0
        return np.sum(l) == 0


    def choose_action(self, state: int, epsilon: float) -> int:
        if epsilon <= 0 or epsilon >= 1:
            # Handle the case where epsilon decays below 0 or reaches 1
            if epsilon <= 0:
                epsilon = 0.0001
            elif epsilon >= 1:
                epsilon = 0.9999
        
        if np.random.uniform(0, 1) <= epsilon:
            # Exploration: choose random action
            return np.random.choice(self.actions)
        else:
            # Exploitation: choose best action
            options = self.q_grid[state, :]
            # If Q-values are all zero (uninitialized), choose randomly
            return np.argmax(options) if not self.is_list_empty(options) else np.random.choice(self.actions)

class QTrain:
    def __init__(
        self, 
        grid_world: GridWorld,
        q_learn: QLearn,
        episodes: int = 100,
    ):
        self.episodes = episodes # n training episodes
        self.grid_world = grid_world
        self.q_learn = q_learn

        if self.grid_world.states != self.q_learn.states:
            raise Exception(f"Unequal number of states: grid_world has {self.grid_world.states} "
                f"and q_learn has {self.q_learn.states}")
        
        # training data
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


    def train(self, max_iterations: int = 100):
        for i in range(self.episodes):
            # Epsilon decay from 0.25 down to a minimum of 0.1
            epsilon = max(.1, .25 - i / self.episodes) 
            iteration = 0
            start_time = time.time()
            
            # Start episode loop
            while not self.grid_world.goal_is_reached() and iteration < max_iterations:
                curr_state_as_int = self.grid_world.get_state_as_int()
                next_action = self.q_learn.choose_action(
                    state=curr_state_as_int,
                    epsilon=epsilon,
                )

                try:
                    # Attempt the step in the environment
                    next_state, action_reward = self.grid_world.step(next_action)
                    next_state_as_int = self.grid_world.get_state_as_int()
                    
                    self.q_learn.bellman_update(
                        state=curr_state_as_int,
                        next_state=next_state_as_int,
                        action=next_action,
                        reward_incremental=action_reward,
                    )
                except Exception:
                    # If action leads to an invalid state (out of bounds)
                    self.q_learn.bellman_update(
                        state=curr_state_as_int,
                        next_state=curr_state_as_int, # stay in same state
                        action=next_action,
                        reward_incremental=-1.0, # large penalty
                    )
                iteration += 1
            
            # Final update if max_iterations reached without finding the goal
            goal_reached = self.grid_world.goal_is_reached()
            if not goal_reached:
                # Calculate penalty based on remaining distance (as per notebook logic)
                distance_to_goal = np.sqrt(np.sum(np.square(np.array(self.grid_world.goal) - np.array(self.grid_world.state))))
                incomplete_reward = -.01 * distance_to_goal
                
                # Perform one final Bellman update
                self.q_learn.bellman_update(
                    state=curr_state_as_int,
                    next_state=curr_state_as_int, 
                    action=next_action,
                    reward_incremental=incomplete_reward,
                )

            # Record episode statistics
            end_time = time.time()
            episode_stats = self._get_episode_obj(
                iterations=iteration,
                goal_reached=goal_reached,
                time=end_time - start_time,
            )
            self.episode_data.append(episode_stats)

            self.grid_world.reset()


    def get_training_data(self) -> List[Dict[str, Any]]:
        return self.episode_data
import numpy as np
import time
from typing import Any, Dict, List, Optional, Tuple
from ..environments.grid_world import GridWorld # Relative import

class QLearn:
    def __init__(self, states: int, actions: int):
        self.states = states
        self.actions = actions
        self.q_grid = np.zeros((self.states, self.actions))

    def bellman_update(
        self, 
        state: int,
        next_state: int,
        action: int,
        reward_incremental: float,
        alpha: float = .1,
        gamma: float = .9,
    ) -> None:
        curr_state_reward = self.q_grid[state, action]
        # Q(s,a) = Q(s,a) + alpha * (R + gamma * max(Q(s', a')) - Q(s,a))
        new_reward = reward_incremental + gamma * np.max(self.q_grid[next_state, :])
        final_reward = curr_state_reward + alpha * (new_reward - curr_state_reward)
        self.q_grid[state, action] = final_reward


    def is_list_empty(self, l: np.ndarray) -> bool:
        # Check if all values are 0
        return np.sum(l) == 0


    def choose_action(self, state: int, epsilon: float) -> int:
        if epsilon <= 0 or epsilon >= 1:
            # Handle the case where epsilon decays below 0 or reaches 1
            if epsilon <= 0:
                epsilon = 0.0001
            elif epsilon >= 1:
                epsilon = 0.9999
        
        if np.random.uniform(0, 1) <= epsilon:
            # Exploration: choose random action
            return np.random.choice(self.actions)
        else:
            # Exploitation: choose best action
            options = self.q_grid[state, :]
            # If Q-values are all zero (uninitialized), choose randomly
            return np.argmax(options) if not self.is_list_empty(options) else np.random.choice(self.actions)

class QTrain:
    def __init__(
        self, 
        grid_world: GridWorld,
        q_learn: QLearn,
        episodes: int = 100,
    ):
        self.episodes = episodes # n training episodes
        self.grid_world = grid_world
        self.q_learn = q_learn

        if self.grid_world.states != self.q_learn.states:
            raise Exception(f"Unequal number of states: grid_world has {self.grid_world.states} "
                f"and q_learn has {self.q_learn.states}")
        
        # training data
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


    def train(self, max_iterations: int = 100):
        for i in range(self.episodes):
            # Epsilon decay from 0.25 down to a minimum of 0.1
            epsilon = max(.1, .25 - i / self.episodes) 
            iteration = 0
            start_time = time.time()
            
            # Start episode loop
            while not self.grid_world.goal_is_reached() and iteration < max_iterations:
                curr_state_as_int = self.grid_world.get_state_as_int()
                next_action = self.q_learn.choose_action(
                    state=curr_state_as_int,
                    epsilon=epsilon,
                )

                try:
                    # Attempt the step in the environment
                    next_state, action_reward = self.grid_world.step(next_action)
                    next_state_as_int = self.grid_world.get_state_as_int()
                    
                    self.q_learn.bellman_update(
                        state=curr_state_as_int,
                        next_state=next_state_as_int,
                        action=next_action,
                        reward_incremental=action_reward,
                    )
                except Exception:
                    # If action leads to an invalid state (out of bounds)
                    self.q_learn.bellman_update(
                        state=curr_state_as_int,
                        next_state=curr_state_as_int, # stay in same state
                        action=next_action,
                        reward_incremental=-1.0, # large penalty
                    )
                iteration += 1
            
            # Final update if max_iterations reached without finding the goal
            goal_reached = self.grid_world.goal_is_reached()
            if not goal_reached:
                # Calculate penalty based on remaining distance (as per notebook logic)
                distance_to_goal = np.sqrt(np.sum(np.square(np.array(self.grid_world.goal) - np.array(self.grid_world.state))))
                incomplete_reward = -.01 * distance_to_goal
                
                # Perform one final Bellman update
                self.q_learn.bellman_update(
                    state=curr_state_as_int,
                    next_state=curr_state_as_int, 
                    action=next_action,
                    reward_incremental=incomplete_reward,
                )

            # Record episode statistics
            end_time = time.time()
            episode_stats = self._get_episode_obj(
                iterations=iteration,
                goal_reached=goal_reached,
                time=end_time - start_time,
            )
            self.episode_data.append(episode_stats)

            self.grid_world.reset()


    def get_training_data(self) -> List[Dict[str, Any]]:
        return self.episode_data
