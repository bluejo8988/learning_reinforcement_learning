import numpy as np
from typing import Tuple, Any, Dict, List

class GridWorld:
    def __init__(self, size: int, goal: Tuple[int, int], state: Tuple[int, int] = (0,0)):
        self.goal = goal
        self.state = state
        self.size = size
        self.states = self.size ** 2
        
        if not self.state_is_valid():
            raise Exception(f"Error: state {self.state} is out of bounds with size {self.size}")

        if not self.goal_is_valid():
            raise Exception(f"Error: goal {self.goal} is out of bounds with size {self.size}")

        # actions
        self.left = "left"
        self.right = "right"
        self.up = "up"
        self.down = "down"
        self.action_map = {
            self.left: (-1, 0),
            self.right: (1, 0),
            self.up: (0, 1),
            self.down: (0, -1),
        }
        self.action_set = list(self.action_map.keys())
        self.actions = len(self.action_set)

        # default rewards
        self.reward_goal = 1
        self.reward_not_goal = -.04
    
    def reset(self):
        self.state = (0, 0)

    def get_action(self, index: int) -> str:
        return self.action_set[index]

    def goal_is_valid(self) -> bool:
        return self._is_valid_tuple(self.goal)
    
    def state_is_valid(self) -> bool:
        return self._is_valid_tuple(self.state)

    def _is_valid_state_val(self, val: int) -> bool:
        return val >=0 and val < self.size
    
    def _is_valid_tuple(self, tuple_: Tuple[int,int]) -> bool:
        return (
            self._is_valid_state_val(tuple_[0]) and 
                self._is_valid_state_val(tuple_[1])
        )

    def get_state_as_int(self) -> int:
        return self.state[0] * self.size + self.state[1]

    def goal_is_reached(self) -> bool:
        return self.state == self.goal

    def update_reward_values(self, reward_goal: float, reward_not_goal: float):
        self.reward_goal = reward_goal
        self.reward_not_goal = reward_not_goal
    

    def get_reward(self, state: Tuple[int,int]) -> float:
        # bellman equation
        return self.reward_goal if self.goal_is_reached() else self.reward_not_goal

    def get_action_move(self, action_text: str) -> Tuple[int, int]:
        action_text = action_text.lower().strip()
        if action_text not in self.action_set:
            raise Exception(f"Invalid action: {action_text}. Valid actions: {self.action_set}")
    
        return self.action_map[action_text]

    def update_and_return_next_state(self, action_text: str) -> None:
        state_change = self.get_action_move(action_text)
        potential_next_state = (self.state[0] + state_change[0], self.state[1] + state_change[1])
        if not self._is_valid_tuple(potential_next_state):
            raise Exception(f"Invalid next_state: {potential_next_state}. Out of bounds with size: {self.size}")

        self.state = potential_next_state
        return potential_next_state

    
    def step(self, action: int) -> Tuple[Tuple[int, int], float]:
        action_text = self.get_action(action)
        next_state = self.update_and_return_next_state(action_text)
        self.state = next_state
        reward = self.get_reward(next_state)
        return next_state, reward
