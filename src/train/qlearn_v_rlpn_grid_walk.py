from ..src.environments.GridWorld import GridWorld
from ..src.agents.QLearn import QLearn
from ..src.agents.QTrain import QTrain
from ..src.agents.PolicyNetwork import PolicyNetwork
from ..src.agents.ReinforceAgent import ReinforceAgent
from ..src.agents.RPNLearn import RPNLearn
from ..src.utils.TrainingStatsPrinter import TrainingStatsPrinter
from ..src.utils.PlotTrainingStats import PlotTrainingStats

import torch.optim as optim
import torch.nn.functional as F
from typing import Any, Dict


def train_eval_agents() -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    """
    Trains and evaluates both a Q-Learning agent and a REINFORCEMENT Learning Network agent
    Returns:
        tuple[list[Dict[str, Any]], list[Dict[str, Any]]]: 
            A tuple containing two lists of dictionaries with training data for each agent
    """
    # Reset grid world
    grid_world = GridWorld(size=3, goal=(2,2))
    grid_world.reset()
    x = torch.zeros(grid_world.states, dtype=torch.int16)
    x[0] = 1 # start at 0, 0
    print("\nGrid world states and actions:\n")
    print("grid_world.states", grid_world.states)
    print("grid_world.actions", grid_world.actions)

    print("\nTrain QLearning value function...\n")
    q_learn = QLearn(grid_world.states, grid_world.actions)
    q_train = QTrain(grid_world, q_learn, episodes=200)
    q_train.train(max_iterations=200)


    # Reset grid world for REINFORCEMENT learning, start at (0,0)
    grid_world.reset()


    print("\nTrain REINFORCEMENT Learning Network...\n")
    policy_network = PolicyNetwork(
        input_dims = grid_world.states, # num_states
        output_dims = grid_world.actions, # num_actions
        num_nn_layers = 5, 
        dims_start = 128,
        dims_method = "constant",
        activation_fn = F.relu,
    )

    optimizer = optim.Adam(policy_network.parameters(), lr=0.0005, weight_decay=1e-5)
    reinforce_agent = ReinforceAgent(
        network=policy_network,
        gamma=.99,
        optimizer=optimizer,
    )

    rpn_learn = RPNLearn(
        agent=reinforce_agent,
        environment=grid_world,
        episodes=200,
        selection_fn="stochastic",
        iterations=100,
    )

    rpn_learn.train()

    return q_train.get_training_data(), rpn_learn.get_training_data()


def pprint_stats(
        q_learning_episode_data: list[Dict[str, Any]],
        rpn_learning_episode_data: list[Dict[str, Any]]
) -> None:
    training_stats_printer = TrainingStatsPrinter()
    print("\n\n")
    training_stats_printer.pprint_training_stats(
        episode_data=q_learning_episode_data,
        model_type="Q-Learning",
    )

    print("\n\n")
    training_stats_printer.pprint_training_stats(
        episode_data=rpn_learning_episode_data,
        model_type="REINFORCEMENT Learning Network",
    )


    print("\n\n")
    training_stats_printer.pprint_compare_training_stats(
        episode_data_1=q_learning_episode_data,
        model_type_1="Q-Learning",
        episode_data_2=rpn_learning_episode_data,
        model_type_2="REINFORCEMENT Learning Network",
    )  

    def plot_performance(
        q_learning_episode_data: list[Dict[str, Any]],
        rpn_learning_episode_data: list[Dict[str, Any]]
    ) -> None:
        plot_stats = PlotTrainingStats()
        plot_stats.plot_episodes_vs_iterations(
            episode_data=q_learning_episode_data,
            model_type="Q-Learning",
        )
        plot_stats.plot_time_vs_iterations(
            episode_data=q_learning_episode_data,
            model_type="Q-Learning",
        )
        plot_stats.plot_episodes_vs_iterations(
            episode_data=rpn_learning_episode_data,
            model_type="REINFORCEMENT Learning Network",
        )
        plot_stats.plot_time_vs_iterations(
            episode_data=rpn_learning_episode_data,
            model_type="REINFORCEMENT Learning Network",
        )

if __name__ == "__main__":
    q_data, rpn_data = train_eval_agents()
    pprint_stats(q_data, rpn_data)
    plot_performance(q_data, rpn_data)
