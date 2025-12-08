import pandas as pd
import matplotlib.pyplot as plt

class PlotTrainingStats:
    def __init__(self):
        pass

    def plot_episodes_vs_iterations(self, episode_data: list[Dict[str, Any]], model_type: str) -> None:
    
        # Setup DataFrame
        df = pd.DataFrame(episode_data)
        df['Episode #'] = df.index + 1

        # Separate data by outcome
        success_mask = df['goal_reached'] == True
        fail_mask = df['goal_reached'] == False

        plt.figure(figsize=(10, 6))

        # Plot success points
        plt.scatter(df.loc[success_mask, 'Episode #'], df.loc[success_mask, 'iterations'], 
                    color='green', label='Success (Goal Reached)', alpha=0.7, s=50)

        # Plot fail points
        plt.scatter(df.loc[fail_mask, 'Episode #'], df.loc[fail_mask, 'iterations'], 
                    color='red', label='Fail (Goal Not Reached)', alpha=0.7, s=50)

        plt.title(f"Model: {model_type} - Agent Performance: Iterations (Steps) vs. Episode Number")
        plt.xlabel('Episode Number')
        plt.ylabel('Iterations (Steps)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(title='Outcome')

        # Ensure the y-axis starts at 0
        plt.ylim(bottom=0)

        plt.show()

        # save plot as png
        file_name = f"iterations_vs_episode_performance_{model_type}.png"
        plt.savefig(file_name)
        plt.close()

        print("Scatter plot showing Iterations per Episode, colored by success, has been generated as 'iterations_vs_episode_performance.png'.")



    def plot_time_vs_iterations(self, episode_data: list[Dict[str, Any]], model_type: str) -> None:
        # plot time versus iterations on episode data
        df = pd.DataFrame(episode_data)
        plt.figure(figsize=(10, 6))

        # plot time vs iterations
        plt.scatter(df['iterations'], df['time'], color='blue', alpha=0.7, s=50)
        # add color coding for success vs fail
        success_mask = df['goal_reached'] == True
        fail_mask = df['goal_reached'] == False
        plt.scatter(df.loc[success_mask, 'iterations'], df.loc[success_mask, 'time'], 
                    color='green', label='Success (Goal Reached)', alpha=0.7, s=50)
        plt.scatter(df.loc[fail_mask, 'iterations'], df.loc[fail_mask, 'time'], 
                    color='red', label='Fail (Goal Not Reached)', alpha=0.7, s=50)
        plt.legend(title='Outcome')

        plt.title(f"Model: {model_type} - Agent Performance: Time vs. Iterations (Steps)")
        plt.xlabel('Iterations (Steps)')
        plt.ylabel('Time (seconds)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.ylim(bottom=0)
        plt.xlim(left=0)
        plt.show()

        # save plot as png
        file_name = f"time_vs_iterations_performance_{model_type}.png"
        plt.savefig(file_name)
        plt.close()
        print(f"Scatter plot showing Time per Iterations, colored by success, has been generated as '{file_name}'.")
