import pandas as pd
import matplotlib.pyplot as plt
from typing import Any, Dict, Optional

class TrainingStatsPrinter:
    def __init__(self):
        self.header_divider = "=" * 50
        self.section_divider = "-" * 50

    def _calculate_block_stats(self, block: list[Dict[str, Any]]) -> tuple[float, float, float]:
        n = len(block)
        avg_iterations = sum(i["iterations"] for i in block) / n
        avg_time = sum(i["time"] for i in block) / n
        avg_success = sum(i["goal_reached"] for i in block) / n
        return avg_iterations, avg_time, avg_success

    def _calculate_overall_stats(self, episode_data: list[Dict[str, Any]]) -> tuple[int, int, float]:
        total = len(episode_data)
        passed = sum(i.get("goal_reached") for i in episode_data)
        success_rate = (passed / total) * 100
        return total, passed, success_rate
    
    def _calculate_percent_change(self, old: int | float, new: int | float) -> float:
        return ((new - old) / old) * 100

    def pprint_training_stats(self, episode_data: list[Dict[str, Any]], model_type: str) -> None:
        if len(episode_data) < 10:
            print("""Not enough episodes to calculate full statistics (need at least 10).
                Try training with more than 10 episodes.""")
            return

        # 1/ Overall stats
        total, passed, success_rate = self._calculate_overall_stats(episode_data)
        
        self.header_divider = "=" * 50
        self.section_divider = "-" * 50
        print("\n" + self.header_divider)
        print(f" TRAINING PERFORMANCE SUMMARY: {model_type}")
        print(self.header_divider)
        print(f"Total episodes completed: {total}")
        print(f"Success rate: {success_rate:.2f}% ({passed} wins)")
        print(self.section_divider)


        # 2/ Calculate block stats
        first_10 = episode_data[:10]
        last_10 = episode_data[-10:]

        first_10_avg_iterations, first_10_avg_time, first_10_avg_success = self._calculate_block_stats(first_10)
        last_10_avg_iterations, last_10_avg_time, last_10_avg_success = self._calculate_block_stats(last_10)

        # 3/ Print block stats
        print(f"** {len(first_10)} Initial Episodes (frist 10) **")
        print(f"Average iterations:       {first_10_avg_iterations:.2f}")
        print(f"Average time:             {first_10_avg_time:.4f} seconds")
        print(self.section_divider)
        
        print(f"** {len(last_10)} Final Episodes (last 10) **")
        print(f"Average iterations:       {last_10_avg_iterations:.2f}")
        print(f"Average time:             {last_10_avg_time:.4f} seconds")
        print(self.section_divider)


        # 4/ Print improvement stats
        iter_improvement_pct = self._calculate_percent_change(first_10_avg_iterations, last_10_avg_iterations)
        time_improvement_pct = self._calculate_percent_change(first_10_avg_time, last_10_avg_time)
        success_improvement_pct = self._calculate_percent_change(first_10_avg_success, last_10_avg_success)

        print("** Improvement (last 10 vs. first 10) **")
        print(f"Iteration reduction:      {iter_improvement_pct:.2f}% (fewer steps is better)")
        print(f"Time change:              {time_improvement_pct:.4f}%")
        print(f"Success change:           {success_improvement_pct:.4f}% (expect 0% change)")
        print(self.section_divider)

        # 5/ Convergence rate calculations
        window = 10
        target_iterations_to_success = 4.8
        total_iterations_to_converge, E_TIR, time_to_converge = self.calculate_iterations_to_converge(
            episode_data=episode_data,
            window_size=window,
            target_iterations_rate=target_iterations_to_success,
        )

        print(f"** Convergence Statistics **")
        if not total_iterations_to_converge:
            print(f"Did not converge to target iteration rate ({total_iterations_to_converge:.1f}) within {len(episode_data)} episodes.")
        else:
            print(f"Total iterations to converge: {total_iterations_to_converge}")
            print(f"Convergence episode (E_TIR): {E_TIR}")
            print(f"Time to converge: {time_to_converge}")
            print(f"Target iterations rate: {target_iterations_to_success}")
            print(f"Window size: {window}")
            print(f"Message: converged at episode {E_TIR} (i.e., average iterations maintained at <= {target_iterations_to_success:.1f} over the preceding {window} episodes).")
            # $$\text{Convergence Rate}_{\text{Steps}} = \frac{\Delta \text{Performance}}{\Delta \text{Episode}} 
                                # = \frac{\text{AvgSteps}_{B} - \text{AvgSteps}_{A}}{E_{B} - E_{A}}$$

        print(self.header_divider)


    def pprint_compare_training_stats(
        self, 
        episode_data_1: list[Dict[str, Any]], 
        model_type_1: str,
        episode_data_2: list[Dict[str, Any]], 
        model_type_2: str,
    ) -> None:
        if len(episode_data_1) < 10 or len(episode_data_1) < 10:
            print("""Not enough episodes to calculate full statistics (need at least 10).
                Try training with more than 10 episodes.""")
            return

        window = 10
        target_iterations_to_success = 4.8

        # Model 1 stats
        total_1, passed_1, success_rate_1 = self._calculate_overall_stats(episode_data_1)

        first_10_1 = episode_data_1[:10]
        last_10_1= episode_data_1[-10:]
        first_10_avg_iterations_1, first_10_avg_time_1, first_10_avg_success_1 = self._calculate_block_stats(first_10_1)
        last_10_avg_iterations_1, last_10_avg_time_1, last_10_avg_success_1 = self._calculate_block_stats(last_10_1)
        total_iterations_to_converge_1, E_TIR_1, time_converge_1 = self.calculate_iterations_to_converge(
            episode_data=episode_data_1,
            window_size=window,
            target_iterations_rate=target_iterations_to_success,
        )

        # Model 2 stats
        total_2, passed_2, success_rate_2 = self._calculate_overall_stats(episode_data_2)

        first_10_2 = episode_data_2[:10]
        last_10_2= episode_data_2[-10:]
        first_10_avg_iterations_2, first_10_avg_time_2, first_10_avg_success_2 = self._calculate_block_stats(first_10_2)
        last_10_avg_iterations_2, last_10_avg_time_2, last_10_avg_success_2 = self._calculate_block_stats(last_10_2)
        total_iterations_to_converge_2, E_TIR_2, time_converge_2 = self.calculate_iterations_to_converge(
            episode_data=episode_data_2,
            window_size=window,
            target_iterations_rate=target_iterations_to_success,
        )

        # Print comparative stats
        print("\n" + self.header_divider)
        print(f"COMPARATIVE TRAINING PERFORMANCE SUMMARY: {model_type_1} vs. {model_type_2}")
        print(self.header_divider)
        print(f"{model_type_1} - total episodes completed: {total_1}, Success rate: {success_rate_1:.2f}% ({passed_1} wins)")
        print(f"{model_type_2} - total episodes completed: {total_2}, Success rate: {success_rate_2:.2f}% ({passed_2} wins)")
        print(self.header_divider)

        print(self.section_divider)
        print(f"** Improvement from {model_type_1} to {model_type_2} (last 10) **")
        iter_improvement_pct = self._calculate_percent_change(last_10_avg_iterations_1,
            last_10_avg_iterations_2)
        time_improvement_pct = self._calculate_percent_change(last_10_avg_time_1,
            last_10_avg_time_2)
        success_improvement_pct = self._calculate_percent_change(last_10_avg_success_1,
            last_10_avg_success_2)
        
        print(f"Iteration change:         {iter_improvement_pct:.2f}% ({last_10_avg_iterations_2 - last_10_avg_iterations_1} delta)")
        print(f"Time change:              {time_improvement_pct:.4f}% ({last_10_avg_time_2 - last_10_avg_time_1} delta)")
        print(f"Success change:              {success_improvement_pct:.4f}% (expect 0% change) ({last_10_avg_success_2 - last_10_avg_success_1} delta)")
        
        print(f"Convergence change {model_type_2} vs {model_type_1}:\n")
        if not total_iterations_to_converge_1:
            print(f"Did not converge to target iteration rate ({total_iterations_to_converge_1:.1f}) within {len(episode_data_1)} episodes.")
            return
        if not total_iterations_to_converge_2:
            print(f"Did not converge to target iteration rate ({total_iterations_to_converge_1:.1f}) within {len(episode_data_1)} episodes.")
            return

        E_TIR_improvement_pct = self._calculate_percent_change(E_TIR_2, E_TIR_1)
        iterations_converge_improvement_pct = self._calculate_percent_change(total_iterations_to_converge_2, total_iterations_to_converge_1)
        time_converge_improvement_pct = self._calculate_percent_change(time_converge_2, time_converge_1)
        print(f"Total iterations to converge change: {iterations_converge_improvement_pct:.2f}% ({total_iterations_to_converge_2 - total_iterations_to_converge_1} delta)")
        print(f"Time to converge change: {time_converge_improvement_pct:.2f}% ({time_converge_2 - time_converge_1} delta)")
        print(f"Convergence episode (E_TIR) change: {E_TIR_improvement_pct:.2f}% ({E_TIR_2 - E_TIR_1} delta)")
        print("\n")
        print(f"Target iterations to converge: {target_iterations_to_success}")
        print(f"Window size: {window}")
        print(self.section_divider)



    def calculate_iterations_to_converge(
        self,
        episode_data: list[Dict[str, Any]],
        target_iterations_rate: float = 4.8,
        window_size: int = 10,
    ) -> tuple[Optional[int], Optional[int], Optional[float]]:
        """
        Computes the total iterations and episode index required to converge to a stable 
        target average iteration rate (efficiency) over a rolling window.
        """
        if len(episode_data) < window_size:
            return None, None

        df = pd.DataFrame(episode_data)
        
        # Calculate the rolling average iterations
        df['rolling_avg_iterations'] = df['iterations'].rolling(window=window_size).mean()

        # Find the first episode where the rolling average iterations meets the target
        # The agent is considered converged when average iterations <= TIR
        convergence_point = df[
            (df.index >= window_size - 1) & 
            (df['rolling_avg_iterations'] <= target_iterations_rate)
        ]

        if convergence_point.empty:
            return None, None

        # The index of the first episode that converged
        E_TIR = convergence_point.index[0] + 1  # +1 because index is 0-based

        # Calculate the total cumulative iterations up to and including the convergence episode
        total_iterations_to_converge = df['iterations'].iloc[:E_TIR].sum()
        # Calculate the total time up to and including the convergence episode
        time_to_converge = df['time'].iloc[:E_TIR].sum()
        
        return total_iterations_to_converge, E_TIR, time_to_converge
