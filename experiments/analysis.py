"""Statistical analysis and visualization for RL learning curves.

This module provides:
- Learning curve generation with convergence analysis
- Statistical validation across multiple runs
- Baseline comparisons
- Convergence detection
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

from src.agents.difficulty_bandit import Context, ThompsonSamplingBandit
from src.agents.q_learning_planner import QLearningPlanner
from src.env.quiz_env import QuizEnv


def synthetic_questions():
    """Generate synthetic questions for simulation."""
    qs = []
    for diff in ["easy", "medium", "hard"]:
        for i in range(10):  # More questions per difficulty
            qs.append(
                {
                    "id": f"{diff}-{i}",
                    "subject": "math",
                    "difficulty": diff,
                    "question": f"Stub {diff} question {i}",
                    "options": ["a", "b", "c", "d"],
                    "answer": "a",
                    "explanation": "stub",
                    "hint": "Think carefully",
                }
            )
    return qs


def simulate_episode(env: QuizEnv, bandit: ThompsonSamplingBandit, planner: QLearningPlanner, 
                     max_steps: int = 100) -> Dict:
    """Run a single episode and return metrics."""
    episode_rewards = []
    episode_accuracies = []
    difficulty_selections = {"easy": 0, "medium": 0, "hard": 0}
    actions_selected = {"ask_question": 0, "give_hint": 0, "show_explanation": 0}
    
    # Reset environment
    env.total = 0
    env.correct = 0
    env.streak = 0
    env.avg_time = 6.0
    env.frustration = 0.0
    env.points = 0.0
    env.history = []
    
    for step in range(max_steps):
        recent_acc = env.get_recent_accuracy(window=3)
        overall_acc = env.correct / env.total if env.total else 0.5
        last_difficulty = env.history[-1]["difficulty"] if env.history else "medium"
        last_correct = env.history[-1]["correct"] if env.history else True
        consecutive_same = env.get_consecutive_at_level(last_difficulty) if env.history else 0
        
        ctx = Context(
            recent_accuracy=recent_acc,
            overall_accuracy=overall_acc,
            avg_time=env.avg_time,
            frustration=env.frustration,
            last_difficulty=last_difficulty,
            last_correct=last_correct,
            streak=env.streak,
            consecutive_same_level=consecutive_same,
        )
        
        # Select difficulty using bandit
        diff = bandit.select_arm(ctx)
        difficulty_selections[diff] += 1
        
        # Sample question
        q = env.sample_question(diff)
        
        # Synthetic learner: probability correct varies by difficulty
        base_p = {"easy": 0.8, "medium": 0.55, "hard": 0.35}[diff]
        correct = random.random() < base_p
        user_answer = q["answer"] if correct else "b"
        response_time = random.uniform(3, 10)
        
        # Step environment
        reward, state = env.step(q, user_answer, response_time)
        episode_rewards.append(reward)
        episode_accuracies.append(env.correct / env.total if env.total > 0 else 0.0)
        
        # Update Q-learning
        action = planner.select_action(state)
        actions_selected[action] += 1
        planner.update(state, action, reward, state)
        
        # Update bandit
        normalized_reward = max(0.0, min(1.0, (reward + 0.3) / 1.6))
        bandit.update(diff, normalized_reward)
    
    return {
        "rewards": episode_rewards,
        "accuracies": episode_accuracies,
        "difficulty_selections": difficulty_selections,
        "actions_selected": actions_selected,
        "final_accuracy": env.correct / env.total if env.total > 0 else 0.0,
        "total_reward": sum(episode_rewards),
        "avg_reward": np.mean(episode_rewards) if episode_rewards else 0.0,
    }


def simulate_baseline(env: QuizEnv, max_steps: int = 100, strategy: str = "fixed_medium") -> Dict:
    """Simulate baseline strategy (no RL).
    
    Args:
        strategy: "fixed_medium", "fixed_easy", "fixed_hard", or "random"
    """
    episode_rewards = []
    episode_accuracies = []
    
    # Reset environment
    env.total = 0
    env.correct = 0
    env.streak = 0
    env.avg_time = 6.0
    env.frustration = 0.0
    env.points = 0.0
    env.history = []
    
    for step in range(max_steps):
        if strategy == "fixed_medium":
            diff = "medium"
        elif strategy == "fixed_easy":
            diff = "easy"
        elif strategy == "fixed_hard":
            diff = "hard"
        else:  # random
            diff = random.choice(["easy", "medium", "hard"])
        
        q = env.sample_question(diff)
        base_p = {"easy": 0.8, "medium": 0.55, "hard": 0.35}[diff]
        correct = random.random() < base_p
        user_answer = q["answer"] if correct else "b"
        response_time = random.uniform(3, 10)
        
        reward, _ = env.step(q, user_answer, response_time)
        episode_rewards.append(reward)
        episode_accuracies.append(env.correct / env.total if env.total > 0 else 0.0)
    
    return {
        "rewards": episode_rewards,
        "accuracies": episode_accuracies,
        "final_accuracy": env.correct / env.total if env.total > 0 else 0.0,
        "total_reward": sum(episode_rewards),
        "avg_reward": np.mean(episode_rewards) if episode_rewards else 0.0,
    }


def run_multiple_simulations(n_runs: int = 10, episodes_per_run: int = 500, 
                            max_steps: int = 100, use_baseline: bool = False) -> Dict:
    """Run multiple simulations and collect statistics."""
    all_runs = []
    baseline_runs = {"fixed_medium": [], "fixed_easy": [], "fixed_hard": [], "random": []}
    
    for run_idx in range(n_runs):
        env = QuizEnv(synthetic_questions())
        
        if not use_baseline:
            # RL method
            bandit = ThompsonSamplingBandit()
            planner = QLearningPlanner()
            
            run_rewards = []
            run_accuracies = []
            
            for episode in range(episodes_per_run):
                result = simulate_episode(env, bandit, planner, max_steps)
                run_rewards.append(result["rewards"])
                run_accuracies.append(result["accuracies"])
            
            all_runs.append({
                "rewards_per_episode": run_rewards,
                "accuracies_per_episode": run_accuracies,
                "final_accuracy": result["final_accuracy"],
                "total_reward": result["total_reward"],
                "avg_reward": result["avg_reward"],
            })
        else:
            # Baseline methods
            for strategy in baseline_runs.keys():
                result = simulate_baseline(env, max_steps, strategy)
                baseline_runs[strategy].append(result)
    
    if use_baseline:
        return {"baselines": baseline_runs}
    else:
        return {"runs": all_runs}


def calculate_convergence(rewards: List[float], window: int = 50, threshold: float = 0.01) -> Optional[int]:
    """Detect convergence point where reward stabilizes.
    
    Returns:
        Episode number where convergence detected, or None if not converged
    """
    if len(rewards) < window * 2:
        return None
    
    # Calculate rolling standard deviation
    for i in range(window, len(rewards) - window):
        recent_window = rewards[i-window:i]
        next_window = rewards[i:i+window]
        
        std_recent = np.std(recent_window)
        std_next = np.std(next_window)
        mean_diff = abs(np.mean(recent_window) - np.mean(next_window))
        
        # Converged if std is low and means are similar
        if std_recent < threshold and std_next < threshold and mean_diff < threshold:
            return i
    
    return None


def fit_convergence_curve(rewards: List[float]) -> Tuple[np.ndarray, Dict]:
    """Fit exponential convergence curve to rewards.
    
    Returns:
        Fitted curve values and parameters
    """
    def convergence_func(x, a, b, c):
        """Exponential convergence: y = a * (1 - exp(-b*x)) + c"""
        return a * (1 - np.exp(-b * x)) + c
    
    x = np.arange(len(rewards))
    try:
        popt, pcov = curve_fit(convergence_func, x, rewards, maxfev=5000, 
                               p0=[np.max(rewards), 0.01, np.min(rewards)])
        fitted = convergence_func(x, *popt)
        return fitted, {"a": popt[0], "b": popt[1], "c": popt[2]}
    except:
        # Fallback to simple average if fitting fails
        return np.full_like(rewards, np.mean(rewards)), {}


def plot_learning_curves(results: Dict, output_dir: Path, comparison_baselines: Optional[Dict] = None):
    """Create comprehensive learning curve visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if "runs" not in results:
        return
    
    runs = results["runs"]
    n_episodes = len(runs[0]["rewards_per_episode"])
    n_steps = len(runs[0]["rewards_per_episode"][0])
    
    # Aggregate rewards across runs
    all_rewards = np.zeros((n_episodes, n_steps))
    all_accuracies = np.zeros((n_episodes, n_steps))
    
    for run in runs:
        for ep_idx, ep_rewards in enumerate(run["rewards_per_episode"]):
            all_rewards[ep_idx] += np.array(ep_rewards)
        for ep_idx, ep_accs in enumerate(run["accuracies_per_episode"]):
            all_accuracies[ep_idx] += np.array(ep_accs)
    
    all_rewards /= len(runs)
    all_accuracies /= len(runs)
    
    # Calculate per-episode means (across steps)
    episode_means = np.mean(all_rewards, axis=1)
    episode_stds = np.std(all_rewards, axis=1)
    episode_acc_means = np.mean(all_accuracies, axis=1)
    episode_acc_stds = np.std(all_accuracies, axis=1)
    
    # 1. Learning Curve with Confidence Intervals
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Reward learning curve
    ax1 = axes[0, 0]
    x = np.arange(len(episode_means))
    ax1.plot(x, episode_means, label="RL Method", linewidth=2, color='blue')
    ax1.fill_between(x, episode_means - episode_stds, episode_means + episode_stds, 
                     alpha=0.3, color='blue')
    
    # Add baseline comparisons if provided
    if comparison_baselines:
        for strategy, baseline_runs in comparison_baselines.items():
            if baseline_runs:
                baseline_rewards = [np.mean(r["rewards"]) for r in baseline_runs]
                baseline_mean = np.mean(baseline_rewards)
                baseline_std = np.std(baseline_rewards)
                ax1.axhline(y=baseline_mean, linestyle='--', label=f"{strategy.replace('_', ' ').title()} Baseline")
                ax1.fill_between(x, baseline_mean - baseline_std, baseline_mean + baseline_std, 
                               alpha=0.2, linestyle='--')
    
    # Fit convergence curve
    fitted, params = fit_convergence_curve(episode_means)
    ax1.plot(x, fitted, '--', color='red', alpha=0.7, label=f"Convergence fit (a={params.get('a', 0):.2f})")
    
    # Detect convergence point
    convergence_ep = calculate_convergence(episode_means.tolist())
    if convergence_ep:
        ax1.axvline(x=convergence_ep, color='green', linestyle=':', 
                   label=f"Convergence detected (ep {convergence_ep})")
    
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Average Reward")
    ax1.set_title("Learning Curve: Reward Over Episodes")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy learning curve
    ax2 = axes[0, 1]
    ax2.plot(x, episode_acc_means, label="RL Method", linewidth=2, color='green')
    ax2.fill_between(x, episode_acc_means - episode_acc_stds, 
                     episode_acc_means + episode_acc_stds, alpha=0.3, color='green')
    if convergence_ep:
        ax2.axvline(x=convergence_ep, color='red', linestyle=':', 
                   label=f"Convergence (ep {convergence_ep})")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Average Accuracy")
    ax2.set_title("Learning Curve: Accuracy Over Episodes")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Rolling window analysis
    ax3 = axes[1, 0]
    window = 20
    if len(episode_means) >= window:
        rolling_mean = np.convolve(episode_means, np.ones(window)/window, mode='valid')
        rolling_std = [np.std(episode_means[max(0, i-window):i+1]) 
                      for i in range(window-1, len(episode_means))]
        ax3.plot(range(window-1, len(episode_means)), rolling_mean, 
                label=f"Rolling Mean (window={window})", linewidth=2)
        ax3.fill_between(range(window-1, len(episode_means)), 
                        np.array(rolling_mean) - np.array(rolling_std),
                        np.array(rolling_mean) + np.array(rolling_std),
                        alpha=0.3)
    else:
        ax3.plot(episode_means, label="Episode Mean", linewidth=2)
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Reward")
    ax3.set_title("Smoothed Learning Curve (Rolling Window)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Reward distribution over time
    ax4 = axes[1, 1]
    # Split into early, mid, late phases
    n = len(episode_means)
    early = episode_means[:n//3]
    mid = episode_means[n//3:2*n//3]
    late = episode_means[2*n//3:]
    
    ax4.hist(early, bins=20, alpha=0.5, label=f"Early ({len(early)} episodes)", density=True)
    ax4.hist(mid, bins=20, alpha=0.5, label=f"Mid ({len(mid)} episodes)", density=True)
    ax4.hist(late, bins=20, alpha=0.5, label=f"Late ({len(late)} episodes)", density=True)
    ax4.set_xlabel("Reward")
    ax4.set_ylabel("Density")
    ax4.set_title("Reward Distribution: Early vs Late Learning")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curves.png", dpi=300, bbox_inches='tight')
    print(f"Saved learning curves to {output_dir / 'learning_curves.png'}")
    plt.close()


def statistical_analysis(results: Dict, comparison_baselines: Optional[Dict] = None) -> Dict:
    """Perform statistical analysis on results."""
    analysis = {}
    
    if "runs" not in results:
        return analysis
    
    runs = results["runs"]
    
    # Extract final metrics
    final_rewards = [r["avg_reward"] for r in runs]
    final_accuracies = [r["final_accuracy"] for r in runs]
    
    # Basic statistics
    analysis["reward"] = {
        "mean": float(np.mean(final_rewards)),
        "std": float(np.std(final_rewards)),
        "median": float(np.median(final_rewards)),
        "min": float(np.min(final_rewards)),
        "max": float(np.max(final_rewards)),
        "q25": float(np.percentile(final_rewards, 25)),
        "q75": float(np.percentile(final_rewards, 75)),
    }
    
    analysis["accuracy"] = {
        "mean": float(np.mean(final_accuracies)),
        "std": float(np.std(final_accuracies)),
        "median": float(np.median(final_accuracies)),
        "min": float(np.min(final_accuracies)),
        "max": float(np.max(final_accuracies)),
    }
    
    # Statistical tests vs baselines
    if comparison_baselines:
        for strategy, baseline_runs in comparison_baselines.items():
            if baseline_runs:
                baseline_rewards = [r["avg_reward"] for r in baseline_runs]
                
                # T-test
                t_stat, p_value = stats.ttest_ind(final_rewards, baseline_rewards)
                
                # Effect size (Cohen's d)
                pooled_std = np.sqrt((np.std(final_rewards)**2 + np.std(baseline_rewards)**2) / 2)
                cohens_d = (np.mean(final_rewards) - np.mean(baseline_rewards)) / pooled_std if pooled_std > 0 else 0
                
                analysis[f"vs_{strategy}"] = {
                    "baseline_mean": float(np.mean(baseline_rewards)),
                    "baseline_std": float(np.std(baseline_rewards)),
                    "t_statistic": float(t_stat),
                    "p_value": float(p_value),
                    "significant": p_value < 0.05,
                    "cohens_d": float(cohens_d),
                    "improvement_pct": float((np.mean(final_rewards) - np.mean(baseline_rewards)) / np.mean(baseline_rewards) * 100),
                }
    
    return analysis


def generate_report(results: Dict, analysis: Dict, output_dir: Path):
    """Generate a text report with statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report = []
    report.append("=" * 70)
    report.append("REINFORCEMENT LEARNING ANALYSIS REPORT")
    report.append("=" * 70)
    report.append("")
    
    # Reward statistics
    report.append("## Reward Statistics")
    report.append("-" * 70)
    if "reward" in analysis:
        r = analysis["reward"]
        report.append(f"Mean Reward: {r['mean']:.4f} ± {r['std']:.4f}")
        report.append(f"Median Reward: {r['median']:.4f}")
        report.append(f"Range: [{r['min']:.4f}, {r['max']:.4f}]")
        report.append(f"IQR: [{r['q25']:.4f}, {r['q75']:.4f}]")
    report.append("")
    
    # Accuracy statistics
    report.append("## Accuracy Statistics")
    report.append("-" * 70)
    if "accuracy" in analysis:
        a = analysis["accuracy"]
        report.append(f"Mean Final Accuracy: {a['mean']:.2%} ± {a['std']:.2%}")
        report.append(f"Median Accuracy: {a['median']:.2%}")
        report.append(f"Range: [{a['min']:.2%}, {a['max']:.2%}]")
    report.append("")
    
    # Baseline comparisons
    baseline_comparisons = [k for k in analysis.keys() if k.startswith("vs_")]
    if baseline_comparisons:
        report.append("## Baseline Comparisons")
        report.append("-" * 70)
        for key in baseline_comparisons:
            comp = analysis[key]
            strategy = key.replace("vs_", "").replace("_", " ").title()
            report.append(f"\n### vs {strategy}")
            report.append(f"  RL Method: {analysis['reward']['mean']:.4f} ± {analysis['reward']['std']:.4f}")
            report.append(f"  Baseline:  {comp['baseline_mean']:.4f} ± {comp['baseline_std']:.4f}")
            report.append(f"  Improvement: {comp['improvement_pct']:+.2f}%")
            report.append(f"  Cohen's d: {comp['cohens_d']:.3f} ({'large' if abs(comp['cohens_d']) > 0.8 else 'medium' if abs(comp['cohens_d']) > 0.5 else 'small'} effect)")
            report.append(f"  T-test: t={comp['t_statistic']:.3f}, p={comp['p_value']:.4f} {'***' if comp['p_value'] < 0.001 else '**' if comp['p_value'] < 0.01 else '*' if comp['p_value'] < 0.05 else ''}")
            report.append(f"  Significant: {'Yes' if comp['significant'] else 'No'} (p < 0.05)")
    
    report.append("")
    report.append("=" * 70)
    
    report_text = "\n".join(report)
    
    # Save to file
    with open(output_dir / "analysis_report.txt", "w") as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\nSaved report to {output_dir / 'analysis_report.txt'}")


def main():
    """Main analysis pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run RL analysis with statistical validation")
    parser.add_argument("--runs", type=int, default=10, help="Number of simulation runs")
    parser.add_argument("--episodes", type=int, default=500, help="Episodes per run")
    parser.add_argument("--steps", type=int, default=100, help="Steps per episode")
    parser.add_argument("--baseline", action="store_true", help="Also run baseline comparisons")
    parser.add_argument("--output", type=str, default="experiments/results", help="Output directory")
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Running {args.runs} simulations ({args.episodes} episodes each)...")
    results = run_multiple_simulations(args.runs, args.episodes, args.steps, use_baseline=False)
    
    baseline_results = None
    if args.baseline:
        print("Running baseline comparisons...")
        baseline_results_dict = run_multiple_simulations(
            args.runs, args.episodes, args.steps, use_baseline=True
        )
        baseline_results = baseline_results_dict["baselines"]
    
    print("Performing statistical analysis...")
    analysis = statistical_analysis(results, baseline_results)
    
    print("Generating visualizations...")
    plot_learning_curves(results, output_dir, baseline_results)
    
    print("Generating report...")
    generate_report(results, analysis, output_dir)
    
    # Save raw results
    with open(output_dir / "results.json", "w") as f:
        json.dump({
            "analysis": analysis,
            "config": vars(args),
        }, f, indent=2)
    
    print(f"\nAll results saved to {output_dir}/")


if __name__ == "__main__":
    main()

