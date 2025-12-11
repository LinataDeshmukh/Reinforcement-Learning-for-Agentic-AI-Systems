"""Simple simulator for quick learning curve generation.

For comprehensive analysis with statistical validation, use experiments/analysis.py instead.
"""

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.agents.difficulty_bandit import Context, ThompsonSamplingBandit
from src.agents.q_learning_planner import QLearningPlanner
from src.env.quiz_env import QuizEnv


def synthetic_questions():
    qs = []
    for diff in ["easy", "medium", "hard"]:
        for i in range(5):
            qs.append(
                {
                    "id": f"{diff}-{i}",
                    "subject": "math",
                    "difficulty": diff,
                    "question": f"Stub {diff} question {i}",
                    "options": ["a", "b", "c", "d"],
                    "answer": "a",
                    "explanation": "stub",
                }
            )
    return qs


def simulate(episodes: int = 500):
    env = QuizEnv(synthetic_questions())
    bandit = ThompsonSamplingBandit()
    planner = QLearningPlanner()
    rewards = []
    for _ in range(episodes):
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
        diff = bandit.select_arm(ctx)
        q = env.sample_question(diff)
        # synthetic learner: prob correct drops with difficulty
        base_p = {"easy": 0.8, "medium": 0.55, "hard": 0.35}[diff]
        correct = random.random() < base_p
        user_answer = q["answer"] if correct else "b"
        response_time = random.uniform(3, 10)
        reward, state = env.step(q, user_answer, response_time)
        action = planner.select_action(state)
        planner.update(state, action, reward, state)
        bandit.update(diff, max(0.0, min(1.0, reward / 2)))
        rewards.append(reward)
    return rewards


def plot_rewards(rewards, out_path: Path):
    """Plot learning curve with smoothing and convergence analysis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Raw rewards
    ax1.plot(rewards, alpha=0.3, label="Raw rewards", color='lightblue', linewidth=0.5)
    
    # Smoothed curve
    window = 20
    if len(rewards) >= window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        ax1.plot(range(window - 1, len(rewards)), smoothed, label=f"Moving avg (window={window})", 
                linewidth=2, color='blue')
    
    # Convergence detection
    if len(rewards) >= window * 2:
        # Simple convergence: check if last 20% is stable
        last_portion = rewards[-len(rewards)//5:]
        if np.std(last_portion) < 0.1:
            convergence_ep = int(len(rewards) * 0.8)
            ax1.axvline(x=convergence_ep, color='green', linestyle='--', 
                       label=f"Estimated convergence (ep {convergence_ep})")
    
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.set_title("Learning Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Reward distribution over time
    n = len(rewards)
    early = rewards[:n//3]
    mid = rewards[n//3:2*n//3]
    late = rewards[2*n//3:]
    
    ax2.hist(early, bins=15, alpha=0.5, label=f"Early ({len(early)} eps)", density=True)
    ax2.hist(mid, bins=15, alpha=0.5, label=f"Mid ({len(mid)} eps)", density=True)
    ax2.hist(late, bins=15, alpha=0.5, label=f"Late ({len(late)} eps)", density=True)
    ax2.set_xlabel("Reward")
    ax2.set_ylabel("Density")
    ax2.set_title("Reward Distribution Over Time")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {out_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rewards = simulate(args.episodes)
    print(f"Avg reward: {sum(rewards)/len(rewards):.3f}")
    if args.plot:
        plot_rewards(rewards, Path("experiments/figures/learning_curve.png"))


if __name__ == "__main__":
    main()

