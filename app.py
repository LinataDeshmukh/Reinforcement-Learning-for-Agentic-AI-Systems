import json
import time
import random
import math
from pathlib import Path
from typing import Dict, List
import io

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

from src.agents.difficulty_bandit import Context, ThompsonSamplingBandit
from src.agents.llm_question_generator import LLMQuestionGenerator
from src.agents.q_learning_planner import QLearningPlanner
from src.env.quiz_env import QuizEnv

QUESTIONS_FILE = Path("data/questions.json")


def load_questions_from_file() -> List[Dict]:
    """Load questions from JSON file if it exists."""
    if QUESTIONS_FILE.exists():
        try:
            with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_questions_to_file(questions: List[Dict]) -> None:
    """Save questions to JSON file with error handling."""
    if not questions:
        return  # Don't save empty lists
    
    try:
        QUESTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(QUESTIONS_FILE, 'w', encoding='utf-8') as f:
            json.dump(questions, f, indent=2, ensure_ascii=False)
    except PermissionError:
        raise IOError(f"Permission denied: Cannot write to {QUESTIONS_FILE}")
    except OSError as e:
        raise IOError(f"Failed to save questions to {QUESTIONS_FILE}: {e}")
    except Exception as e:
        raise IOError(f"Unexpected error saving questions: {e}")


def ensure_session():
    if "bandit" not in st.session_state:
        st.session_state.bandit = ThompsonSamplingBandit()
    if "planner" not in st.session_state:
        st.session_state.planner = QLearningPlanner()
    if "env" not in st.session_state:
        st.session_state.env = QuizEnv([])
    if "use_existing_questions" not in st.session_state:
        saved_questions = load_questions_from_file()
        if saved_questions:
            st.session_state.use_existing_questions = None  # Ask user
            st.session_state.saved_questions = saved_questions
        else:
            st.session_state.use_existing_questions = False  # No saved questions, need to generate
            st.session_state.saved_questions = []
    if "current_question" not in st.session_state:
        st.session_state.current_question = None
    if "llm_gen" not in st.session_state:
        st.session_state.llm_gen = LLMQuestionGenerator()
    if "question_limit" not in st.session_state:
        st.session_state.question_limit = 10
    if "questions_asked" not in st.session_state:
        st.session_state.questions_asked = 0
    if "bank_ready" not in st.session_state:
        st.session_state.bank_ready = False
    if "mode" not in st.session_state:
        st.session_state.mode = "Self-quiz"
    if "start_time" not in st.session_state:
        st.session_state.start_time = None
    if "show_statistics" not in st.session_state:
        st.session_state.show_statistics = False
    if "simulation_complete" not in st.session_state:
        st.session_state.simulation_complete = False
    if "run_multiple_experiments" not in st.session_state:
        st.session_state.run_multiple_experiments = False


def render_sidebar():
    st.sidebar.title("🎯 Quizly")
    st.sidebar.markdown("---")
    
    # Only show progress and stats if quiz has started
    quiz_started = st.session_state.questions_asked > 0 or (
        st.session_state.bank_ready and bool(st.session_state.env.questions)
    )
    
    if quiz_started:
        env: QuizEnv = st.session_state.env
        acc = env.correct / env.total if env.total else 0.0
        
        # Progress (only if questions asked)
        if st.session_state.questions_asked > 0:
            progress = st.session_state.questions_asked / st.session_state.question_limit
            st.sidebar.markdown("### 📊 Progress")
            st.sidebar.progress(progress)
            st.sidebar.caption(f"Question {st.session_state.questions_asked} of {st.session_state.question_limit}")
        
        # Stats (only if there's activity)
        if env.total > 0:
            st.sidebar.markdown("### 📈 Performance")
            col1, col2 = st.sidebar.columns(2)
            with col1:
                st.metric("Accuracy", f"{acc:.0%}")
                st.metric("Streak", env.streak)
            with col2:
                st.metric("Points", f"{env.points:.1f}")
                st.metric("Avg Time", f"{env.avg_time:.1f}s")
            
            st.sidebar.markdown("---")
            st.sidebar.markdown(f"**Frustration:** {env.frustration:.2f}")
    
    if st.sidebar.button("🔄 Reset Session", use_container_width=True):
        for key in [
            "bandit",
            "planner",
            "env",
            "current_question",
            "questions_asked",
            "bank_ready",
            "mode",
            "start_time",
            "use_existing_questions",
            "saved_questions",
        ]:
            st.session_state.pop(key, None)
        st.rerun()


def get_selection_explanation(bandit: ThompsonSamplingBandit, env: QuizEnv) -> Dict:
    """Get explanation of how difficulty was selected."""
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
    
    # Calculate probabilities (simulate selection process)
    samples = {}
    bonuses = {}
    for arm in bandit.arms:
        # Get expected theta (mean of Beta distribution)
        alpha = bandit.alpha.get(arm, 1.0)
        beta = bandit.beta.get(arm, 1.0)
        expected_theta = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5
        bonus = bandit._context_bonus(arm, ctx)
        bonuses[arm] = bonus
        samples[arm] = expected_theta + bonus
    
    # Calculate softmax probabilities
    max_sample = max(samples.values())
    import math
    exp_scores = {a: math.exp((v - max_sample) / max(bandit.temperature, 1e-3)) for a, v in samples.items()}
    z = sum(exp_scores.values())
    probs = {a: s / z for a, s in exp_scores.items()}
    
    return {
        "context": {
            "recent_accuracy": ctx.recent_accuracy,
            "overall_accuracy": ctx.overall_accuracy,
            "avg_time": ctx.avg_time,
            "frustration": ctx.frustration,
            "last_difficulty": ctx.last_difficulty,
            "last_correct": ctx.last_correct,
            "streak": ctx.streak,
        },
        "bandit_state": {
            arm: {
                "alpha": bandit.alpha.get(arm, 1.0),
                "beta": bandit.beta.get(arm, 1.0),
                "expected_success_rate": bandit.alpha.get(arm, 1.0) / (bandit.alpha.get(arm, 1.0) + bandit.beta.get(arm, 1.0)) if (bandit.alpha.get(arm, 1.0) + bandit.beta.get(arm, 1.0)) > 0 else 0.5,
            }
            for arm in bandit.arms
        },
        "bonuses": bonuses,
        "probabilities": probs,
    }


def pick_question() -> Dict:
    if st.session_state.questions_asked >= st.session_state.question_limit:
        st.session_state.current_question = None
        return {}
    env: QuizEnv = st.session_state.env
    if not env.questions:
        st.error("No questions in bank. Please generate questions first.")
        return {}
    bandit: ThompsonSamplingBandit = st.session_state.bandit
    # Get recent accuracy (last 3 questions) instead of overall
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
    
    # Store selection explanation for display
    st.session_state.last_selection_explanation = get_selection_explanation(bandit, env)
    st.session_state.last_selected_difficulty = diff
    
    try:
        q = env.sample_question(diff)
    except (ValueError, IndexError) as e:
        st.error(f"Failed to sample question: {e}")
        return {}
    if not q:
        st.error(f"Failed to sample question for difficulty: {diff}")
        return {}
    st.session_state.current_question = q
    # Reset answer submission and hint state for new question
    st.session_state.answer_submitted = False
    st.session_state.last_question_id = None
    st.session_state.hint_shown = False
    st.session_state.hint_question_id = None
    # Record when question was displayed for timing
    st.session_state.question_start_time = time.time()
    return q


def analyze_bandit_performance(bandit: ThompsonSamplingBandit, env: QuizEnv) -> Dict:
    """Analyze Thompson Sampling (Exploration Strategy) performance."""
    # Count difficulty selections from history
    diff_counts = {"easy": 0, "medium": 0, "hard": 0}
    for h in env.history:
        diff = h.get("difficulty", "unknown")
        if diff in diff_counts:
            diff_counts[diff] += 1
    
    # Beta distribution parameters
    bandit_info = {
        "arms": {},
        "total_selections": sum(diff_counts.values()),
    }
    for arm in ["easy", "medium", "hard"]:
        alpha = bandit.alpha.get(arm, 1.0)
        beta = bandit.beta.get(arm, 1.0)
        expected_success_rate = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5
        bandit_info["arms"][arm] = {
            "alpha": alpha,
            "beta": beta,
            "expected_rate": expected_success_rate,
            "times_selected": diff_counts.get(arm, 0),
        }
    
    # Context usage analysis (from recent selections)
    recent_contexts = []
    for i, h in enumerate(env.history[-5:]):  # Last 5 selections
        if i < len(env.history) - 1:
            prev_acc = env.history[max(0, i-1)].get("correct", False)
            recent_contexts.append({
                "difficulty": h.get("difficulty"),
                "context_accuracy": prev_acc,
            })
    
    return {
        "selections": diff_counts,
        "bandit_params": bandit_info,
        "recent_contexts": recent_contexts,
    }


def analyze_qlearning_performance(planner: QLearningPlanner, env: QuizEnv) -> Dict:
    """Analyze Q-learning (Value-Based Learning) performance."""
    # Count action selections from history
    action_counts = {"ask_question": 0, "give_hint": 0, "show_explanation": 0}
    for h in env.history:
        action = h.get("rl_action", "ask_question")
        if action in action_counts:
            action_counts[action] += 1
    
    # Analyze Q-table
    q_table_size = len(planner.q)
    q_values_by_state = []
    for state, q_vals in planner.q.items():
        best_action = max(q_vals.items(), key=lambda x: x[1])
        q_values_by_state.append({
            "state": str(state),
            "best_action": best_action[0],
            "best_q_value": best_action[1],
            "q_values": q_vals.copy(),
        })
    
    # Learning progression (compare Q-values over time)
    avg_q_value = sum(
        max(q_vals.values()) for q_vals in planner.q.values()
    ) / max(q_table_size, 1) if q_table_size > 0 else 0.0
    
    return {
        "q_table_size": q_table_size,
        "action_distribution": action_counts,
        "avg_max_q": avg_q_value,
        "q_table_summary": sorted(q_values_by_state, key=lambda x: x["best_q_value"], reverse=True)[:5],
    }


def render_rl_summary():
    """Render comprehensive summary of both RL methods."""
    env: QuizEnv = st.session_state.env
    bandit: ThompsonSamplingBandit = st.session_state.bandit
    planner: QLearningPlanner = st.session_state.planner
    
    st.markdown("---")
    st.markdown("## 📊 Reinforcement Learning Analysis")
    st.markdown("### Detailed performance breakdown of both RL methods")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🎲 Method 1: Exploration Strategy (Thompson Sampling)")
        st.markdown("**Purpose:** Selects optimal difficulty level using contextual bandits")
        
        bandit_analysis = analyze_bandit_performance(bandit, env)
        
        st.markdown("##### Difficulty Selection Distribution")
        selections = bandit_analysis["selections"]
        total = sum(selections.values())
        if total > 0:
            for diff, count in selections.items():
                pct = (count / total) * 100
                st.progress(count / total, text=f"{diff.title()}: {count} ({pct:.1f}%)")
        
        st.markdown("##### Learning Progress (Beta Parameters)")
        bandit_params = bandit_analysis["bandit_params"]["arms"]
        for arm, params in bandit_params.items():
            st.caption(f"**{arm.title()}:** α={params['alpha']:.2f}, β={params['beta']:.2f} → Expected success rate: {params['expected_rate']:.1%}")
        
        st.markdown("##### How This Method Was Useful")
        st.info("""
        - **Adaptive difficulty**: Adjusted question difficulty based on your performance
        - **Exploration vs Exploitation**: Balanced trying new difficulties vs. sticking with what works
        - **Context-aware**: Used your accuracy, response time, and frustration to make smart choices
        - **Learned over time**: Updated beliefs about which difficulties are optimal for you
        """)
    
    with col2:
        st.markdown("#### 🎯 Method 2: Value-Based Learning (Q-Learning)")
        st.markdown("**Purpose:** Chooses optimal pedagogical actions to maximize learning")
        
        q_analysis = analyze_qlearning_performance(planner, env)
        
        st.markdown("##### Action Selection Distribution")
        actions = q_analysis["action_distribution"]
        total_actions = sum(actions.values())
        if total_actions > 0:
            for action, count in actions.items():
                pct = (count / total_actions) * 100 if total_actions > 0 else 0
                action_label = action.replace("_", " ").title()
                st.progress(count / total_actions, text=f"{action_label}: {count} ({pct:.1f}%)")
        
        st.markdown("##### Q-Table Learning Progress")
        st.caption(f"**States explored:** {q_analysis['q_table_size']}")
        st.caption(f"**Average max Q-value:** {q_analysis['avg_max_q']:.3f}")
        
        if q_analysis["q_table_summary"]:
            with st.expander("Top Q-values by state"):
                for item in q_analysis["q_table_summary"]:
                    st.text(f"State {item['state']}: {item['best_action']} (Q={item['best_q_value']:.3f})")
        
        st.markdown("##### How This Method Was Useful")
        st.info("""
        - **Pedagogical strategy**: Learned when to ask questions, give hints, or show explanations
        - **State-based decisions**: Made choices based on your accuracy, streak, and current difficulty
        - **Long-term optimization**: Maximized cumulative learning reward over the quiz
        - **Improved over time**: Q-values converged to optimal action selections
        """)


def simulate_baseline_strategy(env: QuizEnv, strategy: str, questions: List[Dict]) -> Dict:
    """Simulate a baseline strategy (fixed difficulty or random) on the same questions.
    
    Args:
        env: Original quiz environment (for question bank)
        strategy: "fixed_easy", "fixed_medium", "fixed_hard", or "random"
        questions: List of question dictionaries
    
    Returns:
        Dictionary with rewards, accuracies, and metrics
    """
    # Create a copy of environment state to simulate
    baseline_rewards = []
    baseline_accuracies = []
    baseline_history = []
    
    # Synthetic learner probabilities (same as simulate mode)
    base_prob = {"easy": 0.8, "medium": 0.55, "hard": 0.35}
    
    total_correct = 0
    for i, q in enumerate(questions[:len(env.history)]):
        # Select difficulty based on strategy
        if strategy == "fixed_easy":
            diff = "easy"
        elif strategy == "fixed_medium":
            diff = "medium"
        elif strategy == "fixed_hard":
            diff = "hard"
        else:  # random
            diff = random.choice(["easy", "medium", "hard"])
        
        # Use the same question structure but override difficulty if needed
        q_copy = q.copy()
        if strategy != "random":
            # Filter questions by difficulty if fixed
            qs_by_diff = [q for q in questions if q.get("difficulty") == diff]
            if qs_by_diff:
                q_copy = random.choice(qs_by_diff)
            else:
                q_copy["difficulty"] = diff
        
        # Simulate answer (using synthetic probabilities)
        prob = base_prob.get(q_copy.get("difficulty", "medium"), 0.55)
        correct = random.random() < prob
        total_correct += int(correct)
        
        # Calculate reward (same formula as environment)
        response_time = random.uniform(3, 10)
        frustration = 0.3  # Assume moderate frustration
        difficulty = q_copy.get("difficulty", "medium")
        
        if correct:
            base = 1.0
            speed_bonus = max(0.0, 0.3 - 0.02 * (response_time - 5))
            diff_bonus = {"easy": 0.0, "medium": 0.1, "hard": 0.25}.get(difficulty, 0.1)
            fru_penalty = -0.3 * frustration
            reward = base + speed_bonus + diff_bonus + fru_penalty
        else:
            base_penalty = -0.5
            diff_penalty = {"easy": 0.0, "medium": -0.1, "hard": -0.2}.get(difficulty, -0.1)
            slow_penalty = -0.1 if response_time > 10 else 0.0
            fru_penalty = -0.2 * frustration
            reward = base_penalty + diff_penalty + slow_penalty + fru_penalty
        
        baseline_rewards.append(reward)
        baseline_accuracies.append(correct)
    
    return {
        "rewards": baseline_rewards,
        "accuracies": baseline_accuracies,
        "mean_reward": np.mean(baseline_rewards) if baseline_rewards else 0.0,
        "final_accuracy": total_correct / len(baseline_rewards) if baseline_rewards else 0.0,
        "total_reward": sum(baseline_rewards),
    }


def render_statistical_analysis(env: QuizEnv, bandit: ThompsonSamplingBandit, planner: QLearningPlanner):
    """Render comprehensive statistical analysis and visualizations."""
    st.markdown("---")
    st.markdown("## 📊 Statistical Analysis & Learning Curves")
    
    if not env.history or len(env.history) < 3:
        st.warning("⚠️ Need at least 3 questions to generate meaningful statistics.")
        return
    
    # Extract data from history
    history_df = pd.DataFrame(env.history)
    rewards = history_df["reward"].values
    accuracies = [(env.history[i]["correct"]) for i in range(len(env.history))]
    cumulative_accuracy = np.cumsum(accuracies) / np.arange(1, len(accuracies) + 1)
    cumulative_reward = np.cumsum(rewards)
    question_numbers = np.arange(1, len(env.history) + 1)
    
    # Calculate statistics
    stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
    
    with stats_col1:
        st.metric("Mean Reward", f"{np.mean(rewards):.3f}")
        st.caption(f"Std: {np.std(rewards):.3f}")
    with stats_col2:
        st.metric("Median Reward", f"{np.median(rewards):.3f}")
        st.caption(f"IQR: [{np.percentile(rewards, 25):.3f}, {np.percentile(rewards, 75):.3f}]")
    with stats_col3:
        st.metric("Reward Range", f"[{np.min(rewards):.3f}, {np.max(rewards):.3f}]")
        st.caption(f"Total: {np.sum(rewards):.2f}")
    with stats_col4:
        final_acc = env.correct / env.total if env.total > 0 else 0.0
        st.metric("Final Accuracy", f"{final_acc:.1%}")
        st.caption(f"Correct: {env.correct}/{env.total}")
    
    # Learning Curve Visualizations
    st.markdown("### 📈 Learning Curves")
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Reward over time
    ax1 = axes[0, 0]
    ax1.plot(question_numbers, rewards, 'o-', alpha=0.6, label="Reward per Question", markersize=4)
    # Moving average
    window = min(5, len(rewards) // 3)
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(question_numbers[window-1:], moving_avg, 'r-', linewidth=2, 
                label=f"Moving Avg (window={window})")
    ax1.axhline(y=np.mean(rewards), color='g', linestyle='--', alpha=0.7, label=f"Mean ({np.mean(rewards):.3f})")
    ax1.set_xlabel("Question Number")
    ax1.set_ylabel("Reward")
    ax1.set_title("Reward Learning Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Cumulative reward
    ax2 = axes[0, 1]
    ax2.plot(question_numbers, cumulative_reward, 'b-', linewidth=2, label="Cumulative Reward")
    ax2.set_xlabel("Question Number")
    ax2.set_ylabel("Cumulative Reward")
    ax2.set_title("Cumulative Reward Over Time")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Accuracy over time
    ax3 = axes[1, 0]
    ax3.plot(question_numbers, cumulative_accuracy, 'g-', linewidth=2, label="Running Accuracy")
    ax3.axhline(y=final_acc, color='r', linestyle='--', alpha=0.7, label=f"Final ({final_acc:.1%})")
    ax3.fill_between(question_numbers, 0, cumulative_accuracy, alpha=0.2)
    ax3.set_xlabel("Question Number")
    ax3.set_ylabel("Accuracy")
    ax3.set_title("Accuracy Learning Curve")
    ax3.set_ylim([0, 1])
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Reward distribution (early vs late)
    ax4 = axes[1, 1]
    n = len(rewards)
    if n >= 3:
        early = rewards[:n//3]
        late = rewards[2*n//3:]
        ax4.hist(early, bins=min(10, len(early)), alpha=0.5, label=f"Early ({len(early)} questions)", 
                density=True, color='blue')
        ax4.hist(late, bins=min(10, len(late)), alpha=0.5, label=f"Late ({len(late)} questions)", 
                density=True, color='red')
        ax4.axvline(x=np.mean(early), color='blue', linestyle='--', alpha=0.7, 
                   label=f"Early mean: {np.mean(early):.3f}")
        ax4.axvline(x=np.mean(late), color='red', linestyle='--', alpha=0.7, 
                   label=f"Late mean: {np.mean(late):.3f}")
    else:
        ax4.hist(rewards, bins=min(10, len(rewards)), alpha=0.7, density=True, color='blue')
    ax4.set_xlabel("Reward")
    ax4.set_ylabel("Density")
    ax4.set_title("Reward Distribution: Early vs Late Learning")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    
    # Additional Analysis
    st.markdown("### 📉 Convergence Analysis")
    
    # Check for convergence
    if len(rewards) >= 6:
        early_mean = np.mean(rewards[:len(rewards)//3])
        mid_mean = np.mean(rewards[len(rewards)//3:2*len(rewards)//3])
        late_mean = np.mean(rewards[2*len(rewards)//3:])
        
        conv_col1, conv_col2, conv_col3 = st.columns(3)
        with conv_col1:
            st.metric("Early Phase", f"{early_mean:.3f}", delta=None)
            st.caption(f"Questions 1-{len(rewards)//3}")
        with conv_col2:
            delta_mid = mid_mean - early_mean
            st.metric("Mid Phase", f"{mid_mean:.3f}", delta=f"{delta_mid:+.3f}")
            st.caption(f"Questions {len(rewards)//3+1}-{2*len(rewards)//3}")
        with conv_col3:
            delta_late = late_mean - mid_mean
            st.metric("Late Phase", f"{late_mean:.3f}", delta=f"{delta_late:+.3f}")
            st.caption(f"Questions {2*len(rewards)//3+1}-{len(rewards)}")
        
        # Convergence interpretation
        improvement = late_mean - early_mean
        if improvement > 0.1:
            st.success(f"✅ **Learning Detected**: Reward improved by {improvement:.3f} from early to late phase.")
        elif improvement > 0:
            st.info(f"📈 **Slight Improvement**: Reward improved by {improvement:.3f} from early to late phase.")
        elif abs(improvement) < 0.05:
            st.info(f"➡️ **Stable Performance**: Reward remained stable (±{abs(improvement):.3f}).")
        else:
            st.warning(f"⚠️ **Performance Decline**: Reward decreased by {abs(improvement):.3f}. May need tuning.")
    
    # Difficulty Selection Analysis
    st.markdown("### 🎯 Difficulty Selection Over Time")
    
    difficulty_df = pd.DataFrame({
        "question": question_numbers,
        "difficulty": [h["difficulty"] for h in env.history],
        "reward": rewards,
        "correct": accuracies
    })
    
    # Difficulty distribution
    diff_col1, diff_col2 = st.columns(2)
    
    with diff_col1:
        diff_counts = difficulty_df["difficulty"].value_counts()
        st.bar_chart(diff_counts)
        st.caption("Distribution of Questions by Difficulty")
    
    with diff_col2:
        # Average reward by difficulty
        avg_reward_by_diff = difficulty_df.groupby("difficulty")["reward"].agg(["mean", "std", "count"])
        st.dataframe(avg_reward_by_diff.style.format({"mean": "{:.3f}", "std": "{:.3f}"}), use_container_width=True)
        st.caption("Average Reward by Difficulty")
    
    # Difficulty progression over time
    fig2, ax = plt.subplots(figsize=(10, 4))
    difficulty_map = {"easy": 1, "medium": 2, "hard": 3}
    difficulty_numeric = [difficulty_map.get(d, 2) for d in difficulty_df["difficulty"]]
    ax.plot(question_numbers, difficulty_numeric, 'o-', alpha=0.7, markersize=6)
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["Easy", "Medium", "Hard"])
    ax.set_xlabel("Question Number")
    ax.set_ylabel("Difficulty")
    ax.set_title("Difficulty Progression Over Time")
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 3.5])
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()
    
    # Performance Summary
    st.markdown("### 📋 Performance Summary")
    
    summary_col1, summary_col2 = st.columns(2)
    
    with summary_col1:
        st.markdown("**Reward Statistics:**")
        st.write(f"- Mean: {np.mean(rewards):.4f}")
        st.write(f"- Median: {np.median(rewards):.4f}")
        st.write(f"- Standard Deviation: {np.std(rewards):.4f}")
        st.write(f"- Min: {np.min(rewards):.4f}")
        st.write(f"- Max: {np.max(rewards):.4f}")
    
    with summary_col2:
        st.markdown("**Performance Metrics:**")
        st.write(f"- Final Accuracy: {final_acc:.2%}")
        st.write(f"- Average Response Time: {env.avg_time:.2f}s")
        st.write(f"- Final Frustration Level: {env.frustration:.2f}")
        # Calculate best streak
        best_streak = 0
        current_streak = 0
        for acc in accuracies:
            if acc:
                current_streak += 1
                best_streak = max(best_streak, current_streak)
            else:
                current_streak = 0
        st.write(f"- Best Correct Streak: {best_streak}")
    
    # Correlation analysis
    if len(env.history) >= 5:
        st.markdown("### 🔗 Correlation Analysis")
        corr_col1, corr_col2, corr_col3 = st.columns(3)
        
        # Reward vs Difficulty
        difficulty_numeric = np.array([difficulty_map.get(h["difficulty"], 2) for h in env.history])
        reward_diff_corr = np.corrcoef(rewards, difficulty_numeric)[0, 1]
        
        # Reward vs Response Time
        response_times = np.array([h["response_time"] for h in env.history])
        reward_time_corr = np.corrcoef(rewards, response_times)[0, 1] if len(response_times) == len(rewards) else 0
        
        # Reward vs Correct
        reward_correct_corr = np.corrcoef(rewards, accuracies)[0, 1]
        
        with corr_col1:
            st.metric("Reward ↔ Difficulty", f"{reward_diff_corr:.3f}")
        with corr_col2:
            st.metric("Reward ↔ Response Time", f"{reward_time_corr:.3f}")
        with corr_col3:
            st.metric("Reward ↔ Correctness", f"{reward_correct_corr:.3f}")
        
        st.caption("Correlation coefficients: +1 = strong positive, -1 = strong negative, 0 = no correlation")
    
    # Multiple Experimental Runs with Statistical Tests
    st.markdown("---")
    st.markdown("## 🔬 Multiple Experimental Runs & Statistical Tests")
    st.info("💡 **Run multiple simulations to get statistically validated results with confidence intervals**")
    
    run_analysis_col1, run_analysis_col2 = st.columns([2, 1])
    
    with run_analysis_col1:
        n_runs = st.slider("Number of runs", min_value=5, max_value=50, value=10, step=5,
                          help="More runs = more reliable statistics but takes longer")
        run_episodes = st.slider("Episodes per run", min_value=1, max_value=20, value=1, step=1,
                                help="Number of quiz sessions per run (1 = single 10-question quiz)")
    
    with run_analysis_col2:
        st.markdown("### Run Analysis")
        if st.button("🚀 Run Multiple Experiments", type="primary", use_container_width=True):
            st.session_state.run_multiple_experiments = True
            st.session_state.n_runs = n_runs
            st.session_state.run_episodes = run_episodes
    
    if st.session_state.get("run_multiple_experiments", False):
        with st.spinner(f"Running {st.session_state.n_runs} experimental runs (this may take a moment)..."):
            # Run multiple simulations
            all_run_rewards = []
            all_run_accuracies = []
            all_run_histories = []
            
            for run_idx in range(st.session_state.n_runs):
                # Create fresh environment and agents for each run
                run_env = QuizEnv(env.questions.copy())
                run_bandit = ThompsonSamplingBandit()
                run_planner = QLearningPlanner()
                
                run_rewards = []
                run_accuracies = []
                
                # Run multiple episodes if specified
                for episode in range(st.session_state.run_episodes):
                    # Reset for each episode
                    run_env.streak = run_env.total = run_env.correct = 0
                    run_env.avg_time = 6.0
                    run_env.frustration = 0.0
                    run_env.points = 0.0
                    run_env.history.clear()
                    
                    # Run one quiz session
                    for step in range(len(env.history)):  # Use same length as original quiz
                        recent_acc = run_env.get_recent_accuracy(window=3)
                        overall_acc = run_env.correct / run_env.total if run_env.total else 0.5
                        last_difficulty = run_env.history[-1]["difficulty"] if run_env.history else "medium"
                        last_correct = run_env.history[-1]["correct"] if run_env.history else True
                        consecutive_same = run_env.get_consecutive_at_level(last_difficulty) if run_env.history else 0
                        
                        ctx = Context(
                            recent_accuracy=recent_acc,
                            overall_accuracy=overall_acc,
                            avg_time=run_env.avg_time,
                            frustration=run_env.frustration,
                            last_difficulty=last_difficulty,
                            last_correct=last_correct,
                            streak=run_env.streak,
                            consecutive_same_level=consecutive_same,
                        )
                        
                        diff = run_bandit.select_arm(ctx)
                        question = run_env.sample_question(diff)
                        
                        # Use synthetic learner (same as simulate mode)
                        base_p = {"easy": 0.8, "medium": 0.55, "hard": 0.35}[question["difficulty"]]
                        got_it = random.random() < base_p
                        wrong_opts = [o for o in question["options"] if o != question["answer"]]
                        user_answer = question["answer"] if got_it else (wrong_opts[0] if wrong_opts else question["options"][0])
                        response_time = random.uniform(3, 10)
                        
                        reward, state = run_env.step(question, user_answer, response_time)
                        action = run_planner.select_action(state)
                        run_planner.update(state, action, reward, state)
                        run_bandit.update(question["difficulty"], max(0.0, min(1.0, reward / 2)))
                        
                        run_rewards.append(reward)
                        run_accuracies.append(run_env.correct / run_env.total if run_env.total > 0 else 0.0)
                    
                    # Store episode results
                    if run_env.history:
                        all_run_histories.append(run_env.history.copy())
                
                # Store run-level aggregates
                all_run_rewards.append(np.mean(run_rewards) if run_rewards else 0.0)
                all_run_accuracies.append(run_env.correct / run_env.total if run_env.total > 0 else 0.0)
            
            # Statistical Analysis
            st.success(f"✅ Completed {st.session_state.n_runs} experimental runs!")
            
            # Calculate statistics
            mean_reward = np.mean(all_run_rewards)
            std_reward = np.std(all_run_rewards)
            mean_accuracy = np.mean(all_run_accuracies)
            std_accuracy = np.std(all_run_accuracies)
            
            # Confidence intervals (95%)
            has_scipy = False
            try:
                from scipy import stats
                ci_reward = stats.t.interval(0.95, len(all_run_rewards)-1, loc=mean_reward, scale=stats.sem(all_run_rewards))
                ci_accuracy = stats.t.interval(0.95, len(all_run_accuracies)-1, loc=mean_accuracy, scale=stats.sem(all_run_accuracies))
                has_scipy = True
            except ImportError:
                # Fallback: use normal approximation
                z_score = 1.96  # 95% confidence
                ci_reward = (mean_reward - z_score * std_reward / np.sqrt(len(all_run_rewards)),
                            mean_reward + z_score * std_reward / np.sqrt(len(all_run_rewards)))
                ci_accuracy = (mean_accuracy - z_score * std_accuracy / np.sqrt(len(all_run_accuracies)),
                              mean_accuracy + z_score * std_accuracy / np.sqrt(len(all_run_accuracies)))
            
            # Display statistics
            st.markdown("### 📊 Statistical Results")
            
            stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
            
            with stats_col1:
                st.metric("Mean Reward", f"{mean_reward:.3f}", delta=f"±{std_reward:.3f}")
                st.caption(f"95% CI: [{ci_reward[0]:.3f}, {ci_reward[1]:.3f}]")
            with stats_col2:
                st.metric("Mean Accuracy", f"{mean_accuracy:.1%}", delta=f"±{std_accuracy:.1%}")
                st.caption(f"95% CI: [{ci_accuracy[0]:.1%}, {ci_accuracy[1]:.1%}]")
            with stats_col3:
                st.metric("Min Reward", f"{np.min(all_run_rewards):.3f}")
                st.caption(f"Max: {np.max(all_run_rewards):.3f}")
            with stats_col4:
                st.metric("Reward Range", f"{np.max(all_run_rewards) - np.min(all_run_rewards):.3f}")
                st.caption(f"Std Dev: {std_reward:.3f}")
            
            # Distribution plots
            st.markdown("### 📈 Distribution of Results Across Runs")
            
            fig5, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Reward distribution
            ax1 = axes[0]
            ax1.hist(all_run_rewards, bins=min(15, len(all_run_rewards)), alpha=0.7, color='blue', edgecolor='black')
            ax1.axvline(mean_reward, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_reward:.3f}')
            ax1.axvline(ci_reward[0], color='orange', linestyle=':', linewidth=1, label=f'95% CI')
            ax1.axvline(ci_reward[1], color='orange', linestyle=':', linewidth=1)
            ax1.set_xlabel("Mean Reward per Run")
            ax1.set_ylabel("Frequency")
            ax1.set_title(f"Reward Distribution (n={st.session_state.n_runs} runs)")
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Accuracy distribution
            ax2 = axes[1]
            ax2.hist(all_run_accuracies, bins=min(15, len(all_run_accuracies)), alpha=0.7, color='green', edgecolor='black')
            ax2.axvline(mean_accuracy, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_accuracy:.1%}')
            ax2.axvline(ci_accuracy[0], color='orange', linestyle=':', linewidth=1, label=f'95% CI')
            ax2.axvline(ci_accuracy[1], color='orange', linestyle=':', linewidth=1)
            ax2.set_xlabel("Final Accuracy per Run")
            ax2.set_ylabel("Frequency")
            ax2.set_title(f"Accuracy Distribution (n={st.session_state.n_runs} runs)")
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig5)
            plt.close()
            
            # Statistical tests vs baselines
            st.markdown("### 🧪 Statistical Tests vs Baselines")
            
            # Compare against fixed medium baseline
            baseline_medium_rewards = []
            for _ in range(st.session_state.n_runs):
                baseline_result = simulate_baseline_strategy(env, "fixed_medium", env.questions)
                baseline_medium_rewards.append(baseline_result["mean_reward"])
            
            baseline_mean = np.mean(baseline_medium_rewards)
            baseline_std = np.std(baseline_medium_rewards)
            
            # T-test
            if has_scipy:
                try:
                    t_stat, p_value = stats.ttest_ind(all_run_rewards, baseline_medium_rewards)
                    
                    # Effect size (Cohen's d)
                    pooled_std = np.sqrt((std_reward**2 + baseline_std**2) / 2)
                    cohens_d = (mean_reward - baseline_mean) / pooled_std if pooled_std > 0 else 0
                    
                    test_col1, test_col2, test_col3 = st.columns(3)
                    
                    with test_col1:
                        st.metric("T-statistic", f"{t_stat:.3f}")
                        st.caption(f"p-value: {p_value:.4f}")
                    with test_col2:
                        significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                        st.metric("Significance", significance)
                        st.caption("*** p<0.001, ** p<0.01, * p<0.05, ns=not significant")
                    with test_col3:
                        effect_size = "Large" if abs(cohens_d) > 0.8 else "Medium" if abs(cohens_d) > 0.5 else "Small"
                        st.metric("Effect Size (Cohen's d)", f"{cohens_d:.3f}")
                        st.caption(f"{effect_size} effect")
                    
                    if p_value < 0.05:
                        improvement_pct = ((mean_reward - baseline_mean) / abs(baseline_mean) * 100) if baseline_mean != 0 else 0
                        st.success(f"✅ **Statistically Significant**: RL method outperforms fixed medium baseline by {improvement_pct:.1f}% (p={p_value:.4f})")
                    else:
                        st.info(f"ℹ️ **Not Significant**: RL method performance similar to baseline (p={p_value:.4f})")
                except Exception as e:
                    st.warning(f"⚠️ Statistical test failed: {e}")
            else:
                st.warning("⚠️ scipy not available for statistical tests. Install with: `poetry add scipy`")
            
            # Learning curves across runs
            st.markdown("### 📊 Learning Curves Across Multiple Runs")
            
            # Aggregate learning curves
            if all_run_histories:
                max_len = max(len(h) for h in all_run_histories)
                aggregated_rewards = np.zeros(max_len)
                aggregated_accuracies = np.zeros(max_len)
                counts = np.zeros(max_len)
                
                for history in all_run_histories:
                    for i, entry in enumerate(history):
                        if i < max_len:
                            aggregated_rewards[i] += entry.get("reward", 0)
                            aggregated_accuracies[i] += entry.get("correct", False)
                            counts[i] += 1
                
                # Normalize
                aggregated_rewards = aggregated_rewards / np.maximum(counts, 1)
                aggregated_accuracies = aggregated_accuracies / np.maximum(counts, 1)
                
                # Calculate standard errors
                reward_se = []
                accuracy_se = []
                for i in range(max_len):
                    run_values = [h[i].get("reward", 0) for h in all_run_histories if i < len(h)]
                    acc_values = [h[i].get("correct", False) for h in all_run_histories if i < len(h)]
                    reward_se.append(np.std(run_values) / np.sqrt(len(run_values)) if run_values else 0)
                    accuracy_se.append(np.std(acc_values) / np.sqrt(len(acc_values)) if acc_values else 0)
                
                fig6, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                # Reward learning curve with confidence bands
                ax1 = axes[0]
                x = np.arange(1, max_len + 1)
                ax1.plot(x, aggregated_rewards, 'b-', linewidth=2, label="Mean Reward")
                ax1.fill_between(x, aggregated_rewards - np.array(reward_se), 
                                aggregated_rewards + np.array(reward_se), 
                                alpha=0.3, label="±1 SE")
                ax1.set_xlabel("Question Number")
                ax1.set_ylabel("Reward")
                ax1.set_title(f"Learning Curve: Reward (n={st.session_state.n_runs} runs)")
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Accuracy learning curve with confidence bands
                ax2 = axes[1]
                ax2.plot(x, aggregated_accuracies, 'g-', linewidth=2, label="Mean Accuracy")
                ax2.fill_between(x, aggregated_accuracies - np.array(accuracy_se), 
                                aggregated_accuracies + np.array(accuracy_se), 
                                alpha=0.3, label="±1 SE")
                ax2.set_xlabel("Question Number")
                ax2.set_ylabel("Accuracy")
                ax2.set_title(f"Learning Curve: Accuracy (n={st.session_state.n_runs} runs)")
                ax2.set_ylim([0, 1])
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig6)
                plt.close()
            
            st.session_state.run_multiple_experiments = False  # Reset after showing
    
    # Baseline Comparison Analysis
    st.markdown("---")
    st.markdown("## 🔬 Baseline Comparison: RL Method vs Fixed Difficulty")
    st.info("💡 **Comparing RL adaptive difficulty selection against fixed difficulty baselines**")
    
    # Simulate baseline strategies
    baseline_strategies = ["fixed_easy", "fixed_medium", "fixed_hard", "random"]
    baseline_results = {}
    
    with st.spinner("Simulating baseline strategies..."):
        for strategy in baseline_strategies:
            baseline_results[strategy] = simulate_baseline_strategy(env, strategy, env.questions)
    
    # Comparison Metrics
    rl_mean_reward = np.mean(rewards)
    rl_final_accuracy = env.correct / env.total if env.total > 0 else 0.0
    rl_total_reward = sum(rewards)
    
    # Create comparison table
    comparison_data = []
    for strategy, result in baseline_results.items():
        strategy_name = strategy.replace("fixed_", "").replace("_", " ").title()
        improvement_pct = ((rl_mean_reward - result["mean_reward"]) / abs(result["mean_reward"]) * 100) if result["mean_reward"] != 0 else 0
        accuracy_improvement = ((rl_final_accuracy - result["final_accuracy"]) / result["final_accuracy"] * 100) if result["final_accuracy"] > 0 else 0
        
        comparison_data.append({
            "Strategy": strategy_name,
            "Mean Reward": result["mean_reward"],
            "RL Mean Reward": rl_mean_reward,
            "Reward Improvement": f"{improvement_pct:+.1f}%",
            "Final Accuracy": f"{result['final_accuracy']:.1%}",
            "RL Final Accuracy": f"{rl_final_accuracy:.1%}",
            "Accuracy Improvement": f"{accuracy_improvement:+.1f}%",
        })
    
    comp_df = pd.DataFrame(comparison_data)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    
    # Visual Comparison
    st.markdown("### 📊 Visual Comparison: RL vs Baselines")
    
    fig3, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reward comparison
    ax1 = axes[0]
    strategies = [s.replace("fixed_", "").replace("_", " ").title() for s in baseline_strategies]
    baseline_means = [baseline_results[s]["mean_reward"] for s in baseline_strategies]
    
    x_pos = np.arange(len(strategies))
    width = 0.35
    
    bars1 = ax1.bar(x_pos - width/2, baseline_means, width, label="Baseline", alpha=0.7, color='lightblue')
    bars2 = ax1.bar(x_pos + width/2, [rl_mean_reward] * len(strategies), width, label="RL Method", alpha=0.7, color='green')
    
    ax1.set_xlabel("Strategy")
    ax1.set_ylabel("Mean Reward")
    ax1.set_title("Mean Reward: RL Method vs Baselines")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(strategies, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Accuracy comparison
    ax2 = axes[1]
    baseline_accs = [baseline_results[s]["final_accuracy"] for s in baseline_strategies]
    
    bars3 = ax2.bar(x_pos - width/2, baseline_accs, width, label="Baseline", alpha=0.7, color='lightcoral')
    bars4 = ax2.bar(x_pos + width/2, [rl_final_accuracy] * len(strategies), width, label="RL Method", alpha=0.7, color='darkgreen')
    
    ax2.set_xlabel("Strategy")
    ax2.set_ylabel("Final Accuracy")
    ax2.set_title("Final Accuracy: RL Method vs Baselines")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(strategies, rotation=45, ha='right')
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}', ha='center', va='bottom', fontsize=9)
    for bar in bars4:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()
    
    # Learning Curve Overlay: RL vs Best Baseline
    st.markdown("### 📈 Learning Curve Comparison")
    
    best_baseline_strategy = max(baseline_results.items(), key=lambda x: x[1]["mean_reward"])[0]
    best_baseline = baseline_results[best_baseline_strategy]
    best_baseline_name = best_baseline_strategy.replace("fixed_", "").replace("_", " ").title()
    
    fig4, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Cumulative reward comparison
    ax1 = axes[0]
    baseline_cumulative = np.cumsum(best_baseline["rewards"])
    ax1.plot(question_numbers, cumulative_reward, 'g-', linewidth=2, label="RL Method", alpha=0.8)
    ax1.plot(question_numbers, baseline_cumulative, 'r--', linewidth=2, label=f"Baseline ({best_baseline_name})", alpha=0.8)
    ax1.set_xlabel("Question Number")
    ax1.set_ylabel("Cumulative Reward")
    ax1.set_title(f"Cumulative Reward: RL vs {best_baseline_name}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Running accuracy comparison
    ax2 = axes[1]
    baseline_running_acc = np.cumsum(best_baseline["accuracies"]) / np.arange(1, len(best_baseline["accuracies"]) + 1)
    ax2.plot(question_numbers, cumulative_accuracy, 'g-', linewidth=2, label="RL Method", alpha=0.8)
    ax2.plot(question_numbers, baseline_running_acc, 'r--', linewidth=2, label=f"Baseline ({best_baseline_name})", alpha=0.8)
    ax2.set_xlabel("Question Number")
    ax2.set_ylabel("Running Accuracy")
    ax2.set_title(f"Accuracy Over Time: RL vs {best_baseline_name}")
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()
    
    # Quantitative Improvement Metrics
    st.markdown("### 📈 Quantitative Improvement Metrics")
    
    improvement_col1, improvement_col2, improvement_col3 = st.columns(3)
    
    with improvement_col1:
        st.markdown("#### Reward Improvement")
        for strategy, result in baseline_results.items():
            strategy_name = strategy.replace("fixed_", "").replace("_", " ").title()
            improvement = ((rl_mean_reward - result["mean_reward"]) / abs(result["mean_reward"]) * 100) if result["mean_reward"] != 0 else 0
            delta_color = "normal" if improvement > 0 else "inverse"
            st.metric(
                f"vs {strategy_name}",
                f"{rl_mean_reward:.3f}",
                delta=f"{improvement:+.1f}%",
                delta_color=delta_color
            )
    
    with improvement_col2:
        st.markdown("#### Accuracy Improvement")
        for strategy, result in baseline_results.items():
            strategy_name = strategy.replace("fixed_", "").replace("_", " ").title()
            improvement = ((rl_final_accuracy - result["final_accuracy"]) / result["final_accuracy"] * 100) if result["final_accuracy"] > 0 else 0
            delta_color = "normal" if improvement > 0 else "inverse"
            st.metric(
                f"vs {strategy_name}",
                f"{rl_final_accuracy:.1%}",
                delta=f"{improvement:+.1f}%",
                delta_color=delta_color
            )
    
    with improvement_col3:
        st.markdown("#### Improvement Over Time")
        # Calculate improvement rate (how much better RL gets vs baseline over time)
        if len(rewards) >= 3:
            rl_early = np.mean(rewards[:len(rewards)//3])
            rl_late = np.mean(rewards[2*len(rewards)//3:])
            baseline_early = np.mean(best_baseline["rewards"][:len(best_baseline["rewards"])//3])
            baseline_late = np.mean(best_baseline["rewards"][2*len(best_baseline["rewards"])//3:])
            
            rl_improvement_rate = rl_late - rl_early
            baseline_improvement_rate = baseline_late - baseline_early
            relative_improvement = rl_improvement_rate - baseline_improvement_rate
            
            st.metric("RL Learning Rate", f"{rl_improvement_rate:+.3f}", 
                     delta=f"{rl_improvement_rate - baseline_improvement_rate:+.3f} vs baseline")
            st.metric("Baseline Learning Rate", f"{baseline_improvement_rate:+.3f}")
            st.caption(f"RL improved {relative_improvement:+.3f} more than baseline")
    
    # Summary statement
    best_improvement = max(
        ((rl_mean_reward - r["mean_reward"]) / abs(r["mean_reward"]) * 100) 
        if r["mean_reward"] != 0 else 0
        for r in baseline_results.values()
    )
    worst_baseline = min(baseline_results.values(), key=lambda x: x["mean_reward"])
    worst_baseline_name = min(baseline_results.items(), key=lambda x: x[1]["mean_reward"])[0]
    worst_baseline_name = worst_baseline_name.replace("fixed_", "").replace("_", " ").title()
    
    if best_improvement > 5:
        st.success(f"✅ **Significant Improvement**: RL method outperforms all baselines, with up to {best_improvement:.1f}% better mean reward!")
    elif best_improvement > 0:
        st.info(f"📈 **Moderate Improvement**: RL method shows {best_improvement:.1f}% improvement over best baseline.")
    else:
        st.warning(f"⚠️ **Needs Tuning**: RL method performs similarly or worse than baselines. Consider adjusting hyperparameters.")
    
    st.caption(f"*Baseline strategies use fixed difficulty selection. RL method adapts based on performance.*")


def maybe_generate_questions():
    with st.container():
        # Check if we need to ask about existing questions
        if "use_existing_questions" in st.session_state and st.session_state.use_existing_questions is None:
            st.markdown("### 📝 Question Bank Found")
            saved_count = len(st.session_state.saved_questions)
            st.info(f"Found {saved_count} saved questions in `data/questions.json`")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Use Existing Questions", type="primary", use_container_width=True):
                    st.session_state.env.questions = st.session_state.saved_questions
                    st.session_state.bank_ready = True
                    st.session_state.use_existing_questions = True
                    # Reset quiz state
                    st.session_state.questions_asked = 0
                    st.session_state.current_question = None
                    st.rerun()
            with col2:
                if st.button("🔄 Generate New Questions", use_container_width=True):
                    st.session_state.use_existing_questions = False
                    st.rerun()
            return
        
        # Don't show generation UI if user chose to use existing questions
        if "use_existing_questions" in st.session_state and st.session_state.use_existing_questions is True:
            return
        
        # Show generation UI only if no existing questions were chosen
        st.markdown("### 📝 Step 1: Generate Question Bank")
        col1, col2 = st.columns([2, 1])
        with col1:
            topic = st.text_input("Topic", value="math", help="Enter the subject/topic for quiz questions")
        with col2:
            k = st.slider("Number of questions", 10, 50, 30, step=5, help="Total questions to generate")
        
        st.caption(f"⚖️ Will generate balanced questions: ~{k//3} easy, ~{k//3} medium, ~{k//3 + k%3} hard")
        
        if st.button("🚀 Generate Questions with LLM", type="primary", use_container_width=True):
            llm: LLMQuestionGenerator = st.session_state.llm_gen
            try:
                with st.spinner(f"Generating {k} questions across all difficulty levels..."):
                    new_items = llm.generate(topic, k)
                env: QuizEnv = st.session_state.env
                env.questions = new_items
                
                # Save questions to file (overwrites previous)
                try:
                    save_questions_to_file(new_items)
                except IOError as save_error:
                    st.warning(f"⚠️ Questions generated successfully, but failed to save to file: {save_error}. "
                              f"They are available in this session.")
                
                # reset stats
                env.streak = env.total = env.correct = 0
                env.avg_time = 6.0
                env.frustration = 0.0
                env.points = 0.0
                env.history.clear()
                st.session_state.questions_asked = 0
                st.session_state.current_question = None
                st.session_state.bank_ready = True
                st.session_state.start_time = time.time()
                
                # Show distribution
                diff_counts = {}
                for q in new_items:
                    if "difficulty" not in q and "difficulty_label" in q:
                        q["difficulty"] = q["difficulty_label"]
                    diff = q.get("difficulty", "unknown")
                    diff_counts[diff] = diff_counts.get(diff, 0) + 1
                dist_str = ", ".join([f"{k}: {v}" for k, v in sorted(diff_counts.items())])
                st.success(f"✅ Generated {len(new_items)} questions for '{topic}'. Distribution: {dist_str}. Saved to {QUESTIONS_FILE}")
                st.rerun()
            except Exception as exc:
                st.error(f"❌ LLM generation failed: {exc}")


def main():
    st.set_page_config(
        page_title="Quizly RL Tutor",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🧭 Quizly: RL-Powered Adaptive Tutor")
    st.markdown("*Learn with intelligent difficulty adaptation and personalized teaching strategies*")
    st.markdown("---")
    
    ensure_session()
    
    render_sidebar()
    maybe_generate_questions()

    env: QuizEnv = st.session_state.env
    planner: QLearningPlanner = st.session_state.planner
    bandit: ThompsonSamplingBandit = st.session_state.bandit

    started = st.session_state.bank_ready and bool(env.questions)
    if not started:
        return
    
    # Mode selector - only show after questions are generated
    st.markdown("---")
    mode = st.radio(
        "Select mode:",
        ["Self-quiz", "Simulate"],
        index=0,
        horizontal=True,
        label_visibility="visible"
    )
    st.session_state.mode = mode
    st.markdown("---")

    if st.session_state.mode == "Simulate":
        # Show results if simulation is complete
        if st.session_state.get("simulation_complete", False):
            elapsed_time = time.time() - st.session_state.start_time if st.session_state.start_time else 0
            
            st.markdown("## 🎉 Simulation Complete!")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Final Score", f"{env.points:.1f} pts")
            with col2:
                st.metric("Accuracy", f"{(env.correct/env.total)*100:.0f}%")
            with col3:
                st.metric("Total Questions", env.total)
            with col4:
                st.metric("Time", f"{elapsed_time:.1f}s")
            
            render_rl_summary()
            
            with st.expander("📋 Detailed History"):
                df = pd.DataFrame(env.history)
                # Rename columns for clarity
                df_display = df.copy()
                df_display.rename(columns={
                    "id": "Question ID",
                    "correct": "Correct",
                    "response_time": "Time (s)",
                    "difficulty": "Difficulty",
                    "reward": "Reward",
                    "points": "Total Points",
                    "rl_action": "RL Action"
                }, inplace=True)
                # Format RL action for display
                if "RL Action" in df_display.columns:
                    df_display["RL Action"] = df_display["RL Action"].map({
                        "ask_question": "Ask Question",
                        "give_hint": "Give Hint",
                        "show_explanation": "Show Explanation"
                    })
                st.dataframe(df_display, use_container_width=True)
                st.caption("💡 **RL Action** = Pedagogical action chosen by Q-learning planner: Ask Question (move to next), Give Hint (provide help), Show Explanation (full solution)")
            
            # Statistical Analysis and Visualizations Button
            st.markdown("---")
            if st.button("📊 Show Statistical Analysis & Visualizations", type="primary", use_container_width=True, key="sim_stats_button"):
                st.session_state.show_statistics = True
                st.rerun()
            
            # Show statistics if button was clicked
            if st.session_state.get("show_statistics", False):
                render_statistical_analysis(env, bandit, planner)
            
            # Option to run new simulation
            st.markdown("---")
            if st.button("🔄 Run New Simulation", use_container_width=True):
                # reset counters
                env.streak = env.total = env.correct = 0
                env.avg_time = 6.0
                env.frustration = 0.0
                env.points = 0.0
                env.history.clear()
                st.session_state.questions_asked = 0
                st.session_state.current_question = None
                st.session_state.start_time = None
                st.session_state.simulation_complete = False
                st.session_state.show_statistics = False
                st.rerun()
        else:
            # Show button to start simulation
            if st.button("▶️ Run Simulation (Auto-play)", type="primary", use_container_width=True):
                # reset counters
                env.streak = env.total = env.correct = 0
                env.avg_time = 6.0
                env.frustration = 0.0
                env.points = 0.0
                env.history.clear()
                st.session_state.questions_asked = 0
                st.session_state.current_question = None
                st.session_state.start_time = time.time()
                st.session_state.simulation_complete = False
                st.session_state.show_statistics = False
                
                # synthetic learner loop
                progress_bar = st.progress(0)
                status_text = st.empty()
                for i in range(st.session_state.question_limit):
                    status_text.text(f"Processing question {i+1}/{st.session_state.question_limit}...")
                    progress_bar.progress((i + 1) / st.session_state.question_limit)
                    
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
                    question = env.sample_question(diff)
                    base_p = {"easy": 0.8, "medium": 0.55, "hard": 0.35}[question["difficulty"]]
                    got_it = random.random() < base_p
                    wrong_opts = [o for o in question["options"] if o != question["answer"]]
                    user_answer = question["answer"] if got_it else (wrong_opts[0] if wrong_opts else question["options"][0])
                    response_time = random.uniform(3, 10)
                    reward, state = env.step(question, user_answer, response_time)
                    action = planner.select_action(state)
                    planner.update(state, action, reward, state)
                    bandit.update(question["difficulty"], max(0.0, min(1.0, reward / 2)))
                    # Store action in history for analysis
                    if env.history:
                        env.history[-1]["rl_action"] = action
                    st.session_state.questions_asked += 1
                
                progress_bar.empty()
                status_text.empty()
                st.session_state.simulation_complete = True
                st.success("✅ Simulation complete!")
                st.rerun()
        
        return

    # Self-quiz mode
    if st.session_state.questions_asked == 0 and st.session_state.current_question is None:
        st.markdown("### 🎯 Ready to Start!")
        if st.button("▶️ Start Quiz", type="primary", use_container_width=True):
            if st.session_state.start_time is None:
                st.session_state.start_time = time.time()
            if not env.questions:
                st.error("No questions available. Please generate questions first.")
                return
            pick_question()
            st.rerun()
        return  # Don't continue to question display until quiz starts
    elif st.session_state.current_question is None and st.session_state.questions_asked >= st.session_state.question_limit:
        # Quiz complete - show summary
        elapsed_time = time.time() - st.session_state.start_time if st.session_state.start_time else 0
        
        st.balloons()
        st.markdown("## 🎉 Quiz Complete!")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Final Score", f"{env.points:.1f} pts")
        with col2:
            st.metric("Accuracy", f"{(env.correct/env.total)*100:.0f}%")
        with col3:
            st.metric("Total Questions", env.total)
        with col4:
            st.metric("Time", f"{elapsed_time:.1f}s")
        
        render_rl_summary()
        
        with st.expander("📋 Detailed History"):
            df = pd.DataFrame(env.history)
            # Rename columns for clarity
            df_display = df.copy()
            df_display.rename(columns={
                "id": "Question ID",
                "correct": "Correct",
                "response_time": "Time (s)",
                "difficulty": "Difficulty",
                "reward": "Reward",
                "points": "Total Points",
                "rl_action": "RL Action"
            }, inplace=True)
            # Format RL action for display
            if "RL Action" in df_display.columns:
                df_display["RL Action"] = df_display["RL Action"].map({
                    "ask_question": "Ask Question",
                    "give_hint": "Give Hint",
                    "show_explanation": "Show Explanation"
                })
            st.dataframe(df_display, use_container_width=True)
            st.caption("💡 **RL Action** = Pedagogical action chosen by Q-learning planner: Ask Question (move to next), Give Hint (provide help), Show Explanation (full solution)")
        
        # Statistical Analysis and Visualizations Button
        st.markdown("---")
        if st.button("📊 Show Statistical Analysis & Visualizations", type="primary", use_container_width=True):
            st.session_state.show_statistics = True
        
        if st.session_state.get("show_statistics", False):
            render_statistical_analysis(env, bandit, planner)
        
        return
    elif st.session_state.current_question is None:
        pick_question()

    question = st.session_state.current_question
    if not question:
        st.error("No question available.")
        return

    st.markdown("---")
    st.markdown(f"### Question {st.session_state.questions_asked + 1} of {st.session_state.question_limit}")
    
    difficulty_color = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
    diff_emoji = difficulty_color.get(question['difficulty'], "⚪")
    st.markdown(f"**Difficulty Selected:** {diff_emoji} {question['difficulty'].title()}")
    
    # Show why this difficulty was chosen (if we have selection explanation)
    if "last_selection_explanation" in st.session_state and st.session_state.get("last_selected_difficulty") == question['difficulty']:
        exp = st.session_state.last_selection_explanation
        if "context" in exp and "probabilities" in exp:
            ctx_info = exp["context"]
            probs = exp["probabilities"]
            st.caption(f"Selected based on: {ctx_info.get('recent_accuracy', 0):.0%} recent accuracy (last 3), "
                      f"{ctx_info.get('frustration', 0):.2f} frustration, streak: {ctx_info.get('streak', 0):+d} | "
                      f"Probabilities: Easy {probs.get('easy', 0):.0%}, Medium {probs.get('medium', 0):.0%}, Hard {probs.get('hard', 0):.0%}")
    
    st.markdown("---")
    st.markdown(f"**{question['question']}**")
    
    choice = st.radio(
        "Select your answer:",
        question["options"],
        index=0,
        label_visibility="collapsed"
    )

    # Track if answer has been submitted for this question
    question_id = question.get("id")
    
    # Initialize state for new question
    if "last_question_id" not in st.session_state or st.session_state.get("last_question_id") != question_id:
        st.session_state.answer_submitted = False
        st.session_state.hint_shown = False
        st.session_state.last_question_id = question_id
        # Record when this question was first shown
        st.session_state.question_start_time = time.time()
    
    # Hint and Submit buttons
    col1, col2 = st.columns([1, 1])
    with col1:
        hint_requested = st.button("💡 Request Hint", use_container_width=True, disabled=st.session_state.hint_shown)
    with col2:
        submitted = st.button("📤 Submit Answer", type="primary", use_container_width=True)
    
    # Show hint if requested
    if hint_requested and not st.session_state.hint_shown:
        st.session_state.hint_shown = True
        st.rerun()
    
    # Display hint if it was requested for this question
    if st.session_state.hint_shown and st.session_state.last_question_id == question_id:
        # Use the hint from the question if available, otherwise fallback to explanation or generic
        hint_text = question.get("hint", "")
        if not hint_text:
            # Fallback: try to create a hint from explanation
            explanation = question.get("explanation", "")
            if explanation:
                hint_text = explanation.split(".")[0] if "." in explanation else explanation
                if len(hint_text) > 100:
                    hint_text = hint_text[:100] + "..."
            else:
                hint_text = "Think about the key concepts related to this topic. Consider what the question is really asking."
        
        st.info(f"💡 **Hint:** {hint_text}")
        st.markdown("---")
    
    if submitted and not st.session_state.answer_submitted:
        # Validate inputs before processing (doesn't change reward logic)
        if not question:
            st.error("Invalid question. Please refresh and try again.")
            st.stop()
        
        if not choice or not isinstance(choice, str):
            st.error("Please select an answer before submitting.")
            st.stop()
        
        # Capture actual response time with safe fallback
        try:
            if "question_start_time" not in st.session_state:
                response_time = 5.0  # Default fallback
            else:
                elapsed = time.time() - st.session_state.question_start_time
                response_time = max(1.0, min(300.0, elapsed))  # Cap at 5 minutes, floor at 1 second
        except Exception:
            response_time = 5.0  # Safe fallback if timing fails
        
        # Process answer (core logic unchanged)
        try:
            reward, state = env.step(question, choice, response_time)
        except ValueError as e:
            st.error(f"Error processing answer: {e}. Please try again.")
            st.stop()
        except Exception as e:
            st.error(f"Unexpected error: {e}. The quiz will continue with default values.")
            # Use safe fallback - this preserves quiz flow but doesn't affect core logic
            reward = -0.3  # Default penalty for error case
            state = (1, 0, question.get("difficulty", "medium"))  # Default state
        next_state = state
        action = planner.select_action(state)
        planner.update(state, action, reward, next_state)
        # Normalize reward to [0,1] for bandit update (bandit expects success probability)
        normalized_reward = max(0.0, min(1.0, (reward + 0.3) / 1.6))  # Map [-0.3, 1.55] to [0, 1]
        bandit.update(question["difficulty"], normalized_reward)
        # Store action in history for analysis
        if env.history:
            env.history[-1]["rl_action"] = action
        st.session_state.answer_submitted = True
        st.session_state.last_question_id = question_id
        st.session_state.pending_action = action
        st.session_state.pending_reward = reward
        st.session_state.pending_correct = question["answer"].strip().lower() == choice.strip().lower()
        st.rerun()
    
    # Show answer feedback if submitted
    if st.session_state.answer_submitted and st.session_state.last_question_id == question_id:
        st.markdown("---")
        if st.session_state.pending_correct:
            st.success(f"✅ Correct! +{st.session_state.pending_reward:.2f} points")
        else:
            st.error(f"❌ Incorrect. The correct answer was: **{question['answer']}** ({st.session_state.pending_reward:.2f} points)")
        
        # Only show explanation if RL planner selected it (not hint - hints are only manual)
        if st.session_state.pending_action == "show_explanation":
            st.warning(f"📚 **Explanation:** {question.get('explanation', 'N/A')}")
        # Note: "give_hint" action from RL is tracked but not displayed - hints are only shown when user clicks "Request Hint"
        
        # Show reward breakdown and next difficulty prediction
        st.markdown("---")
        with st.expander("🔍 How was the reward calculated and how will next difficulty be chosen?", expanded=True):
            env: QuizEnv = st.session_state.env
            bandit: ThompsonSamplingBandit = st.session_state.bandit
            
            st.markdown("### 📊 Current Question Reward Breakdown")
            
            correct = st.session_state.pending_correct
            # Get the response time from history (approximate)
            response_time = env.history[-1]["response_time"] if env.history else env.avg_time
            
            if correct:
                st.markdown("**Correct Answer:** `Base + Speed Bonus + Difficulty Bonus - Frustration Penalty`")
                base = 1.0
                speed_bonus = max(0.0, 0.3 - 0.02 * (response_time - 5))
                diff_bonus = {"easy": 0.0, "medium": 0.1, "hard": 0.25}[question["difficulty"]]
                fru_penalty = -0.3 * env.frustration
                total_reward = base + speed_bonus + diff_bonus + fru_penalty
            else:
                st.markdown("**Wrong Answer:** `Base Penalty + Difficulty Penalty + Slow Penalty + Frustration Penalty` (always negative)")
                base_penalty = -0.5
                diff_penalty = {"easy": 0.0, "medium": -0.1, "hard": -0.2}[question["difficulty"]]
                slow_penalty = -0.1 if response_time > 10 else 0.0
                fru_penalty = -0.2 * env.frustration
                total_reward = base_penalty + diff_penalty + slow_penalty + fru_penalty
                base = base_penalty
                speed_bonus = slow_penalty  # Rename for display
                diff_bonus = diff_penalty  # Rename for display
            
            col1, col2 = st.columns(2)
            with col1:
                if correct:
                    st.write(f"**Base:** {base:.2f} (correct ✓)")
                    st.write(f"**Speed Bonus:** {speed_bonus:.2f} (time: {response_time:.1f}s)")
                else:
                    st.write(f"**Base Penalty:** {base:.2f} (wrong ✗)")
                    st.write(f"**Slow Penalty:** {speed_bonus:.2f} (time: {response_time:.1f}s)")
            with col2:
                if correct:
                    st.write(f"**Difficulty Bonus:** {diff_bonus:.2f} ({question['difficulty']} level)")
                else:
                    st.write(f"**Difficulty Penalty:** {diff_bonus:.2f} ({question['difficulty']} level)")
                st.write(f"**Frustration Penalty:** {fru_penalty:.2f}")
            
            st.markdown(f"**Total Reward:** `{total_reward:.2f}`")
            st.caption(f"This reward updates the bandit's belief about '{question['difficulty']}' difficulty effectiveness.")
            
            st.markdown("---")
            st.markdown("### 🎲 Next Difficulty Selection Process")
            
            # Show current context (after this answer)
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
            
            st.markdown("**Context for Next Question Selection:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Recent Accuracy (last 3)", f"{ctx.recent_accuracy:.1%}")
                st.caption(f"Overall: {ctx.overall_accuracy:.1%}")
            with col2:
                st.metric("Avg Response Time", f"{ctx.avg_time:.1f}s")
                st.caption(f"Streak: {ctx.streak:+d}")
            with col3:
                st.metric("Frustration", f"{ctx.frustration:.2f}")
                st.caption(f"Last: {ctx.last_difficulty} ({'✓' if ctx.last_correct else '✗'})")
            
            # Show bandit's current beliefs
            st.markdown("**Bandit's Current Beliefs (Beta Distribution):**")
            st.write("Each difficulty has learned parameters based on your past performance:")
            for arm in ["easy", "medium", "hard"]:
                alpha = bandit.alpha.get(arm, 1.0)
                beta = bandit.beta.get(arm, 1.0)
                expected_rate = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5
                st.write(f"- **{arm.title()}**: α={alpha:.2f}, β={beta:.2f} → Expected success rate: {expected_rate:.1%}")
            
            # Show context bonuses that will be applied (detailed breakdown)
            st.markdown("**Context Bonuses Breakdown (All Factors Combined):**")
            difficulty_order = {"easy": 0, "medium": 1, "hard": 2}
            last_level = difficulty_order.get(ctx.last_difficulty, 1)
            
            for arm in ["easy", "medium", "hard"]:
                bonus = bandit._context_bonus(arm, ctx)
                current_level = difficulty_order.get(arm, 1)
                level_diff = abs(current_level - last_level)
                
                # Show what's contributing
                if bonus != 0:
                    jump_warning = ""
                    if level_diff > 1:
                        jump_warning = f" ⚠️ (SKIPPING LEVEL: {ctx.last_difficulty}→{arm})"
                    st.write(f"- **{arm.title()}**: {bonus:+.2f} bonus{jump_warning}")
                else:
                    if level_diff > 1:
                        st.write(f"- **{arm.title()}**: {bonus:+.2f} (penalty for skipping level)")
                    else:
                        st.write(f"- **{arm.title()}**: {bonus:+.2f} (neutral)")
            
            # Calculate and show expected probabilities
            exp = get_selection_explanation(bandit, env)
            st.markdown("**Expected Selection Probabilities for Next Question:**")
            for arm, prob in sorted(exp["probabilities"].items(), key=lambda x: x[1], reverse=True):
                st.progress(prob, text=f"{arm.title()}: {prob:.1%} chance")
            
            # Explain the reasoning with new logic
            st.markdown("**Selection Logic (Improved Algorithm):**")
            
            # Show transition analysis
            st.markdown("**Transition Analysis:**")
            exp_probs = exp["probabilities"]
            last_level_idx = difficulty_order.get(ctx.last_difficulty, 1)
            
            for arm in ["easy", "medium", "hard"]:
                arm_level = difficulty_order.get(arm, 1)
                level_diff = abs(arm_level - last_level_idx)
                prob = exp_probs.get(arm, 0)
                
                if level_diff == 0:
                    transition_type = "Same level"
                elif level_diff == 1:
                    direction = "harder" if arm_level > last_level_idx else "easier"
                    transition_type = f"Adjacent ({direction})"
                else:
                    transition_type = f"⚠️ SKIPPING LEVEL"
                
                marker = "✅" if arm == st.session_state.get("last_selected_difficulty") else ""
                st.write(f"{marker} **{arm.title()}**: {prob:.1%} chance - {transition_type}")
            
            st.markdown("---")
            
            if ctx.recent_accuracy < 0.4 or ctx.frustration > 0.6:
                st.warning("📉 **Really Struggling** → System strongly favors **EASY** questions")
                st.write("- High bonus for easy (+0.6), penalty for hard (-0.4)")
            elif ctx.recent_accuracy < 0.5 or ctx.frustration > 0.5:
                st.warning("📉 **Struggling** → System favors **EASY/MEDIUM** questions")
                st.write("- Bonus for easy (+0.4), penalty for hard (-0.3)")
            elif ctx.recent_accuracy > 0.8 and ctx.frustration < 0.2 and ctx.streak >= 2:
                st.success("📈 **Excelling** → System can increase difficulty gradually")
                st.write("- Bonus for hard when appropriate, but respects gradual transitions")
            elif ctx.recent_accuracy > 0.7 and ctx.frustration < 0.3:
                st.success("📈 **Doing Well** → System encourages progression to **MEDIUM/HARD**")
                st.write("- Favors medium, allows hard if coming from medium+")
            else:
                st.info("⚖️ **Moderate Performance** → System balances exploration")
                st.write("- Favors medium with gradual transitions based on recent performance")
            
            # Show last question impact
            if not ctx.last_correct:
                st.caption(f"⚠️ Last question was **{ctx.last_difficulty}** and you got it **wrong** → System is more likely to go easier")
            
            st.caption("💡 **Key Improvements**: Uses recent accuracy (last 3 questions) instead of overall, prevents large jumps, considers last question outcome, and uses streak information.")
        
        # Show Next button
        if st.button("➡️ Next Question", type="primary", use_container_width=True):
            st.session_state.questions_asked += 1
            st.session_state.answer_submitted = False
            st.session_state.hint_shown = False
            st.session_state.last_question_id = None
            pick_question()
            st.rerun()
        return  # Don't show the question again until Next is clicked


if __name__ == "__main__":
    main()
