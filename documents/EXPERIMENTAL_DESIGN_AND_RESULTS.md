# Experimental Design and Results Documentation: Quizly

## Table of Contents

1. [Clearly Defined Experimental Methodology](#clearly-defined-experimental-methodology)
2. [Performance Metrics and Evaluation Criteria](#performance-metrics-and-evaluation-criteria)
3. [Learning Curves and Comparative Analyses](#learning-curves-and-comparative-analyses)
4. [Visualizations of Agent Behavior Improvement](#visualizations-of-agent-behavior-improvement)

---

## 1. Clearly Defined Experimental Methodology

### 1.1 Experimental Objectives

**Primary Objectives**:
1. Validate that RL agents learn and improve over time
2. Demonstrate that RL approach outperforms baseline strategies
3. Show convergence to effective policies
4. Analyze learning dynamics and agent behavior

**Research Questions**:
- Does the contextual bandit learn to select appropriate difficulty levels?
- Does Q-learning learn effective pedagogical actions?
- How does the combined RL approach compare to fixed strategies?
- What is the convergence rate and stability of learning?

### 1.2 Experimental Setup

#### 1.2.1 Environment Configuration

**Question Bank**:
- **Size**: 30 questions per experiment
- **Distribution**: ~10 easy, ~10 medium, ~10 hard
- **Source**: 
  - LLM-generated (OpenAI API) for real-world testing
  - Synthetic questions for controlled experiments

**Quiz Length**:
- **Standard**: 10 questions per episode
- **Extended**: Configurable (1-20 for multiple runs)

**Synthetic Learner** (for automated experiments):
- **Fixed Probabilities**:
  - Easy questions: 80% success rate
  - Medium questions: 55% success rate
  - Hard questions: 35% success rate
- **Response Time**: Random between 3-10 seconds
- **Rationale**: Represents a realistic learner profile

#### 1.2.2 RL Agent Configuration

**Thompson Sampling Bandit**:
- **Initial Parameters**: Beta(α=1, β=1) for all arms (uniform prior)
- **Arms**: {easy, medium, hard}
- **Context Features**: 8 features (accuracy, frustration, streak, etc.)
- **Temperature**: τ = 0.3 (softmax selection)
- **Update Rule**: α += reward, β += (1 - reward)

**Q-Learning Planner**:
- **State Space**: 27 states (3×3×3)
- **Action Space**: 3 actions
- **Hyperparameters**:
  - Learning rate (α): 0.3
  - Discount factor (γ): 0.9
  - Exploration (ε): 0.1
- **Initial Q-values**: 0.0 (optimistic initialization)

**Reward Function**:
- **Range**: Approximately [-1.0, +1.6]
- **Components**: Base, speed bonus, difficulty bonus, frustration penalty
- **Normalization**: Bandit uses normalized [0, 1], Q-learner uses full range

#### 1.2.3 Baseline Strategies

**Fixed Easy**:
- Always selects easy difficulty
- No learning or adaptation
- Represents "safe" teaching strategy

**Fixed Medium**:
- Always selects medium difficulty
- Moderate challenge level
- Common in traditional systems

**Fixed Hard**:
- Always selects hard difficulty
- Maximum challenge
- Represents "challenging" strategy

**Random**:
- Randomly selects difficulty (uniform distribution)
- No intelligence
- Represents baseline exploration

**Rationale**: These baselines allow us to measure the value added by RL adaptation.

### 1.3 Experimental Procedures

#### 1.3.1 Single Episode Procedure

**Steps**:
1. Initialize environment with question bank
2. Initialize RL agents (bandit and Q-learner)
3. For each question (1 to 10):
   a. Bandit selects difficulty based on current context
   b. Environment samples question from selected difficulty
   c. Learner answers (or synthetic learner responds)
   d. Environment computes reward
   e. Bandit updates Beta parameters
   f. Q-learner updates Q-values
   g. Q-learner selects pedagogical action
4. Collect metrics (rewards, accuracy, difficulty distribution, etc.)

**Data Collected Per Episode**:
- Question sequence (IDs, difficulties)
- Correctness (boolean per question)
- Response times (seconds)
- Rewards (per question, cumulative)
- RL actions (bandit selection, Q-learner action)
- Context values (accuracy, frustration, streak)

#### 1.3.2 Multiple Runs Procedure

**Purpose**: Statistical validation and robustness testing

**Configuration**:
- **Number of Runs**: 5-50 (default: 10)
- **Episodes per Run**: 1-20 (default: 10)
- **Total Interactions**: Runs × Episodes × Questions

**Procedure**:
1. For each run (1 to N):
   a. Reset all agents (fresh initialization)
   b. Run M episodes
   c. Collect metrics per episode
   d. Aggregate run-level statistics
2. Aggregate across all runs
3. Compute statistical measures (mean, std, CI, tests)

**Rationale**: 
- Multiple runs account for randomness
- Provides confidence intervals
- Enables statistical significance testing

#### 1.3.3 Baseline Comparison Procedure

**Purpose**: Compare RL performance against fixed strategies

**Procedure**:
1. Run RL system (N runs, M episodes)
2. For each baseline strategy:
   a. Run same number of episodes with fixed strategy
   b. Collect same metrics
   c. Compute statistics
3. Compare RL vs each baseline:
   a. Mean reward/accuracy
   b. Statistical tests (t-test, effect size)
   c. Learning curve overlays
   d. Improvement percentages

**Baseline Implementation**:
```python
def simulate_baseline_strategy(env, strategy, questions):
    """Runs episode with fixed strategy (no learning)."""
    if strategy == "fixed_easy":
        difficulty = "easy"
    elif strategy == "fixed_medium":
        difficulty = "medium"
    elif strategy == "fixed_hard":
        difficulty = "hard"
    else:  # random
        difficulty = random.choice(["easy", "medium", "hard"])
    
    # Run episode with fixed difficulty selection
    # No agent updates
```

### 1.4 Experimental Modes

#### 1.4.1 Self-Quiz Mode

**Purpose**: Real-world testing with human learners

**Procedure**:
- User interacts with system directly
- Answers questions manually
- System adapts in real-time
- Provides qualitative insights

**Use Cases**:
- User experience validation
- Qualitative feedback
- Real-world performance testing

#### 1.4.2 Simulate Mode

**Purpose**: Automated testing with synthetic learner

**Procedure**:
- Synthetic learner with fixed probabilities
- Automated question answering
- Same RL learning as self-quiz
- Faster iteration for experiments

**Use Cases**:
- Quick testing
- Learning curve generation
- Statistical validation
- Baseline comparisons

#### 1.4.3 Headless Simulator

**Purpose**: Large-scale experiments without UI

**Procedure**:
- Command-line execution
- Configurable parameters
- Batch processing
- Automated report generation

**Use Cases**:
- Multiple runs (50+)
- Extended episodes (500+)
- Statistical analysis
- Report generation

### 1.5 Experimental Controls

**Controlled Variables**:
- Question bank (same questions across strategies)
- Learner profile (same probabilities for synthetic learner)
- Reward function (same for all strategies)
- Episode length (10 questions)

**Random Variables**:
- Question sampling (within difficulty pool)
- Synthetic learner responses (probabilistic)
- Initial agent parameters (for multiple runs)

**Confounding Factors Mitigated**:
- Question order randomization
- Multiple runs for statistical robustness
- Same environment for all strategies

### 1.6 Reproducibility

**Random Seeds**:
- Configurable seed for reproducibility
- Same seed → same results

**Configuration Files**:
- Hyperparameters in code (documented)
- Environment variables for API keys
- No hidden parameters

**Data Persistence**:
- Questions saved to JSON
- Results can be exported to JSON
- Plots saved as PNG

---

## 2. Performance Metrics and Evaluation Criteria

### 2.1 Primary Metrics

#### 2.1.1 Reward Metrics

**Per-Question Reward**:
- **Definition**: Multi-component reward from environment
- **Range**: [-1.0, +1.6]
- **Components**: Base, speed, difficulty, frustration
- **Purpose**: Primary learning signal for both RL agents

**Cumulative Reward**:
- **Definition**: Sum of rewards across episode
- **Formula**: `Σ(reward_i) for i in 1..10`
- **Purpose**: Overall episode performance

**Average Reward**:
- **Definition**: Mean reward per question
- **Formula**: `cumulative_reward / num_questions`
- **Purpose**: Normalized performance metric

**Reward Distribution**:
- **Early Phase**: First 3 questions
- **Mid Phase**: Questions 4-7
- **Late Phase**: Last 3 questions
- **Purpose**: Analyze learning progression

#### 2.1.2 Accuracy Metrics

**Per-Question Accuracy**:
- **Definition**: Binary (correct/incorrect)
- **Purpose**: Direct learning outcome measure

**Running Accuracy**:
- **Definition**: Cumulative accuracy up to current question
- **Formula**: `correct_count / questions_asked`
- **Purpose**: Track accuracy progression

**Final Accuracy**:
- **Definition**: Overall accuracy at end of episode
- **Formula**: `total_correct / total_questions`
- **Purpose**: Episode-level performance

**Accuracy by Difficulty**:
- **Definition**: Accuracy broken down by difficulty level
- **Purpose**: Analyze performance at different challenge levels

#### 2.1.3 Learning Metrics

**Q-Value Convergence**:
- **Definition**: Change in Q-values over time
- **Metric**: Variance of Q-values, max Q-value trend
- **Purpose**: Verify Q-learner is learning

**Bandit Parameter Evolution**:
- **Definition**: Beta parameters (α, β) per arm over time
- **Metric**: Expected success rate = α / (α + β)
- **Purpose**: Verify bandit is learning difficulty preferences

**Policy Stability**:
- **Definition**: Consistency of action/difficulty selection
- **Metric**: Variance in selections over time
- **Purpose**: Verify convergence to stable policy

### 2.2 Secondary Metrics

#### 2.2.1 Difficulty Selection Metrics

**Difficulty Distribution**:
- **Definition**: Count/percentage of each difficulty selected
- **Purpose**: Analyze bandit's learned preferences

**Difficulty Progression**:
- **Definition**: Sequence of difficulties over episode
- **Purpose**: Analyze progression patterns (gradual vs. jumps)

**Level-Skipping Frequency**:
- **Definition**: Count of jumps > 1 level (e.g., easy→hard)
- **Purpose**: Validate gradual progression logic

**Backwards Progression Frequency**:
- **Definition**: Count of going easier after success
- **Purpose**: Validate backwards prevention logic

#### 2.2.2 Pedagogical Action Metrics

**Action Distribution**:
- **Definition**: Count/percentage of each Q-learner action
- **Actions**: ask_question, give_hint, show_explanation
- **Purpose**: Analyze learned pedagogical strategy

**Action by State**:
- **Definition**: Most common action per state
- **Purpose**: Understand learned policy

**Hint Usage**:
- **Definition**: Frequency of hint requests/actions
- **Purpose**: Analyze scaffolding strategy

#### 2.2.3 Temporal Metrics

**Response Time**:
- **Definition**: Time to answer each question (seconds)
- **Purpose**: Engagement and difficulty indicator

**Average Response Time**:
- **Definition**: Mean response time per episode
- **Purpose**: Overall engagement metric

**Response Time by Difficulty**:
- **Definition**: Mean response time per difficulty level
- **Purpose**: Analyze difficulty appropriateness

**Frustration Level**:
- **Definition**: Heuristic based on wrong answers and slow responses
- **Range**: [0, 1]
- **Purpose**: Learner state indicator

#### 2.2.4 Context Metrics

**Recent Accuracy**:
- **Definition**: Accuracy of last 3 questions
- **Purpose**: Short-term performance indicator

**Overall Accuracy**:
- **Definition**: Accuracy across all questions
- **Purpose**: Long-term performance indicator

**Streak**:
- **Definition**: Consecutive correct/incorrect count
- **Purpose**: Momentum indicator

**Consecutive Same Level**:
- **Definition**: Questions at same difficulty level
- **Purpose**: Progression speed indicator

### 2.3 Statistical Metrics

#### 2.3.1 Descriptive Statistics

**Mean**:
- **Definition**: Average value across runs/episodes
- **Formula**: `Σ(x_i) / n`
- **Purpose**: Central tendency

**Median**:
- **Definition**: Middle value when sorted
- **Purpose**: Robust to outliers

**Standard Deviation**:
- **Definition**: Measure of variability
- **Formula**: `sqrt(Σ(x_i - mean)² / (n-1))`
- **Purpose**: Uncertainty quantification

**Confidence Interval (95%)**:
- **Definition**: Range containing true mean with 95% confidence
- **Formula**: `mean ± t_critical × (std / sqrt(n))`
- **Purpose**: Statistical significance

**Range**:
- **Definition**: Min to max values
- **Purpose**: Spread indication

#### 2.3.2 Comparative Statistics

**T-Test**:
- **Purpose**: Compare RL vs baseline means
- **Null Hypothesis**: No difference in means
- **Alternative Hypothesis**: RL mean > baseline mean
- **Significance Level**: α = 0.05

**P-Value**:
- **Definition**: Probability of observing results if null is true
- **Interpretation**: p < 0.05 → statistically significant
- **Purpose**: Significance testing

**Effect Size (Cohen's d)**:
- **Definition**: Standardized difference between means
- **Formula**: `(mean_RL - mean_baseline) / pooled_std`
- **Interpretation**:
  - d < 0.2: Small effect
  - 0.2 ≤ d < 0.5: Medium effect
  - d ≥ 0.5: Large effect
- **Purpose**: Practical significance

**Improvement Percentage**:
- **Definition**: Relative improvement over baseline
- **Formula**: `((RL_mean - baseline_mean) / baseline_mean) × 100%`
- **Purpose**: Intuitive performance comparison

### 2.4 Evaluation Criteria

#### 2.4.1 Learning Performance Criteria

**Measurable Improvement**:
- **Criterion**: Reward/accuracy increases over time
- **Evidence**: Positive slope in learning curves
- **Threshold**: Statistically significant improvement (p < 0.05)

**Convergence to Effective Policies**:
- **Criterion**: Agents converge to stable, high-performing policies
- **Evidence**: 
  - Decreasing variance in selections
  - Stable Q-values and bandit parameters
  - Convergence detection (delta < threshold)
- **Threshold**: Convergence detected in late phase

**Stability of Learning Process**:
- **Criterion**: Low variance across runs
- **Evidence**: Narrow confidence intervals
- **Threshold**: CI width < 20% of mean

**Performance in Varied Environments**:
- **Criterion**: Works across different topics/question banks
- **Evidence**: Consistent performance across topics
- **Threshold**: No significant degradation

#### 2.4.2 Baseline Comparison Criteria

**Outperformance**:
- **Criterion**: RL mean > baseline mean
- **Evidence**: Positive improvement percentage
- **Threshold**: > 5% improvement

**Statistical Significance**:
- **Criterion**: Significant difference (p < 0.05)
- **Evidence**: T-test p-value
- **Threshold**: p < 0.05

**Practical Significance**:
- **Criterion**: Meaningful effect size
- **Evidence**: Cohen's d
- **Threshold**: d ≥ 0.2 (medium effect)

#### 2.4.3 Agent Behavior Criteria

**Appropriate Difficulty Selection**:
- **Criterion**: Bandit selects appropriate difficulties
- **Evidence**: 
  - Struggling learners → more easy questions
  - High performers → more hard questions
  - Gradual progression (no level skipping)
- **Threshold**: Qualitative analysis

**Effective Pedagogical Actions**:
- **Criterion**: Q-learner selects helpful actions
- **Evidence**: 
  - Hints when struggling
  - Explanations after wrong answers
  - Appropriate action distribution
- **Threshold**: Qualitative analysis

---

## 3. Learning Curves and Comparative Analyses

### 3.1 Learning Curve Generation

#### 3.1.1 Reward Learning Curves

**Per-Question Reward Curve**:
- **X-axis**: Question number (1-10)
- **Y-axis**: Reward per question
- **Data Points**: Individual rewards
- **Overlay**: Moving average (window=3)
- **Reference Line**: Mean reward across all questions

**Visualization**:
```python
plt.plot(question_numbers, rewards, alpha=0.3, label='Per-question')
plt.plot(question_numbers, moving_avg, linewidth=2, label='Moving Avg')
plt.axhline(mean_reward, color='r', linestyle='--', label='Mean')
```

**Interpretation**:
- **Upward trend**: Learning/improvement
- **Stable**: Converged policy
- **Downward trend**: Degradation (unexpected)

**Cumulative Reward Curve**:
- **X-axis**: Question number (1-10)
- **Y-axis**: Cumulative reward
- **Data Points**: Running sum of rewards
- **Purpose**: Overall performance progression

**Visualization**:
```python
cumulative = np.cumsum(rewards)
plt.plot(question_numbers, cumulative, linewidth=2)
```

**Interpretation**:
- **Steep slope**: High performance
- **Increasing slope**: Accelerating improvement
- **Decreasing slope**: Slowing improvement

#### 3.1.2 Accuracy Learning Curves

**Running Accuracy Curve**:
- **X-axis**: Question number (1-10)
- **Y-axis**: Running accuracy (0-1)
- **Data Points**: Cumulative accuracy up to current question
- **Reference Line**: Final accuracy marker

**Visualization**:
```python
running_accuracy = np.cumsum(correct) / np.arange(1, len(correct)+1)
plt.plot(question_numbers, running_accuracy, linewidth=2)
plt.axhline(final_accuracy, color='g', linestyle='--', label='Final')
```

**Interpretation**:
- **Upward trend**: Improving accuracy
- **Stable**: Consistent performance
- **Convergence**: Stabilizing to final accuracy

#### 3.1.3 Reward Distribution Analysis

**Early vs Late Phase Comparison**:
- **Early Phase**: First 3 questions
- **Late Phase**: Last 3 questions
- **Visualization**: Side-by-side histograms
- **Purpose**: Detect learning (shift in distribution)

**Visualization**:
```python
fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.hist(early_rewards, bins=20, alpha=0.7, label='Early')
ax2.hist(late_rewards, bins=20, alpha=0.7, label='Late')
```

**Interpretation**:
- **Rightward shift**: Improvement (higher rewards)
- **Narrower distribution**: More consistent (convergence)
- **No shift**: No learning detected

#### 3.1.4 Convergence Analysis

**Convergence Detection**:
- **Early Phase**: Questions 1-3 (mean, std)
- **Mid Phase**: Questions 4-7 (mean, std)
- **Late Phase**: Questions 8-10 (mean, std)
- **Delta Metrics**: Change between phases

**Metrics**:
- **Early-Mid Delta**: `mid_mean - early_mean`
- **Mid-Late Delta**: `late_mean - mid_mean`
- **Variance Reduction**: `early_std - late_std`

**Interpretation**:
- **Positive delta**: Improvement
- **Negative delta**: Decline
- **Small delta**: Convergence (stable)
- **Large variance reduction**: Convergence (consistent)

**Visualization**:
```python
phases = ['Early', 'Mid', 'Late']
means = [early_mean, mid_mean, late_mean]
stds = [early_std, mid_std, late_std]
plt.errorbar(phases, means, yerr=stds, marker='o', capsize=5)
```

### 3.2 Comparative Analyses

#### 3.2.1 Baseline Comparison Tables

**Mean Reward Comparison**:
| Strategy | Mean Reward | Std Dev | 95% CI | Improvement |
|----------|-------------|---------|--------|-------------|
| RL (Ours) | X.XX | ±X.XX | [X.XX, X.XX] | - |
| Fixed Easy | X.XX | ±X.XX | [X.XX, X.XX] | +X% |
| Fixed Medium | X.XX | ±X.XX | [X.XX, X.XX] | +X% |
| Fixed Hard | X.XX | ±X.XX | [X.XX, X.XX] | +X% |
| Random | X.XX | ±X.XX | [X.XX, X.XX] | +X% |

**Mean Accuracy Comparison**:
| Strategy | Mean Accuracy | Std Dev | 95% CI | Improvement |
|----------|---------------|---------|--------|-------------|
| RL (Ours) | X.XX | ±X.XX | [X.XX, X.XX] | - |
| Fixed Easy | X.XX | ±X.XX | [X.XX, X.XX] | +X% |
| Fixed Medium | X.XX | ±X.XX | [X.XX, X.XX] | +X% |
| Fixed Hard | X.XX | ±X.XX | [X.XX, X.XX] | +X% |
| Random | X.XX | ±X.XX | [X.XX, X.XX] | +X% |

**Statistical Tests**:
| Comparison | T-Statistic | P-Value | Cohen's d | Significant? |
|-----------|-------------|--------|-----------|--------------|
| RL vs Fixed Easy | X.XX | X.XXX | X.XX | Yes/No |
| RL vs Fixed Medium | X.XX | X.XXX | X.XX | Yes/No |
| RL vs Fixed Hard | X.XX | X.XXX | X.XX | Yes/No |
| RL vs Random | X.XX | X.XXX | X.XX | Yes/No |

#### 3.2.2 Visual Comparisons

**Bar Chart Comparison**:
- **X-axis**: Strategy names
- **Y-axis**: Mean reward/accuracy
- **Error Bars**: 95% confidence intervals
- **Purpose**: Visual comparison of performance

**Visualization**:
```python
strategies = ['RL', 'Fixed Easy', 'Fixed Medium', 'Fixed Hard', 'Random']
means = [rl_mean, easy_mean, med_mean, hard_mean, rand_mean]
errors = [rl_ci, easy_ci, med_ci, hard_ci, rand_ci]
plt.bar(strategies, means, yerr=errors, capsize=5)
plt.axhline(rl_mean, color='r', linestyle='--', label='RL Baseline')
```

**Learning Curve Overlays**:
- **Multiple lines**: One per strategy
- **X-axis**: Question number
- **Y-axis**: Cumulative reward or running accuracy
- **Purpose**: Compare learning progression

**Visualization**:
```python
for strategy, data in strategies_data.items():
    plt.plot(questions, data['cumulative'], label=strategy, linewidth=2)
plt.legend()
```

#### 3.2.3 Improvement Analysis

**Improvement Percentages**:
- **Formula**: `((RL - baseline) / baseline) × 100%`
- **Interpretation**: 
  - Positive: RL outperforms
  - Negative: RL underperforms
  - Large positive: Significant improvement

**Best Baseline Comparison**:
- **Identify**: Baseline with highest performance
- **Compare**: RL vs best baseline
- **Purpose**: Conservative comparison (worst-case for RL)

**Relative Performance**:
- **Ranking**: Order strategies by performance
- **Gap Analysis**: Difference between RL and next best
- **Purpose**: Competitive positioning

### 3.3 Multiple Runs Analysis

#### 3.3.1 Aggregated Learning Curves

**Mean Learning Curve**:
- **X-axis**: Question number
- **Y-axis**: Mean reward/accuracy across all runs
- **Confidence Band**: ±1 std or 95% CI
- **Purpose**: Show average learning with uncertainty

**Visualization**:
```python
mean_curve = np.mean(all_runs_rewards, axis=0)
std_curve = np.std(all_runs_rewards, axis=0)
plt.plot(questions, mean_curve, linewidth=2, label='Mean')
plt.fill_between(questions, 
                  mean_curve - std_curve, 
                  mean_curve + std_curve, 
                  alpha=0.3, label='±1 Std')
```

**Interpretation**:
- **Narrow band**: Consistent learning across runs
- **Wide band**: High variance (less consistent)
- **Upward trend**: Consistent improvement

#### 3.3.2 Distribution Analysis

**Reward Distribution Across Runs**:
- **X-axis**: Mean reward per run
- **Y-axis**: Frequency (histogram)
- **Overlay**: Normal distribution fit
- **Purpose**: Analyze variability

**Visualization**:
```python
plt.hist(run_means, bins=20, alpha=0.7, density=True)
x = np.linspace(min(run_means), max(run_means), 100)
plt.plot(x, normal_pdf(x, mean, std), 'r-', label='Normal Fit')
```

**Interpretation**:
- **Normal distribution**: Expected (central limit theorem)
- **Skewed**: Systematic bias
- **Wide spread**: High variance

#### 3.3.3 Statistical Summary

**Aggregated Statistics**:
- **Mean**: Average across all runs
- **Std**: Standard deviation across runs
- **CI**: Confidence interval for mean
- **Min/Max**: Range of performance

**Example Output**:
```
Reward Statistics (20 runs):
  Mean: 7.45 ± 0.32
  95% CI: [7.13, 7.77]
  Range: [6.89, 8.12]
  
Accuracy Statistics (20 runs):
  Mean: 0.72 ± 0.04
  95% CI: [0.68, 0.76]
  Range: [0.65, 0.80]
```

---

## 4. Visualizations of Agent Behavior Improvement

### 4.1 Learning Curve Visualizations

#### 4.1.1 Four-Panel Learning Curve Plot

**Panel 1: Reward Learning Curve**
- **Content**: Per-question rewards with moving average
- **Purpose**: Show reward progression over time
- **Features**:
  - Individual rewards (scatter, alpha=0.3)
  - Moving average line (window=3)
  - Mean reference line
  - Grid for readability

**Panel 2: Cumulative Reward**
- **Content**: Running sum of rewards
- **Purpose**: Overall performance accumulation
- **Features**:
  - Smooth line
  - Final value annotation
  - Slope indicators

**Panel 3: Running Accuracy**
- **Content**: Cumulative accuracy progression
- **Purpose**: Learning outcome improvement
- **Features**:
  - Accuracy line (0-1 scale)
  - Final accuracy marker
  - Target line (e.g., 0.7)

**Panel 4: Reward Distribution**
- **Content**: Early vs late phase histograms
- **Purpose**: Detect learning (distribution shift)
- **Features**:
  - Side-by-side histograms
  - Mean markers
  - Overlay comparison

**Implementation**:
```python
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Panel 1: Reward Learning Curve
axes[0, 0].scatter(questions, rewards, alpha=0.3, s=20)
axes[0, 0].plot(questions, moving_avg, 'b-', linewidth=2, label='Moving Avg')
axes[0, 0].axhline(mean_reward, 'r--', label='Mean')
axes[0, 0].set_xlabel('Question Number')
axes[0, 0].set_ylabel('Reward')
axes[0, 0].set_title('Reward Learning Curve')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Panel 2: Cumulative Reward
axes[0, 1].plot(questions, cumulative_reward, 'g-', linewidth=2)
axes[0, 1].set_xlabel('Question Number')
axes[0, 1].set_ylabel('Cumulative Reward')
axes[0, 1].set_title('Cumulative Reward')
axes[0, 1].grid(True, alpha=0.3)

# Panel 3: Running Accuracy
axes[1, 0].plot(questions, running_accuracy, 'purple', linewidth=2)
axes[1, 0].axhline(final_accuracy, 'r--', label=f'Final: {final_accuracy:.2f}')
axes[1, 0].set_xlabel('Question Number')
axes[1, 0].set_ylabel('Running Accuracy')
axes[1, 0].set_title('Accuracy Learning Curve')
axes[1, 0].set_ylim([0, 1])
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Panel 4: Reward Distribution
axes[1, 1].hist(early_rewards, bins=15, alpha=0.6, label='Early Phase', color='blue')
axes[1, 1].hist(late_rewards, bins=15, alpha=0.6, label='Late Phase', color='red')
axes[1, 1].axvline(np.mean(early_rewards), color='blue', linestyle='--', linewidth=2)
axes[1, 1].axvline(np.mean(late_rewards), color='red', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Reward')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Reward Distribution: Early vs Late')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('learning_curves.png', dpi=300, bbox_inches='tight')
```

#### 4.1.2 Convergence Visualization

**Phase Comparison Plot**:
- **X-axis**: Phase (Early, Mid, Late)
- **Y-axis**: Mean reward/accuracy
- **Error Bars**: Standard deviation
- **Purpose**: Visualize convergence

**Visualization**:
```python
phases = ['Early\n(Q1-3)', 'Mid\n(Q4-7)', 'Late\n(Q8-10)']
means = [early_mean, mid_mean, late_mean]
stds = [early_std, mid_std, late_std]

plt.errorbar(phases, means, yerr=stds, marker='o', 
             markersize=10, capsize=5, linewidth=2)
plt.ylabel('Mean Reward')
plt.title('Convergence Analysis: Reward by Phase')
plt.grid(True, alpha=0.3)
```

**Delta Indicators**:
- **Arrows**: Show change direction
- **Annotations**: Delta values
- **Color**: Green (improvement), Red (decline)

### 4.2 Agent Behavior Visualizations

#### 4.2.1 Difficulty Selection Analysis

**Difficulty Distribution Bar Chart**:
- **X-axis**: Difficulty level (Easy, Medium, Hard)
- **Y-axis**: Count or percentage
- **Purpose**: Show bandit's learned preferences

**Visualization**:
```python
difficulties = ['Easy', 'Medium', 'Hard']
counts = [easy_count, med_count, hard_count]
percentages = [c / sum(counts) * 100 for c in counts]

plt.bar(difficulties, counts, color=['green', 'orange', 'red'], alpha=0.7)
plt.ylabel('Count')
plt.title('Difficulty Selection Distribution')
for i, (c, p) in enumerate(zip(counts, percentages)):
    plt.text(i, c + 0.5, f'{c}\n({p:.1f}%)', ha='center')
```

**Average Reward by Difficulty**:
- **Table/Bar Chart**: Mean reward per difficulty
- **Purpose**: Validate difficulty appropriateness

**Difficulty Progression Timeline**:
- **X-axis**: Question number
- **Y-axis**: Difficulty level (categorical)
- **Purpose**: Visualize progression pattern

**Visualization**:
```python
difficulty_map = {'easy': 1, 'medium': 2, 'hard': 3}
difficulty_nums = [difficulty_map[d] for d in difficulty_sequence]

plt.plot(questions, difficulty_nums, marker='o', linewidth=2, markersize=8)
plt.yticks([1, 2, 3], ['Easy', 'Medium', 'Hard'])
plt.xlabel('Question Number')
plt.ylabel('Difficulty')
plt.title('Difficulty Progression Over Time')
plt.grid(True, alpha=0.3)
```

#### 4.2.2 Pedagogical Action Analysis

**Action Distribution Pie Chart**:
- **Slices**: ask_question, give_hint, show_explanation
- **Percentages**: Show distribution
- **Purpose**: Understand learned strategy

**Visualization**:
```python
actions = ['Ask Question', 'Give Hint', 'Show Explanation']
counts = [ask_count, hint_count, expl_count]
colors = ['blue', 'orange', 'green']

plt.pie(counts, labels=actions, autopct='%1.1f%%', colors=colors, startangle=90)
plt.title('Q-Learning Action Distribution')
```

**Action by State Heatmap**:
- **Rows**: States (accuracy_bucket × streak_bucket)
- **Columns**: Actions
- **Values**: Count or percentage
- **Purpose**: Understand learned policy

**Top Q-Values Table**:
- **Columns**: State, Action, Q-Value
- **Sorted**: By Q-value (descending)
- **Purpose**: Show learned value estimates

### 4.3 Baseline Comparison Visualizations

#### 4.3.1 Performance Comparison Charts

**Mean Reward Comparison Bar Chart**:
- **X-axis**: Strategy names
- **Y-axis**: Mean reward
- **Error Bars**: 95% CI
- **Highlight**: RL bar in different color

**Visualization**:
```python
strategies = ['RL\n(Ours)', 'Fixed\nEasy', 'Fixed\nMedium', 'Fixed\nHard', 'Random']
means = [rl_mean, easy_mean, med_mean, hard_mean, rand_mean]
errors = [rl_ci_width, easy_ci, med_ci, hard_ci, rand_ci]
colors = ['#2ecc71'] + ['#95a5a6'] * 4  # Green for RL, gray for baselines

plt.bar(strategies, means, yerr=errors, capsize=5, color=colors, alpha=0.7)
plt.ylabel('Mean Reward')
plt.title('Mean Reward Comparison: RL vs Baselines')
plt.axhline(rl_mean, color='r', linestyle='--', alpha=0.5, label='RL Baseline')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
```

**Mean Accuracy Comparison Bar Chart**:
- **Same structure as reward comparison**
- **Y-axis**: Mean accuracy (0-1)

**Improvement Percentage Chart**:
- **X-axis**: Baseline strategy
- **Y-axis**: Improvement percentage
- **Bars**: Positive (green) or negative (red)
- **Reference**: Zero line

**Visualization**:
```python
baselines = ['Fixed Easy', 'Fixed Medium', 'Fixed Hard', 'Random']
improvements = [imp_easy, imp_med, imp_hard, imp_rand]
colors = ['green' if imp > 0 else 'red' for imp in improvements]

plt.barh(baselines, improvements, color=colors, alpha=0.7)
plt.axvline(0, color='black', linewidth=1)
plt.xlabel('Improvement (%)')
plt.title('RL Improvement Over Baselines')
for i, imp in enumerate(improvements):
    plt.text(imp + 0.5 if imp > 0 else imp - 0.5, i, f'{imp:+.1f}%', 
             va='center', ha='left' if imp > 0 else 'right')
```

#### 4.3.2 Learning Curve Overlays

**Cumulative Reward Overlay**:
- **Multiple lines**: One per strategy
- **X-axis**: Question number
- **Y-axis**: Cumulative reward
- **Legend**: Strategy names
- **Purpose**: Compare learning progression

**Visualization**:
```python
for strategy, data in strategies_data.items():
    color = '#2ecc71' if strategy == 'RL' else '#95a5a6'
    linewidth = 3 if strategy == 'RL' else 2
    plt.plot(questions, data['cumulative'], label=strategy, 
             color=color, linewidth=linewidth)

plt.xlabel('Question Number')
plt.ylabel('Cumulative Reward')
plt.title('Learning Curve Comparison: RL vs Baselines')
plt.legend()
plt.grid(True, alpha=0.3)
```

**Running Accuracy Overlay**:
- **Same structure as cumulative reward**
- **Y-axis**: Running accuracy

### 4.4 Multiple Runs Visualizations

#### 4.4.1 Aggregated Learning Curves with Confidence Bands

**Mean Curve with Confidence Band**:
- **Line**: Mean across all runs
- **Band**: ±1 std or 95% CI
- **Purpose**: Show average learning with uncertainty

**Visualization**:
```python
mean_curve = np.mean(all_runs_rewards, axis=0)
std_curve = np.std(all_runs_rewards, axis=0)
ci_lower = mean_curve - 1.96 * std_curve / np.sqrt(n_runs)
ci_upper = mean_curve + 1.96 * std_curve / np.sqrt(n_runs)

plt.plot(questions, mean_curve, 'b-', linewidth=2, label='Mean')
plt.fill_between(questions, ci_lower, ci_upper, alpha=0.3, label='95% CI')
plt.xlabel('Question Number')
plt.ylabel('Reward')
plt.title(f'Learning Curve: Mean Across {n_runs} Runs')
plt.legend()
plt.grid(True, alpha=0.3)
```

#### 4.4.2 Distribution Plots

**Reward Distribution Across Runs**:
- **Histogram**: Mean reward per run
- **Overlay**: Normal distribution fit
- **Statistics**: Mean, std, CI annotations

**Visualization**:
```python
plt.hist(run_means, bins=20, alpha=0.7, density=True, edgecolor='black')
x = np.linspace(min(run_means), max(run_means), 100)
plt.plot(x, stats.norm.pdf(x, mean, std), 'r-', linewidth=2, label='Normal Fit')
plt.axvline(mean, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean:.2f}')
plt.xlabel('Mean Reward per Run')
plt.ylabel('Density')
plt.title(f'Reward Distribution Across {n_runs} Runs')
plt.legend()
plt.grid(True, alpha=0.3)
```

### 4.5 Correlation Analysis Visualizations

#### 4.5.1 Reward vs Difficulty Scatter

**Scatter Plot**:
- **X-axis**: Difficulty level (1=easy, 2=medium, 3=hard)
- **Y-axis**: Reward
- **Color**: By correctness (green=correct, red=incorrect)
- **Purpose**: Analyze reward-difficulty relationship

**Visualization**:
```python
colors = ['green' if c else 'red' for c in correctness]
plt.scatter(difficulty_nums, rewards, c=colors, alpha=0.6, s=50)
plt.xticks([1, 2, 3], ['Easy', 'Medium', 'Hard'])
plt.xlabel('Difficulty')
plt.ylabel('Reward')
plt.title('Reward vs Difficulty')
plt.grid(True, alpha=0.3)
```

#### 4.5.2 Reward vs Response Time Scatter

**Scatter Plot**:
- **X-axis**: Response time (seconds)
- **Y-axis**: Reward
- **Purpose**: Analyze speed-reward relationship

### 4.6 Implementation in UI

**Streamlit Integration**:
- All visualizations available in UI
- Interactive: Click "Show Statistical Analysis" button
- Configurable: Adjust runs/episodes via sliders
- Real-time: Generated on-demand

**Access Path**:
1. Complete quiz (self-quiz or simulate)
2. Click "📊 Show Statistical Analysis & Visualizations"
3. Scroll through sections:
   - Learning Curves (4-panel)
   - Convergence Analysis
   - Difficulty Selection Analysis
   - Baseline Comparison
   - Multiple Experimental Runs

---

## Summary

This documentation provides:

✅ **Clearly defined experimental methodology** with procedures, controls, and reproducibility  
✅ **Comprehensive performance metrics** (primary, secondary, statistical) with evaluation criteria  
✅ **Detailed learning curve generation** and comparative analysis methods  
✅ **Complete visualization specifications** for all agent behavior improvements  

All visualizations are implemented in the codebase and available in both command-line tools and the Streamlit UI.

