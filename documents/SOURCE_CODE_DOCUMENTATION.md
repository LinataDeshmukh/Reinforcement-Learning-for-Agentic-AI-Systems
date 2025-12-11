# Source Code Documentation: Quizly

## Table of Contents

1. [Complete Implementation with Clear Code Organization](#complete-implementation-with-clear-code-organization)
2. [Documentation of Reinforcement Learning Approach](#documentation-of-reinforcement-learning-approach)
3. [Installation and Setup Instructions](#installation-and-setup-instructions)
4. [Test Environment or Simulation Framework](#test-environment-or-simulation-framework)

---

## 1. Complete Implementation with Clear Code Organization

### Project Structure

```
Quizly/
├── app.py                          # Main Streamlit application (orchestration)
├── pyproject.toml                  # Poetry dependency management
├── poetry.lock                     # Locked dependencies
├── requirements.txt                # Alternative: pip requirements (reference)
├── .env.example                    # Environment variable template
├── README.md                       # User guide and quick start
├── PROJECT_DOCUMENTATION.md         # Comprehensive project documentation
├── SOURCE_CODE_DOCUMENTATION.md     # This file
├── VIDEO_SCRIPT.md                  # Video demonstration script
│
├── src/                            # Source code directory
│   ├── agents/                     # RL agents and LLM integration
│   │   ├── __init__.py
│   │   ├── difficulty_bandit.py    # Thompson Sampling bandit (240+ lines)
│   │   ├── q_learning_planner.py   # Q-learning planner (84 lines)
│   │   └── llm_question_generator.py  # OpenAI question generation (183 lines)
│   │
│   └── env/                        # Environment implementation
│       ├── __init__.py
│       └── quiz_env.py             # Quiz environment with reward shaping (181 lines)
│
├── data/                           # Data directory
│   └── questions.json              # Generated/saved question bank
│
├── experiments/                    # Experimental framework
│   ├── __init__.py
│   ├── simulator.py                # Quick learning curve generator (139 lines)
│   ├── analysis.py                 # Comprehensive statistical analysis (540+ lines)
│   └── README.md                   # Experiment documentation
│
└── report/                         # Technical documentation
    └── REPORT.md                   # Technical report (export to PDF)
```

### Code Organization Principles

#### 1.1 Modular Architecture

The codebase follows a **modular architecture** with clear separation of concerns:

- **`src/agents/`**: Contains all RL agents and AI components
  - `difficulty_bandit.py`: Difficulty selection agent
  - `q_learning_planner.py`: Pedagogical action selection agent
  - `llm_question_generator.py`: LLM integration (external tool)

- **`src/env/`**: Contains the environment implementation
  - `quiz_env.py`: Manages quiz state, reward calculation, question sampling

- **`app.py`**: Orchestration layer
  - Coordinates agents and environment
  - Manages UI and user interactions
  - Handles statistical analysis

- **`experiments/`**: Standalone experimental tools
  - `simulator.py`: Quick testing and learning curves
  - `analysis.py`: Comprehensive statistical validation

#### 1.2 Component Responsibilities

##### `src/agents/difficulty_bandit.py` (Thompson Sampling Bandit)

**Purpose**: Implements contextual Thompson Sampling for adaptive difficulty selection.

**Key Classes**:
- `Context`: Dataclass for learner context (accuracy, frustration, streak, etc.)
- `ThompsonSamplingBandit`: Main bandit implementation

**Key Methods**:
- `select_arm(context: Context) -> str`: Selects difficulty based on context
- `update(arm: str, reward: float)`: Updates Beta parameters
- `_context_bonus(arm: str, context: Context) -> float`: Computes context-aware bonuses
- `_get_tiered_progression_bonus(...)`: Implements tiered progression logic

**Dependencies**: `numpy`, `dataclasses`

**Lines of Code**: ~240

##### `src/agents/q_learning_planner.py` (Q-Learning Planner)

**Purpose**: Implements tabular Q-learning for pedagogical action selection.

**Key Classes**:
- `QLearningPlanner`: Main Q-learning implementation

**Key Methods**:
- `select_action(state: State, epsilon: float = 0.1) -> Action`: Epsilon-greedy action selection
- `update(state: State, action: Action, reward: float, next_state: State)`: TD-learning update
- `get_q_value(state: State, action: Action) -> float`: Retrieves Q-value

**State Space**: `(accuracy_bucket, streak_bucket, difficulty)` = 27 states
**Action Space**: `{ask_question, give_hint, show_explanation}` = 3 actions

**Dependencies**: `typing`, `random`, `defaultdict`

**Lines of Code**: ~84

##### `src/env/quiz_env.py` (Quiz Environment)

**Purpose**: Manages quiz state, computes rewards, and samples questions.

**Key Classes**:
- `QuizEnv`: Main environment class

**Key Methods**:
- `sample_question(difficulty: str) -> Dict`: Samples question with repetition prevention
- `submit_answer(question_id: str, answer: str, response_time: float) -> Dict`: Processes answer
- `_compute_reward(correct: bool, response_time: float, difficulty: str) -> float`: Reward shaping
- `_state() -> State`: Computes current state (discretized)
- `get_context() -> Context`: Builds context for bandit

**Reward Components**:
- Base reward: +1.0 (correct) / -0.5 (incorrect)
- Speed bonus: Up to +0.3
- Difficulty bonus: +0.25 (hard), +0.1 (medium), +0.0 (easy)
- Frustration penalty: -0.3 × frustration

**Dependencies**: `typing`, `random`, `dataclasses`

**Lines of Code**: ~181

##### `src/agents/llm_question_generator.py` (LLM Integration)

**Purpose**: Generates quiz questions using OpenAI API.

**Key Classes**:
- `LLMQuestionGenerator`: OpenAI API wrapper

**Key Methods**:
- `generate(topic: str, count: int = 30) -> List[Dict]`: Generates questions
- `_normalize_question_ids(questions: List[Dict]) -> List[Dict]`: Ensures consistent IDs

**Features**:
- Balanced difficulty distribution (~10 easy, ~10 medium, ~10 hard)
- Structured JSON output with hints and explanations
- Error handling for API failures
- ID normalization (q1, q2, q3...)

**Dependencies**: `openai`, `json`, `os`, `dotenv`

**Lines of Code**: ~183

##### `app.py` (Main Application)

**Purpose**: Streamlit UI and orchestration layer.

**Key Functions**:
- `main()`: Entry point, session state management
- `render_sidebar()`: Displays progress and statistics
- `render_quiz()`: Main quiz loop
- `render_rl_summary()`: End-of-quiz RL analysis
- `render_statistical_analysis()`: Comprehensive statistical analysis
- `simulate_baseline_strategy()`: Baseline comparison logic

**Features**:
- Two modes: Self-quiz (interactive) and Simulate (automated)
- Real-time RL feedback and explanations
- Statistical analysis with visualizations
- Baseline comparisons
- Multiple experimental runs

**Dependencies**: `streamlit`, `numpy`, `matplotlib`, `scipy`, `pandas`

**Lines of Code**: ~1,200+

##### `experiments/simulator.py` (Quick Simulator)

**Purpose**: Headless simulator for quick learning curve generation.

**Key Functions**:
- `synthetic_questions() -> List[Dict]`: Generates synthetic question bank
- `simulate(episodes: int = 500) -> Dict`: Runs simulation and collects metrics
- `plot_learning_curves(...)`: Generates learning curve plots

**Usage**: Quick testing without UI, generates learning curves

**Dependencies**: `numpy`, `matplotlib`

**Lines of Code**: ~139

##### `experiments/analysis.py` (Comprehensive Analysis)

**Purpose**: Statistical validation with multiple runs and baseline comparisons.

**Key Functions**:
- `simulate_episode(...)`: Runs single RL episode
- `simulate_baseline(...)`: Runs baseline strategy episode
- `run_multiple_experiments(...)`: Orchestrates multiple runs
- `statistical_analysis(...)`: Performs statistical tests
- `plot_learning_curves(...)`: Generates multi-panel visualizations

**Features**:
- Multiple simulation runs (configurable)
- Baseline strategy comparisons
- Statistical tests (t-tests, effect sizes, CI)
- Convergence analysis
- Report generation

**Dependencies**: `numpy`, `matplotlib`, `scipy`, `json`

**Lines of Code**: ~540+

#### 1.3 Code Quality Features

**Type Hints**: Used throughout for clarity and IDE support
```python
def select_arm(self, context: Context) -> str:
    ...
```

**Docstrings**: Functions have descriptive docstrings
```python
def _compute_reward(self, correct: bool, response_time: float, difficulty: str) -> float:
    """
    Computes multi-component reward based on correctness, speed, difficulty, and frustration.
    
    Args:
        correct: Whether the answer was correct
        response_time: Time taken to answer (seconds)
        difficulty: Question difficulty level
        
    Returns:
        Reward value (can be positive or negative)
    """
```

**Error Handling**: Boundary-based error handling (file I/O, API calls)
```python
try:
    questions = self.generate(topic, count)
except Exception as e:
    st.error(f"LLM generation failed: {e}")
    return
```

**Consistent Naming**: 
- Classes: `PascalCase` (e.g., `ThompsonSamplingBandit`)
- Functions: `snake_case` (e.g., `select_arm`)
- Constants: `UPPER_CASE` (e.g., `DIFFICULTY_ORDER`)

**Modular Design**: Each component has a single, clear responsibility

---

## 2. Documentation of Reinforcement Learning Approach

### 2.1 Method 1: Value-Based Learning (Q-Learning)

#### 2.1.1 Algorithm Overview

**Implementation**: Tabular Q-Learning with Temporal Difference (TD) learning

**Location**: `src/agents/q_learning_planner.py`

#### 2.1.2 State Space Design

The state space is **discretized** into buckets for computational efficiency:

```python
State = Tuple[int, int, str]  # (accuracy_bucket, streak_bucket, difficulty)
```

**Accuracy Bucket** (3 levels):
- `0`: Low accuracy (< 40%)
- `1`: Medium accuracy (40-70%)
- `2`: High accuracy (> 70%)

**Streak Bucket** (3 levels):
- `0`: Negative streak (≤ -2)
- `1`: Neutral streak (-1 to 1)
- `2`: Positive streak (≥ 2)

**Difficulty** (3 levels):
- `"easy"`, `"medium"`, `"hard"`

**Total States**: 3 × 3 × 3 = **27 discrete states**

**Rationale**: 
- Discretization allows efficient tabular learning
- Buckets capture meaningful performance categories
- Small state space enables fast convergence

#### 2.1.3 Action Space Design

```python
Action = str  # One of: "ask_question", "give_hint", "show_explanation"
```

**Actions**:
1. **`ask_question`**: Move to next question (default, no intervention)
2. **`give_hint`**: Provide subtle guidance (user must request manually)
3. **`show_explanation`**: Show full explanation after answer

**Rationale**:
- Three actions provide sufficient pedagogical variety
- Actions have clear, distinct purposes
- Actions are implementable in the UI

#### 2.1.4 Reward Function Engineering

The reward function is implemented in `src/env/quiz_env.py`:

```python
def _compute_reward(self, correct: bool, response_time: float, difficulty: str) -> float:
    if correct:
        base = 1.0
        speed_bonus = max(0.0, 0.3 - 0.02 * (response_time - 5))
        diff_bonus = {"easy": 0.0, "medium": 0.1, "hard": 0.25}[difficulty]
        fru_penalty = -0.3 * self.frustration
        return base + speed_bonus + diff_bonus + fru_penalty
    else:
        base_penalty = -0.5
        diff_penalty = {"easy": 0.0, "medium": -0.1, "hard": -0.2}[difficulty]
        slow_penalty = -0.1 if response_time > 10 else 0.0
        fru_penalty = -0.2 * self.frustration
        return base_penalty + diff_penalty + slow_penalty + fru_penalty
```

**Reward Components**:

1. **Base Reward**:
   - Correct: +1.0 (encourages correctness)
   - Incorrect: -0.5 (always negative, clear signal)

2. **Speed Bonus** (correct answers only):
   - Formula: `max(0.0, 0.3 - 0.02 * (response_time - 5))`
   - Up to +0.3 for responses < 5 seconds
   - Decays linearly after 5 seconds
   - Rationale: Encourages engagement and quick recall

3. **Difficulty Bonus** (correct answers only):
   - Easy: +0.0
   - Medium: +0.1
   - Hard: +0.25
   - Rationale: Encourages tackling harder questions

4. **Frustration Penalty**:
   - Formula: `-0.3 * frustration` (correct) or `-0.2 * frustration` (incorrect)
   - Frustration: Heuristic based on wrong answers and slow responses
   - Rationale: Prevents overwhelming the learner

**Reward Range**: Approximately [-1.0, +1.6]

**Design Choices**:
- **Always negative for wrong answers**: Ensures clear learning signal
- **Difficulty-scaled penalties**: Harder questions penalize more when wrong
- **Frustration awareness**: Prevents system from over-challenging
- **Speed component**: Encourages engagement without rushing

#### 2.1.5 Learning Algorithm

**TD-Learning Update** (Bellman equation):

```python
Q(s, a) ← Q(s, a) + α[r + γ·max Q(s', a') - Q(s, a)]
```

**Hyperparameters**:
- **Learning rate (α)**: 0.3
  - Rationale: Moderate learning speed, balances stability and adaptation
- **Discount factor (γ)**: 0.9
  - Rationale: High value on future rewards (long-term learning)
- **Exploration (ε)**: 0.1
  - Rationale: 10% exploration, 90% exploitation (mostly greedy)

**Implementation**:
```python
def update(self, state: State, action: Action, reward: float, next_state: State):
    current_q = self.q_table[state][action]
    max_next_q = max(self.q_table[next_state].values())
    td_target = reward + self.gamma * max_next_q
    td_error = td_target - current_q
    self.q_table[state][action] = current_q + self.alpha * td_error
```

**Action Selection** (Epsilon-greedy):
```python
def select_action(self, state: State, epsilon: float = 0.1) -> Action:
    if random.random() < epsilon:
        return random.choice(list(self.actions))
    else:
        return max(self.q_table[state], key=self.q_table[state].get)
```

#### 2.1.6 What the Agent Learns

The Q-learner learns:
- **When to give hints**: In states with low accuracy and negative streaks
- **When to show explanations**: After incorrect answers, especially on hard questions
- **When to just move on**: When learner is doing well (high accuracy, positive streak)

**Example Learned Policy**:
- State: (low accuracy, negative streak, hard) → Action: `show_explanation`
- State: (high accuracy, positive streak, easy) → Action: `ask_question`
- State: (medium accuracy, neutral streak, medium) → Action: `give_hint`

### 2.2 Method 2: Exploration Strategies (Thompson Sampling)

#### 2.2.1 Algorithm Overview

**Implementation**: Contextual Thompson Sampling with Beta distribution priors

**Location**: `src/agents/difficulty_bandit.py`

#### 2.2.2 Thompson Sampling

**Mathematical Foundation**:

For each arm (difficulty level) `a ∈ {easy, medium, hard}`:
- **Prior**: Beta(α_a, β_a) distribution
- **Initial**: α_a = 1, β_a = 1 (uniform prior)
- **Sample**: θ_a ~ Beta(α_a, β_a)
- **Select**: Arm with highest sample (with context bonuses)

**Update Rule** (after observing reward r ∈ [0, 1]):
- α_a ← α_a + r
- β_a ← β_a + (1 - r)

**Rationale**:
- Beta distribution naturally models success/failure probabilities
- Thompson Sampling balances exploration and exploitation
- Contextual extension allows situation-aware exploration

#### 2.2.3 Contextual Bandits

**Context Features**:

```python
@dataclass
class Context:
    recent_accuracy: float      # Last 3 questions (0-1)
    overall_accuracy: float     # All questions (0-1)
    avg_time: float             # Average response time (seconds)
    frustration: float          # Frustration level (0-1)
    last_difficulty: str         # Previous question difficulty
    last_correct: bool          # Whether last question was correct
    streak: int                 # Current streak (positive or negative)
    consecutive_same_level: int # Questions at current difficulty
```

**Context Bonus Function**:

The context bonus `b(arm, context)` biases arm selection:

```python
def _context_bonus(self, arm: str, context: Context) -> float:
    bonus = 0.0
    
    # Struggling learners: strongly favor easy
    if context.overall_accuracy < 0.5 or context.frustration > 0.5:
        if arm == "easy":
            bonus += 0.4 + 0.2 * (1 - context.overall_accuracy)
        elif arm == "hard":
            bonus -= 0.3 + 0.1 * context.frustration
    
    # High performers: encourage harder questions
    elif context.overall_accuracy > 0.7 and context.frustration < 0.3:
        if arm == "hard":
            bonus += 0.2
        elif arm == "easy":
            bonus -= 0.1
    
    # Tiered progression logic
    bonus += self._get_tiered_progression_bonus(arm, context)
    
    # Backwards progression prevention
    if context.last_correct and context.last_difficulty:
        bonus += self._prevent_backwards_progression(arm, context)
    
    # Level-skipping prevention
    bonus += self._prevent_level_skipping(arm, context)
    
    return bonus
```

**Key Features**:

1. **Struggling Learner Detection**:
   - Low accuracy (< 50%) or high frustration (> 0.5)
   - Strongly favors easy questions (+0.4 to +0.6 bonus)
   - Penalizes hard questions (-0.3 to -0.4)

2. **High Performer Encouragement**:
   - High accuracy (> 70%) and low frustration (< 0.3)
   - Encourages hard questions (+0.2)
   - Slight penalty for easy (-0.1)

3. **Tiered Progression**:
   - **Easy → Medium**: After 1-2 correct (if accuracy > 0.8)
   - **Medium → Hard**: After 2-3 correct (if accuracy > 0.85 AND streak ≥ 2)
   - **Hard**: Can stay longer (3-4 questions)

4. **Backwards Progression Prevention**:
   - After correct answer, penalizes going easier
   - Exception: High frustration allows regression

5. **Level-Skipping Prevention**:
   - Penalty of -2.0 for jumping > 1 level
   - Additional -1.0 for easy→hard or hard→easy
   - Enforces gradual transitions

#### 2.2.4 Selection Process

```python
def select_arm(self, context: Context) -> str:
    samples = {}
    bonuses = {}
    
    # Sample from Beta distributions
    for arm in self.arms:
        alpha, beta = self.beta_params[arm]
        sample = np.random.beta(alpha, beta)
        bonus = self._context_bonus(arm, context)
        samples[arm] = sample
        bonuses[arm] = bonus
    
    # Add context bonuses
    adjusted_samples = {arm: sample + bonus 
                       for arm, sample in samples.items() 
                       for bonus in [bonuses[arm]]}
    
    # Softmax selection with temperature
    probabilities = self._softmax(adjusted_samples, temperature=0.3)
    
    # Post-process to prevent level skipping
    probabilities = self._enforce_gradual_transitions(
        probabilities, context.last_difficulty
    )
    
    return np.random.choice(list(probabilities.keys()), p=list(probabilities.values()))
```

**Rationale**:
- Beta sampling provides exploration
- Context bonuses provide exploitation
- Softmax with temperature balances both
- Post-processing enforces pedagogical constraints

#### 2.2.5 What the Agent Learns

The bandit learns:
- **Which difficulty works best** for the current learner
- **When to explore** vs. **when to exploit**
- **Context-dependent selection**: Same learner state → different difficulties based on context

**Example Learned Behavior**:
- Struggling learner (low accuracy, high frustration) → Selects easy questions
- High performer (high accuracy, low frustration) → Selects hard questions
- Moderate performer → Explores medium, occasionally easy/hard

### 2.3 Integration of Both Methods

#### 2.3.1 How They Work Together

**Orchestration** (in `app.py`):

```python
# 1. Bandit selects difficulty
difficulty = bandit.select_arm(context)

# 2. Environment samples question
question = env.sample_question(difficulty)

# 3. User answers
result = env.submit_answer(question_id, answer, response_time)

# 4. Reward computed
reward = result['reward']

# 5. Bandit updates (normalized reward)
normalized_reward = (reward + 1.0) / 2.0  # Map to [0, 1]
bandit.update(difficulty, normalized_reward)

# 6. Q-learner updates (full reward)
state = env._state()
next_state = env._state()  # After update
planner.update(state, action, reward, next_state)

# 7. Q-learner selects pedagogical action
action = planner.select_action(next_state)
```

**Shared Reward Signal**:
- Both agents learn from the same reward
- Bandit uses normalized version [0, 1] for Beta updates
- Q-learner uses full reward [-1.0, +1.6] for Q-value updates

**Complementary Roles**:
- **Bandit**: Optimizes **what** to teach (difficulty)
- **Q-learner**: Optimizes **how** to teach (pedagogy)

#### 2.3.2 Learning Dynamics

**Early Phase**:
- Bandit explores all difficulties
- Q-learner explores all actions
- High variance in selections

**Mid Phase**:
- Bandit starts exploiting based on performance
- Q-learner starts preferring effective actions
- Variance decreases

**Late Phase**:
- Bandit converges to optimal difficulty for learner
- Q-learner converges to optimal pedagogical strategy
- Stable, personalized policy

---

## 3. Installation and Setup Instructions

### 3.1 Prerequisites

- **Python**: 3.10, 3.11, or 3.12 (3.13 not supported)
- **Poetry**: Dependency management tool
- **OpenAI API Key**: For question generation (optional for simulation mode)

### 3.2 Installation Steps

#### Step 1: Clone Repository

```bash
git clone <repository-url>
cd Quizly
```

#### Step 2: Install Poetry (if not installed)

**macOS/Linux**:
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

**Windows**:
```powershell
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -
```

**Verify installation**:
```bash
poetry --version
```

#### Step 3: Install Dependencies

```bash
poetry install
```

This will:
- Create a virtual environment
- Install all dependencies from `pyproject.toml`
- Lock versions in `poetry.lock`

**Dependencies installed**:
- `streamlit`: Web UI framework
- `openai`: LLM integration
- `numpy`: Numerical computations
- `matplotlib`: Plotting and visualizations
- `scipy`: Statistical tests
- `pandas`: Data manipulation
- `python-dotenv`: Environment variable management

#### Step 4: Set Up Environment Variables

**Create `.env` file**:
```bash
cp .env.example .env
```

**Edit `.env`** and add your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

**Note**: API key is optional if you only want to use simulation mode or existing questions.

#### Step 5: Verify Installation

```bash
# Activate virtual environment
poetry shell

# Run Streamlit app
poetry run streamlit run app.py
```

The app should open in your browser at `http://localhost:8501`.

### 3.3 Alternative Installation (pip)

If you prefer pip over Poetry:

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables (same as above)
cp .env.example .env
# Edit .env with your API key

# Run app
streamlit run app.py
```

### 3.4 Troubleshooting

#### Issue: Poetry Python version mismatch

**Error**: `The currently activated Python version 3.13.6 is not supported`

**Solution**: Use Python 3.11 or 3.12:
```bash
# Install Python 3.11 (example for macOS)
brew install python@3.11

# Tell Poetry to use it
poetry env use python3.11

# Reinstall
poetry install
```

#### Issue: OpenAI API errors

**Error**: `LLM generation failed: API key not found`

**Solution**: 
1. Check `.env` file exists and contains `OPENAI_API_KEY=...`
2. Restart Streamlit after creating `.env`
3. Verify API key is valid

#### Issue: Import errors

**Error**: `ModuleNotFoundError: No module named 'streamlit'`

**Solution**: Ensure virtual environment is activated:
```bash
poetry shell
# or
source venv/bin/activate
```

### 3.5 Project Configuration

**Python Version**: Specified in `pyproject.toml`:
```toml
[tool.poetry.dependencies]
python = ">=3.10,<3.13"
```

**Dependencies**: All listed in `pyproject.toml` under `[tool.poetry.dependencies]`

**Environment Variables**: Required variables listed in `.env.example`

---

## 4. Test Environment or Simulation Framework

### 4.1 Overview

Quizly provides **two simulation frameworks** for testing and evaluation:

1. **Quick Simulator** (`experiments/simulator.py`): Fast learning curve generation
2. **Comprehensive Analysis Tool** (`experiments/analysis.py`): Statistical validation with baselines

### 4.2 Quick Simulator

#### 4.2.1 Purpose

- Generate learning curves quickly
- Test RL algorithms without UI
- Visualize reward progression

#### 4.2.2 Usage

**Basic usage**:
```bash
poetry run python experiments/simulator.py
```

**With options**:
```bash
poetry run python experiments/simulator.py --episodes 500 --plot
```

**Parameters**:
- `--episodes`: Number of episodes to run (default: 500)
- `--plot`: Generate and save learning curve plot

#### 4.2.3 Implementation

**Synthetic Questions**:
```python
def synthetic_questions():
    """Generates synthetic question bank with fixed difficulty distribution."""
    questions = []
    for i in range(30):
        difficulty = ["easy", "medium", "hard"][i % 3]
        questions.append({
            "id": f"q{i+1}",
            "question": f"Synthetic {difficulty} question {i+1}",
            "options": ["A", "B", "C", "D"],
            "correct": "A",
            "difficulty": difficulty,
            "hint": "Hint",
            "explanation": "Explanation"
        })
    return questions
```

**Synthetic Learner**:
- Fixed correctness probabilities:
  - Easy: 80% success rate
  - Medium: 55% success rate
  - Hard: 35% success rate
- Response time: Random between 3-10 seconds

**Simulation Loop**:
```python
def simulate(episodes: int = 500):
    env = QuizEnv(synthetic_questions())
    bandit = ThompsonSamplingBandit()
    planner = QLearningPlanner()
    
    rewards = []
    for episode in range(episodes):
        # Run quiz
        # Collect metrics
        rewards.append(episode_reward)
    
    return {
        "rewards": rewards,
        "avg_reward": np.mean(rewards),
        # ... more metrics
    }
```

#### 4.2.4 Output

**Console Output**:
- Average reward per episode
- Final Q-table size
- Bandit parameters
- Convergence metrics

**Plot** (if `--plot` flag):
- Saves `learning_curve.png` with:
  - Reward over episodes
  - Moving average
  - Convergence line

### 4.3 Comprehensive Analysis Tool

#### 4.3.1 Purpose

- Statistical validation with multiple runs
- Baseline strategy comparisons
- Convergence analysis
- Report generation

#### 4.3.2 Usage

**Basic usage**:
```bash
poetry run python experiments/analysis.py
```

**With options**:
```bash
poetry run python experiments/analysis.py \
    --runs 20 \
    --episodes 500 \
    --steps 100 \
    --baseline \
    --plot \
    --report
```

**Parameters**:
- `--runs`: Number of experimental runs (default: 10)
- `--episodes`: Episodes per run (default: 500)
- `--steps`: Steps per episode (default: 10, quiz length)
- `--baseline`: Include baseline comparisons
- `--plot`: Generate learning curve plots
- `--report`: Generate text report

#### 4.3.3 Implementation

**Multiple Runs**:
```python
def run_multiple_experiments(runs: int = 10, episodes: int = 500):
    all_rewards = []
    all_accuracies = []
    
    for run in range(runs):
        run_data = simulate_episode(episodes)
        all_rewards.append(run_data['rewards'])
        all_accuracies.append(run_data['accuracies'])
    
    return {
        "rewards": all_rewards,
        "accuracies": all_accuracies,
        "mean_reward": np.mean([np.mean(r) for r in all_rewards]),
        "std_reward": np.std([np.mean(r) for r in all_rewards]),
        # ... more statistics
    }
```

**Baseline Strategies**:
- **Fixed Easy**: Always selects easy questions
- **Fixed Medium**: Always selects medium questions
- **Fixed Hard**: Always selects hard questions
- **Random**: Randomly selects difficulty

**Statistical Tests**:
```python
from scipy import stats

def statistical_analysis(rl_data, baseline_data):
    # T-test
    t_stat, p_value = stats.ttest_ind(rl_data, baseline_data)
    
    # Effect size (Cohen's d)
    cohen_d = (np.mean(rl_data) - np.mean(baseline_data)) / \
              np.sqrt((np.var(rl_data) + np.var(baseline_data)) / 2)
    
    # Confidence interval
    ci = stats.t.interval(0.95, len(rl_data)-1, 
                         loc=np.mean(rl_data), 
                         scale=stats.sem(rl_data))
    
    return {
        "t_statistic": t_stat,
        "p_value": p_value,
        "cohen_d": cohen_d,
        "confidence_interval": ci
    }
```

#### 4.3.4 Output

**Console Output**:
- Summary statistics (mean, std, CI)
- Statistical test results
- Baseline comparisons
- Convergence analysis

**Plots** (if `--plot` flag):
- `learning_curves.png`: Multi-panel visualization
  - Reward learning curve
  - Cumulative reward
  - Accuracy learning curve
  - Reward distribution (early vs late)

**Report** (if `--report` flag):
- `analysis_report.txt`: Text summary
- `results.json`: Raw numerical data

### 4.4 UI-Integrated Simulation

#### 4.4.1 Simulate Mode

**Access**: In Streamlit app, select "Simulate" mode

**Features**:
- Uses same LLM-generated questions
- Automated learner with fixed probabilities
- Same RL learning as self-quiz
- Quick testing without manual interaction

**Usage**:
1. Generate questions (or use existing)
2. Select "Simulate" mode
3. Click "Start Quiz"
4. System auto-runs 10 questions
5. View analysis at end

#### 4.4.2 Statistical Analysis in UI

**Access**: After quiz completion, click "📊 Show Statistical Analysis & Visualizations"

**Features**:
- Learning curve plots (4-panel)
- Convergence analysis
- Baseline comparisons
- Multiple experimental runs (configurable)

**Usage**:
1. Complete quiz (self-quiz or simulate)
2. Click statistical analysis button
3. Scroll to "Multiple Experimental Runs"
4. Adjust sliders (runs: 5-50, episodes: 1-20)
5. Click "Run Multiple Experiments"
6. View aggregated results with confidence intervals

### 4.5 Test Scenarios

#### Scenario 1: Quick Learning Curve

**Goal**: Verify RL agents learn over time

**Steps**:
```bash
poetry run python experiments/simulator.py --episodes 500 --plot
```

**Expected**: 
- Reward increases over episodes
- Learning curve shows upward trend
- Convergence detected

#### Scenario 2: Baseline Comparison

**Goal**: Verify RL outperforms fixed strategies

**Steps**:
```bash
poetry run python experiments/analysis.py --runs 10 --baseline --report
```

**Expected**:
- RL mean reward > baseline mean reward
- Statistical significance (p < 0.05)
- Positive effect size (Cohen's d > 0.2)

#### Scenario 3: Convergence Analysis

**Goal**: Verify agents converge to stable policies

**Steps**:
```bash
poetry run python experiments/analysis.py --runs 20 --episodes 1000
```

**Expected**:
- Early phase variance > late phase variance
- Convergence detected (delta < threshold)
- Stable Q-values and bandit parameters

#### Scenario 4: Multiple Runs Validation

**Goal**: Verify results are reproducible

**Steps**:
```bash
poetry run python experiments/analysis.py --runs 50 --episodes 500
```

**Expected**:
- Low standard deviation across runs
- Narrow confidence intervals
- Consistent improvement patterns

### 4.6 Validation Metrics

**Learning Performance**:
- Mean reward per episode
- Cumulative reward
- Accuracy progression
- Convergence detection

**Statistical Validation**:
- Mean, median, standard deviation
- 95% confidence intervals
- T-tests vs baselines
- Effect sizes (Cohen's d)
- P-values and significance

**Baseline Comparisons**:
- Fixed Easy strategy
- Fixed Medium strategy
- Fixed Hard strategy
- Random strategy
- Improvement percentages

**Convergence Metrics**:
- Early vs mid vs late phase comparison
- Delta metrics (improvement rate)
- Variance reduction
- Policy stability

---

## Summary

This documentation provides:

✅ **Complete implementation details** with clear code organization  
✅ **Comprehensive RL approach documentation** (both methods)  
✅ **Step-by-step installation and setup instructions**  
✅ **Detailed test environment and simulation framework** documentation  

All code is organized, documented, and ready for use. The simulation frameworks enable rigorous evaluation and validation of the RL implementations.

