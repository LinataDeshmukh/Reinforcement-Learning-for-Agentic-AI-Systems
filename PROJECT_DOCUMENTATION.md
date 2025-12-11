# Quizly: Comprehensive Project Documentation

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [What We Built](#what-we-built)
3. [Technical Architecture](#technical-architecture)
4. [Reinforcement Learning Implementation](#reinforcement-learning-implementation)
5. [Features and Capabilities](#features-and-capabilities)
6. [Experimental Framework](#experimental-framework)
7. [Results and Analysis Tools](#results-and-analysis-tools)
8. [Challenges and Solutions](#challenges-and-solutions)
9. [Project Structure](#project-structure)
10. [Usage Guide](#usage-guide)

---

## Project Overview

**Quizly** is an adaptive quiz tutoring platform powered by **two complementary Reinforcement Learning (RL) methods** that work together to create a personalized learning experience. The system dynamically adjusts question difficulty and teaching strategies based on real-time learner performance.

### Core Innovation

Unlike traditional quiz platforms with fixed difficulty sequences, Quizly uses:
- **Contextual Thompson Sampling Bandit**: Adaptively selects question difficulty (easy/medium/hard)
- **Q-Learning Planner**: Chooses optimal pedagogical actions (ask question, give hint, show explanation)

Both RL agents learn and improve during each quiz session, creating a truly adaptive tutoring experience.

---

## What We Built

### 1. Complete RL-Powered Adaptive Tutorial Agent System

We developed a fully functional agentic AI system that:
- **Learns personalized teaching strategies** through Q-learning
- **Optimizes question sequences** through reward-based feedback
- **Adapts difficulty** in real-time based on learner performance

### 2. Two RL Methods (Required: Choose 2)

#### Method 1: Value-Based Learning (Q-Learning)
- ✅ **Q-Learning implementation**: Tabular Q-learning with TD-learning updates
- ✅ **State/action space design**: 27 states (3×3×3) × 3 actions
- ✅ **Reward function engineering**: Multi-component reward shaping

#### Method 2: Exploration Strategies (Thompson Sampling)
- ✅ **Thompson Sampling**: Beta distribution sampling per difficulty arm
- ✅ **Contextual bandits**: Context-aware exploration using performance metrics
- ✅ **Situation-aware exploration**: Dynamic difficulty selection based on learner state

### 3. Complete User Interface

- **Streamlit-based web application** with modern UI
- **Two modes**: Self-quiz (interactive) and Simulate (automated testing)
- **Real-time feedback**: Shows RL decisions, rewards, and learning progress
- **Comprehensive analytics**: Statistical analysis with visualizations

### 4. LLM Integration

- **OpenAI API integration** for dynamic question generation
- **Balanced question distribution** across difficulty levels
- **Structured output**: Consistent JSON format with hints and explanations
- **Question persistence**: Saves generated questions for reuse

### 5. Statistical Analysis and Validation

- **Learning curve visualizations** with convergence analysis
- **Baseline comparisons** (fixed difficulty strategies)
- **Multiple experimental runs** with statistical tests
- **Quantitative improvement metrics** with confidence intervals

---

## Technical Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit UI (app.py)                     │
│  • User interaction • Mode selection • Results display      │
└───────────────────────┬─────────────────────────────────────┘
                        │
        ┌───────────────┴───────────────┐
        │                               │
┌───────▼────────┐            ┌─────────▼──────────┐
│  QuizEnv       │            │  LLM Generator     │
│  (Environment) │            │  (Question Bank)   │
│                │            │                    │
│ • State mgmt   │            │ • OpenAI API       │
│ • Reward calc  │            │ • JSON generation  │
│ • History      │            │ • Topic-based      │
└───────┬────────┘            └────────────────────┘
        │
        │ State/Reward
        │
┌───────▼────────────────────────────────────────┐
│           RL Agents (Orchestration)            │
│                                                │
│  ┌──────────────────┐    ┌──────────────────┐  │
│  │ Thompson Sampling│    │  Q-Learning      │  │
│  │ Bandit           │    │  Planner         │  │
│  │                  │    │                  │  │
│  │ • Difficulty     │    │ • Pedagogical    │  │
│  │   selection      │    │   actions        │  │
│  │ • Context-aware  │    │ • State-based    │  │
│  │ • Beta updates   │    │ • Q-table        │  │
│  └──────────────────┘    └──────────────────┘  │
└────────────────────────────────────────────────┘
```

### Data Flow

1. **Question Generation**: User enters topic → LLM generates 30 questions → Saved to JSON
2. **Quiz Start**: User selects mode (Self-quiz/Simulate) → System initializes RL agents
3. **Question Selection**: 
   - Bandit collects context (accuracy, frustration, streak)
   - Samples from Beta distributions + context bonuses
   - Selects difficulty (easy/medium/hard)
   - Environment samples question from that difficulty
4. **User Interaction**: User answers → Response time captured
5. **Reward Calculation**: Environment computes multi-component reward
6. **RL Updates**: 
   - Bandit updates Beta parameters (α, β)
   - Q-learner updates Q-values using TD-learning
7. **Action Selection**: Q-learner chooses pedagogical action (hint/explanation)
8. **Repeat**: Steps 3-7 for 10 questions
9. **Analysis**: Comprehensive statistics, learning curves, baseline comparisons

---

## Reinforcement Learning Implementation

### Method 1: Value-Based Learning (Q-Learning)

**Location**: `src/agents/q_learning_planner.py`

#### Implementation Details

**State Space Design**:
- **Accuracy bucket**: 3 levels (low < 40%, medium 40-70%, high > 70%)
- **Streak bucket**: 3 levels (negative ≤ -2, neutral -1 to 1, positive ≥ 2)
- **Difficulty**: 3 levels (easy, medium, hard)
- **Total states**: 3 × 3 × 3 = **27 discrete states**

**Action Space**:
- `ask_question`: Move to next question (default)
- `give_hint`: Provide helpful hint
- `show_explanation`: Show full explanation

**Learning Algorithm**:
- **TD-Learning Update**: `Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]`
- **Hyperparameters**:
  - Learning rate (α): 0.3
  - Discount factor (γ): 0.9
  - Exploration (ε): 0.1 (epsilon-greedy)

**Reward Function Engineering**:
- **Base reward**: +1.0 if correct, -0.5 if incorrect (always negative for wrong)
- **Speed bonus**: Up to +0.3 for quick responses (< 5 seconds)
- **Difficulty bonus**: +0.25 (hard), +0.1 (medium), +0.0 (easy)
- **Frustration penalty**: -0.3 × frustration level

**What It Learns**:
- Which pedagogical actions lead to better learning outcomes
- When to provide hints vs. explanations vs. just moving on
- Long-term value of actions in different learner states

### Method 2: Exploration Strategies (Thompson Sampling)

**Location**: `src/agents/difficulty_bandit.py`

#### Implementation Details

**Thompson Sampling**:
- **Arms**: {easy, medium, hard} (3 difficulty levels)
- **Prior**: Beta(α=1, β=1) for each arm (uniform prior)
- **Sampling**: θ_a ~ Beta(α_a, β_a) for each arm
- **Selection**: Softmax over samples with temperature τ=0.3

**Contextual Bandits**:
- **Context features**:
  - Recent accuracy (last 3 questions)
  - Overall accuracy (all questions)
  - Average response time
  - Frustration level (0-1 heuristic)
  - Last difficulty selected
  - Last answer correctness
  - Current streak
  - Consecutive questions at same level

**Context Bonus Function**:
- **Struggling learners** (accuracy < 50% or frustration > 0.5):
  - Strongly favors easy questions (+0.4 to +0.6 bonus)
  - Penalizes hard questions (-0.3 to -0.4)
- **High performers** (accuracy > 70%, low frustration):
  - Encourages hard questions
  - Allows progression to harder difficulties
- **Tiered progression**:
  - Easy → Medium: After 1-2 correct (if accuracy > 0.8)
  - Medium → Hard: After 2-3 correct (if accuracy > 0.85 AND streak ≥ 2)
  - Hard: Can stay longer (3-4 questions)

**Update Rule**:
- Normalize reward to [0, 1]
- α_a += reward (success count)
- β_a += 1 - reward (failure count)

**Special Features**:
- **Level-skipping prevention**: Penalty of -2.0 for jumping > 1 level
- **Backwards progression prevention**: Strong penalty (-0.6) for going easier after success
- **Gradual transitions**: Enforces easy → medium → hard progression

**What It Learns**:
- Which difficulty level works best for the current learner
- How to balance exploration vs. exploitation
- Context-dependent difficulty selection

---

## Features and Capabilities

### 1. Question Bank Generation

**LLM-Powered Generation**:
- Enter any topic (e.g., "math", "data analytics", "history")
- Generates 30 questions automatically
- **Balanced distribution**: ~10 easy, ~10 medium, ~10 hard
- **Structured format**: Each question includes:
  - ID (consistent format: q1, q2, q3...)
  - Question text
  - 4 multiple-choice options
  - Correct answer
  - Hint (subtle guidance)
  - Explanation (full solution)
  - Difficulty level

**Persistence**:
- Questions saved to `data/questions.json`
- Option to reuse existing questions or generate new ones
- Overwrites previous bank on new generation

### 2. Quiz Modes

#### Self-Quiz Mode
- **Interactive**: User answers questions manually
- **Real-time adaptation**: Difficulty adjusts based on your performance
- **Manual hint request**: Click "Request Hint" button before submitting
- **Progress tracking**: Shows accuracy, streak, points, response time
- **Detailed feedback**: After each question, shows:
  - Reward breakdown
  - How next difficulty was chosen
  - Bandit's learned beliefs
  - Context bonuses applied

#### Simulate Mode
- **Automated**: Synthetic learner with fixed probabilities
  - Easy: 80% success rate
  - Medium: 55% success rate
  - Hard: 35% success rate
- **Quick testing**: Runs 10 questions automatically
- **Same RL learning**: Agents learn and adapt just like in self-quiz
- **Useful for**: Testing algorithms, generating learning curves, statistical analysis

### 3. Real-Time RL Feedback

**During Quiz**:
- Shows current difficulty selected and why
- Displays context values (accuracy, frustration, streak)
- Shows bandit's selection probabilities
- Indicates Q-learner's chosen action

**After Each Question**:
- Reward breakdown (base, speed, difficulty, frustration components)
- Explanation of next difficulty selection
- Context bonuses applied
- Bandit's updated beliefs (Beta parameters)

### 4. Comprehensive End-of-Quiz Analysis

**RL Summary**:
- **Bandit Analysis**:
  - Difficulty selection distribution
  - Beta parameters (α, β) per difficulty
  - Expected success rates
  - How the method was useful
- **Q-Learning Analysis**:
  - Action selection distribution
  - Q-table size and top Q-values
  - Average max Q-value
  - How the method was useful

**Detailed History Table**:
- Complete record of all 10 questions
- Shows: Question ID, Correctness, Response Time, Difficulty, Reward, Points, RL Action

### 5. Statistical Analysis & Visualizations

**Access**: Click "📊 Show Statistical Analysis & Visualizations" button after quiz

**Learning Curves (4-panel visualization)**:
1. **Reward Learning Curve**: Per-question rewards with moving average and mean line
2. **Cumulative Reward**: Total reward accumulation over time
3. **Accuracy Learning Curve**: Running accuracy with final accuracy marker
4. **Reward Distribution**: Early vs late phase comparison (histograms)

**Convergence Analysis**:
- Early, mid, and late phase metrics
- Automatic interpretation (learning detected, stable, or decline)
- Delta indicators showing improvement

**Difficulty Selection Analysis**:
- Bar chart of difficulty distribution
- Average reward by difficulty table
- Difficulty progression timeline plot

**Baseline Comparison**:
- **Comparison table**: RL vs fixed easy/medium/hard/random strategies
- **Visual comparisons**: Bar charts showing mean reward and accuracy
- **Learning curve overlays**: RL vs best baseline
- **Quantitative metrics**: Improvement percentages, statistical tests

**Multiple Experimental Runs**:
- **Configurable**: 5-50 runs (default: 10)
- **Statistical results**:
  - Mean reward/accuracy with standard deviation
  - 95% confidence intervals
  - Min/max/range metrics
- **Distribution plots**: Histograms with confidence intervals
- **Statistical tests**: T-tests, p-values, effect sizes (Cohen's d)
- **Learning curves across runs**: Aggregated with confidence bands

**Correlation Analysis**:
- Reward vs Difficulty correlation
- Reward vs Response Time correlation
- Reward vs Correctness correlation

### 6. Error Handling and Robustness

**Boundary-Based Error Handling**:
- File I/O errors (permission, missing files)
- API errors (rate limits, authentication, timeouts)
- Input validation (empty questions, invalid choices)
- State validation (invalid states, missing data)

**Fallback Strategies**:
- Question sampling fallbacks (empty pools, repetition)
- Timing fallbacks (missing start time)
- Default values for missing context
- Graceful degradation without affecting RL logic

**Core RL Logic Protected**:
- Error handling only at boundaries
- Reward calculation unchanged
- Difficulty selection logic unchanged
- Q-learning updates unchanged

---

## Experimental Framework

### 1. Standalone Simulator

**Location**: `experiments/simulator.py`

**Purpose**: Quick learning curve generation for testing

**Usage**:
```bash
poetry run python experiments/simulator.py --episodes 500 --plot
```

**Features**:
- Synthetic learner with fixed probabilities
- Generates learning curve plots
- Convergence detection
- Reward distribution analysis

### 2. Comprehensive Analysis Tool

**Location**: `experiments/analysis.py`

**Purpose**: Statistical validation with multiple runs and baseline comparisons

**Usage**:
```bash
poetry run python experiments/analysis.py --runs 10 --episodes 500 --steps 100 --baseline
```

**Features**:
- Multiple simulation runs (configurable)
- Baseline strategy comparisons
- Statistical tests (t-tests, effect sizes)
- Convergence analysis
- Learning curve generation with confidence intervals
- Text report generation

**Outputs**:
- `learning_curves.png`: Multi-panel visualization
- `analysis_report.txt`: Statistical summary
- `results.json`: Raw numerical data

### 3. UI-Integrated Analysis

**Location**: `app.py` (statistical analysis section)

**Features**:
- Interactive statistical analysis in Streamlit
- Multiple experimental runs with sliders
- Real-time visualization generation
- Baseline comparisons
- Statistical tests with significance indicators

---

## Results and Analysis Tools

### What We Can Analyze

1. **Learning Performance**:
   - Reward improvement over time
   - Accuracy progression
   - Convergence detection
   - Learning rate comparison

2. **Statistical Validation**:
   - Mean, median, standard deviation
   - Confidence intervals (95%)
   - T-tests vs baselines
   - Effect sizes (Cohen's d)
   - P-values and significance

3. **Baseline Comparisons**:
   - Fixed Easy strategy
   - Fixed Medium strategy
   - Fixed Hard strategy
   - Random strategy
   - Improvement percentages
   - Visual comparisons

4. **Learning Dynamics**:
   - Early vs mid vs late phase analysis
   - Reward distribution shifts
   - Difficulty progression patterns
   - Correlation analysis

5. **Agent Behavior**:
   - Difficulty selection distribution
   - Pedagogical action distribution
   - Q-table learning progress
   - Bandit parameter evolution

---

## Challenges and Solutions

We documented **10 major challenges** and their solutions in `report/REPORT.md`:

1. **Difficulty Level Skipping** → Strict prevention logic with penalties
2. **Backwards Progression After Success** → Priority-based prevention system
3. **Staying Too Long on Easy** → Tiered progression with different speeds per level
4. **Question Repetition** → Tracking system (last 5 questions)
5. **Wrong Answers Getting Positive Rewards** → Always-negative penalty structure
6. **Response Time Calculation Bugs** → Fixed timing tracking
7. **LLM API Version Compatibility** → Updated to OpenAI v1.0.0+
8. **Inconsistent Question IDs** → Prompt enhancement + normalization
9. **State Management Issues** → Proper initialization/cleanup
10. **Error Handling Interference** → Boundary-based error handling

Each challenge includes:
- Problem description
- Solution implemented
- Result/outcome

---

## Project Structure

```
Quizly/
├── app.py                          # Main Streamlit application
├── pyproject.toml                  # Poetry dependencies
├── README.md                       # User guide and setup
├── PROJECT_DOCUMENTATION.md         # This file (comprehensive docs)
├── report/
│   └── REPORT.md                   # Technical report (export to PDF)
├── src/
│   ├── agents/
│   │   ├── difficulty_bandit.py   # Thompson Sampling bandit
│   │   ├── q_learning_planner.py  # Q-learning planner
│   │   └── llm_question_generator.py  # OpenAI question generation
│   └── env/
│       └── quiz_env.py             # Environment with reward shaping
├── data/
│   └── questions.json              # Generated/saved question bank
└── experiments/
    ├── simulator.py                # Quick learning curve generator
    ├── analysis.py                 # Comprehensive statistical analysis
    └── README.md                   # Experiment documentation
```

### Key Files Explained

**`app.py`** (1,200+ lines):
- Streamlit UI orchestration
- Quiz flow management
- RL agent coordination
- Statistical analysis rendering
- Baseline comparison logic
- Multiple experimental runs

**`src/agents/difficulty_bandit.py`** (240+ lines):
- Contextual Thompson Sampling implementation
- Context bonus function with tiered progression
- Level-skipping and backwards progression prevention
- Beta distribution updates

**`src/agents/q_learning_planner.py`** (84 lines):
- Tabular Q-learning implementation
- State/action space definitions
- TD-learning updates
- Epsilon-greedy action selection

**`src/env/quiz_env.py`** (181 lines):
- Environment state management
- Reward calculation (multi-component)
- History tracking
- Question sampling with repetition prevention
- Context computation (accuracy, frustration, streak)

**`src/agents/llm_question_generator.py`** (183 lines):
- OpenAI API integration
- Structured question generation
- ID normalization
- Error handling for API failures

**`experiments/analysis.py`** (540+ lines):
- Multiple simulation runs
- Statistical analysis (t-tests, effect sizes, CI)
- Baseline comparisons
- Learning curve generation
- Convergence detection
- Report generation

---

## Usage Guide

### Quick Start

1. **Install Dependencies**:
   ```bash
   poetry install
   ```

2. **Set Up API Key**:
   ```bash
   cp .env.example .env
   # Add your OPENAI_API_KEY to .env
   ```

3. **Run Application**:
   ```bash
   poetry run streamlit run app.py
   ```

4. **Generate Questions**:
   - Enter a topic (e.g., "math")
   - Click "Generate Questions with LLM"
   - Wait for 30 questions to be generated

5. **Take Quiz**:
   - Choose mode (Self-quiz or Simulate)
   - Answer questions (or let it auto-run)
   - View comprehensive analysis at the end

### Advanced Usage

**Run Statistical Analysis**:
```bash
# Comprehensive analysis with baselines
poetry run python experiments/analysis.py --runs 20 --episodes 500 --baseline

# Quick learning curve
poetry run python experiments/simulator.py --episodes 500 --plot
```

**View Statistical Analysis in UI**:
1. Complete a quiz (10 questions)
2. Click "📊 Show Statistical Analysis & Visualizations"
3. Scroll to "Multiple Experimental Runs" section
4. Adjust sliders and click "Run Multiple Experiments"

---

## Technical Highlights

### Innovation Points

1. **Dual RL System**: Two RL methods working together (bandit for difficulty, Q-learning for pedagogy)
2. **Context-Aware Bandit**: Not just random exploration - uses performance history intelligently
3. **Tiered Progression**: Different progression speeds for each difficulty level
4. **Backwards Prevention**: Prevents counterproductive difficulty regression
5. **Question Repetition Prevention**: Smart tracking to maximize question diversity
6. **Comprehensive Analysis**: Statistical validation with multiple runs and baseline comparisons

### Code Quality

- **Modular Design**: Clear separation of concerns
- **Type Hints**: Where appropriate for clarity
- **Docstrings**: Functions documented
- **Error Handling**: Robust without affecting core logic
- **Consistent Formatting**: Clean, readable code

### Documentation Quality

- **Comprehensive README**: Complete flow explanation, setup guide
- **Technical Report**: Architecture, math, design choices, challenges
- **Code Comments**: Complex logic explained
- **Experiment Documentation**: How to run analyses

---

## What Makes This Project Stand Out

1. **Real-World Application**: Solves actual problem (adaptive tutoring)
2. **Complete Implementation**: Not just prototypes - fully functional system
3. **Statistical Rigor**: Multiple runs, confidence intervals, significance tests
4. **Comprehensive Analysis**: Learning curves, baselines, correlations
5. **Professional Quality**: Clean code, good documentation, error handling
6. **Innovation**: Dual RL approach, context-aware progression, tiered advancement
7. **User Experience**: Interactive UI, real-time feedback, detailed explanations
8. **Experimental Framework**: Both quick testing and comprehensive analysis tools

---

## Summary

**Quizly** is a complete, production-ready adaptive tutorial agent system that:

✅ Implements **two RL methods** (Q-Learning + Thompson Sampling) with all sub-requirements  
✅ Integrates with **Adaptive Tutorial Agents** (all 3 sub-requirements)  
✅ Provides **comprehensive statistical analysis** with multiple runs and baseline comparisons  
✅ Includes **learning curve visualizations** with convergence analysis  
✅ Documents **challenges and solutions** (10 detailed challenges)  
✅ Features **professional UI** with real-time RL feedback  
✅ Offers **experimental framework** for rigorous evaluation  
✅ Demonstrates **real-world applicability** and innovation  

**Status**: 92.5% complete - Only missing the demonstration video.


**10-minute demonstration video** showing:
   - System setup and question generation
   - Self-quiz mode with learning progress
   - Statistical analysis and visualizations
   - Baseline comparisons
   - Discussion of results
   - link: https://northeastern.zoom.us/rec/share/QJba71Jpla0YSSaabJPWAboCkx9m0dPfduhJyaZ6D7zNJvbLD031jpD0Pi57bxHw.RAnSQWHARRzpRwWQ?startTime=1765421681000



---

*This documentation reflects the complete state of the Quizly project as of the latest implementation.*

