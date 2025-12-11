# Quizly: RL-Powered Adaptive Quiz Tutor

Quizly is an intelligent quiz platform that uses **Reinforcement Learning** to personalize the learning experience. The system adapts question difficulty and teaching strategies in real-time based on your performance, ensuring an optimal learning curve.

## 🎯 Overview

Quizly employs **two complementary RL methods** to create an adaptive tutoring system:

1. **Exploration Strategy (Thompson Sampling Contextual Bandit)** — Dynamically selects question difficulty (easy/medium/hard) based on your recent performance
2. **Value-Based Learning (Q-Learning)** — Chooses optimal pedagogical actions (ask question, give hint, show explanation) to maximize learning outcomes

## 🔄 How It Works: Complete Flow

### Step 1: Question Bank Generation
- Enter a topic (e.g., "math", "data analytics")
- The system uses LLM (OpenAI) to generate 30 questions automatically
- Questions are balanced across 3 difficulty levels: ~10 easy, ~10 medium, ~10 hard
- Generated questions are saved to `data/questions.json` for reuse

### Step 2: Quiz Mode Selection
Choose between two modes:
- **Self-quiz**: Interactive mode where you answer questions yourself
- **Simulate**: Automated mode that tests the RL algorithms with a synthetic learner

### Step 3: Adaptive Question Selection (Thompson Sampling Bandit)

**Method 1: Exploration Strategy (Contextual Thompson Sampling)**

For each question, the system:

1. **Collects Context**:
   - Recent accuracy (rolling average of correct answers)
   - Average response time
   - Frustration level (heuristic based on wrong answers and slow responses)

2. **Selects Difficulty**:
   - Samples from Beta distributions for each difficulty arm (easy/medium/hard)
   - Adds **context bonuses** that bias selection:
     - **Low performance** (accuracy < 50% or high frustration): Strongly favors **easy** questions
     - **High performance** (accuracy > 70%, low frustration): Encourages **hard** questions
     - **Moderate performance**: Prefers **medium** with balanced exploration
   - Uses softmax with temperature for final selection

3. **Updates Learning**:
   - After you answer, updates Beta parameters (α, β) based on reward
   - Positive reward → increases α (success count)
   - Negative reward → increases β (failure count)
   - Over time, learns which difficulty works best for you

**Why This Matters**: Instead of a fixed difficulty sequence, the system explores and learns what challenge level keeps you in the optimal "flow zone" — not too easy (boring) or too hard (frustrating).

### Step 4: Pedagogical Action Selection (Q-Learning)

**Method 2: Value-Based Learning (Tabular Q-Learning)**

After you submit an answer:

1. **State Representation**:
   - Accuracy bucket (low < 40%, medium 40-70%, high > 70%)
   - Streak bucket (negative ≤ -2, neutral -1 to 1, positive ≥ 2)
   - Current question difficulty (easy/medium/hard)

2. **Action Selection**:
   - Three possible actions:
     - `ask_question`: Move to next question (default)
     - `give_hint`: Provide helpful hint
     - `show_explanation`: Show full explanation
   - Uses ε-greedy policy: mostly picks best Q-value, occasionally explores

3. **Q-Value Update**:
   - Uses TD-learning: `Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]`
   - Learns long-term value: which actions lead to better learning outcomes
   - Updates after each interaction

**Why This Matters**: The system learns when you benefit from hints vs. explanations vs. just moving on, optimizing the teaching strategy for your learning style.

### Step 5: Reward Calculation

The environment computes a reward based on:
- **Base reward**: +1.0 if correct, -0.3 if incorrect
- **Speed bonus**: Up to +0.3 for quick responses (< 5 seconds)
- **Difficulty bonus**: +0.25 for hard, +0.1 for medium, +0 for easy
- **Frustration penalty**: -0.3 × frustration level (prevents overwhelming the learner)

This reward signal drives both RL algorithms:
- **Bandit** uses normalized reward (0-1) to update Beta parameters
- **Q-learning** uses full reward to learn action values

### Step 6: Feedback Loop

The complete cycle:

```
Question Display (Bandit-selected difficulty)
    ↓
User Answers
    ↓
Reward Calculated
    ↓
Bandit Updates (difficulty learning)
    ↓
Q-Learning Updates (pedagogical strategy learning)
    ↓
Next Question Selected (Bandit + Context)
    ↓
Q-Learning Chooses Action (hint/explanation)
    ↓
(Repeat)
```

After 10 questions, you get a comprehensive analysis showing:
- How the bandit distributed difficulty selections
- How Q-learning distributed pedagogical actions
- Performance metrics and learning insights

## 🎓 RL Methods Explained

### Method 1: Exploration Strategy (Thompson Sampling)

**What it does**: Balances exploration vs. exploitation for difficulty selection

**Mathematical Foundation**:
- Each difficulty arm has Beta(α, β) prior
- Samples θ ~ Beta(α, β) for each arm
- Adds context bonus based on performance
- Selects arm with highest sample (with softmax smoothing)

**Key Feature**: Context-aware exploration
- Not just random exploration
- Uses your performance history to intelligently bias toward appropriate difficulty

### Method 2: Value-Based Learning (Q-Learning)

**What it does**: Learns optimal pedagogical actions through value estimation

**Mathematical Foundation**:
- Q-table: `Q(s, a)` estimates expected long-term reward
- Bellman update: `Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]`
- State space: 3×3×3 = 27 possible states
- Action space: 3 actions

**Key Feature**: Long-term optimization
- Doesn't just maximize immediate reward
- Learns sequences of actions that lead to best learning outcomes

## 📊 Why Two RL Methods?

- **Bandit (Difficulty)**: Short-term, contextual adaptation — "What difficulty should I give right now?"
- **Q-Learning (Pedagogy)**: Long-term strategy learning — "What teaching approach works best over time?"

Together, they create a comprehensive adaptive system that personalizes both **what** you learn (difficulty) and **how** you learn (teaching method).

---

## 🚀 Quickstart

### Prerequisites
- Python 3.10-3.12
- Poetry (package manager)
- OpenAI API key

### Installation

1. **Install dependencies:**
   ```bash
   poetry install
   ```

2. **Set up API key:**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env and add your OpenAI API key
   OPENAI_API_KEY=sk-your-actual-key-here
   ```
   
   Or set as environment variable:
   ```bash
   export OPENAI_API_KEY=sk-your-actual-key-here
   ```

3. **Run the app:**
   ```bash
   poetry run streamlit run app.py
   ```

4. **Start using:**
   - The app opens in your browser at `http://localhost:8501`
   - Generate a question bank or use existing saved questions
   - Select Self-quiz or Simulate mode
   - Experience adaptive learning in action!

---

## Project Structure

- `app.py` — Streamlit UI + agentic orchestration loop.
- `src/agents/difficulty_bandit.py` — Thompson Sampling contextual bandit for difficulty selection.
- `src/agents/q_learning_planner.py` — tabular Q-learning controller for pedagogical actions.
- `src/agents/llm_question_generator.py` — LLM-powered question generation (OpenAI API).
- `src/env/quiz_env.py` — online environment wrapper for user interaction and reward shaping.
- `experiments/simulator.py` — offline simulator for quick RL learning curves.
- `report/REPORT.md` — technical write-up (export to PDF for submission).
- `.env.example` — template for environment variables (copy to `.env` and add your API key).

---

## 🏗️ Project Structure

```
Quizly/
├── app.py                          # Main Streamlit application
├── src/
│   ├── agents/
│   │   ├── difficulty_bandit.py   # Thompson Sampling bandit implementation
│   │   ├── q_learning_planner.py  # Q-learning planner implementation
│   │   └── llm_question_generator.py  # LLM-powered question generation
│   └── env/
│       └── quiz_env.py            # Environment with reward shaping
├── data/
│   └── questions.json             # Generated/saved question bank
├── experiments/
│   └── simulator.py               # Offline simulator for learning curves
├── report/
│   └── REPORT.md                  # Technical documentation
└── .env                           # API keys (not in git)
```

---

## 🧪 Experiments

### Simulator Mode

Test the RL algorithms with a synthetic learner:

1. Generate questions (or use existing bank)
2. Select **"Simulate"** mode
3. Click "Run Simulation (Auto-play)"
4. Watch the system adapt over 10 questions
5. View detailed RL analysis at the end

The simulator uses fixed correctness probabilities:
- Easy: 80% success rate
- Medium: 55% success rate  
- Hard: 35% success rate

This demonstrates how the bandit learns to favor easier questions when performance drops.

### Standalone Simulator

For longer runs and learning curves:

```bash
poetry run python experiments/simulator.py --episodes 500 --plot
```

Outputs:
- Console metrics (average reward, convergence)
- `experiments/figures/learning_curve.png` (learning curve visualization)

---

## Technical Report

See `report/REPORT.md` for:
- Architecture diagram (Mermaid).
- Mathematical formulation for Thompson Sampling and Q-learning.
- Design choices and reward shaping.
- Experimental plan and result interpretation template.
- Ethical considerations.

Export `report/REPORT.md` to PDF (e.g., `pandoc report/REPORT.md -o report/REPORT.pdf`) to satisfy submission format.

---

## 📈 Key Features

- ✅ **Adaptive Difficulty**: Automatically adjusts question difficulty based on your performance
- ✅ **Smart Pedagogy**: Learns when to provide hints vs. explanations
- ✅ **Real-time Learning**: Both RL algorithms update after every question
- ✅ **Comprehensive Analysis**: Detailed breakdown of RL performance after quiz
- ✅ **LLM Integration**: Automatic question generation with balanced difficulty levels
- ✅ **Persistent Storage**: Questions saved to JSON for reuse across sessions

## 🔬 Technical Details

### State/Action Spaces

**Bandit Context**:
- Recent accuracy (0-1)
- Average response time (seconds)
- Frustration proxy (0-1)

**Q-Learning State**:
- Accuracy bucket: {low, medium, high}
- Streak bucket: {negative, neutral, positive}
- Current difficulty: {easy, medium, hard}
- Total: 3×3×3 = 27 possible states

**Q-Learning Actions**:
- `ask_question`: Proceed to next question
- `give_hint`: Provide helpful hint
- `show_explanation`: Show full explanation

### Hyperparameters

**Bandit**:
- Temperature: 0.3 (lower = more greedy)
- Initial Beta: α=1.0, β=1.0 (uniform prior)

**Q-Learning**:
- Learning rate (α): 0.3
- Discount factor (γ): 0.9
- Exploration (ε): 0.1 (10% random exploration)

## 📚 Documentation

See `report/REPORT.md` for:
- System architecture diagram
- Mathematical formulations
- Design choices and rationale
- Experimental methodology
- Ethical considerations

## 🛣️ Roadmap / Future Work

- [ ] Replace tabular Q-learning with Deep Q-Network (DQN) for richer state representations
- [ ] Add spaced repetition memory for long-term retention
- [ ] Knowledge tracing to model concept mastery
- [ ] Multi-agent extensions (peer explainer agents, collaborative learning)
- [ ] Advanced reward shaping with concept-level tracking
- [ ] Export learning analytics and progress reports

## 📄 License
MIT License

Copyright (c) 2025 Linata Rajendra Deshmukh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

This project is developed as an educational demonstration of RL-powered adaptive tutoring systems.


