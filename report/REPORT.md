# Quizly: RL-Powered Adaptive Tutorial Agent

## Architecture

```mermaid
flowchart LR
    User((Learner or Simulator)) -->|answers| Env[QuizEnv]
    Env -->|state/reward| Orchestrator
    Orchestrator -->|context| Bandit[TS Difficulty Bandit]
    Orchestrator -->|state| Planner[Q-learning Planner]
    Bandit -->|difficulty| QuestionBank[(LLM-generated bank, lvl 1-3 → easy/med/hard)]
    QuestionBank -->|question| Orchestrator
    Planner -->|action| Orchestrator
    Orchestrator -->|hint/expl.| LLM[LLM Explainer (optional)]
    Orchestrator -->|next question| User
```

## RL Formulation

- **Bandit (Exploration Strategy)**: contextual Thompson Sampling over arms {easy, medium, hard}. Reward mapped from tutoring reward ∈ ℝ to [0,1].
  - Prior Beta(1,1) per arm; sample θ_a ~ Beta(α_a, β_a); add hand-crafted context bonus (accuracy, frustration).
  - Select via softmax over samples (temperature τ).
  - Update: α_a += r, β_a += 1 - r.
- **Planner (Value-Based)**: tabular Q-learning.
  - State s = (acc_bucket, streak_bucket, difficulty).
  - Actions a ∈ {ask_question, give_hint, show_explanation}.
  - Update: Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)].

## Reward Shaping (Env)

`reward = base(correct) + speed_bonus + difficulty_bonus + frustration_penalty`
- base = 1 if correct else -0.3
- speed_bonus decays after ~5s
- difficulty_bonus: {0, 0.1, 0.25}
- frustration_penalty: -0.3 * frustration (0-1 heuristic)

## Flow (Streamlit)

1. Generate bank via LLM (topic, level 1–3, count default 30). No fallback; `OPENAI_API_KEY` required.
2. Choose mode:
   - **Self-quiz**: 10-question run; bandit picks difficulty each turn; planner may select hint/explanation; rewards/points tracked; per-question history shown at end.
   - **Simulate**: uses same LLM bank but auto-answers with fixed correctness odds (easy 0.8 / med 0.55 / hard 0.35) to produce a quick trace.
3. Logging: `QuizEnv.history` stores id, correctness, response time, difficulty, reward, cumulative points per question for reporting.

## Experimental Plan

- **Headless simulator** (`experiments/simulator.py`): synthetic learners with difficulty-dependent accuracy; metrics: average reward, moving-average reward; ablations: (a) bandit+Q vs fixed difficulty, (b) planner vs always ask_question; optional plot `learning_curve.png`.
- **Streamlit simulate mode**: mirrors RL loop with LLM bank but auto-answers to produce run-level summaries.

## Design Choices

- Bandit controls difficulty to keep flow; Q-learning controls pedagogy to stabilize learning.
- Context bonus in TS to bias away from frustration spikes.
- Discrete buckets for simplicity and data efficiency.
- LLM-only question generation (no static bank); level 1–3 mapped to easy/med/hard; quiz length = 10.

## Ethical Considerations

- Avoid over-challenging: frustration-aware reward and cap on rapid difficulty increases.
- Transparency: show explanations; allow user reset.
- Data: no PII; local-only; guardrails on LLM prompts.

## Challenges Faced and Solutions

### Challenge 1: Difficulty Level Skipping
**Problem**: The bandit would sometimes jump directly from easy to hard (or vice versa), skipping medium difficulty. This created jarring transitions that didn't match pedagogical best practices.

**Solution**: Implemented strict level-skipping prevention in `_context_bonus()`:
- Added penalty of -2.0 for jumps > 1 level
- Additional -1.0 penalty for easy→hard or hard→easy transitions
- Post-processing step in `select_arm()` that heavily reduces probability of skipping levels
- Result: Smooth, gradual difficulty progression (easy → medium → hard)

### Challenge 2: Backwards Progression After Success
**Problem**: After correctly answering a medium question, the system would sometimes regress to easy difficulty, which is counterproductive for learning.

**Solution**: Implemented backwards progression prevention:
- Added priority check at the start of `_context_bonus()` that runs before other logic
- Strong penalty (-0.6) for medium→easy after success
- Only allows regression if frustration is high (>0.5) AND recent accuracy is low
- Result: System maintains or increases difficulty after successful answers

### Challenge 3: Staying Too Long on Easy Level
**Problem**: When users performed well on easy questions, the system would keep them on easy for too long, preventing progression.

**Solution**: Implemented tiered progression system:
- Easy level: Progress to medium after 1-2 correct questions (if recent accuracy > 0.8)
- Medium level: Progress to hard after 2-3 correct questions (if recent accuracy > 0.85 AND streak >= 2)
- Hard level: Can stay longer (3-4 questions) before considering change
- Result: Appropriate progression speed for each difficulty level

### Challenge 4: Question Repetition
**Problem**: The same questions would appear multiple times in a 10-question quiz, reducing learning effectiveness.

**Solution**: Added question repetition prevention in `sample_question()`:
- Tracks last 5 asked questions by ID
- Prioritizes unasked questions from the difficulty pool
- Falls back to avoiding only the immediate previous question if all have been asked
- Result: Better question diversity within quiz sessions

### Challenge 5: Wrong Answers Getting Positive Rewards
**Problem**: Due to speed bonuses and other factors, wrong answers could sometimes result in positive rewards, confusing the learning signal.

**Solution**: Modified `_compute_reward()` to ensure wrong answers are always negative:
- Base penalty of -0.5 for wrong answers
- Additional difficulty-scaled penalties (-0.1 for medium, -0.2 for hard)
- Removed all bonuses for incorrect answers
- Result: Clear negative signal for wrong answers, improving RL learning

### Challenge 6: Response Time Calculation
**Problem**: Response time was stuck at 3.0 seconds for all questions, indicating a timing bug.

**Solution**: Fixed response time tracking in `app.py`:
- Properly capture `question_start_time` when question is displayed
- Calculate elapsed time from display to submission
- Added fallback for missing timing data
- Result: Accurate response time measurements for reward calculation

### Challenge 7: LLM API Version Compatibility
**Problem**: Code used deprecated OpenAI API syntax (`openai.ChatCompletion`) that no longer works with openai>=1.0.0.

**Solution**: Updated to new API format:
- Changed from `openai.ChatCompletion.create()` to `OpenAI().chat.completions.create()`
- Updated client initialization pattern
- Added proper error handling for API failures
- Result: Compatible with current OpenAI Python SDK

### Challenge 8: Inconsistent Question IDs
**Problem**: LLM-generated questions had inconsistent ID formats (e.g., "Q6", "6", "q10"), making tracking difficult.

**Solution**: Enhanced LLM prompt and added normalization:
- Explicit prompt instructions for lowercase 'q' + sequential numbers
- Post-processing normalization in `generate()` to ensure format consistency
- Fallback logic to fix malformed IDs
- Result: Consistent ID format (q1, q2, q3, ...) across all questions

### Challenge 9: State Management in Streamlit
**Problem**: Session state variables would persist incorrectly between quiz sessions, causing UI bugs.

**Solution**: Implemented proper state initialization and cleanup:
- `ensure_session()` function initializes all required state variables
- Reset logic clears state when starting new quiz
- Proper state checks before accessing variables
- Result: Clean state transitions between quiz sessions

### Challenge 10: Error Handling Interfering with Logic
**Problem**: Excessive error handling with try-except blocks was interfering with core RL logic and changing behavior.

**Solution**: Implemented boundary-based error handling:
- Error handling only at I/O boundaries (file operations, API calls)
- Core RL logic (rewards, difficulty selection, Q-learning) unchanged
- Validation only for inputs, not internal calculations
- Result: Robust system without affecting learning algorithms

## Future Work

- Replace Q-table with PPO for richer states (time series, embeddings).
- Knowledge tracing + spaced repetition memory.
- Multi-agent: peer explainer with reward sharing, or reviewer agent for question quality.
- Safety filters for LLM generations.

