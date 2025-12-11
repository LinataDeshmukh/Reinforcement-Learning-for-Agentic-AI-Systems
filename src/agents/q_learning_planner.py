import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Tuple


Action = str
State = Tuple[int, int, str]  # (accuracy_bucket, streak_bucket, difficulty)


def bucket_accuracy(acc: float) -> int:
    if acc < 0.4:
        return 0
    if acc < 0.7:
        return 1
    return 2


def bucket_streak(streak: int) -> int:
    if streak <= -2:
        return 0
    if streak <= 1:
        return 1
    return 2


@dataclass
class QLearningPlanner:
    actions: Tuple[Action, ...] = ("ask_question", "give_hint", "show_explanation")
    alpha: float = 0.3
    gamma: float = 0.9
    epsilon: float = 0.1  # for epsilon-greedy tie-breaking

    def __post_init__(self) -> None:
        self.q: Dict[State, Dict[Action, float]] = defaultdict(lambda: {a: 0.0 for a in self.actions})

    def select_action(self, state: State) -> Action:
        """Select action. Core logic unchanged - only validates state structure."""
        # Validate state structure but don't change selection logic
        if not isinstance(state, tuple) or len(state) != 3:
            return random.choice(self.actions)  # Safe fallback for invalid state
        
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        
        q_values = self.q[state]
        if not q_values:
            return random.choice(self.actions)  # Safe fallback for empty Q-values
        
        max_q = max(q_values.values())
        best = [a for a, v in q_values.items() if v == max_q]
        return random.choice(best) if best else random.choice(self.actions)

    def update(self, state: State, action: Action, reward: float, next_state: State) -> None:
        """Update Q-value. Core TD-learning logic unchanged - only validates inputs."""
        # Validate inputs but don't change update logic
        if not isinstance(state, tuple) or len(state) != 3:
            return  # Skip invalid state
        if not isinstance(next_state, tuple) or len(next_state) != 3:
            return  # Skip invalid next_state
        if action not in self.actions:
            return  # Skip invalid action
        
        try:
            reward = float(reward)
        except (ValueError, TypeError):
            return  # Skip update if reward is invalid
        
        # Core TD-learning logic unchanged
        q_values = self.q[state]
        next_q_values = self.q[next_state]
        if not next_q_values:
            next_q_values = {a: 0.0 for a in self.actions}
            self.q[next_state] = next_q_values
        
        next_max = max(next_q_values.values())
        td_target = reward + self.gamma * next_max
        
        if action not in q_values:
            q_values[action] = 0.0
        
        q_values[action] += self.alpha * (td_target - q_values[action])

