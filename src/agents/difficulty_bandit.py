import math
import random
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Context:
    recent_accuracy: float  # 0-1 (last 3 questions)
    overall_accuracy: float  # 0-1 (all questions)
    avg_time: float  # seconds
    frustration: float  # 0-1 proxy
    last_difficulty: str  # Previous question difficulty
    last_correct: bool  # Whether last question was correct
    streak: int  # Current streak
    consecutive_same_level: int = 0  # Number of consecutive questions at current difficulty level


@dataclass
class ThompsonSamplingBandit:
    """Contextual Thompson Sampling over discrete difficulties."""

    arms: List[str] = field(default_factory=lambda: ["easy", "medium", "hard"])
    # Beta priors per arm
    alpha: Dict[str, float] = field(default_factory=lambda: {"easy": 1.0, "medium": 1.0, "hard": 1.0})
    beta: Dict[str, float] = field(default_factory=lambda: {"easy": 1.0, "medium": 1.0, "hard": 1.0})
    # temperature to soften selection; lower => greedier
    temperature: float = 0.3

    def _context_bonus(self, arm: str, ctx: Context) -> float:
        """Improved context bonus that considers recent performance and prevents large jumps."""
        bonus = 0.0
        
        # Use context values directly
        recent_acc = ctx.recent_accuracy
        frustration = ctx.frustration
        streak = ctx.streak
        last_difficulty = ctx.last_difficulty or "medium"
        last_correct = ctx.last_correct
        consecutive_same = ctx.consecutive_same_level or 0
        
        # 1. Prevent large difficulty jumps - STRICT gradual transitions
        difficulty_order = {"easy": 0, "medium": 1, "hard": 2}
        last_level = difficulty_order.get(last_difficulty.lower(), 1)
        current_level = difficulty_order.get(arm, 1)
        level_diff = current_level - last_level  # Signed difference (positive = harder)
        level_diff_abs = abs(level_diff)
        
        # STRONG penalty for jumping more than 1 level - makes it nearly impossible
        if level_diff_abs > 1:
            bonus -= 2.0  # Very strong penalty (effectively eliminates skipping levels)
            # Also add a check: if coming from easy, hard should be almost impossible
            if last_level == 0 and current_level == 2:  # easy -> hard
                bonus -= 1.0  # Additional massive penalty
            elif last_level == 2 and current_level == 0:  # hard -> easy  
                bonus -= 1.0  # Additional massive penalty
        
        # Prevent medium -> hard on first transition or when not excelling
        if level_diff == 1 and last_level == 1 and current_level == 2:  # medium -> hard
            # Only allow if recent accuracy is very high AND streak is strong
            if recent_acc < 0.85 or streak < 2:
                bonus -= 0.5  # Penalty to discourage premature medium->hard
        
        # 2. ALWAYS prevent backwards progression when succeeding (highest priority)
        # This must come BEFORE other logic to ensure it can't be overridden
        if last_correct and current_level < last_level:
            # Got previous question correct but trying to go easier
            if last_level == 2 and current_level == 1:  # Hard → Medium
                if frustration < 0.5 and recent_acc > 0.6:
                    bonus -= 0.5  # Strong penalty - don't go easier after hard success
            elif last_level == 2 and current_level == 0:  # Hard → Easy (should almost never happen)
                bonus -= 1.0  # Massive penalty
            elif last_level == 1 and current_level == 0:  # Medium → Easy (THE PROBLEM!)
                if recent_acc > 0.5 or consecutive_same == 0:  # If doing reasonably or just got first medium
                    bonus -= 0.6  # Strong penalty - prevent medium → easy after success
                elif frustration < 0.5:  # Even if struggling a bit, prevent if not frustrated
                    bonus -= 0.4
        
        # 2b. Consider last question outcome - if wrong, don't go harder
        if not last_correct:
            if current_level > last_level:
                bonus -= 0.3  # Penalty for going harder after wrong answer
            elif current_level < last_level:
                bonus += 0.2  # Bonus for going easier after wrong answer (only if wrong!)
        
        # 3. Use RECENT accuracy (last 3 questions) as primary signal
        if recent_acc < 0.4 or frustration > 0.6:
            # Really struggling - strongly favor easy
            if arm == "easy":
                bonus += 0.6
            elif arm == "hard":
                bonus -= 0.4
            elif arm == "medium":
                bonus += 0.1
        elif recent_acc < 0.5 or frustration > 0.5:
            # Struggling - favor easy/medium
            if arm == "easy":
                bonus += 0.4
            elif arm == "hard":
                bonus -= 0.3
            elif arm == "medium":
                bonus += 0.2
        # 3a. Tiered progression based on difficulty level and consecutive questions
        # EASY: Progress quickly (1-2 correct questions)
        elif last_level == 0 and last_correct:  # On easy and last was correct
            if consecutive_same >= 2:  # After 2 correct easy questions
                if arm == "medium":
                    bonus += 0.5  # Strong push to medium
                elif arm == "easy":
                    bonus -= 0.4  # Strong penalty to stay on easy
            elif consecutive_same >= 1 and recent_acc > 0.8:  # After 1 correct if doing very well
                if arm == "medium":
                    bonus += 0.3
                elif arm == "easy":
                    bonus -= 0.2
        
        # MEDIUM: Moderate progression (2-3 correct questions)
        elif last_level == 1 and last_correct:  # On medium and last was correct
            if consecutive_same >= 3 and recent_acc > 0.75:  # After 3 correct medium questions
                if arm == "hard":
                    bonus += 0.4  # Strong push to hard
                elif arm == "medium":
                    bonus -= 0.2  # Slight penalty to stay on medium
                elif arm == "easy":
                    bonus -= 0.5  # Strong penalty - don't go backwards
            elif consecutive_same >= 2 and recent_acc > 0.85 and streak >= 2:  # After 2 if excelling
                if arm == "hard":
                    bonus += 0.3
                elif arm == "easy":
                    bonus -= 0.5  # Strong penalty - don't go backwards
            # ALWAYS prevent going backwards from medium to easy (even after 1 correct)
            elif consecutive_same >= 1:
                if arm == "easy":
                    bonus -= 0.5  # Strong penalty - never go backwards from medium after success
                elif arm == "hard" and recent_acc > 0.75:
                    bonus += 0.2  # Allow going to hard if doing very well
            else:
                # Even if no consecutive same yet, prevent backwards if we just got medium correct
                if arm == "easy":
                    bonus -= 0.4  # Penalty to go backwards
        
        # HARD: Can stay longer if succeeding (3-4 correct questions before considering change)
        elif last_level == 2 and last_correct:  # On hard and last was correct
            if consecutive_same >= 4 and recent_acc < 0.7:  # After 4, if accuracy dropping
                if arm == "medium":
                    bonus += 0.2  # Consider going back to medium
                elif arm == "hard":
                    bonus -= 0.1
            # Otherwise, stay on hard if doing well
            elif recent_acc > 0.7 and frustration < 0.4:
                if arm == "medium" or arm == "easy":
                    bonus -= 0.3  # Penalty to go easier when succeeding on hard
        elif recent_acc > 0.8 and frustration < 0.2 and streak >= 2:
            # Excelling - can go harder
            if arm == "hard":
                bonus += 0.3 * (recent_acc - 0.8) * 5  # Scale by how much above 80%
            elif arm == "easy":
                bonus -= 0.2
            elif arm == "medium":
                bonus += 0.1
        elif recent_acc > 0.7 and frustration < 0.3:
            # Doing well - encourage progression but gradual
            if arm == "medium":
                bonus += 0.2  # Strongly favor medium as intermediate step
            elif arm == "hard" and last_level == 2:  # Only if already on hard (stay on hard)
                bonus += 0.1 * (recent_acc - 0.7) * 3
            elif arm == "hard" and last_level == 1:  # Coming from medium - require higher threshold
                # Only go medium → hard if recent accuracy is very high (>0.85) and streak is strong
                if recent_acc > 0.85 and streak >= 2:
                    bonus += 0.05  # Small bonus, only if excelling
                else:
                    bonus -= 0.1  # Penalty to favor staying on medium
            elif arm == "easy" and last_level == 0:  # Stay easy if already easy
                bonus += 0.1
        else:
            # Moderate performance - favor medium with gradual transitions
            if arm == "medium":
                bonus += 0.2
            elif arm == "easy" and last_level <= 1:
                bonus += 0.1
            elif arm == "hard" and last_level >= 1:
                bonus += 0.05
        
        # 4. Consider streak - long positive streaks allow harder, negative streaks require easier
        if streak >= 4:  # Increased threshold (was 3)
            if arm == "hard" and last_level == 2:  # Only stay on hard if already there
                bonus += 0.15
            elif arm == "hard" and last_level == 1:  # medium → hard needs very strong streak
                if recent_acc > 0.85:  # Also need high recent accuracy
                    bonus += 0.1
                else:
                    bonus -= 0.1  # Penalty if not excelling
        elif streak <= -2:
            if arm == "easy":
                bonus += 0.3
            elif arm == "hard":
                bonus -= 0.3
        
        return bonus

    def select_arm(self, ctx: Context) -> str:
        """Select arm with strict prevention of level skipping.
        
        Note: Core selection logic unchanged - only adds safety checks for Beta sampling.
        """
        difficulty_order = {"easy": 0, "medium": 1, "hard": 2}
        last_difficulty = (ctx.last_difficulty or "medium").lower()
        last_level = difficulty_order.get(last_difficulty, 1)
        
        samples = {}
        for arm in self.arms:
            # Safe Beta sampling (prevents errors but doesn't change logic)
            alpha = max(0.1, self.alpha.get(arm, 1.0))
            beta = max(0.1, self.beta.get(arm, 1.0))
            try:
                theta = random.betavariate(alpha, beta)
            except (ValueError, OverflowError):
                theta = 0.5  # Safe fallback if Beta fails
            
            bonus = self._context_bonus(arm, ctx)
            samples[arm] = theta + bonus
        
        # Additional safety: if any arm is skipping a level, heavily reduce its probability
        for arm in self.arms:
            current_level = difficulty_order.get(arm, 1)
            level_diff_abs = abs(current_level - last_level)
            level_diff = current_level - last_level
            
            if level_diff_abs > 1:
                samples[arm] = min(samples[arm], -1.0)
            elif level_diff == 1 and last_level == 1:  # medium -> hard
                medium_sample = samples.get("medium", 0.5)
                if ctx.recent_accuracy < 0.85 or ctx.streak < 2:
                    samples[arm] = min(samples[arm], medium_sample - 0.3)
        
        # softmax with temperature (with safety check for division)
        max_sample = max(samples.values())
        temperature = max(1e-3, self.temperature)  # Prevent division by zero
        try:
            exp_scores = {a: math.exp((v - max_sample) / temperature) for a, v in samples.items()}
            z = sum(exp_scores.values())
            if z > 0:
                probs = {a: s / z for a, s in exp_scores.items()}
                r = random.random()
                cum = 0.0
                for arm, p in probs.items():
                    cum += p
                    if r <= cum:
                        return arm
        except (OverflowError, ValueError):
            pass  # Fall through to default return
        
        return self.arms[-1] if self.arms else "medium"

    def update(self, arm: str, reward: float) -> None:
        """Update bandit parameters. Core logic unchanged - only validates inputs."""
        # Validate inputs but don't change update logic
        if arm not in self.arms:
            return  # Ignore invalid arms
        
        try:
            reward = float(reward)
            # Core update logic unchanged
            success = max(0.0, min(1.0, reward))
            self.alpha[arm] += success
            self.beta[arm] += 1 - success
        except (ValueError, TypeError):
            pass  # Skip update if reward is invalid

