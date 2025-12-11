import os
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None  # type: ignore


@dataclass
class LLMQuestionGenerator:
    """Thin adapter for LLM-backed question generation.

    Requires an LLM API key (OPENAI_API_KEY).
    """

    model: str = "gpt-4o"
    api_key_env: str = "OPENAI_API_KEY"
    _client: Optional[Any] = None

    def _has_llm(self) -> bool:
        return OpenAI is not None and os.getenv(self.api_key_env)

    def _get_client(self):
        """Get or create OpenAI client. Handles API key errors gracefully."""
        if self._client is None:
            api_key = os.getenv(self.api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"Missing API key. Set {self.api_key_env} environment variable. "
                    "See .env.example for setup instructions."
                )
            try:
                self._client = OpenAI(api_key=api_key)
            except Exception as e:
                raise RuntimeError(f"Failed to create OpenAI client: {e}") from e
        return self._client

    def generate(self, topic: str, k: int = 30) -> List[Dict[str, Any]]:
        """Generate questions for a topic across all 3 difficulty levels (balanced distribution).
        
        For k questions, generates approximately k/3 questions at each level (1=easy, 2=medium, 3=hard).
        """
        if not self._has_llm():
            raise RuntimeError(
                f"Missing LLM client or API key. Set {self.api_key_env} and ensure openai is installed."
            )
        client = self._get_client()
        
        # Distribute questions evenly across levels
        per_level = k // 3
        remainder = k % 3
        counts = [per_level + (1 if i < remainder else 0) for i in range(3)]
        
        all_questions = []
        for level in [1, 2, 3]:
            count = counts[level - 1]
            if count == 0:
                continue
            diff_label = self._level_to_label(level)
            # Calculate starting ID based on what we've already generated
            start_id = len(all_questions) + 1
            prompt = (
                f"Generate exactly {count} multiple-choice questions.\n"
                f"Topic: {topic}\n"
                f"Difficulty level: {level} ({diff_label})\n\n"
                "Return a JSON list with exactly this many objects. Each object MUST have these fields:\n"
                "- id (string, REQUIRED): Must be in format 'q' followed by a number starting from {start_id}. "
                f"For example: 'q{start_id}', 'q{start_id+1}', 'q{start_id+2}', etc. "
                "Use lowercase 'q' and sequential numbers. DO NOT use uppercase Q, do not use just numbers, do not use variations.\n"
                "- topic (string)\n"
                "- difficulty_level (integer, must be {level})\n"
                "- difficulty_label (string, must be '{diff_label}')\n"
                "- question (string): The question text\n"
                "- options (array of exactly 4 strings): The answer choices\n"
                "- answer (string): Must exactly match one of the options\n"
                "- hint (string, REQUIRED): A subtle hint that guides toward the answer without giving it away. Should be 1-2 sentences, more subtle than the explanation.\n"
                "- explanation (string): Full explanation of the answer and why it's correct\n\n"
                f"IMPORTANT: All IDs must follow the format 'q{start_id}', 'q{start_id+1}', 'q{start_id+2}', etc. "
                "Use lowercase 'q' only. Keep questions genuinely {diff_label} difficulty. "
                "Keep answers concise; avoid trick questions. The hint should be helpful but not reveal the answer directly."
            )
            try:
                # API call with error handling
                try:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.7,
                        timeout=60.0,  # 60 second timeout
                    )
                except Exception as api_error:
                    error_msg = str(api_error).lower()
                    if "rate limit" in error_msg or "429" in error_msg:
                        raise RuntimeError(
                            f"Rate limit exceeded for level {level}. Please wait a moment and try again. "
                            f"Original error: {api_error}"
                        ) from api_error
                    elif "authentication" in error_msg or "401" in error_msg or "403" in error_msg:
                        raise RuntimeError(
                            f"Authentication failed for level {level}. Check your API key is valid. "
                            f"Original error: {api_error}"
                        ) from api_error
                    elif "timeout" in error_msg:
                        raise RuntimeError(
                            f"Request timed out for level {level}. Please try again. "
                            f"Original error: {api_error}"
                        ) from api_error
                    else:
                        raise RuntimeError(
                            f"API call failed for level {level}: {api_error}. "
                            "Check your internet connection and API key."
                        ) from api_error
                
                # Validate response structure
                if not response or not response.choices:
                    raise RuntimeError(f"Empty or invalid response from LLM for level {level}")
                
                content = response.choices[0].message.content
                if not content:
                    raise RuntimeError(f"Empty response content from LLM for level {level}")
                
                # Extract JSON from markdown code blocks if present
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0].strip()
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0].strip()
                
                # Parse JSON with error handling
                try:
                    data = json.loads(content)
                except json.JSONDecodeError as json_err:
                    raise RuntimeError(
                        f"Invalid JSON response from LLM for level {level}. "
                        f"JSON error: {json_err}. Response preview: {content[:200]}..."
                    ) from json_err
                
                if not isinstance(data, list):
                    raise RuntimeError(
                        f"Expected JSON array from LLM for level {level}, got {type(data).__name__}"
                    )
                
                # Process questions (safely handle missing fields)
                base_idx = len(all_questions)
                for idx, q in enumerate(data):
                    if not isinstance(q, dict):
                        continue  # Skip invalid entries
                    
                    # Ensure difficulty fields are correct and normalize IDs
                    q["difficulty"] = diff_label  # for compatibility with QuizEnv
                    if "difficulty_level" not in q:
                        q["difficulty_level"] = level
                    if "difficulty_label" not in q:
                        q["difficulty_label"] = diff_label
                    
                    # Normalize ID to consistent format: q{number}
                    if "id" in q:
                        # Extract number from ID if possible, otherwise use index
                        id_str = str(q["id"]).lower().replace("q", "").strip()
                        try:
                            id_num = int(id_str)
                        except ValueError:
                            id_num = base_idx + idx + 1
                        q["id"] = f"q{id_num}"
                    else:
                        q["id"] = f"q{base_idx + idx + 1}"
                
                all_questions.extend(data)
                
            except RuntimeError:
                raise  # Re-raise RuntimeErrors as-is
            except Exception as exc:
                raise RuntimeError(f"LLM generation failed for level {level}: {exc}") from exc
        
        return all_questions[:k]  # trim to exact count if needed

    @staticmethod
    def _level_to_label(level: int) -> str:
        return {1: "easy", 2: "medium", 3: "hard"}.get(level, "easy")

