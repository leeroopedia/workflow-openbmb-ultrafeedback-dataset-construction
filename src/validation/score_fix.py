"""Score validation and correction for overall_score=10 anomalies.

The original UltraFeedback dataset contained 2,628 completions erroneously
assigned an overall_score of 10. This module corrects those scores by
cross-referencing fine-grained aspect ratings:

- Fine-grained average <= 2: flip score to 1 (clearly low quality)
- Fine-grained average > 4: keep as 10 (genuinely high quality)
- Fine-grained average 2-4: re-annotate via GPT-4 using original critique
"""

import logging
import time
from typing import Any, Dict, Optional

import openai

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence expert. "
    "The expert gives helpful, specific, and concise answers to the user's questions."
)

FEEDBACK_PROMPT = """Given my answer to an instruction, your role is to provide specific and constructive feedback for me. You should find the best way for me to learn from your feedback and improve my performance.

You should consider multiple aspects of my answer, including helpfulness, truthfulness, honesty, and to what extent the answer follows instructions.
---

### Instruction
{instruction}

### Answer
{completion}
---

Please act as a teacher and provide specific and constructive feedback. Besides describing the weaknesses of the answer, you should also provide specific suggestions to guide me toward understanding how to improve. Please note, however, that your suggestions should help me better complete the instructions, but you should not introduce new requirements that are not mentioned in the instructions. Your feedback should focus on enhancing my ability to think critically and respond accurately. However, never explicitly provide the reference answer, nor do polite phrases be required. Only respond with concise feedback in chat style. Finally, score the overall quality of the answer from 1 to 10, where 1 is the worst and 10 is the best.

*Format*
### Feedback
[Your feedback]
Overall Score: [1-10]

---

### Feedback
{critique}
Overall Score: \
"""


def _call_gpt4_score(
    sys_prompt: str,
    user_prompt: str,
    model: str = "gpt-4-0613",
    max_retries: int = 10,
) -> str:
    """Call GPT-4 to produce a single score digit."""
    for attempt in range(max_retries):
        try:
            response = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=1,
                top_p=0.6,
                presence_penalty=0,
                frequency_penalty=0,
            )
            return response["choices"][0]["message"]["content"].strip()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            logger.warning("GPT-4 score call attempt %d failed: %s", attempt + 1, e)
            time.sleep(1)

    raise RuntimeError(f"GPT-4 API failed after {max_retries} retries")


def calculate_average_rating(annotations: Dict[str, Any]) -> Optional[float]:
    """Calculate the average numeric rating across all annotation aspects.

    Args:
        annotations: Dictionary mapping aspect names to annotation dicts,
            each containing a 'Rating' field.

    Returns:
        Average rating as float, or None if no valid ratings found.
    """
    ratings = []
    for aspect_data in annotations.values():
        if isinstance(aspect_data, dict) and "Rating" in aspect_data:
            if aspect_data["Rating"] != "N/A":
                try:
                    ratings.append(int(aspect_data["Rating"]))
                except (ValueError, TypeError):
                    continue
        elif isinstance(aspect_data, list):
            for item in aspect_data:
                if isinstance(item, dict) and "Rating" in item and item["Rating"] != "N/A":
                    try:
                        ratings.append(int(item["Rating"]))
                    except (ValueError, TypeError):
                        continue

    return sum(ratings) / len(ratings) if ratings else None


def check_score(fine_grained_score: float, flip_threshold: float = 2, reannotate_threshold: float = 4) -> int:
    """Determine the correction action for a score=10 completion.

    Args:
        fine_grained_score: Average of fine-grained aspect ratings.
        flip_threshold: Scores at or below this are flipped to 1.
        reannotate_threshold: Scores above flip but at or below this are re-annotated.

    Returns:
        Action code: 0 = keep as 10, 1 = re-annotate, 2 = flip to 1.
    """
    if fine_grained_score <= flip_threshold:
        return 2  # flip to 1
    elif fine_grained_score <= reannotate_threshold:
        return 1  # re-annotate
    else:
        return 0  # keep as 10


def fix_overall_scores(
    example: Dict[str, Any],
    counts: Dict[int, int],
    model: str = "gpt-4-0613",
    flip_threshold: float = 2,
    reannotate_threshold: float = 4,
) -> Dict[str, Any]:
    """Process and correct overall_score=10 anomalies in an example.

    For each completion with overall_score=10, validates against fine-grained
    ratings and either keeps, flips to 1, or re-annotates the score.

    Args:
        example: Dataset example with 'instruction' and 'completions'.
        counts: Mutable dict tracking action counts {0: kept, 1: reannotated, 2: flipped}.
        model: GPT-4 model for re-annotation.
        flip_threshold: Fine-grained score threshold for flipping.
        reannotate_threshold: Fine-grained score threshold for re-annotation.

    Returns:
        Updated example with corrected overall_score values.
    """
    for completion in example["completions"]:
        avg_rating = calculate_average_rating(completion.get("annotations", {}))
        completion["fine-grained_score"] = avg_rating

        if completion.get("overall_score") == 10 and avg_rating is not None:
            action = check_score(avg_rating, flip_threshold, reannotate_threshold)
            counts[action] = counts.get(action, 0) + 1

            if action == 2:
                completion["overall_score"] = 1
                logger.debug("Flipped score 10 -> 1 (fine-grained avg: %.1f)", avg_rating)

            elif action == 1:
                # Re-annotate using the original critique as context
                custom_system_prompt = completion.get("custom_system_prompt", "")
                if completion.get("principle") == "verbalized_calibration":
                    custom_system_prompt = custom_system_prompt.split("For instance, ")[0].strip()

                instruction_with_note = "\n".join([
                    example["instruction"],
                    "Note: " + custom_system_prompt,
                ])

                try:
                    response = _call_gpt4_score(
                        sys_prompt=SYSTEM_PROMPT,
                        user_prompt=FEEDBACK_PROMPT.format(
                            instruction=instruction_with_note,
                            completion=completion["response"],
                            critique=completion.get("critique", ""),
                        ),
                        model=model,
                    )

                    if "/" in response:
                        response = response.split("/")[0].strip()
                    score = float(response.strip())
                    completion["overall_score"] = score
                    logger.debug("Re-annotated score: %s (was 10)", score)
                except Exception as e:
                    logger.error("Re-annotation failed: %s", e)

    return example
