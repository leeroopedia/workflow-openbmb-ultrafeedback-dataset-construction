"""Model sampling for completion generation.

Randomly assigns models from a diverse pool of 17 LLMs to each instruction.
The pool spans commercial, LLaMA-family, and non-LLaMA architectures to
prevent reward model overfitting to particular text styles.
"""

import logging
import random
from typing import List

from datasets import Dataset

logger = logging.getLogger(__name__)

MODEL_POOL: List[str] = [
    "gpt-4",
    "gpt-3.5-turbo",
    "bard",
    "ultralm-65b",
    "wizardlm-30b",
    "vicuna-33b",
    "llama-2-70b-chat",
    "ultralm-13b",
    "wizardlm-13b",
    "llama-2-13b-chat",
    "wizardlm-7b",
    "alpaca-7b",
    "llama-2-7b-chat",
    "falcon-40b-instruct",
    "starchat",
    "mpt-30b-chat",
    "pythia-12b",
]


def sample_models(
    dataset: Dataset,
    model_pool: List[str] = None,
    num_models: int = 4,
) -> Dataset:
    """Assign randomly sampled models to each instruction.

    For each instruction, samples `num_models` models without replacement
    from the model pool and initializes an empty completions list.

    Args:
        dataset: HuggingFace Dataset with instruction data.
        model_pool: List of model names. Defaults to MODEL_POOL.
        num_models: Number of models to sample per instruction.

    Returns:
        Dataset with added 'models' and 'completions' columns.
    """
    if model_pool is None:
        model_pool = MODEL_POOL

    if num_models > len(model_pool):
        raise ValueError(
            f"num_models ({num_models}) exceeds pool size ({len(model_pool)})"
        )

    logger.info(
        "Sampling %d models per instruction from pool of %d",
        num_models,
        len(model_pool),
    )

    def _assign_models(example):
        return {
            "models": random.sample(model_pool, num_models),
            "completions": [],
        }

    dataset = dataset.map(_assign_models, desc="Sampling models")
    return dataset
