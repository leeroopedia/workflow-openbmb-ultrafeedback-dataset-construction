"""Instruction sampling from diverse public datasets.

Loads and samples instructions from six public datasets to ensure broad coverage:
UltraChat, ShareGPT, Evol-Instruct, TruthfulQA, FalseQA, and FLAN.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import Dataset

logger = logging.getLogger(__name__)


def load_instructions(data_dir: str, subset: str) -> Dataset:
    """Load instruction data from a JSON file.

    Args:
        data_dir: Directory containing the instruction JSON files.
        subset: Name of the dataset subset (e.g., 'sharegpt', 'flan').

    Returns:
        A HuggingFace Dataset with instruction data.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
    """
    path = Path(data_dir) / f"{subset}.json"
    if not path.exists():
        raise FileNotFoundError(f"Instruction file not found: {path}")

    logger.info("Loading instructions from %s", path)

    with open(path, "r") as f:
        data = json.load(f)

    dataset = Dataset.from_pandas(pd.DataFrame(data))
    logger.info("Loaded %d instructions from subset '%s'", len(dataset), subset)
    return dataset


def load_all_instructions(data_dir: str, subsets: List[str]) -> Dict[str, Dataset]:
    """Load instructions from all specified subsets.

    Args:
        data_dir: Directory containing the instruction JSON files.
        subsets: List of subset names to load.

    Returns:
        Dictionary mapping subset name to its Dataset.
    """
    datasets = {}
    for subset in subsets:
        try:
            datasets[subset] = load_instructions(data_dir, subset)
        except FileNotFoundError:
            logger.warning("Skipping subset '%s': file not found", subset)
    return datasets
