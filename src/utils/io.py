"""I/O utilities for dataset loading and saving."""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset

logger = logging.getLogger(__name__)


def load_json_dataset(path: str) -> Dataset:
    """Load a JSON file as a HuggingFace Dataset.

    Args:
        path: Path to the JSON file.

    Returns:
        HuggingFace Dataset object.
    """
    logger.info("Loading dataset from %s", path)
    with open(path, "r") as f:
        data = json.load(f)
    return Dataset.from_pandas(pd.DataFrame(data))


def save_dataset(dataset: Any, output_path: str, indent: int = 4) -> None:
    """Save a dataset to a JSON file.

    Handles both HuggingFace Dataset objects and lists of dicts.

    Args:
        dataset: Dataset to save (HuggingFace Dataset or list of dicts).
        output_path: Path to write the JSON file.
        indent: JSON indentation level.
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if isinstance(dataset, Dataset):
        records = [{k: v for k, v in item.items()} for item in dataset]
    elif isinstance(dataset, list):
        records = dataset
    else:
        raise TypeError(f"Unsupported dataset type: {type(dataset)}")

    with open(output_path, "w") as f:
        json.dump(records, f, indent=indent)

    logger.info("Saved %d examples to %s", len(records), output_path)
