#!/usr/bin/env python3
"""
Fix overall_score=10 anomalies in the UltraFeedback dataset.

Loads the published dataset from HuggingFace, identifies completions
with score=10, validates them against fine-grained ratings, and
applies corrections (keep/re-annotate/flip).

Usage:
    python scripts/fix_scores.py
    python scripts/fix_scores.py --config config/pipeline_config.yaml
    python scripts/fix_scores.py --output-dir ./corrected_data
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openai
from datasets import load_dataset

from src.utils.config import load_config
from src.validation.score_fix import fix_overall_scores

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/pipeline_config.yaml",
        help="Path to pipeline configuration file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="UltraFeedback",
        help="Directory to save corrected dataset",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    val_config = config.get("score_validation", {})

    openai.api_key = config.get("openai", {}).get(
        "api_key", os.environ.get("OPENAI_API_KEY", "")
    )

    logger.info("Loading UltraFeedback dataset from HuggingFace Hub...")
    dataset = load_dataset("openbmb/UltraFeedback")["train"]
    logger.info("Loaded %d examples", len(dataset))

    counts = {0: 0, 1: 0, 2: 0}

    logger.info("Processing score corrections...")
    dataset = dataset.map(
        lambda example: fix_overall_scores(
            example,
            counts=counts,
            model=val_config.get("model", "gpt-4-0613"),
            flip_threshold=val_config.get("flip_threshold", 2),
            reannotate_threshold=val_config.get("reannotate_threshold", 4),
        ),
        load_from_cache_file=False,
    )

    total = sum(counts.values())
    logger.info(
        "Score correction summary: %d completions with score=10 processed", total
    )
    logger.info("  Kept as 10: %d", counts.get(0, 0))
    logger.info("  Re-annotated: %d", counts.get(1, 0))
    logger.info("  Flipped to 1: %d", counts.get(2, 0))

    logger.info("Saving corrected dataset to %s", args.output_dir)
    dataset.save_to_disk(args.output_dir)
    logger.info("Done!")


if __name__ == "__main__":
    main()
