#!/usr/bin/env python3
"""
Run GPT-4 annotation (critique or preference) on completion data.

Usage:
    # Critique annotation (Step 5)
    python scripts/annotate.py --mode critique --subset sharegpt

    # Preference annotation (Step 6)
    python scripts/annotate.py --mode preference --subset truthful_qa

    # Both annotation passes
    python scripts/annotate.py --mode both --subset truthful_qa
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openai

from src.utils.config import load_config
from src.utils.io import load_json_dataset, save_dataset
from src.annotation.critique import annotate_critique
from src.annotation.preference import annotate_preference

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_critique(config: dict, subset: str) -> None:
    """Run critique annotation on a subset."""
    data_dir = config["instruction_sampling"]["data_dir"]
    input_path = os.path.join("annotation", f"{subset}.json")
    if not os.path.exists(input_path):
        input_path = str(Path(data_dir) / f"{subset}.json")

    annotation_config = config.get("critique_annotation", {})
    dataset = load_json_dataset(input_path)

    results = []
    for example in tqdm(dataset, desc=f"Critique annotation ({subset})"):
        annotated = annotate_critique(
            example,
            model=annotation_config.get("model", "gpt-4-0613"),
            max_retries=annotation_config.get("max_retries", 10),
        )
        results.append(annotated)

    os.makedirs("annotation", exist_ok=True)
    output_path = os.path.join("annotation", f"{subset}.json")
    save_dataset(results, output_path)
    logger.info("Critique annotation saved to %s", output_path)


def run_preference(config: dict, subset: str) -> None:
    """Run preference annotation on a subset."""
    data_dir = config["instruction_sampling"]["data_dir"]
    input_path = str(Path(data_dir) / f"{subset}.json")
    if not os.path.exists(input_path):
        input_path = os.path.join("annotation", f"{subset}.json")

    pref_config = config.get("preference_annotation", {})
    dataset = load_json_dataset(input_path)

    results = []
    for example in tqdm(dataset, desc=f"Preference annotation ({subset})"):
        annotated = annotate_preference(
            example,
            subset=subset,
            shuffle_num=pref_config.get("shuffle_num", 1),
            max_retries=pref_config.get("max_retries", 10),
        )
        results.append(annotated)

    os.makedirs("annotation", exist_ok=True)
    output_path = os.path.join("annotation", f"{subset}_annotated.json")
    save_dataset(results, output_path)
    logger.info("Preference annotation saved to %s", output_path)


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
        "--mode",
        type=str,
        choices=["critique", "preference", "both"],
        required=True,
        help="Annotation mode",
    )
    parser.add_argument(
        "--subset",
        type=str,
        required=True,
        help="Dataset subset to annotate",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    openai.api_key = config.get("openai", {}).get(
        "api_key", os.environ.get("OPENAI_API_KEY", "")
    )

    if not openai.api_key:
        logger.error("OpenAI API key not set. Set OPENAI_API_KEY or configure in pipeline_config.yaml")
        sys.exit(1)

    if args.mode in ("critique", "both"):
        run_critique(config, args.subset)

    if args.mode in ("preference", "both"):
        run_preference(config, args.subset)

    logger.info("Annotation completed!")


if __name__ == "__main__":
    main()
