#!/usr/bin/env python3
"""
Run the full UltraFeedback dataset construction pipeline.

This orchestrates all 7 steps of the pipeline:
1. Instruction Sampling - Load instructions from source datasets
2. Model Sampling - Assign 4 random models per instruction
3. Principle Sampling - Assign behavioral principles to each completion
4. Completion Generation - Generate responses using assigned models
5. Critique Annotation - GPT-4 critique with overall score (1-10)
6. Preference Annotation - Fine-grained 4-aspect GPT-4 annotation
7. Score Validation - Fix overall_score=10 anomalies

Usage:
    python scripts/run_pipeline.py --config config/pipeline_config.yaml
    python scripts/run_pipeline.py --config config/pipeline_config.yaml --steps 1,2,3
    python scripts/run_pipeline.py --help
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.io import load_json_dataset, save_dataset
from src.sampling.instruction_sampling import load_instructions
from src.sampling.model_sampling import sample_models, MODEL_POOL
from src.sampling.principle_sampling import sample_principle
from src.annotation.critique import annotate_critique
from src.annotation.preference import annotate_preference
from src.validation.score_fix import fix_overall_scores

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def step_1_instruction_sampling(config: dict) -> None:
    """Step 1: Load instruction data from source datasets."""
    logger.info("=== Step 1: Instruction Sampling ===")
    data_dir = config["instruction_sampling"]["data_dir"]
    subsets = config["instruction_sampling"]["subsets"]

    for subset in subsets:
        path = Path(data_dir) / f"{subset}.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            logger.info("  %s: %d instructions", subset, len(data))
        else:
            logger.warning("  %s: file not found at %s", subset, path)


def step_2_model_sampling(config: dict) -> None:
    """Step 2: Assign random models to each instruction."""
    logger.info("=== Step 2: Model Sampling ===")
    data_dir = config["instruction_sampling"]["data_dir"]
    subsets = config["instruction_sampling"]["subsets"]
    model_pool = config.get("model_pool", MODEL_POOL)
    num_models = config.get("models_per_instruction", 4)

    for subset in subsets:
        dataset = load_instructions(data_dir, subset)
        dataset = sample_models(dataset, model_pool=model_pool, num_models=num_models)
        output_path = str(Path(data_dir) / f"{subset}.json")
        save_dataset(dataset, output_path)
        logger.info("  %s: assigned %d models to %d instructions", subset, num_models, len(dataset))


def step_3_principle_sampling(config: dict) -> None:
    """Step 3: Assign behavioral principles to completions."""
    logger.info("=== Step 3: Principle Sampling ===")
    logger.info("  Principles are sampled inline during completion generation (Step 4)")
    logger.info("  Distributions configured per subset in pipeline_config.yaml")


def step_4_completion_generation(config: dict, model_type: str, backend: str = "transformers") -> None:
    """Step 4: Generate completions using assigned models."""
    logger.info("=== Step 4: Completion Generation (model=%s, backend=%s) ===", model_type, backend)
    from src.generation.generator import load_generator, generate_completion

    data_dir = config["instruction_sampling"]["data_dir"]
    subsets = config["instruction_sampling"]["subsets"]
    gen_config = config.get("generation", {})

    generator = load_generator(model_type, backend=backend)

    for subset in subsets:
        dataset = load_json_dataset(str(Path(data_dir) / f"{subset}.json"))
        results = []

        for example in dataset:
            if model_type not in example.get("models", []):
                results.append(example)
                continue

            principle, principle_prompt = sample_principle(subset)

            response = generate_completion(
                generator=generator,
                model_type=model_type,
                instruction=example["instruction"],
                principle_prompt=principle_prompt,
                temperature=gen_config.get("temperature", 1.0),
                max_new_tokens=gen_config.get("max_new_tokens", 1024),
                top_p=gen_config.get("top_p", 1.0),
            )

            completions = example.get("completions", [])
            completions.append({
                "model": model_type,
                "principle": principle,
                "custom_system_prompt": principle_prompt,
                "response": response,
            })
            example["completions"] = completions
            results.append(example)

        output_path = str(Path(data_dir) / f"{subset}.json")
        save_dataset(results, output_path)
        logger.info("  %s: generated %d completions", subset, len(results))


def step_5_critique_annotation(config: dict) -> None:
    """Step 5: Annotate completions with GPT-4 critique and overall score."""
    logger.info("=== Step 5: Critique Annotation ===")
    import openai
    openai.api_key = config.get("openai", {}).get("api_key", os.environ.get("OPENAI_API_KEY", ""))

    data_dir = config["instruction_sampling"]["data_dir"]
    subsets = config["instruction_sampling"]["subsets"]
    annotation_config = config.get("critique_annotation", {})

    for subset in subsets:
        dataset = load_json_dataset(str(Path(data_dir) / f"{subset}.json"))
        results = []

        for example in dataset:
            annotated = annotate_critique(
                example,
                model=annotation_config.get("model", "gpt-4-0613"),
                max_retries=annotation_config.get("max_retries", 10),
            )
            results.append(annotated)

        output_dir = "annotation"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{subset}.json")
        save_dataset(results, output_path)
        logger.info("  %s: annotated %d examples", subset, len(results))


def step_6_preference_annotation(config: dict) -> None:
    """Step 6: Fine-grained 4-aspect preference annotation."""
    logger.info("=== Step 6: Fine-grained Preference Annotation ===")
    import openai
    openai.api_key = config.get("openai", {}).get("api_key", os.environ.get("OPENAI_API_KEY", ""))

    data_dir = config["instruction_sampling"]["data_dir"]
    subsets = config["instruction_sampling"]["subsets"]
    pref_config = config.get("preference_annotation", {})

    for subset in subsets:
        dataset = load_json_dataset(str(Path(data_dir) / f"{subset}.json"))
        results = []

        for example in dataset:
            annotated = annotate_preference(
                example,
                subset=subset,
                shuffle_num=pref_config.get("shuffle_num", 1),
                max_retries=pref_config.get("max_retries", 10),
            )
            results.append(annotated)

        output_dir = "annotation"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{subset}_annotated.json")
        save_dataset(results, output_path)
        logger.info("  %s: preference-annotated %d examples", subset, len(results))


def step_7_score_validation(config: dict) -> None:
    """Step 7: Fix overall_score=10 anomalies."""
    logger.info("=== Step 7: Score Validation and Correction ===")
    import openai
    from datasets import load_dataset

    openai.api_key = config.get("openai", {}).get("api_key", os.environ.get("OPENAI_API_KEY", ""))
    val_config = config.get("score_validation", {})

    logger.info("  Loading dataset from HuggingFace Hub (openbmb/UltraFeedback)...")
    dataset = load_dataset("openbmb/UltraFeedback")["train"]

    counts = {0: 0, 1: 0, 2: 0}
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

    logger.info(
        "  Score correction complete: %d kept, %d re-annotated, %d flipped",
        counts.get(0, 0), counts.get(1, 0), counts.get(2, 0),
    )

    output_path = "UltraFeedback"
    dataset.save_to_disk(output_path)
    logger.info("  Saved corrected dataset to %s", output_path)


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
        "--steps",
        type=str,
        default="1,2,3,4,5,6,7",
        help="Comma-separated step numbers to run (default: all)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="ultralm-13b",
        help="Model to use for completion generation (Step 4)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["transformers", "vllm", "api"],
        default="transformers",
        help="Inference backend for Step 4",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    steps = [int(s.strip()) for s in args.steps.split(",")]

    logger.info("Starting UltraFeedback Dataset Construction Pipeline")
    logger.info("Steps to run: %s", steps)

    step_funcs = {
        1: step_1_instruction_sampling,
        2: step_2_model_sampling,
        3: step_3_principle_sampling,
        5: step_5_critique_annotation,
        6: step_6_preference_annotation,
        7: step_7_score_validation,
    }

    for step_num in steps:
        if step_num == 4:
            step_4_completion_generation(config, args.model_type, args.backend)
        elif step_num in step_funcs:
            step_funcs[step_num](config)
        else:
            logger.warning("Unknown step: %d", step_num)

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
