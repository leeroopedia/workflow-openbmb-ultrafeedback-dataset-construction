#!/usr/bin/env python3
"""
Generate completions for a specific model across all instruction subsets.

This script runs Step 4 of the pipeline independently, useful for
parallel model-level processing across multiple GPU nodes.

Usage:
    # HuggingFace Transformers backend
    python scripts/generate_completions.py --model-type ultralm-13b --subset truthful_qa

    # vLLM backend (high-throughput batched inference)
    python scripts/generate_completions.py --model-type alpaca-7b --backend vllm

    # OpenAI API models
    python scripts/generate_completions.py --model-type gpt-4 --backend api
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.io import load_json_dataset, save_dataset
from src.sampling.principle_sampling import sample_principle
from src.generation.generator import load_generator, generate_completion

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
        "--model-type",
        type=str,
        required=True,
        help="Model identifier (e.g., ultralm-13b, gpt-4, alpaca-7b)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["transformers", "vllm", "api"],
        default="transformers",
        help="Inference backend",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Specific subset to process (default: all subsets)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override data directory from config",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="Process only a shard of the data (shard size: 2000)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=2000,
        help="Number of examples per shard",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = args.data_dir or config["instruction_sampling"]["data_dir"]
    subsets = [args.subset] if args.subset else config["instruction_sampling"]["subsets"]
    gen_config = config.get("generation", {})

    logger.info("Loading model: %s (backend: %s)", args.model_type, args.backend)
    generator = load_generator(
        args.model_type,
        backend=args.backend,
        gpu_memory_utilization=gen_config.get("gpu_memory_utilization", 0.95),
    )

    for subset in subsets:
        input_path = str(Path(data_dir) / f"{subset}.json")
        logger.info("Processing subset: %s", subset)

        dataset = load_json_dataset(input_path)

        # Optional sharding
        if args.shard_id is not None:
            start = args.shard_id * args.shard_size
            end = min(start + args.shard_size, len(dataset))
            dataset = dataset.select(range(start, end))
            logger.info("  Shard %d: examples %d-%d", args.shard_id, start, end)

        results = []
        processed = 0

        for example in dataset:
            if args.model_type not in example.get("models", []):
                results.append(example)
                continue

            principle, principle_prompt = sample_principle(subset)

            response = generate_completion(
                generator=generator,
                model_type=args.model_type,
                instruction=example["instruction"],
                principle_prompt=principle_prompt,
                temperature=gen_config.get("temperature", 1.0),
                max_new_tokens=gen_config.get("max_new_tokens", 1024),
                top_p=gen_config.get("top_p", 1.0),
            )

            completions = example.get("completions", [])
            completions.append({
                "model": args.model_type,
                "principle": principle,
                "custom_system_prompt": principle_prompt,
                "response": response,
            })
            example["completions"] = completions
            results.append(example)
            processed += 1

        output_path = input_path
        save_dataset(results, output_path)
        logger.info("  Completed: %d/%d examples processed for %s", processed, len(results), args.model_type)

    logger.info("Completion generation finished!")


if __name__ == "__main__":
    main()
