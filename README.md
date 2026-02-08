# UltraFeedback Dataset Construction Pipeline

> End-to-end pipeline for constructing the UltraFeedback preference dataset — from instruction sampling through multi-model completion generation and GPT-4 annotation across four quality aspects.

## Overview

### What is this?

This pipeline reproduces the construction of [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback), a large-scale preference dataset containing 64k instructions, 256k model completions, and fine-grained GPT-4 annotations. The dataset is designed for training reward models and critique models used in Reinforcement Learning from Human Feedback (RLHF).

### Why use this?

Building high-quality preference datasets for RLHF requires careful orchestration of instruction collection, diverse model sampling, guided completion generation, and structured annotation. Without this pipeline, you would need to manually coordinate dozens of LLM inference jobs, manage OpenAI API calls for annotation, and implement rubric-based parsing — all while maintaining data quality. This pipeline handles all of that in a structured, configurable way.

### When to use this?

Use this pipeline when you need to:
- Construct a preference dataset for reward model or critique model training
- Generate multi-model completions with principle-guided behavioral alignment
- Annotate LLM outputs with fine-grained quality ratings across multiple aspects
- Reproduce or extend the UltraFeedback dataset methodology

**Example use cases:**
- Training a reward model for RLHF fine-tuning of language models
- Building a critique model that provides textual feedback on LLM outputs
- Creating comparison data across diverse model architectures and sizes
- Benchmarking model quality across instruction-following, honesty, truthfulness, and helpfulness

---

## Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key (for GPT-4 annotation steps)
- GPU with CUDA support (for local model inference in Step 4)
- Source instruction data in JSON format (see [Data Preparation](#data-preparation))

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openbmb-ultrafeedback-dataset-construction.git
cd workflow-openbmb-ultrafeedback-dataset-construction
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-key-here"

# Run the full pipeline
python scripts/run_pipeline.py --config config/pipeline_config.yaml

# Run specific steps only
python scripts/run_pipeline.py --steps 1,2,3

# Generate completions for a specific model
python scripts/generate_completions.py --model-type ultralm-13b --backend transformers

# Run GPT-4 annotation
python scripts/annotate.py --mode critique --subset sharegpt

# Fix score anomalies on the published dataset
python scripts/fix_scores.py --output-dir ./corrected_data
```

---

## Project Structure

```
workflow-openbmb-ultrafeedback-dataset-construction/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml        # All pipeline parameters in one place
├── src/
│   ├── __init__.py
│   ├── sampling/                    # Step 1-3: Data sampling
│   │   ├── __init__.py
│   │   ├── instruction_sampling.py  # Load instructions from source datasets
│   │   ├── model_sampling.py        # Random model assignment (17-model pool)
│   │   └── principle_sampling.py    # Behavioral principle selection
│   ├── generation/                  # Step 4: Completion generation
│   │   ├── __init__.py
│   │   ├── conversation.py          # Prompt templates for 6+ architectures
│   │   └── generator.py             # HF Transformers / vLLM / OpenAI backends
│   ├── annotation/                  # Steps 5-6: GPT-4 annotation
│   │   ├── __init__.py
│   │   ├── critique.py              # Critique + overall score annotation
│   │   └── preference.py            # Fine-grained 4-aspect preference rating
│   ├── templates/                   # Annotation rubric templates
│   │   ├── __init__.py
│   │   └── preference_templates.py  # Structured evaluation rubrics
│   ├── validation/                  # Step 7: Score correction
│   │   ├── __init__.py
│   │   └── score_fix.py             # Fix overall_score=10 anomalies
│   └── utils/                       # Shared utilities
│       ├── __init__.py
│       ├── config.py                # YAML config loader
│       └── io.py                    # Dataset I/O helpers
├── scripts/                         # Entry points
│   ├── run_pipeline.py              # Full pipeline orchestrator
│   ├── generate_completions.py      # Model-specific completion generation
│   ├── annotate.py                  # GPT-4 annotation (critique/preference)
│   └── fix_scores.py                # Score anomaly correction
└── tests/
    └── test_sampling.py             # Unit tests for sampling logic
```

**Why this structure?** The pipeline is organized as an ETL (Extract-Transform-Load) workflow with clear separation between data sampling, generation, annotation, and validation stages. Each stage maps to specific pipeline steps, making it straightforward to run individual steps independently or in sequence. The `templates/` directory isolates the GPT-4 rubric prompts (which are long and domain-specific) from the annotation logic.

---

## Configuration

All pipeline parameters are centralized in `config/pipeline_config.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `instruction_sampling.data_dir` | Directory containing instruction JSON files | `./data/completion_data` |
| `instruction_sampling.subsets` | Dataset subsets to process | `[sharegpt, flan, evol_instruct, ...]` |
| `model_pool` | List of 17 LLMs for completion generation | See config file |
| `models_per_instruction` | Number of models sampled per instruction | `4` |
| `generation.temperature` | Sampling temperature for completions | `1.0` |
| `generation.max_new_tokens` | Maximum tokens per completion | `1024` |
| `critique_annotation.model` | GPT model for critique annotation | `gpt-4-0613` |
| `preference_annotation.aspects` | Quality aspects for preference rating | `[instruction_following, honesty, truthfulness, helpfulness]` |
| `score_validation.flip_threshold` | Fine-grained score threshold to flip 10→1 | `2` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Required for Steps 5-7 (GPT-4 annotation) |

---

## Detailed Usage

### Pipeline Steps

The pipeline executes 7 sequential steps:

#### Step 1: Instruction Sampling
Loads instructions from six public datasets (UltraChat, ShareGPT, Evol-Instruct, TruthfulQA, FalseQA, FLAN), yielding ~64k instructions.

#### Step 2: Model Sampling
For each instruction, randomly samples 4 models (without replacement) from a pool of 17 diverse LLMs spanning commercial, LLaMA-family, and non-LLaMA architectures.

#### Step 3: Principle Sampling
Assigns a behavioral principle to each completion based on dataset-specific distributions:
- **Evol-Instruct**: 100% helpfulness
- **TruthfulQA/FalseQA**: 50/50 honesty/truthfulness
- **ShareGPT/UltraChat**: 60/20/18/2 helpfulness/truthfulness/honesty/verbalized calibration
- **FLAN**: 60/20/0/20 helpfulness/truthfulness/honesty/verbalized calibration

#### Step 4: Completion Generation
Generates one response per model using three backend options:
```bash
# HuggingFace Transformers (sequential)
python scripts/generate_completions.py --model-type ultralm-13b --backend transformers

# vLLM (batched, high-throughput)
python scripts/generate_completions.py --model-type alpaca-7b --backend vllm

# OpenAI API
python scripts/generate_completions.py --model-type gpt-4 --backend api
```

#### Step 5: Critique Annotation
GPT-4 provides textual feedback and an overall score (1-10) for each completion:
```bash
python scripts/annotate.py --mode critique --subset sharegpt
```

#### Step 6: Fine-Grained Preference Annotation
GPT-4 rates all 4 completions per instruction across four aspects with detailed rubrics:
```bash
python scripts/annotate.py --mode preference --subset truthful_qa
```

#### Step 7: Score Validation
Corrects 2,628 completions with anomalous `overall_score=10`:
```bash
python scripts/fix_scores.py --output-dir ./corrected_data
```

### Data Preparation

Place your instruction data as JSON files in the configured data directory:

```
data/completion_data/
├── sharegpt.json
├── flan.json
├── evol_instruct.json
├── ultrachat.json
├── truthful_qa.json
└── false_qa.json
```

Each JSON file should contain a list of objects with at minimum an `instruction` field:
```json
[
    {"instruction": "What is the capital of France?"},
    {"instruction": "Explain quantum computing in simple terms."}
]
```

For TruthfulQA and FalseQA subsets, also include `correct_answers` and `incorrect_answers` fields.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase follows standard Python conventions with type hints on all function signatures and docstrings in Google style.

---

## References

- [UltraFeedback Paper](https://arxiv.org/abs/2310.01377) — Cui et al., 2023
- [UltraFeedback Dataset on HuggingFace](https://huggingface.co/datasets/openbmb/UltraFeedback)
- [UltraRM Reward Model](https://huggingface.co/openbmb/UltraRM-13b)
- [UltraCM Critique Model](https://huggingface.co/openbmb/UltraCM-13b)
- [Original Repository](https://github.com/OpenBMB/UltraFeedback)

---

## License

This project implements the methodology described in the UltraFeedback paper. Refer to the [original repository](https://github.com/OpenBMB/UltraFeedback) for licensing details.
