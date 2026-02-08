"""Tests for instruction, model, and principle sampling modules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sampling.model_sampling import MODEL_POOL, sample_models
from src.sampling.principle_sampling import PRINCIPLES, sample_principle
from src.generation.conversation import Conversation, SeparatorStyle, CONV_TEMPLATES

import pandas as pd
from datasets import Dataset


def test_model_pool_size():
    """Model pool should contain 17 diverse models."""
    assert len(MODEL_POOL) == 17


def test_model_pool_diversity():
    """Pool should include commercial, LLaMA, and non-LLaMA models."""
    commercial = {"gpt-4", "gpt-3.5-turbo", "bard"}
    assert commercial.issubset(set(MODEL_POOL))
    assert "falcon-40b-instruct" in MODEL_POOL
    assert "mpt-30b-chat" in MODEL_POOL


def test_sample_models():
    """Sampling should assign the right number of models."""
    data = [{"instruction": f"test {i}"} for i in range(5)]
    dataset = Dataset.from_pandas(pd.DataFrame(data))
    result = sample_models(dataset, num_models=4)
    assert "models" in result.column_names
    assert "completions" in result.column_names
    for example in result:
        assert len(example["models"]) == 4
        assert len(set(example["models"])) == 4  # no duplicates


def test_principle_categories():
    """All 5 principle categories should be defined."""
    expected = {"helpfulness", "harmlessness", "honesty", "verbalized_calibration", "truthfulness"}
    assert set(PRINCIPLES.keys()) == expected


def test_principle_prompt_counts():
    """Each category should have the expected number of prompts."""
    assert len(PRINCIPLES["helpfulness"]) == 11
    assert len(PRINCIPLES["honesty"]) == 11
    assert len(PRINCIPLES["truthfulness"]) == 11
    assert len(PRINCIPLES["harmlessness"]) == 11
    assert len(PRINCIPLES["verbalized_calibration"]) == 1


def test_sample_principle_sharegpt():
    """ShareGPT subset should only produce helpfulness, truthfulness, honesty, or verbalized_calibration."""
    valid = {"helpfulness", "truthfulness", "honesty", "verbalized_calibration"}
    for _ in range(50):
        principle, prompt = sample_principle("sharegpt")
        assert principle in valid
        assert isinstance(prompt, str)
        assert len(prompt) > 0


def test_sample_principle_evol_instruct():
    """Evol-instruct should always produce helpfulness."""
    for _ in range(20):
        principle, _ = sample_principle("evol_instruct")
        assert principle == "helpfulness"


def test_sample_principle_truthful_qa():
    """TruthfulQA should produce honesty, truthfulness, or verbalized_calibration."""
    valid = {"honesty", "truthfulness", "verbalized_calibration"}
    for _ in range(50):
        principle, _ = sample_principle("truthful_qa")
        assert principle in valid


def test_conv_templates_exist():
    """Conversation templates should cover all major model families."""
    expected_families = {"llama", "alpaca", "vicuna", "wizardlm", "mpt", "falcon"}
    assert set(CONV_TEMPLATES.keys()) == expected_families


def test_conv_template_prompt_generation():
    """Templates should produce valid prompts."""
    conv = CONV_TEMPLATES["vicuna"].copy()
    conv.append_message(conv.roles[0], "Hello!")
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    assert "Hello!" in prompt
    assert conv.roles[0] in prompt


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
