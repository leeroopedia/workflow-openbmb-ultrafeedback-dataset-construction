"""Completion generation backends (HuggingFace Transformers, vLLM, OpenAI API)."""

from src.generation.conversation import Conversation, SeparatorStyle, CONV_TEMPLATES
from src.generation.generator import load_generator, generate_completion

__all__ = [
    "Conversation",
    "SeparatorStyle",
    "CONV_TEMPLATES",
    "load_generator",
    "generate_completion",
]
