"""Completion generation using HuggingFace Transformers, vLLM, or OpenAI API.

Provides a unified interface for loading models and generating completions
across three backends:
- HuggingFace Transformers (sequential, per-model)
- vLLM (batched, high-throughput)
- OpenAI API (for GPT-4, GPT-3.5-Turbo)
"""

import logging
import time
from typing import Any, Dict, List, Optional, Union

import openai

from src.generation.conversation import CONV_TEMPLATES

logger = logging.getLogger(__name__)

# Model name -> HuggingFace checkpoint path mapping
MODEL_PATHS: Dict[str, str] = {
    "ultralm-13b": "openbmb/UltraLM-13b-v2.0",
    "ultralm-65b": "openbmb/UltraLM-65b",
    "wizardlm-7b": "WizardLM/WizardLM-7B-V1.0",
    "wizardlm-13b": "WizardLM/WizardLM-13B-V1.2",
    "wizardlm-30b": "WizardLM/WizardLM-70B-V1.0",
    "vicuna-33b": "lmsys/vicuna-33b-v1.3",
    "llama-2-7b-chat": "meta-llama/Llama-2-7b-chat-hf",
    "llama-2-13b-chat": "meta-llama/Llama-2-13b-chat-hf",
    "llama-2-70b-chat": "meta-llama/Llama-2-70b-chat-hf",
    "alpaca-7b": "chavinlo/alpaca-native",
    "falcon-40b-instruct": "tiiuae/falcon-40b-instruct",
    "starchat": "HuggingFaceH4/starchat-beta",
    "mpt-30b-chat": "mosaicml/mpt-30b-chat",
    "pythia-12b": "EleutherAI/pythia-12b",
}

# API-based models (no local checkpoint needed)
API_MODELS = {"gpt-4", "gpt-3.5-turbo", "bard"}


class APICaller:
    """Wrapper for OpenAI ChatCompletion API calls.

    Args:
        model: OpenAI model identifier (e.g., 'gpt-4', 'gpt-3.5-turbo').
        max_retries: Maximum number of API call retries.
    """

    def __init__(self, model: str, max_retries: int = 20):
        self.model = model
        self.max_retries = max_retries

    def __call__(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        top_p: float = 1.0,
    ) -> str:
        """Generate a completion using the OpenAI API.

        Args:
            system_prompt: System message for the model.
            user_prompt: User message/instruction.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            top_p: Nucleus sampling parameter.

        Returns:
            Generated response text.
        """
        for attempt in range(self.max_retries):
            try:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )
                return response["choices"][0]["message"]["content"]
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.warning("API call attempt %d failed: %s", attempt + 1, e)
                time.sleep(1)

        raise RuntimeError(f"API call failed after {self.max_retries} retries")


def load_generator(
    model_type: str,
    backend: str = "transformers",
    gpu_memory_utilization: float = 0.95,
) -> Any:
    """Load a text generation model.

    Supports three backends:
    - 'api': For GPT-4, GPT-3.5-Turbo (returns APICaller instance)
    - 'transformers': HuggingFace pipeline (sequential inference)
    - 'vllm': vLLM engine (batched inference)

    Args:
        model_type: Model identifier (e.g., 'gpt-4', 'ultralm-13b').
        backend: Inference backend ('api', 'transformers', 'vllm').
        gpu_memory_utilization: GPU memory fraction for vLLM.

    Returns:
        Generator object appropriate for the selected backend.
    """
    if model_type in API_MODELS:
        logger.info("Loading API caller for %s", model_type)
        return APICaller(model_type)

    ckpt = MODEL_PATHS.get(model_type)
    if ckpt is None:
        raise ValueError(
            f"Unknown model '{model_type}'. Available: {list(MODEL_PATHS.keys())}"
        )

    if backend == "vllm":
        import torch
        from vllm import LLM

        dtype = "auto" if model_type not in ("starchat", "mpt-30b-chat", "falcon-40b-instruct") else "bfloat16"
        logger.info("Loading %s via vLLM (dtype=%s)", model_type, dtype)
        model = LLM(
            ckpt,
            gpu_memory_utilization=gpu_memory_utilization,
            swap_space=1,
            tensor_parallel_size=torch.cuda.device_count(),
            trust_remote_code=True,
            dtype=dtype,
        )
        logger.info("Model loaded via vLLM")
        return model

    else:  # transformers backend
        import torch
        from transformers import (
            LlamaForCausalLM,
            LlamaTokenizer,
            pipeline,
        )

        logger.info("Loading %s via HuggingFace Transformers", model_type)
        if model_type == "starchat":
            generator = pipeline(
                "text-generation",
                model=ckpt,
                tokenizer=ckpt,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        elif model_type in ("mpt-30b-chat", "falcon-40b-instruct"):
            generator = pipeline(
                model=ckpt,
                tokenizer=ckpt,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            model = LlamaForCausalLM.from_pretrained(ckpt, device_map="auto")
            tokenizer = LlamaTokenizer.from_pretrained(ckpt)
            generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

        logger.info("Model loaded via Transformers")
        return generator


def format_prompt(
    model_type: str,
    instruction: str,
    principle_prompt: str,
) -> str:
    """Format an instruction into a model-specific prompt.

    Args:
        model_type: Model identifier determining the prompt format.
        instruction: The user instruction text.
        principle_prompt: The behavioral principle system prompt.

    Returns:
        Formatted prompt string ready for model inference.
    """
    if "ultralm" in model_type:
        system_prompt = (
            "User: A one-turn chat between a curious user and an artificial intelligence "
            "assistant. The assistant gives helpful, very detailed, and polite answers to "
            "the user's questions.</s>"
        )
        system_prompt += "User: " + principle_prompt + "</s>"
        conv = [system_prompt]
        conv.append("User: " + instruction + "</s>")
        conv.append("Assistant: ")
        return "\n".join(conv)

    elif "starchat" in model_type:
        system_prompt = "<|system|>" + principle_prompt + "<|end|>"
        conv = [system_prompt]
        conv.append("<|user|>" + instruction + "<|end|>")
        conv.append("<|assistant|>")
        return "\n".join(conv)

    elif model_type == "wizardlm-7b":
        return "{}\n\n### Response:".format(instruction)

    else:
        family = model_type.split("-")[0]
        if family in CONV_TEMPLATES:
            conv = CONV_TEMPLATES[family].copy()
            conv.system += " " + principle_prompt
            conv.append_message(conv.roles[0], instruction)
            conv.append_message(conv.roles[1], None)
            return conv.get_prompt()

    raise ValueError(f"No prompt template for model: {model_type}")


def generate_completion(
    generator: Any,
    model_type: str,
    instruction: str,
    principle_prompt: str,
    temperature: float = 1.0,
    max_new_tokens: int = 1024,
    top_p: float = 1.0,
) -> str:
    """Generate a single completion for an instruction.

    Args:
        generator: The loaded model/API caller.
        model_type: Model identifier.
        instruction: The user instruction.
        principle_prompt: Behavioral principle system prompt.
        temperature: Sampling temperature.
        max_new_tokens: Maximum new tokens to generate.
        top_p: Nucleus sampling parameter.

    Returns:
        Generated response text.
    """
    if model_type in API_MODELS:
        return generator(
            system_prompt=principle_prompt,
            user_prompt=instruction,
            temperature=temperature,
            max_tokens=max_new_tokens,
            top_p=top_p,
        )

    prompt = format_prompt(model_type, instruction, principle_prompt)
    response = generator(
        prompt,
        num_return_sequences=1,
        return_full_text=False,
        handle_long_generation="hole",
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        do_sample=True,
    )
    text = response[0]["generated_text"].strip("\n").strip()
    text = text.split("\n\n\n\n")[0].strip()
    return text
