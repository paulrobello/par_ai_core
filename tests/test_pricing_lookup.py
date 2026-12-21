"""Tests for pricing lookup functionality."""

from io import StringIO
from unittest.mock import patch

import pytest
from rich.console import Console

from par_ai_core.llm_config import LlmConfig
from par_ai_core.llm_providers import LlmProvider
from par_ai_core.pricing_lookup import (
    PricingDisplay,
    accumulate_cost,
    get_api_call_cost,
    get_api_cost_model_name,
    get_model_metadata,
    get_model_mode,
    mk_usage_metadata,
    show_llm_cost,
)


def test_mk_usage_metadata():
    """Test creation of usage metadata dictionary."""
    metadata = mk_usage_metadata()

    assert isinstance(metadata, dict)
    assert metadata["input_tokens"] == 0
    assert metadata["output_tokens"] == 0
    assert metadata["total_tokens"] == 0
    assert metadata["cache_write"] == 0
    assert metadata["cache_read"] == 0
    assert metadata["reasoning"] == 0
    assert metadata["successful_requests"] == 0
    assert metadata["tool_call_count"] == 0
    assert metadata["total_cost"] == 0.0


@pytest.mark.parametrize(
    "provider_name,input_model,expected_model",
    [
        ("", "gpt-4", "gpt-4"),
        ("", "claude-3-5-sonnet-20241022", "claude-3-5-sonnet-20241022"),
        ("", "gpt-4-turbo", "gpt-4-turbo"),
        ("", "unknown-model", "unknown-model"),
        ("openai", "gpt-4", "openai/gpt-4"),
        ("anthropic", "claude-3", "anthropic/claude-3"),
        ("google", "gemini-pro", "gemini/gemini-pro"),
        ("", "inference-profile/anthropic.claude-v2", "bedrock/anthropic.claude-v2"),
        ("", "litellm/claude-3", "claude-3"),
        ("", "google/gemini-pro", "gemini/gemini-pro"),
        ("deepseek", "chat", "deepseek/chat"),
        ("groq", "openai/gpt-oss-120b", "groq/openai/gpt-oss-120b"),
        ("groq", "qwen/qwen3.8-27b", "groq/qwen/qwen3.8-27b"),
        ("groq", "groq/openai/gpt-oss-20b", "groq/openai/gpt-oss-20b"),
    ],
)
def test_get_api_cost_model_name(provider_name: str, input_model: str, expected_model: str):
    """Test API cost model name resolution.

    Tests various scenarios including:
    - Basic model names without provider
    - Model names with provider prefix
    - Special case handling for inference profiles
    - Provider name prepending
    - Google/Gemini name substitution
    - LiteLLM prefix stripping
    """
    assert get_api_cost_model_name(provider_name=provider_name, model_name=input_model) == expected_model


@pytest.mark.parametrize(
    "provider_name,model_name,expected_mode",
    [
        (LlmProvider.OPENAI.value, "gpt-4", "chat"),
        (LlmProvider.BEDROCK.value, "anthropic.claude-3-5-sonnet-20241022-v2:0", "chat"),
        (LlmProvider.GEMINI.value, "gemini-2.5-flash", "chat"),
        (LlmProvider.OPENAI.value, "text-embedding-3-small", "embedding"),
        (LlmProvider.MISTRAL.value, "mistral-embed", "embedding"),
        (LlmProvider.OPENAI.value, "whisper-1", "audio_transcription"),
        (LlmProvider.OLLAMA.value, "llama2", "chat"),
        (LlmProvider.OLLAMA.value, "llama2-embedding", "embedding"),
        (LlmProvider.OPENAI.value, "unknown-model", "unknown"),
    ],
)
def test_get_model_mode(provider_name: str, model_name: str, expected_mode: str):
    """Test model mode detection.

    Tests various scenarios including:
    - Chat models from different providers
    - Embedding models
    - Image generation models
    - Audio transcription models
    - Ollama models (both chat and embedding)
    - Unknown models
    """
    provider = LlmProvider(provider_name)
    assert get_model_mode(provider, model_name) == expected_mode


@pytest.mark.parametrize(
    "provider_name,model_name,expected_fields",
    [
        (
            LlmProvider.OPENAI.value,
            "gpt-4",
            {
                "mode": "chat",
                "input_cost_per_token": 0.00003,
                "output_cost_per_token": 0.00006,
            },
        ),
        (
            LlmProvider.ANTHROPIC.value,
            "claude-sonnet-4-5",
            {
                "mode": "chat",
                "input_cost_per_token": 0.000003,
                "output_cost_per_token": 0.000015,
            },
        ),
        (
            LlmProvider.GEMINI.value,
            "gemini-2.5-flash-lite",
            {
                "mode": "chat",
                "input_cost_per_token": 0.0000001,
                "output_cost_per_token": 0.0000004,
            },
        ),
    ],
)
def test_get_model_metadata(provider_name: str, model_name: str, expected_fields: dict):
    """Test model metadata retrieval.

    Tests various scenarios including:
    - OpenAI models
    - Anthropic models
    - Google models
    - Verifies presence of key fields:
        - mode
        - input_cost_per_token
        - output_cost_per_token
    """
    # The live catalog can retire model IDs independently of this code.
    # Verify the adapter forwards the normalized ID and returns the provider data.
    with patch("par_ai_core.pricing_lookup._import_get_model_info") as import_model_info:
        lookup = import_model_info.return_value
        lookup.return_value = expected_fields
        metadata = get_model_metadata(provider_name, model_name)
    prefix = "gemini" if provider_name == LlmProvider.GEMINI.value else provider_name.lower()
    lookup.assert_called_once_with(model=f"{prefix}/{model_name}")
    assert metadata == expected_fields


def test_get_api_call_cost():
    """Test API call cost calculation."""
    config = LlmConfig(provider=LlmProvider.OPENAI, model_name="gpt-4")
    usage: dict[str, int | float] = {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read": 20,
        "cache_write": 10,
    }

    cost = get_api_call_cost(llm_config=config, usage_metadata=usage)
    assert isinstance(cost, float)
    assert cost > 0

    # Test free providers
    config.provider = LlmProvider.OLLAMA
    assert get_api_call_cost(llm_config=config, usage_metadata=usage) == 0

    # Test batch pricing
    config.provider = LlmProvider.OPENAI
    regular_cost = get_api_call_cost(llm_config=config, usage_metadata=usage, batch_pricing=False)
    batch_cost = get_api_call_cost(llm_config=config, usage_metadata=usage, batch_pricing=True)
    assert batch_cost == regular_cost * 0.5

    # Test unknown model
    config.model_name = "unknown-model"
    assert get_api_call_cost(llm_config=config, usage_metadata=usage) == 0

    # Test deepseek - verify cost is calculated (pricing changes over time)
    config.provider = LlmProvider.DEEPSEEK
    config.model_name = "deepseek-chat"
    deepseek_cost = get_api_call_cost(llm_config=config, usage_metadata=usage)
    assert deepseek_cost > 0, "Deepseek should have pricing data"


def test_accumulate_cost_dict():
    """Test cost accumulation from dictionary response."""
    usage = mk_usage_metadata()
    response = {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_creation_input_tokens": 10,
        "cache_read_input_tokens": 20,
    }

    accumulate_cost(response, usage)

    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
    assert usage["total_tokens"] == 150
    assert usage["cache_write"] == 10
    assert usage["cache_read"] == 20


def test_accumulate_cost_dict_both_conventions_no_double_count():
    """QA-015: a payload carrying both naming conventions must not double-count.

    Some providers send ``prompt_tokens``/``completion_tokens`` AND
    ``input_tokens``/``output_tokens`` with the same value. The old code added
    both pairs, so each token was counted twice.
    """
    usage = mk_usage_metadata()
    response = {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "input_tokens": 100,
        "output_tokens": 50,
    }

    accumulate_cost(response, usage)

    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
    assert usage["total_tokens"] == 150


class MockResponse:
    """Mock response object for testing."""

    def __init__(self):
        self.usage_metadata = {
            "input_tokens": 100,
            "output_tokens": 50,
            "input_token_details": {
                "cache_creation": 10,
                "cache_read": 20,
            },
            "output_token_details": {
                "reasoning": 30,
            },
        }


def test_accumulate_cost_object():
    """Test cost accumulation from object response."""
    usage = mk_usage_metadata()
    response = MockResponse()

    accumulate_cost(response, usage)

    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
    assert usage["cache_write"] == 10
    assert usage["cache_read"] == 20
    assert usage["reasoning"] == 30


def test_show_llm_cost():
    """Test LLM cost display functionality."""
    usage: dict[str, dict[str, int | float]] = {
        "gpt-4": {
            "total_cost": 0.123,
            "input_tokens": 100,
            "output_tokens": 50,
        }
    }

    # Test NONE display
    show_llm_cost(usage, show_pricing=PricingDisplay.NONE)

    # Test PRICE display
    buf = StringIO()
    console = Console(file=buf, force_terminal=False)  # Disable colors
    with patch("par_ai_core.pricing_lookup.console_err", console):
        show_llm_cost(usage, show_pricing=PricingDisplay.PRICE)
        output = buf.getvalue()
        assert "0.1230" in output

    # Test DETAILS display
    buf = StringIO()
    console = Console(file=buf, force_terminal=True)
    with patch("par_ai_core.pricing_lookup.console_err", console):
        show_llm_cost(usage, show_pricing=PricingDisplay.DETAILS)
        output = buf.getvalue()
        assert "gpt-4" in output
        assert "$0.123" in output

    # Test with missing total_cost
    usage_no_cost: dict[str, dict[str, int | float]] = {
        "gpt-4": {
            "input_tokens": 100,
            "output_tokens": 50,
        }
    }
    buf = StringIO()
    console = Console(file=buf, force_terminal=False)
    with patch("par_ai_core.pricing_lookup.console_err", console):
        show_llm_cost(usage_no_cost, show_pricing=PricingDisplay.PRICE)
        output = buf.getvalue()
        assert "0.0000" in output

    # Test with empty usage
    empty_usage: dict[str, dict[str, int | float]] = {}
    buf = StringIO()
    console = Console(file=buf, force_terminal=False)
    with patch("par_ai_core.pricing_lookup.console_err", console):
        show_llm_cost(empty_usage, show_pricing=PricingDisplay.PRICE)
        output = buf.getvalue()
        assert "$0.0000" in output
