"""Configuration and management of Language Learning Models (LLMs).

This module provides classes and utilities for configuring and managing different types
of Language Learning Models (LLMs) across various providers. It includes support for:

- Multiple LLM providers (OpenAI, Anthropic, Google, etc.)
- Different operating modes (Base, Chat, Embeddings)
- Comprehensive model configuration options
- Run-time management of LLM instances
- Environment variable handling

Classes:
    LlmMode: Enum for different LLM operating modes
    LlmConfig: Configuration class for Language Learning Models
    LlmRunManager: Manager class for tracking LLM runs
"""

from __future__ import annotations

import copy
import dataclasses
import os
import threading
import uuid
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, BaseLanguageModel
from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr

from par_ai_core.llm_providers import (
    OLLAMA_HOST,
    OPENAI_LUNA_MODEL,
    OPENAI_TERRA_MODEL,
    LlmProvider,
    is_provider_api_key_set,
    provider_base_urls,
    provider_env_key_names,
    provider_name_to_enum,
)
from par_ai_core.utils import extract_url_auth

AZURE_API_VERSION = "2025-03-01-preview"
"""Default Azure OpenAI API version. Override via LlmConfig or environment."""


class LlmMode(StrEnum):
    """Enumeration of LLM operating modes.

    Defines the different ways an LLM can be used:
        BASE: Basic text completion mode.
        CHAT: Interactive conversation mode.
        EMBEDDINGS: Vector embedding generation mode.
    """

    BASE = "Base"
    CHAT = "Chat"
    EMBEDDINGS = "Embeddings"


llm_modes: list[LlmMode] = list(LlmMode)


class ReasoningEffort(StrEnum):
    """Reasoning effort for o1 and o3 models"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class LlmConfig:
    """Configuration for Language Learning Models (LLMs).

    This class holds all configuration parameters needed to initialize and run
    different types of language models across various providers.

    Attributes:
        provider: AI Provider to use (e.g., OpenAI, Anthropic, etc.)
        model_name: Name of the specific model to use
        fallback_models: Optional list of models to try if the primary fails (OpenRouter only)
        temperature: Controls randomness in responses (0.0-1.0)
        mode: Operating mode (Base, Chat, or Embeddings)
        streaming: Whether to stream responses or return complete
        base_url: Optional custom API endpoint URL
        timeout: Request timeout in seconds
        user_agent_appid: Custom app ID for API requests
        class_name: Class identifier for serialization
        num_ctx: Ollama context-window size only; deprecated for non-Ollama providers
            (use ``max_output_tokens`` instead; emits ``DeprecationWarning`` at build time)
        max_output_tokens: Output token cap for OpenAI/Anthropic/etc. (``max_tokens``)
        num_predict: Maximum tokens to generate
        repeat_last_n: Window size for repetition checking
        repeat_penalty: Penalty factor for repeated content
        mirostat: Mirostat sampling control (0-2)
        mirostat_eta: Learning rate for Mirostat
        mirostat_tau: Diversity control for Mirostat
        tfs_z: Tail free sampling parameter
        top_k: Top-K sampling parameter
        top_p: Top-P (nucleus) sampling parameter
        seed: Random seed for reproducibility
        env_prefix: Environment variable prefix
        format: Ollama output format (``""`` or ``"json"``)
        extra_body: Extra body parameters for OpenAI-compatible providers
        reasoning_effort: OpenAI thinking-model reasoning effort (low/medium/high)
        reasoning_budget: Anthropic reasoning token budget
        safety_settings: Optional Google Gemini safety settings override
    """

    provider: LlmProvider
    """AI Provider to use. Env: ``PARAI_AI_PROVIDER``"""
    model_name: str
    """Model name to use. Env: ``PARAI_MODEL``"""
    fallback_models: list[str] | None = None
    """Fallback models to use if the primary model fails. Only supported by OpenRouter"""
    temperature: float = 0.8
    """The temperature of the model. Increasing the temperature will
    make the model answer more creatively. (Default: 0.8) Env: ``PARAI_TEMPERATURE``"""
    mode: LlmMode = LlmMode.CHAT
    """The mode of the LLM. (Default: LlmMode.CHAT)"""
    streaming: bool = True
    """Whether to stream the results or not. Env: ``PARAI_STREAMING``"""
    base_url: str | None = None
    """Base url the model is hosted under. Env: ``PARAI_AI_BASE_URL``"""
    timeout: int | None = None
    """Timeout in seconds. Env: ``PARAI_TIMEOUT``"""
    user_agent_appid: str | None = None
    """App id to add to user agent for the API request. Can be used for authenticating. Env: ``PARAI_USER_AGENT_APPID``"""
    class_name: str = "LlmConfig"
    """Used for serialization."""
    num_ctx: int | None = None
    """Sets the size of the context window used to generate the
    next token. (Default: 2048) Env: ``PARAI_NUM_CTX``

    Note: this is the Ollama context-window size. For the output token cap on
    other providers (OpenAI/Anthropic/etc. ``max_tokens``) use
    ``max_output_tokens``; setting ``num_ctx`` on a non-Ollama provider is
    deprecated and emits a ``DeprecationWarning`` at build time."""
    max_output_tokens: int | None = None
    """Maximum number of output tokens for providers that expose a ``max_tokens``
    cap (OpenAI, Anthropic ``max_tokens_to_sample``, Groq, XAI, OpenRouter,
    Deepseek, Gemini, Bedrock, Mistral, LiteLLM, Azure). Distinct from
    ``num_ctx`` (Ollama's context window). Env: ``PARAI_MAX_OUTPUT_TOKENS``"""
    num_predict: int | None = None
    """Maximum number of tokens to predict when generating text.
    (Default: 128, -1 = infinite generation, -2 = fill context) Env: ``PARAI_NUM_PREDICT``"""
    repeat_last_n: int | None = None
    """Sets how far back for the model to look back to prevent
    repetition. (Default: 64, 0 = disabled, -1 = num_ctx) Env: ``PARAI_REPEAT_LAST_N``"""
    repeat_penalty: float | None = None
    """Sets how strongly to penalize repetitions. A higher value (e.g., 1.5)
    will penalize repetitions more strongly, while a lower value (e.g., 0.9)
    will be more lenient. (Default: 1.1) Env: ``PARAI_REPEAT_PENALTY``"""
    mirostat: int | None = None
    """Enable Mirostat sampling for controlling perplexity.
    (default: 0, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0) Env: ``PARAI_MIROSTAT``"""
    mirostat_eta: float | None = None
    """Influences how quickly the algorithm responds to feedback
    from the generated text. A lower learning rate will result in
    slower adjustments, while a higher learning rate will make
    the algorithm more responsive. (Default: 0.1) Env: ``PARAI_MIROSTAT_ETA``"""
    mirostat_tau: float | None = None
    """Controls the balance between coherence and diversity
    of the output. A lower value will result in more focused and
    coherent text. (Default: 5.0) Env: ``PARAI_MIROSTAT_TAU``"""
    tfs_z: float | None = None
    """Tail free sampling is used to reduce the impact of less probable
    tokens from the output. A higher value (e.g., 2.0) will reduce the
    impact more, while a value of 1.0 disables this setting. (default: 1) Env: ``PARAI_TFS_Z``"""
    top_k: int | None = None
    """Reduces the probability of generating nonsense. A higher value (e.g. 100)
    will give more diverse answers, while a lower value (e.g. 10)
    will be more conservative. (Default: 40) Env: ``PARAI_TOP_K``"""
    top_p: float | None = None
    """Works together with top-k. A higher value (e.g., 0.95) will lead
    to more diverse text, while a lower value (e.g., 0.5) will
    generate more focused and conservative text. (Default: 0.9) Env: ``PARAI_TOP_P``"""
    seed: int | None = None
    """Sets the random number seed to use for generation. Setting this
    to a specific number will make the model generate the same text for
    the same prompt. Env: ``PARAI_SEED``"""
    env_prefix: str = "PARAI"
    """Prefix to use for environment variables"""
    format: Literal["", "json"] = ""
    """Ollama output format. Valid options are empty string (default) and 'json'"""
    extra_body: dict[str, Any] | None = None
    """Extra body parameters to send with the API request. Only used by OpenAI compatible providers"""
    reasoning_effort: ReasoningEffort | None = None
    """OpenAI thinking model reasoning effort. Env: ``PARAI_REASONING_EFFORT``"""
    reasoning_budget: int | None = None
    """Reasoning token budget for Anthropic. Env: ``PARAI_REASONING_BUDGET``"""
    safety_settings: dict | None = None
    """Optional Google Gemini safety settings (e.g. ``{HarmCategory: HarmBlockThreshold}``).
    When ``None`` (default) the provider's standard safety thresholds apply. Pass an explicit
    mapping only when you need to override the defaults (e.g. BLOCK_NONE for trusted inputs)."""

    def to_json(self) -> dict:
        """Converts the configuration to a JSON-serializable dictionary.

        Returns:
            dict: A dictionary containing all configuration parameters,
                suitable for JSON serialization
        """
        # ``dataclasses.asdict`` is the single source of truth for the field
        # set: adding a field to the dataclass now flows through serialization
        # automatically instead of requiring a hand-maintained entry here (was
        # ARC-007/QA-008). Enum fields are preserved as enum objects exactly as
        # the previous hand-listed dict did (callers and from_json rely on this).
        return {
            "class_name": self.__class__.__name__,
            **dataclasses.asdict(self),
        }

    @classmethod
    def from_json(cls, data: dict) -> LlmConfig:
        """Creates an LlmConfig instance from JSON data.

        Args:
            data (dict): Dictionary containing configuration parameters

        Returns:
            LlmConfig: A new instance initialized with the provided data

        Raises:
            ValueError: If the class_name in the data doesn't match 'LlmConfig', or if
                the required ``provider`` field is missing.
        """
        if "class_name" in data and data["class_name"] != "LlmConfig":
            raise ValueError(f"Invalid config class: {data['class_name']}")
        class_fields = {f.name for f in fields(cls)}
        allowed_data = {k: v for k, v in data.items() if k in class_fields}
        if "provider" not in allowed_data:
            raise ValueError("Config data is missing required field 'provider'")
        if not isinstance(allowed_data["provider"], LlmProvider):
            allowed_data["provider"] = provider_name_to_enum(allowed_data["provider"])
        # ``mode`` has a dataclass default; only coerce when present so a partial
        # dict (no "mode") still constructs successfully (QA-005).
        if "mode" in allowed_data and not isinstance(allowed_data["mode"], LlmMode):
            allowed_data["mode"] = LlmMode(allowed_data["mode"])

        return LlmConfig(**allowed_data)

    def clone(self) -> LlmConfig:
        """Creates a deep copy of the current LlmConfig instance.

        Returns:
            LlmConfig: A new instance with identical configuration parameters
        """
        # ``dataclasses.replace`` is the single source of truth for the field
        # set (was ARC-007/QA-008). The mutable container fields are deep-copied
        # explicitly so the clone is fully independent of the original
        # (``replace`` only shallow-copies them).
        return dataclasses.replace(
            self,
            fallback_models=copy.deepcopy(self.fallback_models),
            extra_body=copy.deepcopy(self.extra_body),
            safety_settings=copy.deepcopy(self.safety_settings),
        )

    def gen_runnable_config(self) -> RunnableConfig:
        """Generate a RunnableConfig with a unique config_id for tracking.

        Creates a UUID-based config_id that links this invocation to the
        LlmConfig instance via LlmRunManager. The config_id is stored in
        both metadata and tags for retrieval.

        Returns:
            RunnableConfig with metadata (all config fields + config_id)
            and tags for provider/model identification.
        """
        config_id = str(uuid.uuid4())
        return RunnableConfig(
            metadata=self.to_json() | {"config_id": config_id},
            tags=[f"config_id={config_id}", f"provider={self.provider.value}", f"model={self.model_name}"],
        )

    def _build_ollama_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build an Ollama LLM instance.

        Handles ``LlmProvider.OLLAMA``. Supports all three modes: BASE
        (``OllamaLLM``), CHAT (``ChatOllama``), and EMBEDDINGS
        (``OllamaEmbeddings``). Reads ``OLLAMA_HOST`` env var for the
        server URL. Supports basic auth extracted from the URL and all
        Ollama-specific sampling parameters (mirostat, tfs_z, etc.).
        """
        if self.provider != LlmProvider.OLLAMA:
            raise ValueError(f"LLM provider is '{self.provider.value}' but OLLAMA requested.")

        from langchain_ollama import ChatOllama, OllamaEmbeddings, OllamaLLM

        # Read OLLAMA_HOST at use time so post-import load_dotenv() is honored
        # (ARC-023). The module-level OLLAMA_HOST constant and the provider
        # table entry (both import-time captures) remain as fallbacks.
        url = self.base_url or os.environ.get("OLLAMA_HOST") or OLLAMA_HOST or provider_base_urls[self.provider]
        if not url:
            raise ValueError("Could not determine OLLAMA URL")
        clean_url, auth = extract_url_auth(url)
        client_kwargs: dict[str, Any] = {"timeout": self.timeout}
        if auth:
            client_kwargs["auth"] = auth

        if self.mode == LlmMode.BASE:
            return OllamaLLM(
                model=self.model_name,
                temperature=self.temperature,
                base_url=clean_url,
                client_kwargs=client_kwargs,
                num_ctx=self.num_ctx or None,
                num_predict=self.num_predict,
                repeat_last_n=self.repeat_last_n,
                repeat_penalty=self.repeat_penalty,
                mirostat=self.mirostat,
                mirostat_eta=self.mirostat_eta,
                mirostat_tau=self.mirostat_tau,
                tfs_z=self.tfs_z,
                top_k=self.top_k,
                top_p=self.top_p,
                format=self.format,
            )
        if self.mode == LlmMode.CHAT:
            return ChatOllama(
                model=self.model_name,
                temperature=self.temperature,
                base_url=clean_url,
                client_kwargs=client_kwargs,
                num_ctx=self.num_ctx or None,
                num_predict=self.num_predict,
                repeat_last_n=self.repeat_last_n,
                repeat_penalty=self.repeat_penalty,
                mirostat=self.mirostat,
                mirostat_eta=self.mirostat_eta,
                mirostat_tau=self.mirostat_tau,
                tfs_z=self.tfs_z,
                top_k=self.top_k,
                top_p=self.top_p,
                seed=self.seed,
                disable_streaming=not self.streaming,
                format=self.format,
            )
        if self.mode == LlmMode.EMBEDDINGS:
            return OllamaEmbeddings(
                base_url=clean_url,
                client_kwargs=client_kwargs,
                model=self.model_name,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_openai_compat_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build an OpenAI-compatible LLM instance.

        Handles ``LlmProvider.OPENAI``, ``LlmProvider.GITHUB``,
        ``LlmProvider.LLAMACPP``, and ``LlmProvider.AZURE``. Supports
        BASE, CHAT, and EMBEDDINGS modes. Azure uses the
        ``AZURE_API_VERSION`` constant and ``AZURE_OPENAI_API_KEY`` (falls
        back to ``OPENAI_API_KEY``). GitHub uses ``GITHUB_TOKEN``.
        Supports ``reasoning_effort`` for o1/o3 thinking models (temperature
        is forced to 1 by the calling build method).
        """
        if self.provider not in [LlmProvider.OPENAI, LlmProvider.GITHUB, LlmProvider.LLAMACPP, LlmProvider.AZURE]:
            raise ValueError(f"LLM provider is '{self.provider.value}' but OPENAI requested.")
        if self.provider == LlmProvider.GITHUB:
            if not self.base_url or self.base_url == provider_base_urls[LlmProvider.GITHUB]:
                raise ValueError(
                    "GitHub Models retired on July 30, 2026; select another provider or an explicit compatible endpoint."
                )
            api_key = SecretStr(os.environ.get(provider_env_key_names[LlmProvider.GITHUB], ""))
        elif self.provider == LlmProvider.AZURE:
            api_key = SecretStr(
                os.environ.get(
                    provider_env_key_names[LlmProvider.AZURE],
                    os.environ.get(provider_env_key_names[LlmProvider.OPENAI], ""),
                )
            )
        else:
            api_key = SecretStr(os.environ.get(provider_env_key_names[LlmProvider.OPENAI], ""))

        if self.provider == LlmProvider.AZURE:
            if self.mode == LlmMode.BASE:
                from langchain_openai import AzureOpenAI

                return AzureOpenAI(
                    api_key=api_key,
                    azure_deployment=self.model_name,
                    api_version=AZURE_API_VERSION,
                    extra_body=self.extra_body,
                    temperature=self.temperature,
                    streaming=self.streaming,
                    azure_endpoint=self.base_url,
                    timeout=self.timeout,
                    frequency_penalty=self.repeat_penalty or 0,
                    top_p=self.top_p or 1,
                    seed=self.seed,
                    max_tokens=self.max_output_tokens or -1,
                )
            if self.mode == LlmMode.CHAT:
                from langchain_openai import AzureChatOpenAI

                return AzureChatOpenAI(
                    api_key=api_key,
                    azure_deployment=self.model_name,
                    api_version=AZURE_API_VERSION,
                    extra_body=self.extra_body,
                    temperature=self.temperature,
                    stream_usage=True,
                    streaming=self.streaming,
                    azure_endpoint=self.base_url,
                    timeout=self.timeout,
                    top_p=self.top_p,
                    seed=self.seed,
                    max_tokens=self.max_output_tokens,  # type: ignore[reportCallIssue]
                    disable_streaming=not self.streaming,
                    reasoning_effort=self.reasoning_effort,
                )
            if self.mode == LlmMode.EMBEDDINGS:
                from langchain_openai import AzureOpenAIEmbeddings

                return AzureOpenAIEmbeddings(
                    api_key=api_key,
                    azure_deployment=self.model_name,
                    api_version=AZURE_API_VERSION,
                    azure_endpoint=self.base_url,
                    timeout=self.timeout,
                )

        else:
            if self.mode == LlmMode.BASE:
                if self.provider == LlmProvider.OPENAI and self.model_name.lower() in _OPENAI_RESPONSES_MODELS:
                    raise ValueError(
                        f"{self.model_name} requires Chat mode; the legacy completions endpoint is unsupported."
                    )
                from langchain_openai import OpenAI

                return OpenAI(
                    api_key=api_key,
                    model=self.model_name,
                    extra_body=self.extra_body,
                    temperature=self.temperature,
                    streaming=self.streaming,
                    base_url=self.base_url,
                    timeout=self.timeout,
                    frequency_penalty=self.repeat_penalty or 0,
                    top_p=self.top_p or 1,
                    seed=self.seed,
                    max_tokens=self.max_output_tokens or -1,
                )
            if self.mode == LlmMode.CHAT:
                from langchain_openai import ChatOpenAI

                if self.provider == LlmProvider.OPENAI and self.model_name.lower() in _OPENAI_RESPONSES_MODELS:
                    # These recent OpenAI models use Responses for tool calling.
                    # Keep the legacy LangChain message shape for CLI consumers.
                    return ChatOpenAI(
                        api_key=api_key,
                        model=self.model_name,
                        extra_body=self.extra_body,
                        stream_usage=True,
                        streaming=self.streaming,
                        base_url=self.base_url,
                        timeout=self.timeout,
                        max_tokens=self.max_output_tokens,  # type: ignore[reportCallIssue]
                        disable_streaming=not self.streaming,
                        reasoning_effort=self.reasoning_effort,
                        use_responses_api=True,
                        output_version="v0",
                        store=False,
                    )

                return ChatOpenAI(
                    api_key=api_key,
                    model=self.model_name,
                    extra_body=self.extra_body,
                    temperature=self.temperature,
                    stream_usage=True,
                    streaming=self.streaming,
                    base_url=self.base_url,
                    timeout=self.timeout,
                    top_p=self.top_p,
                    seed=self.seed,
                    max_tokens=self.max_output_tokens,  # type: ignore[reportCallIssue]
                    disable_streaming=not self.streaming,
                    reasoning_effort=self.reasoning_effort,
                )
            if self.mode == LlmMode.EMBEDDINGS:
                from langchain_openai import OpenAIEmbeddings

                return OpenAIEmbeddings(
                    api_key=api_key,
                    model=self.model_name,
                    base_url=self.base_url,
                    timeout=self.timeout,
                )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_litellm_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build a LiteLLM LLM instance.

        Handles ``LlmProvider.LITELLM``. Only supports CHAT mode
        (BASE and EMBEDDINGS raise ``ValueError``). Uses
        ``ChatLiteLLM`` from ``langchain_litellm``.
        """
        if self.provider not in [LlmProvider.LITELLM]:
            raise ValueError(f"LLM provider is '{self.provider.value}' but LITELLM requested.")
        if self.mode in (LlmMode.BASE, LlmMode.EMBEDDINGS):
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        if self.mode == LlmMode.CHAT:
            from langchain_litellm import ChatLiteLLM

            return ChatLiteLLM(
                model=self.model_name,
                extra_body=self.extra_body,  # type: ignore[reportCallIssue]
                temperature=self.temperature,
                stream_usage=True,  # type: ignore[reportCallIssue]
                streaming=self.streaming,
                base_url=self.base_url,  # type: ignore[reportCallIssue]
                timeout=self.timeout,  # type: ignore[reportCallIssue]
                top_p=self.top_p,
                seed=self.seed,  # type: ignore[reportCallIssue]
                max_tokens=self.max_output_tokens,
                disable_streaming=not self.streaming,
            )
        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_groq_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build a Groq LLM instance.

        Handles ``LlmProvider.GROQ``. Only supports CHAT mode (BASE and
        EMBEDDINGS raise ``ValueError``). Reads ``GROQ_API_KEY`` env var.
        """
        if self.provider != LlmProvider.GROQ:
            raise ValueError(f"LLM provider is '{self.provider.value}' but GROQ requested.")

        if self.mode == LlmMode.BASE:
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        if self.mode == LlmMode.CHAT:
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=self.model_name,
                temperature=self.temperature,
                base_url=self.base_url,
                timeout=self.timeout,
                streaming=self.streaming,
                max_tokens=self.max_output_tokens,
                disable_streaming=not self.streaming,
            )
        if self.mode == LlmMode.EMBEDDINGS:
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_xai_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build an XAI (Grok) LLM instance.

        Handles ``LlmProvider.XAI``. Only supports CHAT mode (BASE and
        EMBEDDINGS raise ``ValueError``). Reads ``XAI_API_KEY`` env var.
        Supports ``extra_body`` for provider-specific parameters.
        """
        if self.provider != LlmProvider.XAI:
            raise ValueError(f"LLM provider is '{self.provider.value}' but XAI requested.")
        if self.mode in (LlmMode.BASE, LlmMode.EMBEDDINGS):
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        if self.mode == LlmMode.CHAT:
            from langchain_xai import ChatXAI

            return ChatXAI(
                model=self.model_name,
                temperature=self.temperature,
                timeout=self.timeout,
                streaming=self.streaming,
                max_tokens=self.max_output_tokens,
                disable_streaming=not self.streaming,
                extra_body=self.extra_body,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_openrouter_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build an OpenRouter LLM instance.

        Handles ``LlmProvider.OPENROUTER``. Only supports CHAT mode.
        Reads ``OPENROUTER_API_KEY`` env var. Uses ``ChatOpenAI`` with
        the OpenRouter base URL. Supports ``fallback_models`` via
        ``extra_body["models"]`` and ``reasoning_effort``.
        """
        if self.provider != LlmProvider.OPENROUTER:
            raise ValueError(f"LLM provider is '{self.provider.value}' but OPENROUTER requested.")
        if self.mode in (LlmMode.BASE, LlmMode.EMBEDDINGS):
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        api_key = SecretStr(os.environ.get(provider_env_key_names[LlmProvider.OPENROUTER], ""))
        if self.fallback_models:
            if not self.extra_body:
                self.extra_body = {}
            self.extra_body = self.extra_body | {"models": self.fallback_models}

        if self.mode == LlmMode.CHAT:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                api_key=api_key,
                model=self.model_name,
                extra_body=self.extra_body,
                temperature=self.temperature,
                stream_usage=True,
                streaming=self.streaming,
                base_url=self.base_url,
                timeout=self.timeout,
                top_p=self.top_p,
                seed=self.seed,
                max_tokens=self.max_output_tokens,  # type: ignore[reportCallIssue]
                disable_streaming=not self.streaming,
                reasoning_effort=self.reasoning_effort,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_deepseek_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build a Deepseek LLM instance.

        Handles ``LlmProvider.DEEPSEEK``. Only supports CHAT mode (BASE
        and EMBEDDINGS raise ``ValueError``). Reads ``DEEPSEEK_API_KEY``
        env var. Supports ``extra_body`` for provider-specific parameters.
        """
        if self.provider != LlmProvider.DEEPSEEK:
            raise ValueError(f"LLM provider is '{self.provider.value}' but DEEPSEEK requested.")
        if self.mode in (LlmMode.BASE, LlmMode.EMBEDDINGS):
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        if self.mode == LlmMode.CHAT:
            from langchain_deepseek import ChatDeepSeek

            extra_body = self.extra_body
            if self.model_name == "deepseek-flash":
                extra_body = {"thinking": {"type": "disabled"}} | (extra_body or {})
            return ChatDeepSeek(
                model=self.model_name,
                temperature=self.temperature,
                timeout=self.timeout,
                streaming=self.streaming,
                max_tokens=self.max_output_tokens,
                disable_streaming=not self.streaming,
                extra_body=extra_body,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_anthropic_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build an Anthropic LLM instance.

        Handles ``LlmProvider.ANTHROPIC``. Only supports CHAT mode (BASE
        and EMBEDDINGS raise ``ValueError``). Reads ``ANTHROPIC_API_KEY``
        env var. Supports ``reasoning_budget`` for extended thinking
        (minimum 1024 tokens; forces temperature to 1 when enabled and
        auto-sizes ``max_output_tokens`` to 2x the budget if not set).
        """
        if self.provider != LlmProvider.ANTHROPIC:
            raise ValueError(f"LLM provider is '{self.provider.value}' but ANTHROPIC requested.")

        if self.mode in (LlmMode.BASE, LlmMode.EMBEDDINGS):
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        if self.mode == LlmMode.CHAT:
            from langchain_anthropic import ChatAnthropic

            if self.reasoning_budget:
                if self.reasoning_budget < 1024:
                    raise ValueError("Reasoning budget must be at least 1024 tokens")
                # ARC-006: the reasoning budget sizes the *output* cap, which is
                # now ``max_output_tokens`` (previously conflated with ``num_ctx``).
                if not self.max_output_tokens:
                    self.max_output_tokens = self.reasoning_budget * 2
            if self.model_name in {"claude-sonnet-5-5", "claude-haiku-5-5"}:
                if self.reasoning_budget:
                    warnings.warn(
                        "Claude 5.5 uses adaptive thinking, not a fixed reasoning_budget; max_output_tokens limits the total.",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                thinking_type = (
                    "adaptive"
                    if self.reasoning_budget
                    else ("between_tools" if self.model_name == "claude-sonnet-5-5" else "disabled")
                )
                return ChatAnthropic(
                    model=self.model_name,  # type: ignore[reportCallIssue]
                    streaming=self.streaming,
                    timeout=self.timeout,
                    max_tokens_to_sample=self.max_output_tokens or 2048,
                    disable_streaming=not self.streaming,
                    thinking={"type": thinking_type},
                    effort="medium" if self.reasoning_budget else "low",
                )
            return ChatAnthropic(  # type: ignore[reportCallIssue]
                model=self.model_name,  # type: ignore[reportCallIssue]
                temperature=self.temperature if not self.reasoning_budget else 1,
                streaming=self.streaming,
                timeout=self.timeout,
                top_k=self.top_k,
                top_p=self.top_p,
                max_tokens_to_sample=self.max_output_tokens or 2048,
                disable_streaming=not self.streaming,
                thinking={"type": "enabled", "budget_tokens": self.reasoning_budget} if self.reasoning_budget else None,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_google_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build a Google Gemini LLM instance.

        Handles ``LlmProvider.GEMINI``. Supports BASE
        (``GoogleGenerativeAI``), CHAT (``ChatGoogleGenerativeAI``),
        and EMBEDDINGS (``GoogleGenerativeAIEmbeddings``). Reads
        ``GOOGLE_API_KEY`` env var. Safety settings default to the
        provider's standard thresholds; pass ``safety_settings`` on the
        config to override (e.g. BLOCK_NONE for trusted inputs only).
        """

        if self.provider != LlmProvider.GEMINI:
            raise ValueError(f"LLM provider is '{self.provider.value}' but GOOGLE requested.")

        if self.mode == LlmMode.BASE:
            from langchain_google_genai import GoogleGenerativeAI

            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "temperature": self.temperature,
                "timeout": self.timeout,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "max_tokens": self.max_output_tokens,
            }
            if self.safety_settings is not None:
                kwargs["safety_settings"] = self.safety_settings
            return GoogleGenerativeAI(**kwargs)
        if self.mode == LlmMode.CHAT:
            from langchain_google_genai import ChatGoogleGenerativeAI

            kwargs = {
                "model": self.model_name,
                "temperature": self.temperature,
                "timeout": self.timeout,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "max_tokens": self.max_output_tokens,
                "disable_streaming": not self.streaming,
            }
            if self.safety_settings is not None:
                kwargs["safety_settings"] = self.safety_settings
            return ChatGoogleGenerativeAI(**kwargs)
        if self.mode == LlmMode.EMBEDDINGS:
            from langchain_google_genai import (
                GoogleGenerativeAIEmbeddings,
            )

            return GoogleGenerativeAIEmbeddings(
                model=self.model_name,
                request_options={"timeout": self.timeout},
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_bedrock_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build an AWS Bedrock LLM instance.

        Handles ``LlmProvider.BEDROCK``. Supports BASE (``BedrockLLM``),
        CHAT (``ChatBedrockConverse``), and EMBEDDINGS
        (``BedrockEmbeddings``, defaults to ``amazon.titan-embed-text-v1``).
        Reads ``AWS_PROFILE``, ``AWS_ACCESS_KEY_ID``,
        ``AWS_SECRET_ACCESS_KEY``, ``AWS_SESSION_TOKEN``, and
        ``AWS_REGION`` (defaults to ``us-east-1``) env vars. Passes
        ``user_agent_appid`` to the boto3 client config.
        """
        if self.provider != LlmProvider.BEDROCK:
            raise ValueError(f"LLM provider is '{self.provider.value}' but BEDROCK requested.")
        import boto3
        from botocore.config import Config

        session = boto3.Session(
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
            profile_name=os.environ.get("AWS_PROFILE"),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
            aws_session_token=os.environ.get("AWS_SESSION_TOKEN"),
        )
        config = Config(connect_timeout=self.timeout, read_timeout=self.timeout, user_agent_appid=self.user_agent_appid)
        bedrock_client = session.client(
            "bedrock-runtime",
            config=config,
            endpoint_url=self.base_url,
        )

        claude_55 = self.model_name.endswith(("anthropic.claude-sonnet-5-5", "anthropic.claude-haiku-5-5"))
        if self.mode == LlmMode.BASE:
            from langchain_aws import BedrockLLM

            return BedrockLLM(
                client=bedrock_client,
                model=self.model_name,
                endpoint_url=self.base_url,
                temperature=None if claude_55 else self.temperature,
                max_tokens=self.max_output_tokens,
                streaming=self.streaming,
            )
        if self.mode == LlmMode.CHAT:
            from langchain_aws import ChatBedrockConverse

            return ChatBedrockConverse(
                client=bedrock_client,
                model=self.model_name,
                endpoint_url=self.base_url,  # type: ignore[reportCallIssue]
                temperature=None if claude_55 else self.temperature,
                max_tokens=self.max_output_tokens or None,
                top_p=None if claude_55 else self.top_p,
                disable_streaming=not self.streaming,
            )
        if self.mode == LlmMode.EMBEDDINGS:
            from langchain_aws import BedrockEmbeddings

            return BedrockEmbeddings(
                client=bedrock_client,
                model_id=self.model_name or "amazon.titan-embed-text-v1",
                endpoint_url=self.base_url,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_mistral_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build a Mistral LLM instance.

        Handles ``LlmProvider.MISTRAL``. Supports CHAT
        (``ChatMistralAI``) and EMBEDDINGS (``MistralAIEmbeddings``);
        BASE raises ``ValueError``. Reads ``MISTRAL_API_KEY`` env var.
        Defaults timeout to 10 seconds if not set.
        """

        if self.provider != LlmProvider.MISTRAL:
            raise ValueError(f"LLM provider is '{self.provider.value}' but MISTRAL requested.")

        if self.mode == LlmMode.BASE:
            raise ValueError(f"{self.provider.value} provider does not support mode {self.mode.value}")

        if self.mode == LlmMode.CHAT:
            from langchain_mistralai import ChatMistralAI

            return ChatMistralAI(
                model=self.model_name,  # type: ignore[reportCallIssue]
                temperature=self.temperature,
                timeout=self.timeout if self.timeout is not None else 10,
                top_p=self.top_p if self.top_p is not None else 1,
                max_tokens=self.max_output_tokens or None,
                disable_streaming=not self.streaming,
            )
        if self.mode == LlmMode.EMBEDDINGS:
            from langchain_mistralai import MistralAIEmbeddings

            return MistralAIEmbeddings(
                model=self.model_name,
                timeout=self.timeout if self.timeout is not None else 10,
            )

        raise ValueError(f"Invalid LLM mode '{self.mode.value}'")

    def _build_llm(self) -> BaseLanguageModel | BaseChatModel | Embeddings:
        """Build the LLM by dispatching to the provider-specific builder.

        Computes the effective ``base_url`` (provider default when unset) and
        builds on a shallow copy so that provider builders which historically
        mutated ``base_url``/``extra_body``/``num_ctx`` cannot corrupt this
        config instance. ``_build_llm`` is therefore pure: it does not mutate
        ``self`` regardless of whether the caller cloned first (was ARC-007).

        Dispatch is table-driven via ``_PROVIDER_BUILDERS`` so adding a provider
        means registering a builder rather than editing this if-chain.
        """
        if not isinstance(self.provider, LlmProvider):
            raise ValueError(f"Invalid LLM provider '{self.provider}'")
        builder = _PROVIDER_BUILDERS.get(self.provider)
        if builder is None:
            raise ValueError(f"Invalid LLM provider '{self.provider.value}' or mode '{self.mode.value}'")
        # Resolve the effective base_url and build on a shallow copy so ``self``
        # is never mutated. Builders that historically reassigned
        # ``base_url``/``extra_body``/``num_ctx`` now rebind fields on the copy,
        # leaving the caller's config untouched (was ARC-007).
        #
        # Ollama's base URL is resolved from OLLAMA_HOST at use time (ARC-023),
        # so do not pre-fill it from the import-time provider table here — the
        # ollama builder reads the env var fresh to honor ``load_dotenv()`` calls
        # made after import (the common pattern in ``__main__.py``).
        if self.provider == LlmProvider.OLLAMA:
            effective_base_url = self.base_url
        else:
            effective_base_url = self.base_url or provider_base_urls.get(self.provider)
        overrides: dict[str, Any] = {"base_url": effective_base_url}
        # Deprecation shim (ARC-006): ``num_ctx`` historically doubled as the
        # output token cap on non-Ollama providers. If a caller set ``num_ctx``
        # on a non-Ollama provider without the new ``max_output_tokens``, carry
        # the value across (with a warning) so existing configs keep working for
        # one release. Ollama continues to use ``num_ctx`` as its context window.
        if self.provider != LlmProvider.OLLAMA and self.max_output_tokens is None and self.num_ctx is not None:
            warnings.warn(
                "num_ctx is deprecated for the output token cap on non-Ollama providers; "
                "use max_output_tokens instead. num_ctx now controls only Ollama's context window.",
                DeprecationWarning,
                stacklevel=2,
            )
            overrides["max_output_tokens"] = self.num_ctx
        cfg = dataclasses.replace(self, **overrides)
        # Dispatch by name through the instance so tests/monkeypatches that
        # replace the class-level builder method are honored (a captured
        # function reference would bypass such patches).
        return getattr(cfg, builder.__name__)()

    def build_llm_model(self) -> BaseLanguageModel:
        """Build the LLM model."""
        cfg = self.clone()
        if _is_reasoning_model(cfg.model_name):
            cfg.temperature = 1
        else:
            cfg.reasoning_effort = None
        llm = cfg._build_llm()
        if not isinstance(llm, BaseLanguageModel):
            raise ValueError(f"Invalid LLM type returned for base mode from provider '{cfg.provider.value}'")
        config = cfg.gen_runnable_config()
        # ARC-010: do NOT overwrite llm.name with the config_id. Correlation
        # between this build and its RunnableConfig flows through the config_id
        # stored in RunnableConfig metadata + tags (see gen_runnable_config) and
        # the llm_run_manager registry. Callers that need the RunnableConfig
        # retrieve it via llm_run_manager.get_runnable_config_by_* , not llm.name.
        llm_run_manager.register_id(config, cfg)
        return llm

    def build_chat_model(self) -> BaseChatModel:
        """Build the chat model."""
        cfg = self.clone()
        if _is_reasoning_model(cfg.model_name):
            cfg.temperature = 1
            if not (cfg.provider == LlmProvider.OPENAI and cfg.model_name.lower() in _OPENAI_RESPONSES_MODELS):
                cfg.streaming = False
        else:
            cfg.reasoning_effort = None

        llm = cfg._build_llm()
        if not isinstance(llm, BaseChatModel):
            raise ValueError(f"Invalid LLM type returned for chat mode from provider '{cfg.provider.value}'")
        config = cfg.gen_runnable_config()
        # ARC-010: see build_llm_model — correlation is via RunnableConfig
        # metadata + tags, not llm.name.
        llm_run_manager.register_id(config, cfg)
        return llm

    def build_embeddings(self) -> Embeddings:
        """Build the embeddings."""
        cfg = self.clone()
        cfg.reasoning_effort = None
        llm = cfg._build_llm()
        if not isinstance(llm, Embeddings):
            raise ValueError(f"LLM mode '{cfg.mode.value}' does not support embeddings.")
        return llm

    def is_api_key_set(self) -> bool:
        """Check if API key is set for the provider."""
        return is_provider_api_key_set(self.provider)

    def set_env(self) -> LlmConfig:
        """Update environment variables to match the LLM configuration."""
        os.environ[f"{self.env_prefix}_AI_PROVIDER"] = self.provider.value
        os.environ[f"{self.env_prefix}_MODEL"] = self.model_name
        if self.base_url:
            os.environ[f"{self.env_prefix}_AI_BASE_URL"] = self.base_url
        os.environ[f"{self.env_prefix}_TEMPERATURE"] = str(self.temperature)
        if self.user_agent_appid:
            os.environ[f"{self.env_prefix}_USER_AGENT_APPID"] = self.user_agent_appid
        os.environ[f"{self.env_prefix}_STREAMING"] = str(self.streaming)
        if self.num_ctx is not None:
            os.environ[f"{self.env_prefix}_NUM_CTX"] = str(self.num_ctx)
        # Uniform numeric fields are driven from the shared _ENV_NUMERIC_FIELDS
        # table so set_env and llm_config_from_env cannot drift (ARC-017).
        for suffix, field_name, _ in _ENV_NUMERIC_FIELDS:
            value = getattr(self, field_name)
            if value is not None:
                os.environ[f"{self.env_prefix}_{suffix}"] = str(value)
        if self.reasoning_effort is not None:
            os.environ[f"{self.env_prefix}_REASONING_EFFORT"] = str(self.reasoning_effort)
        if self.reasoning_budget is not None:
            os.environ[f"{self.env_prefix}_REASONING_BUDGET"] = str(self.reasoning_budget)

        return self


# --- Builder registry (ARC-007) -------------------------------------------
# Dispatch table from provider to its builder method. Adding a provider now
# means registering a builder here rather than editing the ``_build_llm``
# if-chain. ``LlmConfig._build_llm`` looks up the builder and invokes it on a
# shallow copy of the config (so the builder cannot mutate the caller's config).
_PROVIDER_BUILDERS: dict[LlmProvider, Callable[[LlmConfig], BaseLanguageModel | BaseChatModel | Embeddings]] = {
    LlmProvider.OLLAMA: LlmConfig._build_ollama_llm,
    LlmProvider.OPENAI: LlmConfig._build_openai_compat_llm,
    LlmProvider.AZURE: LlmConfig._build_openai_compat_llm,
    LlmProvider.GITHUB: LlmConfig._build_openai_compat_llm,
    LlmProvider.LLAMACPP: LlmConfig._build_openai_compat_llm,
    LlmProvider.GROQ: LlmConfig._build_groq_llm,
    LlmProvider.DEEPSEEK: LlmConfig._build_deepseek_llm,
    LlmProvider.OPENROUTER: LlmConfig._build_openrouter_llm,
    LlmProvider.XAI: LlmConfig._build_xai_llm,
    LlmProvider.ANTHROPIC: LlmConfig._build_anthropic_llm,
    LlmProvider.GEMINI: LlmConfig._build_google_llm,
    LlmProvider.BEDROCK: LlmConfig._build_bedrock_llm,
    LlmProvider.MISTRAL: LlmConfig._build_mistral_llm,
    LlmProvider.LITELLM: LlmConfig._build_litellm_llm,
}

# --- Table-driven env serialization (ARC-017) -----------------------------
# ``(env suffix, field name, parser)`` for the numeric env-backed fields that
# share uniform two-way semantics: parse from env when present (else leave
# unset), and write to env only when the field is not None. This is the single
# source of truth shared by ``LlmConfig.set_env`` and
# ``llm_utils.llm_config_from_env``, so the two directions cannot drift.
#
# Fields with non-uniform semantics are intentionally excluded and handled
# explicitly: provider/model/base_url/streaming/temperature (required, default,
# or truthy-gated), num_ctx (>=0 clamp), reasoning_effort (validated enum), and
# reasoning_budget (0 -> None coercion).
_ENV_NUMERIC_FIELDS: tuple[tuple[str, str, type], ...] = (
    ("MAX_OUTPUT_TOKENS", "max_output_tokens", int),
    ("NUM_PREDICT", "num_predict", int),
    ("REPEAT_LAST_N", "repeat_last_n", int),
    ("MIROSTAT", "mirostat", int),
    ("TOP_K", "top_k", int),
    ("SEED", "seed", int),
    ("TIMEOUT", "timeout", int),
    ("REPEAT_PENALTY", "repeat_penalty", float),
    ("MIROSTAT_ETA", "mirostat_eta", float),
    ("MIROSTAT_TAU", "mirostat_tau", float),
    ("TFS_Z", "tfs_z", float),
    ("TOP_P", "top_p", float),
)

# Prefixes of OpenAI reasoning models that take ``reasoning_effort`` and require
# ``temperature=1``. The inline ``startswith`` chain was duplicated across
# ``build_llm_model`` and ``build_chat_model`` and missed ``gpt-5``/``gpt-5-mini``
# (no dot) and ``o4-mini``, which the old check wrongly excluded (QA-009).
# Luna is also a reasoning model; its dedicated Responses builder omits
# incompatible sampling settings and supports streaming.
_OPENAI_RESPONSES_MODELS = frozenset({OPENAI_LUNA_MODEL, OPENAI_TERRA_MODEL, "gpt-6.2-sol"})
_REASONING_MODEL_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5")


def _is_reasoning_model(model_name: str) -> bool:
    """Return True if ``model_name`` is an OpenAI reasoning-family model."""
    name = model_name.lower()
    return name in _OPENAI_RESPONSES_MODELS or any(name.startswith(prefix) for prefix in _REASONING_MODEL_PREFIXES)


class LlmRunManager:
    """Manages and tracks Language Learning Model (LLM) configurations and runs.

    This class provides thread-safe tracking of LLM configurations and their associated
    run identifiers. It maintains a mapping between configuration IDs and their
    corresponding LLM configurations, allowing for runtime lookup and management of
    LLM instances. The manager ensures proper synchronization when accessing shared
    configuration data across multiple threads.

    The class implements a singleton pattern to maintain a global state of LLM
    configurations throughout the application lifecycle.

    Attributes:
        _lock (threading.Lock): Thread synchronization lock for thread-safe access
            to shared configuration data.
        _id_to_config (dict[str, tuple[RunnableConfig, LlmConfig]]): Thread-safe mapping
            of configuration IDs to their corresponding configuration pairs. Each pair
            consists of a RunnableConfig and its associated LlmConfig.

    Example:
        >>> config = RunnableConfig(metadata={"config_id": "123"})
        >>> llm_config = LlmConfig(provider=LlmProvider.OPENAI, model_name="gpt-4")
        >>> llm_run_manager.register_id(config, llm_config)
        >>> retrieved_config = llm_run_manager.get_config("123")
    """

    _MAX_ENTRIES: int = 1000

    def __init__(self, max_entries: int = _MAX_ENTRIES) -> None:
        """Initialize the LLM run manager.

        Args:
            max_entries: Maximum number of config entries to retain. Oldest entries
                are evicted when this limit is exceeded.
        """
        self._lock: threading.Lock = threading.Lock()
        self._id_to_config: dict[str, tuple[RunnableConfig, LlmConfig]] = {}
        self._max_entries = max_entries

    def register_id(self, config: RunnableConfig, llm_config: LlmConfig) -> None:
        """Registers a configuration pair with a unique identifier.

        Args:
            config (RunnableConfig): The runnable configuration to register
            llm_config (LlmConfig): The associated LLM configuration

        Raises:
            ValueError: If the config lacks a config_id in its metadata
        """
        if "metadata" not in config or "config_id" not in config["metadata"]:
            raise ValueError("Runnable config must have a config_id in metadata")
        with self._lock:
            self._id_to_config[config["metadata"]["config_id"]] = (config, llm_config)
            if len(self._id_to_config) > self._max_entries:
                oldest_key = next(iter(self._id_to_config))
                del self._id_to_config[oldest_key]

    def get_config(self, config_id: str) -> tuple[RunnableConfig, LlmConfig] | None:
        """Retrieves the configuration pair associated with a config ID.

        Args:
            config_id (str): The unique identifier of the configuration

        Returns:
            tuple[RunnableConfig, LlmConfig] | None: The configuration pair if found,
                None otherwise
        """
        with self._lock:
            return self._id_to_config.get(config_id)

    def get_runnable_config(self, config_id: str | None) -> RunnableConfig | None:
        """Retrieves a runnable configuration by its unique identifier.

        Args:
            config_id (str | None): The unique identifier of the configuration to retrieve.
                If None, returns None.

        Returns:
            RunnableConfig | None: The runnable configuration if found, None otherwise.

        Thread Safety:
            This method is thread-safe and can be called from multiple threads.
        """
        if not config_id:
            return None
        with self._lock:
            config = self._id_to_config.get(config_id)
            if not config:
                return None
            return config[0]

    def get_runnable_config_by_model(self, model_name: str) -> RunnableConfig | None:
        """Retrieves a runnable configuration by model name.

        Searches through all registered configurations to find the first one
        that matches the specified model name.

        Args:
            model_name (str): The name of the model to search for.

        Returns:
            RunnableConfig | None: The first matching runnable configuration,
                or None if no match is found.

        Thread Safety:
            This method is thread-safe and can be called from multiple threads.
        """
        if not model_name:
            return None
        with self._lock:
            for item in self._id_to_config.values():
                if item[1].model_name == model_name:
                    return item[0]
            return None

    def get_runnable_config_by_llm_config(self, llm_config: LlmConfig | None) -> RunnableConfig | None:
        """Retrieves a runnable configuration matching the provided LLM configuration.

        Searches through all registered configurations to find the first one
        that matches the model name in the provided LLM configuration.

        Args:
            llm_config (LlmConfig): The LLM configuration to match against.

        Returns:
            RunnableConfig | None: The first matching runnable configuration,
                or None if no match is found.

        Thread Safety:
            This method is thread-safe and can be called from multiple threads.
        """
        if not llm_config:
            return None
        with self._lock:
            for item in self._id_to_config.values():
                if item[1].model_name == llm_config.model_name:
                    return item[0]
            return None

    def get_provider_and_model(self, config_id: str | None) -> tuple[str, str] | None:
        """Retrieves the provider and model information for a given run ID.

        Args:
            config_id (str | None): The unique identifier of the configuration

        Returns:
            tuple[str, str] | None: A tuple of (provider, model_name) if found,
                None if the config_id is None or not found
        """
        if not config_id:
            return None
        with self._lock:
            config = self._id_to_config.get(config_id)
            if not config:
                return None
            return config[1].provider, config[1].model_name


llm_run_manager = LlmRunManager()
