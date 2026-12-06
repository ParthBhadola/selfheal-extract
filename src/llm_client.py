"""
One small wrapper around LangChain chat models so the rest of the code never
cares which provider is behind it.

Why a wrapper at all?
- Swapping providers is a config change (LLM_PROVIDER in .env), not a code change.
- Every call comes back as the same LLMResponse with text, tokens and latency,
  which the repair loop logs and the experiments aggregate.
- Tests can pass in LangChain's FakeListChatModel and never touch the network.

Two kinds of "retry" exist in this project. Don't mix them up in the viva:
- max_retries here = network retries (timeouts, 429 rate limits). Same prompt, resent.
- the repair loop (Phase 3) = content retries. New prompt containing the validation errors.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

load_dotenv()

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "mistral": "mistral-small-latest",
    "openai": "gpt-4o-mini",
}

API_KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "openai": "OPENAI_API_KEY",
}

NETWORK_RETRIES = 2


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str


def build_chat_model(
    provider: str, model: Optional[str] = None, temperature: float = 0.0, api_key: Optional[str] = None
) -> BaseChatModel:
    """
    Factory: provider name -> LangChain chat model.
    Imports happen inside each branch, so you only need the package
    for the provider you actually use.
    api_key, if given, is used directly and never written to os.environ
    (on a shared Streamlit server that would leak one visitor's key to the next).
    """
    provider = provider.lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {', '.join(DEFAULT_MODELS)}")

    model = model or DEFAULT_MODELS[provider]
    key_name = API_KEY_ENV[provider]
    api_key = api_key or os.getenv(key_name)
    if not api_key:
        raise RuntimeError(f"{key_name} is not set. Add it to your .env file.")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model, temperature=temperature, google_api_key=api_key, max_retries=NETWORK_RETRIES
        )
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature, api_key=api_key, max_retries=NETWORK_RETRIES)
    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=model, temperature=temperature, api_key=api_key, max_retries=NETWORK_RETRIES)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, temperature=temperature, api_key=api_key, max_retries=NETWORK_RETRIES)


def _content_to_text(content) -> str:
    """
    Most providers return a plain string. Some (newer Gemini versions)
    return a list of parts like [{"type": "text", "text": "..."}]. Flatten both.
    """
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


class LLMClient:
    def __init__(self, chat_model: BaseChatModel, model_name: str = "unknown"):
        self.chat_model = chat_model
        self.model_name = model_name

    @classmethod
    def from_env(
        cls, provider: Optional[str] = None, model: Optional[str] = None, temperature: float = 0.0,
        api_key: Optional[str] = None,
    ) -> "LLMClient":
        env_provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        provider = (provider or env_provider).lower()
        # Only use LLM_MODEL from .env if it belongs to the provider we're using,
        # otherwise "--provider groq" would try to call a Gemini model name on Groq.
        if model is None and provider == env_provider:
            model = os.getenv("LLM_MODEL") or None
        model = model or DEFAULT_MODELS.get(provider)
        return cls(build_chat_model(provider, model, temperature, api_key), model_name=f"{provider}/{model}")

    def invoke(self, messages: list[BaseMessage]) -> LLMResponse:
        start = time.perf_counter()
        reply = self.chat_model.invoke(messages)
        latency = time.perf_counter() - start

        usage = getattr(reply, "usage_metadata", None) or {}
        return LLMResponse(
            text=_content_to_text(reply.content),
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            latency_s=round(latency, 3),
            model=self.model_name,
        )
