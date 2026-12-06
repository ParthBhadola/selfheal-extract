"""LLM client tests. No network: FakeListChatModel returns canned replies."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from src import llm_client
from src.llm_client import LLMClient, _content_to_text, build_chat_model


def test_fake_model_round_trip():
    client = LLMClient(FakeListChatModel(responses=['{"a": 1}']), model_name="fake")
    response = client.invoke([HumanMessage(content="hi")])
    assert response.text == '{"a": 1}'
    assert response.model == "fake"
    assert response.latency_s >= 0
    assert response.input_tokens == 0  # fake model reports no usage


def test_token_usage_is_read_from_reply():
    class UsageModel(FakeListChatModel):
        def invoke(self, *args, **kwargs):
            return AIMessage(
                content="ok", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
            )

    response = LLMClient(UsageModel(responses=["x"])).invoke([HumanMessage(content="hi")])
    assert (response.input_tokens, response.output_tokens) == (120, 30)


def test_list_content_is_flattened():
    content = [{"type": "text", "text": '{"name": '}, {"type": "text", "text": '"Riya"}'}]
    assert _content_to_text(content) == '{"name": "Riya"}'


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown provider"):
        build_chat_model("claude-local")


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        build_chat_model("groq")


@pytest.mark.parametrize("provider", ["gemini", "groq", "mistral", "openai"])
def test_each_provider_builds_offline(monkeypatch, provider):
    """Building the object needs a key but makes no API call."""
    monkeypatch.setenv(llm_client.API_KEY_ENV[provider], "dummy-key")
    model = build_chat_model(provider)
    assert model is not None


def test_env_model_ignored_when_provider_overridden(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    client = LLMClient.from_env(provider="groq")
    assert client.model_name == "groq/llama-3.3-70b-versatile"
