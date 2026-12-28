"""TrustedRouter as an OpenAI-compatible platform, with the HTTP layer mocked."""

import json
import os

import httpx
import openai
import pytest

import microcore as mc
from microcore.interactive_setup import prompt_api_platform
from microcore.llm_backends import platform_by_api_base

from . import _HOME_ENV_VARS

API_BASE = "https://api.trustedrouter.com/v1"
MODEL = "google/gemini-3.5-flash"


@pytest.fixture(name="requests")
def fixture_requests(monkeypatch):
    """Record the requests of the OpenAI client and answer them locally."""
    for var in set(os.environ) - set(_HOME_ENV_VARS):
        monkeypatch.delenv(var)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("LLM_API_PLATFORM", "trustedrouter")
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path.endswith("/models"):
            data = [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "google"}
            ]
            return httpx.Response(200, json={"object": "list", "data": data})
        message = {"role": "assistant", "content": "Paris"}
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": MODEL,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    class LocalClient(openai.OpenAI):
        def __init__(self, **kwargs):
            transport = httpx.MockTransport(answer)
            super().__init__(**kwargs, http_client=httpx.Client(transport=transport))

    monkeypatch.setattr(openai, "OpenAI", LocalClient)
    return sent


def _configure(**kwargs):
    mc.configure(
        USE_DOT_ENV=False, MODEL=MODEL, LLM_API_KEY="trustedrouter-key", **kwargs
    )


def test_request(requests):
    _configure()
    assert mc.llm("What is the capital of France?") == "Paris"
    assert str(requests[0].url) == f"{API_BASE}/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer trustedrouter-key"
    assert requests[0].headers["X-Title"] == "AI MicroCore"
    assert json.loads(requests[0].content)["model"] == MODEL

    _configure(LLM_API_PLATFORM=mc.ApiPlatform.OPENROUTER)
    mc.llm("Hi")
    assert requests[1].url.host == "openrouter.ai"
    assert "X-Title" not in requests[1].headers


def test_application_headers_win(requests):
    _configure(INIT_PARAMS={"default_headers": {"X-Title": "From init"}})
    mc.llm("Hi")
    _configure(HTTP_HEADERS={"X-Title": "My app", "X-Extra": "1"})
    mc.llm("Hi")
    assert [r.headers["X-Title"] for r in requests] == ["From init", "My app"]
    assert requests[1].headers["X-Extra"] == "1"


def test_model_names(requests):
    _configure()
    assert mc.model_names() == [MODEL]
    assert str(requests[0].url) == f"{API_BASE}/models"


def test_openai_key_is_not_used(requests):  # pylint: disable=unused-argument
    with pytest.raises(mc.LLMApiKeyError):
        mc.configure(USE_DOT_ENV=False, MODEL=MODEL)


def test_platform_is_recognized_by_its_address():
    assert platform_by_api_base(API_BASE) == (
        mc.ApiType.OPENAI,
        mc.ApiPlatform.TRUSTEDROUTER,
    )


def test_offered_in_interactive_setup(monkeypatch):
    offered = {}

    def choose(_question, variants):
        offered.update(variants)
        return mc.ApiPlatform.TRUSTEDROUTER

    monkeypatch.setitem(prompt_api_platform.__globals__, "ask_choose", choose)
    prompt_api_platform(mc.ApiType.OPENAI)
    assert offered[mc.ApiPlatform.TRUSTEDROUTER] == "TrustedRouter"
