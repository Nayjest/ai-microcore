"""
Assistant messages that only call tools may omit `content` or set it to None
(OpenAI Chat Completions format). Conversion must preserve those forms and
must not mutate the caller's message dicts.
"""

from copy import deepcopy

import pytest

from microcore.lm_client import BaseAIChatClient


class _StubChatClient(BaseAIChatClient):
    """Minimal concrete client so we can exercise BaseAIChatClient conversion."""

    def load_models(self):
        return {}

    def generate(self, prompt, **kwargs):
        raise NotImplementedError


@pytest.fixture
def client():
    return _StubChatClient()


def test_missing_content_key_is_preserved(client):
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Kyiv"}'},
        }
    ]
    original = {"role": "assistant", "tool_calls": tool_calls}
    message = deepcopy(original)

    result = client._convert_message(message)

    assert "content" not in result
    assert result["tool_calls"] == tool_calls
    # Caller dict must not gain a content key
    assert "content" not in message
    assert message == original


def test_none_content_is_preserved(client):
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Kyiv"}'},
        }
    ]
    original = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    message = deepcopy(original)

    result = client._convert_message(message)

    assert result["content"] is None
    assert result["tool_calls"] == tool_calls
    # Caller dict must not be mutated (None must not become [])
    assert message["content"] is None
    assert message == original


def test_empty_string_content_converted(client):
    message = {"role": "assistant", "content": ""}
    result = client._convert_message(message)
    # Base converter turns empty string into empty list of parts;
    # backends that need a plain string (OpenAI) override _convert_message_content.
    assert result["content"] == []


def test_string_content_still_converted(client):
    message = {"role": "user", "content": "hello"}
    result = client._convert_message(message)
    assert result["content"] == ["hello"]
    # Original not mutated
    assert message["content"] == "hello"
