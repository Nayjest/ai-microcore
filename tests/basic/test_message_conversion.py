import pytest
from microcore.lm_client import BaseAIChatClient
from microcore.configuration import Config


class DummyClient(BaseAIChatClient):
    def __init__(self):
        super().__init__(Config(LLM_API_KEY="test"))

    def generate(self, *args, **kwargs):
        pass

    def load_models(self, *args, **kwargs):
        pass


@pytest.fixture
def client():
    return DummyClient()


def test_missing_content_key_not_mutated(client):
    msg = {"role": "assistant", "tool_calls": [{"id": "1"}]}
    original = dict(msg)
    result = client._convert_message(msg)
    assert msg == original
    assert "content" not in result
    assert result["tool_calls"] == [{"id": "1"}]


def test_none_content_preserved(client):
    msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}
    original = dict(msg)
    result = client._convert_message(msg)
    assert msg == original
    assert result["content"] is None


def test_normal_content_converted_without_mutating_original(client):
    msg = {"role": "user", "content": "hello"}
    original = dict(msg)
    result = client._convert_message(msg)
    assert msg == original
    assert result["content"] == ["hello"]
