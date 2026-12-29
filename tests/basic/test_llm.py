import pytest

from . import setup  # noqa
import microcore as mc


@pytest.mark.asyncio
async def test_llm_mocked_parrot(setup):
    assert mc.llm("ok", model="gpt-4") == "ok"
    assert mc.llm("ok", model="gpt-3.5-instruct") == "completion:ok"
    mc.configure(USE_DOT_ENV=False, LLM_API_KEY="123", MODEL="some-chat-llama")
    assert mc.llm("ok") == "ok"
    assert mc.llm("ok", model="text-davinci-003") == "completion:ok"
    mc.configure(USE_DOT_ENV=False, LLM_API_KEY="123", MODEL="text-curie-001")
    assert mc.llm("ok") == "completion:ok"
    assert mc.llm("ok", model="chat-llama") == "ok"
    assert await mc.allm("ok", model="gpt-4") == "ok"
    res = await mc.allm("ok", model="gpt-3.5-instruct")
    assert res == "completion:ok"
    assert res.response.choices[0]["text"] == "completion:ok"

@pytest.mark.asyncio
async def test_llm_no_streaming(setup):
    t = ""

    def fn(text):
        nonlocal t
        t += text

    res = mc.llm("ok", model="gpt-4", stream=False, callback=fn)
    assert t == "ok"
    assert res == "ok"
    assert res.response

    def afn(text):
        nonlocal t
        t += text

    t = ""
    mc.llm("ok2", model="gpt-4", stream=False, callback=afn)
    assert t == "ok2"

    t = ""
    mc.llm("ok", model="gpt-4", stream=False, callbacks=[afn, fn])
    assert t == "okok"


def test_llm_stream(setup):
    assert list(mc.llm_stream("ok", model="gpt-4", stream=False)) == ["ok"]

    def relay():
        yield from mc.llm_stream("hi", model="gpt-3.5-instruct", stream=False)

    assert "".join(relay()) == "completion:hi"


def test_llm_stream_propagates_errors(setup):
    # Errors raised in the worker thread surface to the consumer of the iterator.
    with pytest.raises(mc.BadAIJsonAnswer):
        list(mc.llm_stream("{a=1-2}", model="gpt-4", parse_json=True, stream=False))


def test_llm_with_parsing_json_and_retries(setup):
    t = ""

    def fn(text):
        nonlocal t
        t += text

    def afn(text):
        nonlocal t
        t += text

    with pytest.raises(mc.BadAIJsonAnswer):
        mc.llm('{a=1-2}', retries=2, stream=False, callbacks=[fn, afn]).parse_json()
    assert t == '{a=1-2}' * 3 * 2

    t = ""
    with pytest.raises(mc.BadAIJsonAnswer):
        mc.llm('{a=1-2}', retries=3, parse_json=True, callback=afn, stream=False)
    assert t == '{a=1-2}' * 4

    assert mc.llm('{a=1-2}').parse_json(raise_errors=False) is False

    assert mc.llm('{a=1-2}', retries=2).parse_json(raise_errors=False) is False


_replies = []


def _next_reply(_prompt, **_kwargs):
    return _replies.pop(0)


@pytest.mark.parametrize("call", [mc.llm, mc.allm])
@pytest.mark.parametrize("warm_cache", [False, True])
async def test_llm_retry_replaces_cached_response(
    setup, tmp_path, monkeypatch, call, warm_cache
):
    monkeypatch.setattr(mc.storage, "custom_path", str(tmp_path))
    mc.configure(
        USE_DOT_ENV=False,
        LLM_API_TYPE=mc.ApiType.FUNCTION,
        INFERENCE_FUNC=_next_reply,
    )
    _replies[:] = ["not json", '{"a": 1}']
    if warm_cache:
        assert mc.llm("question", file_cache=True) == "not json"

    first = call("question", retries=1, parse_json=True, file_cache=True)
    if call is mc.allm:
        first = await first
    second = mc.llm("question", parse_json=True, file_cache=True)

    assert first == second == {"a": 1}
    assert not _replies
