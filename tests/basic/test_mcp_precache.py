import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from microcore.mcp import MCPRegistry, MCPServer, Tool, Tools


@pytest.fixture
def registry():
    servers = MCPRegistry(
        [{"name": name, "url": f"https://{name}.example/mcp"} for name in ("a", "b", "c")]
    )
    for server in servers.values():
        conn = Mock(
            fetch_tools=AsyncMock(return_value=Tools(ask=Tool("ask"))), close=AsyncMock()
        )
        server.connect = AsyncMock(return_value=conn)
    return servers


async def test_return_original_errors_and_refresh_healthy_servers(registry, caplog):
    first = ConnectionRefusedError("SECRET")
    second = RuntimeError("SECRET")
    registry["a"].connect.side_effect = first
    registry["a"].tools = Tools(old=Tool("old"))
    conn = registry["b"].connect.return_value
    conn.fetch_tools.side_effect = second
    conn.close.side_effect = OSError("SECRET")

    errors = await registry.precache_tools(return_errors=True, connect_timeout=4)

    assert errors == {"a": first, "b": second}
    assert "SECRET" not in caplog.text
    assert list(registry["a"].tools) == ["old"]
    conn.close.assert_awaited_once()
    conn.update_tools_cache.assert_not_called()
    registry["c"].connect.assert_awaited_once_with(
        fetch_tools=False, use_cache=False, connect_timeout=4
    )
    healthy = registry["c"].connect.return_value
    healthy.fetch_tools.assert_awaited_once_with(use_cache=False)
    healthy.update_tools_cache.assert_called_once_with()
    healthy.close.assert_awaited_once()
    assert "ask" in registry["c"].tools

    registry["a"].connect.side_effect = None
    assert await registry.precache_tools(return_errors=True, server_names=["a"]) == {}
    assert list(registry["a"].tools) == ["ask"]


async def test_selection_and_local_cache_failure(registry, caplog):
    conn = registry["a"].connect.return_value
    conn.update_tools_cache.side_effect = OSError("SECRET")
    assert await registry.precache_tools(return_errors=True, server_names=["a", "a"]) == {}
    assert "ask" in registry["a"].tools
    assert "SECRET" not in caplog.text
    registry["a"].connect.assert_awaited_once()
    registry["b"].connect.assert_not_awaited()
    registry["c"].connect.assert_not_awaited()


async def test_default_and_raise_modes(registry, caplog):
    registry["a"].connect.side_effect = ValueError("bad server")
    assert await registry.precache_tools() is None
    assert "Failed to precache tools for MCP server a" in caplog.text
    with pytest.raises(ValueError, match="bad server"):
        await registry.precache_tools(raise_errors=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        await registry.precache_tools(raise_errors=True, return_errors=True)


async def test_deadline_is_per_server(registry):
    conn = registry["a"].connect.return_value

    async def wait_forever(**kwargs):
        await asyncio.Event().wait()

    conn.fetch_tools.side_effect = wait_forever
    errors = await registry.precache_tools(return_errors=True, server_timeout=0.1)
    assert set(errors) == {"a"}
    assert isinstance(errors["a"], asyncio.TimeoutError)
    conn.close.assert_awaited_once()
    assert "ask" in registry["b"].tools


async def test_cancellation_propagates(registry):
    conn = registry["a"].connect.return_value
    conn.fetch_tools.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await registry.precache_tools(return_errors=True)
    conn.close.assert_awaited_once()


def test_registry_accepts_unnamed_server_without_exposing_credentials():
    registry = MCPRegistry(
        [
            {"name": "named", "url": "https://a.example/mcp"},
            {"url": "https://user:secret@b.example:123?token=secret"},
        ]
    )
    assert list(registry) == ["named", "b.example:123"]


@pytest.mark.parametrize(
    "url, name",
    [
        ("https://a.example/mcp", "a.example"),
        ("https://a.example/x//y", "a.example"),
        ("a.example:8001/mcp", "a.example:8001"),
        ("http://[::1]:8001/mcp", "[::1]:8001"),
        ("https://user:secret@a.example?token=secret", "a.example"),
        ("http://[::1", "[::1"),
        ("http://user:secret@[::1?token=secret", "[::1"),
    ],
)
def test_name_from_url(url, name):
    assert MCPServer.name_from_url(url) == name


async def test_malformed_url_does_not_break_other_servers(registry):
    servers = MCPRegistry(["https://good.example/mcp", "http://[::1"])
    servers["good.example"].connect = registry["a"].connect
    errors = await servers.precache_tools(return_errors=True, server_timeout=10)
    assert list(errors) == ["[::1"]
    assert "ask" in servers["good.example"].tools


async def test_transport_probe_does_not_block_other_servers(registry, monkeypatch):
    probe_started = asyncio.Event()
    other_fetched = asyncio.Event()

    async def probe(url):
        probe_started.set()
        await other_fetched.wait()
        return Mock(status_code=200)

    async def fetch(**kwargs):
        await probe_started.wait()
        other_fetched.set()
        return Tools(ask=Tool("ask"))

    client = AsyncMock()
    client.__aenter__.return_value.head.side_effect = probe
    monkeypatch.setattr("microcore.mcp.httpx.AsyncClient", Mock(return_value=client))
    init = AsyncMock(return_value=registry["a"].connect.return_value)
    monkeypatch.setattr("microcore.mcp.MCPConnection.init", init)
    registry["a"] = MCPServer(name="a", url="https://a.example")
    registry["b"].connect.return_value.fetch_tools.side_effect = fetch
    assert await registry.precache_tools(return_errors=True, server_timeout=1) == {}
    assert init.await_args.kwargs["url"] == "https://a.example/sse"
    assert "ask" in registry["b"].tools


async def test_close_timeout_preserves_tools(registry, caplog):
    conn = registry["a"].connect.return_value
    conn.close.side_effect = asyncio.Event().wait
    assert await registry.precache_tools(return_errors=True, server_timeout=0.1) == {}
    assert "ask" in registry["a"].tools
    assert "Failed to close MCP server a" in caplog.text


async def test_close_failure_preserves_discovery_error_in_strict_mode(registry):
    conn = registry["a"].connect.return_value
    failure = ValueError("discovery failed")
    conn.fetch_tools.side_effect = failure
    conn.close.side_effect = OSError("cleanup failed")
    with pytest.raises(ValueError) as caught:
        await registry.precache_tools(raise_errors=True)
    assert caught.value is failure


async def test_transport_probe_falls_back_on_invalid_url():
    from microcore.mcp import McpTransport

    url = "http://[::1"
    assert await MCPServer._try_sse_or_streamable_http(url) == (
        McpTransport.STREAMABLE_HTTP,
        f"{url}/mcp",
    )


async def test_close_timeout_bounds_cleanup_separately(registry, caplog):
    conn = registry["a"].connect.return_value
    conn.close.side_effect = asyncio.Event().wait
    started = asyncio.get_running_loop().time()
    errors = await registry.precache_tools(
        return_errors=True, server_timeout=5, close_timeout=0.1, server_names=["a"]
    )
    assert errors == {}
    assert asyncio.get_running_loop().time() - started < 1
    assert "ask" in registry["a"].tools
    assert "Failed to close MCP server a" in caplog.text
