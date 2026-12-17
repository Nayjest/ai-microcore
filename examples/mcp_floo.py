import asyncio
import os

from microcore import allm, mcp, configure, ui

configure(DOT_ENV_FILE="~/.ai-microcore.env", INTERACTIVE_SETUP=True)


async def main():
    # Floo: build and run production web apps with your agent: hosting,
    # Postgres, auth, scheduled jobs and storage, managed through MCP.
    # Get an API key from https://getfloo.com/docs/guides/mcp and export it:
    #   export FLOO_KEY=...
    floo_key = os.getenv("FLOO_KEY")
    if not floo_key:
        raise SystemExit("Set the FLOO_KEY environment variable to your Floo API key.")
    question = "What Floo apps exist in my account? List them by name."
    mcp_conn = await mcp.MCPServer(
        "https://api.getfloo.com/mcp",
        auth={"Authorization": f"Bearer {floo_key}"},
    ).connect()
    tool_call = await allm(
        f"{question}\n"
        f"Answer with a call to one read-only listing tool and nothing else.\n"
        f"{mcp_conn.tools}"
    )
    data = await mcp_conn.exec(tool_call)
    answer = await allm([question, data])
    print(f"The answer is {ui.green(answer)}")


if __name__ == "__main__":
    asyncio.run(main())
