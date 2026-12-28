# AI MicroCore: A Minimalistic Foundation for AI Applications

<p align="center"> 
  <a href="https://pypi.org/project/ai-microcore/" target="_blank"><img src="https://img.shields.io/github/v/release/Nayjest/ai-microcore.svg" alt="Release Notes"></a>
  <a href="https://app.codacy.com/gh/Nayjest/ai-microcore/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade" target="_blank"><img src="https://app.codacy.com/project/badge/Grade/441d03416bc048828c649129530dcbc3" alt="Code Quality"></a>
  <a href="https://github.com/Nayjest/ai-microcore/actions/workflows/pylint.yml" target="_blank"><img src="https://github.com/Nayjest/ai-microcore/actions/workflows/pylint.yml/badge.svg" alt="Pylint"></a>
  <a href="https://github.com/Nayjest/ai-microcore/actions/workflows/tests.yml" target="_blank"><img src="https://github.com/Nayjest/ai-microcore/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://inspect.software/software/nayjest/ai-microcore" target="_blank"><img src="https://raw.githubusercontent.com/inspect-software/badges/main/v1/n/Nayjest/ai-microcore.svg" alt="Software Health"></a>
  <img src="https://raw.githubusercontent.com/Nayjest/ai-microcore/coverage-badge/coverage.svg" alt="Code Coverage">
  <a href="https://github.com/vshymanskyy/StandWithUkraine/blob/main/README.md" target="_blank"><img src="https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/refs/heads/main/badges/StandWithUkraine.svg" alt="Stand With Ukraine"></a>
  <a href="https://github.com/Nayjest/ai-microcore/blob/main/LICENSE" target="_blank"><img src="https://img.shields.io/static/v1?label=license&message=MIT&color=d08aff" alt="License"></a>
</p>


**MicroCore** is a collection of Python adapters for Large Language Models
and Vector Databases / Semantic Search APIs that lets you
communicate with these services in a convenient way, makes them easily switchable,
and separates business logic from the implementation details.

It defines interfaces for features typically used in AI applications,
which allows you to keep your application as simple as possible and try various models & services
without the need to change your application code.

You can even switch between text completion and chat completion models using only configuration.

Thanks to LLM-agnostic MCP integration,
**MicroCore** connects MCP tools to any language models easily,
whether through API providers that do not support MCP, or through inference using PyTorch or arbitrary Python functions.

The basic example of usage is as follows:

```python
from microcore import llm

while user_msg := input('Enter message: '):
    print('AI: ' + llm(user_msg))
```

## 🔗 Links

 - [API Reference](https://ai-microcore.github.io/api-reference/)
 - [PyPI Package](https://pypi.org/project/ai-microcore/)
 - [GitHub Repository](https://github.com/Nayjest/ai-microcore)


## 💻 Installation

Install as a PyPI package:
```
pip install ai-microcore
```

Alternatively, you may just copy `microcore` folder to your project sources root.
```bash
git clone git@github.com:Nayjest/ai-microcore.git && mv ai-microcore/microcore ./ && rm -rf ai-microcore
```


## 📋 Requirements

Python 3.10 / 3.11 / 3.12 / 3.13 / 3.14

## ⚙️ Configuring

### Minimal Configuration

Having `OPENAI_API_KEY` in OS environment variables is enough for basic usage.

Similarity search features will work out of the box if you have the `chromadb` pip package installed.

### Configuration Methods

There are a few options available for configuring microcore:

-   Use `microcore.configure(**params)`
    <br>💡 <small>All configuration options appear in IDE autocompletion tooltips</small>
-   Create a `.env` file in your project root; examples: [basic.env](https://github.com/Nayjest/ai-microcore/blob/main/.env.example), [Mistral Large.env](https://github.com/Nayjest/ai-microcore/blob/main/.env.mistral.example), [Anthropic Claude.env](https://github.com/Nayjest/ai-microcore/blob/main/.env.anthropic.example), [Gemini on Vertex AI.env](https://github.com/Nayjest/ai-microcore/blob/main/.env.google-vertex-gemini.example), [Gemini on AI Studio.env](https://github.com/Nayjest/ai-microcore/blob/main/.env.gemini.example)
-   Use a custom configuration file: `mc.configure(DOT_ENV_FILE='dev-config.ini')`
-   Define OS environment variables

For the full list of available configuration options, you may also check
[`microcore/configuration.py`](https://github.com/Nayjest/ai-microcore/blob/main/microcore/configuration.py)
(see the `LLMConfig` and `Config` dataclasses).

### Installing vendor-specific packages
For models that work via APIs other than the OpenAI API, you may need to install additional packages:
#### Anthropic Claude
```bash
pip install anthropic
```
#### Google Gemini via AI Studio or Vertex AI
```bash
pip install google-genai
```

#### Microsoft Azure OpenAI with Entra ID (no API key)
```bash
pip install azure-identity azure-identity-broker
```

Inference with Entra requires **RBAC on the AI resource** (for example **Cognitive Services User**
at resource scope; for some deployments **Cognitive Services OpenAI User** applies).
Owner/Contributor does not substitute for these roles. Role assignments can take several minutes
to propagate.

Microsoft guide: [Configure Microsoft Entra ID for Azure AI Foundry models](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/configure-entra-id?tabs=python&pivots=ai-foundry-portal).

Configuration example: [.env.azure-openai-entra-id.example](.env.azure-openai-entra-id.example)

#### OpenAI / Azure OpenAI Responses API

By default, MicroCore uses the Chat Completions API for OpenAI-compatible providers.
Set `LLM_USE_RESPONSES_API=true` to use the [Responses API](https://platform.openai.com/docs/api-reference/responses)
instead (required for some Azure OpenAI deployments and models available only via `/responses`).

#### Local language models via Hugging Face Transformers

You will need to install transformers and a deep learning library of your choice
(PyTorch, TensorFlow, Flax, etc.).

See [transformers installation](https://huggingface.co/docs/transformers/installation).

### Inference via a command-line tool (CLI)

You can run inference through any external command-line LLM tool
(e.g. `claude`, `gemini`, ...)
by setting `LLM_API_TYPE` to `ApiType.CLI` and providing the command in `LLM_CLI`.
The `<request>` placeholder is replaced with the prompt, and the tool's stdout is
streamed back as the response (so streaming callbacks work as usual).

```python
import microcore as mc

mc.configure(
    LLM_API_TYPE=mc.ApiType.CLI,
    LLM_CLI="claude -p <request>",
)
print(mc.llm("What is the capital of France?"))
```

The same via a `.env` file:
```ini
LLM_API_TYPE=cli
LLM_CLI="gemini --skip-trust -p <request>"
```

No API key is required. A non-zero exit code from the tool raises `CommandLineLLMError`.

Ready-to-use configuration examples:
[.env.claude-code.example](.env.claude-code.example),
[.env.gemini-cli.example](.env.gemini-cli.example)

### Priority of Configuration Sources

1.  Configuration options passed as arguments to `microcore.configure()` have the highest priority.
2.  The priority of configuration file options (`.env` by default or the value of `DOT_ENV_FILE`) is higher than OS environment variables.
    <br>💡 <small>Setting `USE_DOT_ENV` to `false` disables reading configuration files.</small>
3.  OS environment variables have the lowest priority.

### Verifying Configuration

The `test-llm` command validates a configuration file against the live API:

```bash
python -m microcore test-llm <.env-file> [<prompt>]
```

It issues a single completion request; without a custom prompt, it asks for the capital of France
and verifies the answer. Exit code `0` indicates success; `1` indicates a configuration error,
request failure, or unexpected response.

### Vector Databases

Vector database functions are available via `microcore.texts`.

#### ChromaDB
The default vector database is [Chroma](https://www.trychroma.com/).
In order to use vector database functions with ChromaDB, you need to install the `chromadb` package:
```bash
pip install chromadb
```
By default, MicroCore will use ChromaDB PersistentClient (if the corresponding package is installed).
Alternatively, you can run Chroma as a separate service and configure MicroCore to use HttpClient:

```python
from microcore import configure
configure(
    EMBEDDING_DB_HOST = 'localhost',
    EMBEDDING_DB_PORT = 8000,
)
```
#### Qdrant
In order to use vector database functions with Qdrant, you need to install the `qdrant-client` package:
```bash
pip install qdrant-client
```
Configuration example:
```python
from microcore import configure, EmbeddingDbType
from sentence_transformers import SentenceTransformer

configure(
    EMBEDDING_DB_TYPE=EmbeddingDbType.QDRANT,
    EMBEDDING_DB_HOST="localhost",
    EMBEDDING_DB_PORT="6333",
    EMBEDDING_DB_SIZE=384,  # number of dimensions in the SentenceTransformer model
    EMBEDDING_DB_FUNCTION=SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2"),
)
```


## 🌟 Core Functions

### llm(prompt: str, \*\*kwargs) → str

Performs a request to a large language model (LLM).

Asynchronous variant: `allm(prompt: str, **kwargs)`

```python
from microcore import *

# Will print all requests and responses to console
use_logging()

# Basic usage
ai_response = llm('What is your model name?')

# You may also pass a list of strings as prompt
# - For chat completion models elements are treated as separate messages
# - For completion LLMs elements are treated as text lines
llm(['1+2', '='])
llm('1+2=', model='gpt-6.2-sol')

# To specify a message role, you can use dictionary or classes
llm(dict(role='system', content='1+2='))
# equivalent
llm(SysMsg('1+2='))

# The returned value is a string
assert '7' == llm([
 SysMsg('You are a calculator'),
 UserMsg('1+2='),
 AssistantMsg('3'),
 UserMsg('3+4=')]
).strip()

# But it contains all fields of the LLM response in additional attributes
for i in llm('1+2=?', n=3, temperature=2).choices:
    print('RESPONSE:', i.message.content)

# To use response streaming you may specify the callback function:
llm('Hi there', callback=lambda x: print(x, end=''))

# Or multiple callbacks:
output = []
llm('Hi there', callbacks=[
    lambda x: print(x, end=''),
    lambda x: output.append(x),
])
```

Responses also carry a provider-agnostic `usage` dict (`response.usage`) with prompt, completion
and total token counts, plus cache and reasoning breakdowns where available.
See [Token Usage](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/token_usage.md).

Tool calls requested by the model and the reason the generation stopped
are provider-agnostic too: `response.is_tool_call()`, `response.tool_calls` and `response.finish_reason`.
See [Tool Calls and Finish Reason](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/tool_calls.md).

### tpl(file_path, \*\*params) → str
Renders prompt template with params.

Full-featured Jinja2 templates are used by default.

Related configuration options:

```python
from microcore import configure
configure(
    # 'tpl' folder in current working directory by default
    PROMPT_TEMPLATES_PATH = 'my_templates_folder'
)
```

### texts.search(collection: str, query: str | list, n_results: int = 5, where: dict = None, \*\*kwargs) → SearchResults
Similarity search. Returned items are strings (`SearchResult`)
with additional attributes: `id`, `distance`, `metadata`.
Alias: `texts.find(...)`; `texts.find_all(...)` returns all matching documents (no `n_results` limit).

Optional `where` filters results by metadata (ChromaDB-style operators).
Supported on both Chroma and Qdrant:

```python
from microcore import texts

# Equality
texts.search("docs", "revenue", where={"id": "5_12"})

# Match any of the listed values
texts.search("docs", "revenue", where={"id": {"$in": ["5_12", "5_13"]}})

# Combine predicates
texts.search(
    "docs",
    "revenue",
    where={"$and": [{"type": "measure"}, {"id": {"$in": ["5_12", "5_13"]}}]},
)
texts.search(
    "docs",
    "revenue",
    where={"$or": [{"id": "5_12"}, {"domain_id": "5_13"}]},
)

# Nested groups (e.g. allow-list AND an $or of item types)
texts.search(
    "docs",
    "revenue",
    where={
        "$and": [
            {"$or": [{"item_type": "measure"}, {"item_type": "dimension"}]},
            {"id": {"$in": ["5_12", "5_13"]}},
        ]
    },
)
```

`where` is optional - when omitted, search is unfiltered. Passing a raw
`qdrant_client.http.models.Filter` as `where` is also supported for Qdrant.

### texts.find_one(collection: str, query: str | list) → str | SearchResult | None
Find most similar text

### texts.get(collection: str, ids: list[str] | str = None, limit: int = None, offset: int = None, where: dict = None, \*\*kwargs)
Get documents by id / metadata filter without similarity search.
Uses the same `where` operators as `texts.search` (`$eq` / plain equality, `$in`, `$and`, `$or`).

### texts.get_all(collection: str) → list[str | SearchResult]
Return all texts in the collection

### texts.save(collection: str, text: str, metadata: dict = None, id: str = None)
Store text and related metadata in embeddings database.
If `id` is not provided, it will be generated.

### texts.save_many(collection: str, items: list[tuple[str, dict] | tuple[str, dict, str] | str])
Store multiple texts and related metadata in the embeddings database.
Each item may be a string (text), a `(text, metadata)` tuple, or a `(text, metadata, id)` tuple.
If `id` is not provided, it will be generated.

### texts.count(collection: str) → int
Count documents in the collection

### texts.delete(collection: str, what: str | list[str] | dict)
Delete documents by id, list of ids, or metadata filter
(same `where` operators when `what` is a dict).

### texts.clear(collection: str)
Clear collection

## 🔌 MCP (Model Context Protocol)

MicroCore connects MCP tool servers to **any** LLM backend, including providers
without native MCP support (the tool definitions are rendered into the prompt,
and tool calls are parsed from the model output).

```python
import asyncio
from microcore import allm, mcp, configure

configure()

async def main():
    question = "What documentation topics exist for the fastapi/fastapi repository?"
    # DeepWiki: public MCP server answering questions about GitHub repositories
    server = await mcp.MCPServer("https://mcp.deepwiki.com/mcp").connect()
    tool_call = await allm(
        f"{question}\n"
        f"Answer with a call to one of the following tools and nothing else.\n{server.tools}"
    )
    data = await server.exec(tool_call)
    print(await allm([question, data]))

asyncio.run(main())
```

MCP servers may also be predefined in configuration via `MCP_SERVERS` and accessed
by name through `mcp_server(name)`. See working examples:
[one-shot tool call](https://github.com/Nayjest/ai-microcore/blob/main/examples/mcp_1shot_deepwiki.py),
[agent loop](https://github.com/Nayjest/ai-microcore/blob/main/examples/mcp_agent_loop.py),
[using MCP with various LLMs](https://github.com/Nayjest/ai-microcore/tree/main/examples/ask_various_llms_via_mcp).

Tools can also be [Python functions](#python-functions-as-ai-tools) or be passed to the provider natively.
Tool calls are read the same way in all cases, see
[Tool Calls and Finish Reason](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/tool_calls.md).

### Discovering tools across MCP servers

After configuring `MCP_SERVERS`, call `precache_tools()` to fetch tool definitions
concurrently. With `return_errors=True`, each failed server maps to its original
exception. A server that returned an empty tool list still counts as a success.

```python
import asyncio
from microcore import env

async def discover_tools():
    registry = env().mcp_registry
    errors = await registry.precache_tools(return_errors=True, server_timeout=15)
    for name, error in errors.items():
        print(f"{name} discovery failed ({type(error).__name__})")
    return {name: server.tools for name, server in registry.items() if name not in errors}

tools_by_server = asyncio.run(discover_tools())
```

Pass `server_names=["docs", "search"]` to refresh only those servers. In that case,
read results only for the requested names. Other servers keep their previous tools.
`server_timeout` limits transport detection, connection and tool discovery together
for each server. Closing the connection gets a separate `close_timeout`, which defaults
to `server_timeout`.
Cleanup failures only produce warnings and preserve the discovery result.
`connect_timeout` sets the MCP client timeout. Use `server.tools` for fresh tools, since the
disk cache can still contain results from an earlier run.

By default, `precache_tools()` logs failures and returns `None`. To propagate the
first error, use `raise_errors=True` on its own. Exception messages can contain
credentials, so the example prints only the exception type.

## API providers and models support

MicroCore supports major API providers via various chat completion / text completion APIs.

Tested with the following services:
- [OpenAI](https://openai.com)
- [Anthropic](https://anthropic.com) (via Anthropic API and via OpenAI API)
- [MistralAI](https://mistral.ai)
- [Google AI Studio](https://aistudio.google.com/) (via Google GenAI API and via OpenAI API)
- [Google Vertex AI](https://cloud.google.com/vertex-ai?hl=en)
- [xAI](https://x.ai/)
- [Microsoft Azure](https://azure.microsoft.com/en-us/products/ai-services/openai-service)
- [Perplexity](https://www.perplexity.ai/api-platform)
- [DeepSeek](https://www.deepseek.com/)
- [Cohere](https://cohere.com/)
- [RunPod](https://www.runpod.io/) (via OpenAI API)
- [Cerebras](https://www.cerebras.ai/)
- [HuggingFace Inference API](https://huggingface.co/inference-api)
- [AI21 Studio](https://www.ai21.com/studio)
- [Deep Infra](https://deepinfra.com)
- [Anyscale](https://anyscale.com)
- [Groq](https://groq.com/)
- [Fireworks](https://fireworks.ai)
- [Together AI](https://www.together.ai/inference)
- [OpenRouter](https://openrouter.ai/)
- [01.AI](https://www.01.ai/)

And more via Google / Anthropic / OpenAI API.

[TrustedRouter](https://trustedrouter.com/?utm_source=ai-microcore) is preconfigured too:
set `LLM_API_PLATFORM=trustedrouter`, put its key in `LLM_API_KEY` (`OPENAI_API_KEY` is not used for it),
and use any text model from its [public list](https://api.trustedrouter.com/v1/models?output_modalities=text) as `MODEL`,
for example `google/gemini-3.5-flash`.

## Supported local language model APIs
- HuggingFace [Transformers](https://huggingface.co/docs/transformers/index) (see configuration examples [here](https://github.com/Nayjest/ai-microcore/blob/main/tests/local/test_transformers.py)).
- Command-line LLM tools (e.g. [`llm`](https://llm.datasette.io/), [`ollama`](https://ollama.com/), `claude`, `gemini`) via `ApiType.CLI` (see [Inference via a command-line tool](#inference-via-a-command-line-tool-cli)).
- Custom local models by providing own function for chat / text completion, sync / async inference.

## 🖼️ Examples

#### [Code review tool](https://github.com/Nayjest/ai-microcore/blob/main/examples/code-review-tool)
Performs a code review by LLM for changes in git .patch files in any programming language.

#### [Image analysis](https://colab.research.google.com/drive/1qTJ51wxCv3VlyqLt3M8OZ7183YXPFpic) (Google Colab)
Determine the number of petals and the color of the flower from a photo (gpt-4-turbo)

#### [Benchmark LLMs on math problems](https://www.kaggle.com/code/nayjest/gigabenchmark-llm-accuracy-math-problems) (Kaggle Notebook)
Benchmark accuracy of 20+ state-of-the-art models on solving olympiad math problems. Inferencing local language models via HuggingFace Transformers, parallel inference.

#### [Generate meme image](https://github.com/Nayjest/ai-microcore/blob/main/examples/generate_meme_image.py)
Simple example demonstrating image generation using [OpenAI GPT Image](https://platform.openai.com/docs/guides/image-generation?image-generation-model=gpt-image-1) model.


#### [Local inference with PyTorch / Transformers](https://github.com/Nayjest/ai-microcore/blob/main/examples/pytorch_transformers.py)
Text generation using HF/Transformers model locally (example with Qwen 3 0.6B).
 
#### [Other examples](https://github.com/Nayjest/ai-microcore/tree/main/examples)

## 📚 Guides & Reference<a id="-guides--reference"></a>

For more detailed information, check out these articles:

- [Colored Output](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/colored_output.md)
- [Custom HTTP Headers](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/http_headers.md)
- [File Cache](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/file_cache.md)
- [Token Usage](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/token_usage.md)
- [Tool Calls and Finish Reason](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/tool_calls.md)

## Python functions as AI tools
*Usage Example*:
```python
from microcore.ai_func import ai_func

@ai_func
def search_products(
    query: str,
    category: str = "all",
    max_results: int = 10,
    in_stock_only: bool = False
):
    """
    Search for products in the catalog.

    Args:
        query: Search terms to find matching products
        category: Product category to filter by (e.g., "electronics", "clothing")
        max_results: Maximum number of results to return
        in_stock_only: If True, only return products currently in stock

    Returns:
        List of matching products with name, price, and availability
    """
    # Implementation would go here
    pass
```
*Output*:
```
# Search for products in the catalog.

Args:
    query: Search terms to find matching products
    category: Product category to filter by (e.g., "electronics", "clothing")
    max_results: Maximum number of results to return
    in_stock_only: If True, only return products currently in stock

Returns:
    List of matching products with name, price, and availability
{
  "call": "search_products",
  "query": <str>,
  "category": <str> (default = "all"),
  "max_results": <int> (default = 10),
  "in_stock_only": <bool> (default = False)
}

```
Put the tools into a prompt and run the call the model answers with:
```python
from microcore import llm
from microcore.ai_func import ToolSet

toolset = ToolSet([search_products])
response = llm(
    "Find a red t-shirt that is in stock.\n"
    f"Answer with a call to one of the following tools and nothing else.\n{toolset}"
)
if response.is_tool_call():
    products = toolset.call(*response.as_tool_call())
```
Tool calls are read the same way for [MCP tools](#-mcp-model-context-protocol) and for native tool calling, see
[Tool Calls and Finish Reason](https://github.com/Nayjest/ai-microcore/blob/main/doc/features/tool_calls.md).

## 🤖 AI Modules
**This is an experimental feature.**

Tweaks the Python import system to provide automatic setup of MicroCore environment
based on metadata in module docstrings.
### Usage:
```python
import microcore.ai_modules
```
### Features:

*   Automatically registers template folders of AI modules in Jinja2 environment

## 🛠️ Contributing

Please see [CONTRIBUTING](https://github.com/Nayjest/ai-microcore/blob/main/CONTRIBUTING.md) for details.


## 📝 License

Licensed under the [MIT License](https://github.com/Nayjest/ai-microcore/blob/main/LICENSE)
© 2023–2026 [Vitalii Stepanenko](mailto:mail@vitaliy.in)
