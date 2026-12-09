"""
Client for Google GenAI SDK to interact with Google Gemini models.
"""
import inspect
import json
from typing import Any, Optional, Mapping
from dataclasses import dataclass

from google import genai
from google.genai import types
from google.genai.types import HttpOptions
from google.oauth2.service_account import Credentials

from ..configuration import Config, LLMCredentialError
from ..message_types import Role, TMsgContentPart, ToolCall
from ..types import BadAIAnswer, TPrompt
from ..wrappers.llm_response_wrapper import (
    LLMResponse,
    ImageGenerationResponse,
    StoredImageGenerationResponse
)
from ..utils import is_image_model
from .shared import (
    attrs_with_normalized_usage,
    make_image_generation_response,
    normalize_usage,
    prepare_callbacks,
    resolve_finish_reason,
    streaming_usage_attrs,
)
from .tool_conversion import convert_tool_definitions, google_tool
from ..lm_client import BaseAsyncAIClient, BaseAIChatClient
from ..images import Image, ImageInterface
from ..llm_backends import ApiPlatform, ApiType

_GENERATION_DEFAULT_ARGS = types.GenerateContentConfig.model_fields.keys() | {
    "callback",
    "callbacks",
    "extra_headers",
    "model",
    "save",
    "stream",
}

FINISH_REASONS = {  # Google finish reason: finish reason in Chat Completions terms
    "STOP": "stop",
    "MAX_TOKENS": "length",
    **dict.fromkeys(
        (
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "IMAGE_SAFETY",
            "IMAGE_PROHIBITED_CONTENT",
            "IMAGE_RECITATION",
        ),
        "content_filter",
    ),
    "FINISH_REASON_UNSPECIFIED": None,
}


def _load_service_account_info(config: Config) -> Optional[dict]:
    """
    Load Google Cloud service account information from a file or JSON string.
    Returns the service account info as a dictionary.
    Raises LLMCredentialError if loading fails.
    """
    if config.GOOGLE_CLOUD_SERVICE_ACCOUNT:
        if isinstance(config.GOOGLE_CLOUD_SERVICE_ACCOUNT, dict):
            return config.GOOGLE_CLOUD_SERVICE_ACCOUNT
        try:
            with open(config.GOOGLE_CLOUD_SERVICE_ACCOUNT, 'r') as f:
                creds_info = json.load(f)
                return creds_info
        except FileNotFoundError:
            raise LLMCredentialError(
                f"Service account file not found: {config.GOOGLE_CLOUD_SERVICE_ACCOUNT}"
            )
        except PermissionError:
            raise LLMCredentialError(
                f"Permission denied reading service account file: "
                f"{config.GOOGLE_CLOUD_SERVICE_ACCOUNT}"
            )
        except json.JSONDecodeError as e:
            raise LLMCredentialError(
                f"Invalid JSON in service account file {config.GOOGLE_CLOUD_SERVICE_ACCOUNT}: {e}"
            )
    elif config.GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON:
        if isinstance(config.GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON, dict):
            return config.GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON
        try:
            creds_info = json.loads(config.GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON)
            return creds_info
        except json.JSONDecodeError as e:
            raise LLMCredentialError(
                f"Invalid JSON in GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON: {e}"
            )
    return None


def inject_headers(headers: Mapping[str, str], params: dict) -> None:
    """
    Inject extra HTTP headers into the params dictionary for Google GenAI client.
    """
    http_options = params.get("http_options", {})
    if isinstance(http_options, dict):
        params["http_options"] = {
            **http_options,
            "headers": {**(http_options.get("headers") or {}), **headers},
        }
    elif isinstance(http_options, HttpOptions):
        params["http_options"] = http_options.model_copy(
            update={"headers": {**(http_options.headers or {}), **headers}}
        )


def inject_base_url(base_url: str, params: dict) -> None:
    """
    Set a custom API endpoint (base URL) for the Google GenAI client.

    Allows pointing the client at an alternative Gemini-compatible endpoint
    (proxy, gateway, self-hosted) via config.LLM_API_BASE.
    """
    if "http_options" not in params:
        params["http_options"] = {}
    http_options = params["http_options"]
    if isinstance(http_options, dict):
        http_options["base_url"] = base_url
    elif isinstance(http_options, HttpOptions):
        http_options.base_url = base_url


class GoogleClient(BaseAIChatClient):
    """
    Client for Google GenAI SDK to interact with Google Gemini models.
    """
    genai_client: genai.Client
    aio: "AsyncGoogleClient"

    def __init__(self, config: Config):
        super().__init__(config)
        client_params = {**config.INIT_PARAMS}

        if config.HTTP_HEADERS:
            inject_headers(config.HTTP_HEADERS, client_params)

        if config.LLM_API_BASE:
            inject_base_url(config.LLM_API_BASE, client_params)

        developer_api = config.LLM_API_PLATFORM == ApiPlatform.GOOGLE_AI_STUDIO

        if not developer_api and config.GOOGLE_GENAI_USE_VERTEXAI is not None:
            client_params["vertexai"] = config.GOOGLE_GENAI_USE_VERTEXAI

        if not developer_api and config.GOOGLE_CLOUD_PROJECT_ID:
            client_params["project"] = config.GOOGLE_CLOUD_PROJECT_ID

        if not developer_api and config.GOOGLE_CLOUD_LOCATION:
            client_params["location"] = config.GOOGLE_CLOUD_LOCATION

        if not developer_api and (creds_info := _load_service_account_info(config)):
            try:
                credentials = Credentials.from_service_account_info(
                    creds_info,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            except ValueError as e:
                raise LLMCredentialError(
                    f"Invalid service account info provided: {e}"
                ) from e
            client_params["credentials"] = credentials
            if "project" not in client_params and creds_info.get("project_id"):
                client_params["project"] = creds_info["project_id"]
            if "vertexai" not in client_params:
                client_params["vertexai"] = True
        else:
            if developer_api:
                client_params.pop("credentials", None)
                client_params.pop("project", None)
                client_params.pop("location", None)
                client_params.pop("vertexai", None)
            client_params["api_key"] = config.LLM_API_KEY
            if developer_api:
                client_params["vertexai"] = False

        self.genai_client = genai.Client(**client_params)
        self.aio = AsyncGoogleClient(self)

    def load_models(self, **kwargs) -> dict:
        models_iter = self.genai_client.models.list(**kwargs)
        return {model.name: model for model in models_iter}

    def convert_prompt_to_chat_input(self, prompt: TPrompt) -> list[dict | Any]:
        messages = super().convert_prompt_to_chat_input(prompt)
        return _convert_message_roles(messages)

    def _convert_message(self, message: dict) -> dict | Any:
        # OpenAI-shaped messages (lm-proxy / ChatBox): only role + parts are valid for GenAI.
        role = message.get("role") or "user"
        provider_data = message.pop("_provider_data", None)
        api_type = message.pop("_api_type", None)
        tool_calls = message.pop("tool_calls", None)
        tool_call = message.pop("tool_call", None)

        if role == Role.ASSISTANT and api_type == ApiType.GOOGLE:
            candidates = getattr(provider_data, "candidates", None) or []
            raw_calls = _tool_calls(provider_data) if candidates else []
            raw_text = getattr(provider_data, "text", None) or ""
            if (
                candidates
                and getattr(candidates[0], "content", None)
                and raw_calls == (tool_calls or [])
                and raw_text == (message.get("content") or "")
            ):
                content = candidates[0].content
                return {"role": content.role, "parts": content.parts}
        if role == Role.ASSISTANT and tool_calls:
            parts = []
            if message.get("content"):
                parts.extend(self._convert_message_content(message["content"]))
            parts.extend(
                types.Part(
                    function_call=types.FunctionCall(
                        id=call.id, name=call.name, args=call.args
                    )
                )
                for call in tool_calls
            )
            return {"role": "model", "parts": parts}
        if role == Role.TOOL and tool_call:
            return {
                "role": "user",
                "parts": [
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=tool_call.id,
                            name=tool_call.name,
                            response={"output": message.get("content", "")},
                        )
                    )
                ],
            }
        content = message.pop("content", None)
        if content is None:
            content = ""
        parts = super()._convert_message_content(content)
        return {"role": role, "parts": parts}

    def _convert_message_content_part(
        self,
        content_part: TMsgContentPart,
        converted_content: list = None
    ) -> types.Part | list[types.Part] | None:
        """
        Convert the message content part into a format suitable for the LLM inference chat API.
        """
        if isinstance(content_part, types.Part):
            return content_part
        if isinstance(img := content_part, ImageInterface):
            return types.Part.from_bytes(data=img.get_bytes(), mime_type=img.mime_type())
        if isinstance(content_part, str):
            return types.Part(text=content_part)
        if isinstance(content_part, dict):
            # OpenAI: {"type":"text","text":"..."}; GenAI Part has no "type".
            t = content_part.get("type")
            text = content_part.get("text")
            if text is None and isinstance(content_part.get("content"), str):
                text = content_part["content"]
            if t == "text" or (t is None and (text is not None or "text" in content_part)):
                return types.Part(text="" if text is None else str(text))
        return content_part

    def generate(
        self,
        prompt: TPrompt,
        **kwargs
    ) -> LLMResponse | ImageGenerationResponse | StoredImageGenerationResponse:
        ctx = _GenerationContext.create(self, prompt, kwargs)
        try:
            if not ctx.stream:
                response: genai.types.GenerateContentResponse = \
                    ctx.genai_client.models.generate_content(
                        model=ctx.model_name,
                        contents=ctx.messages,
                        config=ctx.gen_config
                    )
                if ctx.is_image_model:
                    images = _google_image_response_to_images(response)
                    response_attrs = response.__dict__.copy()
                    response_attrs["response"] = response
                    response_attrs["api_type"] = ApiType.GOOGLE
                    return make_image_generation_response(images, ctx.save, response_attrs)
                return LLMResponse(
                    response.text or "",  # None when the model only calls tools
                    _attrs_with_google_usage(response),
                    response=response,
                    api_type=ApiType.GOOGLE,
                    **_result_attrs(response),
                )
            else:
                response_iterator = ctx.genai_client.models.generate_content_stream(
                    model=ctx.model_name,
                    contents=ctx.messages,
                    config=ctx.gen_config
                )
                return _process_streamed_response(response_iterator, ctx.callbacks)
        except ValueError as e:
            raise BadAIAnswer(str(e)) from e


class AsyncGoogleClient(BaseAsyncAIClient):

    def __init__(self, client: GoogleClient):
        self.sync_client = client

    async def load_models(self, **kwargs) -> dict:
        models = await self.sync_client.genai_client.aio.models.list(**kwargs)
        return {model.name: model for model in models}

    async def generate(
        self,
        prompt: TPrompt,
        **kwargs
    ) -> LLMResponse | ImageGenerationResponse | StoredImageGenerationResponse:
        ctx = _GenerationContext.create(self.sync_client, prompt, kwargs)
        try:
            if not ctx.stream:
                response: genai.types.GenerateContentResponse = \
                    await ctx.genai_client.aio.models.generate_content(
                        model=ctx.model_name,
                        contents=ctx.messages,
                        config=ctx.gen_config
                    )
                if ctx.is_image_model:
                    images = _google_image_response_to_images(response)
                    response_attrs = response.__dict__.copy()
                    response_attrs["response"] = response
                    response_attrs["api_type"] = ApiType.GOOGLE
                    return make_image_generation_response(images, ctx.save, response_attrs)
                return LLMResponse(
                    response.text or "",  # None when the model only calls tools
                    _attrs_with_google_usage(response),
                    response=response,
                    api_type=ApiType.GOOGLE,
                    **_result_attrs(response),
                )
            else:
                response_iterator = await ctx.genai_client.aio.models.generate_content_stream(
                    model=ctx.model_name,
                    contents=ctx.messages,
                    config=ctx.gen_config
                )
                return await _a_process_streamed_response(response_iterator, ctx.callbacks)
        except ValueError as e:
            raise BadAIAnswer(str(e)) from e


@dataclass
class _GenerationContext:
    """
    Context for a single generation request.

    It's organized this way to avoid sync / async code duplication.
    """
    genai_client: genai.Client
    config: Config
    model_name: str
    save: bool
    messages: list[dict]
    callbacks: list[callable]
    gen_config: genai.types.GenerateContentConfig
    is_image_model: bool
    stream: bool = False

    @staticmethod
    def create(
        client: "GoogleClient",
        prompt: TPrompt,
        kwargs: dict
    ) -> "_GenerationContext":
        default_args = {
            key: value
            for key, value in client.config.LLM_DEFAULT_ARGS.items()
            if key in _GENERATION_DEFAULT_ARGS
        }
        kwargs = {**default_args, **kwargs}
        model_name = kwargs.pop("model", client.config.MODEL)
        callbacks = prepare_callbacks(client.config, kwargs, set_stream=False)
        is_image = is_image_model(model_name)
        stream = kwargs.pop("stream", False) or (callbacks and not is_image)
        if "extra_headers" in kwargs:  # OpenAI compatible extra headers injection
            extra_headers = kwargs.pop("extra_headers")
            inject_headers(extra_headers, kwargs)

        kwargs.pop("stream_options", None)
        if "tools" in kwargs:
            kwargs["tools"] = convert_tool_definitions(kwargs["tools"], google_tool)

        return _GenerationContext(
            model_name=model_name,
            save=kwargs.pop("save", True),
            messages=client.convert_prompt_to_chat_input(prompt),
            callbacks=callbacks,
            gen_config=genai.types.GenerateContentConfig(**kwargs),
            genai_client=client.genai_client,
            config=client.config,
            is_image_model=is_image,
            stream=stream,
        )


def _google_image_response_to_images(response: genai.types.GenerateContentResponse) -> list[Image]:
    images = []
    for part in response.parts:
        if part.inline_data:
            image_bytes = part.inline_data.data
            img = Image(image_bytes, mime_type=part.inline_data.mime_type)
            images.append(img)
    return images


def _convert_message_roles(messages: list[dict]):
    # GenAI chat roles are user | model (OpenAI: developer/tool/function → user).
    for m in messages:
        r = m.get("role")
        if r in (Role.SYSTEM, "developer", "function", Role.TOOL):
            m["role"] = "user"
        elif r == Role.ASSISTANT:
            m["role"] = "model"
    return messages


def _attrs_with_google_usage(response) -> dict:
    attrs = dict(response.__dict__) if hasattr(response, "__dict__") else {}
    if (metadata := getattr(response, "usage_metadata", None)) is not None:
        attrs["usage"] = metadata
    return attrs_with_normalized_usage(attrs)


def _tool_calls(response) -> list[ToolCall]:
    return [
        ToolCall(name=call.name, arguments=json.dumps(call.args or {}), id=call.id)
        for call in getattr(response, "function_calls", None) or []
    ]


def _finish_reason(response) -> str | None:
    """
    Finish reason of the response in Chat Completions terms.
    Reasons without a counterpart are returned in lower case (e.g. "malformed_function_call").
    """
    candidates = getattr(response, "candidates", None)
    reason = candidates[0].finish_reason if candidates else None
    if reason is None:
        return None
    reason = str(getattr(reason, "value", reason))
    return FINISH_REASONS.get(reason, reason.lower())


def _result_attrs(response) -> dict:
    """Tool calls and finish reason of a non-streamed response, as LLMResponse attributes."""
    tool_calls = _tool_calls(response)
    return {
        "tool_calls": tool_calls,
        "finish_reason": resolve_finish_reason(_finish_reason(response), tool_calls),
    }


class _StreamResult:
    """
    Collects what the final LLMResponse needs besides the text:
    usage, tool calls and finish reason.
    """

    def __init__(self):
        self.usage: dict | None = None
        self.tool_calls: list[ToolCall] = []
        self.finish_reason: str | None = None
        self.last_chunk = None

    def update(self, chunk) -> None:
        self.last_chunk = chunk
        if chunk_usage := normalize_usage(getattr(chunk, "usage_metadata", None)):
            self.usage = chunk_usage
        self.tool_calls += _tool_calls(chunk)  # function calls are not split between chunks
        self.finish_reason = _finish_reason(chunk) or self.finish_reason

    def response(self, text: str) -> LLMResponse:
        return LLMResponse(
            text,
            streaming_usage_attrs(self.usage),
            response=self.last_chunk,
            api_type=ApiType.GOOGLE,
            tool_calls=self.tool_calls,
            finish_reason=resolve_finish_reason(self.finish_reason, self.tool_calls),
        )


async def _a_process_streamed_response(response, callbacks: list[callable]):
    response_text: str = ""
    result = _StreamResult()
    async for chunk in response:
        result.update(chunk)
        if text_chunk := chunk.text:
            response_text += text_chunk
            for cb in callbacks:
                if inspect.iscoroutinefunction(cb):
                    await cb(text_chunk)
                else:
                    cb(text_chunk)
    return result.response(response_text)


def _process_streamed_response(response, callbacks: list[callable]):
    response_text: str = ""
    result = _StreamResult()
    for chunk in response:
        result.update(chunk)
        if text_chunk := chunk.text:
            response_text += text_chunk
            [cb(text_chunk) for cb in callbacks]
    return result.response(response_text)
