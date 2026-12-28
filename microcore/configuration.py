import json
import logging
import os
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, Union, Callable

import dotenv
from colorama import Fore

from .llm_backends import (
    ApiType,
    ApiPlatform,
    ModelPreset,
    DEFAULT_MODELS,
    MODEL_PRESETS,
    DEFAULT_PLATFORMS,
    platform_by_api_base,
)
from .utils import most_similar


_MISSING = object()

TRUE_VALUES = ["1", "TRUE", "YES", "ON", "ENABLED", "Y", "+"]
"""@private"""

PRINT_STREAM = "print_stream"
"""Logging method ID, value for 'config.use_logging'"""

DEFAULT_LOCAL_ENV_FILE = ".env"

AZURE_ENTRA_CREDENTIAL_MODES = (
    "default",
    "client_secret",
)
"""Supported values for ``LLM_AZURE_ENTRA_CREDENTIAL``."""


def from_env(default=None, dtype=None):
    """
    Provides default value for the configuration dataclass
    from the environment variable with the name equal to field name in upper case"""
    return field(
        default=_MISSING, metadata=dict(_from_env=True, _default=default, _dtype=dtype)
    )


def get_bool_from_env(env_var: str, default: bool | None = False) -> bool | None:
    """Convert value of environment variable to boolean"""
    if env_var not in os.environ:
        return default
    return os.getenv(env_var, str(default)).upper() in TRUE_VALUES


def get_object_from_env(env_var: str, dtype: type, default: Any = None):
    val_from_env = os.getenv(env_var, _MISSING)  # pylint: disable=W1508
    if isinstance(val_from_env, str):
        val_from_env = val_from_env.strip()
        if val_from_env:
            try:
                val_from_env = json.loads(val_from_env.strip())
                assert isinstance(
                    val_from_env, dtype
                ), f"Expected {dtype.__name__}, got {type(val_from_env).__name__}"
            except (json.JSONDecodeError, AssertionError) as e:
                raise LLMConfigError(
                    f"Invalid value in environment variable '{env_var}'. "
                    f"Expected: JSON {dtype.__name__}, received: '{val_from_env}'"
                ) from e
        else:
            val_from_env = _MISSING
    if val_from_env is _MISSING:
        if default is None:  # instead of default factory
            default = dtype()
        val_from_env = default
    return val_from_env


class EmbeddingDbType(str, Enum):
    CHROMA = "chroma"
    QDRANT = "qdrant"
    NONE = ""

    def __str__(self):
        return self.value


_default_dotenv_loaded = False


@dataclass
class BaseConfig:
    """Base class for configuration dataclasses"""

    USE_DOT_ENV: bool = None
    DOT_ENV_FILE: str | Path = None

    def __post_init__(self):
        self._dot_env_setup()
        self._update_from_env()

    def _dot_env_setup(self):
        global _default_dotenv_loaded

        if self.USE_DOT_ENV is None:
            self.USE_DOT_ENV = get_bool_from_env("USE_DOT_ENV", True)

        if self.USE_DOT_ENV:
            if self.DOT_ENV_FILE or not _default_dotenv_loaded:
                fp = self.DOT_ENV_FILE
                if fp and "~" in str(fp):
                    fp = Path(fp).expanduser()
                dotenv.load_dotenv(
                    override=True,
                    dotenv_path=fp
                )
            if not self.DOT_ENV_FILE:
                _default_dotenv_loaded = True

    def _update_from_env(self):
        for f in fields(self):
            if f.metadata.get("_from_env") and getattr(self, f.name) is _MISSING:
                env_name = f.name.upper()
                default = f.metadata["_default"]
                dtype = f.metadata.get("_dtype")
                if dtype is bool:
                    val_from_env = get_bool_from_env(env_name, default)
                elif dtype in [dict, list]:
                    val_from_env = get_object_from_env(env_name, dtype, default)
                else:
                    val_from_env = os.getenv(env_name, default)

                setattr(self, f.name, val_from_env)

    def __iter__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            yield f.name, value


@dataclass
class _OpenAIEnvVars:
    # OS Environment variables expected by OpenAI library
    # Will be used as defaults for LLM
    # @todo: implement lib_defaults to take default values from openai lib if available
    OPENAI_API_TYPE: str = from_env(ApiType.OPENAI)
    OPENAI_API_KEY: str = from_env("")
    OPENAI_API_BASE: str = from_env("https://api.openai.com/v1")
    OPENAI_API_VERSION: str = from_env()


@dataclass
class _AnthropicEnvVars:
    ANTHROPIC_API_KEY: str = from_env()


@dataclass
class _GoogleGenAiEnvVars:
    # see https://docs.cloud.google.com/docs/authentication/application-default-credentials
    GOOGLE_CLOUD_SERVICE_ACCOUNT: str = from_env()  # # file path (standard GCP name)
    GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON: str = from_env()  # JSON string content
    # see https://googleapis.github.io/python-genai/
    GOOGLE_CLOUD_PROJECT_ID: str = from_env()
    GOOGLE_CLOUD_LOCATION: str = from_env()
    GOOGLE_GENAI_USE_VERTEXAI: bool | None = from_env(default=None, dtype=bool)
    # default env. var for Gemini Developer API
    GOOGLE_API_KEY: str = from_env()


@dataclass
class LLMConfig(
    BaseConfig,
    _OpenAIEnvVars,
    _AnthropicEnvVars,
    _GoogleGenAiEnvVars,
):
    """LLM configuration"""

    LLM_API_TYPE: str = from_env()
    """
    See `ApiType`.
    To use services that are not listed in `ApiType`,
    but provides OpenAI interface, use `ApiType.OPENAI`"""
    LLM_API_PLATFORM: str = from_env()
    """
    LLM API Platform / Inference Provider.
    See `ApiPlatform`.
    This parameter is optional for ApiPlatforms not requiring specific credentials configuration.
    Helps to automatically configure LLM_API_BASE and some other parameters.
    """
    LLM_API_KEY: str = from_env("")
    LLM_API_BASE: str = from_env()
    """Base URL for the LLM API, e.g. https://api.openai.com/v1"""

    LLM_API_VERSION: str = from_env()
    LLM_DEPLOYMENT_ID: str = from_env()
    """Required by `ApiType.AZURE`"""

    MODEL: str = from_env()
    """Language model name"""

    TIKTOKEN_ENCODING: str = from_env()
    """Will enforce using specific encoding for token size measurement"""

    LLM_DEFAULT_ARGS: dict = from_env(dtype=dict)
    """
    You may specify here default arguments for the LLM API calls,
    i. e. temperature, max_tokens, etc.
    For Gemini, use Google GenAI argument names such as ``max_output_tokens``.
    The Google adapter ignores global defaults it does not support.
    """

    LLM_USE_RESPONSES_API: bool | None = from_env(default=None, dtype=bool)
    """
    Controls whether the OpenAI **Responses API** (``/responses``) is used instead of
    Chat Completions (``/chat/completions``) for ``ApiType.OPENAI`` backends.

    * ``None`` (default) / ``False`` — use Chat Completions.
    * ``True`` — use the Responses API.

    There is no model-name auto-detection: the application decides when to enable it.
    For example, GPT-5.6 with function tools requires the Responses API, so enable this
    flag (globally or per request) for such workloads.

    Can be overridden per request via ``llm(prompt, use_responses_api=True)``.

    On Azure, enabling the Responses API builds an OpenAI v1 client
    (``{endpoint}/openai/v1/``) which serves both Chat Completions and Responses, so a
    single process can mix both call styles per request.
    """

    HTTP_HEADERS: dict = from_env(dtype=dict)
    """Additional HTTP headers to add to LLM API requests"""

    AZURE_DEPLOYMENT_ID: str = from_env()

    LLM_AZURE_USE_ENTRA_ID: bool = from_env(default=False, dtype=bool)
    """
    Use Microsoft Entra ID (Managed Identity / DefaultAzureCredential) instead of
    ``LLM_API_KEY`` for Azure OpenAI and Foundry inference. Requires RBAC on the
    resource (typically **Cognitive Services User**; classic Azure OpenAI may use
    **Cognitive Services OpenAI User** — assign per Microsoft guidance for your resource type).

    Read like other ``LLM_*`` fields: ``configure()`` / ``.env`` / process environment, using the
    usual priority (see README). From the environment the value is parsed to ``bool`` with
    ``get_bool_from_env`` (truthy strings are those in ``TRUE_VALUES`` in this module).
    """

    LLM_AZURE_ENTRA_SCOPE: str = from_env(default="https://ai.azure.com/.default")
    """
    OAuth scope for the access token when using ``get_bearer_token_provider``.

    * **Azure AI Foundry** (portal / ``ai.azure.com`` flows): typically
      ``https://ai.azure.com/.default`` (this default when unset).
    * **Classic Azure OpenAI** (resource ``*.openai.azure.com``): Microsoft often documents
      ``https://cognitiveservices.azure.com/.default`` — set ``LLM_AZURE_ENTRA_SCOPE`` if the
      default token is rejected.

    Same configuration priority as other ``LLM_*`` options.
    """

    LLM_AZURE_ENTRA_CREDENTIAL: str = from_env(default="default")
    """
    Credential mode used to obtain an Entra ID access token.

    Supported values:

    * ``default`` — :class:`~azure.identity.DefaultAzureCredential`. Convenient
      for local development with ``az login`` / IDE credentials. This mode
      consults OS environment variables, Azure CLI cache, and other Azure SDK
      auto-discovery mechanisms. Not recommended for production.
    * ``client_secret`` — :class:`~azure.identity.ClientSecretCredential`.
      Requires ``LLM_AZURE_TENANT_ID``, ``LLM_AZURE_CLIENT_ID``,
      ``LLM_AZURE_CLIENT_SECRET``. This mode is configured entirely by
      ``LLM_AZURE_*`` fields.

    Same configuration priority as other ``LLM_*`` options.
    """

    LLM_AZURE_TENANT_ID: str = from_env(default="")
    """Microsoft Entra ID tenant for Service Principal (`client_secret`) flow."""

    LLM_AZURE_CLIENT_ID: str = from_env(default="")
    """
    Application (client) id for Service Principal (`client_secret`) flow.
    """

    LLM_AZURE_CLIENT_SECRET: str = from_env(default="")
    """Client secret for ``LLM_AZURE_ENTRA_CREDENTIAL=client_secret``."""

    INFERENCE_FUNC: Union[Callable, str] = from_env()
    """Inference function for local models"""
    LLM_CLI: str = from_env(dtype=str)
    """CLI command for LLM inference, e.g. 'claude -p <request>'"""
    CHAT_MODE: bool = from_env(dtype=bool)
    """Is it a chat or completion model"""
    INIT_PARAMS: dict = from_env(dtype=dict)
    """Custom initialization parameters for the model"""

    HIDDEN_OUTPUT_BEGIN: str = from_env()
    HIDDEN_OUTPUT_END: str = from_env()
    """Remove <think>...</think> from LLM response for models like DeepSeek R1"""
    SHOW_THINKING: bool = from_env(dtype=bool, default=False)
    """Include model thinking (reasoning) wrapped in <think>...</think> in LLM responses"""
    CALLBACKS: list[Callable] = field(default_factory=list)

    VALIDATE_CONFIG: bool = from_env(dtype=bool, default=True)

    def __post_init__(self):
        super().__post_init__()
        self._init_llm_options()
        self.VALIDATE_CONFIG and self.validate()

    def uses_local_model(self) -> bool:
        return ApiType.is_local(self.LLM_API_TYPE)

    def hiding_output(self) -> bool:
        return bool(self.HIDDEN_OUTPUT_BEGIN and self.HIDDEN_OUTPUT_END)

    def _map_deprecated_api_types(self):
        """
        Map deprecated ApiType values to new ApiType + ApiPlatform
        """
        if self.LLM_API_TYPE == "open_ai":
            self.LLM_API_TYPE = ApiType.OPENAI

        mapping = {
            str(ApiType.AZURE): (ApiType.OPENAI, ApiPlatform.AZURE),
            str(ApiType.GOOGLE_AI_STUDIO): (ApiType.GOOGLE, ApiPlatform.GOOGLE_AI_STUDIO),
            str(ApiType.ANYSCALE): (ApiType.OPENAI, ApiPlatform.ANYSCALE),
            str(ApiType.DEEP_INFRA): (ApiType.OPENAI, ApiPlatform.DEEPINFRA),
        }
        if self.LLM_API_TYPE in mapping:
            self.LLM_API_TYPE, self.LLM_API_PLATFORM = mapping[str(self.LLM_API_TYPE)]

    def _process_platform_as_api_type(self):
        if self.LLM_API_TYPE in ApiPlatform:
            platform = ApiPlatform(self.LLM_API_TYPE)
            if api_type := platform.api_type():
                self.LLM_API_TYPE = api_type
                self.LLM_API_PLATFORM = platform

    def _determine_api_type_by_platform(self):
        if self.LLM_API_PLATFORM in ApiPlatform:
            self.LLM_API_TYPE = ApiPlatform(self.LLM_API_PLATFORM).api_type()

    def _resolve_model(self):
        if self.LLM_API_PLATFORM not in ApiPlatform:
            return
        platform = ApiPlatform(self.LLM_API_PLATFORM)
        if self.MODEL in ModelPreset:
            self.MODEL = MODEL_PRESETS[ModelPreset(self.MODEL)].get(platform)
        if not self.MODEL and platform in DEFAULT_MODELS:
            self.MODEL = DEFAULT_MODELS[platform]

    def _use_default_platform_api_base(self):
        if self.LLM_API_PLATFORM in ApiPlatform:
            self.LLM_API_BASE = ApiPlatform(self.LLM_API_PLATFORM).default_api_base()

    def _init_llm_options_cli(self):
        if not self.LLM_API_TYPE:
            self.LLM_API_TYPE = ApiType.CLI
        elif self.LLM_API_TYPE != ApiType.CLI:
            logging.warning(
                f"LLM_CLI is provided but LLM_API_TYPE is set to "
                f"'{self.LLM_API_TYPE}' instead of '{ApiType.CLI}'. "
                f"LLM_CLI is only used when LLM_API_TYPE='{ApiType.CLI}' "
                f"and will be ignored with the current configuration. "
                f"Either unset LLM_API_TYPE or set it to '{ApiType.CLI}' "
                f"to use the provided command line interface."
            )
        if not self.MODEL:
            self.MODEL = str(self.LLM_CLI).split()[0] + "-cli"

    def _init_llm_options_inference_func(self):
        if not self.LLM_API_TYPE:
            self.LLM_API_TYPE = ApiType.FUNCTION
        elif self.LLM_API_TYPE != ApiType.FUNCTION:
            logging.warning(
                f"INFERENCE_FUNC is provided but LLM_API_TYPE is set to "
                f"'{self.LLM_API_TYPE}' instead of '{ApiType.FUNCTION}'. "
                f"INFERENCE_FUNC is only used when LLM_API_TYPE='{ApiType.FUNCTION}' "
                f"and will be ignored with the current configuration. "
                f"Either unset LLM_API_TYPE or set it to '{ApiType.FUNCTION}' "
                f"to use the provided inference function."
            )

    def _init_llm_options(self):
        if self.LLM_CLI:
            self._init_llm_options_cli()
        if self.INFERENCE_FUNC:
            self._init_llm_options_inference_func()
        if self.uses_local_model():
            return

        self._map_deprecated_api_types()
        if self.LLM_API_TYPE not in ApiType:
            self._process_platform_as_api_type()

        if self.LLM_API_BASE and not self.LLM_API_PLATFORM:
            api_type, self.LLM_API_PLATFORM = platform_by_api_base(self.LLM_API_BASE)
            if not self.LLM_API_TYPE:
                self.LLM_API_TYPE = api_type
        if not self.LLM_API_TYPE:
            self._determine_api_type_by_platform()

        if not self.LLM_API_TYPE:
            self.LLM_API_TYPE = ApiType.OPENAI

        if (
            self.LLM_API_TYPE == ApiType.OPENAI
            and not self.LLM_API_BASE
            and not self.LLM_API_PLATFORM
        ):
            self.LLM_API_PLATFORM = ApiPlatform.OPENAI

        if not self.LLM_API_BASE:
            self._use_default_platform_api_base()

        if self.LLM_API_PLATFORM == ApiPlatform.AZURE:
            self.LLM_API_VERSION = self.LLM_API_VERSION or self.OPENAI_API_VERSION
            self.LLM_DEPLOYMENT_ID = self.LLM_DEPLOYMENT_ID or self.AZURE_DEPLOYMENT_ID
            if self.LLM_AZURE_USE_ENTRA_ID and not (self.LLM_AZURE_ENTRA_SCOPE or "").strip():
                self.LLM_AZURE_ENTRA_SCOPE = "https://ai.azure.com/.default"

        elif self.LLM_API_TYPE == ApiType.ANTHROPIC:
            self.LLM_API_KEY = self.LLM_API_KEY or self.ANTHROPIC_API_KEY

        elif self.LLM_API_TYPE == ApiType.OPENAI:
            # A key for OpenAI stays with OpenAI: TrustedRouter needs its own in LLM_API_KEY
            if self.LLM_API_PLATFORM != ApiPlatform.TRUSTEDROUTER:
                self.LLM_API_KEY = self.LLM_API_KEY or self.OPENAI_API_KEY
            self.LLM_API_VERSION = self.LLM_API_VERSION or self.OPENAI_API_VERSION
        elif self.LLM_API_TYPE == ApiType.GOOGLE:
            self.LLM_API_KEY = self.LLM_API_KEY or self.GOOGLE_API_KEY

        if not self.LLM_API_PLATFORM:

            if self.LLM_API_TYPE == ApiType.GOOGLE and (
                self.GOOGLE_CLOUD_SERVICE_ACCOUNT
                or self.GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON
            ):
                self.LLM_API_PLATFORM = ApiPlatform.GOOGLE_VERTEX_AI

            elif self.LLM_API_TYPE in DEFAULT_PLATFORMS:
                # keep empty platform for OpenAI API with custom api_base URL
                if not (self.LLM_API_BASE and self.LLM_API_TYPE == ApiType.OPENAI):
                    self.LLM_API_PLATFORM = DEFAULT_PLATFORMS[self.LLM_API_TYPE]

        self._resolve_model()

    def _validate_local_llm(self):
        if self.HTTP_HEADERS:
            logging.warning("HTTP_HEADERS will be ignored for local models")
        if self.CHAT_MODE is None and self.LLM_API_TYPE != ApiType.CLI:
            logging.warning(
                "When using local models, "
                "(bool)CHAT_MODE configuration option should be explicitly set"
            )
        if self.LLM_API_TYPE == ApiType.FUNCTION:
            if not self.INFERENCE_FUNC:
                raise LLMConfigError(
                    "INFERENCE_FUNC should be provided for local models"
                )
        elif self.LLM_API_TYPE == ApiType.TRANSFORMERS:
            if not self.MODEL:
                raise LLMConfigError(
                    "MODEL should be provided for local transformers models"
                )

    def _validate_api_credentials(self):
        if self.LLM_API_TYPE == ApiType.GOOGLE:
            if (
                not self.GOOGLE_CLOUD_SERVICE_ACCOUNT
                and not self.GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON
                and not self.LLM_API_KEY
            ):
                raise LLMCredentialError(
                    "Google API credentials not configured. Provide one of: "
                    "GOOGLE_CLOUD_SERVICE_ACCOUNT (path to service account JSON file), "
                    "GOOGLE_CLOUD_SERVICE_ACCOUNT_JSON (service account JSON content), "
                    "or LLM_API_KEY (for Gemini Developer API only, not Vertex AI)"
                )
        elif self.LLM_API_TYPE == ApiType.ANTHROPIC:
            if not self.LLM_API_KEY:
                raise LLMApiKeyError()

        elif self.LLM_API_TYPE == ApiType.OPENAI:
            if self.LLM_API_PLATFORM == ApiPlatform.AZURE:
                if not self.LLM_API_BASE:
                    raise LLMApiBaseError()
                if not self.LLM_DEPLOYMENT_ID:
                    raise LLMApiDeploymentIdError()
                if not self.LLM_API_VERSION:
                    raise LLMApiVersionError()
                if self.LLM_AZURE_USE_ENTRA_ID:
                    self._validate_entra_credential_mode()
                elif not self.LLM_API_KEY:
                    raise LLMApiKeyError()
            elif not self.LLM_API_KEY:
                raise LLMApiKeyError()

    def _validate_entra_credential_mode(self):
        """Validate ``LLM_AZURE_*`` fields required by the selected Entra mode."""
        mode = (self.LLM_AZURE_ENTRA_CREDENTIAL or "default").strip().lower()
        if mode not in AZURE_ENTRA_CREDENTIAL_MODES:
            raise LLMConfigError(
                "LLM_AZURE_ENTRA_CREDENTIAL must be one of: "
                + ", ".join(repr(m) for m in AZURE_ENTRA_CREDENTIAL_MODES)
            )

        def _require(field_name: str):
            if not (getattr(self, field_name) or "").strip():
                raise LLMConfigError(
                    f"{field_name} is required when "
                    f"LLM_AZURE_ENTRA_CREDENTIAL='{mode}'"
                )

        if mode == "client_secret":
            _require("LLM_AZURE_TENANT_ID")
            _require("LLM_AZURE_CLIENT_ID")
            _require("LLM_AZURE_CLIENT_SECRET")

    def validate(self):
        """
        Validate LLM configuration

        Raises:
            LLMConfigError
        """
        if self.LLM_API_TYPE == ApiType.NONE:
            return
        if self.uses_local_model():
            self._validate_local_llm()
            return
        if self.LLM_API_TYPE not in ApiType:
            details = ""
            if self.LLM_API_TYPE:
                suggestion, dist = most_similar(str(self.LLM_API_TYPE), list(ApiType))
                if dist < max(len(suggestion) // 2, len(str(self.LLM_API_TYPE)) // 2):
                    details = f". Did you mean '{suggestion}'?"
            raise LLMConfigError(
                f"Language model API type '{self.LLM_API_TYPE}' is not recognized{details}"
            )

        if self.LLM_API_PLATFORM and self.LLM_API_PLATFORM not in ApiPlatform:
            details = ""
            suggestion, dist = most_similar(str(self.LLM_API_PLATFORM), list(ApiPlatform))
            if dist < max(len(suggestion) // 2, len(str(self.LLM_API_PLATFORM)) // 2):
                details = f". Did you mean '{suggestion}'?"

            raise LLMConfigError(
                f"LLM Platform '{self.LLM_API_PLATFORM}' is not recognized{details}"
            )

        if self.INFERENCE_FUNC:
            raise LLMConfigError(
                "INFERENCE_FUNC should be provided only for local models"
            )
        self._validate_api_credentials()
        if self.MODEL in ModelPreset:
            raise LLMConfigError(
                f"Model is set to preset value '{self.MODEL}', "
                f"but the preset could not be resolved for the selected platform "
                f"'{self.LLM_API_PLATFORM}'"
            )

    def describe(self, return_dict=False):
        """
        Informal description of the configuration
        """
        prev_env = os.environ.copy()
        os.environ.clear()
        default = Config(LLM_API_TYPE=ApiType.NONE, USE_DOT_ENV=False)
        os.environ.update(prev_env)
        data = {
            k.lower().replace("llm_", ""): v
            for k, v in dict(self).items()
            if v is not None and v != getattr(default, k) and k != "USE_DOT_ENV"
        }
        sensitive_markers = (
            "_key",
            "_secret",
            "_password",
        )
        for k, v in data.items():
            if not isinstance(v, str) or not v:
                continue
            if any(marker in k for marker in sensitive_markers):
                if len(v) <= 3:
                    data[k] = "***"
                else:
                    data[k] = v[: 1 if len(v) <= 12 else 3] + "****" + v[-2:]
        if return_dict:
            return data

        print("Config:")
        for k, v in data.items():
            print(f"  {k}: {Fore.GREEN}{v}{Fore.RESET}")
        return None


class LLMConfigError(ValueError):
    """LLM configuration error"""
    BASE_MSG = "LLM configuration error"

    def __init__(self, message: str = None):
        message = f"{self.BASE_MSG}: {message}"
        super().__init__(message)


class LLMCredentialError(LLMConfigError):
    def __init__(self, message: str = None):
        message = message or "LLM credentials are invalid"
        super().__init__(message)


class LLMApiKeyError(LLMCredentialError):
    """LLM API KEY error"""

    def __init__(self, message: str = None):
        message = message or "LLM_API_KEY is absent"
        super().__init__(message)


class LLMApiBaseError(LLMConfigError):
    """LLM API BASE error"""

    def __init__(self, message: str = None):
        message = message or "LLM_API_BASE is required for using Azure models"
        super().__init__(message)


class LLMApiDeploymentIdError(LLMConfigError):
    """LLM API DEPLOYMENT ID error"""

    def __init__(self, message: str = None):
        message = message or "LLM_DEPLOYMENT_ID is required for using Azure models"
        super().__init__(message)


class LLMApiVersionError(LLMConfigError):
    """LLM API VERSION error"""

    def __init__(self, message: str = None):
        message = message or "LLM_API_VERSION is required for using Azure models"
        super().__init__(message)


@dataclass
class Config(LLMConfig):
    """MicroCore configuration"""

    USE_LOGGING: bool = from_env(default=False)
    """Whether to use logging or not, see `microcore.use_logging`"""

    PROMPT_TEMPLATES_PATH: str | Path = from_env("tpl")
    """Path to the folder with prompt templates, ./tpl by default"""

    STORAGE_PATH: str | Path = from_env("storage")
    """Path to the folder with file storage, ./storage by default"""

    STORAGE_DEFAULT_FILE_EXT: str = from_env(default="")

    EMBEDDING_DB_FOLDER: str = from_env(default="embedding_db")
    """Folder within microcore.config.Config.STORAGE_PATH for storing embeddings"""

    EMBEDDING_DB_FUNCTION: Any = from_env()

    EMBEDDING_DB_ALLOW_DUPLICATES: bool = from_env(dtype=bool, default=False)

    EMBEDDING_DB_HOST: str = from_env(default=None)

    EMBEDDING_DB_PORT: str = from_env(default=None)

    EMBEDDING_DB_TYPE: str = from_env(EmbeddingDbType.CHROMA)

    EMBEDDING_DB_TIMEOUT: int = from_env(default=10 * 60)

    EMBEDDING_DB_SIZE: int = from_env(default=0)
    """Used with Qdrant"""

    DEFAULT_ENCODING: str = from_env("utf-8")
    """Used in file system operations, utf-8 by default"""

    JINJA2_AUTO_ESCAPE: bool = from_env(dtype=bool, default=False)

    ELEVENLABS_API_KEY: str = from_env()

    TEXT_TO_SPEECH_PATH: str | Path = from_env()
    """Path to the folder with generated voice files"""

    MAX_CONCURRENT_TASKS: int = from_env(default=None)

    SAVE_MEMORY: bool = from_env(dtype=bool, default=False)
    """
    Some additional data will not be collected:
      - LLMResponse objects will not contain the links to the prompt field
    """

    AI_SYNTAX_FUNCTION_NAME_FIELD: str = from_env(default="call")

    DEFAULT_AI_FUNCTION_SYNTAX: str = from_env(default="json")

    JINJA2_GLOBALS: dict = from_env(dtype=dict)

    MCP_SERVERS: list = from_env(dtype=list)

    INTERACTIVE_SETUP: bool = field(default=False)
    """Whether to run interactive setup if configuration is not valid."""

    def __post_init__(self):
        # Enforce using .env files if interactive_setup is enabled
        if self.INTERACTIVE_SETUP and not self.DOT_ENV_FILE:
            self.DOT_ENV_FILE = DEFAULT_LOCAL_ENV_FILE
        try:
            super().__post_init__()
        except LLMConfigError as e:
            if self.INTERACTIVE_SETUP and not os.path.exists(self.DOT_ENV_FILE):
                from .interactive_setup import interactive_setup
                orig_logging = self.USE_LOGGING  # avoid rewr. logging settings
                config = interactive_setup(self.DOT_ENV_FILE)
                if not config:
                    raise e
                self.__dict__.update(config.__dict__)
                self.USE_LOGGING = orig_logging
            else:
                raise e
        if self.TEXT_TO_SPEECH_PATH is None:
            self.TEXT_TO_SPEECH_PATH = Path(self.STORAGE_PATH) / "voicing"

    def validate(self):
        """
        Validate MicroCore configuration.
        Raises:
            LLMConfigError
        """
        super().validate()
        if self.EMBEDDING_DB_TYPE == EmbeddingDbType.QDRANT:
            if not self.EMBEDDING_DB_SIZE:
                raise LLMConfigError(
                    "EMBEDDING_DB_SIZE is required configuration parameter for Qdrant"
                )
            if not self.EMBEDDING_DB_HOST:
                raise LLMConfigError(
                    "EMBEDDING_DB_HOST is required configuration parameter for Qdrant"
                )
            if not self.EMBEDDING_DB_FUNCTION:
                raise LLMConfigError(
                    "EMBEDDING_DB_FUNCTION is required configuration parameter for Qdrant"
                )
