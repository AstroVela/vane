# SPDX-FileCopyrightText: 2026 Vane contributors
# SPDX-License-Identifier: Apache-2.0

"""Google Generative AI (Gemini) provider for Vane AI.

Supports text and multimodal embedding via ``embed_content`` and multimodal Prompt
calls via ``generate_content``.

Prompt calls must name a model, either per call (``model=...``) or through
``GoogleProvider(prompt_model=...)``. Embed calls use the provider's pinned
default unless overridden per call or through
``GoogleProvider(embedding_model=...)``.

Requires::

    pip install 'vane-ai[google]'
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from vane.ai._client_config import copy_client_options
from vane.ai._embedding_requests import ManagedTextEmbedder, _EmbeddingBatchError, _is_request_wide_error
from vane.ai._media import PromptMedia
from vane.ai._redaction import unwrap_sensitive_options, wrap_sensitive_options
from vane.ai._schema import serialize_raw_response
from vane.ai.options import (
    _require_prompt_int,
    _require_prompt_number,
    _validate_prompt_stop_sequences,
)
from vane.ai.options import (
    validate_embed_options as validate_closed_embed_options,
)
from vane.ai.protocols import PrompterDescriptor, TextEmbedderDescriptor
from vane.ai.provider import (
    Provider,
    ProviderCapabilityError,
    _ProviderResultError,
    _translate_missing_provider_dependency,
)
from vane.ai.providers._google_client_config import capture_google_client, create_google_client
from vane.ai.providers._mime import ImageMimePolicy
from vane.ai.typing import UDFOptions


def _terminal_state_label(value: Any, known: frozenset[str]) -> str:
    if value is None:
        return "missing"
    normalized = getattr(value, "value", value)
    if isinstance(normalized, str) and normalized in known:
        return repr(normalized)
    return "unsupported"


if TYPE_CHECKING:
    from collections.abc import Mapping

    from vane.ai.protocols import (
        AudioEmbedderDescriptor,
        ImageEmbedderDescriptor,
        Prompter,
        TextEmbedder,
        VideoEmbedderDescriptor,
    )
    from vane.ai.typing import Embedding, Options


# https://ai.google.dev/gemini-api/docs/image-understanding#supported-image-formats
_IMAGE_MIME_POLICY = ImageMimePolicy(
    provider_name="Google",
    supported_mime_types=frozenset(
        {
            "image/heic",
            "image/heif",
            "image/jpeg",
            "image/png",
            "image/webp",
        }
    ),
)


def _retry_after_error_from_google_error(exc: Exception) -> Exception | None:
    """Build a safe retry signal for Google 429/503 responses, if applicable.

    Thin adapter over the shared, provider-agnostic extraction helper (issue
    #148) so 429/503 retry timing — header parsing, malformed-value guards
    (issue #469), and the default wait — is identical across every provider.
    """
    from vane.ai.functions import _retry_after_error

    return _retry_after_error(exc)


def _raise_retry_after_on_google_error(exc: Exception) -> None:
    """Compatibility helper used by focused provider retry tests."""
    retry_error = _retry_after_error_from_google_error(exc)
    if retry_error is not None:
        raise retry_error from None


_EMBED_CAPABILITY_FIELD_SUFFIXES = (
    "model",
    "dimensions",
    "outputdimensionality",
    "tasktype",
)


def _google_error_fields(value: Any) -> list[str]:
    fields: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).casefold() in {"field", "param"} and isinstance(item, str):
                fields.append(item)
            fields.extend(_google_error_fields(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            fields.extend(_google_error_fields(item))
    return fields


def _is_embedding_capability_error(exc: Exception) -> bool:
    """Classify only structured endpoint/model embedding failures."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").strip().upper()
    if code in {404, 405, 501} or status in {"NOT_FOUND", "UNIMPLEMENTED"}:
        return True
    if code not in {400, 422}:
        return False

    fields = _google_error_fields(getattr(exc, "details", None))
    direct_field = getattr(exc, "field", None) or getattr(exc, "param", None)
    if isinstance(direct_field, str):
        fields.append(direct_field)
    for error_field in fields:
        normalized = "".join(character for character in error_field.casefold() if character.isalnum())
        if normalized.endswith(_EMBED_CAPABILITY_FIELD_SUFFIXES):
            return True
    return False


def _is_prompt_capability_error(exc: Exception) -> bool:
    """Classify endpoint/model failures that are only knowable at runtime."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").strip().upper()
    if code in {404, 405, 501} or status in {"NOT_FOUND", "UNIMPLEMENTED"}:
        return True
    if code not in {400, 422}:
        return False
    fields = _google_error_fields(getattr(exc, "details", None))
    direct_field = getattr(exc, "field", None) or getattr(exc, "param", None)
    if isinstance(direct_field, str):
        fields.append(direct_field)
    return any("model" in field.casefold() or "endpoint" in field.casefold() for field in fields)


# ---------------------------------------------------------------------------
# Model metadata
# ---------------------------------------------------------------------------

# Default output dimensionality per known embedding model, from the Gemini
# embeddings guide (https://ai.google.dev/gemini-api/docs/embeddings). Only
# models with trusted metadata belong here; any other model requires the
# caller to supply ``dimensions`` explicitly.
_EMBEDDING_DIMS: dict[str, int] = {
    "gemini-embedding-001": 3072,
    "gemini-embedding-2": 3072,
}

# Documented ``output_dimensionality`` bounds per known embedding model.
_EMBEDDING_DIM_RANGE: dict[str, tuple[int, int]] = {
    "gemini-embedding-001": (128, 3072),
    "gemini-embedding-2": (128, 3072),
}

# Per-request input cap for Gemini Developer API embedding requests. The embeddings guide
# does not publish a batch-size number, but the ``batchEmbedContents``
# endpoint (which multi-input ``embed_content`` calls use) rejects larger
# batches with "BatchEmbedContentsRequest.requests: at most 100 requests can
# be in one batch", so 100 is the server-enforced limit.
_EMBED_BATCH_LIMIT = 100
_EMBED_REQUEST_OPTIONS = frozenset(
    {"task_type", "title", "input_type", "request_batch_size", "max_concurrency_per_actor"}
)
_PROMPT_REQUEST_OPTIONS = frozenset({"temperature", "top_p", "top_k", "max_output_tokens", "stop_sequences"})

# Request options rejected per model before dispatch. Gemini 3.5 Flash,
# 3.5 Flash-Lite, 3.6 Flash, 3.7 Flash, 3.8 Flash, and all Gemini 4 models
# deprecate the classic sampling parameters: the API ignores them today and
# returns HTTP 400 in future model generations
# (https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.6#api-changes-and-parameter-updates).
_SAMPLING_PARAM_OPTIONS = frozenset({"temperature", "top_p", "top_k"})
_MODEL_UNSUPPORTED_OPTIONS: dict[str, frozenset[str]] = {
    "gemini-3.5-flash": _SAMPLING_PARAM_OPTIONS,
    "gemini-3.5-flash-lite": _SAMPLING_PARAM_OPTIONS,
    "gemini-3.6-flash": _SAMPLING_PARAM_OPTIONS,
    # Unversioned names cannot be ordered by release number. Gemini Helium
    # succeeds Gemini 4 Hydrogen, and the moving aliases resolve to the newest
    # model in their family, so these are at or after the deprecation floor.
    "gemini-helium": _SAMPLING_PARAM_OPTIONS,
    "gemini-flash-latest": _SAMPLING_PARAM_OPTIONS,
    "gemini-flash-lite-latest": _SAMPLING_PARAM_OPTIONS,
}

# The documented sampling-parameter deprecation applies to the models above and
# to every later Gemini release, so a new release number must not fall back to
# default-allow until its exact ID is added to _MODEL_UNSUPPORTED_OPTIONS.
_SAMPLING_DEPRECATION_RELEASE = (3, 5)
_GEMINI_RELEASE_PATTERN = re.compile(r"^gemini-(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:-|$)")

# Known base model IDs, most specific first, so identifiers derived from a base
# (version suffixes, previews, aliases) inherit that base's metadata.
_KNOWN_MODEL_FAMILIES = tuple(
    sorted(
        set(_EMBEDDING_DIMS) | set(_EMBEDDING_DIM_RANGE) | set(_MODEL_UNSUPPORTED_OPTIONS),
        key=lambda base: (-len(base), base),
    )
)


def _canonical_model_id(model_name: str) -> str:
    """Resolve Google model resource names for local metadata lookups.

    Gemini and Vertex accept short names and Google publisher/project paths.
    Custom resources and other publishers must not inherit Google's metadata
    merely because their last path component matches a known model. The
    caller-provided name is always sent to the SDK verbatim.
    """
    match model_name.split("/"):
        case ["models", model] | ["google", model] | ["publishers", "google", "models", model] if model:
            return model
        case ["projects", project, "locations", location, "publishers", "google", "models", model] if (
            project and location and model
        ):
            return model
    return model_name


def _model_family_id(model_name: str) -> str:
    """Resolve derived model identifiers to the known base they extend.

    Google publishes versioned identifiers derived from a base model ID, such
    as ``gemini-embedding-2-001`` or ``gemini-3.6-flash-preview-05-20``. A
    derived identifier inherits the metadata of the longest known base ID it
    extends at a dash boundary. Unknown IDs are returned canonicalized only.
    """
    canonical = _canonical_model_id(model_name)
    for base in _KNOWN_MODEL_FAMILIES:
        if canonical == base or canonical.startswith(f"{base}-"):
            return base
    return canonical


def _gemini_release(model_name: str) -> tuple[int, int] | None:
    """Parse the numeric Gemini release from a canonical model ID, if any."""
    match = _GEMINI_RELEASE_PATTERN.match(_canonical_model_id(model_name))
    if match is None:
        return None
    return int(match.group("major")), int(match.group("minor") or 0)


def _unsupported_prompt_options(model_name: str) -> frozenset[str]:
    """Return request options documented as unsupported for ``model_name``."""
    unsupported = _MODEL_UNSUPPORTED_OPTIONS.get(_model_family_id(model_name))
    if unsupported is not None:
        return unsupported
    release = _gemini_release(model_name)
    if release is not None and release >= _SAMPLING_DEPRECATION_RELEASE:
        return _SAMPLING_PARAM_OPTIONS
    return frozenset()


def _validate_google_prompt_model_options(model_name: str, options: Mapping[str, Any]) -> None:
    """Reject request options the selected model is documented not to support.

    Raises:
        ValueError: If ``options`` contains keys listed for ``model_name``
            in :data:`_MODEL_UNSUPPORTED_OPTIONS`, or if the documented
            sampling-parameter deprecation covers the model's release.
    """
    unsupported = _unsupported_prompt_options(model_name)
    # ``None`` explicitly selects the model default and is dropped before
    # dispatch, so it never triggers the unsupported-option error.
    requested = {key for key, value in options.items() if value is not None}
    offending = sorted(unsupported.intersection(requested))
    if offending:
        raise ValueError(
            f"Google model {model_name!r} does not support options {offending}: "
            "the Gemini API ignores these sampling parameters and rejects them "
            "in future model generations. Remove them from the request."
        )


def _validate_embedding_dimensions(model_name: str, dimensions: int | None) -> None:
    """Validate the embedding-dimensions configuration for ``model_name``.

    Raises:
        ValueError: If ``dimensions`` is omitted for a model without trusted
            metadata in :data:`_EMBEDDING_DIMS`, is not a positive integer,
            or falls outside the documented range for a known model.
    """
    family = _model_family_id(model_name)
    if dimensions is None:
        if family not in _EMBEDDING_DIMS:
            raise ValueError(
                f"Cannot derive embedding dimensions for Google model {model_name!r}. "
                "Pass dimensions=... or configure GoogleProvider(embedding_dimensions=...)."
            )
        return
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise ValueError(f"Embedding dimensions must be a positive integer, got {dimensions!r}.")
    if dimensions < 1:
        raise ValueError(f"Embedding dimensions must be a positive integer, got {dimensions!r}.")
    bounds = _EMBEDDING_DIM_RANGE.get(family)
    if bounds is not None and not bounds[0] <= dimensions <= bounds[1]:
        raise ValueError(
            f"Google model {model_name!r} supports output dimensionality "
            f"between {bounds[0]} and {bounds[1]}, got {dimensions}."
        )


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class GoogleProvider(Provider):
    """Provider backed by Google Generative AI (Gemini).

    Embed calls default to :attr:`DEFAULT_TEXT_EMBEDDER`. Prompt calls still
    require a model per call or through ``prompt_model``. Call-site arguments
    always win over constructor configuration.

    Args:
        name: Optional display-name override (default ``"google"``).
        prompt_model: Model used by ``get_prompter`` when the call does not
            pass ``model=...``.
        embedding_model: Model used by ``get_text_embedder`` when the call
            does not pass ``model=...``.
        embedding_dimensions: Trusted fixed output dimensionality used to
            type results for models without built-in metadata. Unlike an
            explicit call-level ``dimensions=...``, it is not sent as a
            server-side dimensionality override.

    All parameters are named; a mistyped keyword raises :class:`TypeError`
    instead of silently leaking into API request options.
    """

    DEFAULT_TEXT_EMBEDDER: ClassVar[str] = "gemini-embedding-2"

    def __init__(
        self,
        name: str | None = None,
        *,
        prompt_model: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        api_key: str | None = None,
        vertexai: bool | None = None,
        credentials: Any = None,
        project: str | None = None,
        location: str | None = None,
        base_url: str | None = None,
    ):
        self._name = name or "google"
        self._prompt_model = prompt_model
        self._embedding_model = embedding_model
        self._embedding_dimensions = embedding_dimensions
        self._client_options = capture_google_client(
            api_key=api_key,
            vertexai=vertexai,
            credentials=credentials,
            project=project,
            location=location,
            base_url=base_url,
        )

    @property
    def name(self) -> str:
        return self._name

    def get_text_embedder(
        self,
        model: str | None = None,
        dimensions: int | None = None,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> TextEmbedderDescriptor:
        """Build an embedder descriptor for the selected or default model.

        Raises:
            ValueError: If dimensions cannot be resolved for the selected
                model or the model/option combination is invalid.
        """
        resolved_options = dict(options or {})
        model_name = model if model is not None else self._embedding_model
        if model_name is None:
            model_name = self.DEFAULT_TEXT_EMBEDDER
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                f"Google embedding model must be a non-empty string, got {model_name!r}. "
                "Pass model=... or configure GoogleProvider(embedding_model=...)."
            )
        request_dimensions = dimensions
        if dimensions is None and _model_family_id(model_name) not in _EMBEDDING_DIMS:
            dimensions = self._embedding_dimensions
        return GoogleTextEmbedderDescriptor(
            model_name=model_name,
            provider_name=self._name,
            dimensions=dimensions,
            request_dimensions=request_dimensions,
            options=resolved_options,
            client_options=self._client_options,
        )

    def _media_embedder(
        self, kind: str, model: str | None, dimensions: int | None, options: Mapping[str, Any] | None
    ) -> Any:
        from vane.ai.providers._google_multimodal import (
            GoogleAudioEmbedderDescriptor,
            GoogleImageEmbedderDescriptor,
            GoogleMultimodalEmbedderDescriptor,
            GoogleVideoEmbedderDescriptor,
        )

        text = cast(
            GoogleTextEmbedderDescriptor, self.get_text_embedder(model=model, dimensions=dimensions, options=options)
        )
        descriptor = {
            "audio": GoogleAudioEmbedderDescriptor,
            "image": GoogleImageEmbedderDescriptor,
            "video": GoogleVideoEmbedderDescriptor,
            "multimodal": GoogleMultimodalEmbedderDescriptor,
        }[kind]
        return descriptor(
            model_name=text.model_name,
            provider_name=text.provider_name,
            dimensions=text.get_dimensions(),
            request_dimensions=text.request_dimensions,
            options=text.options,
            client_options=text.client_options,
        )

    def get_audio_embedder(
        self, model: str | None = None, dimensions: int | None = None, *, options: Mapping[str, Any] | None = None
    ) -> AudioEmbedderDescriptor:
        return cast("AudioEmbedderDescriptor", self._media_embedder("audio", model, dimensions, options))

    def get_video_embedder(
        self, model: str | None = None, dimensions: int | None = None, *, options: Mapping[str, Any] | None = None
    ) -> VideoEmbedderDescriptor:
        return cast("VideoEmbedderDescriptor", self._media_embedder("video", model, dimensions, options))

    def get_image_embedder(
        self, model: str | None = None, dimensions: int | None = None, *, options: Mapping[str, Any] | None = None
    ) -> ImageEmbedderDescriptor:
        return cast("ImageEmbedderDescriptor", self._media_embedder("image", model, dimensions, options))

    def get_multimodal_embedder(
        self, model: str | None = None, dimensions: int | None = None, *, options: Mapping[str, Any] | None = None
    ) -> Any:
        return self._media_embedder("multimodal", model, dimensions, options)

    def get_prompter(
        self,
        model: str | None = None,
        system_message: str | None = None,
        return_format: dict[str, Any] | None = None,
        return_raw_response: bool = False,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> PrompterDescriptor:
        """Build a prompter descriptor for an explicitly selected model.

        Raises:
            ValueError: If neither ``model=...`` nor the provider's
                ``prompt_model`` is configured, or if the selected model
                does not support one of the requested options.
        """
        resolved_options = dict(options or {})
        model_name = model if model is not None else self._prompt_model
        if model_name is None:
            raise ValueError(
                "No prompt model configured for the Google provider. "
                "Pass model=... or configure GoogleProvider(prompt_model=...)."
            )
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                f"Google prompt model must be a non-empty string, got {model_name!r}. "
                "Pass model=... or configure GoogleProvider(prompt_model=...)."
            )
        return GooglePrompterDescriptor(
            model_name=model_name,
            provider_name=self._name,
            system_message=system_message,
            return_format=return_format,
            return_raw_response=return_raw_response,
            options=resolved_options,
            client_options=self._client_options,
        )


# ---------------------------------------------------------------------------
# Text Embedding
# ---------------------------------------------------------------------------


@dataclass
class GoogleTextEmbedderDescriptor(TextEmbedderDescriptor):
    """Serializable factory for a Google Generative AI text embedder.

    ``model_name`` is required. ``dimensions`` fixes the output type when the
    provider supplies metadata for an otherwise unknown model, while
    ``request_dimensions`` records only an explicit public call override.

    The default UDF ``batch_size`` retains the Gemini Developer API cap
    (:data:`_EMBED_BATCH_LIMIT`); the embedder chunks requests using the
    selected backend/model's limit after creating the client.
    """

    model_name: str
    provider_name: str = "google"
    dimensions: int | None = None
    request_dimensions: int | None = None
    options: dict[str, Any] = field(default_factory=dict)
    client_options: dict[str, Any] = field(default_factory=capture_google_client)

    def __post_init__(self) -> None:
        self.client_options = copy_client_options(self.client_options)
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("Google embedding model must be a non-empty string")
        unknown = sorted(set(self.options) - _EMBED_REQUEST_OPTIONS)
        if unknown:
            raise TypeError(f"Unsupported Google Embed option(s): {', '.join(unknown)}")
        validated_options = validate_closed_embed_options("google", self.options, relation=False)
        if _unsupported_prompt_options(self.model_name):
            raise ValueError(f"Google model {self.model_name!r} supports Prompt, not Embed")
        _validate_embedding_dimensions(self.model_name, self.dimensions)
        if _model_family_id(self.model_name) == "gemini-embedding-2":
            unsupported = sorted(
                option for option in ("task_type", "title") if validated_options.get(option) is not None
            )
            if unsupported:
                raise ValueError(
                    f"Google model {self.model_name!r} does not support embedding option(s): {', '.join(unsupported)}"
                )
        task_type = validated_options.get("task_type")
        title = validated_options.get("title")
        if title is not None and task_type != "RETRIEVAL_DOCUMENT":
            raise ValueError("Google embedding title is only valid with task_type='RETRIEVAL_DOCUMENT'")
        self.options = wrap_sensitive_options(validated_options)

    def get_provider(self) -> str:
        return self.provider_name

    def get_model(self) -> str:
        return self.model_name

    def get_options(self) -> Options:
        return dict(self.options)

    def get_dimensions(self) -> int:
        if self.dimensions is not None:
            return self.dimensions
        return _EMBEDDING_DIMS[_model_family_id(self.model_name)]

    def get_udf_options(self) -> UDFOptions:
        return UDFOptions(num_gpus=0)

    def is_async(self) -> bool:
        return True

    def instantiate(self) -> TextEmbedder:
        return GoogleTextEmbedder(
            options=self.options,
            client_options=self.client_options,
            model=self.model_name,
            dimensions=self.request_dimensions,
            provider_name=self.provider_name,
        )


class GoogleTextEmbedder(ManagedTextEmbedder):
    """Text embedder using Google Generative AI ``embed_content``."""

    def __init__(
        self,
        options: dict[str, Any],
        model: str,
        dimensions: int | None = None,
        provider_name: str = "google",
        client_options: dict[str, Any] | None = None,
    ):
        with _translate_missing_provider_dependency("google", "google.genai"):
            import google.genai as genai  # type: ignore[import-not-found, import-untyped, unused-ignore]
            from google.genai import types  # type: ignore[import-not-found, import-untyped, unused-ignore]

        options = unwrap_sensitive_options(options)
        client_options = capture_google_client() if client_options is None else client_options
        self._client = create_google_client(genai.Client, types, client_options)
        self._provider_name = provider_name
        self._model = model
        self._dimensions = dimensions
        self._options = dict(options)
        request_limit = _EMBED_BATCH_LIMIT
        # Vertex Gemini embeddings accept one input per call: 001 uses predict,
        # while 2/preview use embedContent and the SDK rejects multiple Content
        # objects before dispatch. Resource-qualified model names share the cap.
        if getattr(self._client, "vertexai", False) is True and _canonical_model_id(model).startswith(
            "gemini-embedding-"
        ):
            request_limit = 1
        self._request_batch_size = min(self._options.pop("request_batch_size", request_limit), request_limit)
        self._request_concurrency = self._options.pop("max_concurrency_per_actor", 1)

    async def aclose(self) -> None:
        """Release the SDK client's async connection pool on the owning loop."""
        await self._client.aio.aclose()

    async def embed_text(self, text: list[str]) -> list[Embedding]:
        maximum = getattr(self, "_request_batch_size", _EMBED_BATCH_LIMIT)
        batches = (
            (list(range(start, min(start + maximum, len(text)))), text[start : start + maximum])
            for start in range(0, len(text), maximum)
        )
        return await self._run_requests(batches, self._embed_batch, [None] * len(text))

    async def _embed_batch(self, text: list[str]) -> list[Embedding]:
        with _translate_missing_provider_dependency("google", "google.genai"):
            from google.genai import types  # type: ignore[import-not-found, import-untyped, unused-ignore]

        return await self._embed_contents([types.Content(parts=[types.Part.from_text(text=t)]) for t in text])

    async def _embed_contents(self, contents: list[Any], *, reject_truncation: bool = False) -> list[Embedding]:
        """One Content is one vector, including when it has multiple media parts."""
        config = dict(self._options)
        if self._dimensions is not None:
            config["output_dimensionality"] = self._dimensions
        kwargs: dict[str, Any] = {
            "model": self._model,
            "contents": contents,
        }
        if reject_truncation and self._client.vertexai:
            config["auto_truncate"] = False
        if config:
            kwargs["config"] = config
        retry_error = None
        capability_error: ProviderCapabilityError | None = None
        batch_error: _EmbeddingBatchError | None = None
        try:
            result = await self._client.aio.models.embed_content(**kwargs)
        except Exception as exc:
            # Classify the original fields before RetryAfterError sanitizes them.
            if _is_request_wide_error(exc):
                raise
            retry_error = _retry_after_error_from_google_error(exc)
            if retry_error is None and _is_embedding_capability_error(exc):
                capability_error = ProviderCapabilityError(
                    getattr(self, "_provider_name", "google"),
                    self._model,
                    "embedding endpoint/model",
                    original_error=exc,
                )
            elif retry_error is None:
                from vane.ai.functions import _provider_status_code

                # Google raises ValueError for SDK input validation (including
                # Pydantic response validation) and TypeError when deserializing
                # malformed response fields, such as a non-array embeddings value.
                # No vectors are available yet, so ignore mode must split the
                # batch to recover neighboring rows. Do not retain SDK inputs
                # or response values in the new exception or its context.
                if isinstance(exc, (ValueError, TypeError)) and _provider_status_code(exc) is None:
                    batch_error = _EmbeddingBatchError("Google embedding SDK could not validate the batch")
                else:
                    raise
        if retry_error is not None:
            raise retry_error from None
        if capability_error is not None:
            raise capability_error from None
        if batch_error is not None:
            raise batch_error from None
        chunk_embeddings = result.embeddings or []
        if len(chunk_embeddings) != len(contents):
            raise _EmbeddingBatchError(
                f"Google embed_content returned {len(chunk_embeddings)} embeddings for {len(contents)} inputs; "
                "embedding calls must preserve row count and order"
            )
        if reject_truncation and any(
            getattr(getattr(item, "statistics", None), "truncated", False) for item in chunk_embeddings
        ):
            raise _EmbeddingBatchError("Google truncated the embedding input; use smaller clips/text")
        return self._decode_response_vectors(chunk_embeddings, lambda item: np.array(item.values, dtype=np.float32))


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------


def _validate_google_prompt_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Validate options owned by the Google Prompt adapter."""

    copied = dict(options)
    unknown = sorted(set(copied) - _PROMPT_REQUEST_OPTIONS)
    if unknown:
        raise TypeError(f"Unsupported Google Prompt option(s): {', '.join(unknown)}")
    _require_prompt_number(copied, "temperature", minimum=0, nullable=True)
    _require_prompt_int(copied, "max_output_tokens", minimum=1, nullable=True)
    _require_prompt_int(copied, "top_k", minimum=0, nullable=True)
    _require_prompt_number(copied, "top_p", minimum=0, maximum=1, nullable=True)
    _validate_prompt_stop_sequences(copied)
    return copied


@dataclass
class GooglePrompterDescriptor(PrompterDescriptor):
    """Serializable factory for a basic Gemini multimodal prompter."""

    model_name: str
    provider_name: str = "google"
    system_message: str | None = None
    return_format: dict[str, Any] | None = None
    return_raw_response: bool = False
    options: dict[str, Any] = field(default_factory=dict)
    client_options: dict[str, Any] = field(default_factory=capture_google_client)

    def __post_init__(self) -> None:
        self.client_options = copy_client_options(self.client_options)
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("Google prompt model must be a non-empty string")
        validated_options = _validate_google_prompt_options(self.options)
        if _model_family_id(self.model_name) in _EMBEDDING_DIMS:
            raise ValueError(f"Google model {self.model_name!r} supports Embed, not Prompt")
        _validate_google_prompt_model_options(self.model_name, validated_options)
        self.options = wrap_sensitive_options(validated_options)

    def get_provider(self) -> str:
        return self.provider_name

    def get_model(self) -> str:
        return self.model_name

    def get_options(self) -> Options:
        return dict(self.options)

    def supported_media_mime_types(self) -> None:
        # FILE inputs also include audio, video, and documents. Google's
        # effective set varies by model, so the SDK/provider owns validation.
        return None

    def get_udf_options(self) -> UDFOptions:
        return UDFOptions(num_gpus=0)

    def instantiate(self) -> Prompter:
        return GooglePrompter(
            options=self.options,
            client_options=self.client_options,
            provider_name=self.provider_name,
            model=self.model_name,
            system_message=self.system_message,
            return_format=self.return_format,
            return_raw_response=self.return_raw_response,
        )


class GooglePrompter:
    """Async basic multimodal prompter using Gemini ``generate_content``."""

    def __init__(
        self,
        options: dict[str, Any],
        model: str,
        system_message: str | None = None,
        return_format: dict[str, Any] | None = None,
        return_raw_response: bool = False,
        provider_name: str = "google",
        client_options: dict[str, Any] | None = None,
    ) -> None:
        with _translate_missing_provider_dependency("google", "google.genai"):
            import google.genai as genai  # type: ignore[import-not-found, import-untyped, unused-ignore]
            from google.genai import types  # type: ignore[import-not-found, import-untyped, unused-ignore]

        options = unwrap_sensitive_options(options)
        client_options = capture_google_client() if client_options is None else client_options
        self._client = create_google_client(genai.Client, types, client_options)
        self._provider_name = provider_name
        self._model = model
        self._system_message = system_message
        self._return_format = return_format
        self._return_raw_response = return_raw_response
        self._options = {k: v for k, v in options.items() if k in _PROMPT_REQUEST_OPTIONS and v is not None}

    async def aclose(self) -> None:
        """Release the SDK client's async connection pool on the owning loop."""
        await self._client.aio.aclose()

    def _requested_capability(self) -> str:
        structured = getattr(self, "_return_format", None) is not None
        raw = getattr(self, "_return_raw_response", False)
        if structured and raw:
            return "structured Prompt generation with raw response body"
        if structured:
            return "structured Prompt generation"
        if raw:
            return "Prompt raw response body"
        return "basic multimodal Prompt generation"

    # --- Multimodal message processing -----------------------------------

    def _process_message(self, msg: Any) -> Any:
        with _translate_missing_provider_dependency("google", "google.genai"):
            from google.genai import types  # type: ignore[import-not-found, import-untyped, unused-ignore]

        if isinstance(msg, str):
            return types.Part.from_text(text=msg)
        if isinstance(msg, bytes):
            media_type = _IMAGE_MIME_POLICY.require_supported(msg)
            return types.Part.from_bytes(data=msg, mime_type=media_type)
        if isinstance(msg, PromptMedia):
            return types.Part.from_bytes(data=msg.data, mime_type=msg.content_type)
        raise TypeError(f"Unsupported Prompt content type: {type(msg).__name__}")

    # --- API call --------------------------------------------------------

    async def prompt(self, messages: tuple[Any, ...]) -> str | None:
        with _translate_missing_provider_dependency("google", "google.genai"):
            from google.genai import types  # type: ignore[import-not-found, import-untyped, unused-ignore]

        contents = [types.Content(role="user", parts=[self._process_message(message) for message in messages])]
        config_kwargs: dict[str, Any] = {}
        if self._system_message is not None:
            config_kwargs["system_instruction"] = self._system_message
        for k in ("temperature", "top_p", "top_k", "max_output_tokens", "stop_sequences"):
            if k in self._options:
                config_kwargs[k] = self._options[k]
        return_format = getattr(self, "_return_format", None)
        if return_format is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = return_format

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        retry_error = None
        capability_error: ProviderCapabilityError | None = None
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=cast(Any, contents),
                config=config,
            )
        except Exception as exc:
            retry_error = _retry_after_error_from_google_error(exc)
            if retry_error is None and _is_prompt_capability_error(exc):
                capability_error = ProviderCapabilityError(
                    self._provider_name,
                    self._model,
                    self._requested_capability(),
                    original_error=exc,
                )
            elif retry_error is None:
                raise
        if retry_error is not None:
            raise retry_error from None
        if capability_error is not None:
            raise capability_error from None

        if getattr(self, "_return_raw_response", False):
            return serialize_raw_response(
                response,
                exclude={"automatic_function_calling_history", "parsed", "sdk_http_response"},
            )

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            feedback = getattr(response, "prompt_feedback", None)
            reason = getattr(feedback, "block_reason", None) if feedback is not None else None
            raise _ProviderResultError(
                f"Google response from model {self._model!r} returned no candidate"
                + (
                    f" (prompt block reason {_terminal_state_label(reason, frozenset({'SAFETY', 'OTHER', 'BLOCKED_REASON_UNSPECIFIED'}))})"
                    if reason is not None
                    else ""
                )
            )
        candidate = candidates[0]
        finish_reason = getattr(candidate, "finish_reason", None)
        reason_value = getattr(finish_reason, "value", finish_reason)
        if reason_value != "STOP":
            raise _ProviderResultError(
                f"Google response from model {self._model!r} returned finish_reason "
                f"{_terminal_state_label(reason_value, frozenset({'STOP', 'MAX_TOKENS', 'SAFETY', 'RECITATION', 'OTHER'}))} "
                "for Prompt output; expected 'STOP'"
            )
        text = response.text
        return text if text else None
