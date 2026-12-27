"""Authoritative Pydantic v2 wire schemas and OpenAPI 3.1.0 generator."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import models_json_schema

from .runtime import ApiRoute


#: How an image was made: the first directory of its key in its area
#: (docs/architecture/storage.md).
ImageOrigin = Literal["create", "workflow", "edit", "redraw", "compare", "batch", "source", "idle"]


class WireModel(BaseModel):
    """Base schema for API wire payloads; allows forward-compatible extra fields."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)


# --- Common envelopes ---


class ApiErrorDetail(WireModel):
    code: str
    message: str


class ApiErrorEnvelope(WireModel):
    error: ApiErrorDetail


# --- Service / Runtime ---


class HealthResponse(WireModel):
    status: str
    ready: bool
    readiness_error: str | None = None


class StorageDirectoryStatus(WireModel):
    path: str
    mount_point: str
    total_bytes: int
    free_bytes: int
    used_bytes: int
    used_percent: float


class RuntimeStatusResponse(WireModel):
    state: str
    ready: bool
    mode: str
    source_paused: bool = False
    readiness_error: str | None = None
    active_job: dict[str, Any] | None = None
    storage: list[StorageDirectoryStatus] = Field(default_factory=list)


class SourcePauseResponse(WireModel):
    source_paused: bool


class PerformanceResponse(WireModel):
    pass


class MemoryResponse(WireModel):
    residency: dict[str, Any]
    components: dict[str, Any]


# --- Generation Defaults / Models / LoRAs / Capabilities ---


class BackendModelRefWire(WireModel):
    """Normalized model reference in GET/PUT /v1/defaults."""

    backend_id: str
    model_label: str | None = None
    model_badge: str | None = None


class ComposerOptionsWire(WireModel):
    """Normalized composer options payload (model_backends keyed by backend_families)."""

    models: list[str]
    backend_families: dict[str, dict[str, Any]]
    model_backends: dict[str, BackendModelRefWire]
    sizes: list[dict[str, Any]] = Field(default_factory=list)
    enhancement_presets: list[dict[str, Any]] = Field(default_factory=list)
    output_formats: list[str] = Field(default_factory=list)


class GenerationDefaultsWireResponse(WireModel):
    """Authoritative wire response for GET /v1/defaults and PUT /v1/defaults."""

    recipe_id: str
    recipe_name: str
    recipe_revision: str | None = None
    params: dict[str, Any]
    output: dict[str, Any]
    options: ComposerOptionsWire


class SelectDefaultRecipeRequest(WireModel):
    recipe_id: str


class LorasCatalogResponse(WireModel):
    lora_collections: list[dict[str, Any]]


class ModelsCatalogResponse(WireModel):
    root: str
    models: list[dict[str, Any]]


class CapabilitiesResponse(WireModel):
    schema_version: int = Field(alias="schema")
    models: dict[str, dict[str, Any]]
    stages: dict[str, dict[str, Any]]


# --- Recipes ---


class RecipeRecordWire(WireModel):
    id: str
    name: str
    builtin: bool = False
    params: dict[str, Any]
    output: dict[str, Any]


class RecipesListResponse(WireModel):
    version: int
    default_recipe_id: str
    recipes: list[RecipeRecordWire]


class RecipeUpsertRequest(WireModel):
    name: str
    params: dict[str, Any]
    output: dict[str, Any] | None = None


class RecipeEnvelope(WireModel):
    recipe: RecipeRecordWire


# --- Jobs ---


class JobCountsWire(WireModel):
    queued: int = 0
    running: int = 0
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0


class JobRecordWire(WireModel):
    id: str
    state: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    prompt: str
    created_at: str
    output_subdir: str = ""
    result_paths: list[str] = Field(default_factory=list)


class JobsListResponse(WireModel):
    jobs: list[JobRecordWire]
    counts: JobCountsWire
    next_cursor: str | None = None


class JobEnvelope(WireModel):
    job: JobRecordWire


class JobProgramResponse(WireModel):
    program: dict[str, Any]


class SubmitJobRequest(WireModel):
    prompt: str = ""
    params: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    references: dict[str, Any] | None = None


class SubmitJobsBatchRequest(WireModel):
    job: SubmitJobRequest | None = None
    repeat: int | None = None
    items: list[SubmitJobRequest] | None = None


class SubmitJobsBatchResponse(WireModel):
    jobs: list[JobRecordWire]
    errors: list[dict[str, Any]] = Field(default_factory=list)


class PromoteJobRequest(WireModel):
    enhancement: dict[str, Any] | None = None


class CancelJobResponse(WireModel):
    cancelling: bool


class ClearQueuedJobsResponse(WireModel):
    cleared: int
    counts: JobCountsWire


class GenerationPreviewResponse(WireModel):
    pass


# --- Images & Favorites ---


class ImageUrlsWire(WireModel):
    image: str
    thumbnail: str
    generation_data: str


class ImageRecordWire(WireModel):
    id: str
    origin: ImageOrigin
    relative_path: str
    filename: str
    format: str
    width: int
    height: int
    size: int
    revision: str
    favorite: bool = False
    urls: ImageUrlsWire


class ImagesListResponse(WireModel):
    images: list[ImageRecordWire]
    next_cursor: str | None = None
    total: int
    favorites: int
    max_bulk_ids: int


class ImageEnvelope(WireModel):
    image: ImageRecordWire


class GenerationDataResponse(WireModel):
    pass


class BulkImageIdsRequest(WireModel):
    ids: list[str]


class BulkDeleteImagesResponse(WireModel):
    deleted: list[str]
    missing: list[str]
    failed: list[dict[str, Any]]


class FavoriteUpdateResponse(WireModel):
    image: ImageRecordWire
    favorites: int


# --- Trash ---


class TrashEntryUrls(WireModel):
    thumbnail: str


class TrashEntryWire(WireModel):
    id: str
    image_id: str
    origin: ImageOrigin
    path: str
    size: int
    favorite: bool
    deleted_at: str
    expires_at: str
    urls: TrashEntryUrls


class TrashListResponse(WireModel):
    entries: list[TrashEntryWire]
    total: int
    bytes: int
    retention_days: int


class TrashEntryIdsRequest(WireModel):
    ids: list[str]


class TrashRestoreResponse(WireModel):
    restored: list[str]
    missing: list[str]
    conflicts: list[str]


class TrashPurgeResponse(WireModel):
    purged: list[str]
    missing: list[str]


# --- Auth & Admin ---


class AuthProviderSummaryWire(WireModel):
    id: str
    kind: Literal["oidc", "github"]
    display_name: str


class AuthUserWire(WireModel):
    id: str
    email: str | None = None
    display_name: str
    avatar_url: str | None = None
    role: Literal["admin", "member"]
    workspace_id: str


class AuthMeResponse(WireModel):
    auth_enabled: bool
    authenticated: bool
    needs_setup: bool
    registration_mode: Literal["invite", "open"]
    user: AuthUserWire | None = None
    auth_kind: Literal["session", "pat", "anonymous"] | None = None
    scopes: list[str]
    providers: list[AuthProviderSummaryWire]


class AuthProvidersResponse(WireModel):
    auth_enabled: bool
    needs_setup: bool
    registration_mode: Literal["invite", "open"]
    providers: list[AuthProviderSummaryWire]


class AuthIdentityWire(WireModel):
    id: str
    provider_id: str
    issuer: str
    subject: str
    email: str | None = None
    display_name: str | None = None
    created_at: str | None = None


class AuthIdentitiesResponse(WireModel):
    identities: list[AuthIdentityWire]


class AuthLinkStartResponse(WireModel):
    authorize_url: str


class AdminUserWire(WireModel):
    id: str
    email: str | None = None
    display_name: str
    avatar_url: str | None = None
    role: Literal["admin", "member"]
    status: Literal["active", "disabled"]
    disabled: bool
    identity_count: int
    created_at: str | None = None
    updated_at: str | None = None
    disabled_at: str | None = None


class AdminUsersListResponse(WireModel):
    users: list[AdminUserWire]


class AdminUserEnvelope(WireModel):
    user: AdminUserWire


class AdminUserPatchRequest(WireModel):
    role: Literal["admin", "member"] | None = None
    disabled: bool | None = None


class AdminInvitationWire(WireModel):
    id: str
    email: str | None = None
    role: Literal["admin", "member"]
    status: Literal["pending", "used", "revoked", "expired"]
    created_at: str | None = None
    expires_at: str | None = None
    used_at: str | None = None
    revoked_at: str | None = None


class AdminInvitationsListResponse(WireModel):
    invitations: list[AdminInvitationWire]


class AdminInvitationCreateRequest(WireModel):
    email: str | None = None
    role: Literal["admin", "member"] = "member"
    expires_in_days: int = 7


class AdminInvitationCreateResponse(WireModel):
    invitation: AdminInvitationWire
    token: str
    invite_url: str


class AdminSettingsWire(WireModel):
    registration_mode: Literal["invite", "open"]
    public_origin: str | None = None
    session_idle_days: int
    session_max_days: int
    providers: list[AuthProviderSummaryWire]


class AdminSettingsEnvelope(WireModel):
    settings: AdminSettingsWire


class AdminSettingsPatchRequest(WireModel):
    registration_mode: Literal["invite", "open"]


# --- Access tokens ---


AccessTokenScope = Literal["read", "generate", "manage", "admin"]


class AccessTokenWire(WireModel):
    id: str
    name: str
    scopes: list[AccessTokenScope]
    user_id: str | None = None
    workspace_id: str
    created_at: str
    expires_at: str | None
    last_used_at: str | None


class AccessTokensListResponse(WireModel):
    tokens: list[AccessTokenWire]


class AccessTokenCreateRequest(WireModel):
    name: str
    scopes: list[AccessTokenScope]
    expires_in_days: int | None


class AccessTokenCreateResponse(WireModel):
    token: AccessTokenWire
    secret: str


class ImageDescriptionResponse(WireModel):
    description: str


# --- References ---


class ReferenceRecordWire(WireModel):
    id: str
    kind: str | None = None
    width: int
    height: int
    url: str
    thumbnail_url: str


class ReferencesListResponse(WireModel):
    references: list[ReferenceRecordWire]


class ReferenceEnvelope(WireModel):
    reference: ReferenceRecordWire


# --- Comparisons ---


class ComparisonOptionsResponse(WireModel):
    options: dict[str, Any]


class ComparisonsListResponse(WireModel):
    runs: list[dict[str, Any]]


class ComparisonEnvelope(WireModel):
    run: dict[str, Any]


class ComparisonPreviewResponse(WireModel):
    preview: dict[str, Any]


class ComparisonCreateRequest(WireModel):
    pass


class ComparisonRenameRequest(WireModel):
    name: str


class ComparisonReviewRequest(WireModel):
    pass


class ComparisonReviewResponse(WireModel):
    review: dict[str, Any]
    review_summary: dict[str, Any]


# --- Workflow Templates & Runs ---


class WorkflowTemplatesResponse(WireModel):
    version: int
    templates: list[dict[str, Any]]
    installed_models: list[str]
    max_slot_items: int
    output_side: dict[str, int]
    categories: list[dict[str, str]]


class WorkflowTemplateUpsertRequest(WireModel):
    pass


class WorkflowTemplateEnvelope(WireModel):
    template: dict[str, Any]


class WorkflowTemplatePreviewRequest(WireModel):
    kind: str | None = None
    image_ids: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    before_image_id: str | None = None
    before_reference_id: str | None = None
    after_image_id: str | None = None
    input_image_id: str | None = None
    input_reference_id: str | None = None
    aspect_ratio: str | None = None


class WorkflowRunsListResponse(WireModel):
    runs: list[dict[str, Any]]


class WorkflowRunEnvelope(WireModel):
    run: dict[str, Any]


class WorkflowRunPreviewResponse(WireModel):
    preview: dict[str, Any]


class WorkflowRunCreateRequest(WireModel):
    pass


class WorkflowRunCancelResponse(WireModel):
    run: dict[str, Any]
    cancelled_job_ids: list[str]


class WorkflowRunPromoteResponse(WireModel):
    run: dict[str, Any]
    promoted_job_ids: list[str]


class WorkflowRunRetryFailedResponse(WireModel):
    run: dict[str, Any]
    retried_indices: list[int]


class WorkflowRunExportReferencesResponse(WireModel):
    run_id: str
    kind: str
    references: list[dict[str, Any]]
    skipped_indices: list[int]


class WorkflowReferencesFromImagesRequest(WireModel):
    kind: Literal["source", "identity", "mask"] = "source"
    image_ids: list[str]


class WorkflowReferencesFromImagesResponse(WireModel):
    kind: str
    references: list[dict[str, Any]]
    skipped_ids: list[str]


# --- Edit Sessions ---


class EditSessionsListResponse(WireModel):
    sessions: list[dict[str, Any]]


class EditSessionEnvelope(WireModel):
    session: dict[str, Any]


class EditSessionTurnAcceptedResponse(WireModel):
    session: dict[str, Any]
    turn: dict[str, Any] | None = None


class EditSessionTurnPromoteResponse(WireModel):
    session: dict[str, Any]
    job: JobRecordWire


class EditSessionCreateRequest(WireModel):
    pass


class EditSessionPatchRequest(WireModel):
    name: str


class EditSessionTurnRequest(WireModel):
    pass


# --- Regions ---


class RegionsCapabilitiesResponse(WireModel):
    pass


class RegionsDetectRequest(WireModel):
    image_id: str | None = None
    preview_id: str | None = None
    reference_id: str | None = None
    image_data_url: str | None = None
    labels: list[str] | None = None
    threshold: float = 0.45
    max_regions: int = 16
    refine_masks: bool = True


class RegionsDetectResponse(WireModel):
    image: dict[str, int]
    regions: list[dict[str, Any]]
    elapsed_ms: float


class RegionsSegmentRequest(WireModel):
    image_id: str | None = None
    preview_id: str | None = None
    reference_id: str | None = None
    image_data_url: str | None = None
    points: list[dict[str, Any]] = Field(default_factory=list)
    box: list[float] | None = None


class RegionsSegmentResponse(WireModel):
    image: dict[str, int]
    elapsed_ms: float


class RegionsRedrawRequest(WireModel):
    image_id: str | None = None
    preview_id: str | None = None
    reference_id: str | None = None
    image_data_url: str | None = None
    regions: list[dict[str, Any]]
    save_to_gallery: bool = False
    format: Literal["jpg", "jpeg", "png", "webp"] | None = None
    quality: int = 95


class RegionsRedrawResponse(WireModel):
    preview_id: str
    preview_url: str
    width: int
    height: int
    total_ms: float
    regions_applied: list[dict[str, Any]]
    image: ImageRecordWire | None = None


class RegionsSaveRequest(WireModel):
    preview_id: str | None = None
    image_data_url: str | None = None
    source_image_id: str | None = None
    source_prompt: str | None = None
    format: Literal["jpg", "jpeg", "png", "webp"] | None = None
    quality: int = 95


_PATH_PARAM_RE = re.compile(r"\{([^}]+)\}")


def _schema_ref(model: type[BaseModel]) -> dict[str, str]:
    return {"$ref": f"#/components/schemas/{model.__name__}"}


def build_openapi_document(routes: Sequence[ApiRoute]) -> dict[str, Any]:
    """Generate a deterministic OpenAPI 3.1.0 schema from the live ASGI route table."""
    referenced_models: dict[str, type[BaseModel]] = {
        ApiErrorEnvelope.__name__: ApiErrorEnvelope,
    }
    for route in routes:
        if route.request_model is not None:
            referenced_models[route.request_model.__name__] = route.request_model
        if route.response_model is not None:
            referenced_models[route.response_model.__name__] = route.response_model

    model_pairs = [
        (model, "serialization")
        for _, model in sorted(referenced_models.items())
    ]
    _, top_schema = models_json_schema(
        model_pairs,
        ref_template="#/components/schemas/{model}",
    )
    schemas = dict(sorted(top_schema.get("$defs", {}).items()))

    paths: dict[str, dict[str, Any]] = {}
    for route in routes:
        method_key = route.method.lower()
        path_item = paths.setdefault(route.openapi_path, {})
        operation_id = (
            f"{method_key}_"
            + re.sub(r"[^a-zA-Z0-9]+", "_", route.openapi_path.strip("/")).strip("_")
        )
        operation: dict[str, Any] = {
            "operationId": operation_id,
            "summary": route.summary,
            "tags": [route.tag],
        }
        path_params = _PATH_PARAM_RE.findall(route.openapi_path)
        parameters: list[dict[str, Any]] = [
            {
                "name": name,
                "in": "path",
                "required": True,
                "schema": {"type": "string"},
            }
            for name in path_params
        ]
        for query_name in sorted(route.allowed_query):
            parameters.append(
                {
                    "name": query_name,
                    "in": "query",
                    "required": False,
                    "schema": {"type": "string"},
                }
            )
        if parameters:
            operation["parameters"] = parameters

        if route.body_kind == "json":
            schema_obj: dict[str, Any] = (
                _schema_ref(route.request_model)
                if route.request_model is not None
                else {"type": "object"}
            )
            operation["requestBody"] = {
                "required": True,
                "content": {"application/json": {"schema": schema_obj}},
            }
        elif route.body_kind == "image":
            operation["requestBody"] = {
                "required": True,
                "content": {
                    media_type: {"schema": {"type": "string", "format": "binary"}}
                    for media_type in ("image/jpeg", "image/png", "image/webp")
                },
            }

        responses: dict[str, Any] = {}
        status_key = str(route.response_status)
        if route.response_status == 204:
            responses[status_key] = {"description": "No Content"}
        elif route.response_media_type == "application/json":
            resp_schema: dict[str, Any] = (
                _schema_ref(route.response_model)
                if route.response_model is not None
                else {"type": "object"}
            )
            responses[status_key] = {
                "description": "Success",
                "content": {"application/json": {"schema": resp_schema}},
            }
        else:
            responses[status_key] = {
                "description": "Success",
                "content": {
                    route.response_media_type: {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            }
        responses["default"] = {
            "description": "Error response",
            "content": {
                "application/json": {"schema": _schema_ref(ApiErrorEnvelope)}
            },
        }
        operation["responses"] = responses
        path_item[method_key] = operation

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Imago Local Control Plane API",
            "version": "1.0.0",
            "description": (
                "Authoritative HTTP/SSE contract for Imago Studio, MCP, and "
                "local automation clients."
            ),
        },
        "paths": dict(sorted(paths.items())),
        "components": {"schemas": schemas},
    }
