// Auto-generated from backend/imago/openapi.json by tools/generate_api_types.mjs.
// Do not edit manually; regenerate with `cd app && npm run api:types`.

export const OPENAPI_VERSION = "3.1.0" as const;

export interface components {
  schemas: {
    AccessTokenCreateRequest: {
      expires_in_days: number | null;
      name: string;
      scopes: ("read" | "generate" | "manage" | "admin")[];
      [key: string]: unknown;
    };
    AccessTokenCreateResponse: {
      secret: string;
      token: components["schemas"]["AccessTokenWire"];
      [key: string]: unknown;
    };
    AccessTokenWire: {
      created_at: string;
      expires_at: string | null;
      id: string;
      last_used_at: string | null;
      name: string;
      scopes: ("read" | "generate" | "manage" | "admin")[];
      user_id?: string | null;
      workspace_id: string;
      [key: string]: unknown;
    };
    AccessTokensListResponse: {
      tokens: components["schemas"]["AccessTokenWire"][];
      [key: string]: unknown;
    };
    AdminInvitationCreateRequest: {
      email?: string | null;
      expires_in_days?: number;
      role?: "admin" | "member";
      [key: string]: unknown;
    };
    AdminInvitationCreateResponse: {
      invitation: components["schemas"]["AdminInvitationWire"];
      invite_url: string;
      token: string;
      [key: string]: unknown;
    };
    AdminInvitationWire: {
      created_at?: string | null;
      email?: string | null;
      expires_at?: string | null;
      id: string;
      revoked_at?: string | null;
      role: "admin" | "member";
      status: "pending" | "used" | "revoked" | "expired";
      used_at?: string | null;
      [key: string]: unknown;
    };
    AdminInvitationsListResponse: {
      invitations: components["schemas"]["AdminInvitationWire"][];
      [key: string]: unknown;
    };
    AdminSettingsEnvelope: {
      settings: components["schemas"]["AdminSettingsWire"];
      [key: string]: unknown;
    };
    AdminSettingsPatchRequest: {
      registration_mode: "invite" | "open";
      [key: string]: unknown;
    };
    AdminSettingsWire: {
      providers: components["schemas"]["AuthProviderSummaryWire"][];
      public_origin?: string | null;
      registration_mode: "invite" | "open";
      session_idle_days: number;
      session_max_days: number;
      [key: string]: unknown;
    };
    AdminUserEnvelope: {
      user: components["schemas"]["AdminUserWire"];
      [key: string]: unknown;
    };
    AdminUserPatchRequest: {
      disabled?: boolean | null;
      role?: "admin" | "member" | null;
      [key: string]: unknown;
    };
    AdminUserWire: {
      avatar_url?: string | null;
      created_at?: string | null;
      disabled: boolean;
      disabled_at?: string | null;
      display_name: string;
      email?: string | null;
      id: string;
      identity_count: number;
      role: "admin" | "member";
      status: "active" | "disabled";
      updated_at?: string | null;
      [key: string]: unknown;
    };
    AdminUsersListResponse: {
      users: components["schemas"]["AdminUserWire"][];
      [key: string]: unknown;
    };
    ApiErrorDetail: {
      code: string;
      message: string;
      [key: string]: unknown;
    };
    ApiErrorEnvelope: {
      error: components["schemas"]["ApiErrorDetail"];
      [key: string]: unknown;
    };
    AuthIdentitiesResponse: {
      identities: components["schemas"]["AuthIdentityWire"][];
      [key: string]: unknown;
    };
    AuthIdentityWire: {
      created_at?: string | null;
      display_name?: string | null;
      email?: string | null;
      id: string;
      issuer: string;
      provider_id: string;
      subject: string;
      [key: string]: unknown;
    };
    AuthLinkStartResponse: {
      authorize_url: string;
      [key: string]: unknown;
    };
    AuthMeResponse: {
      auth_enabled: boolean;
      auth_kind?: "session" | "pat" | "anonymous" | null;
      authenticated: boolean;
      needs_setup: boolean;
      providers: components["schemas"]["AuthProviderSummaryWire"][];
      registration_mode: "invite" | "open";
      scopes: string[];
      user?: components["schemas"]["AuthUserWire"] | null;
      [key: string]: unknown;
    };
    AuthProviderSummaryWire: {
      display_name: string;
      id: string;
      kind: "oidc" | "github";
      [key: string]: unknown;
    };
    AuthProvidersResponse: {
      auth_enabled: boolean;
      needs_setup: boolean;
      providers: components["schemas"]["AuthProviderSummaryWire"][];
      registration_mode: "invite" | "open";
      [key: string]: unknown;
    };
    AuthUserWire: {
      avatar_url?: string | null;
      display_name: string;
      email?: string | null;
      id: string;
      role: "admin" | "member";
      workspace_id: string;
      [key: string]: unknown;
    };
    BackendModelRefWire: {
      backend_id: string;
      model_badge?: string | null;
      model_label?: string | null;
      [key: string]: unknown;
    };
    BulkDeleteImagesResponse: {
      deleted: string[];
      failed: Record<string, unknown>[];
      missing: string[];
      [key: string]: unknown;
    };
    BulkImageIdsRequest: {
      ids: string[];
      [key: string]: unknown;
    };
    CancelJobResponse: {
      cancelling: boolean;
      [key: string]: unknown;
    };
    CapabilitiesResponse: {
      models: Record<string, Record<string, unknown>>;
      schema: number;
      stages: Record<string, Record<string, unknown>>;
      [key: string]: unknown;
    };
    ClearQueuedJobsResponse: {
      cleared: number;
      counts: components["schemas"]["JobCountsWire"];
      [key: string]: unknown;
    };
    ComparisonCreateRequest: {
      [key: string]: unknown;
    };
    ComparisonEnvelope: {
      run: Record<string, unknown>;
      [key: string]: unknown;
    };
    ComparisonOptionsResponse: {
      options: Record<string, unknown>;
      [key: string]: unknown;
    };
    ComparisonPreviewResponse: {
      preview: Record<string, unknown>;
      [key: string]: unknown;
    };
    ComparisonRenameRequest: {
      name: string;
      [key: string]: unknown;
    };
    ComparisonReviewRequest: {
      [key: string]: unknown;
    };
    ComparisonReviewResponse: {
      review: Record<string, unknown>;
      review_summary: Record<string, unknown>;
      [key: string]: unknown;
    };
    ComparisonsListResponse: {
      runs: Record<string, unknown>[];
      [key: string]: unknown;
    };
    ComposerOptionsWire: {
      backend_families: Record<string, Record<string, unknown>>;
      enhancement_presets?: Record<string, unknown>[];
      model_backends: Record<string, components["schemas"]["BackendModelRefWire"]>;
      models: string[];
      output_formats?: string[];
      sizes?: Record<string, unknown>[];
      [key: string]: unknown;
    };
    EditSessionCreateRequest: {
      [key: string]: unknown;
    };
    EditSessionEnvelope: {
      session: Record<string, unknown>;
      [key: string]: unknown;
    };
    EditSessionPatchRequest: {
      name: string;
      [key: string]: unknown;
    };
    EditSessionTurnAcceptedResponse: {
      session: Record<string, unknown>;
      turn?: Record<string, unknown> | null;
      [key: string]: unknown;
    };
    EditSessionTurnPromoteResponse: {
      job: components["schemas"]["JobRecordWire"];
      session: Record<string, unknown>;
      [key: string]: unknown;
    };
    EditSessionTurnRequest: {
      [key: string]: unknown;
    };
    EditSessionsListResponse: {
      sessions: Record<string, unknown>[];
      [key: string]: unknown;
    };
    FavoriteUpdateResponse: {
      favorites: number;
      image: components["schemas"]["ImageRecordWire"];
      [key: string]: unknown;
    };
    GenerationDataResponse: {
      [key: string]: unknown;
    };
    GenerationDefaultsWireResponse: {
      options: components["schemas"]["ComposerOptionsWire"];
      output: Record<string, unknown>;
      params: Record<string, unknown>;
      recipe_id: string;
      recipe_name: string;
      recipe_revision?: string | null;
      [key: string]: unknown;
    };
    GenerationPreviewResponse: {
      [key: string]: unknown;
    };
    HealthResponse: {
      readiness_error?: string | null;
      ready: boolean;
      status: string;
      [key: string]: unknown;
    };
    ImageDescriptionResponse: {
      description: string;
      [key: string]: unknown;
    };
    ImageEnvelope: {
      image: components["schemas"]["ImageRecordWire"];
      [key: string]: unknown;
    };
    ImageRecordWire: {
      favorite?: boolean;
      filename: string;
      format: string;
      height: number;
      id: string;
      origin: "create" | "workflow" | "edit" | "redraw" | "compare" | "batch" | "source" | "idle";
      relative_path: string;
      revision: string;
      size: number;
      urls: components["schemas"]["ImageUrlsWire"];
      width: number;
      [key: string]: unknown;
    };
    ImageUrlsWire: {
      generation_data: string;
      image: string;
      thumbnail: string;
      [key: string]: unknown;
    };
    ImagesListResponse: {
      favorites: number;
      images: components["schemas"]["ImageRecordWire"][];
      max_bulk_ids: number;
      next_cursor?: string | null;
      total: number;
      [key: string]: unknown;
    };
    JobCountsWire: {
      cancelled?: number;
      failed?: number;
      queued?: number;
      running?: number;
      succeeded?: number;
      [key: string]: unknown;
    };
    JobEnvelope: {
      job: components["schemas"]["JobRecordWire"];
      [key: string]: unknown;
    };
    JobProgramResponse: {
      program: Record<string, unknown>;
      [key: string]: unknown;
    };
    JobRecordWire: {
      created_at: string;
      id: string;
      output_subdir?: string;
      prompt: string;
      result_paths?: string[];
      state: "queued" | "running" | "succeeded" | "failed" | "cancelled";
      [key: string]: unknown;
    };
    JobsListResponse: {
      counts: components["schemas"]["JobCountsWire"];
      jobs: components["schemas"]["JobRecordWire"][];
      next_cursor?: string | null;
      [key: string]: unknown;
    };
    LorasCatalogResponse: {
      lora_collections: Record<string, unknown>[];
      [key: string]: unknown;
    };
    MemoryResponse: {
      components: Record<string, unknown>;
      residency: Record<string, unknown>;
      [key: string]: unknown;
    };
    ModelsCatalogResponse: {
      models: Record<string, unknown>[];
      root: string;
      [key: string]: unknown;
    };
    PerformanceResponse: {
      [key: string]: unknown;
    };
    PromoteJobRequest: {
      enhancement?: Record<string, unknown> | null;
      [key: string]: unknown;
    };
    RecipeEnvelope: {
      recipe: components["schemas"]["RecipeRecordWire"];
      [key: string]: unknown;
    };
    RecipeRecordWire: {
      builtin?: boolean;
      id: string;
      name: string;
      output: Record<string, unknown>;
      params: Record<string, unknown>;
      [key: string]: unknown;
    };
    RecipeUpsertRequest: {
      name: string;
      output?: Record<string, unknown> | null;
      params: Record<string, unknown>;
      [key: string]: unknown;
    };
    RecipesListResponse: {
      default_recipe_id: string;
      recipes: components["schemas"]["RecipeRecordWire"][];
      version: number;
      [key: string]: unknown;
    };
    ReferenceEnvelope: {
      reference: components["schemas"]["ReferenceRecordWire"];
      [key: string]: unknown;
    };
    ReferenceRecordWire: {
      height: number;
      id: string;
      kind?: string | null;
      thumbnail_url: string;
      url: string;
      width: number;
      [key: string]: unknown;
    };
    ReferencesListResponse: {
      references: components["schemas"]["ReferenceRecordWire"][];
      [key: string]: unknown;
    };
    RegionsCapabilitiesResponse: {
      [key: string]: unknown;
    };
    RegionsDetectRequest: {
      image_data_url?: string | null;
      image_id?: string | null;
      labels?: string[] | null;
      max_regions?: number;
      preview_id?: string | null;
      reference_id?: string | null;
      refine_masks?: boolean;
      threshold?: number;
      [key: string]: unknown;
    };
    RegionsDetectResponse: {
      elapsed_ms: number;
      image: Record<string, number>;
      regions: Record<string, unknown>[];
      [key: string]: unknown;
    };
    RegionsRedrawRequest: {
      format?: "jpg" | "jpeg" | "png" | "webp" | null;
      image_data_url?: string | null;
      image_id?: string | null;
      preview_id?: string | null;
      quality?: number;
      reference_id?: string | null;
      regions: Record<string, unknown>[];
      save_to_gallery?: boolean;
      [key: string]: unknown;
    };
    RegionsRedrawResponse: {
      height: number;
      image?: components["schemas"]["ImageRecordWire"] | null;
      preview_id: string;
      preview_url: string;
      regions_applied: Record<string, unknown>[];
      total_ms: number;
      width: number;
      [key: string]: unknown;
    };
    RegionsSaveRequest: {
      format?: "jpg" | "jpeg" | "png" | "webp" | null;
      image_data_url?: string | null;
      preview_id?: string | null;
      quality?: number;
      source_image_id?: string | null;
      source_prompt?: string | null;
      [key: string]: unknown;
    };
    RegionsSegmentRequest: {
      box?: number[] | null;
      image_data_url?: string | null;
      image_id?: string | null;
      points?: Record<string, unknown>[];
      preview_id?: string | null;
      reference_id?: string | null;
      [key: string]: unknown;
    };
    RegionsSegmentResponse: {
      elapsed_ms: number;
      image: Record<string, number>;
      [key: string]: unknown;
    };
    RuntimeStatusResponse: {
      active_job?: Record<string, unknown> | null;
      mode: string;
      readiness_error?: string | null;
      ready: boolean;
      source_paused?: boolean;
      state: string;
      storage?: components["schemas"]["StorageDirectoryStatus"][];
      [key: string]: unknown;
    };
    SelectDefaultRecipeRequest: {
      recipe_id: string;
      [key: string]: unknown;
    };
    SourcePauseResponse: {
      source_paused: boolean;
      [key: string]: unknown;
    };
    StorageDirectoryStatus: {
      free_bytes: number;
      mount_point: string;
      path: string;
      total_bytes: number;
      used_bytes: number;
      used_percent: number;
      [key: string]: unknown;
    };
    SubmitJobRequest: {
      output?: Record<string, unknown> | null;
      params?: Record<string, unknown> | null;
      prompt?: string;
      references?: Record<string, unknown> | null;
      [key: string]: unknown;
    };
    SubmitJobsBatchRequest: {
      items?: components["schemas"]["SubmitJobRequest"][] | null;
      job?: components["schemas"]["SubmitJobRequest"] | null;
      repeat?: number | null;
      [key: string]: unknown;
    };
    SubmitJobsBatchResponse: {
      errors?: Record<string, unknown>[];
      jobs: components["schemas"]["JobRecordWire"][];
      [key: string]: unknown;
    };
    TrashEntryIdsRequest: {
      ids: string[];
      [key: string]: unknown;
    };
    TrashEntryUrls: {
      thumbnail: string;
      [key: string]: unknown;
    };
    TrashEntryWire: {
      deleted_at: string;
      expires_at: string;
      favorite: boolean;
      id: string;
      image_id: string;
      origin: "create" | "workflow" | "edit" | "redraw" | "compare" | "batch" | "source" | "idle";
      path: string;
      size: number;
      urls: components["schemas"]["TrashEntryUrls"];
      [key: string]: unknown;
    };
    TrashListResponse: {
      bytes: number;
      entries: components["schemas"]["TrashEntryWire"][];
      retention_days: number;
      total: number;
      [key: string]: unknown;
    };
    TrashPurgeResponse: {
      missing: string[];
      purged: string[];
      [key: string]: unknown;
    };
    TrashRestoreResponse: {
      conflicts: string[];
      missing: string[];
      restored: string[];
      [key: string]: unknown;
    };
    WorkflowReferencesFromImagesRequest: {
      image_ids: string[];
      kind?: "source" | "identity" | "mask";
      [key: string]: unknown;
    };
    WorkflowReferencesFromImagesResponse: {
      kind: string;
      references: Record<string, unknown>[];
      skipped_ids: string[];
      [key: string]: unknown;
    };
    WorkflowRunCancelResponse: {
      cancelled_job_ids: string[];
      run: Record<string, unknown>;
      [key: string]: unknown;
    };
    WorkflowRunCreateRequest: {
      [key: string]: unknown;
    };
    WorkflowRunEnvelope: {
      run: Record<string, unknown>;
      [key: string]: unknown;
    };
    WorkflowRunExportReferencesResponse: {
      kind: string;
      references: Record<string, unknown>[];
      run_id: string;
      skipped_indices: number[];
      [key: string]: unknown;
    };
    WorkflowRunPreviewResponse: {
      preview: Record<string, unknown>;
      [key: string]: unknown;
    };
    WorkflowRunPromoteResponse: {
      promoted_job_ids: string[];
      run: Record<string, unknown>;
      [key: string]: unknown;
    };
    WorkflowRunRetryFailedResponse: {
      retried_indices: number[];
      run: Record<string, unknown>;
      [key: string]: unknown;
    };
    WorkflowRunsListResponse: {
      runs: Record<string, unknown>[];
      [key: string]: unknown;
    };
    WorkflowTemplateEnvelope: {
      template: Record<string, unknown>;
      [key: string]: unknown;
    };
    WorkflowTemplatePreviewRequest: {
      after_image_id?: string | null;
      aspect_ratio?: string | null;
      before_image_id?: string | null;
      before_reference_id?: string | null;
      image_ids?: string[];
      input_image_id?: string | null;
      input_reference_id?: string | null;
      kind?: string | null;
      labels?: string[];
      [key: string]: unknown;
    };
    WorkflowTemplateUpsertRequest: {
      [key: string]: unknown;
    };
    WorkflowTemplatesResponse: {
      categories: Record<string, string>[];
      installed_models: string[];
      max_slot_items: number;
      output_side: Record<string, number>;
      templates: Record<string, unknown>[];
      version: number;
      [key: string]: unknown;
    };
  };
}

export interface paths {
  "/health": {
    get: {
      operationId: "get_health";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["HealthResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/access-tokens": {
    get: {
      operationId: "get_v1_access_tokens";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AccessTokensListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_access_tokens";
      requestBody: {
        content: {
          "application/json": components["schemas"]["AccessTokenCreateRequest"];
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["AccessTokenCreateResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/access-tokens/{token_id}": {
    delete: {
      operationId: "delete_v1_access_tokens_token_id";
      parameters: {
        path: {
          token_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/admin/invitations": {
    get: {
      operationId: "get_v1_admin_invitations";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AdminInvitationsListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_admin_invitations";
      requestBody: {
        content: {
          "application/json": components["schemas"]["AdminInvitationCreateRequest"];
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["AdminInvitationCreateResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/admin/invitations/{invite_id}": {
    delete: {
      operationId: "delete_v1_admin_invitations_invite_id";
      parameters: {
        path: {
          invite_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/admin/settings": {
    get: {
      operationId: "get_v1_admin_settings";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AdminSettingsEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    patch: {
      operationId: "patch_v1_admin_settings";
      requestBody: {
        content: {
          "application/json": components["schemas"]["AdminSettingsPatchRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AdminSettingsEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/admin/users": {
    get: {
      operationId: "get_v1_admin_users";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AdminUsersListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/admin/users/{user_id}": {
    patch: {
      operationId: "patch_v1_admin_users_user_id";
      parameters: {
        path: {
          user_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["AdminUserPatchRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AdminUserEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/callback/{provider_id}": {
    get: {
      operationId: "get_v1_auth_callback_provider_id";
      parameters: {
        path: {
          provider_id: string;
        };
      };
      responses: {
        "302": {
          content: {
            "application/json": Record<string, unknown>;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/identities": {
    get: {
      operationId: "get_v1_auth_identities";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AuthIdentitiesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/identities/{identity_id}": {
    delete: {
      operationId: "delete_v1_auth_identities_identity_id";
      parameters: {
        path: {
          identity_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/link/{provider_id}": {
    post: {
      operationId: "post_v1_auth_link_provider_id";
      parameters: {
        path: {
          provider_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AuthLinkStartResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/login/{provider_id}": {
    get: {
      operationId: "get_v1_auth_login_provider_id";
      parameters: {
        path: {
          provider_id: string;
        };
      };
      responses: {
        "302": {
          content: {
            "application/json": Record<string, unknown>;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/logout": {
    post: {
      operationId: "post_v1_auth_logout";
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/me": {
    get: {
      operationId: "get_v1_auth_me";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AuthMeResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/auth/providers": {
    get: {
      operationId: "get_v1_auth_providers";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["AuthProvidersResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/capabilities": {
    get: {
      operationId: "get_v1_capabilities";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["CapabilitiesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/comparisons": {
    get: {
      operationId: "get_v1_comparisons";
      parameters: {
        query: {
          limit?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ComparisonsListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_comparisons";
      requestBody: {
        content: {
          "application/json": components["schemas"]["ComparisonCreateRequest"];
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["ComparisonEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/comparisons/options": {
    get: {
      operationId: "get_v1_comparisons_options";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ComparisonOptionsResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/comparisons/preview": {
    post: {
      operationId: "post_v1_comparisons_preview";
      requestBody: {
        content: {
          "application/json": components["schemas"]["ComparisonCreateRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ComparisonPreviewResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/comparisons/{run_id}": {
    get: {
      operationId: "get_v1_comparisons_run_id";
      parameters: {
        path: {
          run_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ComparisonEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    put: {
      operationId: "put_v1_comparisons_run_id";
      parameters: {
        path: {
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["ComparisonRenameRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ComparisonEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_comparisons_run_id";
      parameters: {
        path: {
          run_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/comparisons/{run_id}/export": {
    get: {
      operationId: "get_v1_comparisons_run_id_export";
      parameters: {
        path: {
          run_id: string;
        };
        query: {
          format?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/octet-stream": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/comparisons/{run_id}/review": {
    put: {
      operationId: "put_v1_comparisons_run_id_review";
      parameters: {
        path: {
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["ComparisonReviewRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ComparisonReviewResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/defaults": {
    get: {
      operationId: "get_v1_defaults";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["GenerationDefaultsWireResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    put: {
      operationId: "put_v1_defaults";
      requestBody: {
        content: {
          "application/json": components["schemas"]["SelectDefaultRecipeRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["GenerationDefaultsWireResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-references": {
    post: {
      operationId: "post_v1_edit_references";
      parameters: {
        query: {
          kind?: string;
        };
      };
      requestBody: {
        content: {
          "image/jpeg": string;
          "image/png": string;
          "image/webp": string;
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["ReferenceEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-sessions": {
    get: {
      operationId: "get_v1_edit_sessions";
      parameters: {
        query: {
          limit?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["EditSessionsListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_edit_sessions";
      requestBody: {
        content: {
          "application/json": components["schemas"]["EditSessionCreateRequest"];
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["EditSessionEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-sessions/{session_id}": {
    get: {
      operationId: "get_v1_edit_sessions_session_id";
      parameters: {
        path: {
          session_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["EditSessionEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    patch: {
      operationId: "patch_v1_edit_sessions_session_id";
      parameters: {
        path: {
          session_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["EditSessionPatchRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["EditSessionEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_edit_sessions_session_id";
      parameters: {
        path: {
          session_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-sessions/{session_id}/turns": {
    post: {
      operationId: "post_v1_edit_sessions_session_id_turns";
      parameters: {
        path: {
          session_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["EditSessionTurnRequest"];
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["EditSessionTurnAcceptedResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-sessions/{session_id}/turns/{turn_id}": {
    delete: {
      operationId: "delete_v1_edit_sessions_session_id_turns_turn_id";
      parameters: {
        path: {
          session_id: string;
          turn_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["EditSessionEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-sessions/{session_id}/turns/{turn_id}/promote": {
    post: {
      operationId: "post_v1_edit_sessions_session_id_turns_turn_id_promote";
      parameters: {
        path: {
          session_id: string;
          turn_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["EditSessionTurnPromoteResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/edit-sessions/{session_id}/turns/{turn_id}/retry": {
    post: {
      operationId: "post_v1_edit_sessions_session_id_turns_turn_id_retry";
      parameters: {
        path: {
          session_id: string;
          turn_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["EditSessionTurnAcceptedResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/events": {
    get: {
      operationId: "get_v1_events";
      parameters: {
        query: {
          last_event_id?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "text/event-stream": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/generation/validate": {
    post: {
      operationId: "post_v1_generation_validate";
      requestBody: {
        content: {
          "application/json": components["schemas"]["SubmitJobRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["GenerationPreviewResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/identity-references": {
    get: {
      operationId: "get_v1_identity_references";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ReferencesListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_identity_references";
      requestBody: {
        content: {
          "image/jpeg": string;
          "image/png": string;
          "image/webp": string;
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["ReferenceEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/identity-references/{reference_id}": {
    get: {
      operationId: "get_v1_identity_references_reference_id";
      parameters: {
        path: {
          reference_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "image/png": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/identity-references/{reference_id}/thumbnail": {
    get: {
      operationId: "get_v1_identity_references_reference_id_thumbnail";
      parameters: {
        path: {
          reference_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "image/webp": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images": {
    get: {
      operationId: "get_v1_images";
      parameters: {
        query: {
          cursor?: string;
          favorite?: string;
          limit?: string;
          origin?: string;
          q?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ImagesListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/archive": {
    post: {
      operationId: "post_v1_images_archive";
      requestBody: {
        content: {
          "application/json": components["schemas"]["BulkImageIdsRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/zip": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/delete": {
    post: {
      operationId: "post_v1_images_delete";
      requestBody: {
        content: {
          "application/json": components["schemas"]["BulkImageIdsRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["BulkDeleteImagesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/describe": {
    post: {
      operationId: "post_v1_images_describe";
      requestBody: {
        content: {
          "image/jpeg": string;
          "image/png": string;
          "image/webp": string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ImageDescriptionResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/resolve": {
    get: {
      operationId: "get_v1_images_resolve";
      parameters: {
        query: {
          path?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ImageEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/{image_id}": {
    get: {
      operationId: "get_v1_images_image_id";
      parameters: {
        path: {
          image_id: string;
        };
        query: {
          rev?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/octet-stream": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_images_image_id";
      parameters: {
        path: {
          image_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/{image_id}/describe": {
    post: {
      operationId: "post_v1_images_image_id_describe";
      parameters: {
        path: {
          image_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ImageDescriptionResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/{image_id}/favorite": {
    put: {
      operationId: "put_v1_images_image_id_favorite";
      parameters: {
        path: {
          image_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["FavoriteUpdateResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_images_image_id_favorite";
      parameters: {
        path: {
          image_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["FavoriteUpdateResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/{image_id}/generation-data": {
    get: {
      operationId: "get_v1_images_image_id_generation_data";
      parameters: {
        path: {
          image_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["GenerationDataResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/images/{image_id}/thumbnail": {
    get: {
      operationId: "get_v1_images_image_id_thumbnail";
      parameters: {
        path: {
          image_id: string;
        };
        query: {
          max_side?: string;
          rev?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "image/webp": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/jobs": {
    get: {
      operationId: "get_v1_jobs";
      parameters: {
        query: {
          cursor?: string;
          limit?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["JobsListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_jobs";
      requestBody: {
        content: {
          "application/json": components["schemas"]["SubmitJobRequest"];
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["JobEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_jobs";
      parameters: {
        query: {
          state?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ClearQueuedJobsResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/jobs/batch": {
    post: {
      operationId: "post_v1_jobs_batch";
      requestBody: {
        content: {
          "application/json": components["schemas"]["SubmitJobsBatchRequest"];
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["SubmitJobsBatchResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/jobs/{job_id}": {
    get: {
      operationId: "get_v1_jobs_job_id";
      parameters: {
        path: {
          job_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["JobEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_jobs_job_id";
      parameters: {
        path: {
          job_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["CancelJobResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/jobs/{job_id}/program": {
    get: {
      operationId: "get_v1_jobs_job_id_program";
      parameters: {
        path: {
          job_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["JobProgramResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/jobs/{job_id}/promote": {
    post: {
      operationId: "post_v1_jobs_job_id_promote";
      parameters: {
        path: {
          job_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["PromoteJobRequest"];
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["JobEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/loras": {
    get: {
      operationId: "get_v1_loras";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["LorasCatalogResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/memory": {
    get: {
      operationId: "get_v1_memory";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["MemoryResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/models": {
    get: {
      operationId: "get_v1_models";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["ModelsCatalogResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/performance": {
    get: {
      operationId: "get_v1_performance";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["PerformanceResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/program/preview": {
    post: {
      operationId: "post_v1_program_preview";
      requestBody: {
        content: {
          "application/json": components["schemas"]["SubmitJobRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["GenerationPreviewResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/recipes": {
    get: {
      operationId: "get_v1_recipes";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RecipesListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_recipes";
      requestBody: {
        content: {
          "application/json": components["schemas"]["RecipeUpsertRequest"];
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["RecipeEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/recipes/{recipe_id}": {
    put: {
      operationId: "put_v1_recipes_recipe_id";
      parameters: {
        path: {
          recipe_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["RecipeUpsertRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RecipeEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_recipes_recipe_id";
      parameters: {
        path: {
          recipe_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/regions/capabilities": {
    get: {
      operationId: "get_v1_regions_capabilities";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RegionsCapabilitiesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/regions/detect": {
    post: {
      operationId: "post_v1_regions_detect";
      requestBody: {
        content: {
          "application/json": components["schemas"]["RegionsDetectRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RegionsDetectResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/regions/previews/{preview_id}": {
    get: {
      operationId: "get_v1_regions_previews_preview_id";
      parameters: {
        path: {
          preview_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "image/png": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/regions/redraw": {
    post: {
      operationId: "post_v1_regions_redraw";
      requestBody: {
        content: {
          "application/json": components["schemas"]["RegionsRedrawRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RegionsRedrawResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/regions/save": {
    post: {
      operationId: "post_v1_regions_save";
      requestBody: {
        content: {
          "application/json": components["schemas"]["RegionsSaveRequest"];
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["ImageEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/regions/segment": {
    post: {
      operationId: "post_v1_regions_segment";
      requestBody: {
        content: {
          "application/json": components["schemas"]["RegionsSegmentRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RegionsSegmentResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/source/pause": {
    post: {
      operationId: "post_v1_source_pause";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["SourcePauseResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/source/resume": {
    post: {
      operationId: "post_v1_source_resume";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["SourcePauseResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/status": {
    get: {
      operationId: "get_v1_status";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["RuntimeStatusResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/trash": {
    get: {
      operationId: "get_v1_trash";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["TrashListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/trash/empty": {
    post: {
      operationId: "post_v1_trash_empty";
      responses: {
        "200": {
          content: {
            "application/json": Record<string, unknown>;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/trash/purge": {
    post: {
      operationId: "post_v1_trash_purge";
      requestBody: {
        content: {
          "application/json": components["schemas"]["TrashEntryIdsRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["TrashPurgeResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/trash/restore": {
    post: {
      operationId: "post_v1_trash_restore";
      requestBody: {
        content: {
          "application/json": components["schemas"]["TrashEntryIdsRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["TrashRestoreResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/trash/{entry_id}/thumbnail": {
    get: {
      operationId: "get_v1_trash_entry_id_thumbnail";
      parameters: {
        path: {
          entry_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "image/webp": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-references/from-images": {
    post: {
      operationId: "post_v1_workflow_references_from_images";
      requestBody: {
        content: {
          "application/json": components["schemas"]["WorkflowReferencesFromImagesRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowReferencesFromImagesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs": {
    get: {
      operationId: "get_v1_workflow_runs";
      parameters: {
        query: {
          limit?: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowRunsListResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_workflow_runs";
      requestBody: {
        content: {
          "application/json": components["schemas"]["WorkflowRunCreateRequest"];
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["WorkflowRunEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/preview": {
    post: {
      operationId: "post_v1_workflow_runs_preview";
      requestBody: {
        content: {
          "application/json": components["schemas"]["WorkflowRunCreateRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowRunPreviewResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/{run_id}": {
    get: {
      operationId: "get_v1_workflow_runs_run_id";
      parameters: {
        path: {
          run_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowRunEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_workflow_runs_run_id";
      parameters: {
        path: {
          run_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/{run_id}/cancel": {
    post: {
      operationId: "post_v1_workflow_runs_run_id_cancel";
      parameters: {
        path: {
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowRunCancelResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/{run_id}/export-references": {
    post: {
      operationId: "post_v1_workflow_runs_run_id_export_references";
      parameters: {
        path: {
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowRunExportReferencesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/{run_id}/items/{item_index}/retry": {
    post: {
      operationId: "post_v1_workflow_runs_run_id_items_item_index_retry";
      parameters: {
        path: {
          item_index: string;
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["WorkflowRunEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/{run_id}/promote": {
    post: {
      operationId: "post_v1_workflow_runs_run_id_promote";
      parameters: {
        path: {
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["WorkflowRunPromoteResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-runs/{run_id}/retry-failed": {
    post: {
      operationId: "post_v1_workflow_runs_run_id_retry_failed";
      parameters: {
        path: {
          run_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": Record<string, unknown>;
        };
      };
      responses: {
        "202": {
          content: {
            "application/json": components["schemas"]["WorkflowRunRetryFailedResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-templates": {
    get: {
      operationId: "get_v1_workflow_templates";
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowTemplatesResponse"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    post: {
      operationId: "post_v1_workflow_templates";
      requestBody: {
        content: {
          "application/json": components["schemas"]["WorkflowTemplateUpsertRequest"];
        };
      };
      responses: {
        "201": {
          content: {
            "application/json": components["schemas"]["WorkflowTemplateEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-templates/{template_id}": {
    put: {
      operationId: "put_v1_workflow_templates_template_id";
      parameters: {
        path: {
          template_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["WorkflowTemplateUpsertRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowTemplateEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_workflow_templates_template_id";
      parameters: {
        path: {
          template_id: string;
        };
      };
      responses: {
        "204": { content?: never };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-templates/{template_id}/preview": {
    post: {
      operationId: "post_v1_workflow_templates_template_id_preview";
      parameters: {
        path: {
          template_id: string;
        };
      };
      requestBody: {
        content: {
          "application/json": components["schemas"]["WorkflowTemplatePreviewRequest"];
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowTemplateEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
    delete: {
      operationId: "delete_v1_workflow_templates_template_id_preview";
      parameters: {
        path: {
          template_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "application/json": components["schemas"]["WorkflowTemplateEnvelope"];
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
  "/v1/workflow-templates/{template_id}/previews/{filename}": {
    get: {
      operationId: "get_v1_workflow_templates_template_id_previews_filename";
      parameters: {
        path: {
          filename: string;
          template_id: string;
        };
      };
      responses: {
        "200": {
          content: {
            "image/webp": string;
          };
        };
        default: {
          content: {
            "application/json": components["schemas"]["ApiErrorEnvelope"];
          };
        };
      };
    };
  };
}

export type ApiSchema<K extends keyof components["schemas"]> = components["schemas"][K];
export type ApiPath = keyof paths;
export type ApiOperationId =
  | "delete_v1_access_tokens_token_id"
  | "delete_v1_admin_invitations_invite_id"
  | "delete_v1_auth_identities_identity_id"
  | "delete_v1_comparisons_run_id"
  | "delete_v1_edit_sessions_session_id"
  | "delete_v1_edit_sessions_session_id_turns_turn_id"
  | "delete_v1_images_image_id"
  | "delete_v1_images_image_id_favorite"
  | "delete_v1_jobs"
  | "delete_v1_jobs_job_id"
  | "delete_v1_recipes_recipe_id"
  | "delete_v1_workflow_runs_run_id"
  | "delete_v1_workflow_templates_template_id"
  | "delete_v1_workflow_templates_template_id_preview"
  | "get_health"
  | "get_v1_access_tokens"
  | "get_v1_admin_invitations"
  | "get_v1_admin_settings"
  | "get_v1_admin_users"
  | "get_v1_auth_callback_provider_id"
  | "get_v1_auth_identities"
  | "get_v1_auth_login_provider_id"
  | "get_v1_auth_me"
  | "get_v1_auth_providers"
  | "get_v1_capabilities"
  | "get_v1_comparisons"
  | "get_v1_comparisons_options"
  | "get_v1_comparisons_run_id"
  | "get_v1_comparisons_run_id_export"
  | "get_v1_defaults"
  | "get_v1_edit_sessions"
  | "get_v1_edit_sessions_session_id"
  | "get_v1_events"
  | "get_v1_identity_references"
  | "get_v1_identity_references_reference_id"
  | "get_v1_identity_references_reference_id_thumbnail"
  | "get_v1_images"
  | "get_v1_images_image_id"
  | "get_v1_images_image_id_generation_data"
  | "get_v1_images_image_id_thumbnail"
  | "get_v1_images_resolve"
  | "get_v1_jobs"
  | "get_v1_jobs_job_id"
  | "get_v1_jobs_job_id_program"
  | "get_v1_loras"
  | "get_v1_memory"
  | "get_v1_models"
  | "get_v1_performance"
  | "get_v1_recipes"
  | "get_v1_regions_capabilities"
  | "get_v1_regions_previews_preview_id"
  | "get_v1_status"
  | "get_v1_trash"
  | "get_v1_trash_entry_id_thumbnail"
  | "get_v1_workflow_runs"
  | "get_v1_workflow_runs_run_id"
  | "get_v1_workflow_templates"
  | "get_v1_workflow_templates_template_id_previews_filename"
  | "patch_v1_admin_settings"
  | "patch_v1_admin_users_user_id"
  | "patch_v1_edit_sessions_session_id"
  | "post_v1_access_tokens"
  | "post_v1_admin_invitations"
  | "post_v1_auth_link_provider_id"
  | "post_v1_auth_logout"
  | "post_v1_comparisons"
  | "post_v1_comparisons_preview"
  | "post_v1_edit_references"
  | "post_v1_edit_sessions"
  | "post_v1_edit_sessions_session_id_turns"
  | "post_v1_edit_sessions_session_id_turns_turn_id_promote"
  | "post_v1_edit_sessions_session_id_turns_turn_id_retry"
  | "post_v1_generation_validate"
  | "post_v1_identity_references"
  | "post_v1_images_archive"
  | "post_v1_images_delete"
  | "post_v1_images_describe"
  | "post_v1_images_image_id_describe"
  | "post_v1_jobs"
  | "post_v1_jobs_batch"
  | "post_v1_jobs_job_id_promote"
  | "post_v1_program_preview"
  | "post_v1_recipes"
  | "post_v1_regions_detect"
  | "post_v1_regions_redraw"
  | "post_v1_regions_save"
  | "post_v1_regions_segment"
  | "post_v1_source_pause"
  | "post_v1_source_resume"
  | "post_v1_trash_empty"
  | "post_v1_trash_purge"
  | "post_v1_trash_restore"
  | "post_v1_workflow_references_from_images"
  | "post_v1_workflow_runs"
  | "post_v1_workflow_runs_preview"
  | "post_v1_workflow_runs_run_id_cancel"
  | "post_v1_workflow_runs_run_id_export_references"
  | "post_v1_workflow_runs_run_id_items_item_index_retry"
  | "post_v1_workflow_runs_run_id_promote"
  | "post_v1_workflow_runs_run_id_retry_failed"
  | "post_v1_workflow_templates"
  | "post_v1_workflow_templates_template_id_preview"
  | "put_v1_comparisons_run_id"
  | "put_v1_comparisons_run_id_review"
  | "put_v1_defaults"
  | "put_v1_images_image_id_favorite"
  | "put_v1_recipes_recipe_id"
  | "put_v1_workflow_templates_template_id";
