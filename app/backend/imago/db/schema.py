"""SQLAlchemy Core schema for Imago's portable control-plane database.

Every table uses standard SQL types supported identically by SQLite and
PostgreSQL: no SQLite-specific DDL, triggers, or dialect-locked extensions.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

CONTROL_PLANE_DB_NAME = ".imago-control-plane.sqlite3"
CONTROL_PLANE_SCHEMA_VERSION = 1
DEFAULT_WORKSPACE_ID = "default"
DEFAULT_WORKSPACE_SLUG = "default"
DEFAULT_WORKSPACE_NAME = "Default Workspace"

METADATA = MetaData()

schema_meta = Table(
    "schema_meta",
    METADATA,
    Column("key", String(64), primary_key=True),
    Column("value", Text, nullable=False),
)

# ---------------------------------------------------------------------------
# Identity, workspaces, sessions, invitations, and personal access tokens
# ---------------------------------------------------------------------------

users = Table(
    "users",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column("email", String(320), nullable=True),
    Column("display_name", String(200), nullable=False),
    Column("avatar_url", String(1024), nullable=True),
    Column("role", String(16), nullable=False),  # 'admin' | 'member'
    Column("status", String(16), nullable=False),  # 'active' | 'disabled'
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("disabled_at", DateTime(timezone=True), nullable=True),
    Index("ix_users_role_status", "role", "status"),
    Index("ix_users_email", "email"),
)

user_identities = Table(
    "user_identities",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("provider_id", String(64), nullable=False),
    Column("issuer", String(512), nullable=False),
    Column("subject", String(255), nullable=False),
    Column("email", String(320), nullable=True),
    Column("display_name", String(200), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("issuer", "subject", name="uq_user_identities_issuer_subject"),
    Index("ix_user_identities_user_id", "user_id"),
)

workspaces = Table(
    "workspaces",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column("slug", String(64), nullable=False, unique=True),
    Column("name", String(120), nullable=False),
    Column("kind", String(16), nullable=False),  # 'personal' | 'shared'
    Column(
        "owner_user_id",
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("quota_storage_bytes", BigInteger, nullable=True),
    Column("quota_daily_jobs", Integer, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Index("ix_workspaces_owner_user_id", "owner_user_id"),
)

workspace_memberships = Table(
    "workspace_memberships",
    METADATA,
    Column(
        "workspace_id",
        String(36),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("role", String(16), nullable=False),  # 'owner' | 'editor' | 'viewer'
    Column("created_at", DateTime(timezone=True), nullable=False),
    Index("ix_workspace_memberships_user_id", "user_id"),
)

sessions = Table(
    "sessions",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("token_hash", String(64), nullable=False, unique=True),
    Column("user_agent", String(512), nullable=True),
    Column("ip_address", String(64), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("last_seen_at", DateTime(timezone=True), nullable=False),
    Column("idle_expires_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("revoked_at", DateTime(timezone=True), nullable=True),
    Index("ix_sessions_user_id", "user_id"),
    Index("ix_sessions_expires_at", "expires_at"),
)

setup_codes = Table(
    "setup_codes",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column("code_hash", String(64), nullable=False, unique=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("used_at", DateTime(timezone=True), nullable=True),
    Column(
        "used_by_user_id",
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Index("ix_setup_codes_expires_at", "expires_at"),
)

oidc_states = Table(
    "oidc_states",
    METADATA,
    Column("state", String(128), primary_key=True),
    Column("provider_id", String(64), nullable=False),
    Column("code_verifier", String(128), nullable=False),
    Column("nonce", String(128), nullable=False),
    Column("flow", String(16), nullable=False),  # 'login' | 'link'
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
    ),
    Column("invite_token_hash", String(64), nullable=True),
    Column("setup_code_hash", String(64), nullable=True),
    Column("redirect_to", String(512), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Index("ix_oidc_states_expires_at", "expires_at"),
)

invitations = Table(
    "invitations",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column("token_hash", String(64), nullable=False, unique=True),
    Column("email", String(320), nullable=True),
    Column("role", String(16), nullable=False),  # 'member' | 'admin'
    Column(
        "workspace_id",
        String(36),
        ForeignKey("workspaces.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column(
        "created_by_user_id",
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("used_at", DateTime(timezone=True), nullable=True),
    Column(
        "used_by_user_id",
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("revoked_at", DateTime(timezone=True), nullable=True),
    Index("ix_invitations_expires_at", "expires_at"),
)

access_tokens = Table(
    "access_tokens",
    METADATA,
    Column("id", String(16), primary_key=True),
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
    ),
    Column(
        "workspace_id",
        String(36),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("name", String(120), nullable=False),
    Column("scopes", String(128), nullable=False),  # comma-separated canonical scopes
    Column("secret_hash", String(64), nullable=False, unique=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=True),
    Column("last_used_at", DateTime(timezone=True), nullable=True),
    Column("revoked_at", DateTime(timezone=True), nullable=True),
    Index("ix_access_tokens_user_id", "user_id"),
    Index("ix_access_tokens_workspace_id", "workspace_id"),
)

system_settings = Table(
    "system_settings",
    METADATA,
    Column("key", String(64), primary_key=True),
    Column("value", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

audit_events = Table(
    "audit_events",
    METADATA,
    Column("id", String(36), primary_key=True),
    Column("actor_user_id", String(36), nullable=True),
    Column("action", String(64), nullable=False),
    Column("target_type", String(32), nullable=True),
    Column("target_id", String(64), nullable=True),
    Column("detail_json", Text, nullable=True),
    Column("ip_address", String(64), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Index("ix_audit_events_created_at", "created_at"),
)

# ---------------------------------------------------------------------------
# Authoritative image catalog & soft-delete trash (#281)
# ---------------------------------------------------------------------------

images = Table(
    "images",
    METADATA,
    Column("id", String(64), primary_key=True),
    Column(
        "workspace_id",
        String(36),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "owner_user_id",
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("job_id", String(64), nullable=True),
    Column("origin", String(16), nullable=False),  # 'source' | 'job' | 'idle'
    Column("relative_path", String(1024), nullable=False),
    Column("blob_key", String(512), nullable=False, unique=True),
    Column("thumbnail_key", String(512), nullable=True),
    Column("thumbnail_keys_json", Text, nullable=False, default="{}"),
    Column("revision", String(64), nullable=False),
    Column("format", String(16), nullable=False),  # 'PNG' | 'JPEG' | 'WEBP'
    Column("content_type", String(64), nullable=False),
    Column("size_bytes", BigInteger, nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("favorite", Boolean, nullable=False, default=False),
    Column("favorited_at", DateTime(timezone=True), nullable=True),
    Column("generation_data_json", Text, nullable=True),
    Column("search_text", Text, nullable=False, default=""),
    Column("visible_in_gallery", Boolean, nullable=False, default=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("modified_at_ns", BigInteger, nullable=False),
    Column("deleted_at", DateTime(timezone=True), nullable=True),
    Column("deleted_at_ns", BigInteger, nullable=True),
    Column("trash_entry_id", String(96), nullable=True, unique=True),
    Column("source_fs_path", Text, nullable=True),
    Column("source_fs_identity", String(128), nullable=True),
    Index("ix_images_workspace_deleted_order", "workspace_id", "deleted_at", "modified_at_ns"),
    Index("ix_images_workspace_origin_path", "workspace_id", "origin", "relative_path"),
    Index("ix_images_workspace_favorite", "workspace_id", "deleted_at", "favorite"),
    Index("ix_images_job_id", "job_id"),
    Index("ix_images_deleted_at", "deleted_at"),
)
