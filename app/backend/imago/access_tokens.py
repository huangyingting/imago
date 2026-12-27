"""Database-backed personal access tokens (PATs) for REST scripts and MCP clients.

Each token is stored in the control-plane ``access_tokens`` table as a SHA-256
hash of its secret (shown once on creation), bound to an optional owning
``user_id`` and ``workspace_id``, and scoped to fine-grained capabilities:

- ``read``: read-only access to catalog, jobs, defaults, and status
- ``generate``: ``read`` plus submitting/cancelling jobs, workflows, edits,
  comparisons, references, region redraws, and descriptions
- ``manage``: ``generate`` plus mutating trash, favorites, recipes, workflow
  templates, and defaults
- ``admin``: ``manage`` plus ``/v1/admin/*`` (also requires an active admin user)

PATs can never manage ``/v1/access-tokens`` or linked sign-in identities.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, insert, select, update

from .auth.service import AuthPrincipal
from .db.engine import ControlPlaneDatabase
from .db.schema import DEFAULT_WORKSPACE_ID, access_tokens, users

TOKEN_PREFIX = "imago_pat_"
SCOPES: tuple[str, ...] = ("read", "generate", "manage", "admin")
_SCOPE_SET = frozenset(SCOPES)
MAX_TOKENS_PER_USER = 100
MAX_NAME_LENGTH = 80
MAX_EXPIRY_DAYS = 3650
#: ``last_used_at`` is updated at most this often per token.
LAST_USED_RESOLUTION = timedelta(hours=1)

TOKEN_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_SECRET_PATTERN = re.compile(rf"{TOKEN_PREFIX}([0-9a-f]{{12}})_[A-Za-z0-9_-]{{43}}")

_GENERATE_PREFIXES = (
    "/v1/jobs",
    "/v1/workflows",
    "/v1/edits",
    "/v1/comparisons",
    "/v1/regions",
    "/v1/references",
)


class AccessTokenError(ValueError):
    """A token request the store refuses."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    dt = _as_utc(value)
    return dt.isoformat(timespec="seconds") if dt is not None else None


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("ascii")).hexdigest()


def normalize_scopes(scopes: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and return a canonical ordered tuple of PAT scopes."""
    if isinstance(scopes, str):
        raw = [part.strip().lower() for part in scopes.split(",") if part.strip()]
    elif isinstance(scopes, Sequence):
        raw = [str(part).strip().lower() for part in scopes if isinstance(part, str) and part.strip()]
    else:
        raise AccessTokenError(f"scopes must be a non-empty list from: {', '.join(SCOPES)}")
    if not raw:
        raise AccessTokenError(f"scopes must contain at least one of: {', '.join(SCOPES)}")
    unknown = [s for s in raw if s not in _SCOPE_SET]
    if unknown:
        raise AccessTokenError(
            f"unknown scope {unknown[0]!r}; valid scopes are: {', '.join(SCOPES)}"
        )
    return tuple(scope for scope in SCOPES if scope in set(raw))


def required_scope_for_request(method: str, path: str) -> str:
    """Return the minimum capability scope required for an HTTP API request."""
    if path.startswith("/v1/admin"):
        return "admin"
    if method in {"GET", "HEAD"}:
        return "read"
    if path.startswith(_GENERATE_PREFIXES) or (
        path.startswith("/v1/images/") and path.endswith("/describe")
    ):
        return "generate"
    return "manage"


def scopes_allow(granted: frozenset[str] | tuple[str, ...], required: str) -> bool:
    """Evaluate hierarchical PAT capability scopes."""
    granted_set = frozenset(granted)
    if required == "read":
        return bool(granted_set & {"read", "generate", "manage", "admin"})
    if required == "generate":
        return bool(granted_set & {"generate", "manage", "admin"})
    if required == "manage":
        return bool(granted_set & {"manage", "admin"})
    if required == "admin":
        return "admin" in granted_set
    return False


@dataclass(frozen=True, slots=True)
class AccessToken:
    token_id: str
    name: str
    scopes: tuple[str, ...]
    user_id: str | None
    workspace_id: str
    created_at: str
    expires_at: str | None
    last_used_at: str | None
    secret_hash: str
    user_role: str = "admin"
    user_email: str | None = None
    user_display_name: str = "Personal Access Token"
    user_avatar_url: str | None = None

    def allows(self, method: str, path: str = "/v1/jobs") -> bool:
        required = required_scope_for_request(method, path)
        if required == "admin" and self.user_id is not None and self.user_role != "admin":
            return False
        return scopes_allow(self.scopes, required)

    def expired(self, now: datetime) -> bool:
        if self.expires_at is None:
            return False
        return datetime.fromisoformat(self.expires_at) <= now

    def as_principal(self) -> AuthPrincipal:
        effective_scopes = set(self.scopes)
        if self.user_id is not None and self.user_role != "admin":
            effective_scopes.discard("admin")
        return AuthPrincipal(
            user_id=self.user_id,
            email=self.user_email,
            display_name=self.user_display_name,
            avatar_url=self.user_avatar_url,
            role=self.user_role if self.user_id is not None else (
                "admin" if "admin" in self.scopes else "member"
            ),
            workspace_id=self.workspace_id,
            auth_kind="pat",
            scopes=frozenset(effective_scopes),
            token_id=self.token_id,
        )

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.token_id,
            "name": self.name,
            "scopes": list(self.scopes),
            "user_id": self.user_id,
            "workspace_id": self.workspace_id,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "last_used_at": self.last_used_at,
        }


def _decode_scopes(raw: str) -> tuple[str, ...]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return normalize_scopes(parsed)
    except (ValueError, AccessTokenError):
        pass
    return normalize_scopes(raw)


def _row_to_token(row: Any) -> AccessToken:
    return AccessToken(
        token_id=row.id,
        name=row.name,
        scopes=_decode_scopes(row.scopes),
        user_id=row.user_id,
        workspace_id=row.workspace_id,
        created_at=_iso(row.created_at) or "",
        expires_at=_iso(row.expires_at),
        last_used_at=_iso(row.last_used_at),
        secret_hash=row.secret_hash,
        user_role=getattr(row, "user_role", None) or "admin",
        user_email=getattr(row, "user_email", None),
        user_display_name=getattr(row, "user_display_name", None) or row.name,
        user_avatar_url=getattr(row, "user_avatar_url", None),
    )


class AccessTokenStore:
    """Control-plane database PAT store shared by the HTTP API, MCP server, and CLI."""

    def __init__(self, target: ControlPlaneDatabase | str | os.PathLike[str]) -> None:
        if isinstance(target, ControlPlaneDatabase):
            self.db = target
            self._owns_db = False
        else:
            self.db = ControlPlaneDatabase(target)
            self._owns_db = True

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def list(self, *, user_id: str | None = None) -> list[AccessToken]:
        stmt = (
            select(access_tokens)
            .where(access_tokens.c.revoked_at.is_(None))
            .order_by(access_tokens.c.created_at.desc())
        )
        if user_id is not None:
            stmt = stmt.where(access_tokens.c.user_id == user_id)
        with self.db.connect() as conn:
            rows = conn.execute(stmt).all()
        return [_row_to_token(row) for row in rows]

    def create(
        self,
        name: str,
        scopes: str | Sequence[str],
        expires_in_days: int | None,
        *,
        user_id: str | None = None,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        allow_admin_scope: bool = True,
    ) -> tuple[AccessToken, str]:
        """Create a PAT and return ``(token, plaintext_secret)``."""
        cleaned_name = name.strip() if isinstance(name, str) else ""
        if (
            not cleaned_name
            or len(cleaned_name) > MAX_NAME_LENGTH
            or any(ord(character) < 32 for character in cleaned_name)
        ):
            raise AccessTokenError(
                f"name must be 1 to {MAX_NAME_LENGTH} printable characters"
            )
        norm_scopes = normalize_scopes(scopes)
        if "admin" in norm_scopes and not allow_admin_scope:
            raise AccessTokenError("only administrators may create tokens with 'admin' scope")
        if expires_in_days is not None and (
            isinstance(expires_in_days, bool)
            or not isinstance(expires_in_days, int)
            or not 1 <= expires_in_days <= MAX_EXPIRY_DAYS
        ):
            raise AccessTokenError(
                f"expires_in_days must be 1 to {MAX_EXPIRY_DAYS}, or null for no expiry"
            )

        now = _utc_now()
        expires_at = (
            None if expires_in_days is None else now + timedelta(days=expires_in_days)
        )
        with self.db.begin() as conn:
            count_stmt = (
                select(func.count())
                .select_from(access_tokens)
                .where(access_tokens.c.revoked_at.is_(None))
            )
            if user_id is not None:
                count_stmt = count_stmt.where(access_tokens.c.user_id == user_id)
            active_count = int(conn.execute(count_stmt).scalar_one())
            if active_count >= MAX_TOKENS_PER_USER:
                raise AccessTokenError(
                    f"at most {MAX_TOKENS_PER_USER} active access tokens may exist"
                )
            token_id = secrets.token_hex(6)
            while (
                conn.execute(
                    select(access_tokens.c.id).where(access_tokens.c.id == token_id)
                ).first()
                is not None
            ):
                token_id = secrets.token_hex(6)

            secret = f"{TOKEN_PREFIX}{token_id}_{secrets.token_urlsafe(32)}"
            secret_hash = _hash(secret)
            conn.execute(
                insert(access_tokens).values(
                    id=token_id,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    name=cleaned_name,
                    scopes=json.dumps(list(norm_scopes)),
                    secret_hash=secret_hash,
                    created_at=now,
                    expires_at=expires_at,
                    last_used_at=None,
                    revoked_at=None,
                )
            )
            row = conn.execute(
                select(access_tokens).where(access_tokens.c.id == token_id)
            ).first()
        return _row_to_token(row), secret

    def revoke(self, token_id: str, *, user_id: str | None = None) -> bool:
        now = _utc_now()
        stmt = (
            update(access_tokens)
            .where(
                access_tokens.c.id == token_id,
                access_tokens.c.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        if user_id is not None:
            stmt = stmt.where(access_tokens.c.user_id == user_id)
        with self.db.begin() as conn:
            result = conn.execute(stmt)
        return int(result.rowcount or 0) > 0

    def authenticate(self, secret: str) -> AccessToken | None:
        """Return the live token matching ``secret``, or None."""
        match = _SECRET_PATTERN.fullmatch(secret)
        if match is None:
            return None
        token_id = match.group(1)
        now = _utc_now()
        with self.db.connect() as conn:
            row = conn.execute(
                select(
                    access_tokens.c.id,
                    access_tokens.c.user_id,
                    access_tokens.c.workspace_id,
                    access_tokens.c.name,
                    access_tokens.c.scopes,
                    access_tokens.c.secret_hash,
                    access_tokens.c.created_at,
                    access_tokens.c.expires_at,
                    access_tokens.c.last_used_at,
                    access_tokens.c.revoked_at,
                    users.c.role.label("user_role"),
                    users.c.email.label("user_email"),
                    users.c.display_name.label("user_display_name"),
                    users.c.avatar_url.label("user_avatar_url"),
                    users.c.status.label("user_status"),
                    users.c.disabled_at.label("user_disabled_at"),
                )
                .select_from(
                    access_tokens.outerjoin(users, access_tokens.c.user_id == users.c.id)
                )
                .where(access_tokens.c.id == token_id)
            ).first()
        if row is None or row.revoked_at is not None:
            return None
        if not hmac.compare_digest(row.secret_hash, _hash(secret)):
            return None
        if row.expires_at is not None and _as_utc(row.expires_at) <= now:  # type: ignore[operator]
            return None
        # Reject tokens bound to a disabled or deleted user.
        if row.user_id is not None and (
            row.user_disabled_at is not None or row.user_status != "active"
        ):
            return None

        last_used = _as_utc(row.last_used_at)
        if last_used is None or (now - last_used) >= LAST_USED_RESOLUTION:
            try:
                with self.db.begin() as conn:
                    conn.execute(
                        update(access_tokens)
                        .where(access_tokens.c.id == token_id)
                        .values(last_used_at=now)
                    )
            except Exception:
                pass

        return _row_to_token(row)
