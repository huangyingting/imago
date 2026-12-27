"""Server-side authentication, identity linking, invitations, sessions, and admin operations."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from sqlalchemy import and_, delete, func, insert, select, update

from ..db.engine import ControlPlaneDatabase
from ..db.schema import (
    DEFAULT_WORKSPACE_ID,
    audit_events,
    invitations,
    oidc_states,
    sessions,
    setup_codes,
    system_settings,
    user_identities,
    users,
    workspace_memberships,
    workspaces,
)
from .config import AuthConfig, REGISTRATION_MODES
from .oidc import (
    ExternalIdentity,
    GitHubOAuthClient,
    IdentityProviderError,
    OidcProviderClient,
    build_provider_client,
    pkce_pair,
)

OIDC_STATE_TTL = timedelta(minutes=10)
SESSION_SLIDE_INTERVAL = timedelta(hours=1)
DEFAULT_SETUP_CODE_TTL_MINUTES = 30
DEFAULT_INVITE_EXPIRY_DAYS = 7
MAX_INVITE_EXPIRY_DAYS = 90
SETTING_REGISTRATION_MODE = "auth.registration_mode"


class AuthError(ValueError):
    """Base error for authentication / authorization failures."""

    def __init__(self, code: str, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True, slots=True)
class AuthPrincipal:
    """Authenticated caller resolved from a server-side session cookie or PAT."""

    user_id: str | None
    email: str | None
    display_name: str
    avatar_url: str | None
    role: str  # 'admin' | 'member'
    workspace_id: str
    auth_kind: str  # 'session' | 'pat' | 'anonymous'
    scopes: frozenset[str]
    session_id: str | None = None
    token_id: str | None = None

    def is_admin(self) -> bool:
        return self.role == "admin"

    def as_user_json(self) -> dict[str, Any] | None:
        if self.user_id is None:
            return None
        return {
            "id": self.user_id,
            "email": self.email,
            "display_name": self.display_name,
            "avatar_url": self.avatar_url,
            "role": self.role,
            "workspace_id": self.workspace_id,
        }


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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


def _sanitize_redirect(target: str | None) -> str:
    if not target or not isinstance(target, str):
        return "/"
    trimmed = target.strip()
    if not trimmed.startswith("/") or trimmed.startswith("//") or "\\" in trimmed:
        return "/"
    return trimmed[:512]


class AuthRateLimiter:
    """Per-IP sliding-window rate limiter for sign-in endpoints."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._buckets) > 4096:
                stale = [
                    k for k, q in self._buckets.items() if not q or q[-1] < cutoff
                ]
                for k in stale:
                    self._buckets.pop(k, None)
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class AuthService:
    """Coordinates OIDC/GitHub login, sessions, account linking, setup codes, and admin."""

    def __init__(
        self,
        db: ControlPlaneDatabase,
        config: AuthConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.db = db
        self.config = config or AuthConfig()
        self._http_client = http_client
        self._providers: dict[str, OidcProviderClient | GitHubOAuthClient] = {
            pid: build_provider_client(pcfg, http_client=http_client)
            for pid, pcfg in self.config.providers.items()
        }
        self.rate_limiter = AuthRateLimiter(
            max_requests=self.config.sign_in_rate_limit_per_minute,
            window_seconds=60.0,
        )

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def providers_summary(self) -> list[dict[str, Any]]:
        return [cfg.public_summary() for cfg in self.config.providers.values()]

    def registration_mode(self) -> str:
        with self.db.connect() as conn:
            row = conn.execute(
                select(system_settings.c.value).where(
                    system_settings.c.key == SETTING_REGISTRATION_MODE
                )
            ).first()
        if row is not None and row.value in REGISTRATION_MODES:
            return str(row.value)
        return self.config.registration_mode

    def needs_setup(self) -> bool:
        with self.db.connect() as conn:
            count = conn.execute(
                select(func.count())
                .select_from(users)
                .where(users.c.role == "admin", users.c.disabled_at.is_(None))
            ).scalar_one()
        return int(count) == 0

    def _audit(
        self,
        conn: Any,
        *,
        action: str,
        actor_user_id: str | None = None,
        target_type: str | None = None,
        target_id: str | None = None,
        detail: dict[str, Any] | None = None,
        ip_address: str | None = None,
    ) -> None:
        conn.execute(
            insert(audit_events).values(
                id=str(uuid.uuid4()),
                actor_user_id=actor_user_id,
                action=action,
                target_type=target_type,
                target_id=target_id,
                detail_json=json.dumps(detail) if detail else None,
                ip_address=ip_address,
                created_at=_utc_now(),
            )
        )

    # ------------------------------------------------------------------
    # First-admin setup code
    # ------------------------------------------------------------------

    def issue_setup_code(
        self,
        *,
        ttl_minutes: int = DEFAULT_SETUP_CODE_TTL_MINUTES,
    ) -> tuple[str, str, datetime]:
        """Generate a single-use first-admin setup code; returns ``(id, code, expires_at)``."""
        if not 1 <= ttl_minutes <= 1440:
            raise AuthError("invalid_request", "ttl_minutes must be between 1 and 1440")
        now = _utc_now()
        expires_at = now + timedelta(minutes=ttl_minutes)
        code_id = str(uuid.uuid4())
        plaintext = f"imago_setup_{secrets.token_urlsafe(24)}"
        with self.db.begin() as conn:
            conn.execute(
                insert(setup_codes).values(
                    id=code_id,
                    code_hash=_sha256(plaintext),
                    created_at=now,
                    expires_at=expires_at,
                )
            )
            self._audit(conn, action="auth.setup_code.issued", target_type="setup_code", target_id=code_id)
        return code_id, plaintext, expires_at

    # ------------------------------------------------------------------
    # OIDC / GitHub login + callback + account linking
    # ------------------------------------------------------------------

    def begin_login(
        self,
        provider_id: str,
        *,
        flow: str = "login",
        current_user_id: str | None = None,
        invite_token: str | None = None,
        setup_code: str | None = None,
        redirect_to: str | None = "/",
    ) -> tuple[str, str]:
        """Create PKCE/state/nonce row and return ``(authorization_url, state)``."""
        if not self.enabled:
            raise AuthError("auth_disabled", "authentication is not enabled", status=404)
        client = self._providers.get(provider_id)
        if client is None:
            raise AuthError("unknown_provider", f"unknown auth provider: {provider_id}", status=404)
        if flow not in {"login", "link"}:
            raise AuthError("invalid_request", "flow must be 'login' or 'link'")
        if flow == "link" and not current_user_id:
            raise AuthError("unauthenticated", "sign in before linking another provider", status=401)

        now = _utc_now()
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier, challenge = pkce_pair()
        safe_redirect = _sanitize_redirect(redirect_to)

        with self.db.begin() as conn:
            # Opportunistically clean up expired states.
            conn.execute(delete(oidc_states).where(oidc_states.c.expires_at < now))
            conn.execute(
                insert(oidc_states).values(
                    state=state,
                    provider_id=provider_id,
                    code_verifier=verifier,
                    nonce=nonce,
                    flow=flow,
                    user_id=current_user_id if flow == "link" else None,
                    invite_token_hash=_sha256(invite_token.strip()) if invite_token and invite_token.strip() else None,
                    setup_code_hash=_sha256(setup_code.strip()) if setup_code and setup_code.strip() else None,
                    redirect_to=safe_redirect,
                    created_at=now,
                    expires_at=now + OIDC_STATE_TTL,
                )
            )

        callback_url = self.config.callback_url(provider_id)
        try:
            auth_url = client.build_authorization_url(
                redirect_uri=callback_url,
                state=state,
                nonce=nonce,
                code_challenge=challenge,
            )
        except IdentityProviderError as exc:
            raise AuthError("provider_error", str(exc), status=502) from exc
        return auth_url, state

    def complete_callback(
        self,
        provider_id: str,
        *,
        code: str,
        state: str,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[str | None, dict[str, Any], str, bool]:
        """Verify state + PKCE + ID token and issue a session or link an identity.

        Returns ``(session_token_or_none, user_dict, redirect_to, was_link_flow)``.
        """
        if not self.enabled:
            raise AuthError("auth_disabled", "authentication is not enabled", status=404)
        client = self._providers.get(provider_id)
        if client is None:
            raise AuthError("unknown_provider", f"unknown auth provider: {provider_id}", status=404)
        if not code or not state:
            raise AuthError("invalid_callback", "missing authorization code or state", status=400)

        now = _utc_now()
        with self.db.begin() as conn:
            st_row = conn.execute(
                select(oidc_states).where(oidc_states.c.state == state)
            ).first()
            if st_row is not None:
                # Consume state immediately (single-use against replay).
                conn.execute(delete(oidc_states).where(oidc_states.c.state == state))

        if st_row is None or st_row.provider_id != provider_id:
            raise AuthError("invalid_state", "invalid or expired sign-in state", status=400)
        if _as_utc(st_row.expires_at) <= now:  # type: ignore[operator]
            raise AuthError("expired_state", "sign-in session expired; try again", status=400)

        callback_url = self.config.callback_url(provider_id)
        try:
            identity = client.exchange_and_verify(
                code=code,
                redirect_uri=callback_url,
                code_verifier=st_row.code_verifier,
                expected_nonce=st_row.nonce,
            )
        except IdentityProviderError as exc:
            raise AuthError("provider_error", str(exc), status=401) from exc

        self._check_allowed_domains(provider_id, identity)

        if st_row.flow == "link":
            user_dict = self._link_identity(
                user_id=st_row.user_id,
                identity=identity,
                ip_address=ip_address,
            )
            return None, user_dict, st_row.redirect_to, True

        session_token, user_dict = self._resolve_or_register_and_create_session(
            identity=identity,
            invite_token_hash=st_row.invite_token_hash,
            setup_code_hash=st_row.setup_code_hash,
            user_agent=user_agent,
            ip_address=ip_address,
        )
        return session_token, user_dict, st_row.redirect_to, False

    def _check_allowed_domains(self, provider_id: str, identity: ExternalIdentity) -> None:
        pcfg = self.config.providers[provider_id]
        if not pcfg.allowed_domains:
            return
        if not identity.email or not identity.email_verified or "@" not in identity.email:
            raise AuthError(
                "domain_forbidden",
                "a verified email address is required for this sign-in provider",
                status=403,
            )
        domain = identity.email.rsplit("@", 1)[1].lower()
        if domain not in pcfg.allowed_domains:
            raise AuthError(
                "domain_forbidden",
                f"email domain '{domain}' is not allowed for this sign-in provider",
                status=403,
            )

    def _link_identity(
        self,
        *,
        user_id: str,
        identity: ExternalIdentity,
        ip_address: str | None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self.db.begin() as conn:
            u_row = conn.execute(select(users).where(users.c.id == user_id)).first()
            if u_row is None or u_row.disabled_at is not None:
                raise AuthError("account_disabled", "account is disabled", status=403)
            existing = conn.execute(
                select(user_identities).where(
                    user_identities.c.issuer == identity.issuer,
                    user_identities.c.subject == identity.subject,
                )
            ).first()
            if existing is not None:
                if existing.user_id == user_id:
                    return self._user_row_to_json(conn, u_row)
                raise AuthError(
                    "identity_already_linked",
                    "this external account is already linked to another Imago user",
                    status=409,
                )
            ident_id = str(uuid.uuid4())
            conn.execute(
                insert(user_identities).values(
                    id=ident_id,
                    user_id=user_id,
                    provider_id=identity.provider_id,
                    issuer=identity.issuer,
                    subject=identity.subject,
                    email=identity.email,
                    display_name=identity.display_name,
                    created_at=now,
                )
            )
            self._audit(
                conn,
                action="auth.identity.linked",
                actor_user_id=user_id,
                target_type="user_identity",
                target_id=ident_id,
                detail={"provider_id": identity.provider_id, "issuer": identity.issuer},
                ip_address=ip_address,
            )
            return self._user_row_to_json(conn, u_row)

    def _resolve_or_register_and_create_session(
        self,
        *,
        identity: ExternalIdentity,
        invite_token_hash: str | None,
        setup_code_hash: str | None,
        user_agent: str | None,
        ip_address: str | None,
    ) -> tuple[str, dict[str, Any]]:
        now = _utc_now()
        with self.db.begin() as conn:
            # 1. Always look up strictly by (issuer, subject) — never auto-merge by email!
            ident_row = conn.execute(
                select(user_identities).where(
                    user_identities.c.issuer == identity.issuer,
                    user_identities.c.subject == identity.subject,
                )
            ).first()

            if ident_row is not None:
                u_row = conn.execute(
                    select(users).where(users.c.id == ident_row.user_id)
                ).first()
                if u_row is None or u_row.disabled_at is not None or u_row.status != "active":
                    raise AuthError("account_disabled", "this account has been disabled", status=403)
                # Refresh display metadata on sign-in.
                conn.execute(
                    update(users)
                    .where(users.c.id == u_row.id)
                    .values(
                        email=identity.email or u_row.email,
                        display_name=identity.display_name or u_row.display_name,
                        avatar_url=identity.avatar_url or u_row.avatar_url,
                        updated_at=now,
                    )
                )
                user_id = u_row.id
                self._audit(
                    conn,
                    action="auth.login",
                    actor_user_id=user_id,
                    detail={"provider_id": identity.provider_id},
                    ip_address=ip_address,
                )
            else:
                # 2. New user: check first-admin setup code, then invitation, then open mode.
                user_id = self._register_new_user_in_tx(
                    conn,
                    identity=identity,
                    invite_token_hash=invite_token_hash,
                    setup_code_hash=setup_code_hash,
                    now=now,
                    ip_address=ip_address,
                )

            session_token = self._create_session_in_tx(
                conn,
                user_id=user_id,
                user_agent=user_agent,
                ip_address=ip_address,
                now=now,
            )
            fresh_user = conn.execute(select(users).where(users.c.id == user_id)).first()
            return session_token, self._user_row_to_json(conn, fresh_user)

    def _register_new_user_in_tx(
        self,
        conn: Any,
        *,
        identity: ExternalIdentity,
        invite_token_hash: str | None,
        setup_code_hash: str | None,
        now: datetime,
        ip_address: str | None,
    ) -> str:
        role = "member"
        invite_workspace_id: str | None = None
        consumed_setup_id: str | None = None
        consumed_invite_id: str | None = None

        if setup_code_hash:
            sc_row = conn.execute(
                select(setup_codes).where(setup_codes.c.code_hash == setup_code_hash)
            ).first()
            if (
                sc_row is None
                or sc_row.used_at is not None
                or _as_utc(sc_row.expires_at) <= now  # type: ignore[operator]
            ):
                raise AuthError("invalid_setup_code", "setup code is invalid, used, or expired", status=403)
            active_admins = conn.execute(
                select(func.count())
                .select_from(users)
                .where(users.c.role == "admin", users.c.disabled_at.is_(None))
            ).scalar_one()
            if int(active_admins) > 0:
                raise AuthError("setup_already_complete", "an administrator already exists", status=409)
            role = "admin"
            consumed_setup_id = sc_row.id
        elif invite_token_hash:
            inv_row = conn.execute(
                select(invitations).where(invitations.c.token_hash == invite_token_hash)
            ).first()
            if (
                inv_row is None
                or inv_row.used_at is not None
                or inv_row.revoked_at is not None
                or _as_utc(inv_row.expires_at) <= now  # type: ignore[operator]
            ):
                raise AuthError("invalid_invitation", "invitation is invalid, revoked, or expired", status=403)
            if inv_row.email:
                if (
                    not identity.email
                    or not identity.email_verified
                    or identity.email.lower() != inv_row.email.lower()
                ):
                    raise AuthError(
                        "invitation_email_mismatch",
                        "this invitation is restricted to a different verified email address",
                        status=403,
                    )
            role = inv_row.role
            invite_workspace_id = inv_row.workspace_id
            consumed_invite_id = inv_row.id
        else:
            mode_row = conn.execute(
                select(system_settings.c.value).where(
                    system_settings.c.key == SETTING_REGISTRATION_MODE
                )
            ).first()
            mode = (
                str(mode_row.value)
                if mode_row is not None and mode_row.value in REGISTRATION_MODES
                else self.config.registration_mode
            )
            if mode != "open":
                raise AuthError(
                    "registration_closed",
                    "an invitation or admin setup code is required to create an account",
                    status=403,
                )
            if not identity.email or not identity.email_verified:
                raise AuthError(
                    "verified_email_required",
                    "a verified email address is required for self-registration",
                    status=403,
                )

        user_id = str(uuid.uuid4())
        conn.execute(
            insert(users).values(
                id=user_id,
                email=identity.email,
                display_name=identity.display_name,
                avatar_url=identity.avatar_url,
                role=role,
                status="active",
                created_at=now,
                updated_at=now,
                disabled_at=None,
            )
        )
        conn.execute(
            insert(user_identities).values(
                id=str(uuid.uuid4()),
                user_id=user_id,
                provider_id=identity.provider_id,
                issuer=identity.issuer,
                subject=identity.subject,
                email=identity.email,
                display_name=identity.display_name,
                created_at=now,
            )
        )

        # Every user gets membership in the default workspace plus their personal workspace.
        personal_ws_id = f"ws-{secrets.token_hex(8)}"
        conn.execute(
            insert(workspaces).values(
                id=personal_ws_id,
                slug=personal_ws_id,
                name=f"{identity.display_name}'s Workspace"[:120],
                kind="personal",
                owner_user_id=user_id,
                created_at=now,
            )
        )
        conn.execute(
            insert(workspace_memberships).values(
                workspace_id=personal_ws_id,
                user_id=user_id,
                role="owner",
                created_at=now,
            )
        )
        conn.execute(
            insert(workspace_memberships).values(
                workspace_id=DEFAULT_WORKSPACE_ID,
                user_id=user_id,
                role="owner" if role == "admin" else "editor",
                created_at=now,
            )
        )
        if invite_workspace_id and invite_workspace_id not in {DEFAULT_WORKSPACE_ID, personal_ws_id}:
            ws_exists = conn.execute(
                select(workspaces.c.id).where(workspaces.c.id == invite_workspace_id)
            ).first()
            if ws_exists is not None:
                conn.execute(
                    insert(workspace_memberships).values(
                        workspace_id=invite_workspace_id,
                        user_id=user_id,
                        role="editor",
                        created_at=now,
                    )
                )

        if consumed_setup_id is not None:
            conn.execute(
                update(setup_codes)
                .where(setup_codes.c.id == consumed_setup_id)
                .values(used_at=now, used_by_user_id=user_id)
            )
            self._audit(
                conn,
                action="auth.admin.bootstrapped",
                actor_user_id=user_id,
                target_type="setup_code",
                target_id=consumed_setup_id,
                ip_address=ip_address,
            )
        elif consumed_invite_id is not None:
            conn.execute(
                update(invitations)
                .where(invitations.c.id == consumed_invite_id)
                .values(used_at=now, used_by_user_id=user_id)
            )
            self._audit(
                conn,
                action="auth.invitation.accepted",
                actor_user_id=user_id,
                target_type="invitation",
                target_id=consumed_invite_id,
                ip_address=ip_address,
            )
        else:
            self._audit(
                conn,
                action="auth.user.registered",
                actor_user_id=user_id,
                detail={"provider_id": identity.provider_id, "mode": "open"},
                ip_address=ip_address,
            )
        return user_id

    # ------------------------------------------------------------------
    # Server-side sessions
    # ------------------------------------------------------------------

    def _create_session_in_tx(
        self,
        conn: Any,
        *,
        user_id: str,
        user_agent: str | None,
        ip_address: str | None,
        now: datetime,
    ) -> str:
        raw_token = secrets.token_urlsafe(32)
        idle_exp = now + timedelta(days=self.config.session_idle_days)
        abs_exp = now + timedelta(days=self.config.session_max_days)
        conn.execute(
            insert(sessions).values(
                id=str(uuid.uuid4()),
                user_id=user_id,
                token_hash=_sha256(raw_token),
                user_agent=(user_agent or "")[:512] or None,
                ip_address=(ip_address or "")[:64] or None,
                created_at=now,
                last_seen_at=now,
                idle_expires_at=min(idle_exp, abs_exp),
                expires_at=abs_exp,
                revoked_at=None,
            )
        )
        return raw_token

    def create_session_for_user(
        self,
        user_id: str,
        *,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> str:
        now = _utc_now()
        with self.db.begin() as conn:
            return self._create_session_in_tx(
                conn,
                user_id=user_id,
                user_agent=user_agent,
                ip_address=ip_address,
                now=now,
            )

    def authenticate_session(self, raw_token: str | None) -> AuthPrincipal | None:
        if not raw_token or len(raw_token) < 16:
            return None
        now = _utc_now()
        token_hash = _sha256(raw_token)
        with self.db.connect() as conn:
            row = conn.execute(
                select(
                    sessions.c.id.label("session_id"),
                    sessions.c.last_seen_at,
                    sessions.c.idle_expires_at,
                    sessions.c.expires_at,
                    sessions.c.revoked_at,
                    users.c.id.label("user_id"),
                    users.c.email,
                    users.c.display_name,
                    users.c.avatar_url,
                    users.c.role,
                    users.c.status,
                    users.c.disabled_at,
                )
                .select_from(sessions.join(users, sessions.c.user_id == users.c.id))
                .where(sessions.c.token_hash == token_hash)
            ).first()
        if row is None:
            return None
        if (
            row.revoked_at is not None
            or row.disabled_at is not None
            or row.status != "active"
            or _as_utc(row.expires_at) <= now  # type: ignore[operator]
            or _as_utc(row.idle_expires_at) <= now  # type: ignore[operator]
        ):
            return None

        # Slide idle expiration at most once per hour to avoid DB write amplification.
        last_seen = _as_utc(row.last_seen_at)
        if last_seen is None or (now - last_seen) >= SESSION_SLIDE_INTERVAL:
            new_idle = min(
                now + timedelta(days=self.config.session_idle_days),
                _as_utc(row.expires_at),  # type: ignore[arg-type]
            )
            with self.db.begin() as conn:
                conn.execute(
                    update(sessions)
                    .where(sessions.c.id == row.session_id, sessions.c.revoked_at.is_(None))
                    .values(last_seen_at=now, idle_expires_at=new_idle)
                )

        scopes = (
            frozenset({"read", "generate", "manage", "admin"})
            if row.role == "admin"
            else frozenset({"read", "generate", "manage"})
        )
        return AuthPrincipal(
            user_id=row.user_id,
            email=row.email,
            display_name=row.display_name,
            avatar_url=row.avatar_url,
            role=row.role,
            workspace_id=DEFAULT_WORKSPACE_ID,
            auth_kind="session",
            scopes=scopes,
            session_id=row.session_id,
        )

    def revoke_session(self, raw_token: str | None) -> bool:
        if not raw_token:
            return False
        now = _utc_now()
        with self.db.begin() as conn:
            result = conn.execute(
                update(sessions)
                .where(sessions.c.token_hash == _sha256(raw_token), sessions.c.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            return int(result.rowcount or 0) > 0

    def revoke_all_user_sessions(self, user_id: str) -> int:
        now = _utc_now()
        with self.db.begin() as conn:
            result = conn.execute(
                update(sessions)
                .where(sessions.c.user_id == user_id, sessions.c.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            return int(result.rowcount or 0)

    def build_session_cookie_header(self, raw_token: str) -> str:
        max_age = self.config.session_max_days * 86400
        parts = [
            f"{self.config.session_cookie_name}={raw_token}",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
            f"Max-Age={max_age}",
        ]
        if self.config.is_https_origin:
            parts.append("Secure")
        return "; ".join(parts)

    def build_clear_cookie_header(self) -> str:
        parts = [
            f"{self.config.session_cookie_name}=",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
            "Max-Age=0",
        ]
        if self.config.is_https_origin:
            parts.append("Secure")
        return "; ".join(parts)

    # ------------------------------------------------------------------
    # Account identity management
    # ------------------------------------------------------------------

    def list_identities(self, user_id: str) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                select(user_identities)
                .where(user_identities.c.user_id == user_id)
                .order_by(user_identities.c.created_at.asc())
            ).all()
        return [
            {
                "id": r.id,
                "provider_id": r.provider_id,
                "issuer": r.issuer,
                "subject": r.subject,
                "email": r.email,
                "display_name": r.display_name,
                "created_at": _iso(r.created_at),
            }
            for r in rows
        ]

    def unlink_identity(self, user_id: str, identity_id: str) -> None:
        with self.db.begin() as conn:
            rows = conn.execute(
                select(user_identities.c.id).where(user_identities.c.user_id == user_id)
            ).all()
            ids = {r.id for r in rows}
            if identity_id not in ids:
                raise AuthError("identity_not_found", "linked identity not found", status=404)
            if len(ids) <= 1:
                raise AuthError(
                    "last_identity",
                    "cannot unlink your only sign-in method",
                    status=409,
                )
            conn.execute(
                delete(user_identities).where(
                    user_identities.c.id == identity_id,
                    user_identities.c.user_id == user_id,
                )
            )
            self._audit(
                conn,
                action="auth.identity.unlinked",
                actor_user_id=user_id,
                target_type="user_identity",
                target_id=identity_id,
            )

    # ------------------------------------------------------------------
    # Admin operations (users, invitations, registration settings)
    # ------------------------------------------------------------------

    def _user_row_to_json(self, conn: Any, row: Any) -> dict[str, Any]:
        ident_count = conn.execute(
            select(func.count())
            .select_from(user_identities)
            .where(user_identities.c.user_id == row.id)
        ).scalar_one()
        return {
            "id": row.id,
            "email": row.email,
            "display_name": row.display_name,
            "avatar_url": row.avatar_url,
            "role": row.role,
            "status": row.status,
            "disabled": row.disabled_at is not None or row.status != "active",
            "identity_count": int(ident_count),
            "created_at": _iso(row.created_at),
            "updated_at": _iso(row.updated_at),
            "disabled_at": _iso(row.disabled_at),
        }

    def list_users(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                select(users).order_by(users.c.created_at.asc())
            ).all()
            return [self._user_row_to_json(conn, r) for r in rows]

    def update_user(
        self,
        *,
        actor_user_id: str | None,
        target_user_id: str,
        role: str | None = None,
        disabled: bool | None = None,
    ) -> dict[str, Any]:
        if role is not None and role not in {"admin", "member"}:
            raise AuthError("invalid_request", "role must be 'admin' or 'member'")
        if disabled is not None and not isinstance(disabled, bool):
            raise AuthError("invalid_request", "disabled must be a boolean")

        now = _utc_now()
        with self.db.begin() as conn:
            target = conn.execute(select(users).where(users.c.id == target_user_id)).first()
            if target is None:
                raise AuthError("user_not_found", "user not found", status=404)

            next_role = role if role is not None else target.role
            next_disabled = disabled if disabled is not None else (target.disabled_at is not None)

            # Never allow removing or disabling the last active administrator.
            if target.role == "admin" and target.disabled_at is None and (
                next_role != "admin" or next_disabled
            ):
                other_admins = conn.execute(
                    select(func.count())
                    .select_from(users)
                    .where(
                        users.c.role == "admin",
                        users.c.disabled_at.is_(None),
                        users.c.id != target_user_id,
                    )
                ).scalar_one()
                if int(other_admins) == 0:
                    raise AuthError(
                        "last_admin",
                        "cannot demote or disable the last active administrator",
                        status=409,
                    )

            conn.execute(
                update(users)
                .where(users.c.id == target_user_id)
                .values(
                    role=next_role,
                    status="disabled" if next_disabled else "active",
                    disabled_at=now if next_disabled else None,
                    updated_at=now,
                )
            )
            if next_disabled:
                # Immediately revoke all active sessions for the disabled user.
                conn.execute(
                    update(sessions)
                    .where(sessions.c.user_id == target_user_id, sessions.c.revoked_at.is_(None))
                    .values(revoked_at=now)
                )
            self._audit(
                conn,
                action="admin.user.updated",
                actor_user_id=actor_user_id,
                target_type="user",
                target_id=target_user_id,
                detail={"role": next_role, "disabled": next_disabled},
            )
            updated = conn.execute(select(users).where(users.c.id == target_user_id)).first()
            return self._user_row_to_json(conn, updated)

    def create_invitation(
        self,
        *,
        actor_user_id: str | None,
        email: str | None = None,
        role: str = "member",
        expires_in_days: int = DEFAULT_INVITE_EXPIRY_DAYS,
    ) -> tuple[dict[str, Any], str]:
        if role not in {"member", "admin"}:
            raise AuthError("invalid_request", "role must be 'member' or 'admin'")
        if (
            isinstance(expires_in_days, bool)
            or not isinstance(expires_in_days, int)
            or not 1 <= expires_in_days <= MAX_INVITE_EXPIRY_DAYS
        ):
            raise AuthError(
                "invalid_request",
                f"expires_in_days must be between 1 and {MAX_INVITE_EXPIRY_DAYS}",
            )
        norm_email: str | None = None
        if email is not None and str(email).strip():
            norm_email = str(email).strip().lower()
            if "@" not in norm_email or len(norm_email) > 320:
                raise AuthError("invalid_request", "email must be a valid address")

        now = _utc_now()
        expires_at = now + timedelta(days=expires_in_days)
        invite_id = str(uuid.uuid4())
        plaintext = f"imago_inv_{secrets.token_urlsafe(24)}"
        with self.db.begin() as conn:
            conn.execute(
                insert(invitations).values(
                    id=invite_id,
                    token_hash=_sha256(plaintext),
                    email=norm_email,
                    role=role,
                    workspace_id=DEFAULT_WORKSPACE_ID,
                    created_by_user_id=actor_user_id,
                    created_at=now,
                    expires_at=expires_at,
                    used_at=None,
                    used_by_user_id=None,
                    revoked_at=None,
                )
            )
            self._audit(
                conn,
                action="admin.invitation.created",
                actor_user_id=actor_user_id,
                target_type="invitation",
                target_id=invite_id,
                detail={"email": norm_email, "role": role},
            )
            row = conn.execute(select(invitations).where(invitations.c.id == invite_id)).first()
        return self._invite_row_to_json(row, now), plaintext

    def _invite_row_to_json(self, row: Any, now: datetime) -> dict[str, Any]:
        if row.revoked_at is not None:
            status = "revoked"
        elif row.used_at is not None:
            status = "used"
        elif _as_utc(row.expires_at) <= now:  # type: ignore[operator]
            status = "expired"
        else:
            status = "pending"
        return {
            "id": row.id,
            "email": row.email,
            "role": row.role,
            "status": status,
            "created_at": _iso(row.created_at),
            "expires_at": _iso(row.expires_at),
            "used_at": _iso(row.used_at),
            "revoked_at": _iso(row.revoked_at),
        }

    def list_invitations(self) -> list[dict[str, Any]]:
        now = _utc_now()
        with self.db.connect() as conn:
            rows = conn.execute(
                select(invitations).order_by(invitations.c.created_at.desc())
            ).all()
        return [self._invite_row_to_json(r, now) for r in rows]

    def revoke_invitation(self, *, actor_user_id: str | None, invite_id: str) -> None:
        now = _utc_now()
        with self.db.begin() as conn:
            result = conn.execute(
                update(invitations)
                .where(
                    and_(
                        invitations.c.id == invite_id,
                        invitations.c.revoked_at.is_(None),
                        invitations.c.used_at.is_(None),
                    )
                )
                .values(revoked_at=now)
            )
            if not result.rowcount:
                raise AuthError("invitation_not_found", "active invitation not found", status=404)
            self._audit(
                conn,
                action="admin.invitation.revoked",
                actor_user_id=actor_user_id,
                target_type="invitation",
                target_id=invite_id,
            )

    def get_settings(self) -> dict[str, Any]:
        return {
            "registration_mode": self.registration_mode(),
            "public_origin": self.config.public_origin,
            "session_idle_days": self.config.session_idle_days,
            "session_max_days": self.config.session_max_days,
            "providers": self.providers_summary(),
        }

    def update_settings(
        self,
        *,
        actor_user_id: str | None,
        registration_mode: str,
    ) -> dict[str, Any]:
        if registration_mode not in REGISTRATION_MODES:
            raise AuthError(
                "invalid_request",
                f"registration_mode must be one of: {', '.join(REGISTRATION_MODES)}",
            )
        now = _utc_now()
        with self.db.begin() as conn:
            existing = conn.execute(
                select(system_settings.c.key).where(
                    system_settings.c.key == SETTING_REGISTRATION_MODE
                )
            ).first()
            if existing is None:
                conn.execute(
                    insert(system_settings).values(
                        key=SETTING_REGISTRATION_MODE,
                        value=registration_mode,
                        updated_at=now,
                    )
                )
            else:
                conn.execute(
                    update(system_settings)
                    .where(system_settings.c.key == SETTING_REGISTRATION_MODE)
                    .values(value=registration_mode, updated_at=now)
                )
            self._audit(
                conn,
                action="admin.settings.updated",
                actor_user_id=actor_user_id,
                detail={"registration_mode": registration_mode},
            )
        return self.get_settings()
