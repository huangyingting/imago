"""Authentication and identity provider configuration parsed from ``[auth]``."""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROVIDER_KINDS = ("oidc", "github")
REGISTRATION_MODES = ("invite", "open")
PROVIDER_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

DEFAULT_SESSION_IDLE_DAYS = 14
DEFAULT_SESSION_MAX_DAYS = 30
DEFAULT_SIGN_IN_RATE_LIMIT = 30

HTTPS_COOKIE_NAME = "__Host-imago_session"
HTTP_COOKIE_NAME = "imago_session"

GITHUB_ISSUER = "https://github.com"
DEFAULT_OIDC_SCOPES = ("openid", "profile", "email")
DEFAULT_GITHUB_SCOPES = ("read:user", "user:email")


def _optional_str(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _validate_origin(origin: str, label: str) -> str:
    parsed = urlsplit(origin.strip())
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"{label} must be a bare origin like 'https://imago.example.com'"
        )
    if parsed.scheme == "http":
        try:
            addr = ipaddress.ip_address(parsed.hostname)
            is_local = addr.is_loopback
        except ValueError:
            is_local = parsed.hostname.lower() == "localhost"
        if not is_local:
            raise ValueError(
                f"{label} must use https:// for non-loopback origins"
            )
    return f"{parsed.scheme}://{parsed.netloc}".lower()


@dataclass(frozen=True, slots=True)
class AuthProviderConfig:
    """One OIDC or GitHub OAuth sign-in provider configured under ``[auth.providers.<id>]``."""

    provider_id: str
    kind: str  # 'oidc' | 'github'
    display_name: str
    issuer: str
    client_id: str
    client_secret_env: str | None = None
    client_secret_file: str | None = None
    scopes: tuple[str, ...] = ()
    allowed_domains: tuple[str, ...] = ()
    #: Test-only explicit secret (never accepted from TOML files).
    _direct_secret: str | None = None

    def resolve_client_secret(self) -> str:
        if self._direct_secret is not None:
            return self._direct_secret
        if self.client_secret_env and self.client_secret_file:
            raise ValueError(
                f"auth.providers.{self.provider_id}: configure at most one of "
                "client-secret-env or client-secret-file"
            )
        if self.client_secret_env:
            value = os.environ.get(self.client_secret_env, "").strip()
            if not value:
                raise ValueError(
                    f"auth.providers.{self.provider_id}: environment variable "
                    f"{self.client_secret_env} is not set"
                )
            return value
        if self.client_secret_file:
            path = Path(self.client_secret_file).expanduser()
            value = path.read_text(encoding="utf-8").strip()
            if not value:
                raise ValueError(
                    f"auth.providers.{self.provider_id}: secret file {path} is empty"
                )
            return value
        raise ValueError(
            f"auth.providers.{self.provider_id} requires client-secret-env or client-secret-file"
        )

    def public_summary(self) -> dict[str, Any]:
        return {
            "id": self.provider_id,
            "kind": self.kind,
            "display_name": self.display_name,
        }

    @classmethod
    def from_mapping(cls, provider_id: str, raw: Mapping[str, Any]) -> AuthProviderConfig:
        if not PROVIDER_ID_PATTERN.fullmatch(provider_id):
            raise ValueError(
                f"invalid auth provider id {provider_id!r}; use lowercase alphanumerics, - or _"
            )
        if not isinstance(raw, Mapping):
            raise ValueError(f"[auth.providers.{provider_id}] must be a table")
        if "client-secret" in raw or "client_secret" in raw:
            raise ValueError(
                f"[auth.providers.{provider_id}] must not embed a plaintext client-secret; "
                "use client-secret-env or client-secret-file"
            )
        allowed = {
            "kind",
            "display-name",
            "issuer",
            "client-id",
            "client-secret-env",
            "client-secret-file",
            "scopes",
            "allowed-domains",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(
                f"unknown [auth.providers.{provider_id}] setting: {sorted(unknown)[0]}"
            )
        kind = str(raw.get("kind", "oidc")).strip().lower()
        if kind not in PROVIDER_KINDS:
            raise ValueError(
                f"auth.providers.{provider_id}.kind must be one of: {', '.join(PROVIDER_KINDS)}"
            )
        client_id = _optional_str(raw.get("client-id"), f"auth.providers.{provider_id}.client-id")
        if not client_id:
            raise ValueError(f"auth.providers.{provider_id} requires client-id")
        display_name = (
            _optional_str(raw.get("display-name"), f"auth.providers.{provider_id}.display-name")
            or ("GitHub" if kind == "github" else provider_id.replace("-", " ").title())
        )
        if kind == "github":
            issuer = GITHUB_ISSUER
        else:
            issuer = _optional_str(raw.get("issuer"), f"auth.providers.{provider_id}.issuer") or ""
            parsed_iss = urlsplit(issuer)
            if parsed_iss.scheme not in {"https", "http"} or not parsed_iss.netloc:
                raise ValueError(
                    f"auth.providers.{provider_id}.issuer must be an https:// URL"
                )
            issuer = issuer.rstrip("/")

        secret_env = _optional_str(
            raw.get("client-secret-env"),
            f"auth.providers.{provider_id}.client-secret-env",
        )
        secret_file = _optional_str(
            raw.get("client-secret-file"),
            f"auth.providers.{provider_id}.client-secret-file",
        )
        if not secret_env and not secret_file:
            raise ValueError(
                f"auth.providers.{provider_id} requires client-secret-env or client-secret-file"
            )
        if secret_env and secret_file:
            raise ValueError(
                f"auth.providers.{provider_id}: configure only one of client-secret-env or client-secret-file"
            )

        raw_scopes = raw.get("scopes")
        if raw_scopes is None:
            scopes = DEFAULT_GITHUB_SCOPES if kind == "github" else DEFAULT_OIDC_SCOPES
        else:
            if not isinstance(raw_scopes, list) or not all(
                isinstance(s, str) and s.strip() for s in raw_scopes
            ):
                raise ValueError(f"auth.providers.{provider_id}.scopes must be a list of strings")
            scopes = tuple(s.strip() for s in raw_scopes)
            if kind == "oidc" and "openid" not in scopes:
                scopes = ("openid", *scopes)

        raw_domains = raw.get("allowed-domains")
        if raw_domains is None:
            allowed_domains: tuple[str, ...] = ()
        else:
            if not isinstance(raw_domains, list) or not all(
                isinstance(d, str) and d.strip() for d in raw_domains
            ):
                raise ValueError(
                    f"auth.providers.{provider_id}.allowed-domains must be a list of domain strings"
                )
            allowed_domains = tuple(d.strip().lower().lstrip("@") for d in raw_domains)

        return cls(
            provider_id=provider_id,
            kind=kind,
            display_name=display_name,
            issuer=issuer,
            client_id=client_id,
            client_secret_env=secret_env,
            client_secret_file=secret_file,
            scopes=scopes,
            allowed_domains=allowed_domains,
        )


@dataclass(frozen=True, slots=True)
class AuthConfig:
    """Top-level ``[auth]`` configuration."""

    enabled: bool = False
    public_origin: str | None = None
    registration_mode: str = "invite"
    session_idle_days: int = DEFAULT_SESSION_IDLE_DAYS
    session_max_days: int = DEFAULT_SESSION_MAX_DAYS
    sign_in_rate_limit_per_minute: int = DEFAULT_SIGN_IN_RATE_LIMIT
    providers: dict[str, AuthProviderConfig] = field(default_factory=dict)

    @property
    def is_https_origin(self) -> bool:
        return bool(self.public_origin and self.public_origin.startswith("https://"))

    @property
    def session_cookie_name(self) -> str:
        return HTTPS_COOKIE_NAME if self.is_https_origin else HTTP_COOKIE_NAME

    @property
    def public_authority(self) -> str | None:
        if not self.public_origin:
            return None
        return urlsplit(self.public_origin).netloc

    def callback_url(self, provider_id: str) -> str:
        if not self.public_origin:
            raise ValueError("auth.public-origin must be configured to build OAuth callback URLs")
        return f"{self.public_origin}/v1/auth/callback/{provider_id}"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> AuthConfig:
        if not raw:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("[auth] must be a TOML table")
        allowed = {
            "enabled",
            "public-origin",
            "registration-mode",
            "session-idle-days",
            "session-max-days",
            "sign-in-rate-limit-per-minute",
            "providers",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown [auth] setting: {sorted(unknown)[0]}")
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("auth.enabled must be a boolean")

        origin_raw = _optional_str(raw.get("public-origin"), "auth.public-origin")
        public_origin = _validate_origin(origin_raw, "auth.public-origin") if origin_raw else None

        reg_mode = str(raw.get("registration-mode", "invite")).strip().lower()
        if reg_mode not in REGISTRATION_MODES:
            raise ValueError(
                f"auth.registration-mode must be one of: {', '.join(REGISTRATION_MODES)}"
            )

        idle_days = raw.get("session-idle-days", DEFAULT_SESSION_IDLE_DAYS)
        max_days = raw.get("session-max-days", DEFAULT_SESSION_MAX_DAYS)
        rate_limit = raw.get("sign-in-rate-limit-per-minute", DEFAULT_SIGN_IN_RATE_LIMIT)
        for label, value, upper in (
            ("auth.session-idle-days", idle_days, 365),
            ("auth.session-max-days", max_days, 365),
            ("auth.sign-in-rate-limit-per-minute", rate_limit, 1000),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
                raise ValueError(f"{label} must be an integer between 1 and {upper}")
        if idle_days > max_days:
            raise ValueError("auth.session-idle-days must not exceed auth.session-max-days")

        providers_raw = raw.get("providers") or {}
        if not isinstance(providers_raw, Mapping):
            raise ValueError("[auth.providers] must be a table of providers")
        providers: dict[str, AuthProviderConfig] = {}
        for pid, pcfg in providers_raw.items():
            providers[str(pid)] = AuthProviderConfig.from_mapping(str(pid), pcfg)

        if enabled:
            if not public_origin:
                raise ValueError("auth.enabled = true requires auth.public-origin")
            if not providers:
                raise ValueError("auth.enabled = true requires at least one [auth.providers.<id>]")

        return cls(
            enabled=enabled,
            public_origin=public_origin,
            registration_mode=reg_mode,
            session_idle_days=idle_days,
            session_max_days=max_days,
            sign_in_rate_limit_per_minute=rate_limit,
            providers=providers,
        )
