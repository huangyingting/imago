"""OIDC Discovery + PKCE S256 + JWKS verification and GitHub OAuth adapter.

Follows standard OIDC Core 1.0 + RFC 7636 PKCE (S256) with explicit asymmetric
signature algorithm allowlists and constant-time nonce validation.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt

from .config import AuthProviderConfig, GITHUB_ISSUER

#: Explicit asymmetric JWS algorithms allowed for OIDC ID tokens.
#: Never includes 'none' or symmetric 'HS*' algorithms.
ALLOWED_ID_TOKEN_ALGS = (
    "RS256",
    "RS384",
    "RS512",
    "ES256",
    "ES384",
    "ES512",
    "PS256",
    "PS384",
    "PS512",
    "EdDSA",
)

DISCOVERY_CACHE_SECONDS = 3600.0
JWKS_CACHE_SECONDS = 3600.0
HTTP_TIMEOUT_SECONDS = 15.0

GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_USER_URL = "https://api.github.com/user"
GITHUB_EMAILS_URL = "https://api.github.com/user/emails"


class IdentityProviderError(RuntimeError):
    """Sign-in failed at the external identity provider or during token verification."""


@dataclass(frozen=True, slots=True)
class ExternalIdentity:
    """Verified identity returned by an OIDC provider or GitHub OAuth."""

    provider_id: str
    issuer: str
    subject: str
    email: str | None
    email_verified: bool
    display_name: str
    avatar_url: str | None = None


def pkce_pair() -> tuple[str, str]:
    """Generate a RFC 7636 PKCE ``(code_verifier, code_challenge)`` pair using S256."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


@dataclass(frozen=True, slots=True)
class _OidcDiscoveryDoc:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    userinfo_endpoint: str | None


class OidcProviderClient:
    """Generic OpenID Connect client using Discovery, PKCE S256, and JWKS."""

    def __init__(
        self,
        config: AuthProviderConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._http = http_client or httpx.Client(
            timeout=HTTP_TIMEOUT_SECONDS,
            follow_redirects=False,
        )
        self._lock = threading.Lock()
        self._discovery: tuple[_OidcDiscoveryDoc, float] | None = None
        self._jwks: tuple[dict[str, Any], float] | None = None

    def discover(self, *, force: bool = False) -> _OidcDiscoveryDoc:
        now = time.monotonic()
        with self._lock:
            if not force and self._discovery is not None and now < self._discovery[1]:
                return self._discovery[0]
        url = f"{self.config.issuer.rstrip('/')}/.well-known/openid-configuration"
        try:
            resp = self._http.get(url, headers={"Accept": "application/json"})
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise IdentityProviderError(
                f"OIDC discovery failed for {self.config.provider_id}: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise IdentityProviderError("OIDC discovery returned invalid JSON")
        for required in ("issuer", "authorization_endpoint", "token_endpoint", "jwks_uri"):
            if not isinstance(data.get(required), str) or not data[required].strip():
                raise IdentityProviderError(
                    f"OIDC discovery document missing required field '{required}'"
                )
        doc = _OidcDiscoveryDoc(
            issuer=data["issuer"].strip().rstrip("/"),
            authorization_endpoint=data["authorization_endpoint"].strip(),
            token_endpoint=data["token_endpoint"].strip(),
            jwks_uri=data["jwks_uri"].strip(),
            userinfo_endpoint=(
                data["userinfo_endpoint"].strip()
                if isinstance(data.get("userinfo_endpoint"), str) and data["userinfo_endpoint"].strip()
                else None
            ),
        )
        if doc.issuer != self.config.issuer.rstrip("/"):
            raise IdentityProviderError(
                f"OIDC discovery issuer mismatch: expected {self.config.issuer!r}, got {doc.issuer!r}"
            )
        with self._lock:
            self._discovery = (doc, time.monotonic() + DISCOVERY_CACHE_SECONDS)
        return doc

    def _fetch_jwks(self, jwks_uri: str, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and self._jwks is not None and now < self._jwks[1]:
                return self._jwks[0]
        try:
            resp = self._http.get(jwks_uri, headers={"Accept": "application/json"})
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise IdentityProviderError(
                f"failed to fetch JWKS for {self.config.provider_id}: {exc}"
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
            raise IdentityProviderError("JWKS response is missing a 'keys' list")
        with self._lock:
            self._jwks = (data, time.monotonic() + JWKS_CACHE_SECONDS)
        return data

    def _select_jwk(
        self,
        jwks_uri: str,
        kid: str | None,
        alg: str,
    ) -> Any:
        def _find(jwks: dict[str, Any]) -> Any | None:
            keys = jwks.get("keys") or []
            for entry in keys:
                if not isinstance(entry, dict):
                    continue
                if entry.get("use") and entry.get("use") != "sig":
                    continue
                if kid is not None and entry.get("kid") != kid:
                    continue
                return jwt.PyJWK.from_dict(entry, algorithm=alg).key
            return None

        key = _find(self._fetch_jwks(jwks_uri, force=False))
        if key is None:
            # Refresh JWKS once on unknown kid to handle seamless provider key rotation.
            key = _find(self._fetch_jwks(jwks_uri, force=True))
        if key is None:
            raise IdentityProviderError(
                f"no matching signing key found in JWKS for kid={kid!r}"
            )
        return key

    def build_authorization_url(
        self,
        *,
        redirect_uri: str,
        state: str,
        nonce: str,
        code_challenge: str,
    ) -> str:
        doc = self.discover()
        params = {
            "response_type": "code",
            "client_id": self.config.client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(self.config.scopes),
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        sep = "&" if "?" in doc.authorization_endpoint else "?"
        return f"{doc.authorization_endpoint}{sep}{urlencode(params)}"

    def exchange_and_verify(
        self,
        *,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        expected_nonce: str,
    ) -> ExternalIdentity:
        doc = self.discover()
        client_secret = self.config.resolve_client_secret()
        try:
            token_resp = self._http.post(
                doc.token_endpoint,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "client_id": self.config.client_id,
                    "client_secret": client_secret,
                    "code_verifier": code_verifier,
                },
                headers={"Accept": "application/json"},
            )
            token_resp.raise_for_status()
            token_data = token_resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise IdentityProviderError(
                f"OIDC token exchange failed for {self.config.provider_id}: {exc}"
            ) from exc

        if not isinstance(token_data, dict):
            raise IdentityProviderError("OIDC token endpoint returned invalid JSON")
        id_token = token_data.get("id_token")
        if not isinstance(id_token, str) or not id_token.strip():
            raise IdentityProviderError("OIDC token response did not include an id_token")

        try:
            header = jwt.get_unverified_header(id_token)
        except jwt.PyJWTError as exc:
            raise IdentityProviderError(f"invalid id_token header: {exc}") from exc

        alg = str(header.get("alg") or "")
        if alg not in ALLOWED_ID_TOKEN_ALGS:
            raise IdentityProviderError(f"unsupported id_token signing algorithm: {alg!r}")

        signing_key = self._select_jwk(doc.jwks_uri, header.get("kid"), alg)
        try:
            claims = jwt.decode(
                id_token,
                key=signing_key,
                algorithms=[alg],
                audience=self.config.client_id,
                issuer=[doc.issuer, f"{doc.issuer}/"],
                leeway=60,
                options={"require": ["sub", "iss", "aud", "exp", "iat"]},
            )
        except jwt.PyJWTError as exc:
            raise IdentityProviderError(f"id_token verification failed: {exc}") from exc

        token_nonce = claims.get("nonce")
        if not isinstance(token_nonce, str) or not hmac.compare_digest(
            token_nonce, expected_nonce
        ):
            raise IdentityProviderError("id_token nonce mismatch")

        subject = str(claims.get("sub") or "").strip()
        if not subject:
            raise IdentityProviderError("id_token missing subject ('sub')")

        email = claims.get("email") if isinstance(claims.get("email"), str) else None
        email_verified = bool(claims.get("email_verified", False))
        display_name = (
            claims.get("name")
            or claims.get("preferred_username")
            or email
            or subject
        )
        avatar_url = (
            claims.get("picture") if isinstance(claims.get("picture"), str) else None
        )

        # Fallback to userinfo if email or display name were omitted from id_token.
        access_token = token_data.get("access_token")
        if (
            (not email or not claims.get("name"))
            and doc.userinfo_endpoint
            and isinstance(access_token, str)
            and access_token
        ):
            try:
                ui_resp = self._http.get(
                    doc.userinfo_endpoint,
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Accept": "application/json",
                    },
                )
                if ui_resp.status_code == 200:
                    ui = ui_resp.json()
                    if isinstance(ui, dict) and str(ui.get("sub") or subject) == subject:
                        if not email and isinstance(ui.get("email"), str):
                            email = ui["email"]
                            email_verified = bool(ui.get("email_verified", False))
                        if not claims.get("name") and isinstance(ui.get("name"), str):
                            display_name = ui["name"]
                        if not avatar_url and isinstance(ui.get("picture"), str):
                            avatar_url = ui["picture"]
            except (httpx.HTTPError, ValueError):
                pass

        return ExternalIdentity(
            provider_id=self.config.provider_id,
            issuer=doc.issuer,
            subject=subject,
            email=email.strip().lower() if email else None,
            email_verified=email_verified,
            display_name=str(display_name).strip()[:200] or subject,
            avatar_url=avatar_url[:1024] if avatar_url else None,
        )


class GitHubOAuthClient:
    """GitHub OAuth 2.0 adapter requiring a verified primary email."""

    def __init__(
        self,
        config: AuthProviderConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._http = http_client or httpx.Client(
            timeout=HTTP_TIMEOUT_SECONDS,
            follow_redirects=False,
        )

    def build_authorization_url(
        self,
        *,
        redirect_uri: str,
        state: str,
        nonce: str,  # unused by GitHub OAuth, accepted for uniform interface
        code_challenge: str,
    ) -> str:
        params = {
            "client_id": self.config.client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(self.config.scopes),
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return f"{GITHUB_AUTHORIZE_URL}?{urlencode(params)}"

    def exchange_and_verify(
        self,
        *,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        expected_nonce: str,  # unused by GitHub OAuth
    ) -> ExternalIdentity:
        client_secret = self.config.resolve_client_secret()
        try:
            token_resp = self._http.post(
                GITHUB_TOKEN_URL,
                data={
                    "client_id": self.config.client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "code_verifier": code_verifier,
                },
                headers={"Accept": "application/json"},
            )
            token_resp.raise_for_status()
            token_data = token_resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise IdentityProviderError(f"GitHub token exchange failed: {exc}") from exc

        if not isinstance(token_data, dict):
            raise IdentityProviderError("GitHub token response was invalid JSON")
        if token_data.get("error"):
            raise IdentityProviderError(
                f"GitHub OAuth error: {token_data.get('error_description') or token_data['error']}"
            )
        access_token = token_data.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip():
            raise IdentityProviderError("GitHub token response did not contain access_token")

        gh_headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            user_resp = self._http.get(GITHUB_USER_URL, headers=gh_headers)
            user_resp.raise_for_status()
            user_data = user_resp.json()
            emails_resp = self._http.get(GITHUB_EMAILS_URL, headers=gh_headers)
            emails_resp.raise_for_status()
            emails_data = emails_resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise IdentityProviderError(f"GitHub profile lookup failed: {exc}") from exc

        if not isinstance(user_data, dict) or user_data.get("id") is None:
            raise IdentityProviderError("GitHub /user response missing stable numeric id")
        subject = str(user_data["id"]).strip()
        if not subject:
            raise IdentityProviderError("GitHub user id was empty")

        if not isinstance(emails_data, list):
            raise IdentityProviderError("GitHub /user/emails returned an invalid response")
        primary_verified: str | None = None
        for entry in emails_data:
            if (
                isinstance(entry, dict)
                and entry.get("primary") is True
                and entry.get("verified") is True
                and isinstance(entry.get("email"), str)
                and entry["email"].strip()
            ):
                primary_verified = entry["email"].strip().lower()
                break
        if primary_verified is None:
            raise IdentityProviderError(
                "GitHub account must have a verified primary email address to sign in"
            )

        display_name = (
            user_data.get("name")
            or user_data.get("login")
            or primary_verified
        )
        avatar_url = (
            user_data.get("avatar_url")
            if isinstance(user_data.get("avatar_url"), str)
            else None
        )
        return ExternalIdentity(
            provider_id=self.config.provider_id,
            issuer=GITHUB_ISSUER,
            subject=subject,
            email=primary_verified,
            email_verified=True,
            display_name=str(display_name).strip()[:200] or subject,
            avatar_url=avatar_url[:1024] if avatar_url else None,
        )


def build_provider_client(
    config: AuthProviderConfig,
    *,
    http_client: httpx.Client | None = None,
) -> OidcProviderClient | GitHubOAuthClient:
    if config.kind == "github":
        return GitHubOAuthClient(config, http_client=http_client)
    return OidcProviderClient(config, http_client=http_client)
