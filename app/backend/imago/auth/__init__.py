"""Authentication, OIDC/GitHub identity providers, sessions, and admin services."""

from .config import (
    AuthConfig,
    AuthProviderConfig,
    HTTP_COOKIE_NAME,
    HTTPS_COOKIE_NAME,
    PROVIDER_KINDS,
    REGISTRATION_MODES,
)
from .oidc import (
    ALLOWED_ID_TOKEN_ALGS,
    ExternalIdentity,
    GitHubOAuthClient,
    IdentityProviderError,
    OidcProviderClient,
    build_provider_client,
    pkce_pair,
)
from .service import AuthError, AuthPrincipal, AuthRateLimiter, AuthService

__all__ = [
    "ALLOWED_ID_TOKEN_ALGS",
    "AuthConfig",
    "AuthError",
    "AuthPrincipal",
    "AuthProviderConfig",
    "AuthRateLimiter",
    "AuthService",
    "ExternalIdentity",
    "GitHubOAuthClient",
    "HTTP_COOKIE_NAME",
    "HTTPS_COOKIE_NAME",
    "IdentityProviderError",
    "OidcProviderClient",
    "PROVIDER_KINDS",
    "REGISTRATION_MODES",
    "build_provider_client",
    "pkce_pair",
]
