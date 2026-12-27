"""Phase 2 (#276) authentication, OIDC+PKCE+JWKS, GitHub OAuth, sessions, admin, and MCP PAT tests."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import time
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from imago.auth import (
    AuthConfig,
    AuthProviderConfig,
    AuthService,
    HTTPS_COOKIE_NAME,
    HTTP_COOKIE_NAME,
)
from imago.db.engine import ControlPlaneDatabase
from imago.http_api import HttpApiServer
from imago.mcp_server import McpHttpServer
from imago.runtime_status import RuntimeStatus
from gallery_layout import catalog_for


def _rsa_jwk_pair(kid: str) -> tuple[Any, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk["kid"] = kid
    public_jwk["use"] = "sig"
    public_jwk["alg"] = "RS256"
    return private_key, public_jwk


class _MockIdpTransport:
    """In-memory mock OIDC + GitHub OAuth identity provider with real RS256 JWKS signing."""

    def __init__(self, *, issuer: str = "https://idp.example.test", client_id: str = "imago-client") -> None:
        self.issuer = issuer
        self.client_id = client_id
        self.priv1, self.jwk1 = _rsa_jwk_pair("key-1")
        self.priv2, self.jwk2 = _rsa_jwk_pair("key-2")
        self.active_kid = "key-1"
        self.active_priv = self.priv1
        self.jwks_keys = [self.jwk1]
        self.next_oidc_claims: dict[str, Any] = {
            "sub": "oidc-sub-1",
            "email": "alice@example.com",
            "email_verified": True,
            "name": "Alice OIDC",
            "picture": "https://idp.example.test/alice.png",
        }
        self.next_github_user: dict[str, Any] = {
            "id": 42001,
            "login": "alice-gh",
            "name": "Alice GitHub",
            "avatar_url": "https://avatars.githubusercontent.com/u/42001",
        }
        self.next_github_emails: list[dict[str, Any]] = [
            {"email": "alice@example.com", "primary": True, "verified": True},
        ]
        self.captured_challenges: dict[str, tuple[str, str]] = {}
        self.last_nonce: str | None = None
        self.force_bad_nonce: bool = False
        self.force_hs256: bool = False

    def rotate_key(self) -> None:
        self.active_kid = "key-2"
        self.active_priv = self.priv2
        self.jwks_keys = [self.jwk2]

    def record_authorize_url(self, authorize_url: str) -> tuple[str, str]:
        qs = parse_qs(urlsplit(authorize_url).query)
        state = qs["state"][0]
        challenge = qs["code_challenge"][0]
        nonce = qs.get("nonce", [""])[0]
        self.captured_challenges[state] = (challenge, nonce)
        self.last_nonce = nonce
        return state, challenge

    def make_httpx_client(self) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url == f"{self.issuer}/.well-known/openid-configuration":
                return httpx.Response(
                    200,
                    json={
                        "issuer": self.issuer,
                        "authorization_endpoint": f"{self.issuer}/authorize",
                        "token_endpoint": f"{self.issuer}/token",
                        "jwks_uri": f"{self.issuer}/jwks.json",
                    },
                )
            if url == f"{self.issuer}/jwks.json":
                return httpx.Response(200, json={"keys": list(self.jwks_keys)})
            if url == f"{self.issuer}/token":
                form = parse_qs(request.content.decode("utf-8"))
                code = form["code"][0]
                verifier = form["code_verifier"][0]
                expected_challenge, nonce = self.captured_challenges[code]
                actual_challenge = (
                    base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
                    .rstrip(b"=")
                    .decode("ascii")
                )
                assert actual_challenge == expected_challenge, "PKCE S256 verifier mismatch"
                now = int(time.time())
                claims = {
                    "iss": self.issuer,
                    "aud": self.client_id,
                    "iat": now,
                    "exp": now + 300,
                    "nonce": "wrong-nonce" if self.force_bad_nonce else nonce,
                    **self.next_oidc_claims,
                }
                if self.force_hs256:
                    id_token = jwt.encode(claims, "symmetric-secret", algorithm="HS256")
                else:
                    id_token = jwt.encode(
                        claims,
                        self.active_priv,
                        algorithm="RS256",
                        headers={"kid": self.active_kid},
                    )
                return httpx.Response(
                    200,
                    json={"access_token": "oidc-access", "id_token": id_token, "token_type": "Bearer"},
                )
            if url == "https://github.com/login/oauth/access_token":
                form = parse_qs(request.content.decode("utf-8"))
                code = form["code"][0]
                verifier = form["code_verifier"][0]
                expected_challenge, _ = self.captured_challenges[code]
                actual_challenge = (
                    base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
                    .rstrip(b"=")
                    .decode("ascii")
                )
                assert actual_challenge == expected_challenge
                return httpx.Response(200, json={"access_token": "gho_test_token", "token_type": "bearer"})
            if url == "https://api.github.com/user":
                return httpx.Response(200, json=self.next_github_user)
            if url == "https://api.github.com/user/emails":
                return httpx.Response(200, json=self.next_github_emails)
            return httpx.Response(404, json={"error": f"unexpected mock url {url}"})

        return httpx.Client(transport=httpx.MockTransport(handler))


def _raw_http(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: Any = None,
    host_header: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        hdrs = dict(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
            hdrs["Content-Length"] = str(len(raw_body))
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", host_header or f"{host}:{port}")
        for k, v in hdrs.items():
            conn.putheader(k, v)
        conn.endheaders(raw_body)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _extract_cookie(set_cookie_header: str, cookie_name: str) -> str:
    first = set_cookie_header.split(";", 1)[0]
    name, _, val = first.partition("=")
    assert name == cookie_name, f"expected {cookie_name}, got {set_cookie_header!r}"
    return val


def _make_auth_config(
    *,
    public_origin: str = "https://imago.example.test",
    registration_mode: str = "invite",
    rate_limit: int = 30,
) -> AuthConfig:
    return AuthConfig(
        enabled=True,
        public_origin=public_origin,
        registration_mode=registration_mode,
        sign_in_rate_limit_per_minute=rate_limit,
        providers={
            "google": AuthProviderConfig(
                provider_id="google",
                kind="oidc",
                display_name="Google",
                issuer="https://idp.example.test",
                client_id="imago-client",
                scopes=("openid", "profile", "email"),
                _direct_secret="oidc-secret",
            ),
            "github": AuthProviderConfig(
                provider_id="github",
                kind="github",
                display_name="GitHub",
                issuer="https://github.com",
                client_id="gh-client",
                scopes=("read:user", "user:email"),
                _direct_secret="gh-secret",
            ),
        },
    )


def test_auth_config_rejects_plaintext_secret_and_insecure_origin():
    with pytest.raises(ValueError, match="plaintext client-secret"):
        AuthConfig.from_mapping(
            {
                "enabled": True,
                "public-origin": "https://imago.example.com",
                "providers": {
                    "google": {
                        "kind": "oidc",
                        "issuer": "https://accounts.google.com",
                        "client-id": "abc",
                        "client-secret": "oops-inline",
                    }
                },
            }
        )
    with pytest.raises(ValueError, match="https://"):
        AuthConfig.from_mapping(
            {
                "enabled": True,
                "public-origin": "http://imago.example.com",
                "providers": {
                    "github": {
                        "kind": "github",
                        "client-id": "abc",
                        "client-secret-env": "GH_SECRET",
                    }
                },
            }
        )


def test_full_oidc_bootstrap_invitations_linking_admin_and_mcp_pat(tmp_path):
    idp = _MockIdpTransport()
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    cfg = _make_auth_config(public_origin="https://imago.example.test")
    db = ControlPlaneDatabase(state)
    auth_service = AuthService(db, cfg, http_client=idp.make_httpx_client())

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        RuntimeStatus("source"),
        auth_config=cfg,
        auth_service=auth_service,
        db=db,
    ) as server:
        host, port = server.address

        # 1. Public Host validation: accepts public_origin host and rejects foreign hosts.
        status, _, _ = _raw_http(host, port, "GET", "/v1/auth/providers", host_header="imago.example.test")
        assert status == HTTPStatus.OK
        status, _, _ = _raw_http(host, port, "GET", "/v1/auth/providers", host_header="evil.example.test")
        assert status == HTTPStatus.MISDIRECTED_REQUEST

        # 2. Unauthenticated API calls return 401, while /v1/auth/me reports needs_setup=True.
        status, _, body = _raw_http(host, port, "GET", "/v1/images")
        assert status == HTTPStatus.UNAUTHORIZED
        assert json.loads(body)["error"]["code"] == "unauthenticated"

        status, _, body = _raw_http(host, port, "GET", "/v1/auth/me")
        assert status == HTTPStatus.OK
        me = json.loads(body)
        assert me["auth_enabled"] is True
        assert me["authenticated"] is False
        assert me["needs_setup"] is True
        assert len(me["providers"]) == 2

        # 3. Bootstrap first admin using a single-use setup code + OIDC PKCE S256 + RS256 JWKS.
        _sc_id, setup_code, _exp = auth_service.issue_setup_code(ttl_minutes=15)
        status, hdrs, _ = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/login/google?setup_code={setup_code}",
        )
        assert status == HTTPStatus.FOUND
        state_val, _ = idp.record_authorize_url(hdrs["location"])

        # Complete callback — code == state_val so mock transport checks PKCE challenge.
        status, hdrs, _ = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/google?code={state_val}&state={state_val}",
        )
        assert status == HTTPStatus.FOUND
        assert "Secure" in hdrs["set-cookie"]
        assert "HttpOnly" in hdrs["set-cookie"]
        assert "SameSite=Lax" in hdrs["set-cookie"]
        admin_cookie = _extract_cookie(hdrs["set-cookie"], HTTPS_COOKIE_NAME)
        admin_hdrs = {
            "Cookie": f"{HTTPS_COOKIE_NAME}={admin_cookie}",
            "Origin": "https://imago.example.test",
        }

        # State replay is rejected!
        status, _, body = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/google?code={state_val}&state={state_val}",
        )
        assert status == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_state"

        # Signed-in admin can call /v1/auth/me and /v1/images.
        status, _, body = _raw_http(host, port, "GET", "/v1/auth/me", headers=admin_hdrs)
        assert status == HTTPStatus.OK
        me = json.loads(body)
        assert me["authenticated"] is True
        assert me["needs_setup"] is False
        assert me["user"]["role"] == "admin"
        assert me["user"]["email"] == "alice@example.com"
        admin_user_id = me["user"]["id"]
        assert _raw_http(host, port, "GET", "/v1/images", headers=admin_hdrs)[0] == HTTPStatus.OK

        # 4. Same email on GitHub does NOT auto-merge; in invite mode it is rejected without an invite!
        status, hdrs, _ = _raw_http(host, port, "GET", "/v1/auth/login/github")
        gh_state, _ = idp.record_authorize_url(hdrs["location"])
        status, _, body = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/github?code={gh_state}&state={gh_state}",
        )
        assert status == HTTPStatus.FORBIDDEN
        assert json.loads(body)["error"]["code"] == "registration_closed"

        # 5. Admin explicitly links GitHub to their own account (multi-provider linking).
        status, _, body = _raw_http(
            host, port, "POST", "/v1/auth/link/github", headers=admin_hdrs
        )
        assert status == HTTPStatus.OK
        link_state, _ = idp.record_authorize_url(json.loads(body)["authorize_url"])
        status, _, _ = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/github?code={link_state}&state={link_state}",
            headers=admin_hdrs,
        )
        assert status == HTTPStatus.FOUND

        status, _, body = _raw_http(host, port, "GET", "/v1/auth/identities", headers=admin_hdrs)
        assert status == HTTPStatus.OK
        identities = json.loads(body)["identities"]
        assert {i["provider_id"] for i in identities} == {"google", "github"}

        # Unlink GitHub succeeds, then attempting to unlink the last identity fails with 409.
        gh_ident = next(i for i in identities if i["provider_id"] == "github")
        google_ident = next(i for i in identities if i["provider_id"] == "google")
        assert (
            _raw_http(
                host,
                port,
                "DELETE",
                f"/v1/auth/identities/{gh_ident['id']}",
                headers=admin_hdrs,
            )[0]
            == HTTPStatus.NO_CONTENT
        )
        status, _, body = _raw_http(
            host,
            port,
            "DELETE",
            f"/v1/auth/identities/{google_ident['id']}",
            headers=admin_hdrs,
        )
        assert status == HTTPStatus.CONFLICT
        assert json.loads(body)["error"]["code"] == "last_identity"

        # 6. Admin creates an email-locked invitation for Bob; Bob signs in via rotated OIDC JWKS!
        status, _, body = _raw_http(
            host,
            port,
            "POST",
            "/v1/admin/invitations",
            headers=admin_hdrs,
            body={"email": "bob@example.com", "role": "member", "expires_in_days": 7},
        )
        assert status == HTTPStatus.CREATED
        invite_token = json.loads(body)["token"]

        # Rotate OIDC JWKS key to key-2 to verify automatic refresh on unknown kid!
        idp.rotate_key()
        idp.next_oidc_claims = {
            "sub": "oidc-sub-bob",
            "email": "bob@example.com",
            "email_verified": True,
            "name": "Bob Member",
        }
        status, hdrs, _ = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/login/google?invite={invite_token}",
        )
        bob_state, _ = idp.record_authorize_url(hdrs["location"])
        status, hdrs, _ = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/google?code={bob_state}&state={bob_state}",
        )
        assert status == HTTPStatus.FOUND
        bob_cookie = _extract_cookie(hdrs["set-cookie"], HTTPS_COOKIE_NAME)
        bob_hdrs = {
            "Cookie": f"{HTTPS_COOKIE_NAME}={bob_cookie}",
            "Origin": "https://imago.example.test",
        }

        # Bob is a member: cannot access /v1/admin/users and cannot mint an 'admin' PAT.
        assert _raw_http(host, port, "GET", "/v1/admin/users", headers=bob_hdrs)[0] == HTTPStatus.FORBIDDEN
        status, _, _ = _raw_http(
            host,
            port,
            "POST",
            "/v1/access-tokens",
            headers=bob_hdrs,
            body={"name": "nope", "scopes": ["admin"], "expires_in_days": 30},
        )
        assert status == HTTPStatus.BAD_REQUEST

        # Bob mints a 'read' PAT and uses it on REST + MCP.
        status, _, body = _raw_http(
            host,
            port,
            "POST",
            "/v1/access-tokens",
            headers=bob_hdrs,
            body={"name": "bob-mcp", "scopes": ["read"], "expires_in_days": 30},
        )
        assert status == HTTPStatus.CREATED
        bob_pat = json.loads(body)["secret"]
        assert (
            _raw_http(
                host, port, "GET", "/v1/images", headers={"Authorization": f"Bearer {bob_pat}"}
            )[0]
            == HTTPStatus.OK
        )

        # Verify MCP Bearer PAT enforcement + forwarding to local HTTP API.
        with McpHttpServer(
            "127.0.0.1",
            0,
            api_base_url=f"http://{host}:{port}",
            auth_enabled=True,
        ) as mcp:
            mcp_port = mcp._server.servers[0].sockets[0].getsockname()[1]
            # Without Bearer PAT -> 401
            mcp_status, _, _ = _raw_http(
                "127.0.0.1",
                mcp_port,
                "POST",
                "/mcp",
                headers={"Accept": "application/json, text/event-stream"},
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert mcp_status == HTTPStatus.UNAUTHORIZED
            # With Bob's Bearer PAT -> 200 and tool call succeeds via forwarded PAT!
            mcp_status, _, mcp_body = _raw_http(
                "127.0.0.1",
                mcp_port,
                "POST",
                "/mcp",
                headers={
                    "Authorization": f"Bearer {bob_pat}",
                    "Accept": "application/json, text/event-stream",
                },
                body={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "imago_list_workflow_templates", "arguments": {}},
                },
            )
            assert mcp_status == HTTPStatus.OK
            assert b'"isError":true' not in mcp_body

        # 7. Admin cannot disable themselves (last active admin -> 409 last_admin).
        status, _, body = _raw_http(
            host,
            port,
            "PATCH",
            f"/v1/admin/users/{admin_user_id}",
            headers=admin_hdrs,
            body={"disabled": True},
        )
        assert status == HTTPStatus.CONFLICT
        assert json.loads(body)["error"]["code"] == "last_admin"

        # Admin disables Bob -> Bob's session AND Bob's PAT are immediately rejected!
        status, _, body = _raw_http(host, port, "GET", "/v1/admin/users", headers=admin_hdrs)
        bob_user = next(u for u in json.loads(body)["users"] if u["email"] == "bob@example.com")
        status, _, _ = _raw_http(
            host,
            port,
            "PATCH",
            f"/v1/admin/users/{bob_user['id']}",
            headers=admin_hdrs,
            body={"disabled": True},
        )
        assert status == HTTPStatus.OK
        assert _raw_http(host, port, "GET", "/v1/images", headers=bob_hdrs)[0] == HTTPStatus.UNAUTHORIZED
        assert (
            _raw_http(
                host, port, "GET", "/v1/images", headers={"Authorization": f"Bearer {bob_pat}"}
            )[0]
            == HTTPStatus.UNAUTHORIZED
        )

        # 8. Admin switches registration_mode to 'open' -> unverified GitHub email still rejected!
        status, _, body = _raw_http(
            host,
            port,
            "PATCH",
            "/v1/admin/settings",
            headers=admin_hdrs,
            body={"registration_mode": "open"},
        )
        assert status == HTTPStatus.OK
        assert json.loads(body)["settings"]["registration_mode"] == "open"

        idp.next_github_user = {"id": 99999, "login": "unverified-gh", "name": "NoVerify"}
        idp.next_github_emails = [
            {"email": "nope@example.com", "primary": True, "verified": False},
            {"email": "secondary@example.com", "primary": False, "verified": True},
        ]
        status, hdrs, _ = _raw_http(host, port, "GET", "/v1/auth/login/github")
        nv_state, _ = idp.record_authorize_url(hdrs["location"])
        status, _, body = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/github?code={nv_state}&state={nv_state}",
        )
        assert status == HTTPStatus.UNAUTHORIZED
        assert "verified primary email" in json.loads(body)["error"]["message"]

        # 9. OIDC security: nonce mismatch and HS256 symmetric algorithm are rejected.
        idp.force_bad_nonce = True
        status, hdrs, _ = _raw_http(host, port, "GET", "/v1/auth/login/google")
        bn_state, _ = idp.record_authorize_url(hdrs["location"])
        status, _, body = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/google?code={bn_state}&state={bn_state}",
        )
        assert status == HTTPStatus.UNAUTHORIZED
        assert "nonce" in json.loads(body)["error"]["message"]
        idp.force_bad_nonce = False

        idp.force_hs256 = True
        status, hdrs, _ = _raw_http(host, port, "GET", "/v1/auth/login/google")
        hs_state, _ = idp.record_authorize_url(hdrs["location"])
        status, _, body = _raw_http(
            host,
            port,
            "GET",
            f"/v1/auth/callback/google?code={hs_state}&state={hs_state}",
        )
        assert status == HTTPStatus.UNAUTHORIZED
        assert "unsupported id_token signing algorithm" in json.loads(body)["error"]["message"]
        idp.force_hs256 = False

        # 10. Logout revokes admin session cookie immediately.
        status, hdrs, _ = _raw_http(host, port, "POST", "/v1/auth/logout", headers=admin_hdrs)
        assert status == HTTPStatus.NO_CONTENT
        assert "Max-Age=0" in hdrs["set-cookie"]
        assert _raw_http(host, port, "GET", "/v1/images", headers=admin_hdrs)[0] == HTTPStatus.UNAUTHORIZED
    db.close()


def test_signin_rate_limiter_and_http_loopback_cookie_name(tmp_path):
    idp = _MockIdpTransport()
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    cfg = _make_auth_config(public_origin="http://127.0.0.1:8787", rate_limit=2)
    assert cfg.session_cookie_name == HTTP_COOKIE_NAME
    db = ControlPlaneDatabase(state)
    auth_service = AuthService(db, cfg, http_client=idp.make_httpx_client())

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        RuntimeStatus("source"),
        auth_config=cfg,
        auth_service=auth_service,
        db=db,
    ) as server:
        host, port = server.address
        assert _raw_http(host, port, "GET", "/v1/auth/login/google")[0] == HTTPStatus.FOUND
        assert _raw_http(host, port, "GET", "/v1/auth/login/google")[0] == HTTPStatus.FOUND
        status, hdrs, body = _raw_http(host, port, "GET", "/v1/auth/login/google")
        assert status == HTTPStatus.TOO_MANY_REQUESTS
        assert json.loads(body)["error"]["code"] == "rate_limited"
        assert int(hdrs["retry-after"]) >= 1
    db.close()
