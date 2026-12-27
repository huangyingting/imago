"""Personal access tokens: DB-backed store, fine-grained scopes, request auth, and CLI."""

from __future__ import annotations

import argparse
import http.client
import json
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from imago import access_tokens as tokens_module
from imago.access_tokens import (
    TOKEN_PREFIX,
    AccessTokenError,
    AccessTokenStore,
)
from imago.cli import _access_tokens
from imago.db.engine import ControlPlaneDatabase
from imago.db.schema import CONTROL_PLANE_DB_NAME
from imago.http_api import HttpApiServer
from imago.runtime_status import RuntimeStatus
from gallery_layout import catalog_for


def _request(
    base: str,
    path: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: object = None,
) -> tuple[int, Any, bytes]:
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    request = Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers=headers,
        method=method,
    )
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as exc:
        return exc.code, exc.headers, exc.read()
    with response:
        return response.status, response.headers, response.read()


def test_store_creates_authenticates_and_revokes_tokens(tmp_path):
    store = AccessTokenStore(tmp_path)
    token, secret = store.create("  nightly batch  ", ["manage"], 30)

    assert secret.startswith(f"{TOKEN_PREFIX}{token.token_id}_")
    assert token.name == "nightly batch"
    assert token.scopes == ("manage",)
    db_file = tmp_path / CONTROL_PLANE_DB_NAME
    assert db_file.exists()
    assert secret.encode("ascii") not in db_file.read_bytes()

    assert store.authenticate(secret).token_id == token.token_id
    assert store.authenticate(secret[:-1] + ("A" if secret[-1] != "A" else "B")) is None
    assert store.authenticate("imago_pat_nope") is None
    # A second store (the CLI beside the service) sees the same tokens.
    second = AccessTokenStore(tmp_path)
    try:
        assert [item.token_id for item in second.list()] == [token.token_id]
        assert second.list()[0].last_used_at is not None
    finally:
        second.close()

    assert store.revoke(token.token_id) is True
    assert store.authenticate(secret) is None
    assert store.revoke(token.token_id) is False
    store.close()


def test_store_rejects_expired_tokens_and_bad_requests(tmp_path, monkeypatch):
    store = AccessTokenStore(tmp_path)
    try:
        _token, secret = store.create("short", ["read"], 1)
        real_datetime = tokens_module.datetime

        class Later(real_datetime):
            @classmethod
            def now(cls, tz=None):
                return real_datetime.now(tz) + timedelta(days=1, seconds=1)

        monkeypatch.setattr(tokens_module, "datetime", Later)
        assert store.authenticate(secret) is None
        monkeypatch.setattr(tokens_module, "datetime", real_datetime)

        for name, scopes, days in (
            ("", ["manage"], None),
            ("x", ["bogus"], None),
            ("x", [], None),
            ("x", ["read"], 0),
            ("x", ["read"], True),
        ):
            with pytest.raises(AccessTokenError):
                store.create(name, scopes, days)
        with pytest.raises(AccessTokenError):
            store.create("non-admin", ["admin"], None, allow_admin_scope=False)
        _never, forever = store.create("forever", ["read", "generate"], None)
        authed = store.authenticate(forever)
        assert authed is not None
        assert authed.expires_at is None
        assert authed.scopes == ("read", "generate")
    finally:
        store.close()


def test_http_api_authenticates_bearer_tokens_and_scopes(tmp_path):
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    db = ControlPlaneDatabase(state)
    store = AccessTokenStore(db)
    _manage, manage_secret = store.create("manage", ["manage"], None)
    _gen, gen_secret = store.create("generate", ["generate"], None)
    _read, read_secret = store.create("read", ["read"], None)
    _admin, admin_secret = store.create("admin", ["admin"], None)
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source"), db=db) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        assert _request(base, "/v1/images", token=manage_secret)[0] == HTTPStatus.OK
        assert _request(base, "/v1/images", token=read_secret)[0] == HTTPStatus.OK
        assert _request(base, "/v1/images", token=gen_secret)[0] == HTTPStatus.OK

        code, headers, body = _request(
            base, "/v1/images", token=f"{TOKEN_PREFIX}000000000000_{'a' * 43}"
        )
        assert code == HTTPStatus.UNAUTHORIZED
        assert json.loads(body)["error"]["code"] == "invalid_token"
        assert headers["WWW-Authenticate"].startswith("Bearer")

        # read and generate tokens cannot perform manage mutations (delete images)
        for denied_token in (read_secret, gen_secret):
            code, headers, body = _request(
                base,
                "/v1/images/delete",
                method="POST",
                token=denied_token,
                payload={"ids": ["0" * 32]},
            )
            assert code == HTTPStatus.FORBIDDEN
            assert json.loads(body)["error"]["code"] == "insufficient_scope"
            assert 'scope="manage"' in headers["WWW-Authenticate"]

        # manage token can delete images, but cannot access /v1/admin/*
        code, _headers, _body = _request(
            base,
            "/v1/images/delete",
            method="POST",
            token=manage_secret,
            payload={"ids": ["0" * 32]},
        )
        assert code == HTTPStatus.OK
        code, headers, body = _request(base, "/v1/admin/users", token=manage_secret)
        assert code == HTTPStatus.FORBIDDEN
        assert json.loads(body)["error"]["code"] == "insufficient_scope"
        assert 'scope="admin"' in headers["WWW-Authenticate"]

        # admin token can access /v1/admin/*
        assert _request(base, "/v1/admin/users", token=admin_secret)[0] == HTTPStatus.OK

        # A token prefix anywhere in a second Authorization header still fails.
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.putrequest("GET", "/v1/images", skip_host=True)
        connection.putheader("Host", f"{host}:{port}")
        connection.putheader("Authorization", f"Bearer {manage_secret}")
        connection.putheader("Authorization", "Bearer something-else")
        connection.endheaders()
        assert connection.getresponse().status == HTTPStatus.UNAUTHORIZED
        connection.close()

        # The token must be presented as a bearer token.
        request = Request(
            base + "/v1/images", headers={"Authorization": f"Basic {manage_secret}"}
        )
        with pytest.raises(HTTPError) as caught:
            urlopen(request, timeout=5)
        assert caught.value.code == HTTPStatus.UNAUTHORIZED

        # When auth.enabled is false, non-PAT bearer headers are ignored as before.
        request = Request(
            base + "/v1/images", headers={"Authorization": "Bearer eyJhbGciOi.jwt"}
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == HTTPStatus.OK
    db.close()


def test_http_api_manages_tokens_only_without_a_token(tmp_path):
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source")) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        code, _headers, body = _request(
            base,
            "/v1/access-tokens",
            method="POST",
            payload={"name": "laptop", "scopes": ["generate", "manage"], "expires_in_days": 90},
        )
        assert code == HTTPStatus.CREATED
        created = json.loads(body)
        secret = created["secret"]
        token_id = created["token"]["id"]
        assert created["token"]["scopes"] == ["generate", "manage"]
        expires = datetime.fromisoformat(created["token"]["expires_at"])
        assert timedelta(days=89) < expires - datetime.now(timezone.utc) <= timedelta(days=90)

        code, _headers, body = _request(base, "/v1/access-tokens")
        assert code == HTTPStatus.OK
        [listed] = json.loads(body)["tokens"]
        assert listed["id"] == token_id and "secret" not in listed and "hash" not in listed

        for method, path, payload in (
            ("GET", "/v1/access-tokens", None),
            (
                "POST",
                "/v1/access-tokens",
                {"name": "more", "scopes": ["manage"], "expires_in_days": None},
            ),
            ("DELETE", f"/v1/access-tokens/{token_id}", None),
        ):
            code, _headers, body = _request(
                base, path, method=method, token=secret, payload=payload
            )
            assert code == HTTPStatus.FORBIDDEN
            assert json.loads(body)["error"]["code"] == "session_required"

        code, _headers, body = _request(
            base,
            "/v1/access-tokens",
            method="POST",
            payload={"name": "x", "scopes": ["unknown"], "expires_in_days": 1},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_access_token"

        assert _request(base, f"/v1/access-tokens/{token_id}", method="DELETE")[0] == HTTPStatus.NO_CONTENT
        assert _request(base, "/v1/images", token=secret)[0] == HTTPStatus.UNAUTHORIZED
        assert _request(base, f"/v1/access-tokens/{token_id}", method="DELETE")[0] == HTTPStatus.NOT_FOUND


def test_cli_creates_lists_and_revokes_tokens(tmp_path, capsys):
    def run(**options):
        args = argparse.Namespace(
            state_dir=str(tmp_path),
            database_url=None,
            create_access_token=None,
            list_access_tokens=False,
            revoke_access_token=None,
            access_token_scope="manage",
            access_token_days=90,
        )
        vars(args).update(options)
        assert _access_tokens(args) == 0
        return capsys.readouterr().out

    created = json.loads(
        run(create_access_token="ci", access_token_scope="read,generate", access_token_days=0)
    )
    assert created["token"]["scopes"] == ["read", "generate"]
    assert created["token"]["expires_at"] is None
    assert created["secret"].startswith(TOKEN_PREFIX)
    [listed] = json.loads(run(list_access_tokens=True))
    assert listed["id"] == created["token"]["id"]
    assert run(revoke_access_token=listed["id"]).strip() == f"revoked {listed['id']}"
    with pytest.raises(SystemExit):
        run(revoke_access_token=listed["id"])
