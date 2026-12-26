"""Personal access tokens: the store, request authentication and management."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import stat
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from imago import access_tokens as tokens_module
from imago.access_tokens import (
    ACCESS_TOKEN_STORE_VERSION,
    TOKEN_PREFIX,
    AccessTokenError,
    AccessTokenStore,
)
from imago.cli import _access_tokens
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.runtime_status import RuntimeStatus
from imago.store_check import check_stores


def _request(
    base: str, path: str, *, method: str = "GET", token: str | None = None, payload: object = None,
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
    token, secret = store.create("  nightly batch  ", "write", 30)

    assert secret.startswith(f"{TOKEN_PREFIX}{token.token_id}_")
    assert token.name == "nightly batch"
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    stored = json.loads(store.path.read_text())
    assert stored["version"] == ACCESS_TOKEN_STORE_VERSION
    assert secret not in store.path.read_text()

    assert store.authenticate(secret).token_id == token.token_id
    assert store.authenticate(secret[:-1] + ("A" if secret[-1] != "A" else "B")) is None
    assert store.authenticate("imago_pat_nope") is None
    # A second store (the CLI beside the service) sees the same tokens.
    assert [item.token_id for item in AccessTokenStore(tmp_path).list()] == [token.token_id]
    assert AccessTokenStore(tmp_path).list()[0].last_used_at is not None

    assert store.revoke(token.token_id) is True
    assert store.authenticate(secret) is None
    assert store.revoke(token.token_id) is False


def test_store_rejects_expired_tokens_and_bad_requests(tmp_path, monkeypatch):
    store = AccessTokenStore(tmp_path)
    _token, secret = store.create("short", "read", 1)
    real_datetime = tokens_module.datetime

    class Later(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime.now(tz) + timedelta(days=1, seconds=1)

    monkeypatch.setattr(tokens_module, "datetime", Later)
    assert store.authenticate(secret) is None
    monkeypatch.setattr(tokens_module, "datetime", real_datetime)

    for name, scope, days in (("", "write", None), ("x", "admin", None), ("x", "read", 0), ("x", "read", True)):
        with pytest.raises(AccessTokenError):
            store.create(name, scope, days)
    _never, forever = store.create("forever", "read", None)
    assert store.authenticate(forever).expires_at is None


def test_store_check_names_a_token_store_at_another_version(tmp_path):
    (tmp_path / AccessTokenStore.FILENAME).write_text(json.dumps({"version": 99, "tokens": []}))
    [problem] = check_stores(tmp_path)
    assert problem.store == "access token store"
    with pytest.raises(OSError):
        AccessTokenStore(tmp_path).list()


def test_http_api_authenticates_bearer_tokens(tmp_path):
    state = tmp_path / "state"
    catalog = ImageCatalog(tmp_path / "output", state)
    store = AccessTokenStore(state)
    _write, write_secret = store.create("write", "write", None)
    _read, read_secret = store.create("read", "read", None)
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source")) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        assert _request(base, "/v1/images", token=write_secret)[0] == HTTPStatus.OK
        assert _request(base, "/v1/images", token=read_secret)[0] == HTTPStatus.OK

        code, headers, body = _request(base, "/v1/images", token=f"{TOKEN_PREFIX}000000000000_{'a' * 43}")
        assert code == HTTPStatus.UNAUTHORIZED
        assert json.loads(body)["error"]["code"] == "invalid_token"
        assert headers["WWW-Authenticate"].startswith("Bearer")

        code, headers, body = _request(
            base, "/v1/images/delete", method="POST", token=read_secret, payload={"ids": ["0" * 32]},
        )
        assert code == HTTPStatus.FORBIDDEN
        assert json.loads(body)["error"]["code"] == "insufficient_scope"
        code, _headers, body = _request(
            base, "/v1/images/delete", method="POST", token=write_secret, payload={"ids": ["0" * 32]},
        )
        assert code == HTTPStatus.OK

        # A token prefix anywhere in a second Authorization header still has
        # to authenticate on its own.
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.putrequest("GET", "/v1/images", skip_host=True)
        connection.putheader("Host", f"{host}:{port}")
        connection.putheader("Authorization", f"Bearer {write_secret}")
        connection.putheader("Authorization", "Bearer something-else")
        connection.endheaders()
        assert connection.getresponse().status == HTTPStatus.UNAUTHORIZED
        connection.close()
        # The token must be presented as a bearer token.
        request = Request(base + "/v1/images", headers={"Authorization": f"Basic {write_secret}"})
        with pytest.raises(HTTPError) as caught:
            urlopen(request, timeout=5)
        assert caught.value.code == HTTPStatus.UNAUTHORIZED

        # Other bearer credentials are the proxy's business, as before.
        request = Request(base + "/v1/images", headers={"Authorization": "Bearer eyJhbGciOi.jwt"})
        with urlopen(request, timeout=5) as response:
            assert response.status == HTTPStatus.OK


def test_http_api_manages_tokens_only_without_a_token(tmp_path):
    state = tmp_path / "state"
    catalog = ImageCatalog(tmp_path / "output", state)
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source")) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        code, _headers, body = _request(
            base, "/v1/access-tokens", method="POST",
            payload={"name": "laptop", "scope": "write", "expires_in_days": 90},
        )
        assert code == HTTPStatus.CREATED
        created = json.loads(body)
        secret = created["secret"]
        token_id = created["token"]["id"]
        assert created["token"]["scope"] == "write"
        expires = datetime.fromisoformat(created["token"]["expires_at"])
        assert timedelta(days=89) < expires - datetime.now(timezone.utc) <= timedelta(days=90)

        code, _headers, body = _request(base, "/v1/access-tokens")
        assert code == HTTPStatus.OK
        [listed] = json.loads(body)["tokens"]
        assert listed["id"] == token_id and "secret" not in listed and "hash" not in listed

        for method, path, payload in (
            ("GET", "/v1/access-tokens", None),
            ("POST", "/v1/access-tokens", {"name": "more", "scope": "write", "expires_in_days": None}),
            ("DELETE", f"/v1/access-tokens/{token_id}", None),
        ):
            code, _headers, body = _request(base, path, method=method, token=secret, payload=payload)
            assert code == HTTPStatus.FORBIDDEN
            assert json.loads(body)["error"]["code"] == "session_required"

        code, _headers, body = _request(
            base, "/v1/access-tokens", method="POST", payload={"name": "x", "scope": "admin", "expires_in_days": 1},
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
            create_access_token=None,
            list_access_tokens=False,
            revoke_access_token=None,
            access_token_scope="write",
            access_token_days=90,
        )
        vars(args).update(options)
        assert _access_tokens(args) == 0
        return capsys.readouterr().out

    created = json.loads(run(create_access_token="ci", access_token_scope="read", access_token_days=0))
    assert created["token"]["scope"] == "read" and created["token"]["expires_at"] is None
    assert created["secret"].startswith(TOKEN_PREFIX)
    [listed] = json.loads(run(list_access_tokens=True))
    assert listed["id"] == created["token"]["id"]
    assert run(revoke_access_token=listed["id"]).strip() == f"revoked {listed['id']}"
    with pytest.raises(SystemExit):
        run(revoke_access_token=listed["id"])
