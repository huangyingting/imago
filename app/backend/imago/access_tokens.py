"""Personal access tokens for scripts and other non-browser clients.

The Studio reaches the API through the operator's proxy, which signs people in.
A script has no browser session, so the proxy lets requests that carry an
``imago_pat_`` bearer token through to ``/v1/*`` unauthenticated and this store
decides: every request presenting such a token is checked here, whichever route
it took. Only a SHA-256 hash of each secret is kept; the secret is shown once,
when the token is created.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import os
import re
import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .fields import utc_now
from .state import read_json_store, write_json_store

ACCESS_TOKEN_STORE_VERSION = 1
TOKEN_PREFIX = "imago_pat_"
SCOPES = ("read", "write")
MAX_TOKENS = 100
MAX_NAME_LENGTH = 80
MAX_EXPIRY_DAYS = 3650
#: ``last_used_at`` is rewritten at most this often per token.
LAST_USED_RESOLUTION = timedelta(hours=1)

TOKEN_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_SECRET_PATTERN = re.compile(rf"{TOKEN_PREFIX}([0-9a-f]{{12}})_[A-Za-z0-9_-]{{43}}")


class AccessTokenError(ValueError):
    """A token request the store refuses."""


@dataclass(frozen=True)
class AccessToken:
    token_id: str
    name: str
    scope: str
    created_at: str
    expires_at: str | None
    last_used_at: str | None
    secret_hash: str

    def allows(self, method: str) -> bool:
        return self.scope == "write" or method in {"GET", "HEAD"}

    def expired(self, now: datetime) -> bool:
        return self.expires_at is not None and _parse(self.expires_at) <= now

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.token_id,
            "name": self.name,
            "scope": self.scope,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "last_used_at": self.last_used_at,
        }

    def record(self) -> dict[str, Any]:
        return {**self.as_json(), "hash": self.secret_hash}


def _parse(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("ascii")).hexdigest()


def _token(entry: Any, path: Path) -> AccessToken:
    keys = {"id", "name", "scope", "created_at", "expires_at", "last_used_at", "hash"}
    if (
        not isinstance(entry, dict)
        or set(entry) != keys
        or not isinstance(entry["id"], str)
        or not TOKEN_ID_PATTERN.fullmatch(entry["id"])
        or entry["scope"] not in SCOPES
        or not all(isinstance(entry[key], str) for key in ("name", "created_at", "hash"))
        or not all(entry[key] is None or isinstance(entry[key], str) for key in ("expires_at", "last_used_at"))
    ):
        raise OSError(f"invalid access token store {path}")
    return AccessToken(
        token_id=entry["id"],
        name=entry["name"],
        scope=entry["scope"],
        created_at=entry["created_at"],
        expires_at=entry["expires_at"],
        last_used_at=entry["last_used_at"],
        secret_hash=entry["hash"],
    )


class AccessTokenStore:
    """JSON-backed token set, shared by the service and the CLI.

    The CLI may change the file while the service runs, so every read checks
    the file's identity and every change takes an exclusive file lock around
    its read-modify-write.
    """

    FILENAME = "access-tokens.json"

    def __init__(self, state_dir: str | os.PathLike):
        self.path = Path(state_dir).expanduser().resolve() / self.FILENAME
        self._lock_path = self.path.with_name(f".{self.FILENAME}.lock")
        self._lock = threading.Lock()
        self._identity: tuple[int, int, int] | None = None
        self._tokens: dict[str, AccessToken] = {}

    def _file_identity(self) -> tuple[int, int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return (stat.st_ino, stat.st_mtime_ns, stat.st_size)

    def _load_locked(self) -> dict[str, AccessToken]:
        identity = self._file_identity()
        if identity is not None and identity == self._identity:
            return self._tokens
        payload = read_json_store(
            self.path, "access token store", version=("version", ACCESS_TOKEN_STORE_VERSION),
        )
        entries = [] if payload is None else payload.get("tokens")
        if not isinstance(entries, list):
            raise OSError(f"invalid access token store {self.path}")
        tokens = {token.token_id: token for token in (_token(entry, self.path) for entry in entries)}
        self._tokens = tokens
        self._identity = identity
        return tokens

    @contextmanager
    def _changing(self) -> Iterator[dict[str, AccessToken]]:
        """Yield a copy of the current tokens and store it when the block
        returns, under both the thread lock and the cross-process file lock."""
        with self._lock:
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._lock_path, "a") as lock_file:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                self._identity = None
                tokens = dict(self._load_locked())
                yield tokens
                write_json_store(
                    self.path,
                    {
                        "version": ACCESS_TOKEN_STORE_VERSION,
                        "tokens": [token.record() for token in tokens.values()],
                    },
                    mode=0o600,
                )
                self._tokens = tokens
                self._identity = self._file_identity()

    def list(self) -> list[AccessToken]:
        with self._lock:
            tokens = self._load_locked()
        return sorted(tokens.values(), key=lambda token: token.created_at, reverse=True)

    def create(self, name: str, scope: str, expires_in_days: int | None) -> tuple[AccessToken, str]:
        """Create a token and return it with its secret, which is not stored."""
        name = name.strip() if isinstance(name, str) else ""
        if not name or len(name) > MAX_NAME_LENGTH or any(ord(character) < 32 for character in name):
            raise AccessTokenError(f"name must be 1 to {MAX_NAME_LENGTH} printable characters")
        if scope not in SCOPES:
            raise AccessTokenError(f"scope must be one of: {', '.join(SCOPES)}")
        if expires_in_days is not None and (
            isinstance(expires_in_days, bool)
            or not isinstance(expires_in_days, int)
            or not 1 <= expires_in_days <= MAX_EXPIRY_DAYS
        ):
            raise AccessTokenError(f"expires_in_days must be 1 to {MAX_EXPIRY_DAYS}, or null for no expiry")
        now = datetime.now(timezone.utc)
        with self._changing() as tokens:
            if len(tokens) >= MAX_TOKENS:
                raise AccessTokenError(f"at most {MAX_TOKENS} access tokens may exist")
            token_id = secrets.token_hex(6)
            while token_id in tokens:
                token_id = secrets.token_hex(6)
            secret = f"{TOKEN_PREFIX}{token_id}_{secrets.token_urlsafe(32)}"
            token = AccessToken(
                token_id=token_id,
                name=name,
                scope=scope,
                created_at=utc_now(),
                expires_at=(
                    None if expires_in_days is None
                    else (now + timedelta(days=expires_in_days)).isoformat(timespec="seconds")
                ),
                last_used_at=None,
                secret_hash=_hash(secret),
            )
            tokens[token_id] = token
        return token, secret

    def revoke(self, token_id: str) -> bool:
        with self._changing() as tokens:
            return tokens.pop(token_id, None) is not None

    def authenticate(self, secret: str) -> AccessToken | None:
        """The live token ``secret`` belongs to, or None."""
        match = _SECRET_PATTERN.fullmatch(secret)
        if match is None:
            return None
        with self._lock:
            token = self._load_locked().get(match.group(1))
        now = datetime.now(timezone.utc)
        if (
            token is None
            or not hmac.compare_digest(token.secret_hash, _hash(secret))
            or token.expired(now)
        ):
            return None
        if token.last_used_at is None or now - _parse(token.last_used_at) >= LAST_USED_RESOLUTION:
            try:
                with self._changing() as tokens:
                    current = tokens.get(token.token_id)
                    if current is not None:
                        tokens[token.token_id] = AccessToken(
                            **{**current.__dict__, "last_used_at": utc_now()}
                        )
            except OSError:
                pass
        return token
