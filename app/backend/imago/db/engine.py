"""SQLAlchemy Core engine lifecycle and schema-version guard for the control plane."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Connection, Engine, create_engine, event, inspect, select
from sqlalchemy.pool import StaticPool

from .schema import (
    CONTROL_PLANE_DB_NAME,
    CONTROL_PLANE_SCHEMA_VERSION,
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    DEFAULT_WORKSPACE_SLUG,
    METADATA,
    schema_meta,
    workspaces,
)


class ControlPlaneSchemaError(OSError):
    """Raised when the control-plane database is at an unsupported schema version."""


def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
    finally:
        cursor.close()


def sqlite_url_for_state_dir(state_dir: str | os.PathLike[str]) -> tuple[str, Path]:
    root = Path(state_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / CONTROL_PLANE_DB_NAME
    return f"sqlite:///{path}", path


class ControlPlaneDatabase:
    """Portable SQLAlchemy Core database backing Imago's catalog and identity stores."""

    def __init__(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        database_url: str | None = None,
    ) -> None:
        if database_url:
            self.url = database_url
            self.path: Path | None = None
        elif state_dir is not None:
            self.url, self.path = sqlite_url_for_state_dir(state_dir)
        else:
            raise ValueError("either state_dir or database_url is required")

        is_sqlite = self.url.startswith("sqlite:")
        is_memory = self.url in {"sqlite://", "sqlite:///:memory:"}
        engine_kwargs: dict[str, object] = {"future": True}
        if is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
            if is_memory:
                engine_kwargs["poolclass"] = StaticPool

        self.engine: Engine = create_engine(self.url, **engine_kwargs)
        if is_sqlite:
            event.listen(self.engine, "connect", _configure_sqlite_connection)
        try:
            self._initialize_schema()
        except BaseException:
            self.engine.dispose()
            raise

    def _initialize_schema(self) -> None:
        inspector = inspect(self.engine)
        existing_tables = set(inspector.get_table_names())
        with self.engine.begin() as conn:
            if not existing_tables:
                METADATA.create_all(conn)
                conn.execute(
                    schema_meta.insert().values(
                        key="schema_version",
                        value=str(CONTROL_PLANE_SCHEMA_VERSION),
                    )
                )
            else:
                if "schema_meta" not in existing_tables:
                    raise ControlPlaneSchemaError(
                        f"control-plane database {self.path or self.url}: "
                        f"unversioned schema, expected {CONTROL_PLANE_SCHEMA_VERSION}"
                    )
                row = conn.execute(
                    select(schema_meta.c.value).where(
                        schema_meta.c.key == "schema_version"
                    )
                ).first()
                version = int(row[0]) if row is not None and str(row[0]).isdigit() else None
                if version != CONTROL_PLANE_SCHEMA_VERSION:
                    raise ControlPlaneSchemaError(
                        f"control-plane database {self.path or self.url}: "
                        f"schema {version!r}, expected {CONTROL_PLANE_SCHEMA_VERSION}"
                    )
                # Ensure any tables defined for this version exist (idempotent).
                METADATA.create_all(conn)

            # Seed the default single-user workspace so Phase 1 works out of the box.
            existing_ws = conn.execute(
                select(workspaces.c.id).where(workspaces.c.id == DEFAULT_WORKSPACE_ID)
            ).first()
            if existing_ws is None:
                conn.execute(
                    workspaces.insert().values(
                        id=DEFAULT_WORKSPACE_ID,
                        slug=DEFAULT_WORKSPACE_SLUG,
                        name=DEFAULT_WORKSPACE_NAME,
                        kind="personal",
                        owner_user_id=None,
                        quota_storage_bytes=None,
                        quota_daily_jobs=None,
                        created_at=datetime.now(timezone.utc),
                    )
                )

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        with self.engine.connect() as conn:
            yield conn

    @contextmanager
    def begin(self) -> Iterator[Connection]:
        with self.engine.begin() as conn:
            yield conn

    def close(self) -> None:
        self.engine.dispose()

    def __enter__(self) -> ControlPlaneDatabase:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
