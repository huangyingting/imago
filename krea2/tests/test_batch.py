"""Prompt-file discovery and durable SQLite queue tests."""

from __future__ import annotations

import os
import shutil
import sqlite3

import pytest

from krea2pipe import batch


def _remove_v4_indexes(db):
    for name in (
        "source_prompt_inserted",
        "source_prompt_completed",
        "source_prompt_reset",
    ):
        db.execute(f"DROP TRIGGER {name}")
    for name in (
        "source_files_order",
        "source_prompts_occurrence",
        "source_prompts_identity",
        "source_prompts_ready",
    ):
        db.execute(f"DROP INDEX {name}")
    db.execute("ALTER TABLE source_prompts DROP COLUMN pending")
    db.execute(
        """
        CREATE INDEX source_prompts_pending
        ON source_prompts (source_id, active, file_id, line_number, prompt_id)
        """
    )
    db.execute("ALTER TABLE source_files DROP COLUMN profile_name")
    db.execute("ALTER TABLE source_files DROP COLUMN profile_revision")


def _legacy_v2_source_database(state):
    current = state / batch.SOURCE_QUEUE_DATABASE_NAME
    db = sqlite3.connect(current)
    try:
        _remove_v4_indexes(db)
        db.execute("DROP INDEX source_prompts_pending")
        db.execute(
            "ALTER TABLE source_prompts RENAME TO queue_prompts"
        )
        db.execute(
            """
            ALTER TABLE source_prompt_completions
            RENAME TO completed_prompts
            """
        )
        db.execute(
            """
            CREATE INDEX queue_prompts_pending
            ON queue_prompts (
                source_id, active, file_id, line_number, prompt_id
            )
            """
        )
        db.execute("PRAGMA user_version=2")
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()
    legacy = state / ".krea2pipe-source.sqlite3"
    current.replace(legacy)
    return legacy


def test_iter_prompts_skips_blank_and_comment_lines(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("first\n\n# a comment\n  second  \n")
    prompts = list(batch.iter_prompts(f))
    assert [(p.line, p.text) for p in prompts] == [(1, "first"), (4, "second")]


def test_iter_prompts_pins_file_profile_before_first_prompt(tmp_path):
    file = tmp_path / "profiled.txt"
    file.write_text(
        "\ufeff# ordinary comment\n"
        "# krea2-profile: visual-relay\n"
        "\n"
        "first\n"
        "second\n"
    )

    prompts = list(batch.iter_prompts(file))

    assert [prompt.profile_reference for prompt in prompts] == [
        "visual-relay@1",
        "visual-relay@1",
    ]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (
            "# krea2-profile: visual-relay@1\n"
            "# krea2-profile: fast@1\n"
            "prompt\n",
            "duplicate krea2-profile",
        ),
        (
            "prompt\n# krea2-profile: visual-relay@1\n",
            "must appear before the first prompt",
        ),
        (
            "# krea2-profile visual-relay@1\nprompt\n",
            "invalid krea2-profile directive",
        ),
        (
            "# krea2-profile: missing@1\nprompt\n",
            "unknown pipeline profile",
        ),
    ],
)
def test_iter_prompts_rejects_invalid_profile_directives(
    tmp_path,
    contents,
    message,
):
    file = tmp_path / "invalid.txt"
    file.write_text(contents)

    with pytest.raises(ValueError, match=message):
        list(batch.iter_prompts(file))


def test_iter_prompts_walks_a_folder_in_a_stable_order(tmp_path):
    (tmp_path / "b.txt").write_text("bravo\n")
    (tmp_path / "a.txt").write_text("alpha\n")
    (tmp_path / "notes.md").write_text("ignored\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.prompt").write_text("charlie\n")
    assert [p.text for p in batch.iter_prompts(tmp_path)] == ["alpha", "bravo", "charlie"]


def test_iter_prompts_rejects_a_folder_without_prompt_files(tmp_path):
    (tmp_path / "image.png").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        list(batch.iter_prompts(tmp_path))


def test_source_queue_indexes_a_large_tree_incrementally(tmp_path, monkeypatch):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    for file_index in range(100):
        (source / f"{file_index:03}.txt").write_text(
            "".join(f"prompt {file_index}-{line}\n" for line in range(100))
        )

    with batch.SourceQueue(source, output) as queue:
        assert queue.reconcile() == 100
        assert queue.counts() == (10_000, 0, 10_000)

        original_open = batch.Path.open

        def reject_prompt_reread(path, *args, **kwargs):
            if path.suffix == ".txt":
                raise AssertionError(f"unchanged prompt file was reread: {path}")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(batch.Path, "open", reject_prompt_reread)
        assert queue.reconcile() == 0
        assert queue.counts() == (10_000, 0, 10_000)


def test_interrupted_source_reconciliation_does_not_remove_unscanned_files(
    tmp_path,
):
    source = tmp_path / "source"
    source.mkdir()
    first = source / "first.txt"
    second = source / "second.txt"
    first.write_text("first\n")
    second.write_text("second\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        second.unlink()

        assert queue.reconcile(lambda: True) is None
        assert queue.counts() == (2, 0, 2)
        queue.reconcile()
        assert queue.counts() == (1, 0, 1)


def test_source_queue_combines_files_and_folders(tmp_path):
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha\n")
    file = tmp_path / "standalone.prompt"
    file.write_text("bravo\n")

    with batch.SourceQueue([folder, file], tmp_path / "output") as queue:
        queue.reconcile()
        assert queue.counts() == (2, 0, 2)
        assert queue.next_pending().text == "alpha"


def test_source_queue_accepts_an_explicit_file_with_any_extension(tmp_path):
    file = tmp_path / "prompts.data"
    file.write_text("explicit prompt\n")

    with batch.SourceQueue(file, tmp_path / "output") as queue:
        queue.reconcile()
        assert queue.counts() == (1, 0, 1)


def test_source_queue_rejects_unversioned_schema_for_future_migration(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    state.mkdir()
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        db.execute("CREATE TABLE source_prompts(text TEXT NOT NULL)")

    with pytest.raises(batch.SourceQueueSchemaError, match="unversioned"):
        batch.SourceQueue(source, state)


def test_source_queue_rejects_an_older_version(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    state.mkdir()
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        db.execute("PRAGMA user_version=1")

    with pytest.raises(batch.SourceQueueSchemaError, match=rf"schema 1.*expected {batch.SourceQueue._SCHEMA_VERSION}"):
        batch.SourceQueue(source, state)


def test_source_queue_migrates_legacy_database_and_v2_tables(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    state = tmp_path / "state"

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())

    current = state / batch.SOURCE_QUEUE_DATABASE_NAME
    legacy = _legacy_v2_source_database(state)

    with batch.SourceQueue(source, state) as queue:
        assert queue.path == current
        assert queue.counts() == (2, 1, 1)
        assert queue.next_pending().text == "two"
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == batch.SourceQueue._SCHEMA_VERSION
        tables = {
            row["name"]
            for row in queue._db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"source_prompts", "source_prompt_completions"} <= tables
        assert not {"queue_prompts", "completed_prompts"} & tables

    assert current.exists()
    assert not legacy.exists()


def test_source_queue_migration_preserves_uncheckpointed_wal(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    origin = tmp_path / "origin"
    snapshot = tmp_path / "snapshot"

    with batch.SourceQueue(source, origin) as queue:
        queue.reconcile()
    legacy = _legacy_v2_source_database(origin)
    writer = sqlite3.connect(legacy)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        prompt_id = writer.execute(
            """
            SELECT prompt_id FROM queue_prompts
            ORDER BY line_number LIMIT 1
            """
        ).fetchone()[0]
        writer.execute(
            """
            INSERT INTO completed_prompts(prompt_id, completed_at)
            VALUES (?, 1)
            """,
            (prompt_id,),
        )
        writer.commit()
        wal = origin / f"{legacy.name}-wal"
        assert wal.stat().st_size > 0
        snapshot.mkdir()
        shutil.copy2(legacy, snapshot / legacy.name)
        shutil.copy2(wal, snapshot / wal.name)
        shm = origin / f"{legacy.name}-shm"
        if shm.exists():
            shutil.copy2(shm, snapshot / shm.name)
    finally:
        writer.close()

    with batch.SourceQueue(source, snapshot) as queue:
        assert queue.counts() == (2, 1, 1)
        assert queue.next_pending().text == "two"

    assert (snapshot / batch.SOURCE_QUEUE_DATABASE_NAME).exists()
    assert not (snapshot / legacy.name).exists()
    assert not (snapshot / f"{legacy.name}-wal").exists()
    assert not (snapshot / f"{legacy.name}-shm").exists()


def test_source_queue_migration_rejects_active_legacy_database(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
    legacy = _legacy_v2_source_database(state)

    reader = sqlite3.connect(legacy)
    try:
        reader.execute("PRAGMA journal_mode=WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM queue_prompts").fetchone()
        writer = sqlite3.connect(legacy)
        try:
            writer.execute(
                "UPDATE source_files SET seen_scan = seen_scan + 1"
            )
            writer.commit()
        finally:
            writer.close()

        with pytest.raises(OSError, match="cannot migrate active"):
            batch.SourceQueue(source, state)
    finally:
        reader.close()

    assert legacy.exists()
    assert not (state / batch.SOURCE_QUEUE_DATABASE_NAME).exists()


def test_source_queue_v2_migration_is_atomic(tmp_path, monkeypatch):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
    _legacy_v2_source_database(state)
    original_migrate = batch.SourceQueue._migrate_v2

    def interrupt_after_renames(queue):
        original_migrate(queue)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(
            batch.SourceQueue,
            "_migrate_v2",
            interrupt_after_renames,
        )
        with pytest.raises(KeyboardInterrupt):
            batch.SourceQueue(source, state)

    current = state / batch.SOURCE_QUEUE_DATABASE_NAME
    with sqlite3.connect(current) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"queue_prompts", "completed_prompts"} <= tables
        assert not {
            "source_prompts",
            "source_prompt_completions",
        } & tables

    with batch.SourceQueue(source, state) as queue:
        assert queue.counts() == (1, 0, 1)
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == batch.SourceQueue._SCHEMA_VERSION


def test_source_queue_rejects_current_and_legacy_database_conflict(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"

    with batch.SourceQueue(source, state):
        pass
    current = state / batch.SOURCE_QUEUE_DATABASE_NAME
    shutil.copy2(current, state / ".krea2pipe-source.sqlite3")

    with pytest.raises(OSError, match="both current and legacy"):
        batch.SourceQueue(source, state)


def test_source_queue_initializes_schema_atomically(tmp_path, monkeypatch):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    original_create_schema = batch.SourceQueue._create_schema

    def interrupt_after_schema_creation(queue):
        original_create_schema(queue)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(batch.SourceQueue, "_create_schema", interrupt_after_schema_creation)
        with pytest.raises(KeyboardInterrupt):
            batch.SourceQueue(source, state)

    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert not tables & {
            "source_files",
            "source_prompts",
            "source_prompt_completions",
        }

    with batch.SourceQueue(source, state) as queue:
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == batch.SourceQueue._SCHEMA_VERSION


def test_source_queue_state_survives_deleted_image_output(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    output = tmp_path / "output"
    output.mkdir()
    (output / "image.jpg").write_bytes(b"image")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
        shutil.rmtree(output)
        source.write_text("one\ntwo\n")
        queue.update_paths({source})

        assert queue.counts() == (2, 1, 1)
        assert queue.next_pending().text == "two"


def test_compact_source_queue_does_not_store_large_prompt_text(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text(
        "".join(f"{line:04d}-{'x' * 1195}\n" for line in range(1000))
    )
    state = tmp_path / "state"

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        while prompt := queue.next_pending():
            queue.mark(prompt)
        queue._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        queue._db.execute("VACUUM")
        assert queue.counts() == (1000, 1000, 0)
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == batch.SourceQueue._SCHEMA_VERSION
        columns = {
            row["name"]
            for row in queue._db.execute("PRAGMA table_info(source_prompts)")
        }
        assert "text" not in columns and "file_path" not in columns

    database = state / batch.SOURCE_QUEUE_DATABASE_NAME
    assert database.stat().st_size < 250_000
    assert source.stat().st_size > 1_200_000


def test_source_queue_hash_verifies_prompt_read_by_byte_offset(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        original = source.stat()
        source.write_text("two\n")
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))

        assert queue.next_pending().text == "two"


def test_source_queue_reads_a_bom_prefixed_first_prompt(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("\ufefffirst prompt\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        assert queue.next_pending().text == "first prompt"


def test_source_queue_migrates_v3_pending_state_atomically(tmp_path, monkeypatch):
    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        _remove_v4_indexes(db)
        db.execute("PRAGMA user_version=3")
    original = batch.SourceQueue._create_schema
    with monkeypatch.context() as patch:
        def interrupted(queue):
            original(queue)
            raise KeyboardInterrupt
        patch.setattr(batch.SourceQueue, "_create_schema", interrupted)
        with pytest.raises(KeyboardInterrupt):
            batch.SourceQueue(source, state)
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert "pending" not in {
            row[1] for row in db.execute("PRAGMA table_info(source_prompts)")
        }
    with batch.SourceQueue(source, state) as queue:
        assert queue.next_pending().text == "two"
        assert queue.counts() == (2, 1, 1)
        assert queue.reset() == 1
        assert queue.next_pending().text == "one"


def test_source_queue_migrates_v4_profile_columns_without_requeueing(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        db.execute("ALTER TABLE source_files DROP COLUMN profile_name")
        db.execute("ALTER TABLE source_files DROP COLUMN profile_revision")
        db.execute("PRAGMA user_version=4")

    with batch.SourceQueue(source, state) as queue:
        assert queue.counts() == (2, 1, 1)
        assert queue.next_pending().text == "two"
        assert queue.reconcile() == 0
        assert queue.counts() == (2, 1, 1)
        columns = {
            row["name"]
            for row in queue._db.execute("PRAGMA table_info(source_files)")
        }
        assert {"profile_name", "profile_revision"} <= columns
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == batch.SourceQueue._SCHEMA_VERSION


def test_source_queue_migration_reindexes_existing_profile_directives(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("# legacy comment\none\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        db.execute("ALTER TABLE source_files DROP COLUMN profile_name")
        db.execute("ALTER TABLE source_files DROP COLUMN profile_revision")
        db.execute("PRAGMA user_version=4")
    source.write_text("# krea2-profile: visual-relay@1\none\n")

    with batch.SourceQueue(source, state) as queue:
        assert queue.reconcile() == 1
        assert queue.counts() == (1, 0, 1)
        assert queue.next_pending().profile_reference == "visual-relay@1"


def test_pending_lookup_reindexes_a_changed_file_profile(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text(
        "# krea2-profile: maximum-detail@1\n"
        "one\n"
        "two\n"
    )

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        first = queue.next_pending()
        assert first.profile_reference == "maximum-detail@1"
        queue.mark(first)

        previous = source.stat()
        source.write_text(
            "# krea2-profile: maximum-detail@2\n"
            "one\n"
            "two\n"
        )
        os.utime(
            source,
            ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000),
        )

        pending = queue.next_pending()
        assert pending.text == "one"
        assert pending.profile_reference == "maximum-detail@2"
        assert pending.identifier != first.identifier
        assert queue.counts() == (2, 0, 2)


def test_pending_lookup_does_not_scan_completed_prompt_history(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("".join(f"prompt-{index}\n" for index in range(10_000)))
    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        with queue._db:
            queue._db.execute(
                """
                INSERT INTO source_prompt_completions(prompt_id, completed_at)
                SELECT prompt_id, 1 FROM source_prompts WHERE line_number < 10000
                """
            )
        operations = []
        queue._db.set_progress_handler(lambda: operations.append(1) or 0, 100)
        try:
            assert queue.next_pending().text == "prompt-9999"
        finally:
            queue._db.set_progress_handler(None, 0)
        assert len(operations) < 15
        plan = queue._db.execute(
            """
            EXPLAIN QUERY PLAN SELECT MAX(occurrence) FROM source_prompts
            WHERE source_id = ? AND file_id = ? AND text_hash = ?
            """,
            (queue.source_id, 1, b"new"),
        ).fetchall()
        assert any("COVERING INDEX source_prompts_occurrence" in row[3] for row in plan)


def test_source_spec_canonicalizes_symlinked_inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    prompt = source / "prompt.txt"
    prompt.write_text("prompt\n")
    link = tmp_path / "linked-source"
    link.symlink_to(source, target_is_directory=True)

    spec = batch.SourceSpec([f"{link}/**/*.txt"])

    assert list(spec.iter_files()) == [prompt]
    assert spec.watch_roots == (source,)


def test_source_queue_applies_unified_include_and_exclude_globs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("keep\n")
    (source / "draft-a.txt").write_text("draft\n")
    archive = source / "archive"
    archive.mkdir()
    (archive / "old.txt").write_text("old\n")
    nested = source / "nested"
    nested.mkdir()
    (nested / "photo-1.data").write_text("photo\n")
    (nested / "photo-x.data").write_text("wrong class\n")

    sources = [
        f"{source}/**/*.txt",
        f"{source}/**/photo-[0-9].data",
        f"!{source}/archive/**",
        f"!{source}/**/draft-?.txt",
    ]
    with batch.SourceQueue(sources, tmp_path / "output") as queue:
        queue.reconcile()
        assert queue.counts() == (2, 0, 2)
        assert queue.next_pending().text == "keep"


def test_source_spec_resolves_relative_globs_and_derives_watch_roots(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    archive = source / "archive"
    archive.mkdir()
    keep = source / "keep.txt"
    keep.write_text("keep\n")
    (archive / "old.txt").write_text("old\n")
    monkeypatch.chdir(tmp_path)

    spec = batch.SourceSpec(["source/**/*.txt", "!source/archive/**"])

    assert list(spec.iter_files()) == [keep]
    assert spec.watch_roots == (source,)
    assert spec.identity == (
        str(source / "**" / "*.txt"),
        f"!{source / 'archive' / '**'}",
    )


def test_source_glob_star_does_not_cross_directory_boundaries(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    top = source / "top.txt"
    top.write_text("top\n")
    nested = source / "nested"
    nested.mkdir()
    (nested / "nested.txt").write_text("nested\n")

    spec = batch.SourceSpec([f"{source}/*.txt"])

    assert list(spec.iter_files()) == [top]


def test_source_spec_requires_a_positive_existing_root(tmp_path):
    with pytest.raises(ValueError, match="at least one positive"):
        batch.SourceSpec([f"!{tmp_path}/archive/**"])
    with pytest.raises(FileNotFoundError, match="source glob root"):
        batch.SourceSpec([f"{tmp_path}/missing/**/*.txt"])


def test_source_queue_indexes_only_appended_lines(tmp_path):
    source = tmp_path / "prompts.txt"
    output = tmp_path / "output"
    source.write_text("one\ntwo\n")

    with batch.SourceQueue(source, output) as queue:
        queue.reconcile()
        first = queue.next_pending()
        queue.mark(first)
        second = queue.next_pending()
        queue.mark(second)
        source.write_text("one\ntwo\nthree\n")
        assert queue.update_paths({source}) == 1
        assert queue.counts() == (3, 2, 1)
        assert queue.next_pending().text == "three"


def test_source_queue_persists_profile_and_applies_it_to_appended_lines(tmp_path):
    source = tmp_path / "prompts.txt"
    state = tmp_path / "state"
    source.write_text("# krea2-profile: visual-relay@1\none\n")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        first = queue.next_pending()
        assert first.profile_reference == "visual-relay@1"
        queue.mark(first)
        source.write_text(
            "# krea2-profile: visual-relay@1\none\ntwo\n"
        )
        assert queue.update_paths({source}) == 1
        second = queue.next_pending()
        assert second.text == "two"
        assert second.profile_reference == "visual-relay@1"

    with batch.SourceQueue(source, state) as queue:
        second = queue.next_pending()
        assert second.profile_reference == "visual-relay@1"


def test_source_queue_profile_change_requeues_unchanged_prompts(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("# krea2-profile: fast@1\nsame prompt\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        first = queue.next_pending()
        queue.mark(first)
        source.write_text(
            "# krea2-profile: visual-relay@1\nsame prompt\n"
        )
        assert queue.update_paths({source}) == 1

        assert queue.counts() == (1, 0, 1)
        changed = queue.next_pending()
        assert changed.text == "same prompt"
        assert changed.profile_reference == "visual-relay@1"
        assert changed.identifier != first.identifier


def test_source_queue_detects_profile_change_with_preserved_file_metadata(
    tmp_path,
):
    source = tmp_path / "prompts.txt"
    source.write_text("# krea2-profile: maximum-detail@1\nsame prompt\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        first = queue.next_pending()
        original = source.stat()
        source.write_text(
            "# krea2-profile: maximum-detail@2\nsame prompt\n"
        )
        os.utime(
            source,
            ns=(original.st_atime_ns, original.st_mtime_ns),
        )
        current = source.stat()
        assert queue._snapshot(current) == queue._snapshot(original)

        changed = queue.next_pending()
        assert changed.profile_reference == "maximum-detail@2"
        assert changed.identifier != first.identifier


def test_source_queue_recovers_when_file_disappears_during_verification(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "prompts.txt"
    source.write_text("# krea2-profile: fast@1\none\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        original_fingerprint = queue._file_fingerprint

        def remove_before_fingerprint(file, before):
            file.unlink()
            return original_fingerprint(file, before)

        monkeypatch.setattr(
            queue,
            "_file_fingerprint",
            remove_before_fingerprint,
        )
        assert queue.next_pending() is None
        assert queue.counts() == (0, 0, 0)


def test_source_queue_rejects_profile_directive_appended_after_prompt(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        source.write_text("one\n# krea2-profile: fast@1\n")

        with pytest.raises(ValueError, match="before the first prompt"):
            queue.update_paths({source})


def test_source_queue_preserves_status_across_rename_and_line_edits(tmp_path):
    source = tmp_path / "source"
    state = tmp_path / "state"
    source.mkdir()
    original = source / "original.txt"
    original.write_text("one\ntwo\nthree\n")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        first = queue.next_pending()
        assert first.text == "one"
        original_file_id = first.identifier
        queue.mark(first)

        moved = source / "nested" / "moved.txt"
        moved.parent.mkdir()
        original.rename(moved)
        moved.write_text("zero\none\nthree\nfour\n")
        queue.reconcile()

        assert queue.counts() == (4, 1, 3)
        prompts = []
        while prompt := queue.next_pending():
            prompts.append(prompt)
            queue.mark(prompt)
        assert [prompt.text for prompt in prompts] == ["zero", "three", "four"]
        one_id = queue._db.execute(
            """
            SELECT q.prompt_id
            FROM source_prompts AS q
            JOIN source_files AS f ON f.file_id = q.file_id
            WHERE f.path = ? AND q.line_number = 2
            """,
            (str(moved),),
        ).fetchone()[0]
        assert one_id == original_file_id


def test_source_queue_matches_git_style_recreated_move_with_edits(tmp_path):
    source = tmp_path / "source"
    state = tmp_path / "state"
    source.mkdir()
    original = source / "original.txt"
    original.write_text("one\ntwo\nthree\n")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
        queue.mark(queue.next_pending())

        original.unlink()
        queue.update_paths({original})
        moved = source / "renamed.txt"
        moved.write_text("zero\none\ntwo\nthree\n")
        queue.update_paths({moved})

        assert queue.counts() == (4, 2, 2)
        pending = []
        while prompt := queue.next_pending():
            pending.append(prompt.text)
            queue.mark(prompt)
        assert pending == ["zero", "three"]
        assert queue._db.execute(
            "SELECT COUNT(*) FROM source_files WHERE active = 1"
        ).fetchone()[0] == 1


def test_source_queue_treats_a_copy_as_a_distinct_file(tmp_path):
    source = tmp_path / "source"
    state = tmp_path / "state"
    source.mkdir()
    original = source / "original.txt"
    copy = source / "copy.txt"
    original.write_text("same\n")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
        shutil.copy2(original, copy)
        queue.update_paths({copy})

        assert queue.counts() == (2, 1, 1)
        assert queue.next_pending().file == copy.resolve()


def test_source_queue_reindexes_only_a_changed_file(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    first = source / "first.txt"
    second = source / "second.txt"
    first.write_text("keep\nold\n")
    second.write_text("untouched\n")

    with batch.SourceQueue(source, output) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
        first.write_text("keep\nnew\n")
        assert queue.update_paths({first}) == 1
        assert queue.counts() == (3, 1, 2)
        assert [queue.next_pending().text] == ["new"]


def test_source_queue_removes_deleted_pending_files(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    file = source / "pending.txt"
    file.write_text("pending\n")

    with batch.SourceQueue(source, output) as queue:
        queue.reconcile()
        file.unlink()
        assert queue.update_paths({file}) == 1
        assert queue.counts() == (0, 0, 0)


def test_source_queue_skips_multiple_deleted_files_during_read(tmp_path):
    source = tmp_path / "source"
    state = tmp_path / "state"
    source.mkdir()
    deleted = [source / f"{index}.txt" for index in range(4)]
    for file in deleted:
        file.write_text("deleted\n")
    (source / "remaining.txt").write_text("remaining\n")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        for file in deleted:
            file.unlink()
        assert queue.next_pending().text == "remaining"
        assert queue.counts() == (1, 0, 1)


def test_source_queue_survives_restart(tmp_path):
    source = tmp_path / "prompts.txt"
    state = tmp_path / "state"
    source.write_text("one\ntwo\n")

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        assert queue.counts() == (2, 0, 2)
        queue.mark(queue.next_pending())
        queue.mark(queue.next_pending())

    with batch.SourceQueue(source, state) as resumed:
        resumed.reconcile()
        assert resumed.counts() == (2, 2, 0)


def test_source_queue_persists_and_resets_rejected_prompts(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("invalid\nvalid\n")
    state = tmp_path / "state"

    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.reject(queue.next_pending(), "prompt is too long")

        assert queue.failure_count() == 1
        assert queue.counts() == (2, 0, 1)
        assert queue.next_pending().text == "valid"

    with batch.SourceQueue(source, state) as resumed:
        assert resumed.failure_count() == 1
        assert resumed.next_pending().text == "valid"
        assert resumed.reset() == 1
        assert resumed.failure_count() == 0
        assert resumed.counts() == (2, 0, 2)
        assert resumed.next_pending().text == "invalid"


def test_source_oom_retries_are_durable_bounded_and_do_not_block_later_files(tmp_path):
    source = tmp_path / "prompts"
    source.mkdir()
    (source / "a.txt").write_text("first\n")
    (source / "b.txt").write_text("second\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        prompt = queue.next_pending(now=100)
        assert prompt.text == "first"
        assert queue.retry_oom(prompt, "OOM 1", now=100)
        assert queue.next_retry_delay(now=100) == 60
        assert queue.next_pending(now=100).text == "second"
        assert queue.next_pending(now=160).text == "first"
        assert queue.counts() == (2, 0, 2)
        assert queue.failure_count() == 0
    with batch.SourceQueue(source, state) as queue:
        assert queue.next_retry_delay(now=100) == 60
        assert queue.retry_oom(prompt, "OOM 2", now=160)
        assert queue.next_retry_delay(now=160) == 120
        assert queue.retry_oom(prompt, "OOM 3", now=280)
        assert queue.next_retry_delay(now=280) == 240
        assert not queue.retry_oom(prompt, "OOM final", now=520)
        assert queue.next_retry_delay(now=520) is None
        assert queue.failure_count() == 1
        assert queue.next_pending(now=520).text == "second"
        assert queue.next_pending(now=520).text == "second"
    with batch.SourceQueue(source, state) as queue:
        assert queue.failure_count() == 1
        assert queue.reset() == 1
        assert queue.next_pending(now=520).text == "first"


def test_source_schema_six_migrates_before_first_oom(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
    with sqlite3.connect(state / batch.SOURCE_QUEUE_DATABASE_NAME) as db:
        db.execute("PRAGMA user_version=6")
    with batch.SourceQueue(source, state) as queue:
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == batch.SourceQueue._SCHEMA_VERSION
        prompt = queue.next_pending(now=0)
        assert queue.retry_oom(prompt, "OOM", now=0)
    with batch.SourceQueue(source, state) as queue:
        assert queue.next_retry_delay(now=0) == 60
        assert queue.next_pending(now=0) is None


def test_source_oom_success_or_anatomy_rejection_clears_retry_state(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        first = queue.next_pending(now=0)
        assert queue.retry_oom(first, "OOM", now=0)
        second = queue.next_pending(now=0)
        assert second.text == "two"
        queue.mark(second)
        assert queue.next_retry_delay(now=0) == 60
        queue.mark(first)
        assert queue.next_retry_delay(now=0) is None
        assert queue.counts() == (2, 2, 0)
    with batch.SourceQueue(source, state) as queue:
        queue.reset()
        first = queue.next_pending(now=0)
        assert queue.retry_oom(first, "OOM", now=0)
        queue.reject(first, "anatomy")
        assert queue.next_retry_delay(now=0) is None
        assert queue.failure_count() == 1


def test_source_queue_reset_clears_active_completion_state(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    output = tmp_path / "output"

    with batch.SourceQueue(source, output) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())
        assert queue.counts() == (2, 1, 1)
        assert queue.reset() == 1
        assert queue.counts() == (2, 0, 2)


def test_source_watcher_reports_new_prompt_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()

    with batch.SourceWatcher(source) as watcher:
        file = source / "new.txt"
        file.write_text("new prompt\n")
        changed = watcher.wait(5)

    assert file.resolve() in {path.resolve() for path in changed}


def test_source_watcher_incrementally_updates_queue(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"

    spec = batch.SourceSpec([f"{source}/**/*.prompts"])
    with (
        batch.SourceQueue(spec, output) as queue,
        batch.SourceWatcher(spec) as watcher,
    ):
        queue.reconcile()
        ignored = source / "ignored.txt"
        ignored.write_text("ignored prompt\n")
        file = source / "new.prompts"
        file.write_text("new prompt\n")
        queue.update_paths(watcher.wait(5))
        assert queue.counts() == (1, 0, 1)
        assert queue.next_pending().text == "new prompt"


def test_seed_offset_is_stable(tmp_path):
    file = tmp_path / "p.txt"
    file.write_text("one\n")
    first = next(batch.iter_prompts(file))
    second = next(batch.iter_prompts(file))
    assert first.seed_offset == second.seed_offset


def test_output_lock_rejects_a_concurrent_renderer(tmp_path):
    with batch.OutputLock(tmp_path):
        with pytest.raises(batch.AlreadyRunningError, match="another krea2pipe process"):
            with batch.OutputLock(tmp_path):
                pass

    # Releasing the first lock makes the output directory available again.
    with batch.OutputLock(tmp_path):
        pass


def test_theme_progress_persists_index_and_original_seeds(tmp_path):
    seeds = {"base": 11, "tiled_redraw": 22, "seedvr2": 33}
    progress = batch.ThemeProgress(tmp_path, "calm ocean", seeds)
    assert progress.next_index == 0
    assert progress.seeds == seeds
    progress.mark_completed(0)
    progress.mark_completed(1)

    resumed = batch.ThemeProgress(
        tmp_path,
        "calm ocean",
        {"base": 999, "tiled_redraw": 999, "seedvr2": 999},
    )
    assert resumed.next_index == 2
    assert resumed.seeds == seeds


def test_theme_progress_rejects_an_older_state_schema(tmp_path):
    path = tmp_path / batch.THEME_PROGRESS_NAME
    path.write_text('{"schema_version": 1, "themes": {}}')

    with pytest.raises(batch.ThemeProgressError, match="unsupported theme progress"):
        batch.ThemeProgress(
            tmp_path,
            "theme",
            {"base": 1, "tiled_redraw": 2, "seedvr2": 3},
        )


def test_theme_progress_tracks_themes_independently(tmp_path):
    first = batch.ThemeProgress(
        tmp_path, "ocean", {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    )
    first.mark_completed(0)
    second = batch.ThemeProgress(
        tmp_path, "forest", {"base": 4, "tiled_redraw": 5, "seedvr2": 6}
    )
    assert second.next_index == 0
    assert batch.ThemeProgress(
        tmp_path, "ocean", {"base": 7, "tiled_redraw": 8, "seedvr2": 9}
    ).next_index == 1


def test_theme_progress_tracks_system_prompts_independently(tmp_path):
    seeds = {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    first = batch.ThemeProgress(tmp_path, "ocean", seeds, "Use Chinese.")
    first.mark_completed(0)

    second = batch.ThemeProgress(tmp_path, "ocean", seeds, "Use English.")

    assert second.next_index == 0
    assert batch.ThemeProgress(
        tmp_path, "ocean", seeds, "Use Chinese."
    ).next_index == 1


def test_theme_progress_tracks_recipe_revisions_independently(tmp_path):
    seeds = {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    first = batch.ThemeProgress(
        tmp_path,
        "ocean",
        seeds,
        generation_revision="recipe-a\0revision-1",
    )
    first.mark_completed(0)

    second = batch.ThemeProgress(
        tmp_path,
        "ocean",
        {"base": 4, "tiled_redraw": 5, "seedvr2": 6},
        generation_revision="recipe-b\0revision-1",
    )

    assert second.next_index == 0
    assert batch.ThemeProgress(
        tmp_path,
        "ocean",
        seeds,
        generation_revision="recipe-a\0revision-1",
    ).next_index == 1


def test_theme_progress_migrates_a_matching_revisionless_entry(tmp_path):
    seeds = {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    legacy = batch.ThemeProgress(tmp_path, "ocean", seeds)
    legacy.mark_completed(0)
    legacy.mark_completed(1)

    migrated = batch.ThemeProgress(
        tmp_path,
        "ocean",
        seeds,
        generation_revision="recipe-a\0revision-1",
    )

    assert migrated.next_index == 2
    assert legacy.key not in migrated.state["themes"]


def test_theme_progress_does_not_migrate_mismatched_legacy_seeds(tmp_path):
    legacy = batch.ThemeProgress(
        tmp_path,
        "ocean",
        {"base": 1, "tiled_redraw": 2, "seedvr2": 3},
    )
    legacy.mark_completed(0)

    current = batch.ThemeProgress(
        tmp_path,
        "ocean",
        {"base": 4, "tiled_redraw": 5, "seedvr2": 6},
        generation_revision="recipe-b\0revision-1",
    )

    assert current.next_index == 0
    assert legacy.key in current.state["themes"]


def test_theme_progress_migrates_random_seed_progress_without_a_seed_match(
    tmp_path,
):
    legacy = batch.ThemeProgress(
        tmp_path,
        "ocean",
        {"base": 1, "tiled_redraw": 2, "seedvr2": 3},
    )
    legacy.mark_completed(0)

    current = batch.ThemeProgress(
        tmp_path,
        "ocean",
        {"base": 4, "tiled_redraw": 5, "seedvr2": 6},
        generation_revision="recipe-a\0revision-1",
        migrate_revisionless=True,
    )

    assert current.next_index == 1
    assert current.seeds == {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    assert legacy.key not in current.state["themes"]


def test_theme_progress_rejects_out_of_order_completion(tmp_path):
    progress = batch.ThemeProgress(
        tmp_path, "theme", {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    )
    with pytest.raises(ValueError, match="expected 0"):
        progress.mark_completed(1)


def test_theme_progress_reset_starts_sequence_over(tmp_path):
    seeds = {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    progress = batch.ThemeProgress(tmp_path, "theme", seeds)
    progress.mark_completed(0)
    assert progress.reset() == 1

    restarted = batch.ThemeProgress(tmp_path, "theme", seeds)
    assert restarted.next_index == 0
