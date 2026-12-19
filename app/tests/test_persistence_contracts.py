from imago import jobs, recipes


def test_storage_versions_stay_stable_with_versioned_dlss_requests():
    assert jobs.SubmittedJobQueue._SCHEMA_VERSION == 2
    assert jobs.JOB_REQUEST_SCHEMA_VERSION == 16
    assert jobs._uses_legacy_snapshot_semantics(12) is False
    assert jobs._uses_legacy_snapshot_semantics(13) is False
    assert jobs._uses_legacy_snapshot_semantics(14) is False
    assert jobs._uses_legacy_snapshot_semantics(15) is False
    assert jobs._uses_legacy_snapshot_semantics(16) is False
    assert recipes.RECIPE_STORE_VERSION == 1


def test_recipe_store_envelope_remains_version_one(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        recipes.RecipeStore,
        "_write_json_atomic",
        staticmethod(lambda _path, payload: captured.update(payload)),
    )
    store = recipes.RecipeStore(".", default_recipe_id="default")
    recipe = recipes.Recipe(
        recipe_id="default",
        name="Original",
        description="",
        settings={"params": {}, "enhancement": {}, "output": {}},
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    store._write_locked({"default": recipe})

    assert set(captured) == {
        "version",
        "updated_at",
        "original_recipe_id",
        "default_recipe_id",
        "recipes",
    }
    assert captured["version"] == 1
    assert set(captured["recipes"][0]) == {
        "id",
        "name",
        "description",
        "workflow",
        "params",
        "enhancement",
        "output",
        "created_at",
        "updated_at",
    }
