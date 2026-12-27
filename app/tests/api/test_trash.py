"""The gallery trash: deletes rename into the area's ``.trash/``; restore and purge."""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.image_trash import TRASH_RETENTION_NS
from imago.runtime_status import RuntimeStatus
from gallery_layout import catalog_for


def _image(path: Path, color: str = "navy") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color).save(path)


def _request(base: str, path: str, *, method: str = "GET", payload: object = None) -> tuple[int, str, bytes]:
    request = Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={} if payload is None else {"Content-Type": "application/json"},
        method=method,
    )
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as exc:
        return exc.code, exc.headers.get_content_type(), exc.read()
    with response:
        return response.status, response.headers.get_content_type(), response.read()


def _ids(catalog: ImageCatalog) -> list[str]:
    records, _cursor, _total = catalog.search()
    return [record.image_id for record in records]


def test_delete_moves_the_image_into_its_area_trash_with_its_mark(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "day" / "a.png")
    catalog = catalog_for(output, tmp_path / "state")
    [image_id] = _ids(catalog)
    catalog.favorites.add(image_id)

    catalog.delete(image_id)

    assert not (output / "day" / "a.png").exists()
    assert not (output / ".trash").exists()
    [entry] = catalog.trash.entries()
    assert entry.image_id == image_id
    assert entry.origin == "batch"
    assert entry.relative_path == "day/a.png"
    assert entry.key == f"workspaces/owner/.trash/{entry.deleted_at_ns}-{image_id}/batch/day/a.png"
    assert entry.favorite is True
    assert (tmp_path / "media" / entry.key).is_file()
    # A full listing skips the trash, so the image stays out of the gallery.
    catalog.reconcile()
    assert _ids(catalog) == []


def test_http_api_lists_previews_restores_and_purges_trash(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    state = tmp_path / "state"
    for name, color in (("a.png", "navy"), ("b.png", "red"), ("c.png", "green")):
        _image(output / name, color)
    catalog = catalog_for(output, state)
    favorites = catalog.favorites
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source")) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        ids = _ids(catalog)
        favorites.add(ids[0], "a.png")

        code, _type, body = _request(base, "/v1/images/delete", method="POST", payload={"ids": ids})
        assert code == HTTPStatus.OK
        assert sorted(json.loads(body)["deleted"]) == sorted(ids)
        assert favorites.count() == 0

        code, _type, body = _request(base, "/v1/trash")
        assert code == HTTPStatus.OK
        listing = json.loads(body)
        assert listing["total"] == 3
        assert listing["retention_days"] == 30
        assert listing["bytes"] == sum(entry["size"] for entry in listing["entries"])
        by_image = {entry["image_id"]: entry for entry in listing["entries"]}
        assert by_image[ids[0]]["favorite"] is True
        assert {entry["path"] for entry in listing["entries"]} == {"a.png", "b.png", "c.png"}

        code, content_type, body = _request(base, by_image[ids[1]]["urls"]["thumbnail"])
        assert code == HTTPStatus.OK
        assert content_type == "image/webp"
        assert body[:4] == b"RIFF"

        # Restoring brings back the same ID and the favorite mark.
        code, _type, body = _request(
            base, "/v1/trash/restore", method="POST", payload={"ids": [by_image[ids[0]]["id"]]},
        )
        assert code == HTTPStatus.OK
        assert json.loads(body) == {"restored": [ids[0]], "missing": [], "conflicts": []}
        assert ids[0] in _ids(catalog)
        assert favorites.contains(ids[0])

        # A path taken again in the meantime is a conflict, not an overwrite.
        _image(output / "b.png", "yellow")
        code, _type, body = _request(
            base, "/v1/trash/restore", method="POST",
            payload={"ids": [by_image[ids[1]]["id"], by_image[ids[0]]["id"]]},
        )
        assert json.loads(body) == {
            "restored": [], "missing": [by_image[ids[0]]["id"]], "conflicts": [by_image[ids[1]]["id"]],
        }

        code, _type, body = _request(
            base, "/v1/trash/purge", method="POST", payload={"ids": [by_image[ids[2]]["id"]]},
        )
        assert json.loads(body) == {"purged": [by_image[ids[2]]["id"]], "missing": []}
        code, _type, body = _request(base, "/v1/trash/empty", method="POST")
        assert code == HTTPStatus.OK
        assert json.loads(body) == {"purged": 1}
        assert catalog.trash.entries() == []

        for invalid in ({}, {"ids": []}, {"ids": ["../a.png"]}, {"ids": ["x"], "other": 1}):
            code, _type, body = _request(base, "/v1/trash/restore", method="POST", payload=invalid)
            assert code == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == "invalid_request"
        code, _type, body = _request(base, f"/v1/trash/batch-1-{'0' * 32}/thumbnail")
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "trash_entry_not_found"


def test_create_and_idle_images_return_to_their_own_areas(tmp_path):
    media = tmp_path / "media"
    jobs, idle = media / "workspaces" / "owner" / "create", media / "system" / "idle"
    _image(jobs / "job-1" / "a.png")
    _image(idle / "b.png")
    catalog = catalog_for(jobs, tmp_path / "state")
    ids = _ids(catalog)
    deleted, missing, failed = catalog.delete_many(ids)
    assert sorted(deleted) == sorted(ids) and missing == [] and failed == []
    entries = catalog.trash.entries()
    assert {entry.origin for entry in entries} == {"create", "idle"}
    assert not (jobs / ".trash").exists() and not (idle / ".trash").exists()
    assert (media / "workspaces" / "owner" / ".trash").is_dir() and (media / "system" / ".trash").is_dir()

    restored, missing, conflicts = catalog.trash.restore(entry.entry_id for entry in entries)
    assert missing == [] and conflicts == []
    assert sorted(key for _entry, key in restored) == [
        "system/idle/b.png", "workspaces/owner/create/job-1/a.png",
    ]
    assert sorted(_ids(catalog)) == sorted(ids)


def test_expired_entries_are_purged_with_their_objects(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "a.png")
    _image(output / "b.png")
    catalog = catalog_for(output, tmp_path / "state")
    ids = _ids(catalog)
    catalog.delete(ids[0])
    time.sleep(0.01)
    catalog.delete(ids[1])
    [newest, oldest] = catalog.trash.entries()

    assert catalog.trash.purge_expired(now_ns=oldest.deleted_at_ns + TRASH_RETENTION_NS - 1) == 0
    assert catalog.trash.purge_expired(now_ns=oldest.deleted_at_ns + TRASH_RETENTION_NS) == 1
    assert [entry.entry_id for entry in catalog.trash.entries()] == [newest.entry_id]
    assert catalog.blob_store.head(oldest.key) is None
    assert catalog.blob_store.head(newest.key) is not None
