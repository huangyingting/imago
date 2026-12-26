"""The gallery trash: delete moves images aside, restore and purge."""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from imago.favorites import FavoriteStore
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.image_trash import TRASH_DIRECTORY, TRASH_RETENTION_NS
from imago.runtime_status import RuntimeStatus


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


def test_delete_moves_the_image_into_its_roots_trash(tmp_path):
    output = tmp_path / "output"
    _image(output / "day" / "a.png")
    catalog = ImageCatalog(output, tmp_path / "state")
    [image_id] = _ids(catalog)

    catalog.delete(image_id, favorite=True)

    assert not (output / "day" / "a.png").exists()
    [entry] = catalog.trash.entries()
    assert entry.image_id == image_id
    assert entry.origin == "source"
    assert entry.relative_path == "day/a.png"
    assert entry.favorite is True
    assert entry.path.is_file()
    assert entry.path.is_relative_to(output / TRASH_DIRECTORY)
    # A full walk skips the trash, so the image stays out of the gallery.
    catalog.reconcile()
    assert _ids(catalog) == []


def test_http_api_lists_previews_restores_and_purges_trash(tmp_path):
    output = tmp_path / "output"
    state = tmp_path / "state"
    for name, color in (("a.png", "navy"), ("b.png", "red"), ("c.png", "green")):
        _image(output / name, color)
    catalog = ImageCatalog(output, state)
    favorites = FavoriteStore(state)
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source"), favorites=favorites) as server:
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
        code, _type, body = _request(base, f"/v1/trash/source-1-{'0' * 32}/thumbnail")
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "trash_entry_not_found"


def test_job_and_idle_images_return_to_their_own_roots(tmp_path):
    output, jobs, idle = tmp_path / "source", tmp_path / "jobs", tmp_path / "idle"
    _image(jobs / "job-1" / "a.png")
    _image(idle / "b.png")
    catalog = ImageCatalog(output, tmp_path / "state", job_output_dir=jobs, idle_output_dir=idle)
    ids = _ids(catalog)
    deleted, missing, failed = catalog.delete_many(ids)
    assert sorted(deleted) == sorted(ids) and missing == [] and failed == []
    entries = catalog.trash.entries()
    assert {entry.origin for entry in entries} == {"job", "idle"}
    assert (jobs / TRASH_DIRECTORY).is_dir() and (idle / TRASH_DIRECTORY).is_dir()

    restored, missing, conflicts = catalog.trash.restore(entry.entry_id for entry in entries)
    assert missing == [] and conflicts == []
    assert sorted(path for _entry, path in restored) == sorted([jobs / "job-1" / "a.png", idle / "b.png"])
    assert catalog.register_output_paths([str(path) for _entry, path in restored])
    assert sorted(_ids(catalog)) == sorted(ids)


def test_expired_entries_are_purged_by_name_alone(tmp_path):
    output = tmp_path / "output"
    _image(output / "a.png")
    _image(output / "b.png")
    catalog = ImageCatalog(output, tmp_path / "state")
    ids = _ids(catalog)
    catalog.delete(ids[0])
    time.sleep(0.01)
    catalog.delete(ids[1])
    [newest, oldest] = catalog.trash.entries()

    assert catalog.trash.purge_expired(now_ns=oldest.deleted_at_ns + TRASH_RETENTION_NS - 1) == 0
    assert catalog.trash.purge_expired(now_ns=oldest.deleted_at_ns + TRASH_RETENTION_NS) == 1
    assert [entry.entry_id for entry in catalog.trash.entries()] == [newest.entry_id]


def test_unrecognised_trash_content_is_ignored(tmp_path):
    output = tmp_path / "output"
    _image(output / "a.png")
    catalog = ImageCatalog(output, tmp_path / "state")
    [image_id] = _ids(catalog)
    catalog.delete(image_id)
    trash = output / TRASH_DIRECTORY
    (trash / "notes").mkdir()
    _image(trash / f"1-{'f' * 32}" / "renamed.png")  # its ID does not match its path
    (trash / f"2-{'e' * 32}").mkdir()  # an entry without a file

    assert [entry.image_id for entry in catalog.trash.entries()] == [image_id]
