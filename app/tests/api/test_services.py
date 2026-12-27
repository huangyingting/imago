"""Unit tests for the transport-agnostic control-plane services and output policy."""

from __future__ import annotations

import pytest

from imago import image_output
from imago.runtime_status import RuntimeStatus
from imago.services import ControlPlane, StorageStatusService
from gallery_layout import catalog_for


def test_resolve_output_format_enforces_single_policy():
    assert image_output.DEFAULT_OUTPUT_FORMAT == "jpg"
    assert image_output.resolve_output_format(None) == "jpg"
    assert image_output.resolve_output_format("") == "jpg"
    assert image_output.resolve_output_format("JPEG") == "jpg"
    assert image_output.resolve_output_format("webp") == "webp"
    assert image_output.resolve_output_format("png") == "png"
    assert image_output.resolve_output_format("jpg", alpha_output=True) == "png"
    assert image_output.resolve_output_format(None, alpha_output=True) == "png"
    with pytest.raises(ValueError, match="format must be one of"):
        image_output.resolve_output_format("bmp")


def test_storage_status_service_caches_and_refreshes(tmp_path):
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    svc = StorageStatusService(catalog)
    first = svc.snapshot()
    second = svc.snapshot()
    assert first is second
    forced = svc.snapshot(force=True)
    assert isinstance(forced, list)
    assert forced is not first


def test_control_plane_composes_services_without_http_transport(tmp_path):
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    status = RuntimeStatus("source")
    plane = ControlPlane(catalog=catalog, status=status, backfill_thumbnails=False)
    try:
        plane.attach_observers()
        sub = plane.events.subscribe(None)
        try:
            plane.publish_status("idle", status.snapshot())
            events = sub.drain(timeout=1.0)
            assert events
            assert events[0].type == "status"
            assert "storage" in events[0].data
        finally:
            sub.close()
    finally:
        plane.close()
        catalog.close()
