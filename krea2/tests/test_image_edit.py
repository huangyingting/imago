from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from krea2pipe import bundles, planning, validation
from krea2pipe.backends import registry
from krea2pipe.backends.base import BackendDescriptor
from krea2pipe.identity_references import IdentityReferenceStore
from krea2pipe.jobs import InvalidJobRequest, SubmittedJobQueue
from krea2pipe.planning import CapabilityContract
from krea2pipe.workflow import WorkflowConfig


def png(mode="RGB", size=(12, 9), color=255):
    data = BytesIO()
    Image.new(mode, size, color).save(data, format="PNG")
    return data.getvalue()


def test_edit_upload_preserves_alpha_and_mask_geometry(tmp_path):
    store = IdentityReferenceStore(tmp_path)
    source = store.put_edit(png("RGBA", size=(2600, 9), color=(10, 20, 30, 128)), "image/png", "source")
    mask = store.put_edit(png("RGBA", size=(2600, 9), color=(255, 255, 255, 127)), "image/png", "mask")
    with Image.open(source.path) as image:
        assert image.mode == "RGBA" and image.size == (2600, 9)
        assert image.getchannel("A").getextrema() == (128, 128)
    with Image.open(mask.path) as image:
        assert image.mode == "L" and image.size == (2600, 9)
        assert image.getextrema() == (127, 127)


def test_krea_generic_identity_keeps_legacy_canvas_limit(tmp_path):
    store = IdentityReferenceStore(tmp_path)
    source = store.put_edit(png(), "image/png", "source")
    queue = SubmittedJobQueue(tmp_path / "jobs.sqlite3")
    cfg = WorkflowConfig(model_root=str(tmp_path), loras=[], width=2048, height=2048)
    with pytest.raises(InvalidJobRequest, match="identity edit base image"):
        queue.preview({"prompt": "edit", "edit": {"source": source.reference_id, "mode": "identity"}}, cfg, store.resolve)
    queue.close()


def test_generic_edit_is_declared_validated_durable_and_protected(tmp_path, monkeypatch):
    descriptor = BackendDescriptor("fake", "fake", "Fake", frozenset({"text_to_image", "edit"}),
                                   ("none",), 4, 8, samplers=("er_sde",), schedulers=("simple",), edit_modes=("instruction", "inpaint"), edit_mask=True,
                                   edit_preserve_unedited=True)
    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(registry, "_INSTANCES", {})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    monkeypatch.setattr(planning, "_CAPABILITY_TABLES", dict(planning._CAPABILITY_TABLES))
    monkeypatch.setattr(planning, "_RENDER_PLANNERS", dict(planning._RENDER_PLANNERS))
    registry.register_backend("fake", lambda: None, descriptor=descriptor)
    planning.register_capabilities("fake", [CapabilityContract("conditioning.text", 1, "conditioning", "text"),
        CapabilityContract("conditioning.edit", 1, "conditioning", "edit"),
        CapabilityContract("denoise.standard", 1, "denoise", "denoise"),
        CapabilityContract("guidance.none", 1, "guidance", "none")])
    monkeypatch.setattr(bundles, "backend_for_model", lambda *_: "fake")
    monkeypatch.setattr(validation, "backend_for_model", lambda *_: "fake")
    store = IdentityReferenceStore(tmp_path)
    source = store.put_edit(png(), "image/png", "source")
    mask = store.put_edit(png("L"), "image/png", "mask")
    queue = SubmittedJobQueue(tmp_path / "jobs.sqlite3")
    cfg = WorkflowConfig(model_root=str(tmp_path), dit_model_name="fake.safetensors", loras=[],
                         run_seedvr2=False, run_blend=False)
    request = {"prompt": "edit it", "edit": {"source": source.reference_id, "mask": mask.reference_id, "mode": "inpaint"}}
    preview = queue.preview(request, cfg, store.resolve)
    assert preview["plan"]["intent"]["task"] == "edit"
    assert preview["plan"]["render"]["conditioning"]["protocol"] == "edit"
    assert queue.counts()["queued"] == 0
    job = queue.submit(request, cfg, store.resolve)
    assert job.edit.source == source.reference_id
    assert queue.get(job.job_id).edit.mask == mask.reference_id
    assert queue.active_reference_ids() == {source.reference_id, mask.reference_id}
    assert queue.get(job.job_id).render_config(cfg).edit_mask_image == str(mask.path)
    with pytest.raises(InvalidJobRequest, match="does not support edit mode"):
        queue.preview({"prompt": "edit", "edit": {"source": source.reference_id, "mode": "other"}}, cfg, store.resolve)
    with pytest.raises(InvalidJobRequest, match="requires edit.mask"):
        queue.preview({"prompt": "edit", "edit": {"source": source.reference_id, "mode": "inpaint"}}, cfg, store.resolve)
    queue.close()
