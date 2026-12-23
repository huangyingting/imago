from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from imago import bundles, job_requests, validation, workflow_config
from imago.backends import registry
from imago.backends.base import BackendDescriptor
from imago.identity_references import IdentityReferenceStore
from imago.jobs import SubmittedJobQueue
from imago.job_requests import InvalidJobRequest
from imago.backends.base import CapabilityContract, ImageRole, ReferenceMode
from imago.workflow_config import WorkflowConfig
from model_fixtures import TEST_RENDER_COMPILER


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


def test_krea_identity_keeps_its_canvas_limit(tmp_path):
    store = IdentityReferenceStore(tmp_path)
    source = store.put_edit(png(), "image/png", "source")
    queue = SubmittedJobQueue(tmp_path / "jobs.sqlite3")
    cfg = WorkflowConfig(model_root=str(tmp_path), loras=[], width=2048, height=2048)
    request = {"prompt": "edit", "references": {"mode": "identity", "images": {"subject": [source.reference_id]}}}
    with pytest.raises(InvalidJobRequest, match="Identity Edit canvas must not exceed 2,000,000 pixels"):
        queue.preview(request, cfg, store.resolve)
    queue.close()


def test_a_new_models_declared_mode_is_validated_durable_and_protected(tmp_path, monkeypatch):
    """A model declaring an inpaint mode with a mask role needs no shared code."""
    inpaint = ReferenceMode(
        "inpaint", "edit", "Inpaint",
        (ImageRole("source", min=1), ImageRole("mask", min=1, mask=True)),
        source_canvas=True,
    )
    descriptor = BackendDescriptor("fake", "fake", "Fake", frozenset({"text_to_image", "edit"}),
                                   ("none",), 4, 8, samplers=("er_sde",), schedulers=("simple",),
                                   reference_modes=(inpaint,), render_compiler=TEST_RENDER_COMPILER,
                                   capabilities=(CapabilityContract("conditioning.text", 1, "conditioning", "text"),
                                                 CapabilityContract("conditioning.edit", 1, "conditioning", "edit"),
                                                 CapabilityContract("denoise.standard", 1, "denoise", "denoise"),
                                                 CapabilityContract("guidance.none", 1, "guidance", "none")))
    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(registry, "_INSTANCES", {})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    monkeypatch.setattr(registry, "_BUILTINS_LOADED", False)
    registry.register_backend("fake", lambda: SimpleNamespace(descriptor=descriptor), descriptor=descriptor)
    monkeypatch.setattr(bundles, "backend_for_model", lambda *_: "fake")
    monkeypatch.setattr(validation, "backend_for_model", lambda *_: "fake")
    monkeypatch.setattr(job_requests, "backend_for_model", lambda *_: "fake")
    monkeypatch.setattr(workflow_config, "backend_for_model", lambda *_: "fake")
    store = IdentityReferenceStore(tmp_path)
    source = store.put_edit(png(), "image/png", "source")
    mask = store.put_edit(png("L"), "image/png", "mask")
    queue = SubmittedJobQueue(tmp_path / "jobs.sqlite3")
    cfg = WorkflowConfig(model_root=str(tmp_path), dit_model_name="fake.safetensors", loras=[],
                         run_seedvr2=False, run_blend=False)
    images = {"source": [source.reference_id], "mask": [mask.reference_id]}
    request = {"prompt": "edit it", "references": {"mode": "inpaint", "images": images}}
    preview = queue.preview(request, cfg, store.resolve)
    assert preview["plan"]["intent"]["task"] == "edit"
    assert preview["plan"]["render"]["conditioning"]["protocol"] == "edit"
    assert preview["plan"]["render"]["conditioning"]["reference_roles"] == ["source", "mask"]
    assert queue.counts()["queued"] == 0
    job = queue.submit(request, cfg, store.resolve)
    assert queue.get(job.job_id).references.as_json()["images"] == images
    assert queue.active_reference_ids() == {source.reference_id, mask.reference_id}
    assert queue.get(job.job_id).render_config(cfg).reference_paths("mask") == (str(mask.path),)
    with pytest.raises(InvalidJobRequest, match="does not offer the 'other' reference mode"):
        queue.preview({"prompt": "edit", "references": {"mode": "other", "images": images}}, cfg, store.resolve)
    with pytest.raises(InvalidJobRequest, match="exactly 1 'mask'"):
        queue.preview({"prompt": "edit", "references": {"mode": "inpaint", "images": {"source": [source.reference_id]}}},
                      cfg, store.resolve)
    queue.close()
