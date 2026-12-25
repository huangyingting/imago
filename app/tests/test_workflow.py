import pytest
import torch
from PIL import Image

from imago.backends.krea2_pipeline import Krea2Pipeline
from imago import limits, workflow, workflow_config
from imago.backends.krea2_contract import EDIT_GROUNDING_PX
from imago.backends.krea2_contract import IDENTITY_EDIT_PROMPT_PREFIX


def _identity(**changes):
    return workflow_config.WorkflowConfig(**changes).with_references(
        "identity", (("subject", "reference.png", ""),),
    )


def _prefixed(cfg):
    return cfg.apply_edit_prompt_prefix(cfg.resolve_user_prompt())


def test_edit_prompt_prefix_is_applied_once_and_only_in_modes_that_take_it():
    original = "Three people walking through a rainy city."
    # The reference mode declares the prefix; the configuration may replace it.
    prefix = IDENTITY_EDIT_PROMPT_PREFIX
    assert workflow_config.WorkflowConfig().edit_prompt_prefix is None

    assert _prefixed(workflow_config.WorkflowConfig(prompt=original)) == original
    assert _prefixed(_identity(prompt=original)) == f"{prefix}. {original}"
    assert _prefixed(_identity(prompt=f"{prefix}. {original}")) == f"{prefix}. {original}"
    assert _prefixed(_identity(prompt=original, edit_prompt_prefix="")) == original
    assert _prefixed(_identity(prompt=original, edit_prompt_prefix="Keep her.")) == f"Keep her. {original}"
    # Style Reference does not declare a prompt prefix.
    style = workflow_config.WorkflowConfig(prompt=original).with_references(
        "style", (("style", "style.png", ""),),
    )
    assert _prefixed(style) == original


def test_effective_prompt_preserves_bucket_order_and_user_text():
    buckets = (
        workflow_config.LoraTriggerBucket("first.safetensors", ("alpha", "shared")),
        workflow_config.LoraTriggerBucket("second.safetensors", ("shared", "beta")),
    )

    assert workflow_config.assemble_effective_prompt(
        "  shared, user-authored alpha  ",
        buckets,
    ) == "alpha, shared, beta, shared, user-authored alpha"


def test_effective_prompt_limit_includes_trigger_separators():
    bucket = (
        workflow_config.LoraTriggerBucket("style.safetensors", ("a",)),
    )
    at_limit = "x" * (limits.MAX_PROMPT_LENGTH - len("a, "))

    assert len(workflow_config.assemble_effective_prompt(at_limit, bucket)) == (
        limits.MAX_PROMPT_LENGTH
    )
    with pytest.raises(ValueError, match="effective prompt must be at most"):
        workflow_config.assemble_effective_prompt(f"{at_limit}x", bucket)


def test_workflow_encodes_and_reports_the_effective_prompt(monkeypatch):
    encoded = []
    progress = []

    class Pipeline:
        dit = object()

        def encode_prompt(self, prompt):
            encoded.append(prompt)
            return torch.zeros(1)

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        @staticmethod
        def sample(*_args, **_kwargs):
            return torch.zeros(1, 16, 4, 4)

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan, **_kwargs: Pipeline(),
    )
    cfg = workflow_config.WorkflowConfig(
        prompt="  a shared phrase in the user prompt  ",
        width=32,
        height=32,
        loras=[
            ("first.safetensors", 0.5),
            ("second.safetensors", 0.7),
        ],
        lora_trigger_buckets=(
            workflow_config.LoraTriggerBucket(
                "first.safetensors",
                ("alpha", "shared"),
            ),
            workflow_config.LoraTriggerBucket(
                "second.safetensors",
                ("shared", "beta"),
            ),
        ),
        save=False,
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    )

    result = workflow.run_workflow(cfg, progress.append)

    effective = "alpha, shared, beta, a shared phrase in the user prompt"
    assert encoded == [effective]
    assert result.prompt == effective
    assert f"prompt: {effective}" in progress


def test_workflow_routes_style_references_through_the_ostris_protocol(
    monkeypatch,
):
    calls = []

    class Pipeline:
        dit = object()

        def encode_style_references(
            self,
            prompt,
            references,
            *,
            reference_keys,
        ):
            calls.append(
                ("encode", prompt, len(references), reference_keys)
            )
            return torch.zeros(1)

        def prepare_style_reference_sources(
            self,
            references,
            *,
            reference_keys,
        ):
            calls.append(
                ("prepare", len(references), reference_keys)
            )
            return [torch.zeros(1) for _reference in references]

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        def sample_style_reference(
            self,
            _cond,
            sources,
            _latent,
            seed,
            steps,
            sampler,
            scheduler,
            *,
            source_cache_key,
        ):
            calls.append(
                (
                    "sample",
                    len(sources),
                    seed,
                    steps,
                    sampler,
                    scheduler,
                    source_cache_key,
                )
            )
            return torch.zeros(1, 16, 4, 4)

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan, **_kwargs: Pipeline(),
    )
    cfg = workflow_config.WorkflowConfig(
        prompt="editorial color and texture",
        width=32,
        height=32,
        loras=[],
        seed=42,
        save=False,
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    ).with_references(
        "style", (("style", "first.png", "first-id"), ("style", "second.png", "second-id")),
    )
    loaded = (
        (
            "style", "first-id",
            workflow.LoadedInput(torch.zeros(1, 8, 8, 3), {"name": "first.png", "sha256": "hash-one"}),
        ),
        (
            "style", "second-id",
            workflow.LoadedInput(torch.zeros(1, 8, 8, 3), {"name": "second.png", "sha256": "hash-two"}),
        ),
    )

    output = workflow._run_workflow(cfg, inputs=loaded)

    assert calls == [
        (
            "encode",
            "editorial color and texture",
            2,
            ("hash-one", "hash-two"),
        ),
        ("prepare", 2, ("hash-one", "hash-two")),
        (
            "sample",
            2,
            42,
            8,
            "er_sde",
            "beta",
            ("hash-one", "hash-two"),
        ),
    ]
    assert output.plan.render.conditioning.protocol == "style-reference"
    assert output.reference_ids == {
        "style-1": {
            "id": "first-id",
            "name": "first.png",
            "sha256": "hash-one",
        },
        "style-2": {
            "id": "second-id",
            "name": "second.png",
            "sha256": "hash-two",
        },
    }


def test_style_reference_policy_keeps_only_catalogued_character_state(
    monkeypatch,
):
    character = "characters/portrait__v1.0.0.safetensors"
    style = "styles/grain__v1.0.0.safetensors"
    monkeypatch.setattr(
        workflow.loaders,
        "lora_catalog_entries",
        lambda _names, _root: {
            character: workflow.loaders.LoraCatalogEntry(
                "character",
                False,
            ),
            style: workflow.loaders.LoraCatalogEntry("style", False),
        },
    )
    cfg = workflow_config.WorkflowConfig(
        loras=[(character, 0.8), (style, 0.5)],
        lora_trigger_buckets=(
            workflow_config.LoraTriggerBucket(character, ("portrait",)),
            workflow_config.LoraTriggerBucket(style, ("grain",)),
        ),
    )

    result = cfg.with_references("style", (("style", "style.png", ""),))

    assert result.loras == [(character, 0.8)]
    assert result.lora_trigger_buckets == (
        workflow_config.LoraTriggerBucket(character, ("portrait",)),
    )


def test_style_reference_policy_keeps_explicitly_compatible_loras(
    monkeypatch,
):
    control = "human-controls/loraholic-hair__v1.0.0.safetensors"
    style = "styles/loraholic-candid__v0.1.0.safetensors"
    monkeypatch.setattr(
        workflow.loaders,
        "lora_catalog_entries",
        lambda _names, _root: {
            control: workflow.loaders.LoraCatalogEntry("control", True),
            style: workflow.loaders.LoraCatalogEntry("style", True),
        },
    )
    cfg = workflow_config.WorkflowConfig(
        loras=[(control, 1.5), (style, 3.0)],
        lora_trigger_buckets=(
            workflow_config.LoraTriggerBucket(control),
            workflow_config.LoraTriggerBucket(style),
        ),
    )

    result = cfg.with_references("style", (("style", "style.png", ""),))

    assert result.loras == [(control, 1.5), (style, 3.0)]
    assert result.lora_trigger_buckets == cfg.lora_trigger_buckets


def test_workflow_runs_cleanup_then_restoration_then_tonal_balance(monkeypatch):
    calls = []

    class Pipeline:
        dit = object()

        @staticmethod
        def encode_prompt(_prompt):
            return torch.zeros(1)

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        @staticmethod
        def sample(*_args, **_kwargs):
            return torch.zeros(1, 16, 4, 4)

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    def cleanup(image, strength):
        calls.append(("cleanup", strength))
        return image + 0.1

    def balance(image, *_args):
        calls.append(("tonal_balance", image.mean().item()))
        return image + 0.2

    def restore(image, mode, strength, **_kwargs):
        calls.append(("restoration", mode, strength, image.mean().item()))
        return image + 0.15

    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan, **_kwargs: Pipeline(),
    )
    monkeypatch.setattr(workflow.final_cleanup, "finish", cleanup)
    monkeypatch.setattr(workflow.restoration, "apply", restore)
    monkeypatch.setattr(workflow.tonal_balance, "finish", balance)
    cfg = workflow_config.WorkflowConfig(
        prompt="clean portrait",
        width=32,
        height=32,
        loras=[],
        save=False,
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        run_final_cleanup=True,
        final_cleanup_strength=0.4,
        restoration_mode="smart-sharpen",
        restoration_strength=0.75,
        run_tonal_balance=True,
        device="cpu",
        dtype=torch.float32,
    )

    result = workflow.run_workflow(cfg)

    assert calls == [
        ("cleanup", 0.4),
        ("restoration", "smart-sharpen", 0.75, pytest.approx(0.1)),
        ("tonal_balance", pytest.approx(0.25)),
    ]
    assert result.image.mean().item() == pytest.approx(0.45)
    assert "final_cleanup" in result.stages
    assert "restoration" in result.stages
    assert "tonal_balance" in result.stages


def test_prefetch_imports_transformers_before_starting_its_worker(monkeypatch):
    import imago.backends.base as base

    events = []
    monkeypatch.setattr(base, "import_model_libraries", lambda: events.append("import"))

    base.prefetch(lambda: events.append("worker"))()

    assert events == ["import", "worker"]


def test_prefetch_retains_and_reraises_worker_exception():
    error = RuntimeError("prefetch failed")
    calls = 0

    def fail():
        nonlocal calls
        calls += 1
        raise error

    from imago.backends.base import prefetch

    wait = prefetch(fail)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="prefetch failed") as raised:
            wait()
        assert raised.value is error

    assert calls == 1


def test_upscale_cache_keeps_blend_and_refiner_models(monkeypatch):
    loaded = []

    def fake_load(name, device, root):
        loaded.append((name, device, root))
        return object()

    monkeypatch.setattr(workflow.loaders, "load_upscale_model", fake_load)
    blend_model = workflow._cached_upscale_model("4x.pth", "cpu", "/models")
    refiner_model = workflow._cached_upscale_model("1x.pth", "cpu", "/models")

    assert workflow._cached_upscale_model("4x.pth", "cpu", "/models") is blend_model
    assert workflow._cached_upscale_model("1x.pth", "cpu", "/models") is refiner_model
    assert loaded == [
        ("4x.pth", "cpu", "/models"),
        ("1x.pth", "cpu", "/models"),
    ]


def test_workflow_does_not_sample_after_prefetch_failure(monkeypatch):
    class FailingPipeline:
        sample_called = False

        @property
        def dit(self):
            raise RuntimeError("LoRA load failed")

        def encode_prompt(self, _prompt):
            return torch.zeros(1)

        def sample(self, *_args, **_kwargs):
            self.sample_called = True
            raise AssertionError("sampling must not start")

    pipe = FailingPipeline()
    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan, **_kwargs: pipe,
    )
    cfg = workflow_config.WorkflowConfig(
        width=32,
        height=32,
        device="cpu",
        dtype=torch.float32,
        save=False,
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
    )

    with pytest.raises(RuntimeError, match="LoRA load failed"):
        workflow.run_workflow(cfg)

    assert pipe.sample_called is False


def test_workflow_routes_grounded_references_through_edit_sampler(
    tmp_path,
    monkeypatch,
):
    subject = tmp_path / "subject.png"
    scene = tmp_path / "scene.png"
    Image.new("RGB", (24, 16), (0, 0, 255)).save(subject)
    Image.new("RGB", (24, 16), (255, 0, 0)).save(scene)
    calls = []

    class EditPipeline:
        dit = object()

        def encode_grounded(
            self,
            prompt,
            references,
            grounding_px,
            system,
            **_kwargs,
        ):
            calls.append(
                (
                    "ground",
                    prompt,
                    tuple(
                        int(reference[0, 0, 0].argmax())
                        for reference in references
                    ),
                    grounding_px,
                    system,
                )
            )
            return torch.zeros(1, 2, 8)

        def prepare_edit_sources(
            self,
            references,
            width,
            height,
            **_kwargs,
        ):
            calls.append(("prepare", len(references), width, height))
            return [torch.zeros(1, 16, height // 8, width // 8)]

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        def sample_edit(self, *_args, **kwargs):
            calls.append(("sample", kwargs["subject_boost"]))
            return torch.zeros(1, 16, 4, 4)

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan, **_kwargs: EditPipeline(),
    )
    cfg = workflow_config.WorkflowConfig(
        prompt="Change her coat to red.",
        width=32,
        height=32,
        loras=[],
        save=False,
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    ).with_settings(edit_subject_boost=4.0).with_references(
        "identity", (("subject", str(subject), ""), ("scene", str(scene), "")),
    )

    result = workflow.run_workflow(cfg)

    assert result.image.shape == (1, 32, 32, 3)
    assert calls == [
        (
            "ground",
            f"{IDENTITY_EDIT_PROMPT_PREFIX}. Change her coat to red.",
            (0, 2),
            EDIT_GROUNDING_PX,
            "",
        ),
        ("prepare", 2, 32, 32),
        ("sample", 4.0),
    ]


def test_workflow_metadata_uses_exact_loaded_edit_input_bytes(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "source.png"
    scene = tmp_path / "scene.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (24, 16), (20, 40, 60)).save(source)
    Image.new("RGB", (24, 16), (60, 40, 20)).save(scene)
    Image.new("L", (24, 16), 255).save(mask)
    expected_source = workflow.metadata.input_id(str(source))
    expected_scene = workflow.metadata.input_id(str(scene))
    expected_mask = workflow.metadata.input_id(str(mask))
    saved_manifest = None

    class EditPipeline:
        dit = object()

        def encode_grounded(self, *_args, **_kwargs):
            source.unlink()
            return torch.zeros(1, 2, 8)

        @staticmethod
        def prepare_edit_sources(
            _references,
            _width,
            _height,
            **_kwargs,
        ):
            return [torch.zeros(1, 16, 4, 4)]

        @staticmethod
        def prepare_edit_mask(
            loaded_mask,
            _reference,
            _width,
            _height,
        ):
            mask.unlink()
            return loaded_mask

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        @staticmethod
        def sample_edit(*_args, **_kwargs):
            return torch.zeros(1, 16, 4, 4)

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    def save_image_batch(*_args, generation_manifest, **_kwargs):
        nonlocal saved_manifest
        saved_manifest = generation_manifest
        return ["output.png"]

    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan, **_kwargs: EditPipeline(),
    )
    monkeypatch.setattr(
        workflow.image_output,
        "save_image_batch",
        save_image_batch,
    )
    cfg = workflow_config.WorkflowConfig(
        prompt="Change her coat to red.",
        width=32,
        height=32,
        loras=[],
        save=True,
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    ).with_references("identity", (
        ("subject", str(source), ""), ("scene", str(scene), ""), ("subject_mask", str(mask), ""),
    ))

    workflow.run_workflow(cfg)

    assert saved_manifest["base"]["references"]["mode"] == "identity"
    assert saved_manifest["base"]["references"]["images"] == {
        "scene": expected_scene,
        "subject": expected_source,
        "subject_mask": expected_mask,
    }
