import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from imago import loaders
from imago.backends.krea2 import loading as krea2_loading


class _RestorationDescriptor:
    scale = 1
    input_channels = 3
    output_channels = 3

    def __init__(self):
        self.model = torch.nn.Identity()
        self.device = None

    def eval(self):
        return self

    def to(self, device):
        self.device = device
        return self


def _install_fake_spandrel(monkeypatch, descriptor):
    module = types.ModuleType("spandrel")
    module.ImageModelDescriptor = _RestorationDescriptor

    class ModelLoader:
        def load_from_state_dict(self, state):
            assert state == {"weight": 1}
            return descriptor

    module.ModelLoader = ModelLoader
    monkeypatch.setitem(sys.modules, "spandrel", module)


def test_provisioned_girlslike_catalog_matches_all_pinned_weights():
    import yaml

    root = Path(__file__).resolve().parents[3] / "infra"
    catalog = root / "lora-catalog" / "krea2" / "characters"
    collection = json.loads((catalog / ".imago-collection.json").read_text())
    metadata = json.loads((catalog / ".imago-metadata.json").read_text())
    models = yaml.safe_load((root / "models.yml").read_text())["lora_assets"]
    items = {i["id"]: i for i in collection["items"] if i.get("category") == "GirlsLike"}
    hints = {i["id"]: i for i in metadata["items"]}
    pinned = {i["destination"]: i for i in models if i.get("destination", "").startswith("loras/krea2/characters/girlslike-")}
    assert len(items) == len(pinned) == 106
    assert set(items) <= set(hints)
    assert {"jang-wonyoung", "shin-yu-na", "shuhua", "yu-ji-min", "ayxuan", "zxt"} <= set(items)
    for identifier, item in items.items():
        hint = hints[identifier]
        model = pinned[f"loras/krea2/characters/{item['path']}"]
        assert model["sha256"] == hint["source"]["sha256"]
        assert 50_000_000 < model["size_bytes"] < 100_000_000
        assert model["url"].endswith(hint["source"]["original_filename"])
        assert hint["trigger_policy"] == "required_one"
        assert len(hint["trigger_words"]) == 1
    assert hints["jang-wonyoung"]["trigger_words"] == ["JangWonyoung"]
    assert hints["shin-yu-na"]["trigger_words"] == ["ShinYuNa"]
    assert hints["shuhua"]["trigger_words"] == ["Shuhua"]
    assert hints["yu-ji-min"]["trigger_words"] == ["YuJiMin"]
    assert hints["ayxuan"]["trigger_words"] == ["安以轩"]


def test_model_names_resolve_under_configured_root():
    assert loaders.resolve_model("vae", "image.safetensors", "/srv/models") == (
        "/srv/models/vae/image.safetensors"
    )


def test_absolute_model_paths_are_preserved(tmp_path):
    model = tmp_path / "model.safetensors"
    assert loaders.resolve_model("vae", str(model), "/srv/models") == str(model)


def test_relative_model_paths_do_not_depend_on_working_directory(tmp_path, monkeypatch):
    local = tmp_path / "model.safetensors"
    local.touch()
    monkeypatch.chdir(tmp_path)
    assert loaders.resolve_model("vae", local.name, "/srv/models") == (
        "/srv/models/vae/model.safetensors"
    )


def test_model_root_expands_home(monkeypatch):
    monkeypatch.setenv("HOME", "/home/tester")
    assert Path(loaders.resolve_model("loras", "style.safetensors", "~/models")) == (
        Path("/home/tester/models/loras/style.safetensors")
    )


def test_model_root_must_be_absolute():
    with pytest.raises(ValueError, match="must be an absolute path"):
        loaders.resolve_model("vae", "image.safetensors", "relative/models")


def test_load_state_dict_accepts_weights_only_pth(tmp_path):
    path = tmp_path / "vae.pth"
    expected = {"decoder.weight": torch.arange(4).reshape(2, 2)}
    torch.save(expected, path)

    loaded = loaders.load_state_dict(str(path))

    assert loaded.keys() == expected.keys()
    assert torch.equal(loaded["decoder.weight"], expected["decoder.weight"])


def test_load_restoration_model_requires_same_resolution_rgb_descriptor(
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / "restoration_models"
    directory.mkdir()
    torch.save({"weight": 1}, directory / "restorer.pth")
    descriptor = _RestorationDescriptor()
    _install_fake_spandrel(monkeypatch, descriptor)

    loaded = loaders.load_restoration_model(
        "restorer.pth",
        device="cpu",
        model_root=str(tmp_path),
    )

    assert loaded is descriptor
    assert loaded.device == "cpu"


def test_load_restoration_model_rejects_upscalers(tmp_path, monkeypatch):
    directory = tmp_path / "restoration_models"
    directory.mkdir()
    torch.save({"weight": 1}, directory / "restorer.pth")
    descriptor = _RestorationDescriptor()
    descriptor.scale = 2
    _install_fake_spandrel(monkeypatch, descriptor)

    with pytest.raises(RuntimeError, match="preserve resolution"):
        loaders.load_restoration_model(
            "restorer.pth",
            device="cpu",
            model_root=str(tmp_path),
        )


def test_upscale_model_scale_reads_descriptor_and_caches(tmp_path, monkeypatch):
    directory = tmp_path / "upscale_models"
    directory.mkdir()
    path = directory / "model.pth"
    torch.save({"weight": 1}, path)
    descriptor = _RestorationDescriptor()
    descriptor.scale = 4
    _install_fake_spandrel(monkeypatch, descriptor)
    assert loaders.upscale_model_scale("model.pth", str(tmp_path)) == 4
    assert loaders.upscale_model_scale("model.pth", str(tmp_path)) == 4
    assert loaders.upscale_model_scale_hint("1xSkinContrast.pth") == 1
    assert loaders.upscale_model_scale_hint("001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth") == 4


@pytest.mark.parametrize("architecture", ["SPAN", "DAT", "ATD", "SwinIR", "PLKSR"])
def test_upscale_model_preserves_span_weight_layout_before_compile(tmp_path, monkeypatch, architecture):
    directory = tmp_path / "upscale_models"
    directory.mkdir()
    torch.save({"weight": 1}, directory / "model.pth")
    descriptor = _RestorationDescriptor()
    descriptor.architecture = types.SimpleNamespace(id=architecture)
    descriptor.model = torch.nn.Conv2d(3, 48, 3)
    descriptor.model.weight.data = descriptor.model.weight.data.contiguous(memory_format=torch.channels_last)
    _install_fake_spandrel(monkeypatch, descriptor)
    monkeypatch.setattr(loaders.accel, "tune_backends", lambda: None)
    converted = []
    def channels_last(model):
        converted.append(model)
        return model
    monkeypatch.setattr(loaders.accel, "channels_last", channels_last)
    compiled = []
    def compile_module(model):
        compiled.append(model)
        return model
    monkeypatch.setattr(loaders.accel, "compile_module", compile_module)
    loaded = loaders.load_upscale_model("model.pth", device="cuda", model_root=str(tmp_path))
    assert loaded is descriptor
    if architecture in {"SPAN", "DAT", "ATD", "SwinIR"}:
        assert not converted
        assert not compiled
    else:
        assert converted == [descriptor.model]
        assert compiled == [descriptor.model]
        assert descriptor.model.weight.is_contiguous(memory_format=torch.channels_last)


def test_upscale_descriptor_loads_safetensors(tmp_path, monkeypatch):
    directory = tmp_path / "upscale_models"
    directory.mkdir()
    save_file({"weight": torch.zeros(1)}, str(directory / "model.safetensors"))
    descriptor = _RestorationDescriptor()
    descriptor.scale = 2
    seen = []

    class FakeModelLoader:
        def load_from_state_dict(self, state):
            seen.append(state)
            return descriptor

    fake = types.ModuleType("spandrel")
    fake.ImageModelDescriptor = _RestorationDescriptor
    fake.ModelLoader = FakeModelLoader
    monkeypatch.setitem(sys.modules, "spandrel", fake)
    assert loaders.upscale_model_scale("model.safetensors", str(tmp_path)) == 2
    assert len(seen) == 1 and "weight" in seen[0]


def test_load_upscale_model_uses_fp16_when_supported_by_compiled_cnn(tmp_path, monkeypatch):
    directory = tmp_path / "upscale_models"
    directory.mkdir()
    torch.save({"weight": 1}, directory / "cnn.pth")
    descriptor = _RestorationDescriptor()
    descriptor.architecture = types.SimpleNamespace(id="PLKSR")
    descriptor.model = torch.nn.Conv2d(3, 3, 3)
    descriptor.supports_half = True
    halved = []

    def half():
        halved.append(True)
        descriptor.model = descriptor.model.half()
        return descriptor

    descriptor.half = half
    _install_fake_spandrel(monkeypatch, descriptor)
    monkeypatch.setattr(loaders.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(loaders.accel, "channels_last", lambda model: model)
    monkeypatch.setattr(loaders.accel, "compile_module", lambda model: model)
    loaded = loaders.load_upscale_model("cnn.pth", device="cuda", model_root=str(tmp_path))
    assert loaded is descriptor
    assert halved == [True]
    assert next(descriptor.model.parameters()).dtype == torch.float16


def test_available_models_recursively_returns_relative_posix_ids(tmp_path):
    directory = tmp_path / "loras"
    nested = directory / "girlslike"
    hidden = directory / ".hidden"
    nested.mkdir(parents=True)
    hidden.mkdir()
    (directory / "top.safetensors").write_bytes(b"")
    (nested / "character.safetensors").write_bytes(b"")
    (nested / "notes.txt").write_bytes(b"")
    (hidden / "secret.safetensors").write_bytes(b"")

    assert loaders.available_models("loras", str(tmp_path)) == [
        "top.safetensors"
    ]
    assert loaders.available_models(
        "loras",
        str(tmp_path),
        recursive=True,
    ) == [
        "girlslike/character.safetensors",
        "top.safetensors",
    ]


def test_available_lora_collections_loads_semantic_items(tmp_path):
    collection = tmp_path / "loras" / "krea2" / "characters"
    collection.mkdir(parents=True)
    filename = "girlslike-iu__v1.0.0.safetensors"
    (collection / filename).touch()
    (collection / loaders.LORA_COLLECTION_MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "girlslike",
                "label": "Characters",
                "category": "Characters",
                "kind": "character",
                "selection": "single",
                "description": "Named character adapters.",
                "items": [
                    {
                        "id": "iu",
                        "label": "IU",
                        "native_label": "아이유",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "IU character adapter.",
                        "category": "Named characters",
                        "default_strength": 1,
                        "min_strength": -4,
                        "max_strength": 6,
                        "step": 0.05,
                        "compatibility": {
                            "base_models": ["krea2"],
                            "style_reference": True,
                        },
                    }
                ],
            }
        )
    )
    (collection / loaders.LORA_COLLECTION_METADATA).write_text(
        json.dumps(
            {
                "schema": 1,
                "collection": "girlslike",
                "guidance": "Use the character name in the prompt.",
                "translations": {
                    "zh-CN": {
                        "label": "角色",
                        "category": "角色",
                        "description": "具名角色适配器。",
                        "guidance": "系统会自动加入角色触发词。",
                    }
                },
                "items": [
                    {
                        "id": "iu",
                        "trigger_policy": "required_one",
                        "trigger_words": ["Leejieun"],
                        "translations": {
                            "zh-CN": {
                                "label": "李知恩",
                                "description": "GirlsLike 角色适配器：李知恩。",
                                "category": "GirlsLike 角色",
                            }
                        },
                        "source": {
                            "url": "https://example.test/model",
                            "sha256": "a" * 64,
                            "original_filename": "girlslike_iu.safetensors",
                        },
                    }
                ],
            }
        )
    )

    assert loaders.available_lora_collections(str(tmp_path)) == [
        {
            "schema": 1,
            "id": "girlslike",
            "family": "krea2",
            "label": "Characters",
            "category": "Characters",
            "kind": "character",
            "selection": "single",
            "description": "Named character adapters.",
            "translations": {
                "zh-CN": {
                    "label": "角色",
                    "category": "角色",
                    "description": "具名角色适配器。",
                    "guidance": "系统会自动加入角色触发词。",
                }
            },
            "items": [
                {
                    "id": "iu",
                    "label": "IU",
                    "native_label": "아이유",
                    "path": (
                        "krea2/characters/girlslike-iu__v1.0.0.safetensors"
                    ),
                    "version": "1.0.0",
                    "description": "IU character adapter.",
                    "category": "Named characters",
                    "default_strength": 1.0,
                    "min_strength": -4.0,
                    "max_strength": 6.0,
                    "recommended_min_strength": -4.0,
                    "recommended_max_strength": 6.0,
                    "step": 0.05,
                    "default_visible": True,
                    "trigger_policy": "required_one",
                    "trigger_words": ["Leejieun"],
                    "guidance": "Use the character name in the prompt.",
                    "translations": {
                        "zh-CN": {
                            "label": "李知恩",
                            "description": "GirlsLike 角色适配器：李知恩。",
                            "category": "GirlsLike 角色",
                        }
                    },
                    "source": {
                        "url": "https://example.test/model",
                        "sha256": "a" * 64,
                        "original_filename": "girlslike_iu.safetensors",
                    },
                    "sensitive": False,
                    "compatibility": {
                        "base_models": ["krea2"],
                        "style_reference": True,
                    },
                }
            ],
        }
    ]
    name = f"krea2/characters/{filename}"
    assert loaders.lora_catalog_entries([name], str(tmp_path)) == {
        name: loaders.LoraCatalogEntry(
            kind="character",
            style_reference_compatible=True,
        )
    }
    manifest = collection / loaders.LORA_COLLECTION_MANIFEST
    manifest_data = json.loads(manifest.read_text())
    manifest_data["compatibility"] = {"style_reference": True}
    del manifest_data["items"][0]["compatibility"]["style_reference"]
    manifest.write_text(json.dumps(manifest_data))
    assert loaders.lora_catalog_entries([name], str(tmp_path)) == {
        name: loaders.LoraCatalogEntry(
            kind="character",
            style_reference_compatible=False,
        )
    }


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"default_visible": "yes"},
            "default_visible must be a boolean",
        ),
        (
            {
                "recommended_min_strength": -5,
                "recommended_max_strength": 2,
            },
            "invalid recommended strength range",
        ),
    ],
)
def test_available_lora_collections_rejects_invalid_control_presentation(
    tmp_path,
    caplog,
    updates,
    message,
):
    collection = tmp_path / "loras" / "krea2" / "controls"
    collection.mkdir(parents=True)
    filename = "publisher-control__v1.0.0.safetensors"
    (collection / filename).touch()
    item = {
        "id": "control",
        "label": "Control",
        "path": filename,
        "version": "1.0.0",
        "description": "A control.",
        "default_strength": 0,
        "min_strength": -4,
        "max_strength": 4,
        "low_label": "Less",
        "high_label": "More",
        **updates,
    }
    (collection / loaders.LORA_COLLECTION_MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "controls",
                "label": "Controls",
                "kind": "control",
                "selection": "sliders",
                "description": "Controls.",
                "items": [item],
            }
        )
    )

    assert loaders.available_lora_collections(str(tmp_path)) == []
    assert message in caplog.text


def test_available_lora_collections_rejects_incomplete_metadata(
    tmp_path,
    caplog,
):
    collection = tmp_path / "loras" / "krea2" / "styles"
    collection.mkdir(parents=True)
    filename = "publisher-style__v1.0.0.safetensors"
    (collection / filename).touch()
    (collection / loaders.LORA_COLLECTION_MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "styles",
                "label": "Styles",
                "kind": "style",
                "selection": "multiple",
                "description": "Styles.",
                "items": [
                    {
                        "id": "style",
                        "label": "Style",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "Style.",
                        "default_strength": 1,
                    }
                ],
            }
        )
    )
    (collection / loaders.LORA_COLLECTION_METADATA).write_text(
        json.dumps(
            {
                "schema": 1,
                "collection": "styles",
                "items": [],
            }
        )
    )

    assert loaders.available_lora_collections(str(tmp_path)) == []
    assert "metadata is missing manifest items" in caplog.text


def test_available_lora_collections_rejects_trigger_policy_without_words(
    tmp_path,
    caplog,
):
    collection = tmp_path / "loras" / "krea2" / "styles"
    collection.mkdir(parents=True)
    filename = "publisher-style__v1.0.0.safetensors"
    (collection / filename).touch()
    (collection / loaders.LORA_COLLECTION_MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "styles",
                "label": "Styles",
                "kind": "style",
                "selection": "multiple",
                "description": "Styles.",
                "items": [
                    {
                        "id": "style",
                        "label": "Style",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "Style.",
                        "default_strength": 1,
                    }
                ],
            }
        )
    )
    (collection / loaders.LORA_COLLECTION_METADATA).write_text(
        json.dumps(
            {
                "schema": 1,
                "collection": "styles",
                "items": [
                    {
                        "id": "style",
                        "trigger_policy": "required_one",
                        "trigger_words": [],
                    }
                ],
            }
        )
    )

    assert loaders.available_lora_collections(str(tmp_path)) == []
    assert "trigger_policy requires trigger_words" in caplog.text


def test_available_lora_collections_rejects_invalid_slider_manifest(
    tmp_path,
    caplog,
):
    collection = tmp_path / "loras" / "krea2" / "controls"
    collection.mkdir(parents=True)
    filename = "loraholic-detail__v1.0.0.safetensors"
    (collection / filename).touch()
    (collection / loaders.LORA_COLLECTION_MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "controls",
                "label": "Controls",
                "kind": "control",
                "selection": "sliders",
                "description": "Character controls.",
                "items": [
                    {
                        "id": "detail",
                        "label": "Detail",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "Detail control.",
                        "default_strength": 0,
                    }
                ],
            }
        )
    )

    assert loaders.available_lora_collections(str(tmp_path)) == []
    assert "control sliders require low_label and high_label" in caplog.text


def test_available_lora_collections_ignores_nested_manifests(tmp_path):
    collection = tmp_path / "loras" / "krea2" / "characters" / "vendor"
    collection.mkdir(parents=True)
    filename = "vendor-character__v1.0.0.safetensors"
    (collection / filename).touch()
    (collection / loaders.LORA_COLLECTION_MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "nested",
                "label": "Nested",
                "kind": "character",
                "selection": "single",
                "description": "Nested collection.",
                "items": [
                    {
                        "id": "character",
                        "label": "Character",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "Nested character.",
                        "default_strength": 1,
                    }
                ],
            }
        )
    )

    assert loaders.available_lora_collections(str(tmp_path)) == []


def test_load_state_dict_strips_matching_prefix(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.touch()
    expected = torch.ones(1)
    monkeypatch.setattr(
        loaders,
        "load_file",
        lambda *_args, **_kwargs: {
            "model.diffusion_model.first.weight": expected,
            "metadata": torch.zeros(1),
        },
    )

    state = loaders.load_state_dict(
        str(checkpoint),
        prefix="model.diffusion_model.",
    )

    assert state == {"first.weight": expected}


def test_load_state_dict_preserves_unprefixed_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.touch()
    expected = torch.ones(1)
    monkeypatch.setattr(
        loaders,
        "load_file",
        lambda *_args, **_kwargs: {"first.weight": expected},
    )

    state = loaders.load_state_dict(
        str(checkpoint),
        prefix="model.diffusion_model.",
    )

    assert state == {"first.weight": expected}


def test_weight_only_fp8_auto_converts_when_native_is_unavailable(monkeypatch):
    import imago.quantization.marlin as marlin
    import imago.quantization.native_fp8 as native_fp8

    monkeypatch.setattr(
        native_fp8,
        "device_supports_native_fp8",
        lambda _device, _dtype=None: False,
    )
    monkeypatch.setattr(
        marlin,
        "device_supports_marlin",
        lambda _device, _dtype=None: True,
    )
    assert loaders.resolve_fp8_backend("auto", "cuda", torch.bfloat16) == "convert"
    assert loaders.resolve_fp8_backend("auto", "cuda", torch.bfloat16) == "convert"

    monkeypatch.setattr(
        marlin,
        "device_supports_marlin",
        lambda _device, _dtype=None: False,
    )
    assert loaders.resolve_fp8_backend("auto", "cuda", torch.bfloat16) == "convert"
    with pytest.raises(RuntimeError, match="Marlin FP8 is not supported"):
        loaders.resolve_fp8_backend("marlin", "cuda", torch.bfloat16)


def test_weight_only_fp8_auto_prefers_native(monkeypatch):
    import imago.quantization.native_fp8 as native_fp8

    monkeypatch.setattr(
        native_fp8,
        "device_supports_native_fp8",
        lambda _device, _dtype=None: True,
    )

    assert loaders.resolve_fp8_backend("auto", "cuda", torch.bfloat16) == "native"
    assert loaders.resolve_fp8_backend("native", "cuda", torch.bfloat16) == "native"


def test_native_fp8_requires_supported_device(monkeypatch):
    import imago.quantization.native_fp8 as native_fp8

    monkeypatch.setattr(
        native_fp8,
        "device_supports_native_fp8",
        lambda _device, _dtype=None: False,
    )

    with pytest.raises(RuntimeError, match="native FP8 is not supported"):
        loaders.resolve_fp8_backend("native", "cuda", torch.bfloat16)


def test_native_fp8_ada_requires_bfloat16(monkeypatch):
    import imago.quantization.native_fp8 as native_fp8

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _device: (8, 9),
    )

    assert native_fp8.device_supports_native_fp8("cuda", torch.bfloat16)
    assert not native_fp8.device_supports_native_fp8("cuda", torch.float16)


def test_marlin_support_requires_loadable_binary_kernels(monkeypatch):
    import imago.quantization.marlin as marlin

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _device: (9, 0)
    )
    monkeypatch.setattr(marlin, "marlin_kernels_available", lambda: False)

    assert not marlin.device_supports_marlin("cuda", torch.bfloat16)


def test_converted_state_size_uses_compute_dtype_for_float_tensors():
    from imago.quantization import converted_state_nbytes

    state = {
        "fp8": torch.empty(10, dtype=torch.float8_e4m3fn),
        "bf16": torch.empty(5, dtype=torch.bfloat16),
        "integer": torch.empty(3, dtype=torch.int32),
    }

    assert converted_state_nbytes(state, torch.bfloat16) == 10 * 2 + 5 * 2 + 3 * 4


def test_auto_conversion_reservations_prevent_concurrent_overcommit():
    from imago.quantization import try_reserve_conversion

    first = try_reserve_conversion(
        "cuda:0",
        16 * 1024**3,
        available_bytes=40 * 1024**3,
    )
    assert first is not None
    try:
        second = try_reserve_conversion(
            "cuda:0",
            16 * 1024**3,
            available_bytes=40 * 1024**3,
        )
        assert second is None
    finally:
        first.release()

    second = try_reserve_conversion(
        "cuda:0",
        16 * 1024**3,
        available_bytes=40 * 1024**3,
    )
    assert second is not None
    second.release()


def test_quantized_checkpoint_projects_model_prefix():
    from imago.quantization import parse_quantized_checkpoint

    state = {
        "model.language_model.layer.weight": torch.ones(
            4, 4, dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layer.weight_scale": torch.tensor(0.125),
        "model.visual.layer.weight": torch.ones(4, 4),
    }

    checkpoint = parse_quantized_checkpoint(state, label="Qwen")
    text = checkpoint.select_prefix(
        "model.language_model.",
        {"layer.weight"},
        label="Qwen",
    )

    assert text.kind == "fp8"
    assert set(text.state) == {"layer.weight"}
    assert text.fp8_scales == {"layer.weight": torch.tensor(0.125)}
    assert text.converted_nbytes(torch.bfloat16) == 4 * 4 * 2


def test_quantized_checkpoint_projection_reclassifies_compute_state():
    from imago.quantization import parse_quantized_checkpoint

    state = {
        "model.language_model.norm.weight": torch.ones(4),
        "model.visual.layer.weight": torch.ones(
            4, 4, dtype=torch.float8_e4m3fn
        ),
        "model.visual.layer.weight_scale": torch.tensor(0.125),
    }

    checkpoint = parse_quantized_checkpoint(state, label="Qwen")
    text = checkpoint.select_prefix(
        "model.language_model.",
        {"norm.weight"},
        label="Qwen",
    )

    assert checkpoint.kind == "fp8"
    assert text.kind == "compute"
    assert not text.scaled_fp8


def test_quantized_checkpoint_projects_component_from_mixed_container():
    from imago.quantization import parse_quantized_checkpoint

    marker = torch.tensor(
        list(json.dumps({
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": 4,
        }).encode()),
        dtype=torch.uint8,
    )
    state = {
        "model.language_model.layer.weight": torch.ones(
            4, 4, dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layer.weight_scale": torch.tensor(0.125),
        "model.visual.layer.weight": torch.ones(4, 4, dtype=torch.int8),
        "model.visual.layer.weight_scale": torch.ones(4, 1),
        "model.visual.layer.comfy_quant": marker,
    }

    checkpoint = parse_quantized_checkpoint(
        state,
        label="Qwen",
        allow_mixed=True,
    )
    text = checkpoint.select_prefix(
        "model.language_model.",
        {"layer.weight"},
        label="Qwen",
    )

    assert checkpoint.kind == "mixed"
    assert text.kind == "fp8"
    assert text.scaled_fp8
    with pytest.raises(RuntimeError, match="select one model component"):
        checkpoint.converted_nbytes(torch.bfloat16)


def test_int8_dit_auto_conversion_reserves_expanded_state(
    tmp_path,
    monkeypatch,
):
    import imago.quantization.int8 as int8
    import imago.quantization as quantization

    checkpoint_path = tmp_path / "dit.safetensors"
    checkpoint_path.touch()
    marker = torch.tensor(
        list(json.dumps({
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": 4,
        }).encode()),
        dtype=torch.uint8,
    )
    state = {
        "layer.weight": torch.ones(4, 4, dtype=torch.int8),
        "layer.weight_scale": torch.ones(4, 1),
        "layer.comfy_quant": marker,
    }
    released = []
    reservations = []

    class Reservation:
        def release(self):
            released.append(True)

    model = object()
    monkeypatch.setattr(krea2_loading, "load_state_dict", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(
        krea2_loading.Krea2Config,
        "from_state_dict",
        staticmethod(lambda _state: object()),
    )
    monkeypatch.setattr(krea2_loading, "SingleStreamDiT", lambda _config: model)
    monkeypatch.setattr(loaders, "_load_into", lambda loaded, *_args, **_kwargs: loaded)
    monkeypatch.setattr(
        int8,
        "resolve_int8_backend",
        lambda *_args: "convert",
    )
    monkeypatch.setattr(
        int8,
        "dequantize_int8_convrot",
        lambda weight, _spec, dtype, _device: weight.to(dtype),
    )
    monkeypatch.setattr(
        quantization,
        "try_reserve_conversion",
        lambda device, size: reservations.append((device, size)) or Reservation(),
    )

    assert krea2_loading.load_dit(
        str(checkpoint_path),
        device="cuda",
        dtype=torch.bfloat16,
        int8_backend="auto",
    ) is model
    assert reservations == [("cuda", 4 * 4 * 2)]
    assert released == [True]


def test_int8_convrot_metadata_is_extracted():
    from imago.quantization.int8 import extract_int8_convrot

    marker = torch.tensor(
        list(json.dumps({
            "convrot": True,
            "convrot_groupsize": 256,
            "per_row": True,
        }).encode()),
        dtype=torch.uint8,
    )
    state = {
        "blocks.0.attn.wq.weight": torch.ones(64, 256, dtype=torch.int8),
        "blocks.0.attn.wq.weight_scale": torch.ones(64, 1),
        "blocks.0.attn.wq.comfy_quant": marker,
        "first.weight": torch.ones(64, 64),
    }

    cleaned, specs = extract_int8_convrot(state)

    assert set(cleaned) == {"blocks.0.attn.wq.weight", "first.weight"}
    spec = specs["blocks.0.attn.wq.weight"]
    assert spec.group_size == 256
    assert spec.scale.shape == (64, 1)


def test_int8_convrot_requires_metadata_and_row_scales():
    from imago.quantization.int8 import extract_int8_convrot

    marker = torch.tensor(
        list(json.dumps({
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": 256,
        }).encode()),
        dtype=torch.uint8,
    )
    with pytest.raises(ValueError, match="requires 64 row scales"):
        extract_int8_convrot({
            "layer.weight": torch.ones(64, 256, dtype=torch.int8),
            "layer.weight_scale": torch.ones(1),
            "layer.comfy_quant": marker,
        })
    with pytest.raises(ValueError, match="missing ConvRot metadata"):
        extract_int8_convrot({
            "layer.weight": torch.ones(64, 256, dtype=torch.int8),
        })


@pytest.mark.parametrize("header_prefix", ["", "model.diffusion_model.", "diffusion_model."])
@pytest.mark.parametrize("state_prefix", ["", "model.diffusion_model.", "diffusion_model."])
def test_int8_header_metadata_matches_layer_prefixes(header_prefix, state_prefix):
    from imago.quantization.int8 import extract_int8_convrot

    key = state_prefix + "layer"
    state = {
        key + ".weight": torch.ones(8, 16, dtype=torch.int8),
        key + ".weight_scale": torch.ones(8, 1),
        "other.weight": torch.ones(8, 16),
        "other.weight_scale": torch.ones(8, 1),
    }
    metadata = {
        "_quantization_metadata": json.dumps({
            "format": "int8_convrot",
            "layers": {
                header_prefix + "layer": {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": 4,
                },
                header_prefix + "other": {"format": "float8_e4m3fn"},
            },
        }),
    }

    cleaned, specs = extract_int8_convrot(state, metadata)

    assert set(cleaned) == {key + ".weight", "other.weight", "other.weight_scale"}
    assert set(specs) == {key + ".weight"}
    assert specs[key + ".weight"].group_size == 4
    assert torch.equal(specs[key + ".weight"].scale, torch.ones(8, 1))


def test_int8_embedded_marker_takes_precedence_over_header_metadata():
    from imago.quantization.int8 import extract_int8_convrot

    marker = torch.tensor(
        list(json.dumps({"convrot": True, "convrot_groupsize": 4}).encode()),
        dtype=torch.uint8,
    )
    state = {
        "layer.weight": torch.ones(8, 16, dtype=torch.int8),
        "layer.weight_scale": torch.ones(8, 1),
        "layer.comfy_quant": marker,
    }
    metadata = {
        "layers": {
            "layer": {"convrot": True, "convrot_groupsize": 16},
        },
    }

    cleaned, specs = extract_int8_convrot(state, metadata)

    assert set(cleaned) == {"layer.weight"}
    assert specs["layer.weight"].group_size == 4


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ("{", "not valid JSON"),
        ({"format": "int8_convrot"}, "layers must be an object"),
        ({"layers": []}, "layers must be an object"),
        ({"layers": {"layer": None}}, "must contain a JSON object"),
        ({"layers": {"layer": {"format": "int8_convrot", "convrot": False}}},
         "unsupported non-ConvRot INT8"),
        ({"layers": {"layer": {"format": "int8_unknown", "convrot": True}}},
         "unsupported INT8 format"),
        ({"layers": {"layer": {"convrot": True, "convrot_groupsize": 3}}},
         "invalid ConvRot group size"),
        ({"layers": {"unrelated": {"convrot": True}}}, "missing ConvRot metadata"),
    ],
)
def test_int8_header_metadata_rejects_invalid_or_missing_layer_config(payload, error):
    from imago.quantization.int8 import extract_int8_convrot

    state = {
        "layer.weight": torch.ones(8, 16, dtype=torch.int8),
        "layer.weight_scale": torch.ones(8, 1),
    }
    metadata = {
        "_quantization_metadata": (
            payload if isinstance(payload, str) else json.dumps(payload)
        ),
    }
    with pytest.raises(ValueError, match=error):
        extract_int8_convrot(state, metadata)


def test_int8_tensorwise_scalar_scale_extracts_and_dequantizes_without_convrot():
    from imago.quantization.int8 import dequantize_int8_convrot, extract_int8_convrot

    raw_weight = torch.tensor([[10, -20, 30, -40], [5, -15, 25, -35]], dtype=torch.int8)
    marker = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise"}).encode()),
        dtype=torch.uint8,
    )
    cleaned, specs = extract_int8_convrot({
        "layer.weight": raw_weight,
        "layer.weight_scale": torch.tensor(0.25, dtype=torch.float32),
        "layer.comfy_quant": marker,
    })
    assert set(cleaned) == {"layer.weight"}
    spec = specs["layer.weight"]
    assert spec.convrot is False
    assert spec.group_size == 0
    assert spec.scale.shape == (2,)
    assert torch.allclose(spec.scale, torch.full((2,), 0.25))

    dequantized = dequantize_int8_convrot(raw_weight, spec, torch.float32, "cpu")
    assert torch.allclose(dequantized, raw_weight.float() * 0.25)


@pytest.mark.parametrize("backend", ["convert", "kernel"])
def test_krea2_loads_header_only_int8_checkpoint(tmp_path, monkeypatch, backend):
    from imago.quantization.int8 import regular_hadamard
    from imago.models.krea2_dit import Krea2Config, SingleStreamDiT

    model = SingleStreamDiT(Krea2Config(
        features=128, heads=1, kvheads=1, layers=1,
        txtdim=160, txtlayers=1, txtheads=20, txtkvheads=20,
    ))
    state = model.state_dict()
    key = "blocks.0.attn.wq.weight"
    weight = torch.arange(128 * 128).remainder(7).sub(3).to(torch.int8).reshape(128, 128)
    scale = torch.linspace(0.01, 0.02, 128).reshape(128, 1)
    state[key] = weight
    state["blocks.0.attn.wq.weight_scale"] = scale
    path = tmp_path / "header-int8.safetensors"
    save_file(
        {f"model.diffusion_model.{name}": tensor.contiguous()
         for name, tensor in state.items()},
        path,
        metadata={"_quantization_metadata": json.dumps({
            "format": "int8_convrot",
            "layers": {
                f"model.diffusion_model.{key.removesuffix('.weight')}": {
                    "format": "int8_tensorwise", "convrot": True,
                    "convrot_groupsize": 4,
                },
            },
        })},
    )

    if backend == "kernel":
        monkeypatch.setattr("imago.quantization.int8.resolve_int8_backend", lambda *_args: "kernel")
    loaded = krea2_loading.load_dit(str(path), device="cpu", dtype=torch.bfloat16,
                              int8_backend=backend)

    hadamard = regular_hadamard(4, device=torch.device("cpu"), dtype=torch.float32)
    expected = (
        (weight.float() * scale).reshape(128, -1, 4) @ hadamard
    ).reshape(128, 128).to(torch.bfloat16)
    if backend == "kernel":
        assert loaded.blocks[0].attn.wq.weight.dtype == torch.int8
        assert torch.equal(loaded.blocks[0].attn.wq.weight, weight)
        assert loaded._int8_load_plan.specs[key].group_size == 4
        assert torch.equal(loaded._int8_load_plan.specs[key].scale, scale)
    else:
        assert loaded.blocks[0].attn.wq.weight.dtype == torch.bfloat16
        assert torch.equal(loaded.blocks[0].attn.wq.weight, expected)


def test_header_int8_metadata_survives_component_projection(tmp_path):
    from imago.quantization.int8 import extract_int8_convrot
    from imago.quantization import parse_quantized_checkpoint

    path = tmp_path / "qwen.safetensors"
    save_file(
        {
            "model.language_model.layer.weight": torch.ones(8, 16, dtype=torch.int8),
            "model.language_model.layer.weight_scale": torch.ones(8, 1),
            "model.visual.layer.weight": torch.ones(8, 16),
        },
        path,
        metadata={"_quantization_metadata": json.dumps({
            "format_version": "1.0",
            "layers": {
                "model.language_model.layer": {
                    "format": "int8_tensorwise", "convrot": True,
                    "convrot_groupsize": 4,
                },
            },
        })},
    )
    state = loaders.load_state_dict(str(path))
    _, direct_specs = extract_int8_convrot(state)
    checkpoint = parse_quantized_checkpoint(state, label="Qwen", allow_mixed=True)
    text = checkpoint.select_prefix("model.language_model.", {"layer.weight"})
    visual = checkpoint.select_prefix("model.visual.", {"layer.weight"})

    assert set(direct_specs) == {"model.language_model.layer.weight"}
    assert checkpoint.kind == text.kind == "int8"
    assert set(text.int8_specs) == {"layer.weight"}
    assert visual.kind == "compute"
    assert not visual.int8_specs


def test_int8_convrot_cpu_conversion_unrotates_weight():
    from imago.quantization.int8 import (
        ConvRotSpec,
        dequantize_int8_convrot,
        regular_hadamard,
    )

    torch.manual_seed(11)
    qweight = torch.randint(-127, 128, (8, 256), dtype=torch.int8)
    scale = torch.linspace(0.001, 0.008, 8).reshape(-1, 1)
    spec = ConvRotSpec(scale, 256)

    output = dequantize_int8_convrot(
        qweight,
        spec,
        torch.bfloat16,
        "cpu",
    )

    hadamard = regular_hadamard(
        256,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    expected = (
        (qweight.float() * scale).reshape(8, 1, 256) @ hadamard
    ).reshape(8, 256).to(torch.bfloat16)
    assert torch.equal(output, expected)


def test_int8_conversion_size_expands_only_marked_weights():
    from imago.quantization.int8 import ConvRotSpec, converted_int8_state_nbytes

    state = {
        "layer.weight": torch.ones(8, 256, dtype=torch.int8),
        "norm.weight": torch.ones(256, dtype=torch.bfloat16),
        "indices": torch.ones(16, dtype=torch.int64),
    }
    specs = {
        "layer.weight": ConvRotSpec(torch.ones(8, 1), 256),
    }

    assert converted_int8_state_nbytes(
        state,
        specs,
        torch.bfloat16,
    ) == 8 * 256 * 2 + 256 * 2 + 16 * 8


def test_legacy_scaled_fp8_metadata_is_extracted():
    from imago.quantization.marlin import extract_fp8_scale_metadata

    state = {
        "model.scaled_fp8": torch.ones(2),
        "model.layer.weight": torch.ones(
            64, 128, dtype=torch.float8_e4m3fn
        ),
        "model.layer.scale_weight": torch.tensor(0.25),
        "model.layer.scale_input": torch.tensor(0.5),
        "model.norm.weight": torch.ones(64),
    }

    cleaned, scales, scaled = extract_fp8_scale_metadata(state)

    assert scaled
    assert set(cleaned) == {"model.layer.weight", "model.norm.weight"}
    assert scales == {"model.layer.weight": torch.tensor(0.25)}


def test_embedded_scaled_fp8_metadata_is_extracted():
    from imago.quantization.marlin import extract_fp8_scale_metadata

    config = torch.tensor(
        list(json.dumps({
            "format": "float8_e4m3fn",
            "full_precision_matrix_mult": False,
        }).encode()),
        dtype=torch.uint8,
    )
    state = {
        "model.layer.comfy_quant": config,
        "model.layer.weight": torch.ones(
            64, 128, dtype=torch.float8_e4m3fn
        ),
        "model.layer.weight_scale": torch.tensor(0.125),
        "model.norm.weight": torch.ones(64),
    }

    cleaned, scales, scaled = extract_fp8_scale_metadata(state)

    assert scaled
    assert set(cleaned) == {"model.layer.weight", "model.norm.weight"}
    assert scales == {"model.layer.weight": torch.tensor(0.125)}


def test_file_metadata_style_weight_scales_mark_checkpoint_as_scaled():
    from imago.quantization.marlin import extract_fp8_scale_metadata

    state = {
        "model.layer.weight": torch.ones(
            64, 128, dtype=torch.float8_e4m3fn
        ),
        "model.layer.weight_scale": torch.tensor(0.125),
    }

    cleaned, scales, scaled = extract_fp8_scale_metadata(state)

    assert scaled
    assert set(cleaned) == {"model.layer.weight"}
    assert scales == {"model.layer.weight": torch.tensor(0.125)}


def test_scaled_fp8_metadata_requires_every_matrix_scale():
    from imago.quantization.marlin import extract_fp8_scale_metadata

    state = {
        "model.first.weight": torch.ones(
            64, 128, dtype=torch.float8_e4m3fn
        ),
        "model.first.weight_scale": torch.tensor(0.125),
        "model.second.weight": torch.ones(
            64, 128, dtype=torch.float8_e4m3fn
        ),
    }

    with pytest.raises(RuntimeError, match="missing weight scales"):
        extract_fp8_scale_metadata(state)


def test_scaled_fp8_embedding_dequantizes_selected_rows_only():
    from imago.quantization.marlin import ScaledFP8Embedding

    weight = torch.arange(24, dtype=torch.float32).reshape(6, 4).to(
        torch.float8_e4m3fn
    )
    embedding = ScaledFP8Embedding(
        weight,
        torch.tensor(0.25),
        torch.bfloat16,
    )

    output = embedding(torch.tensor([[1, 4]]))

    expected = (
        weight.view(torch.uint8)[[1, 4]]
        .view(weight.dtype)
        .to(torch.bfloat16)
        .unsqueeze(0)
        * 0.25
    )
    assert torch.equal(output, expected)


def test_unaligned_fp8_linear_merges_lora_before_fallback():
    from imago.quantization.marlin import convert_fp8_linears
    from imago.quantization import add_low_rank_adapter

    linear = torch.nn.Linear(64, 64, bias=False)
    linear.weight = torch.nn.Parameter(
        linear.weight.detach().to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    base = linear.weight.to(torch.bfloat16)
    down = torch.randn(4, 64)
    up = torch.randn(64, 4)
    add_low_rank_adapter(linear, down, up, 0.5, torch.bfloat16)
    model = torch.nn.Sequential(linear)

    conversion = convert_fp8_linears(model, torch.bfloat16)

    expected = base.clone()
    expected.add_(
        (
            0.5
            * (
                up.to(torch.bfloat16).float()
                @ down.to(torch.bfloat16).float()
            )
        ).to(torch.bfloat16)
    )
    assert conversion.converted == 0
    assert conversion.skipped_unaligned == ("0",)
    assert torch.equal(model[0].weight, expected)
    assert not hasattr(model[0], "_quant_lora_adapters")


@pytest.mark.parametrize("adapter_kind", ["lora", "lokr"])
def test_native_fp8_linear_applies_scales_bias_and_adapter(monkeypatch, adapter_kind):
    from imago.quantization.native_fp8 import NativeFP8Linear
    from imago.quantization import KroneckerAdapter, LowRankAdapter

    weight = torch.randn(16, 16).to(torch.float8_e4m3fn)
    scale = torch.linspace(0.02, 0.04, 16).reshape(1, -1)
    bias = torch.randn(16, dtype=torch.bfloat16)
    if adapter_kind == "lora":
        adapter = LowRankAdapter(
            torch.randn(2, 16),
            torch.randn(16, 2),
            0.25,
            torch.bfloat16,
            torch.device("cpu"),
        )
    else:
        adapter = KroneckerAdapter(
            torch.randn(4, 2),
            torch.randn(4, 8),
            0.25,
            torch.bfloat16,
            torch.device("cpu"),
        )
    layer = NativeFP8Linear(
        weight,
        scale,
        torch.bfloat16,
        bias,
        torch.nn.ModuleList([adapter]),
    )
    inputs = torch.randn(2, 3, 16, dtype=torch.bfloat16)

    def fake_scaled_mm(a, b, scale_a, scale_b, **kwargs):
        assert kwargs["bias"] is None
        output = (
            (a.float() * scale_a)
            @ (b.float() * scale_b)
        ).to(kwargs["out_dtype"])
        if kwargs["bias"] is not None:
            output += kwargs["bias"]
        return output

    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)
    output = layer(inputs)
    expected = (
        torch.nn.functional.linear(
            inputs.float(),
            weight.float() * scale.reshape(-1, 1),
            bias.float(),
        ).to(torch.bfloat16)
        + adapter(inputs)
    )

    assert output.shape == (2, 3, 16)
    assert torch.allclose(output.float(), expected.float(), atol=0.2, rtol=0.03)


def test_native_fp8_scalar_scale_expands_for_rowwise_kernel():
    from imago.quantization.native_fp8 import _linear_weight_scale

    scale = _linear_weight_scale(
        torch.tensor(0.125),
        16,
        torch.float32,
        torch.device("cpu"),
    )

    assert scale is not None
    assert scale.shape == (1, 16)
    assert scale.is_contiguous()
    assert torch.equal(scale, torch.full((1, 16), 0.125))


def test_native_fp8_conversion_falls_back_for_block_scales():
    from imago.quantization.native_fp8 import convert_native_fp8_linears

    linear = torch.nn.Linear(32, 16, bias=False)
    linear.weight = torch.nn.Parameter(
        linear.weight.detach().to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    model = torch.nn.Sequential(linear)
    scale = torch.full((2, 2), 0.25)

    conversion = convert_native_fp8_linears(
        model,
        torch.bfloat16,
        {"0.weight": scale},
    )

    assert conversion.converted == 0
    assert conversion.skipped == ("0",)
    assert model[0].weight.dtype == torch.bfloat16


def test_native_fp8_finalization_preserves_packed_buffer_dtypes(monkeypatch):
    import imago.quantization.native_fp8 as native_fp8
    from imago.quantization.native_fp8 import NativeFP8Conversion, NativeFP8Linear

    model = torch.nn.Module()
    model.layer = NativeFP8Linear(
        torch.ones(16, 16, dtype=torch.float8_e4m3fn),
        torch.ones(1, 16, dtype=torch.float32),
        torch.bfloat16,
        None,
    )
    model._fp8_load_plan = loaders.FP8LoadPlan(
        "native",
        torch.bfloat16,
        {},
        True,
    )
    monkeypatch.setattr(
        native_fp8,
        "convert_native_fp8_linears",
        lambda *_args: NativeFP8Conversion(1, ()),
    )

    loaders.finalize_dit_quantization(model, label="test")

    assert model.layer.weight.dtype == torch.float8_e4m3fn
    assert model.layer.weight_scale.dtype == torch.float32
    assert model._uses_native_fp8


def test_spandrel_dat_bf16_and_scunet_eager_fp16_policies():
    assert "DAT" in loaders._BF16_UPSCALE_ARCHITECTURES
    assert "ATD" not in loaders._BF16_UPSCALE_ARCHITECTURES
    assert "SCUNet" in loaders._EAGER_RESTORATION_ARCHITECTURES


@pytest.mark.skipif(not hasattr(torch, "float8_e5m2"), reason="PyTorch build has no float8 dtype")
@pytest.mark.parametrize("fallback,weight_dtype,expected", [
    (False, "float8_e4m3fn", None),
    (True, "float8_e4m3fn", "marlin"),
    (True, "float8_e5m2", None),
])
def test_auto_fp8_marlin_fallback_is_opt_in_and_needs_e4m3fn(monkeypatch, fallback, weight_dtype, expected):
    from imago import quantization
    from imago.quantization import marlin, native_fp8

    monkeypatch.setattr(native_fp8, "device_supports_native_fp8", lambda device, dtype=None: False)
    monkeypatch.setattr(marlin, "device_supports_marlin", lambda device, dtype=None: True)
    monkeypatch.setattr(quantization, "try_reserve_conversion", lambda *args, **kwargs: None)
    checkpoint = quantization.parse_quantized_checkpoint({
        "weight": torch.ones(2, 2).to(getattr(torch, weight_dtype)),
        "bias": torch.ones(2),
    })
    with torch.device("meta"):
        model = torch.nn.Linear(2, 2)
    loaders.load_quantized_into(
        model, checkpoint, device="cpu", dtype=torch.bfloat16,
        fp8_backend="auto", int8_backend="auto", marlin_fallback=fallback,
    )
    plan = getattr(model, "_fp8_load_plan", None)
    assert (plan.backend if plan is not None else None) == expected
    assert model.weight.dtype == (torch.float8_e4m3fn if expected else torch.bfloat16)


@pytest.mark.skipif(not hasattr(torch, "float8_e5m2"), reason="PyTorch build has no float8 dtype")
def test_explicit_marlin_rejects_fp8_formats_it_cannot_run(monkeypatch):
    from imago import quantization
    from imago.quantization import marlin

    monkeypatch.setattr(marlin, "device_supports_marlin", lambda device, dtype=None: True)
    checkpoint = quantization.parse_quantized_checkpoint({"weight": torch.ones(2, 2).to(torch.float8_e5m2)})
    with torch.device("meta"):
        model = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(RuntimeError, match="only supports float8_e4m3fn"):
        loaders.load_quantized_into(
            model, checkpoint, device="cpu", dtype=torch.bfloat16, fp8_backend="marlin", int8_backend="auto",
        )


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="PyTorch build has no float8 dtype")
def test_mixed_storage_keeps_checkpoint_dtypes_on_a_kernel_backend(monkeypatch):
    from imago import quantization
    from imago.quantization import native_fp8

    monkeypatch.setattr(native_fp8, "device_supports_native_fp8", lambda device, dtype=None: True)
    monkeypatch.setattr(
        native_fp8, "convert_native_fp8_linears",
        lambda model, dtype, scales=None: native_fp8.NativeFP8Conversion(1, ()),
    )

    class Normed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)
            self.norm = torch.nn.LayerNorm(2)
            self.register_buffer("freqs", torch.ones(2))

    state = {
        "linear.weight": torch.ones(2, 2).to(torch.float8_e4m3fn),
        "linear.bias": torch.ones(2, dtype=torch.float16),
        "norm.weight": torch.ones(2).to(torch.float8_e4m3fn),
        "norm.bias": torch.ones(2, dtype=torch.float32),
        "freqs": torch.ones(2).to(torch.float8_e4m3fn),
    }
    for mixed in (False, True):
        with torch.device("meta"):
            model = Normed()
        loaders.load_quantized_into(
            model, quantization.parse_quantized_checkpoint(dict(state)), device="cpu", dtype=torch.bfloat16,
            fp8_backend="auto", int8_backend="auto", mixed_storage=mixed,
        )
        if not mixed:
            assert model.linear.bias.dtype == model.norm.bias.dtype == torch.bfloat16
            with pytest.raises(RuntimeError, match="FP8 parameters were not converted"):
                loaders.finalize_dit_quantization(model, label="test")
            continue
        loaders.finalize_dit_quantization(model, label="test")
        assert model.linear.bias.dtype == torch.float16
        assert model.norm.weight.dtype == torch.float8_e4m3fn
        assert model.norm.bias.dtype == torch.float32
        assert model.freqs.dtype == torch.bfloat16

