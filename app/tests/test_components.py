"""The shared component cache every backend loads its model parts through."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import torch

from imago.components import Component, ComponentCache, ComponentRuntime, RuntimeCache
from imago.residency import HostTier, MemoryReservation, ResidencyManager


def cache(budget: int | None = None) -> ComponentCache:
    return ComponentCache(ResidencyManager(budget_bytes=budget), HostTier(budget_bytes=0))


class Runtime(ComponentRuntime):
    def __init__(self, components: ComponentCache, models: str = "a", encoder: str = "e"):
        super().__init__(components)
        self.models = models
        self.components = {
            "dit": Component("fake", "dit", (), (models,), "cpu"),
            "text_encoder": Component("fake", "text_encoder", (), (encoder,), "cpu"),
        }
        self.prompts.put("cached", torch.zeros(1))
        self.loads = 0

    @property
    def prompts(self):
        return self.role_cache("text_encoder", "prompts", max_entries=4)

    def _load(self):
        self.loads += 1
        return torch.nn.Linear(2, 2)

    @property
    def dit(self):
        return self.component("dit", self._load)

    @property
    def text_encoder(self):
        return self.component("text_encoder", self._load)


def test_runtimes_naming_the_same_component_share_one_copy():
    shared = cache()
    first, second = Runtime(shared), Runtime(shared, models="b")
    assert first.text_encoder is second.text_encoder
    assert first.dit is not second.dit
    assert first.loads + second.loads == 3


def test_load_gates_do_not_outlive_their_loads():
    """A failed load, and a prefetch with nothing parked, leave no gate."""
    import pytest

    shared = cache()
    component = Component("fake", "dit", (), ("gated",), "cpu")

    def fail():
        raise RuntimeError("corrupt checkpoint")

    with pytest.raises(RuntimeError, match="corrupt"):
        shared.get(component, fail)
    assert shared._loading == {}
    assert shared.prefetch([component], 1 << 30) == []
    assert shared._loading == {}
    assert isinstance(shared.get(component, lambda: torch.nn.Linear(2, 2)), torch.nn.Linear)
    assert shared._loading == {}


def test_the_first_cuda_load_tunes_the_backends_first(monkeypatch):
    from imago import components

    calls = []
    monkeypatch.setattr(components.accel, "tune_backends", lambda: calls.append("tune"))
    shared = cache()
    shared.get(Component("fake", "dit", (), ("cpu",), "cpu"), lambda: calls.append("cpu load") or object())
    shared.get(Component("fake", "dit", (), ("cuda",), "cuda"), lambda: calls.append("cuda load") or object())
    assert calls == ["cpu load", "tune", "cuda load"]


def test_identity_follows_asset_files(tmp_path):
    asset = tmp_path / "model.safetensors"
    asset.write_bytes(b"one")
    before = Component("fake", "dit", (asset,))
    asset.write_bytes(b"three")
    after = Component("fake", "dit", (asset,))
    assert before != after
    assert after == Component("fake", "dit", (asset,))
    assert before.key.asset == "model.safetensors"


def test_eviction_notifies_listeners_without_keeping_runtimes_alive():
    shared = cache(budget=1)
    runtime = Runtime(shared)
    runtime.text_encoder
    shared.residency.activate("other", MemoryReservation("other", "big", 1, 0, keep_foreign=True))
    assert runtime.loaded("text_encoder") is None
    assert not len(runtime.prompts)

    other = Runtime(shared)
    other.text_encoder
    del other
    gc.collect()
    shared.evict(runtime.components["text_encoder"])  # a dead listener is skipped


def test_install_replaces_and_drop_releases_without_parking():
    shared = cache()
    runtime = Runtime(shared)
    first, second = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    runtime.install("dit", first)
    runtime.install("dit", second)
    assert runtime.dit is second
    shared.drop("fake")
    assert runtime.loaded("dit") is None
    assert not shared.residency.resident()


def test_runtime_cache_replaces_runtimes_and_carries_valid_caches():
    shared = cache()
    runtimes = RuntimeCache(lambda models: Runtime(shared, models=models))
    first = runtimes.get("a")
    assert runtimes.get("a") is first
    first.prompts.put("kept", torch.ones(1))
    second = runtimes.get("b")
    assert second is not first and runtimes.current() is second
    assert "kept" in second.prompts
    runtimes.clear()
    assert runtimes.current() is None


def test_sizes_are_measured_once_per_use_not_on_every_admission():
    shared = cache()
    runtime = Runtime(shared)
    model = runtime.dit
    calls = []
    import imago.components as components_module

    real = components_module.tensor_bytes
    components_module.tensor_bytes = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        for _ in range(3):
            shared.residency.resident_bytes()
        assert len(calls) == 1
        runtime.dit  # used: lazy parts may have loaded
        model.extra = torch.nn.Linear(4, 4)
        assert shared.residency.resident_bytes() == sum(
            t.numel() * t.element_size() for t in model.parameters()
        )
        assert len(calls) == 2
    finally:
        components_module.tensor_bytes = real


def test_backends_loading_the_same_files_the_same_way_share_one_copy(tmp_path):
    from imago.backends.ideogram46 import Ideogram46Models, Ideogram46Runtime
    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime

    encoder = tmp_path / "qwen3-vl-8b.safetensors"
    encoder.write_bytes(b"te")
    shared = cache()
    qwen = QwenImageRuntime(QwenImageModels(
        dit=tmp_path / "qwen-dit", text_encoder=encoder, vae=tmp_path / "qwen-vae",
        device="cpu", dtype=torch.float32,
    ), shared)
    ideogram = Ideogram46Runtime(Ideogram46Models(
        dit=tmp_path / "ideogram-dit", text_encoder=encoder, vae=tmp_path / "flux2-vae",
        device="cpu", dtype=torch.float32,
    ), shared)
    assert qwen.components["text_encoder"] == ideogram.components["text_encoder"]
    assert qwen.components["vae"] != ideogram.components["vae"]

    loaded = torch.nn.Linear(2, 2)
    qwen.install("text_encoder", loaded)
    assert ideogram.text_encoder is loaded
    [entry] = [item for item in shared.status()["loaded"] if item["role"] == "text_encoder"]
    assert entry["users"] == ["ideogram46", "qwen_image"]


def test_moss_and_its_distilled_variant_share_everything_but_the_dit(tmp_path):
    from imago.backends.moss_image import MossModels, MossRuntime
    from imago.backends.registry import descriptor_for

    def models(dmd: bool) -> MossModels:
        return MossModels(
            dit=tmp_path / "dit", text_encoder=tmp_path / "te", tokenizer=tmp_path / "tok",
            vae=tmp_path / "vae", decode_vae=tmp_path / "vae",
            adapters=((tmp_path / "dmd", 1.0, True),) if dmd else (),
            device="cpu", dtype=torch.float32, dmd=dmd,
        )

    base = MossRuntime(models(False), cache(), descriptor_for("moss_image"))
    dmd = MossRuntime(models(True), cache(), descriptor_for("moss_image_dmd"))
    assert base.components["text_encoder"] == dmd.components["text_encoder"]
    assert base.components["vae"] == dmd.components["vae"]
    assert base.components["dit"] != dmd.components["dit"]
    assert "decode_vae" not in base.components


def test_moss_decode_vae_decodes_and_never_encodes(tmp_path):

    from imago.backends.moss_image import MossModels, MossRuntime

    runtime = MossRuntime(MossModels(
        dit=tmp_path / "dit", text_encoder=tmp_path / "te", tokenizer=tmp_path / "tok",
        vae=tmp_path / "vae", decode_vae=tmp_path / "decode-vae", adapters=(),
        device="cpu", dtype=torch.float32, dmd=False,
    ), cache())
    used = []

    def vae(name):
        def encode(pixels):
            used.append((name, "encode"))
            latent = torch.zeros(pixels.shape[0], 32, pixels.shape[2] // 8, pixels.shape[3] // 8)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        def decode(latent, return_dict):
            used.append((name, "decode"))
            return (torch.zeros(latent.shape[0], 3, latent.shape[2] * 8, latent.shape[3] * 8),)

        return SimpleNamespace(
            encode=encode, decode=decode, config=SimpleNamespace(batch_norm_eps=0),
            bn=SimpleNamespace(running_var=torch.ones(128), running_mean=torch.zeros(128)),
        )

    assert runtime.components["decode_vae"].assets == (tmp_path / "decode-vae",)
    runtime.install("vae", vae("vae"))
    runtime.install("decode_vae", vae("decode_vae"))
    runtime.decode_vae(runtime.encode_vae(torch.zeros(1, 32, 32, 3)))
    assert used == [("vae", "encode"), ("decode_vae", "decode")]


def test_derived_caches_follow_every_part_they_depend_on():
    shared = cache()
    first = Runtime(shared)
    both = first.role_cache(("dit", "text_encoder"), "contexts", max_entries=2)
    both.put("k", torch.ones(1))
    # A new DiT invalidates what was derived from the old one.
    second = Runtime(shared, models="b")
    second.inherit(first)
    assert not len(second.role_cache(("dit", "text_encoder"), "contexts", max_entries=2))
    assert "cached" in second.prompts
    # The same parts carry it over; evicting either part empties it.
    third = Runtime(shared)
    third.inherit(first)
    carried = third.role_cache(("dit", "text_encoder"), "contexts", max_entries=2)
    assert "k" in carried
    third.dit
    shared.evict(third.components["dit"])
    assert not len(carried)


def test_lru_cache_bounds_entries_and_bytes():
    from imago.lru import LruCache

    lru = LruCache(2, max_bytes=8)
    lru.put("a", torch.zeros(1))
    lru.put("b", torch.zeros(1))
    assert lru.get("a") is not None
    lru.put("c", torch.zeros(1))
    assert list(lru) == ["a", "c"]
    assert lru.get_or_compute("d", lambda: torch.zeros(2)).numel() == 2
    assert list(lru) == ["d"]



def test_runtime_cache_rebuilds_a_runtime_whose_files_changed(tmp_path):
    weights = tmp_path / "dit.safetensors"
    weights.write_bytes(b"one")

    class Runtime:
        def __init__(self, models):
            self.components = {"dit": Component("fake", "dit", (weights,), (), "cpu")}

        def inherit(self, previous):
            pass

        def release(self):
            pass

    cache = RuntimeCache(Runtime)
    first = cache.get("models")
    assert cache.get("models") is first
    weights.write_bytes(b"two, longer")
    assert cache.get("models") is not first


def test_backends_declaring_a_shared_part_name_the_same_component(tmp_path):
    from imago.models.flux2_vae import flux2_vae_component
    from imago.models.text_encoder import qwen3vl_8b_component

    encoder = tmp_path / "qwen3-vl-8b.safetensors"
    vae = tmp_path / "flux2-vae.safetensors"
    encoder.write_bytes(b"e")
    vae.write_bytes(b"v")
    models = SimpleNamespace(
        text_encoder=encoder, device="cpu", dtype=torch.bfloat16, fp8_backend="auto", int8_backend="auto",
    )
    assert qwen3vl_8b_component("qwen_image", models) == qwen3vl_8b_component("ideogram46", models)
    assert flux2_vae_component("moss_image", vae, "cpu") == flux2_vae_component("ideogram46", vae, "cpu")
