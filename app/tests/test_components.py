"""The shared component cache every backend loads its model parts through."""

from __future__ import annotations

import gc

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
        self.prompts = {"cached": torch.zeros(1)}
        self.loads = 0

    def _load(self):
        self.loads += 1
        return torch.nn.Linear(2, 2)

    @property
    def dit(self):
        return self.component("dit", self._load)

    @property
    def text_encoder(self):
        return self.component("text_encoder", self._load, on_evict=self._forget_prompts)

    def _forget_prompts(self):
        self.prompts.clear()

    def inherit(self, previous):
        if previous.components["text_encoder"] == self.components["text_encoder"]:
            self.prompts = dict(previous.prompts)


def test_runtimes_naming_the_same_component_share_one_copy():
    shared = cache()
    first, second = Runtime(shared), Runtime(shared, models="b")
    assert first.text_encoder is second.text_encoder
    assert first.dit is not second.dit
    assert first.loads + second.loads == 3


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
    assert runtime.prompts == {}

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
    first.prompts["kept"] = torch.ones(1)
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
