"""Parking evicted model components in pinned host memory."""

from __future__ import annotations

import pytest
import torch

from imago import pipeline, residency
from imago.backends import z_image
from imago.pipeline import Krea2Models, Krea2Pipeline, SharedModels
from imago.residency import HostTier

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

MIB = 1024**2


class Gated(torch.nn.Module):
    def __init__(self, gate: torch.Tensor):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64, device="cuda")
        self.register_buffer("gate", gate, persistent=False)


def gated_model() -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    gate = torch.zeros((), device="cuda")
    with torch.inference_mode():
        conv = torch.nn.Conv2d(8, 8, 3, device="cuda").to(memory_format=torch.channels_last)
    shared = torch.nn.Linear(4, 4, device="cuda")
    model = torch.nn.Sequential(Gated(gate), Gated(gate), conv, shared, shared)
    model.offloaded = torch.nn.Linear(4, 4)  # kept on the CPU on purpose
    return model, {"style": gate}


def snapshot(model: torch.nn.Module) -> dict[str, tuple[torch.Tensor, tuple[int, ...]]]:
    return {name: (t.clone(), t.stride()) for name, t in model.state_dict().items()}


def test_round_trip_restores_exact_weights_layout_and_shared_gates():
    tier = HostTier(budget_bytes=512 * MIB)
    model, gates = gated_model()
    before = snapshot(model)

    assert tier.park("dit", (model, gates), (model,))
    assert model[0].gate.device.type == "cpu" and model[0].gate.is_pinned()
    assert model[0].gate is model[1].gate
    assert tier.status()["entries"] == 1

    restored, restored_gates = tier.take("dit", "cuda")
    assert restored is model
    assert restored_gates["style"] is model[0].gate is model[1].gate
    assert model[0].gate.is_cuda and not model[0].gate.is_inference()
    assert model[2].weight.is_inference()
    assert model.offloaded.weight.device.type == "cpu"
    for name, (value, stride) in before.items():
        current = model.state_dict()[name]
        assert torch.equal(current.cpu(), value.cpu()) and current.stride() == stride, name

    # Writing the restored gate reaches every gated module, as sampling does.
    with torch.no_grad():
        restored_gates["style"].fill_(1)
    assert model[1].gate.item() == 1
    assert tier.take("dit", "cuda") is None


def test_parking_frees_gpu_memory_and_reuses_arenas():
    tier = HostTier(budget_bytes=512 * MIB)
    model = torch.nn.Linear(2048, 2048, device="cuda")
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()

    assert tier.park("a", model, (model,))
    assert torch.cuda.memory_allocated() < allocated
    pinned = tier.pinned_bytes()
    tier.take("a", "cuda")
    assert tier.park("a", model, (model,))
    assert tier.pinned_bytes() == pinned
    tier.clear()
    assert tier.status() == {
        "budget_bytes": 512 * MIB, "parked_bytes": 0, "pinned_bytes": 0, "entries": 0,
    }


def test_budget_drops_the_oldest_entry_and_refuses_what_cannot_fit():
    tier = HostTier(budget_bytes=128 * MIB)
    first = torch.nn.Linear(4096, 2048, bias=False, device="cuda")   # 32 MiB
    second = torch.nn.Linear(4096, 2048, bias=False, device="cuda")
    too_large = torch.nn.Linear(16384, 4096, bias=False, device="cuda")  # 256 MiB

    assert tier.park("first", first, (first,))
    assert tier.park("second", second, (second,))
    assert tier.take("first", "cuda") is first
    assert tier.park("first", first, (first,))
    assert tier.pinned_bytes() <= tier.budget_bytes
    assert not tier.park("too-large", too_large, (too_large,))
    assert too_large.weight.is_cuda


def test_shared_tensor_views_are_refused_rather_than_split():
    tier = HostTier(budget_bytes=128 * MIB)
    model = torch.nn.Module()
    model.register_buffer("broadcast", torch.zeros(4, device="cuda").expand(8, 4))
    assert not tier.park("broadcast", model, (model,))
    assert model.broadcast.is_cuda


def test_runtime_parks_on_eviction_and_restores_without_loading(monkeypatch):
    tier = HostTier(budget_bytes=512 * MIB)
    monkeypatch.setattr(z_image, "HOST_TIER", tier)
    runtime = z_image.ZImageRuntime(type("Models", (), {"device": "cuda"})())
    dit = torch.nn.Linear(64, 64, device="cuda")
    runtime._dit = dit

    runtime.park_component("dit")
    assert runtime._dit is None and dit.weight.device.type == "cpu"
    assert runtime.dit is dit and dit.weight.is_cuda


def test_krea_shared_models_and_dit_gates_round_trip(monkeypatch):
    tier = HostTier(budget_bytes=512 * MIB)
    monkeypatch.setattr(pipeline, "HOST_TIER", tier)
    shared = SharedModels()
    pipe = Krea2Pipeline(Krea2Models(), shared_models=shared)
    model, gates = gated_model()
    pipe._dit, pipe._runtime_adapter_gates = model, gates
    vae = torch.nn.Linear(8, 8, device="cuda")
    shared.get("vae", pipe.config.vae_key, lambda: vae)

    pipe.park_dit()
    assert shared.discard("vae", pipe.config.vae_key)
    assert tier.status()["entries"] == 2

    assert pipe.dit is model
    assert pipe._runtime_adapter_gates["style"] is model[0].gate and model[0].gate.is_cuda
    assert pipe.vae is vae and vae.weight.is_cuda
    assert tier.status()["entries"] == 0


def test_residency_status_reports_the_host_tier():
    assert residency.ResidencyManager(budget_bytes=1).status()["host"].keys() == {
        "budget_bytes", "parked_bytes", "pinned_bytes", "entries",
    }


class RebuildsBuffer(torch.nn.Module):
    """Like the MOSS rotary embedding: ``_apply`` recreates a derived buffer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("bands", torch.arange(4.0, device="cuda"))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.bands = torch.arange(4.0, device=self.bands.device)
        return self


def test_buffers_rebuilt_while_parked_return_to_the_gpu():
    tier = HostTier(budget_bytes=128 * MIB)
    model = torch.nn.Sequential(RebuildsBuffer(), torch.nn.Linear(4, 4, device="cuda"))
    assert tier.park("rope", model, (model,))
    tier.take("rope", "cuda")
    assert model[0].bands.is_cuda and model[1].weight.is_cuda
