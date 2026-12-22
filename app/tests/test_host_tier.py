"""Parking evicted model components in pinned host memory."""

from __future__ import annotations

import pytest
import torch

from pathlib import Path

from imago import residency
from imago.backends.z_image import ZImageModels, ZImageRuntime
from imago.components import ComponentCache
from imago.backends.krea2_pipeline import Krea2Models, Krea2Pipeline
from imago.residency import HostTier, ResidencyManager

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
    status = tier.status()
    assert (status["parked_bytes"], status["pinned_bytes"], status["entries"]) == (0, 0, 0)
    assert status["parks"] == 2 and status["restores"] == 1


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


def test_evicted_component_parks_and_restores_without_loading():
    cache = ComponentCache(ResidencyManager(), HostTier(budget_bytes=512 * MIB))
    runtime = ZImageRuntime(ZImageModels(
        dit=Path("dit"), text_encoder=Path("te"), tokenizer=Path("tok"), vae=Path("vae"),
        device="cuda", dtype=torch.bfloat16,
    ), cache)
    dit = torch.nn.Linear(64, 64, device="cuda")
    runtime.install("dit", dit)

    cache.residency.release_all()
    assert runtime.loaded("dit") is None and dit.weight.device.type == "cpu"
    assert runtime.dit is dit and dit.weight.is_cuda


def test_krea_dit_gates_and_vae_round_trip_through_host_memory():
    manager = ResidencyManager()
    cache = ComponentCache(manager, HostTier(budget_bytes=512 * MIB))
    pipe = Krea2Pipeline(Krea2Models(), components=cache)
    model, gates = gated_model()
    pipe.install("dit", (model, gates))
    vae = torch.nn.Linear(8, 8, device="cuda")
    pipe.install("vae", vae)

    manager.release_all()
    assert cache.host.status()["entries"] == 2

    assert pipe.dit is model
    assert pipe._runtime_adapter_gates["style"] is model[0].gate and model[0].gate.is_cuda
    assert pipe.vae is vae and vae.weight.is_cuda
    assert cache.host.status()["entries"] == 0


def test_residency_status_reports_the_host_tier():
    host = residency.ResidencyManager(budget_bytes=1).status()["host"]
    assert {"budget_bytes", "allowed_bytes", "pinned_bytes", "entries", "kept_copies", "restores"} <= host.keys()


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


def test_host_memory_pressure_shrinks_the_tier_oldest_first():
    reserve = max(
        residency.HOST_RESERVE_MIN_BYTES,
        int(residency._physical_memory() * residency.HOST_RESERVE_FRACTION),
    )
    unpinned = [reserve + 1024 * MIB]  # host memory free if nothing were pinned
    tier = HostTier(budget_bytes=1024 * MIB)
    tier.available = lambda: unpinned[0] - tier.pinned_bytes()
    first = torch.nn.Linear(4096, 2048, bias=False, device="cuda")   # 32 MiB, one 64 MiB arena
    second = torch.nn.Linear(4096, 2048, bias=False, device="cuda")
    assert tier.park("first", first, (first,)) and tier.park("second", second, (second,))

    # Other work now needs all but one arena's worth beyond the reserve.
    unpinned[0] = reserve + 64 * MIB
    tier.trim()
    assert tier.pinned_bytes() <= tier.allowed_bytes() == 64 * MIB
    assert tier.take("first", "cuda") is None  # the oldest went first
    assert tier.take("second", "cuda") is second and second.weight.is_cuda


def test_parking_is_refused_while_the_gpu_is_leased():
    tier = HostTier(budget_bytes=128 * MIB, blocked=lambda: True)
    model = torch.nn.Linear(64, 64, device="cuda")
    assert not tier.park("leased", model, (model,))
    assert model.weight.is_cuda and tier.allowed_bytes() == 0


def test_a_kept_copy_parks_again_without_copying_unchanged_weights():
    tier = HostTier(budget_bytes=512 * MIB)
    model, gates = gated_model()
    assert tier.park("dit", (model, gates), (model,))
    model, gates = tier.take("dit", "cuda", keep_copy=True)
    host_weight = tier._mirrors["dit"].views[id(model[0].linear.weight)].host
    with torch.no_grad():
        gates["style"].fill_(1)  # buffers change while sampling

    copies = []
    original_copy = torch.Tensor.copy_
    torch.Tensor.copy_ = lambda self, *args, **kwargs: copies.append(self.shape) or original_copy(self, *args, **kwargs)
    try:
        assert tier.park("dit", (model, gates), (model,))
    finally:
        torch.Tensor.copy_ = original_copy
    assert model[0].linear.weight.data_ptr() == host_weight.data_ptr()  # no copy
    assert copies and all(shape == torch.Size([]) for shape in copies)  # only the gate
    restored, restored_gates = tier.take("dit", "cuda")
    assert restored_gates["style"].item() == 1 and restored_gates["style"] is model[1].gate


def test_a_kept_copy_is_not_trusted_after_the_weights_move():
    tier = HostTier(budget_bytes=512 * MIB)
    model = torch.nn.Linear(64, 64, device="cuda")
    assert tier.park("m", model, (model,))
    tier.take("m", "cuda", keep_copy=True)
    with torch.no_grad():
        model.weight.data = model.weight.data * 2  # replaced: a different tensor
    expected = model.weight.detach().clone()
    assert tier.park("m", model, (model,))
    tier.take("m", "cuda")
    assert torch.equal(model.weight, expected)
