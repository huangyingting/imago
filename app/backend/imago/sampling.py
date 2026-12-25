"""Flow-model schedules, deterministic noise, and native samplers."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

import torch
import torchsde
from torch import Tensor
from tqdm.auto import trange

from . import accel


if TYPE_CHECKING:
    from .backends.render_planning import GuidancePlan, RuntimeAdapterWindow

def flux_time_shift(mu: float, sigma: float, t):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


class FlowModelSampling:
    """Flux-style constant prediction with shifted timesteps; each model
    declares its own ``shift``."""

    def __init__(self, shift: float, timesteps: int = 10000):
        self.shift = shift
        self.sigmas = self.sigma((torch.arange(1, timesteps + 1, 1) / timesteps))

    @property
    def sigma_min(self) -> Tensor:
        return self.sigmas[0]

    @property
    def sigma_max(self) -> Tensor:
        return self.sigmas[-1]

    def timestep(self, sigma):
        return sigma

    def sigma(self, timestep):
        return flux_time_shift(self.shift, 1.0, timestep)

    def percent_to_sigma(self, percent: float) -> float:
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return self.sigma(1.0 - percent)

    @staticmethod
    def calculate_denoised(sigma, model_output, model_input):
        sigma = sigma.view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        return model_input - model_output * sigma

    @staticmethod
    def noise_scaling(sigma, noise, latent_image):
        sigma = sigma.view(sigma.shape[:1] + (1,) * (noise.ndim - 1))
        return sigma * noise + (1.0 - sigma) * latent_image

    @staticmethod
    def inverse_noise_scaling(sigma, latent):
        sigma = sigma.view(sigma.shape[:1] + (1,) * (latent.ndim - 1))
        return latent / (1.0 - sigma)


# --- schedulers ---------------------------------------------------------------------

def normal_scheduler(
    model_sampling: FlowModelSampling,
    steps: int,
    sgm: bool = False,
) -> Tensor:
    s = model_sampling
    start = s.timestep(s.sigma_max)
    end = s.timestep(s.sigma_min)

    append_zero = True
    if sgm:
        timesteps = torch.linspace(start, end, steps + 1)[:-1]
    else:
        if math.isclose(float(s.sigma(end)), 0, abs_tol=0.00001):
            steps += 1
            append_zero = False
        timesteps = torch.linspace(start, end, steps)

    sigs = [float(s.sigma(timesteps[x])) for x in range(len(timesteps))]
    if append_zero:
        sigs += [0.0]
    return torch.FloatTensor(sigs)


def simple_scheduler(
    model_sampling: FlowModelSampling,
    steps: int,
) -> Tensor:
    s = model_sampling
    sigs = []
    ss = len(s.sigmas) / steps
    for x in range(steps):
        sigs += [float(s.sigmas[-(1 + int(x * ss))])]
    sigs += [0.0]
    return torch.FloatTensor(sigs)


def beta_scheduler(model_sampling: FlowModelSampling, steps: int,
                   alpha: float = 0.6, beta: float = 0.6) -> Tensor:
    """Beta-distribution scheduler from arXiv:2407.12173."""
    import numpy as np
    from scipy.stats import beta as beta_distribution

    total_timesteps = len(model_sampling.sigmas) - 1
    timesteps = 1 - np.linspace(0, 1, steps, endpoint=False)
    timesteps = np.rint(
        beta_distribution.ppf(timesteps, alpha, beta) * total_timesteps
    )

    sigmas = []
    last_timestep = -1
    for timestep in timesteps:
        if timestep != last_timestep:
            sigmas.append(float(model_sampling.sigmas[int(timestep)]))
        last_timestep = timestep
    sigmas.append(0.0)
    return torch.FloatTensor(sigmas)


SCHEDULERS = {
    "sgm_uniform": lambda ms, steps: normal_scheduler(ms, steps, sgm=True),
    "normal": lambda ms, steps: normal_scheduler(ms, steps),
    "simple": simple_scheduler,
    "beta": beta_scheduler,
}


def calculate_sigmas(model_sampling: FlowModelSampling, scheduler: str, steps: int,
                     denoise: float | None = None) -> Tensor:
    """Calculate a schedule, including partial-denoise sigma slicing."""
    if scheduler not in SCHEDULERS:
        raise ValueError(f"unsupported scheduler {scheduler!r}")
    return executed_sigmas(lambda count: SCHEDULERS[scheduler](model_sampling, count), steps, denoise)


def executed_sigmas(schedule: Callable[[int], Tensor], steps: int, denoise: float | None) -> Tensor:
    """The sigmas of a partial denoise that runs exactly ``steps`` steps: the
    ``schedule`` stretched to ``steps / denoise`` steps, of which the last
    ``steps`` run. Every backend's refine uses this, so a refine step count
    means the same work on every model."""
    if denoise is None or denoise > 0.9999:
        return schedule(steps)
    if denoise <= 0.0:
        return torch.FloatTensor([])
    return schedule(int(steps / denoise))[-(steps + 1):]


# --- noise --------------------------------------------------------------------------

def item_seed(seed: int, index: int) -> int:
    """Seed of batch item ``index``: every image in a batch equals the single
    image rendered with its own seed, so each one can be reproduced alone."""
    return seed if index == 0 else (seed + index) % (1 << 64)


def per_item(batch: int, seed: int, render: Callable[[int, int], Tensor]) -> Tensor:
    """Render a batch one image per run: ``render(index, seed)`` gets each
    item's index and :func:`item_seed`, so every image equals the single
    render of its own seed (a batch-1 graph rounds like a single render)."""
    return torch.cat([render(index, item_seed(seed, index)) for index in range(batch)])


def cfg_combine(positive: Tensor, negative: Tensor, scale: float) -> Tensor:
    """Classifier-free guidance: the negative prediction moved ``scale``
    times the way to the positive one."""
    return negative + scale * (positive - negative)


def step_bounds(sigmas: Tensor, start: int, end: int) -> tuple[float | None, float | None]:
    """``(high, low)`` sigma bounds of executed steps ``start`` up to ``end``
    of ``sigmas``: a denoiser call at sigma ``s`` is inside when
    ``low < s <= high`` (``None`` leaves that side open). Step ``k`` spans
    ``(sigmas[k + 1], sigmas[k]]``, so a window counts steps, not denoiser
    calls, however many evaluations a sampler makes inside a step."""
    steps = len(sigmas) - 1
    high = float(sigmas[start]) if start > 0 else None
    low = float(sigmas[end]) if end < steps else None
    return high, low


def guided_steps(sigmas: Tensor, cutoff: float) -> tuple[float | None, float | None]:
    """:func:`step_bounds` of the first ``cutoff`` share of the executed
    steps (at least one): the steps a CFG cutoff keeps guided."""
    steps = max(1, len(sigmas) - 1)
    return step_bounds(sigmas, 0, min(steps, max(1, math.ceil(steps * cutoff))))


def within_step_bounds(sigma: Tensor, bounds: tuple[float | None, float | None]) -> bool:
    """Whether a denoiser call at ``sigma`` falls inside :func:`step_bounds`."""
    value = float(sigma.reshape(-1)[0])
    high, low = bounds
    return (high is None or value <= high) and (low is None or value > low)


Denoiser = Callable[[Tensor, Tensor], Tensor]


def guided(
    positive: Denoiser, negative: Denoiser | None, guidance: GuidancePlan, sigmas: Tensor,
) -> Denoiser:
    """The denoiser ``guidance`` composes over ``sigmas``: CFG at its scale
    over its ``cutoff`` share of the steps, or ``early_negative`` guidance
    (CFG at 1 + its negative strength) over its first ``negative_steps``;
    the positive prediction alone on every other step."""
    if not guidance.uses_negative:
        return positive
    if negative is None:
        raise ValueError("guided sampling requires negative conditioning")
    if guidance.mode == "cfg":
        scale, window = guidance.scale, guided_steps(sigmas, guidance.cutoff)
    elif guidance.mode == "early_negative":
        scale = 1 + guidance.negative_strength
        window = step_bounds(sigmas, 0, min(guidance.negative_steps, len(sigmas) - 1))
    else:
        raise ValueError(f"unsupported guidance mode {guidance.mode!r}")

    def denoise(x: Tensor, sigma: Tensor) -> Tensor:
        prediction = positive(x, sigma)
        if not within_step_bounds(sigma, window):
            return prediction
        return cfg_combine(prediction, negative(x, sigma), scale)

    return denoise


@contextmanager
def gated_adapters(
    denoise: Callable[[Tensor, Tensor], Tensor],
    gates: Mapping[str, Tensor],
    windows: Sequence[RuntimeAdapterWindow],
    sigmas: Tensor,
) -> Iterator[Callable[[Tensor, Tensor], Tensor]]:
    """``denoise`` with each runtime adapter's gate (adapter ID -> 0-dim
    tensor the adapter is scaled by) open only inside its step ``windows`` of
    ``sigmas``. Gates switch on the device, without a host sync, and every
    gate is closed before and after sampling."""
    steps = len(sigmas) - 1
    bounds: dict[str, list[tuple[float | None, float | None]]] = {}
    for window in windows:
        if window.adapter_id not in gates:
            raise ValueError(f"runtime adapter {window.adapter_id!r} is not loaded")
        if not 0 <= window.start_step < window.end_step <= steps:
            raise ValueError(
                f"runtime adapter {window.adapter_id!r} has invalid "
                f"step window {window.start_step}:{window.end_step}"
            )
        bounds.setdefault(window.adapter_id, []).append(step_bounds(sigmas, window.start_step, window.end_step))

    def gated(x: Tensor, sigma: Tensor) -> Tensor:
        value = sigma.flatten()[0]
        for adapter_id, gate in gates.items():
            active = torch.zeros((), dtype=torch.bool, device=value.device)
            for high, low in bounds.get(adapter_id, ()):
                inside = torch.ones_like(active)
                if high is not None:
                    inside.logical_and_(value <= high)
                if low is not None:
                    inside.logical_and_(value > low)
                active.logical_or_(inside)
            gate.copy_(active.to(dtype=gate.dtype, device=gate.device))
        return denoise(x, sigma)

    for gate in gates.values():
        gate.zero_()
    try:
        yield gated
    finally:
        for gate in gates.values():
            gate.zero_()


def batch_item(value: Tensor | None, index: int, batch: int) -> Tensor | None:
    """Item ``index`` of a batch-sized tensor, for rendering a batch one
    image at a time; tensors shared by every item pass through."""
    if value is not None and batch > 1 and value.shape[0] == batch:
        return value[index : index + 1]
    return value


def seeded_noise(shape: Sequence[int], seed: int) -> Tensor:
    """Deterministic CPU float32 noise; batch item ``i`` is drawn from ``seed + i``."""
    item_shape = (1, *shape[1:])
    return torch.cat([
        torch.randn(
            item_shape, dtype=torch.float32,
            generator=torch.Generator("cpu").manual_seed(item_seed(seed, index)),
        )
        for index in range(shape[0])
    ])


class StepState(Protocol):
    """State a denoiser call may change for the calls after it (a cache of
    the prompt's attention prefix, say)."""

    def checkpoint(self) -> Any: ...

    def restore(self, saved: Any) -> None: ...


_STEP_STATE: ContextVar[tuple[StepState, ...]] = ContextVar("sampling_step_state", default=())


@contextmanager
def step_state(state: StepState) -> Iterator[StepState]:
    """Register ``state`` for the sampling inside: a denoiser call that
    compiled graphs runs again from the state it started with (see
    :func:`sample`), as the same call does in a process that compiled them
    before."""
    token = _STEP_STATE.set((*_STEP_STATE.get(), state))
    try:
        yield state
    finally:
        _STEP_STATE.reset(token)


def start_latent(init_latent: Tensor | None, index: int, noise: Tensor) -> Tensor:
    """Batch item ``index``'s starting latent as float32 beside ``noise``:
    its init latent for a partial denoise, else zeros."""
    if init_latent is None:
        return torch.zeros_like(noise)
    return init_latent[index : index + 1].to(device=noise.device, dtype=torch.float32)


def sample_items(
    batch: int,
    seed: int,
    item_shape: Sequence[int],
    *,
    device: Any,
    sigmas: Tensor,
    sampler_name: str,
    model_sampling: FlowModelSampling,
    denoiser: Callable[[int, Tensor], AbstractContextManager[Denoiser]],
    init_latent: Tensor | None = None,
    start: Callable[[Tensor | None, int, Tensor], Tensor] = start_latent,
) -> Tensor:
    """Sample ``batch`` images one run each (:func:`per_item`), as every
    model renders: item ``i`` draws ``item_shape`` noise from its own seed,
    starts from ``start(init_latent, i, noise)`` and samples with the
    denoiser ``denoiser(i, start_latent)`` enters. The denoiser's context
    stays open for the whole run, so a model registers its step state there
    (:func:`step_state`) or opens adapter gates (:func:`gated_adapters`)."""

    def render(index: int, seed_of_item: int) -> Tensor:
        noise = seeded_noise(item_shape, seed_of_item).to(device)
        latent_image = start(init_latent, index, noise)
        with denoiser(index, latent_image) as velocity:
            return sample(
                velocity, noise, latent_image, sigmas, sampler_name, model_sampling, seed=seed_of_item,
            )

    return per_item(batch, seed, render)


def shared_denoiser(velocity_for: Callable[[int], Denoiser]) -> Callable[[int, Tensor], AbstractContextManager[Denoiser]]:
    """A :func:`sample_items` denoiser that needs no context: item ``i``
    samples with ``velocity_for(i)``."""
    return lambda index, _latent: nullcontext(velocity_for(index))


def default_noise_sampler(x: Tensor, seed: int | None = None):
    if seed is None:
        return lambda sigma, sigma_next: torch.randn(
            x.size(), dtype=x.dtype, layout=x.layout, device=x.device
        )
    if x.device == torch.device("cpu"):
        seed += 1
    generators = [
        torch.Generator(device=x.device).manual_seed(item_seed(seed, index) % (1 << 64))
        for index in range(x.shape[0])
    ]
    item_shape = (1, *x.shape[1:])
    return lambda sigma, sigma_next: torch.cat([
        torch.randn(
            item_shape, dtype=x.dtype, layout=x.layout, device=x.device, generator=generator
        )
        for generator in generators
    ])


class _BrownianTreeNoiseSampler:
    """Seeded Brownian increments kept on the latent device."""

    def __init__(
        self,
        x: Tensor,
        sigma_min: Tensor,
        sigma_max: Tensor,
        seed: int | None,
    ):
        start = sigma_min.detach().to(
            device=x.device, dtype=torch.float32
        )
        end = sigma_max.detach().to(
            device=x.device, dtype=torch.float32
        )
        if seed is None:
            seed = int(torch.randint(0, 2**63 - 1, ()).item())
        # One tree per batch item, seeded like the item's initial noise.
        self._trees = [
            torchsde.BrownianTree(
                start,
                torch.zeros_like(x[index : index + 1]),
                end,
                entropy=item_seed(seed, index),
            )
            for index in range(x.shape[0])
        ]

    def __call__(self, sigma: Tensor, sigma_next: Tensor) -> Tensor:
        start = sigma.to(dtype=torch.float32)
        end = sigma_next.to(dtype=torch.float32)
        sign = 1.0
        if float(start.detach()) > float(end.detach()):
            start, end = end, start
            sign = -1.0
        increment = torch.cat([tree(start, end) for tree in self._trees])
        return increment * sign / (end - start).abs().sqrt()


# --- samplers -----------------------------------------------------------------------


def _zero_step_flags(
    sigmas: Tensor,
    zero_steps: tuple[bool, ...] | None,
) -> tuple[bool, ...]:
    if zero_steps is not None:
        return zero_steps
    return tuple(value == 0.0 for value in sigmas[1:].detach().cpu().tolist())


def _offset_first_flow_sigma(
    sigmas: Tensor,
    model_sampling: FlowModelSampling,
) -> Tensor:
    adjusted = sigmas.clone()
    adjusted[0] = torch.where(
        adjusted[0] >= 1.0,
        adjusted.new_tensor(model_sampling.percent_to_sigma(1e-4)),
        adjusted[0],
    )
    return adjusted


def _flow_lambda(sigma: Tensor) -> Tensor:
    return torch.logit(sigma).neg()


def _flow_sigma(lambda_value: Tensor) -> Tensor:
    return lambda_value.neg().sigmoid()


def _ancestral_step(
    sigma_from: Tensor,
    sigma_to: Tensor,
    eta: float,
) -> tuple[Tensor, Tensor]:
    if eta <= 0:
        return sigma_to, sigma_to.new_zeros(())
    sigma_up = torch.minimum(
        sigma_to,
        eta
        * (
            sigma_to.square()
            * (sigma_from.square() - sigma_to.square())
            / sigma_from.square()
        ).clamp_min(0).sqrt(),
    )
    return (sigma_to.square() - sigma_up.square()).clamp_min(0).sqrt(), sigma_up


def _flow_ancestral_step(
    sigma: Tensor,
    sigma_next: Tensor,
    eta: float,
) -> tuple[Tensor, Tensor, Tensor]:
    ratio = 1 + (sigma_next / sigma - 1) * eta
    sigma_down = sigma_next * ratio
    alpha_next = 1 - sigma_next
    alpha_down = 1 - sigma_down
    noise = (
        sigma_next.square()
        - sigma_down.square() * alpha_next.square() / alpha_down.square()
    ).clamp_min(0).sqrt()
    return sigma_down, alpha_next / alpha_down, noise


def _phi_2_times_h(value: Tensor) -> Tensor:
    regular = (torch.expm1(value) - value) / value
    series = value / 2 + value.square() / 6
    return torch.where(value.abs() < 1e-4, series, regular)


def _denoise_step(model: Denoiser, x: Tensor, sigma: Tensor, s_in: Tensor, i: int, callback) -> Tensor:
    """Step ``i``'s denoised estimate of ``x`` at ``sigma``, reported to ``callback``."""
    denoised = model(x, sigma * s_in)
    if callback is not None:
        callback(i, sigma, denoised)
    return denoised


@torch.no_grad()
def sample_euler_ancestral_rf(model: Denoiser, x: Tensor, sigmas: Tensor, seed: int | None = None,
                              eta: float = 1.0, s_noise: float = 1.0, disable: bool = False,
                              callback=None, zero_steps: tuple[bool, ...] | None = None,
                              **kwargs) -> Tensor:
    """Euler ancestral sampler for rectified-flow models."""
    noise_sampler = default_noise_sampler(x, seed=seed)
    s_in = x.new_ones([x.shape[0]])
    if zero_steps is None:
        zero_steps = tuple(value == 0.0 for value in sigmas[1:].detach().cpu().tolist())
    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = _denoise_step(model, x, sigmas[i], s_in, i, callback)
        if zero_steps[i]:
            x = denoised
        else:
            downstep_ratio = 1 + (sigmas[i + 1] / sigmas[i] - 1) * eta
            sigma_down = sigmas[i + 1] * downstep_ratio
            alpha_ip1 = 1 - sigmas[i + 1]
            alpha_down = 1 - sigma_down
            renoise_coeff = (sigmas[i + 1] ** 2 - sigma_down ** 2 * alpha_ip1 ** 2 / alpha_down ** 2) ** 0.5
            sigma_down_i_ratio = sigma_down / sigmas[i]
            x = sigma_down_i_ratio * x + (1 - sigma_down_i_ratio) * denoised
            if eta > 0:
                x = (alpha_ip1 / alpha_down) * x + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * renoise_coeff
    return x


@torch.no_grad()
def sample_euler(model: Denoiser, x: Tensor, sigmas: Tensor, seed: int | None = None,
                 disable: bool = False, callback=None, **kwargs) -> Tensor:
    """Deterministic Euler sampler."""
    s_in = x.new_ones([x.shape[0]])
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma_hat = sigmas[i]
        denoised = _denoise_step(model, x, sigma_hat, s_in, i, callback)
        d = (x - denoised) / sigma_hat.view(*([1] * x.ndim))
        dt = sigmas[i + 1] - sigma_hat
        x = x + d * dt
    return x


@torch.no_grad()
def sample_heun(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    **kwargs,
) -> Tensor:
    """Second-order Heun solver with an Euler final step."""
    del seed, kwargs
    s_in = x.new_ones([x.shape[0]])
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        derivative = (x - denoised) / sigma
        dt = sigmas[i + 1] - sigma
        if zero_steps[i]:
            x = x + derivative * dt
            continue
        predicted = x + derivative * dt
        denoised_next = model(predicted, sigmas[i + 1] * s_in)
        derivative_next = (predicted - denoised_next) / sigmas[i + 1]
        x = x + (derivative + derivative_next) * (dt / 2)
    return x


@torch.no_grad()
def sample_heunpp2(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    disable: bool = False,
    callback=None,
    **kwargs,
) -> Tensor:
    """Deterministic Heun++ 2 three-evaluation solver."""
    del seed, kwargs
    s_in = x.new_ones([x.shape[0]])
    step_count = len(sigmas) - 1
    sigma_start = sigmas[0]

    for i in trange(step_count, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        derivative = (x - denoised) / sigma
        dt = sigmas[i + 1] - sigma

        if i == step_count - 1:
            x = x + derivative * dt
            continue

        x_2 = x + derivative * dt
        denoised_2 = model(x_2, sigmas[i + 1] * s_in)
        derivative_2 = (x_2 - denoised_2) / sigmas[i + 1]

        if i == step_count - 2:
            weight_2 = sigmas[i + 1] / (2 * sigma_start)
            derivative_prime = (
                derivative * (1 - weight_2)
                + derivative_2 * weight_2
            )
        else:
            dt_2 = sigmas[i + 2] - sigmas[i + 1]
            x_3 = x_2 + derivative_2 * dt_2
            denoised_3 = model(x_3, sigmas[i + 2] * s_in)
            derivative_3 = (x_3 - denoised_3) / sigmas[i + 2]
            weight_2 = sigmas[i + 1] / (3 * sigma_start)
            weight_3 = sigmas[i + 2] / (3 * sigma_start)
            derivative_prime = (
                derivative * (1 - weight_2 - weight_3)
                + derivative_2 * weight_2
                + derivative_3 * weight_3
            )
        x = x + derivative_prime * dt
    return x


@torch.no_grad()
def sample_exp_heun_2_x0(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    model_sampling: FlowModelSampling | None = None,
    **kwargs,
) -> Tensor:
    """Exponential Heun method in data prediction and log-SNR time."""
    del seed, kwargs
    if model_sampling is None:
        raise ValueError("exp_heun_2_x0 requires model_sampling")
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    sigmas = _offset_first_flow_sigma(sigmas, model_sampling)
    s_in = x.new_ones([x.shape[0]])
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        if zero_steps[i]:
            x = denoised
            continue

        sigma_next = sigmas[i + 1]
        lambda_start = _flow_lambda(sigma)
        lambda_end = _flow_lambda(sigma_next)
        h = lambda_end - lambda_start
        alpha_next = 1 - sigma_next
        predicted = (
            sigma_next / sigma * x
            - alpha_next * torch.expm1(-h) * denoised
        )
        denoised_next = model(predicted, sigma_next * s_in)
        b2 = _phi_2_times_h(-h)
        b1 = torch.expm1(-h) - b2
        x = (
            sigma_next / sigma * x
            - alpha_next * (b1 * denoised + b2 * denoised_next)
        )
    return x


@torch.no_grad()
def sample_dpm_2_ancestral(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    eta: float = 1.0,
    s_noise: float = 1.0,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    **kwargs,
) -> Tensor:
    """Second-order ancestral DPM solver specialized for flow sigmas."""
    del kwargs
    noise_sampler = default_noise_sampler(x, seed=seed)
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    s_in = x.new_ones([x.shape[0]])
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        if zero_steps[i]:
            x = denoised
            continue

        sigma_down, alpha_ratio, noise_scale = _flow_ancestral_step(
            sigma, sigmas[i + 1], eta
        )
        derivative = (x - denoised) / sigma
        sigma_mid = sigma.log().lerp(sigma_down.log(), 0.5).exp()
        predicted = x + derivative * (sigma_mid - sigma)
        denoised_mid = model(predicted, sigma_mid * s_in)
        derivative_mid = (predicted - denoised_mid) / sigma_mid
        x = x + derivative_mid * (sigma_down - sigma)
        if eta > 0:
            x = (
                alpha_ratio * x
                + noise_sampler(sigma, sigmas[i + 1])
                * s_noise
                * noise_scale
            )
    return x


@torch.no_grad()
def sample_dpmpp_2s_ancestral(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    eta: float = 1.0,
    s_noise: float = 1.0,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    **kwargs,
) -> Tensor:
    """Two-stage ancestral DPM-Solver++ specialized for flow sigmas."""
    del kwargs
    noise_sampler = default_noise_sampler(x, seed=seed)
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    # Read once, so no step waits on the device for a sigma.
    host_sigmas = sigmas.tolist()
    s_in = x.new_ones([x.shape[0]])
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        if zero_steps[i]:
            x = denoised
            continue

        sigma_down, alpha_ratio, noise_scale = _flow_ancestral_step(
            sigma, sigmas[i + 1], eta
        )
        if host_sigmas[i] >= 1.0:
            sigma_mid = sigma.new_tensor(0.9999)
        else:
            lambda_start = _flow_lambda(sigma)
            lambda_end = _flow_lambda(sigma_down)
            sigma_mid = _flow_sigma(
                torch.lerp(lambda_start, lambda_end, 0.5)
            )
        ratio_mid = sigma_mid / sigma
        predicted = ratio_mid * x + (1 - ratio_mid) * denoised
        denoised_mid = model(predicted, sigma_mid * s_in)
        ratio_down = sigma_down / sigma
        x = ratio_down * x + (1 - ratio_down) * denoised_mid
        if eta > 0:
            x = (
                alpha_ratio * x
                + noise_sampler(sigma, sigmas[i + 1])
                * s_noise
                * noise_scale
            )
    return x


@torch.no_grad()
def sample_res_multistep(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    **kwargs,
) -> Tensor:
    """Deterministic second-order residual multistep solver."""
    del seed, kwargs
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    s_in = x.new_ones([x.shape[0]])
    previous_sigma = None
    previous_denoised = None
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        sigma_next = sigmas[i + 1]
        if zero_steps[i]:
            x = denoised
        elif previous_denoised is None:
            x = x + (x - denoised) / sigma * (sigma_next - sigma)
        else:
            time = -sigma.log()
            previous_time = -sigmas[i - 1].log()
            previous_down_time = -previous_sigma.log()
            next_time = -sigma_next.log()
            h = next_time - time
            c2 = (previous_time - previous_down_time) / h
            phi1 = torch.expm1(-h) / -h
            phi2 = (phi1 - 1) / -h
            b1 = torch.nan_to_num(phi1 - phi2 / c2)
            b2 = torch.nan_to_num(phi2 / c2)
            x = (
                torch.exp(-h) * x
                + h * (b1 * denoised + b2 * previous_denoised)
            )
        previous_denoised = denoised
        previous_sigma = sigma_next
    return x


@torch.no_grad()
def sample_dpmpp_sde_gpu(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    eta: float = 1.0,
    s_noise: float = 1.0,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    model_sampling: FlowModelSampling | None = None,
    **kwargs,
) -> Tensor:
    """Two-stage stochastic DPM-Solver++ with device-local Brownian noise."""
    del kwargs
    if model_sampling is None:
        raise ValueError("dpmpp_sde_gpu requires model_sampling")
    if len(sigmas) <= 1:
        return x
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    positive = sigmas[sigmas > 0]
    noise_sampler = _BrownianTreeNoiseSampler(
        x, positive.min(), positive.max(), seed
    )
    sigmas = _offset_first_flow_sigma(sigmas, model_sampling)
    s_in = x.new_ones([x.shape[0]])
    r = 0.5
    fac = 1 / (2 * r)

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        denoised = _denoise_step(model, x, sigma, s_in, i, callback)
        if zero_steps[i]:
            x = denoised
            continue

        sigma_next = sigmas[i + 1]
        lambda_start = _flow_lambda(sigma)
        lambda_end = _flow_lambda(sigma_next)
        h = lambda_end - lambda_start
        lambda_mid = lambda_start + r * h
        sigma_mid = _flow_sigma(lambda_mid)
        alpha_start = 1 - sigma
        alpha_mid = 1 - sigma_mid
        alpha_next = 1 - sigma_next

        effective_start = torch.exp(-lambda_start)
        effective_mid = torch.exp(-lambda_mid)
        sigma_down, sigma_up = _ancestral_step(
            effective_start, effective_mid, eta
        )
        adjusted_mid = -sigma_down.log()
        adjusted_h = adjusted_mid - lambda_start
        predicted = (
            alpha_mid / alpha_start * torch.exp(-adjusted_h) * x
            - alpha_mid * torch.expm1(-adjusted_h) * denoised
        )
        if eta > 0 and s_noise > 0:
            predicted = (
                predicted
                + alpha_mid
                * noise_sampler(sigma, sigma_mid)
                * s_noise
                * sigma_up
            )
        denoised_mid = model(predicted, sigma_mid * s_in)

        effective_next = torch.exp(-lambda_end)
        sigma_down, sigma_up = _ancestral_step(
            effective_start, effective_next, eta
        )
        adjusted_end = -sigma_down.log()
        adjusted_h = adjusted_end - lambda_start
        denoised_mix = (1 - fac) * denoised + fac * denoised_mid
        x = (
            alpha_next / alpha_start * torch.exp(-adjusted_h) * x
            - alpha_next * torch.expm1(-adjusted_h) * denoised_mix
        )
        if eta > 0 and s_noise > 0:
            x = (
                x
                + alpha_next
                * noise_sampler(sigma, sigma_next)
                * s_noise
                * sigma_up
            )
    return x


def _sa_coefficients(
    sigma_next: Tensor,
    lambdas: Tensor,
    lambda_start: Tensor,
    lambda_end: Tensor,
    tau: float,
) -> Tensor:
    order = lambdas.shape[0]
    tau_multiplier = 1 + tau**2
    h = lambda_end - lambda_start
    powers = torch.arange(order, dtype=lambdas.dtype, device=lambdas.device)
    products = (
        lambda_end**powers
        - lambda_start**powers * torch.exp(-tau_multiplier * h)
    )
    depths = powers.unsqueeze(1) - powers.unsqueeze(0)
    coefficients = (
        (powers + 1).lgamma().unsqueeze(1)
        - (powers + 1).lgamma().unsqueeze(0)
    )
    if tau > 0:
        coefficients = coefficients - depths * math.log(tau_multiplier)
    signs = torch.where(depths.remainder(2) == 0, 1.0, -1.0)
    integrals = (coefficients.exp() * signs).tril() @ products
    vandermonde = torch.vander(lambdas, order, increasing=True).T
    return sigma_next * lambda_end.exp() * torch.linalg.solve(
        vandermonde, integrals
    )


@torch.no_grad()
def sample_sa_solver_pece(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    s_noise: float = 1.0,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    model_sampling: FlowModelSampling | None = None,
    predictor_order: int = 3,
    corrector_order: int = 4,
    **kwargs,
) -> Tensor:
    """Stochastic Adams predictor-evaluate-correct-evaluate solver."""
    del kwargs
    if model_sampling is None:
        raise ValueError("sa_solver_pece requires model_sampling")
    if len(sigmas) <= 1:
        return x
    zero_steps = _zero_step_flags(sigmas, zero_steps)
    sigmas = _offset_first_flow_sigma(sigmas, model_sampling)
    lambdas = _flow_lambda(sigmas)
    noise_sampler = default_noise_sampler(x, seed=seed)
    s_in = x.new_ones([x.shape[0]])
    tau_start = model_sampling.percent_to_sigma(0.2)
    tau_end = model_sampling.percent_to_sigma(0.8)
    maximum_order = max(predictor_order, corrector_order)
    predicted = x
    previous_h = x.new_zeros(())
    previous_tau = 0.0
    previous_noise: Tensor | float = 0.0
    predictions: list[Tensor] = []
    # Read once, so no step waits on the device for a sigma.
    host_sigmas = sigmas.tolist()
    lower_order_to_end = host_sigmas[-1] == 0.0
    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = _denoise_step(model, predicted, sigmas[i], s_in, i, callback)
        predictions.append(denoised)
        predictions = predictions[-maximum_order:]
        predictor_used = min(predictor_order, len(predictions))
        corrector_used = 0 if i == 0 else min(
            corrector_order, len(predictions)
        )
        if lower_order_to_end:
            predictor_used = min(
                predictor_used, len(sigmas) - 2 - i
            )
            corrector_used = min(
                corrector_used, len(sigmas) - 1 - i
            )

        if corrector_used == 0:
            x = predicted
        else:
            current_lambdas = lambdas[
                i - corrector_used + 1:i + 1
            ]
            coefficients = _sa_coefficients(
                sigmas[i],
                current_lambdas,
                lambdas[i - 1],
                lambdas[i],
                previous_tau,
            )
            matrix = torch.stack(
                predictions[-corrector_used:], dim=1
            )
            correction = torch.tensordot(
                matrix, coefficients, dims=([1], [0])
            )
            x = (
                sigmas[i] / sigmas[i - 1]
                * torch.exp(-(previous_tau**2) * previous_h)
                * x
                + correction
            )
            if previous_tau > 0 and s_noise > 0:
                x = x + previous_noise
            denoised = model(x, sigmas[i] * s_in)
            predictions[-1] = denoised

        if zero_steps[i]:
            predicted = denoised
            continue

        sigma_next = sigmas[i + 1]
        sigma_value = host_sigmas[i + 1]
        tau = 1.0 if tau_start >= sigma_value >= tau_end else 0.0
        current_lambdas = lambdas[
            i - predictor_used + 1:i + 1
        ]
        coefficients = _sa_coefficients(
            sigma_next,
            current_lambdas,
            lambdas[i],
            lambdas[i + 1],
            tau,
        )
        matrix = torch.stack(predictions[-predictor_used:], dim=1)
        prediction = torch.tensordot(
            matrix, coefficients, dims=([1], [0])
        )
        h = lambdas[i + 1] - lambdas[i]
        predicted = (
            sigma_next / sigmas[i]
            * torch.exp(-(tau**2) * h)
            * x
            + prediction
        )
        if tau > 0 and s_noise > 0:
            previous_noise = (
                noise_sampler(sigmas[i], sigma_next)
                * sigma_next
                * torch.expm1(-2 * tau**2 * h).neg().sqrt()
                * s_noise
            )
            predicted = predicted + previous_noise
        else:
            previous_noise = 0.0
        previous_h = h
        previous_tau = tau
    return predicted


@torch.no_grad()
def sample_er_sde(
    model: Denoiser,
    x: Tensor,
    sigmas: Tensor,
    seed: int | None = None,
    s_noise: float = 1.0,
    disable: bool = False,
    callback=None,
    zero_steps: tuple[bool, ...] | None = None,
    model_sampling: FlowModelSampling | None = None,
    max_stage: int = 3,
    **kwargs,
) -> Tensor:
    """Extended reverse-time SDE solver for CONST rectified-flow models."""
    if model_sampling is None:
        raise ValueError("ER-SDE requires model_sampling")
    if not 1 <= max_stage <= 3:
        raise ValueError("max_stage must be between 1 and 3")

    noise_sampler = default_noise_sampler(x, seed=seed)
    s_in = x.new_ones([x.shape[0]])
    if zero_steps is None:
        zero_steps = tuple(
            value == 0.0
            for value in sigmas[1:].detach().cpu().tolist()
        )

    sigmas = sigmas.clone()
    sigmas[0] = torch.where(
        sigmas[0] >= 1.0,
        sigmas.new_tensor(model_sampling.percent_to_sigma(1e-4)),
        sigmas[0],
    )
    half_log_snrs = torch.logit(sigmas).neg()
    er_lambdas = half_log_snrs.neg().exp()

    def noise_scaler(value: Tensor) -> Tensor:
        return value * (value.pow(0.3).exp() + 10.0)

    integration_points = 200.0
    point_indices = torch.arange(
        integration_points,
        dtype=torch.float32,
        device=x.device,
    )
    old_denoised = None
    old_denoised_d = None

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = _denoise_step(model, x, sigmas[i], s_in, i, callback)
        if zero_steps[i]:
            x = denoised
        else:
            er_lambda_s = er_lambdas[i]
            er_lambda_t = er_lambdas[i + 1]
            alpha_s = sigmas[i] / er_lambda_s
            alpha_t = sigmas[i + 1] / er_lambda_t
            alpha_ratio = alpha_t / alpha_s
            noise_ratio = (
                noise_scaler(er_lambda_t) / noise_scaler(er_lambda_s)
            )
            x = (
                alpha_ratio * noise_ratio * x
                + alpha_t * (1 - noise_ratio) * denoised
            )

            stage_used = min(max_stage, i + 1)
            if stage_used >= 2:
                dt = er_lambda_t - er_lambda_s
                lambda_step_size = -dt / integration_points
                lambda_positions = (
                    er_lambda_t + point_indices * lambda_step_size
                )
                scaled_positions = noise_scaler(lambda_positions)
                integral = (
                    torch.sum(1 / scaled_positions) * lambda_step_size
                )
                denoised_d = (
                    (denoised - old_denoised)
                    / (er_lambda_s - er_lambdas[i - 1])
                )
                x = x + alpha_t * (
                    dt + integral * noise_scaler(er_lambda_t)
                ) * denoised_d

                if stage_used >= 3:
                    integral_u = torch.sum(
                        (lambda_positions - er_lambda_s)
                        / scaled_positions
                    ) * lambda_step_size
                    denoised_u = (
                        (denoised_d - old_denoised_d)
                        / ((er_lambda_s - er_lambdas[i - 2]) / 2)
                    )
                    x = x + alpha_t * (
                        dt.square() / 2
                        + integral_u * noise_scaler(er_lambda_t)
                    ) * denoised_u
                old_denoised_d = denoised_d

            if s_noise > 0:
                variance = (
                    er_lambda_t.square()
                    - er_lambda_s.square() * noise_ratio.square()
                )
                x = x + (
                    alpha_t
                    * noise_sampler(sigmas[i], sigmas[i + 1])
                    * s_noise
                    * variance.sqrt().nan_to_num(nan=0.0)
                )
        old_denoised = denoised
    return x


SAMPLERS: dict[str, Callable] = {
    "dpm_2_ancestral": sample_dpm_2_ancestral,
    "dpmpp_2s_ancestral": sample_dpmpp_2s_ancestral,
    "dpmpp_sde_gpu": sample_dpmpp_sde_gpu,
    "er_sde": sample_er_sde,
    "euler_ancestral": sample_euler_ancestral_rf,
    "euler": sample_euler,
    "exp_heun_2_x0": sample_exp_heun_2_x0,
    "heun": sample_heun,
    "heunpp2": sample_heunpp2,
    "res_multistep": sample_res_multistep,
    "sa_solver_pece": sample_sa_solver_pece,
}


# --- driver -------------------------------------------------------------------------

@torch.no_grad()
def sample(
    denoise_fn: Callable[[Tensor, Tensor], Tensor],
    noise: Tensor,
    latent_image: Tensor,
    sigmas: Tensor,
    sampler_name: str,
    model_sampling: FlowModelSampling,
    seed: int | None = None,
    callback=None,
    **sampler_kwargs,
) -> Tensor:
    """Scale noise, execute the selected sampler, and unscale the result.

    ``denoise_fn(x, sigma)`` must return the *model output* (velocity); the CONST
    ``calculate_denoised`` conversion is applied here, exactly like
    ``BaseModel._apply_model``.
    """
    if sampler_name not in SAMPLERS:
        raise ValueError(f"unsupported sampler {sampler_name!r}")
    if len(sigmas) <= 1:
        return latent_image

    device = noise.device
    zero_steps = tuple(value == 0.0 for value in sigmas[1:].tolist())
    sigmas = sigmas.to(device)

    def model_k(x: Tensor, sigma: Tensor) -> Tensor:
        states = _STEP_STATE.get()
        saved = [state.checkpoint() for state in states]
        graphs = accel.compiled_graphs()
        model_output = denoise_fn(x, sigma).float()
        if accel.compiled_graphs() != graphs:
            # Compiled repeated blocks share one cache per code object, and a
            # call that compiled graphs ran its early blocks before the later
            # blocks' graphs existed: once they do, the same input runs
            # differently. Running it again, from the state it started with,
            # uses the settled graphs, so a process's first render matches
            # its later ones.
            for state, checkpoint in zip(states, saved):
                state.restore(checkpoint)
            model_output = denoise_fn(x, sigma).float()
        return model_sampling.calculate_denoised(sigma, model_output, x)

    x = model_sampling.noise_scaling(sigmas[0].unsqueeze(0), noise, latent_image)
    samples = SAMPLERS[sampler_name](
        model_k,
        x,
        sigmas,
        seed=seed,
        disable=True,
        callback=callback,
        zero_steps=zero_steps,
        model_sampling=model_sampling,
        **sampler_kwargs,
    )
    return model_sampling.inverse_noise_scaling(sigmas[-1].unsqueeze(0), samples)


