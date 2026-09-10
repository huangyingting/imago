"""Flow-model schedules, deterministic noise, and Euler samplers."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor
from tqdm.auto import trange


def flux_time_shift(mu: float, sigma: float, t):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


class FlowModelSampling:
    """Flux-style constant prediction with shifted timesteps."""

    def __init__(self, shift: float = 1.15, timesteps: int = 10000):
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
        return flux_time_shift(self.shift, 1.0, 1.0 - percent)

    # --- CONST ---
    @staticmethod
    def calculate_input(sigma, noise):
        return noise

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
    if denoise is None or denoise > 0.9999:
        return SCHEDULERS[scheduler](model_sampling, steps)
    if denoise <= 0.0:
        return torch.FloatTensor([])
    new_steps = int(steps / denoise)
    sigmas = SCHEDULERS[scheduler](model_sampling, new_steps)
    return sigmas[-(steps + 1):]


# --- noise --------------------------------------------------------------------------

def prepare_noise(latent_image: Tensor, seed: int) -> Tensor:
    """Create deterministic CPU float32 noise from a manual seed."""
    generator = torch.manual_seed(seed)
    return torch.randn(
        latent_image.size(), dtype=torch.float32, layout=latent_image.layout,
        generator=generator, device="cpu",
    ).to(dtype=latent_image.dtype)


def default_noise_sampler(x: Tensor, seed: int | None = None):
    if seed is not None:
        if x.device == torch.device("cpu"):
            seed += 1
        generator = torch.Generator(device=x.device)
        generator.manual_seed(seed)
    else:
        generator = None
    return lambda sigma, sigma_next: torch.randn(
        x.size(), dtype=x.dtype, layout=x.layout, device=x.device, generator=generator
    )


# --- samplers -----------------------------------------------------------------------

Denoiser = Callable[[Tensor, Tensor], Tensor]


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
        denoised = model(x, sigmas[i] * s_in)
        if callback is not None:
            callback(i, sigmas[i], denoised)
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
        denoised = model(x, sigma_hat * s_in)
        d = (x - denoised) / sigma_hat.view(*([1] * x.ndim))
        if callback is not None:
            callback(i, sigmas[i], denoised)
        dt = sigmas[i + 1] - sigma_hat
        x = x + d * dt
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
        denoised = model(x, sigma * s_in)
        derivative = (x - denoised) / sigma
        if callback is not None:
            callback(i, sigma, denoised)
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
        denoised = model(x, sigmas[i] * s_in)
        if callback is not None:
            callback(i, sigmas[i], denoised)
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
    "euler_ancestral": sample_euler_ancestral_rf,
    "euler": sample_euler,
    "heunpp2": sample_heunpp2,
    "er_sde": sample_er_sde,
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
    disable_pbar: bool = False,
    callback=None,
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
        model_output = denoise_fn(x, sigma).float()
        return model_sampling.calculate_denoised(sigma, model_output, x)

    x = model_sampling.noise_scaling(sigmas[0].unsqueeze(0), noise, latent_image)
    samples = SAMPLERS[sampler_name](
        model_k,
        x,
        sigmas,
        seed=seed,
        disable=disable_pbar,
        callback=callback,
        zero_steps=zero_steps,
        model_sampling=model_sampling,
    )
    return model_sampling.inverse_noise_scaling(sigmas[-1].unsqueeze(0), samples)


def slice_sigmas(sigmas: Tensor, start_step: int | None, last_step: int | None,
                 force_full_denoise: bool = False) -> Tensor:
    """Execute advanced sampling with optional start and final step bounds."""
    sigmas = sigmas.clone()
    if last_step is not None and last_step < (len(sigmas) - 1):
        sigmas = sigmas[: last_step + 1]
        if force_full_denoise:
            sigmas[-1] = 0
    if start_step is not None:
        if start_step < (len(sigmas) - 1):
            sigmas = sigmas[start_step:]
        else:
            return sigmas[:0]
    return sigmas
