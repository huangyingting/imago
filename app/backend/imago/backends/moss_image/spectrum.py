"""Adaptive Spectral Feature Forecasting (arXiv:2603.01623) and ER-SDE bridge for MOSS.

Clean-room implementation of ridge-regularized Chebyshev + linear hidden-state
forecasting with token-level drift guarding and an ER-SDE solver-space bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class SpectrumConfig:
    warmup_steps: int = 4
    detail_guard_steps: int = 2
    tail_actual_steps: int = 1
    post_guard_horizon_cap: int = 2
    window_size: float = 2.0
    flex_window: float = 0.5
    error_tolerance: float = 0.9
    degree: int = 4
    ridge_lambda: float = 0.1
    blend_weight: float = 0.5
    max_anchors: int = 8
    probe_tokens: int = 384
    ema_alpha: float = 0.12


def _chebyshev_design(u: Tensor, degree: int) -> Tensor:
    """Evaluate Chebyshev polynomials T_0..T_degree at coordinates ``u``."""
    cols = [torch.ones_like(u)]
    if degree >= 1:
        cols.append(u)
    for _ in range(2, degree + 1):
        cols.append(2.0 * u * cols[-1] - cols[-2])
    return torch.stack(cols, dim=-1)


class ChebyshevFeatureForecaster:
    """Predicts DiT penultimate video-token hidden states across denoising steps."""

    def __init__(self, config: SpectrumConfig) -> None:
        self.cfg = config
        self._steps: list[float] = []
        self._states: list[Tensor] = []

    def clear(self) -> None:
        self._steps.clear()
        self._states.clear()

    def __len__(self) -> int:
        return len(self._steps)

    def record(self, step_index: int, hidden: Tensor) -> None:
        self._steps.append(float(step_index))
        self._states.append(hidden.detach())
        while len(self._steps) > self.cfg.max_anchors:
            self._steps.pop(0)
            self._states.pop(0)

    def can_forecast(self) -> bool:
        return len(self._steps) >= 2

    def predict(self, target_step: int) -> Tensor:
        """Extrapolate hidden state at ``target_step`` as a linear combination of anchors."""
        n = len(self._steps)
        if n == 0:
            raise RuntimeError("Spectrum forecaster has no recorded anchors")
        if n == 1:
            return self._states[-1]

        t0, t1 = self._steps[-2], self._steps[-1]
        dt = max(1e-6, t1 - t0)
        lin_alpha = (float(target_step) - t1) / dt
        lin_weights = [0.0] * n
        lin_weights[-2] = -lin_alpha
        lin_weights[-1] = 1.0 + lin_alpha

        if n < 3 or self.cfg.blend_weight >= 1.0:
            weights = lin_weights
        else:
            deg = min(self.cfg.degree, n - 1)
            t_min, t_max = self._steps[0], self._steps[-1]
            span = max(1e-6, t_max - t_min)
            u_hist = torch.tensor(
                [2.0 * (s - t_min) / span - 1.0 for s in self._steps],
                dtype=torch.float64,
            )
            u_tgt = torch.tensor(
                [2.0 * (float(target_step) - t_min) / span - 1.0],
                dtype=torch.float64,
            )
            phi = _chebyshev_design(u_hist, deg)  # (n, d+1)
            phi_t = _chebyshev_design(u_tgt, deg)[0]  # (d+1,)
            reg = torch.tensor(
                [0.0 if k <= 1 else self.cfg.ridge_lambda for k in range(deg + 1)],
                dtype=torch.float64,
            )
            gram = phi.T @ phi + torch.diag(reg)
            # Linear combination weights w = phi_t^T (Phi^T Phi + R)^{-1} Phi^T
            cheb_w = torch.linalg.solve(gram, phi_t) @ phi.T
            w_lin = float(self.cfg.blend_weight)
            w_cheb = 1.0 - w_lin
            weights = [
                w_cheb * float(cheb_w[i].item()) + w_lin * lin_weights[i]
                for i in range(n)
            ]

        out = torch.zeros_like(self._states[-1], dtype=torch.float32)
        for weight, state in zip(weights, self._states):
            if weight != 0.0:
                out.add_(state.float(), alpha=weight)
        return out.to(dtype=self._states[-1].dtype)


class AdaptiveSpectrumSchedule:
    """Adaptive actual/forecast step scheduler with token-drift guard."""

    def __init__(self, total_steps: int, config: SpectrumConfig | None = None, *, er_sde: bool = False) -> None:
        self.total_steps = int(total_steps)
        base = config or SpectrumConfig()
        if er_sde:
            base = SpectrumConfig(
                warmup_steps=base.warmup_steps,
                detail_guard_steps=base.detail_guard_steps,
                tail_actual_steps=base.tail_actual_steps,
                post_guard_horizon_cap=min(base.post_guard_horizon_cap, 2),
                window_size=min(base.window_size, 2.0),
                flex_window=0.0,
                error_tolerance=base.error_tolerance,
                degree=base.degree,
                ridge_lambda=base.ridge_lambda,
                blend_weight=base.blend_weight,
                max_anchors=base.max_anchors,
                probe_tokens=base.probe_tokens,
                ema_alpha=base.ema_alpha,
            )
        self.cfg = base
        self.er_sde = er_sde
        self._window = float(base.window_size)
        self._consecutive_forecasts = 0
        self._cooldown = 0
        self._ema_error: float | None = None
        self._probe_idx: Tensor | None = None
        self.actual_steps = 0
        self.forecast_steps = 0

    def _detail_guard_start(self) -> int:
        return max(self.cfg.warmup_steps, self.total_steps - self.cfg.tail_actual_steps - self.cfg.detail_guard_steps)

    def max_horizon(self, step: int) -> int:
        cap = int(max(1, math.floor(self._window + 1e-6)))
        if step >= self._detail_guard_start():
            cap = min(cap, self.cfg.post_guard_horizon_cap)
        if self.er_sde:
            cap = min(cap, 2)
        return cap

    def is_forecast(self, step: int, *, anchors_ready: bool) -> bool:
        if not anchors_ready:
            return False
        if step < self.cfg.warmup_steps:
            return False
        if step >= self.total_steps - self.cfg.tail_actual_steps:
            return False
        if self._cooldown > 0:
            return False
        return self._consecutive_forecasts < self.max_horizon(step)

    def mark_forecast(self) -> int:
        self._consecutive_forecasts += 1
        self.forecast_steps += 1
        return self._consecutive_forecasts

    def mark_actual(self) -> None:
        self._consecutive_forecasts = 0
        if self._cooldown > 0:
            self._cooldown -= 1
        self.actual_steps += 1

    def observe_drift(self, predicted: Tensor, actual: Tensor) -> float:
        """Compute deterministic 384-token p95/p99 relative L2 drift and update horizon."""
        if predicted.ndim == 4:
            # (B, C, H, W) -> (B, H*W, C)
            pred_tok = predicted.flatten(2).transpose(1, 2).float()
            act_tok = actual.flatten(2).transpose(1, 2).float()
        else:
            pred_tok = predicted.float()
            act_tok = actual.float()
        num_tokens = act_tok.shape[1]
        if self._probe_idx is None or self._probe_idx.device != act_tok.device or int(self._probe_idx.max()) >= num_tokens:
            count = min(self.cfg.probe_tokens, num_tokens)
            self._probe_idx = torch.linspace(0, num_tokens - 1, steps=count, device=act_tok.device).long()
        p = pred_tok[:, self._probe_idx]
        a = act_tok[:, self._probe_idx]
        diff = (p - a).norm(dim=-1)
        denom = a.norm(dim=-1).clamp_min(1e-5)
        rel = (diff / denom).reshape(-1)
        p95 = float(torch.quantile(rel, 0.95).item())
        p99 = float(torch.quantile(rel, 0.99).item())
        err = 0.7 * p95 + 0.3 * p99

        if self._ema_error is None:
            self._ema_error = max(err, 1e-4)
        else:
            tol = self.cfg.error_tolerance
            high = 1.35 * tol * self._ema_error
            med = 1.18 * tol * self._ema_error
            if err > high:
                self._window = max(1.0, self._window - max(0.5, self.cfg.flex_window))
                self._cooldown = 1
            elif err > med:
                self._window = max(1.0, self._window - 0.5 * max(0.5, self.cfg.flex_window))
            elif self.cfg.flex_window > 0:
                self._window = min(
                    self.cfg.window_size + self.cfg.flex_window,
                    self._window + 0.25 * self.cfg.flex_window,
                )
            alpha = self.cfg.ema_alpha
            self._ema_error = (1.0 - alpha) * self._ema_error + alpha * err
        return err


class ErSdeSpectrumBridge:
    """Solver-space causal 2-anchor bridge for ``sample_er_sde`` in ``er_lambda`` coords."""

    def __init__(self, total_steps: int, config: SpectrumConfig | None = None) -> None:
        self.schedule = AdaptiveSpectrumSchedule(total_steps, config, er_sde=True)
        self._anchors: list[tuple[float, Tensor]] = []
        self._pending_forecast: Tensor | None = None

    def should_forecast(self, step: int) -> bool:
        return self.schedule.is_forecast(step, anchors_ready=len(self._anchors) >= 2)

    def forecast(self, step: int, er_lambda: Tensor) -> Tensor:
        del step
        run_idx = self.schedule.mark_forecast()
        lam0, d0 = self._anchors[-2]
        lam1, d1 = self._anchors[-1]
        cur_lam = float(er_lambda.detach().cpu())
        denom = lam1 - lam0
        if abs(denom) < 1e-8:
            out = d1
        else:
            alpha = (cur_lam - lam1) / denom
            max_alpha = 1.0 if run_idx <= 1 else 1.5
            alpha = max(-0.5, min(max_alpha, alpha))
            out = d1 + alpha * (d1 - d0)
        self._pending_forecast = out.detach()
        return out

    def record_actual(self, step: int, er_lambda: Tensor, denoised: Tensor) -> None:
        del step
        self.schedule.mark_actual()
        if self._pending_forecast is not None and len(self._anchors) >= 2:
            lam0, d0 = self._anchors[-2]
            lam1, d1 = self._anchors[-1]
            cur_lam = float(er_lambda.detach().cpu())
            denom = lam1 - lam0
            if abs(denom) >= 1e-8:
                alpha = max(-0.5, min(1.5, (cur_lam - lam1) / denom))
                ref_pred = d1 + alpha * (d1 - d0)
                self.schedule.observe_drift(ref_pred, denoised)
            self._pending_forecast = None
        self._anchors.append((float(er_lambda.detach().cpu()), denoised.detach()))
        if len(self._anchors) > 4:
            self._anchors.pop(0)
