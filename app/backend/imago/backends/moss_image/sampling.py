"""MOSS flow-matching sigmas, at the contract's shift."""

import torch
from torch import Tensor

from ...sampling import FlowModelSampling
from ..moss_image_contract import SHIFT


class MossFlowSampling(FlowModelSampling):
    def __init__(self):
        self.shift = SHIFT
        self.sigmas = self.sigma(torch.arange(1, 1001, dtype=torch.float32) / 1000)

    def sigma(self, timestep):
        return self.shift * timestep / (1 + (self.shift - 1) * timestep)


def moss_sigmas(steps: int, shift: float = SHIFT, total: int = 1000) -> Tensor:
    """Official V2 shifted, nearest-training-grid schedule, followed by zero."""
    if steps < 1 or shift <= 0:
        raise ValueError("MOSS steps and shift must be positive")
    lower = shift / (total + shift - 1)
    values = torch.linspace(1, lower, steps)
    sigmas = shift * values / (1 + (shift - 1) * values)
    training = torch.linspace(1, 1 / total, total).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower_index = (upper - 1).clamp(min=0)
    nearest = torch.where(
        (sigmas - training[lower_index]).abs() <= (training[upper] - sigmas).abs(),
        lower_index, upper,
    )
    return torch.cat((torch.unique_consecutive(training[nearest]), torch.zeros(1)))
