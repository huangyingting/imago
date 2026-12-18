"""Comfy-compatible MOSS flow grid for the opt-in two-pass workflow."""

import torch

from ...sampling import FlowModelSampling


class MossFlowSampling(FlowModelSampling):
    def __init__(self):
        self.shift = 5.0
        self.sigmas = self.sigma(torch.arange(1, 1001, dtype=torch.float32) / 1000)

    def sigma(self, timestep):
        return self.shift * timestep / (1 + (self.shift - 1) * timestep)

    def percent_to_sigma(self, percent: float) -> float:
        if percent <= 0:
            return 1.0
        if percent >= 1:
            return 0.0
        return self.sigma(1 - percent)
