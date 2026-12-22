"""MOSS flow-matching sigma grid (shift 5)."""

import torch

from ...sampling import FlowModelSampling


class MossFlowSampling(FlowModelSampling):
    def __init__(self):
        self.shift = 5.0
        self.sigmas = self.sigma(torch.arange(1, 1001, dtype=torch.float32) / 1000)

    def sigma(self, timestep):
        return self.shift * timestep / (1 + (self.shift - 1) * timestep)
