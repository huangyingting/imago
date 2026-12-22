"""Settings of the tiled-redraw finishing stage.

Every backend redraws through its own ``redraw`` (see
:class:`imago.backends.base.RedrawRequest`): it scales the image by
``upscale_by`` and refines it as its descriptor's ``refine_tiling`` declares,
in one pass when the canvas fits and otherwise in blended tiles.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TiledRedrawParams:
    upscale_by: float = 2.0
    seed: int = 0
    steps: int = 2
    cfg: float = 1.0
    sampler_name: str = "euler"
    scheduler: str = "simple"
    denoise: float = 0.1
    #: Tile order (``linear`` or ``checkerboard``) for backends whose refine
    #: tiling honours it.
    order: str = "checkerboard"
