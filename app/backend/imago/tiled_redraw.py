"""Settings of the tiled-redraw finishing stage.

Every backend redraws through the shared :func:`imago.backends.refine_tiling.redraw`
(see :class:`imago.backends.base.RedrawRequest`): it scales the image by
``upscale_by`` and refines it as the descriptor's ``refine_tiling`` declares,
in one pass when the canvas fits and otherwise in blended tiles; a runtime
supplies only ``refine_frame``.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Tile orders a redraw may request: backends whose refine tiling honours the
#: order follow ``checkerboard`` or ``linear``; ``disabled`` keeps the scaled
#: image without refining it.
TRAVERSALS = ("checkerboard", "linear", "disabled")


@dataclass
class TiledRedrawParams:
    """One redraw's settings; the refine model's preset fills them."""

    upscale_by: float
    steps: int
    sampler_name: str
    scheduler: str
    denoise: float
    seed: int = 0
    cfg: float = 1.0
    #: Tile order (``linear`` or ``checkerboard``) for backends whose refine
    #: tiling honours it.
    order: str = "checkerboard"
