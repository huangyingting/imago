from __future__ import annotations


def inverse_tiled_token(token: int) -> int:
    tile, within = token >> 4, token & 15
    return ((tile >> 1) * 4 + (within >> 2)) * 8 + (tile & 1) * 4 + (within & 3)
