from __future__ import annotations

from dataclasses import dataclass


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class Level:
    width: int
    height: int

    @property
    def rows(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class Geometry:
    valid_width: int
    valid_height: int
    full_width: int
    full_height: int
    levels: tuple[Level, ...]

    @property
    def full_rows(self) -> int:
        return self.full_width * self.full_height

    @property
    def vit_tokens(self) -> int:
        return self.levels[5].rows

    @property
    def padded_vit_tokens(self) -> int:
        return align_up(self.vit_tokens, 64)


def geometry_from_valid(valid_width: int, valid_height: int) -> Geometry:
    if valid_width < 33 or valid_height < 33:
        raise ValueError("each dimension must be at least 33 pixels")
    width = max(320, align_up(valid_width, 64))
    height = max(320, align_up(valid_height, 64))
    levels: list[Level] = []
    w, h = width, height
    for _ in range(6):
        w, h = align_up((w + 1) // 2, 4), align_up((h + 1) // 2, 4)
        levels.append(Level(w, h))
    if levels[0].width % 8 or levels[0].height % 8:
        raise ValueError("unsupported geometry: level 0 is not a whole number of 8-pixel windows")
    return Geometry(valid_width, valid_height, width, height, tuple(levels))


PHASES = ((0, 0), (4, 4), (4, 0), (0, 4))


class WindowPhases:
    def __init__(self) -> None:
        self.counters = [0] * 7

    def take(self, level: int) -> tuple[int, int]:
        value = PHASES[self.counters[level] & 3]
        self.counters[level] += 1
        return value
