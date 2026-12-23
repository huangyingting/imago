"""Build the compact Noto Sans CJK SC subset used by Studio."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from fontTools import subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
OUTPUT = PROJECT_ROOT / "frontend/src/fonts/noto-sans-sc-ui-400.woff2"
OUTPUT_SEMIBOLD = PROJECT_ROOT / "frontend/src/fonts/noto-sans-sc-ui-600.woff2"
SOURCE_SHA256 = (
    "2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b"
)
SOURCE_SHA256_BY_WEIGHT = {
    400: SOURCE_SHA256,
    600: "ca094f6b0001fb048ca39ddd797a0cdb0179e1e55c6561e111c49c3e6a61d7b7",
}
OUTPUT_BY_WEIGHT = {
    400: OUTPUT,
    600: OUTPUT_SEMIBOLD,
}
SOURCE_REVISION = "f8d157532fbfaeda587e826d4cd5b21a49186f7c"
TEXT_SOURCES = (
    (PROJECT_ROOT / "frontend/src", frozenset({".css", ".html", ".ts", ".tsx"})),
    (PROJECT_ROOT / "backend/imago", frozenset({".py"})),
    (PROJECT_ROOT / "backend/imago/workflow_catalog", frozenset({".json"})),
    (
        REPOSITORY_ROOT / "infra/lora-catalog",
        frozenset({".json"}),
    ),
)
CJK_RANGES = (
    (0x2E80, 0x2EFF),
    (0x3000, 0x303F),
    (0x31C0, 0x31EF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
)


def _is_cjk_ui_codepoint(codepoint: int) -> bool:
    return any(start <= codepoint <= end for start, end in CJK_RANGES)


def required_codepoints() -> set[int]:
    """Collect every CJK codepoint shipped to or displayed by Studio."""

    codepoints: set[int] = set()
    for root, suffixes in TEXT_SOURCES:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            text = path.read_text(encoding="utf-8")
            codepoints.update(
                ord(character)
                for character in text
                if _is_cjk_ui_codepoint(ord(character))
            )
    return codepoints


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help=(
            "NotoSansCJKsc-{Regular,Medium}.otf from notofonts/noto-cjk revision "
            f"{SOURCE_REVISION}"
        ),
    )
    parser.add_argument(
        "--weight",
        type=int,
        choices=sorted(SOURCE_SHA256_BY_WEIGHT),
        default=400,
        help="target UI font weight subset to build (400=Regular, 600=Medium)",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    expected_sha256 = SOURCE_SHA256_BY_WEIGHT[args.weight]
    output_path = args.output or OUTPUT_BY_WEIGHT[args.weight]

    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest != expected_sha256:
        parser.error(
            "source font does not match the pinned Noto CJK revision "
            f"(expected SHA-256 {expected_sha256}, got {digest})"
        )

    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features = ["*"]
    options.name_IDs = ["*"]
    options.name_languages = ["*"]
    options.name_legacy = True
    options.notdef_outline = True
    options.recommended_glyphs = True

    font = subset.load_font(str(args.source), options)
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=required_codepoints())
    subsetter.subset(font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset.save_font(font, str(output_path), options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
