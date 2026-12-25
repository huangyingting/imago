"""Generate idle photography prompts from the bundled wildcard templates.

Adapted from ``yang0/wldga`` under the MIT License.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).with_name("idle_prompt_data")


class PromptError(ValueError):
    """Raised when the bundled templates or wildcards are invalid."""


class WildcardCatalog:
    """Load and select values from field-specific text files."""

    def __init__(self, directory: Path, generator: random.Random) -> None:
        self.directory = directory
        self.generator = generator
        self._cache: dict[str, tuple[str, ...]] = {}

    def _load(self, name: str) -> tuple[str, ...]:
        if name in self._cache:
            return self._cache[name]

        path = self.directory / f"{name}.txt"
        values: list[str] = []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise PromptError(f"cannot read wildcard '{name}' from '{path}'") from error
        for line in lines:
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            values.append(value)
        if not values:
            raise PromptError(f"wildcard file '{path}' contains no usable values")

        wildcard = tuple(values)
        self._cache[name] = wildcard
        return wildcard

    def choose(self, name: str) -> str:
        wildcard = self._load(name)
        return self.generator.choice(wildcard)


class TemplatePromptGenerator:
    """Expand the bundled fashion templates without invoking external tools."""

    _wildcard = re.compile(r"__seductive/([a-z][a-z0-9_]*)__")
    _choice = re.compile(r"\{([^{}]+)\}")
    _subject = (
        "A photograph of exactly one beautiful, sexy 28-year-old adult "
        "Chinese woman, the sole subject."
    )

    def __init__(self, directory: Path, seed: int | None = None) -> None:
        self.random = random.Random(seed)
        self.wildcards = WildcardCatalog(directory, self.random)
        try:
            lines = (directory / "prompt.md").read_text(
                encoding="utf-8"
            ).splitlines()
        except OSError as error:
            raise PromptError(f"cannot read prompt templates: {error}") from error
        self.templates = tuple(
            line.strip()
            for line in lines
            if not line.lstrip().startswith(("#", "*", "`"))
            and self._wildcard.search(line)
        )
        if not self.templates:
            raise PromptError("no idle prompt templates found")
        for template in self.templates:
            for name in self._wildcard.findall(template):
                self.wildcards._load(name)

    def _expand(self, template: str) -> str:
        for _attempt in range(32):
            choice = self._choice.search(template)
            if choice:
                options = choice[1].split("|")
                if any(not option.strip() for option in options):
                    raise PromptError("empty idle template choice")
                template = (
                    template[:choice.start()]
                    + self.random.choice(options)
                    + template[choice.end():]
                )
                continue
            if self._wildcard.search(template):
                template = self._wildcard.sub(
                    lambda match: self.wildcards.choose(match[1]),
                    template,
                )
                continue
            if "__" in template or "{" in template or "}" in template:
                raise PromptError("unresolved idle template syntax")
            return " ".join(template.split())
        raise PromptError("idle template expansion exceeded its depth limit")

    def generate(self, count: int) -> Iterator[str]:
        if count < 1:
            raise PromptError("count must be at least 1")
        for _ in range(count):
            prompt = self._expand(self.random.choice(self.templates))
            yield (
                f"{self._subject} {prompt} "
                "Tasteful, non-explicit fashion photography; intimate areas "
                "remain fully covered by opaque clothing. No nudity or other people."
            )


def load_bundled_generator(seed: int | None = None) -> TemplatePromptGenerator:
    return TemplatePromptGenerator(ROOT / "seductive", seed)
