"""Generate idle photography prompts from bundled structured seed templates.

Adapted from ``yang0/wldga`` under the MIT License.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import glob
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping, Sequence


ROOT = Path(__file__).with_name("idle_prompt_data")
STYLE = "Photography"
FIELD_PATTERN = re.compile(
    r"^(?:(?:subject|main|women|men|supporting|supporting_women)\.)?"
    r"[a-z][a-z0-9_]*$"
)
UNSUITABLE_SEED_PATTERN = re.compile(
    r"\b(?:composite|diptych|triptych|collage|multi[- ]panel|split[- ]screen|"
    r"(?:top|bottom|left|right)[ -](?:panel|photo|image)|"
    r"both (?:women|subjects|people|have|are|wear))\b",
    re.IGNORECASE,
)
DROPPED_SUBJECT_FIELDS = {
    "eye_color",
    "eye_shape",
    "eye_size",
    "eyes",
    "skin_color",
    "skin_tone",
    "ethnicity",
    "race",
    "sex",
    "gender",
}
KEPT_SUBJECT_FIELDS = {
    "accessories",
    "age",
    "camera_angle",
    "clothing",
    "expression",
    "figure",
    "hair",
    "hair_color",
    "hair_length",
    "hair_style",
    "lighting_type",
    "pose",
}
class PromptError(ValueError):
    """Raised when seed data, wildcards, or configuration are invalid."""


@dataclass(frozen=True)
class SeedReference:
    path: Path
    offset: int
    line_number: int


class SeedLibrary:
    """Index JSONL records by byte offset without keeping all seed data in memory."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.references: list[SeedReference] = []
        for path in sorted(set(paths)):
            try:
                with _open_seed(path) as seed_file:
                    line_number = 0
                    while True:
                        offset = seed_file.tell()
                        line = seed_file.readline()
                        if not line:
                            break
                        line_number += 1
                        if line.strip():
                            self.references.append(
                                SeedReference(path, offset, line_number)
                            )
            except OSError as error:
                raise PromptError(f"cannot read seed file '{path}': {error}") from error
        if not self.references:
            raise PromptError("no JSONL seed records found")

    def choose(self, generator: random.Random) -> tuple[dict[str, object], str]:
        reference = generator.choice(self.references)
        try:
            with _open_seed(reference.path) as seed_file:
                seed_file.seek(reference.offset)
                raw_line = seed_file.readline().decode("utf-8")
            record = json.loads(raw_line)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise PromptError(
                f"{reference.path}:{reference.line_number}: invalid seed record: {error}"
            ) from error
        if not isinstance(record, dict):
            raise PromptError(
                f"{reference.path}:{reference.line_number}: seed must be a JSON object"
            )
        source = f"{reference.path.name}:{reference.line_number}"
        return record, source


def _open_seed(path: Path) -> BinaryIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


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


class PromptGenerator:
    """Transform JSONL seed records into randomized one-line prompts."""

    def __init__(
        self,
        seed_paths: Sequence[Path],
        wildcard_dir: Path,
        *,
        replacements: Mapping[str, str] | None = None,
        overrides: Mapping[str, str] | None = None,
        women: int = 1,
        men: int = 0,
        seed: int | None = None,
    ) -> None:
        if women < 1:
            raise PromptError("women must be at least 1")
        if men < 0:
            raise PromptError("men cannot be negative")

        self.random = random.Random(seed)
        self.seeds = SeedLibrary(seed_paths)
        self.wildcards = WildcardCatalog(wildcard_dir, self.random)
        self.replacements = _validate_fields(replacements or {}, "replacement")
        self.overrides = _validate_fields(overrides or {}, "override")
        self.women = women
        self.men = men

    @staticmethod
    def _clean_subject(source: object, identity: str) -> dict[str, object]:
        details: dict[str, object] = {"subject": identity}
        if not isinstance(source, dict):
            return details
        for key, value in source.items():
            if (
                key == "subject"
                or key in DROPPED_SUBJECT_FIELDS
                or key not in KEPT_SUBJECT_FIELDS
            ):
                continue
            if value not in ("", None):
                details[key] = copy.deepcopy(value)
        return details

    def _build_subjects(self, source: object) -> list[dict[str, object]]:
        source_subjects = source if isinstance(source, list) else []
        subjects: list[dict[str, object]] = []
        identities = (
            ["adult East Asian woman, main subject"]
            + ["adult woman, supporting subject"] * (self.women - 1)
            + ["adult man, supporting subject"] * self.men
        )
        for index, identity in enumerate(identities):
            source_subject = (
                source_subjects[index]
                if index < self.women and index < len(source_subjects)
                else {}
            )
            subjects.append(self._clean_subject(source_subject, identity))
        return subjects

    def _is_usable_seed(self, seed: Mapping[str, object]) -> bool:
        source_subjects = seed.get("subject")
        if not isinstance(source_subjects, list) or not source_subjects:
            return False
        if self.women + self.men == 1 and len(source_subjects) != 1:
            return False
        serialized = json.dumps(seed, ensure_ascii=False)
        return UNSUITABLE_SEED_PATTERN.search(serialized) is None

    def _prepare(self, seed: Mapping[str, object]) -> dict[str, object]:
        prompt: dict[str, object] = {"style": STYLE}
        for key, value in seed.items():
            if key in {"style", "subject", "comment"} or value in ("", None):
                continue
            prompt[key] = copy.deepcopy(value)
        prompt["subject"] = self._build_subjects(seed.get("subject"))
        return prompt

    def _subject_targets(
        self, prompt: dict[str, object], scope: str
    ) -> list[dict[str, object]]:
        subjects = prompt["subject"]
        if not isinstance(subjects, list) or not all(
            isinstance(subject, dict) for subject in subjects
        ):
            raise PromptError("generated prompt has an invalid subject list")
        if scope == "main":
            return subjects[:1]
        if scope == "women":
            return subjects[: self.women]
        if scope == "men":
            return subjects[self.women :]
        if scope == "supporting":
            return subjects[1:]
        if scope == "supporting_women":
            return subjects[1 : self.women]
        return subjects

    def _apply_value(self, prompt: dict[str, object], field: str, value: str) -> None:
        if "." in field:
            scope, key = field.split(".", 1)
            for subject in self._subject_targets(prompt, scope):
                subject[key] = value
            return
        if field == "style":
            raise PromptError("style is fixed to Photography")
        prompt[field] = value

    def _apply_customization(self, prompt: dict[str, object]) -> None:
        for field, wildcard_name in self.replacements.items():
            if "." in field:
                scope, key = field.split(".", 1)
                for subject in self._subject_targets(prompt, scope):
                    subject[key] = self.wildcards.choose(wildcard_name)
            else:
                self._apply_value(prompt, field, self.wildcards.choose(wildcard_name))
        for field, value in self.overrides.items():
            self._apply_value(prompt, field, value)
        if "interaction" in prompt:
            if self.women + self.men != 2:
                raise PromptError("interaction prompts require exactly 2 subjects")
            for subject in self._subject_targets(prompt, "subject"):
                subject.pop("pose", None)

    def generate(self, count: int) -> Iterator[str]:
        if count < 1:
            raise PromptError("count must be at least 1")
        for _ in range(count):
            for _attempt in range(1_000):
                seed, _source = self.seeds.choose(self.random)
                if self._is_usable_seed(seed):
                    break
            else:
                raise PromptError("could not find a usable seed record")
            prompt = self._prepare(seed)
            self._apply_customization(prompt)
            yield format_prompt(prompt)


def _clean_text(value: object) -> str:
    text = " ".join(str(value).split()).strip().rstrip(".")
    text = re.sub(r"\bgirls\b", "women", text, flags=re.IGNORECASE)
    return re.sub(r"\bgirl\b", "woman", text, flags=re.IGNORECASE)


def _sentence(text: str) -> str:
    text = _clean_text(text).strip(" ;")
    if not text:
        return ""
    return f"{text[0].upper()}{text[1:]}."


def _join_phrases(items: Sequence[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _is_woman(subject: Mapping[str, object]) -> bool:
    identity = _clean_text(subject.get("subject", ""))
    return bool(re.search(r"\bwom[ae]n\b", identity, flags=re.IGNORECASE))


def _numbered_subject(kind: str, number: int) -> str:
    ordinals = {
        1: "first",
        2: "second",
        3: "third",
        4: "fourth",
        5: "fifth",
        6: "sixth",
        7: "seventh",
        8: "eighth",
        9: "ninth",
        10: "tenth",
    }
    ordinal = ordinals.get(number)
    return f"the {ordinal} {kind}" if ordinal else f"{kind} {number}"


def _describe_subject(
    subject: Mapping[str, object],
    index: int,
    woman_number: int | None,
    man_number: int | None,
) -> list[str]:
    is_woman = _is_woman(subject)
    pronoun = "she" if is_woman else "he"
    possessive = "her" if is_woman else "his"
    if index == 0:
        name = "the main woman"
    elif is_woman:
        name = _numbered_subject("woman", woman_number or 1)
    else:
        name = _numbered_subject("man", man_number or 1)

    clauses: list[str] = []
    age = _clean_text(subject.get("age", ""))
    if age:
        clauses.append(f"{name} is {age}")

    hair = _clean_text(subject.get("hair", ""))
    hair_color = _clean_text(subject.get("hair_color", ""))
    hair_length = _clean_text(subject.get("hair_length", ""))
    hair_style = _clean_text(subject.get("hair_style", ""))
    if hair:
        clauses.append(f"{possessive} hair is {hair}")
    elif hair_color or hair_length or hair_style:
        qualities: list[str] = []
        if hair_length:
            qualities.append(hair_length)
        if hair_color:
            qualities.append(hair_color)
        if hair_style:
            qualities.append(f"styled {hair_style}")
        clauses.append(f"{possessive} hair is {_join_phrases(qualities)}")

    figure = _clean_text(subject.get("figure", ""))
    if figure:
        clauses.append(f"{possessive} figure is {figure}")

    clothing = _clean_text(subject.get("clothing", ""))
    if clothing:
        lowered = clothing.lower()
        if lowered in {"none", "nude", "unclothed", "no clothing"}:
            clauses.append(f"{pronoun} is nude")
        elif lowered in {"none visible", "no visible clothing"}:
            clauses.append(f"no clothing is visible on {possessive}")
        else:
            clauses.append(f"{pronoun} wears {clothing}")

    accessories = _clean_text(subject.get("accessories", ""))
    if accessories:
        if accessories.lower() in {"none", "no accessories"}:
            clauses.append(f"{pronoun} wears no accessories")
        else:
            clauses.append(f"{possessive} accessories include {accessories}")

    expression = _clean_text(subject.get("expression", ""))
    if expression:
        clauses.append(f"{possessive} expression is {expression}")

    pose = _clean_text(subject.get("pose", ""))
    if pose:
        if re.match(r"^[a-z]+ing\b", pose, flags=re.IGNORECASE):
            clauses.append(f"{pronoun} is {pose}")
        else:
            clauses.append(f"{pronoun} poses with {pose}")

    lighting = _clean_text(subject.get("lighting_type", ""))
    if lighting:
        clauses.append(f"{pronoun} is lit by {lighting}")

    camera_angle = _clean_text(subject.get("camera_angle", ""))
    if camera_angle:
        clauses.append(f"{pronoun} is photographed from {camera_angle}")

    return clauses


def format_prompt(prompt: Mapping[str, object]) -> str:
    """Render a structured prompt as natural-language prose on one line."""
    subjects = prompt.get("subject")
    if not isinstance(subjects, list) or not subjects:
        raise PromptError("generated prompt must contain at least one subject")
    for subject in subjects:
        if not isinstance(subject, dict):
            raise PromptError("each generated subject must be an object")

    women = sum(1 for subject in subjects if _is_woman(subject))
    men = len(subjects) - women
    opening = "photography portrays an adult East Asian woman as the main subject"
    companions: list[str] = []
    if women > 1:
        count = women - 1
        companions.append(f"{count} additional adult {'woman' if count == 1 else 'women'}")
    if men:
        companions.append(f"{men} adult {'man' if men == 1 else 'men'}")
    if companions:
        opening += f", joined by {_join_phrases(companions)}"

    clauses = [opening]
    top_level_phrases = (
        ("setting", "the setting is"),
        ("composition", "the composition uses"),
        ("photographic_look", "the photographic treatment uses"),
        ("lighting", "the scene is lit by"),
        ("camera", "the image is captured with"),
        ("mood", "the mood is"),
        ("interaction", "the couple is"),
    )
    for field, lead_in in top_level_phrases:
        value = _clean_text(prompt.get(field, ""))
        if value:
            clauses.append(f"{lead_in} {value}")

    woman_number = 0
    man_number = 0
    for index, subject in enumerate(subjects):
        if _is_woman(subject):
            woman_number += 1
            current_woman = woman_number
            current_man = None
        else:
            man_number += 1
            current_woman = None
            current_man = man_number
        clauses.extend(
            _describe_subject(subject, index, current_woman, current_man)
        )

    return " ".join(_sentence(clause) for clause in clauses if clause)


def _validate_fields(
    fields: Mapping[str, str], description: str
) -> dict[str, str]:
    validated: dict[str, str] = {}
    for field, value in fields.items():
        if not isinstance(field, str) or not FIELD_PATTERN.fullmatch(field):
            raise PromptError(f"invalid {description} field '{field}'")
        if field == "style":
            raise PromptError("style is fixed to Photography")
        if field in {"subject", "comment"}:
            raise PromptError(f"'{field}' is reserved and cannot be replaced")
        if not isinstance(value, str) or not value:
            raise PromptError(f"{description} for '{field}' must be a non-empty string")
        validated[field] = value
    return validated


def _parse_assignments(values: Sequence[str], description: str) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for assignment in values:
        if "=" not in assignment:
            raise PromptError(
                f"invalid {description} '{assignment}'; expected FIELD=VALUE"
            )
        field, value = assignment.split("=", 1)
        assignments[field] = value
    return _validate_fields(assignments, description)


def _load_config(path: Path) -> dict[str, object]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise PromptError(f"cannot read config file '{path}': {error}") from error
    except json.JSONDecodeError as error:
        raise PromptError(f"invalid JSON in config file '{path}': {error.msg}") from error
    if not isinstance(config, dict):
        raise PromptError(f"config file '{path}' must contain a JSON object")
    return config


def _config_path(config_dir: Path, value: object, key: str) -> Path:
    if not isinstance(value, str) or not value:
        raise PromptError(f"config '{key}' must be a non-empty path string")
    path = Path(value)
    return path if path.is_absolute() else config_dir / path


def _config_int(config: Mapping[str, object], key: str, default: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PromptError(f"config '{key}' must be an integer")
    return value


def _seed_paths(config_dir: Path, pattern: object) -> list[Path]:
    if not isinstance(pattern, str) or not pattern:
        raise PromptError("config 'seeds' must be a non-empty glob string")
    resolved = Path(pattern)
    if not resolved.is_absolute():
        resolved = config_dir / resolved
    paths = [Path(path) for path in glob.glob(str(resolved))]
    if not paths:
        raise PromptError(f"seed pattern '{resolved}' matched no files")
    return paths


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate one-line photography prompts from JSONL seeds."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--seeds", help="JSONL seed file glob")
    parser.add_argument("--wildcards", type=Path)
    parser.add_argument("--women", type=int)
    parser.add_argument("--men", type=int)
    parser.add_argument("-n", "--count", type=int)
    parser.add_argument("--seed", type=int, help="random seed for repeatable output")
    parser.add_argument(
        "--no-wildcards",
        action="store_true",
        help="keep seed fields instead of applying configured wildcards",
    )
    parser.add_argument(
        "--wildcard",
        action="append",
        default=[],
        metavar="FIELD=NAME",
        help="map a top-level or subject field to a wildcard file",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="set a top-level or subject field to a fixed value",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config_path = args.config.resolve()
        config = _load_config(config_path)
        config_dir = config_path.parent
        seed_pattern = args.seeds if args.seeds is not None else config.get("seeds")
        paths = _seed_paths(Path.cwd() if args.seeds else config_dir, seed_pattern)
        wildcard_dir = args.wildcards or _config_path(
            config_dir, config.get("wildcards"), "wildcards"
        )
        women = args.women if args.women is not None else _config_int(config, "women", 1)
        men = args.men if args.men is not None else _config_int(config, "men", 0)
        count = args.count if args.count is not None else _config_int(config, "count", 10)
        seed = args.seed if args.seed is not None else config.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise PromptError("config 'seed' must be an integer or null")

        configured_replacements = config.get("replacements", {})
        if not isinstance(configured_replacements, dict):
            raise PromptError("config 'replacements' must be an object")
        replacements: dict[str, str] = {}
        if not args.no_wildcards:
            replacements.update(
                _validate_fields(configured_replacements, "replacement")
            )
            if women + men > 1:
                group_replacements = config.get("group_replacements", {})
                if not isinstance(group_replacements, dict):
                    raise PromptError("config 'group_replacements' must be an object")
                replacements.update(
                    _validate_fields(group_replacements, "group replacement")
                )
        replacements.update(_parse_assignments(args.wildcard, "wildcard"))

        generator = PromptGenerator(
            paths,
            wildcard_dir,
            replacements=replacements,
            overrides=_parse_assignments(args.set, "override"),
            women=women,
            men=men,
            seed=seed,
        )
        for prompt in generator.generate(count):
            print(prompt)
    except PromptError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
