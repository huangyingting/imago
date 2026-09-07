"""Persistent named recipes for submitted text-to-image generations."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .jobs import (
    InvalidJobRequest,
    JobEnhancement,
    JobParameters,
    normalize_job_output,
)
from .sampling import SAMPLERS, SCHEDULERS
from .workflow import WorkflowConfig

MAX_TEMPLATES = 100
MAX_TEMPLATE_NAME = 80
MAX_TEMPLATE_DESCRIPTION = 280
MAX_TEMPLATE_PROMPT = 32_768
MIN_TEMPLATE_STEPS = 6
MAX_TEMPLATE_STEPS = 12
REQUIRED_TEMPLATE_PARAMS = frozenset(
    {
        "seed",
        "width",
        "height",
        "steps",
        "model",
        "negative_prompt",
        "negative_guidance_strength",
        "negative_guidance_steps",
        "cfg",
        "sampler",
        "scheduler",
        "anatomy_review",
        "loras",
    }
)


class InvalidTemplateRequest(ValueError):
    """A generation-template request is malformed."""


class TemplateNotFoundError(KeyError):
    """A requested generation template does not exist."""


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _text(
    value: object,
    field: str,
    maximum: int,
    *,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise InvalidTemplateRequest(f"{field} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise InvalidTemplateRequest(f"{field} must not be empty")
    if len(normalized) > maximum:
        raise InvalidTemplateRequest(
            f"{field} must be at most {maximum} characters"
        )
    return normalized


def _output(value: object) -> dict[str, str]:
    try:
        subdir, output_format = normalize_job_output(value)
    except InvalidJobRequest as exc:
        raise InvalidTemplateRequest(str(exc)) from exc
    output = {"subdir": subdir}
    if output_format is not None:
        output["format"] = output_format
    return output


def normalize_settings(
    value: object,
    base_config: WorkflowConfig | None = None,
) -> tuple[dict[str, Any], JobParameters, JobEnhancement | None]:
    """Validate settings while retaining the useful ``random`` seed token."""
    if not isinstance(value, dict):
        raise InvalidTemplateRequest("settings must be a JSON object")
    unknown = set(value) - {"params", "enhancement", "output"}
    if unknown:
        raise InvalidTemplateRequest(
            f"unknown settings field: {sorted(unknown)[0]}"
        )
    raw_params = value.get("params", {})
    if not isinstance(raw_params, dict):
        raise InvalidTemplateRequest("params must be a JSON object")
    missing = REQUIRED_TEMPLATE_PARAMS - raw_params.keys()
    if missing:
        raise InvalidTemplateRequest(
            f"template params are missing {sorted(missing)[0]}"
        )
    preserved_random = (
        isinstance(raw_params.get("seed"), str)
        and raw_params["seed"].strip().lower() == "random"
    )
    checked = dict(raw_params)
    if preserved_random:
        checked["seed"] = 0
    try:
        parsed = JobParameters.from_json(checked)
    except InvalidJobRequest as exc:
        raise InvalidTemplateRequest(str(exc)) from exc
    if not MIN_TEMPLATE_STEPS <= parsed.steps <= MAX_TEMPLATE_STEPS:
        raise InvalidTemplateRequest(
            f"params.steps must be between {MIN_TEMPLATE_STEPS} and "
            f"{MAX_TEMPLATE_STEPS}"
        )
    if parsed.cfg is None or parsed.cfg <= 0:
        raise InvalidTemplateRequest("params.cfg must be greater than zero")
    if parsed.sampler not in SAMPLERS:
        raise InvalidTemplateRequest(
            f"unsupported sampler {parsed.sampler!r}"
        )
    if parsed.scheduler not in SCHEDULERS:
        raise InvalidTemplateRequest(
            f"unsupported scheduler {parsed.scheduler!r}"
        )
    if (
        parsed.negative_guidance_strength is None
        or not 0 <= parsed.negative_guidance_strength <= 1
    ):
        raise InvalidTemplateRequest(
            "params.negative_guidance_strength must be between 0 and 1"
        )
    if parsed.negative_guidance_strength:
        if parsed.cfg != 1:
            raise InvalidTemplateRequest(
                "params.negative_guidance_strength requires cfg=1"
            )
        if not parsed.negative_prompt:
            raise InvalidTemplateRequest(
                "params.negative_guidance_strength requires a negative prompt"
            )
    normalized = parsed.as_json()
    if preserved_random:
        normalized["seed"] = "random"
        runtime = JobParameters.from_json({**normalized, "seed": "random"})
    else:
        runtime = parsed
    enhancement = None
    if value.get("enhancement") is not None:
        try:
            enhancement = JobEnhancement.from_json(
                value["enhancement"],
                base_config or WorkflowConfig(),
            )
            enhancement.apply(
                base_config or WorkflowConfig(),
                validate_resources=False,
            )
        except InvalidJobRequest as exc:
            raise InvalidTemplateRequest(str(exc)) from exc
    settings = {
        "params": normalized,
        "output": _output(value.get("output")),
    }
    if enhancement is not None:
        settings["enhancement"] = enhancement.as_json()
    return settings, runtime, enhancement


@dataclass(frozen=True)
class GenerationTemplate:
    template_id: str
    name: str
    description: str
    prompt: str
    settings: dict[str, Any]
    created_at: str
    updated_at: str

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.template_id,
            "name": self.name,
            "description": self.description,
            "prompt": self.prompt,
            **self.settings,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class GenerationTemplateStore:
    """Thread-safe, atomically written generation-template registry."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        *,
        filename: str = "generation-templates.json",
    ):
        self.path = Path(state_dir).expanduser().resolve() / filename
        self._lock = threading.RLock()
        self._templates: dict[str, GenerationTemplate] = {}
        self._loaded = False

    def _load_locked(self) -> None:
        if self._loaded:
            return
        if not self.path.is_file():
            self._loaded = True
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError:
            raise
        except ValueError as exc:
            raise OSError(f"invalid template store {self.path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise OSError(
                f"invalid template store {self.path}: unsupported version"
            )
        records = payload.get("templates")
        if not isinstance(records, list):
            raise OSError(
                f"invalid template store {self.path}: templates must be an array"
            )
        loaded: dict[str, GenerationTemplate] = {}
        for record in records:
            try:
                template = self._normalize(
                    record,
                    existing=None,
                    allow_server_fields=True,
                )
            except InvalidTemplateRequest as exc:
                raise OSError(
                    f"invalid template store {self.path}: {exc}"
                ) from exc
            if template.template_id in loaded:
                raise OSError(
                    f"invalid template store {self.path}: duplicate id "
                    f"{template.template_id!r}"
                )
            if any(
                item.name.casefold() == template.name.casefold()
                for item in loaded.values()
            ):
                raise OSError(
                    f"invalid template store {self.path}: duplicate name "
                    f"{template.name!r}"
                )
            loaded[template.template_id] = template
        self._templates = loaded
        self._loaded = True

    def _write_locked(
        self,
        templates: dict[str, GenerationTemplate],
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": _now(),
            "templates": [
                template.as_json()
                for template in sorted(
                    templates.values(),
                    key=lambda item: (item.name.casefold(), item.template_id),
                )
            ],
        }
        fd, temporary_name = tempfile.mkstemp(
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def _normalize(
        self,
        value: object,
        *,
        existing: GenerationTemplate | None,
        allow_server_fields: bool = False,
    ) -> GenerationTemplate:
        if not isinstance(value, dict):
            raise InvalidTemplateRequest("request body must be a JSON object")
        allowed = {
            "id",
            "name",
            "description",
            "prompt",
            "params",
            "enhancement",
            "output",
            "created_at",
            "updated_at",
        }
        unknown = set(value) - allowed
        if unknown:
            raise InvalidTemplateRequest(
                f"unknown template field: {sorted(unknown)[0]}"
            )
        if not allow_server_fields:
            server_fields = set(value) & {"id", "created_at", "updated_at"}
            if server_fields:
                raise InvalidTemplateRequest(
                    f"{sorted(server_fields)[0]} is server-managed"
                )
        elif existing is None:
            missing_server_fields = {
                "id",
                "created_at",
                "updated_at",
            } - value.keys()
            if missing_server_fields:
                raise InvalidTemplateRequest(
                    f"stored template is missing "
                    f"{sorted(missing_server_fields)[0]}"
                )
        name = _text(value.get("name"), "name", MAX_TEMPLATE_NAME)
        description = _text(
            value.get("description", ""),
            "description",
            MAX_TEMPLATE_DESCRIPTION,
            allow_empty=True,
        )
        prompt = _text(
            value.get("prompt", ""),
            "prompt",
            MAX_TEMPLATE_PROMPT,
            allow_empty=True,
        )
        settings, _runtime, _enhancement = normalize_settings(
            {
                "params": value.get("params"),
                "enhancement": value.get("enhancement"),
                "output": value.get("output"),
            }
        )
        timestamp = _now()
        template_id = existing.template_id if existing else uuid.uuid4().hex
        if allow_server_fields and existing is None:
            template_id = value.get("id", template_id)
        if (
            not isinstance(template_id, str)
            or not template_id
            or not template_id.isascii()
            or not all(char.isalnum() or char in "-_" for char in template_id)
        ):
            raise InvalidTemplateRequest("id is invalid")
        created_at = existing.created_at if existing else timestamp
        updated_at = timestamp
        if allow_server_fields and existing is None:
            created_at = _text(value["created_at"], "created_at", 64)
            updated_at = _text(value["updated_at"], "updated_at", 64)
        return GenerationTemplate(
            template_id=template_id,
            name=name,
            description=description,
            prompt=prompt,
            settings=settings,
            created_at=created_at,
            updated_at=updated_at,
        )

    def list(self) -> list[GenerationTemplate]:
        with self._lock:
            self._load_locked()
            return sorted(
                self._templates.values(),
                key=lambda item: (item.name.casefold(), item.template_id),
            )

    def create(self, value: object) -> GenerationTemplate:
        with self._lock:
            self._load_locked()
            if len(self._templates) >= MAX_TEMPLATES:
                raise InvalidTemplateRequest(
                    f"at most {MAX_TEMPLATES} templates may be stored"
                )
            template = self._normalize(value, existing=None)
            if any(
                item.name.casefold() == template.name.casefold()
                for item in self._templates.values()
            ):
                raise InvalidTemplateRequest(
                    f"a template named {template.name!r} already exists"
                )
            candidate = {**self._templates, template.template_id: template}
            self._write_locked(candidate)
            self._templates = candidate
            return template

    def update(
        self,
        template_id: str,
        value: object,
    ) -> GenerationTemplate:
        with self._lock:
            self._load_locked()
            existing = self._templates.get(template_id)
            if existing is None:
                raise TemplateNotFoundError(template_id)
            template = self._normalize(value, existing=existing)
            if any(
                item.template_id != template_id
                and item.name.casefold() == template.name.casefold()
                for item in self._templates.values()
            ):
                raise InvalidTemplateRequest(
                    f"a template named {template.name!r} already exists"
                )
            candidate = {**self._templates, template_id: template}
            self._write_locked(candidate)
            self._templates = candidate
            return template

    def delete(self, template_id: str) -> GenerationTemplate:
        with self._lock:
            self._load_locked()
            template = self._templates.get(template_id)
            if template is None:
                raise TemplateNotFoundError(template_id)
            candidate = {
                key: item
                for key, item in self._templates.items()
                if key != template_id
            }
            self._write_locked(candidate)
            self._templates = candidate
            return template

    def as_json(self) -> dict[str, Any]:
        templates = self.list()
        return {
            "templates": [template.as_json() for template in templates],
            "total": len(templates),
        }
