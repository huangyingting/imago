"""Declarative Studio Workflow registry: top-level task topologies spanning model families.

Each workflow defines:
- ``canvas``: what primary input surface Studio renders on the left canvas
- ``required_tasks``: a model qualifies when its backend declares at least one of these tasks
- ``sections``: ordered right-rail parameter sections owned by this workflow
- ``edit_mode`` / ``max_references`` / ``supports_alpha`` / ``forces_png``: task contract
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class WorkflowDefinition:
    workflow_id: str
    label: str
    description: str
    canvas: str
    required_tasks: tuple[str, ...]
    sections: tuple[str, ...]
    edit_mode: str | None = None
    max_references: int = 0
    prompt_optional: bool = False
    supports_alpha: bool = False
    forces_png: bool = False
    supports_refine: bool = True
    supports_finishing: bool = True
    requires_identity_edit: bool = False
    requires_visual_guidance: bool = False

    def as_json(self, models: list[str], families: list[str]) -> dict[str, Any]:
        return {
            "id": self.workflow_id,
            "label": self.label,
            "description": self.description,
            "canvas": self.canvas,
            "allowed_families": families,
            "models": models,
            "sections": list(self.sections),
            "edit_mode": self.edit_mode,
            "max_references": self.max_references,
            "prompt_optional": self.prompt_optional,
            "supports_alpha": self.supports_alpha,
            "forces_png": self.forces_png,
            "supports_refine": self.supports_refine,
            "supports_finishing": self.supports_finishing,
        }


STUDIO_WORKFLOWS: tuple[WorkflowDefinition, ...] = (
    WorkflowDefinition(
        workflow_id="text-to-image",
        label="Text to image",
        description="Generate from a prompt with any installed model family, optional cross-family refinement, and 4K finishing.",
        canvas="prompt",
        required_tasks=("text_to_image",),
        sections=(
            "generation",
            "style",
            "character",
            "negative",
            "checks",
            "upscale",
            "finishing",
            "delivery",
        ),
        supports_alpha=True,
        supports_refine=True,
        supports_finishing=True,
    ),
    WorkflowDefinition(
        workflow_id="image-edit",
        label="Image edit",
        description="Edit or combine up to 10 reference images (<image1>..<image10>) with natural language instructions.",
        canvas="multi-reference-prompt",
        required_tasks=("edit",),
        sections=("generation", "upscale", "finishing", "delivery"),
        edit_mode="instruction",
        max_references=10,
        supports_alpha=True,
        supports_refine=True,
        supports_finishing=True,
    ),
    WorkflowDefinition(
        workflow_id="remove-background",
        label="Remove background",
        description="One-click subject extraction with native 4-channel RGBA transparent PNG output.",
        canvas="single-source-cutout",
        required_tasks=("edit",),
        sections=("generation", "delivery"),
        edit_mode="remove_background",
        max_references=1,
        prompt_optional=True,
        supports_alpha=True,
        forces_png=True,
        supports_refine=False,
        supports_finishing=False,
    ),
    WorkflowDefinition(
        workflow_id="visual-guidance",
        label="Visual guidance",
        description="Guide composition or aesthetics using depth structure control, Visual Relay, or Style Reference.",
        canvas="guidance-references",
        required_tasks=("style_reference", "visual_relay", "structure_control"),
        sections=(
            "generation",
            "guidance",
            "style",
            "character",
            "negative",
            "upscale",
            "finishing",
            "delivery",
        ),
        max_references=2,
        supports_refine=False,
        supports_finishing=True,
        requires_visual_guidance=True,
    ),
)

WORKFLOW_BY_ID: dict[str, WorkflowDefinition] = {
    item.workflow_id: item for item in STUDIO_WORKFLOWS
}
WORKFLOW_IDS: frozenset[str] = frozenset(WORKFLOW_BY_ID)
DEFAULT_WORKFLOW_ID = "text-to-image"


def available_studio_workflows(
    models: list[str],
    model_backends: Mapping[str, Mapping[str, Any]],
    *,
    identity_available: bool,
    guidance_available: bool,
) -> list[dict[str, Any]]:
    """Return all workflows that can execute with at least one installed model."""
    resolved: list[dict[str, Any]] = []
    for wf in STUDIO_WORKFLOWS:
        if wf.requires_identity_edit and not identity_available:
            continue
        if wf.requires_visual_guidance and not guidance_available:
            continue
        matching: list[str] = []
        families: list[str] = []
        for model in models:
            meta = model_backends.get(model)
            if not meta:
                continue
            if not set(wf.required_tasks) & set(meta.get("tasks") or ()):
                continue
            if wf.edit_mode is not None and wf.edit_mode not in (meta.get("edit_modes") or ()):
                continue
            matching.append(model)
            if meta.get("family") not in families:
                families.append(meta["family"])
        if matching:
            resolved.append(wf.as_json(matching, families))
    return resolved


def infer_recipe_workflow(
    settings: Mapping[str, Any],
    explicit_workflow: str | None = None,
) -> str:
    """Resolve the Studio workflow ID a recipe belongs to."""
    if explicit_workflow is not None:
        if explicit_workflow not in WORKFLOW_IDS:
            raise ValueError(
                f"unknown recipe workflow {explicit_workflow!r}; "
                f"choose one of: {', '.join(sorted(WORKFLOW_IDS))}"
            )
        return explicit_workflow
    params = settings.get("params") if isinstance(settings, Mapping) else None
    if isinstance(params, Mapping):
        relay = params.get("visual_relay_mode")
        if isinstance(relay, str) and relay != "off":
            return "visual-guidance"
    return DEFAULT_WORKFLOW_ID
