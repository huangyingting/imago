"""Built-in backends, each described by its own model contract module."""

from dataclasses import replace

from . import (
    ideogram46_contract, krea2_contract, moss_image_contract, qwen_image_contract, z_image_contract,
)
from .base import BackendDescriptor


def composer_for_model(descriptor: BackendDescriptor, model: str) -> dict:
    """Composer policy for ``model``, with workflow presets from its sampling profile."""
    policy = descriptor.composer
    if descriptor.sampling_profile is None:
        return policy.as_json()
    profile = descriptor.sampling_profile(model, "standard")
    # Every workflow preset comes from the model's sampling profile, so the
    # composer never restates steps, samplers, or schedulers per model.
    listed = {option.id: option for option in policy.workflows}
    workflows = tuple(
        replace(
            listed[workflow_id],
            steps=workflow_profile.steps,
            sampler=workflow_profile.sampler,
            scheduler=workflow_profile.scheduler,
            cfg=workflow_profile.cfg,
            fixed_steps=workflow_profile.fixed_steps,
        )
        for workflow_id in descriptor.workflow_ids()
        for workflow_profile in (descriptor.sampling_profile(model, workflow_id),)
    )
    return replace(
        policy,
        fixed_steps=profile.steps if profile.fixed_steps else None,
        workflows=workflows,
        steps_hint=getattr(profile, "hint", "") or policy.steps_hint,
    ).as_json()


BUILTIN_DESCRIPTORS = {
    descriptor.backend_id: descriptor
    for descriptor in (
        krea2_contract.DESCRIPTOR,
        moss_image_contract.DESCRIPTOR,
        moss_image_contract.DMD_DESCRIPTOR,
        z_image_contract.DESCRIPTOR,
        qwen_image_contract.DESCRIPTOR,
        ideogram46_contract.DESCRIPTOR,
    )
}
