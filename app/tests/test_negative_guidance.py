from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Tokenizer

from imago.backends.krea2_pipeline import Krea2Pipeline
from imago import metadata, workflow, workflow_config
from imago.cli_options import build_config_parser, config_from_args
from imago.backends import krea2_conditioning
from imago.backends.krea2_contract import PROMPT_TEMPLATE
from imago.models.text_encoder import TOKENIZER_DIR
from imago.negative_prompt import (
    TokenWeight,
    map_token_weights,
    parse_weighted_negative_prompt,
    validate_negative_prompt,
)
from imago.profiles import resolve_profile
from imago.validation import validate_settings
from imago.planning import resolve_execution_plan


def minimal_workflow_config(**changes):
    values = {
        "prompt": "A group portrait.",
        "width": 32,
        "height": 32,
        "loras": [],
        "save": False,
        "run_tiled_redraw": False,
        "run_color_match": False,
        "run_seedvr2": False,
        "run_blend": False,
        "device": "cpu",
        "dtype": torch.float32,
    }
    values.update(changes)
    return workflow_config.WorkflowConfig(**values)


def prepare_workflow(monkeypatch, pipeline):
    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan=None: pipeline,
    )


def test_weighted_negative_prompt_uses_positive_magnitudes():
    parsed = parse_weighted_negative_prompt(
        "(孤立阴茎:1.5), (多头:1.2), 比例失衡"
    )

    assert parsed.text == "孤立阴茎, 多头, 比例失衡"
    assert [
        (parsed.text[item.start : item.end], item.weight)
        for item in parsed.spans
    ] == [("孤立阴茎", 1.5), ("多头", 1.2)]


def test_weighted_parser_leaves_ordinary_nested_and_escaped_parentheses():
    prompt = r"(extra limbs:1.4), portrait (studio), (outer (inner:2)), \(x:2\)"
    parsed = parse_weighted_negative_prompt(prompt)

    assert parsed.text == (
        r"extra limbs, portrait (studio), (outer (inner:2)), \(x:2\)"
    )
    assert len(parsed.spans) == 1
    assert parsed.text[parsed.spans[0].start : parsed.spans[0].end] == (
        "extra limbs"
    )


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        ("(:1.5)", "must not be empty"),
        ("(extra limbs:8.1)", "at most 8"),
        ("(extra limbs:-1)", "uses positive weights"),
        ("bad (extra limbs:1.5) anatomy", "wrap the complete"),
    ],
)
def test_weighted_negative_prompt_validation(prompt, message):
    with pytest.raises(ValueError, match=message):
        validate_negative_prompt(prompt)


def test_negative_prompt_validation_accepts_chinese_delimiters():
    validate_negative_prompt(
        "(人物不完整:1.8)，(脚掌反向:1.8)；比例失衡\n镜像错误"
    )


def test_weighted_span_maps_exact_production_tokens():
    tokenizer = Qwen2Tokenizer.from_pretrained(TOKENIZER_DIR)
    parsed = parse_weighted_negative_prompt(
        "portrait, (extra limbs:1.5), watermark"
    )
    conversation, prompt_start, _ = krea2_conditioning.format_prompt_template(
        PROMPT_TEMPLATE,
        parsed.text,
    )
    tokens = tokenizer(
        conversation,
        add_special_tokens=False,
    )["input_ids"]

    weights = map_token_weights(
        tokenizer,
        conversation,
        parsed,
        prompt_start,
    )

    mapped_tokens = [
        tokenizer.convert_ids_to_tokens(tokens[item.index])
        for item in weights
    ]
    assert mapped_tokens == ["Ġextra", "Ġlimbs"]
    assert {item.weight for item in weights} == {1.5}


def test_conditioning_magnitudes_use_neutral_reference():
    current = torch.tensor([[[[1.0]], [[3.0]], [[5.0]]]])
    neutral = torch.tensor([[[[0.0]], [[1.0]], [[2.0]]]])

    changed = krea2_conditioning.apply_token_magnitudes(
        current,
        neutral,
        (
            TokenWeight(1, 2.0),
            TokenWeight(2, 1.0),
        ),
    )

    assert changed.flatten().tolist() == [1.0, 5.0, 5.0]
    assert current.flatten().tolist() == [1.0, 3.0, 5.0]
    assert (
        krea2_conditioning.apply_token_magnitudes(current, None, ())
        is current
    )


def test_workflow_uses_positive_only_path_when_guidance_is_disabled(
    monkeypatch,
):
    calls = []

    class Pipeline:
        dit = object()

        @staticmethod
        def encode_prompt(prompt):
            calls.append(("positive", prompt))
            return torch.zeros(1, 3, 8)

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        @staticmethod
        def sample(_cond, latent, *_args, **kwargs):
            calls.append(
                (
                    "sample",
                    kwargs["negative_cond"],
                    kwargs["negative_guidance_strength"],
                    kwargs["negative_guidance_steps"],
                )
            )
            return latent

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    prepare_workflow(monkeypatch, Pipeline())
    workflow.run_workflow(minimal_workflow_config())

    assert calls == [
        ("positive", "A group portrait."),
        ("sample", None, 0.0, 5),
    ]


@pytest.mark.parametrize(
    ("cfg_value", "conditioning_strength"),
    [(1.2, 0.0), (1.0, 0.2)],
)
def test_workflow_routes_weighted_negative_to_independent_branch(
    monkeypatch,
    cfg_value,
    conditioning_strength,
):
    calls = []
    negative_cond = torch.ones(1, 3, 8)

    class Pipeline:
        dit = object()

        @staticmethod
        def encode_prompt(prompt):
            calls.append(("positive", prompt))
            return torch.zeros(1, 3, 8)

        @staticmethod
        def encode_negative(prompt):
            calls.append(("negative", prompt))
            return negative_cond

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        @staticmethod
        def sample(_cond, latent, *_args, **kwargs):
            calls.append(
                (
                    "sample",
                    kwargs["negative_cond"],
                    kwargs["negative_guidance_strength"],
                    kwargs["negative_guidance_steps"],
                )
            )
            return latent

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    prepare_workflow(monkeypatch, Pipeline())
    weighted = "(extra limbs:1.4), (bad reflection:1.1)"
    workflow.run_workflow(
        minimal_workflow_config(
            negative_prompt=weighted,
            cfg=cfg_value,
            negative_guidance_strength=conditioning_strength,
        )
    )

    assert calls[:2] == [
        ("positive", "A group portrait."),
        ("negative", weighted),
    ]
    assert calls[2][0] == "sample"
    assert calls[2][1] is negative_cond
    assert calls[2][2] == conditioning_strength
    assert calls[2][3] == 5


def test_workflow_routes_grounded_weighted_negative(monkeypatch):
    calls = []
    negative_cond = torch.ones(1, 3, 8)

    class Pipeline:
        @staticmethod
        def encode_grounded(prompt, references, *_args, **_kwargs):
            calls.append(("positive", prompt, len(references)))
            return torch.zeros(1, 3, 8)

        @staticmethod
        def encode_grounded_weighted(
            prompt,
            references,
            *_args,
            **_kwargs,
        ):
            calls.append(("negative", prompt, len(references)))
            return negative_cond

        @staticmethod
        def prepare_edit_sources(*_args, **_kwargs):
            return [torch.zeros(1, 16, 4, 4)]

        sample_latent = Krea2Pipeline.sample_latent

        @staticmethod
        def empty_latent(width, height, batch_size):
            return torch.zeros(batch_size, 16, height // 8, width // 8)

        @staticmethod
        def sample_edit(_cond, _sources, latent, *_args, **kwargs):
            calls.append(
                (
                    "sample",
                    kwargs["negative_cond"],
                    kwargs["negative_guidance_strength"],
                    kwargs["negative_guidance_steps"],
                )
            )
            return latent

        @staticmethod
        def decode_vae(_samples, *, degrid=True):
            return torch.zeros(1, 32, 32, 3)

    loaded = workflow.LoadedInput(
        torch.zeros(1, 16, 16, 3),
        {"name": "subject.png", "sha256": "sha256-a"},
    )
    prepare_workflow(monkeypatch, Pipeline())
    monkeypatch.setattr(workflow, "_load_input_image", lambda _path, **_options: loaded)
    weighted = "(extra limbs:1.4)"
    workflow.run_workflow(
        minimal_workflow_config(
            negative_prompt=weighted,
            negative_guidance_strength=0.2,
            edit_prompt_prefix="",
        ).with_references("identity", (("subject", "subject.png", ""),))
    )

    assert calls[:2] == [
        ("positive", "A group portrait.", 1),
        ("negative", weighted, 1),
    ]
    assert calls[2][0] == "sample"
    assert calls[2][1] is negative_cond
    assert calls[2][2] == 0.2
    assert calls[2][3] == 5


def test_profile_cli_validation_and_metadata_expose_negative_conditioning_guidance():
    profile = resolve_profile("balanced")
    assert profile["negative-guidance-strength"] == 0.0
    assert profile["negative-guidance-steps"] == 5

    parser = build_config_parser()
    args = parser.parse_args(
        [
            "--negative-prompt",
            "extra limbs",
            "--negative-guidance-strength",
            "0.2",
            "--negative-guidance-steps",
            "7",
        ]
    )
    assert args.negative_guidance_strength == 0.2
    assert args.negative_guidance_steps == 7
    args.prompt = None
    cfg = config_from_args(args)
    assert cfg.negative_guidance_strength == 0.2
    assert cfg.negative_guidance_steps == 7

    validate_settings(cfg)
    manifest = metadata.build_generation_manifest(
        cfg,
        "A group portrait.",
        512,
        512,
        execution_plan=resolve_execution_plan(cfg),
    )
    assert manifest["base"]["negative_guidance"] == {
        "enabled": True,
        "strength": 0.2,
        "steps": 7,
        "effective_steps": 7,
    }
