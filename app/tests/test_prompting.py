"""Prompt expansion using the resident Qwen text model."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from imago.models import text_encoder as text_encoder_module
from imago.models.text_encoder import Qwen3VLTextEncoder


class _Tokenizer:
    eos_token_id = 2

    def __init__(self):
        self.input = ""

    def __call__(self, text, **_kwargs):
        self.input = text
        return {"input_ids": torch.tensor([[0]])}

    @staticmethod
    def decode(tokens, **_kwargs):
        return "expanded image prompt" if tokens == [1] else ""


class _CausalTextModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(3, 2)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(torch.tensor([
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]))
        self.calls = 0

    def forward(self, **_kwargs):
        hidden = (
            torch.tensor([[[100.0, 0.0]]])
            if self.calls == 0
            else torch.tensor([[[0.0, 100.0]]])
        )
        self.calls += 1
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=object())


def test_text_encoder_restores_requested_dtype_after_assign_loading(monkeypatch):
    class FakeRotary(torch.nn.Module):
        def __init__(self, _config):
            super().__init__()
            self.register_buffer(
                "inv_freq",
                torch.ones(1),
                persistent=False,
            )

    class FakeTextModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(1))
            self.rotary_emb = FakeRotary(config)

    class FakeConfig:
        def __init__(self, **_kwargs):
            self.text_config = SimpleNamespace()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            Qwen3VLConfig=FakeConfig,
            Qwen3VLTextModel=FakeTextModel,
        ),
    )
    monkeypatch.setattr(
        text_encoder_module.Qwen2Tokenizer,
        "from_pretrained",
        lambda _path: _Tokenizer(),
    )
    monkeypatch.setattr(
        text_encoder_module,
        "load_file",
        lambda _path: {
            "model.language_model.weight": torch.ones(1, dtype=torch.float64),
        },
    )

    encoder = Qwen3VLTextEncoder(
        "checkpoint.safetensors",
        device="cpu",
        dtype=torch.float16,
    )

    assert encoder.model.weight.dtype == torch.float16
    assert encoder.model.rotary_emb.inv_freq.dtype == torch.float32


def test_qwen_expands_theme_with_the_declared_system_prompt():
    from imago.backends.registry import expansion_prompt

    encoder = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.model = _CausalTextModel()
    encoder.tokenizer = _Tokenizer()
    encoder._on_device = False

    prompt = encoder.generate_prompt(
        "a quiet forest", seed=123, max_new_tokens=8, system_prompt=expansion_prompt().text,
    )

    assert prompt == "expanded image prompt"
    assert "expert prompt engineer for text-to-image models" in encoder.tokenizer.input
    assert "<|im_start|>user\na quiet forest<|im_end|>" in encoder.tokenizer.input


def test_qwen_uses_a_custom_system_prompt():
    encoder = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.model = _CausalTextModel()
    encoder.tokenizer = _Tokenizer()
    encoder._on_device = False

    encoder.generate_prompt(
        "a quiet forest",
        seed=123,
        system_prompt="Write the expanded prompt in Chinese.",
        max_new_tokens=8,
    )

    assert (
        "<|im_start|>system\nWrite the expanded prompt in Chinese.<|im_end|>"
        in encoder.tokenizer.input
    )


def test_qwen_rejects_empty_theme():
    encoder = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    with torch.no_grad():
        try:
            encoder.generate_prompt("  ", seed=1, system_prompt="Expand.")
        except ValueError as exc:
            assert str(exc) == "theme must not be empty"
        else:
            raise AssertionError("empty theme was accepted")


def test_text_generation_avoids_the_cudnn_attention_kernel():
    """cuDNN attention gave varying single-token decode results for equal
    inputs, so seeded generation runs on the kernels that repeat exactly."""
    seen = []

    class _SpyModel(_CausalTextModel):
        def forward(self, *args, **kwargs):
            seen.append(torch.backends.cuda.cudnn_sdp_enabled())
            return super().forward(*args, **kwargs)

    encoder = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.model = _SpyModel()
    encoder.tokenizer = _Tokenizer()
    encoder._on_device = False

    assert torch.backends.cuda.cudnn_sdp_enabled()
    encoder.generate_prompt("a quiet forest", seed=123, max_new_tokens=4, system_prompt="Expand.")

    assert seen and not any(seen)
    assert torch.backends.cuda.cudnn_sdp_enabled()
    for method in ("generate_chat", "analyze_images", "generate_prompt"):
        assert getattr(Qwen3VLTextEncoder, method).__wrapped__.__name__ == method
