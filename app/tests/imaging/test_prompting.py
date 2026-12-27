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
        entry = torch.zeros(1, 1, 1, 2)
        return SimpleNamespace(
            last_hidden_state=hidden,
            past_key_values=SimpleNamespace(layers=[SimpleNamespace(keys=entry, values=entry)]),
        )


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

    assert torch.backends.cuda.cudnn_sdp_enabled()
    encoder.generate_prompt("a quiet forest", seed=123, max_new_tokens=4, system_prompt="Expand.")

    assert seen and not any(seen)
    assert torch.backends.cuda.cudnn_sdp_enabled()
    for method in ("generate_chat", "analyze_images", "generate_prompt"):
        assert getattr(Qwen3VLTextEncoder, method).__wrapped__.__name__ == method


def test_decoding_writes_each_token_after_the_prompt_and_sees_only_the_tokens_before_it():
    steps = []

    class _RecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(3, 2)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))

        def forward(self, input_ids=None, past_key_values=None, position_ids=None, attention_mask=None, **_kwargs):
            if past_key_values is None:
                prompt = torch.zeros(1, 1, input_ids.shape[1], 2)
                cache = SimpleNamespace(layers=[SimpleNamespace(keys=prompt, values=prompt)])
            else:
                cache = past_key_values
                entry = torch.ones(1, 1, 1, 2)
                cache.update(entry, entry, 0)
                steps.append((
                    int(cache.position), int(position_ids.flatten()[0]),
                    int(attention_mask.sum()), float(cache.keys[0].sum()),
                ))
            return SimpleNamespace(last_hidden_state=torch.tensor([[[100.0, 0.0]]]), past_key_values=cache)

    encoder = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.model = _RecordingModel()
    encoder.tokenizer = _Tokenizer()

    prompt = encoder.model(input_ids=torch.zeros(1, 3, dtype=torch.long))
    generated = encoder._decode(prompt, 7, None, (0.0, 0, 1.0, 1.0), (), 4)

    # Four tokens from the prompt and three decode steps: token k lands at
    # cache slot 3 + k with rotary position 7 + k, seeing the prompt and
    # every token before it.
    assert generated == [1, 1, 1, 1]
    assert steps == [(3, 7, 4, 2.0), (4, 8, 5, 4.0), (5, 9, 6, 6.0)]


def test_static_decode_cache_starts_writing_after_the_prompt():
    from imago.models.text_encoder import _StaticKeyValues

    prompt = torch.ones(1, 1, 3, 2)
    cache = _StaticKeyValues(SimpleNamespace(layers=[SimpleNamespace(keys=prompt, values=prompt)]), 2)
    cache.update(torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2), 0)
    assert cache.keys[0][0, 0, :, 0].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]


def test_repetition_penalty_scales_exactly_the_generated_tokens():
    """The device mask penalizes each generated token's logit as indexing
    the generated ids did, and leaves every other logit untouched."""
    from imago.models.text_encoder import _RepetitionPenalty

    generator = torch.Generator().manual_seed(3)
    penalty = _RepetitionPenalty(1.3)
    generated: list[int] = []
    for token_id in (None, 5, 2, 5, 9):
        if token_id is not None:
            generated.append(token_id)
            penalty.add(torch.tensor([[token_id]]))
        logits = torch.randn(1, 12, generator=generator)
        expected = logits.clone()
        if generated:
            previous = torch.tensor(sorted(set(generated)))
            scores = expected[:, previous]
            expected[:, previous] = torch.where(scores < 0, scores * 1.3, scores / 1.3)
        assert torch.equal(penalty.apply(logits), expected)
    unpenalized = torch.randn(1, 12)
    assert _RepetitionPenalty(1.0).apply(unpenalized) is unpenalized
