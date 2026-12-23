"""The shared adapter parser and scale rule, each family's key mapper, and
the MOSS INT8 text-encoder checkpoint parse."""

from __future__ import annotations

import json
import math

import pytest
import torch
from safetensors.torch import save_file

from imago import lora
from imago.backends.moss_image import _read_int8_text_encoder
from imago.backends.moss_image import lora_checks as moss_lora
from imago.models.text_encoder import Qwen3VLTextEncoder
from model_fixtures import write_weight_shapes


def native(stem):
    return stem.removeprefix("diffusion_model.")


def lora_tensors(stem, rank=2, columns=4, rows=6, *, down=".lora_A.weight", up=".lora_B.weight", alpha=None):
    tensors = {stem + down: torch.randn(rank, columns), stem + up: torch.randn(rows, rank)}
    if alpha is not None:
        tensors[stem + ".alpha"] = torch.tensor(alpha)
    return tensors


# --- Parser formats --------------------------------------------------------------------

def test_parser_pairs_peft_kohya_and_lokr_tensors():
    state = {
        **lora_tensors("diffusion_model.peft"),
        **lora_tensors("diffusion_model.kohya", down=".lora_down.weight", up=".lora_up.weight", alpha=1.0),
        "diffusion_model.lokr.lokr_w1": torch.ones(2, 2),
        "diffusion_model.lokr.lokr_w2": torch.ones(3, 2),
        "diffusion_model.lokr.alpha": torch.tensor(99840.0),
    }

    pairs = lora.lora_pairs(state, native)

    assert set(pairs) == {"peft", "kohya", "lokr"}
    assert pairs["peft"].kind == "lora" and pairs["peft"].rank == 2 and pairs["peft"].alpha is None
    assert pairs["peft"].a is state["diffusion_model.peft.lora_A.weight"]
    assert pairs["kohya"].b is state["diffusion_model.kohya.lora_up.weight"]
    assert pairs["kohya"].alpha == 1.0
    assert pairs["lokr"].kind == "lokr" and pairs["lokr"].rank is None and pairs["lokr"].alpha == 99840.0


@pytest.mark.parametrize(("state", "message"), [
    ({}, "no LoRA tensor pairs"),
    ({"diffusion_model.layer.weight": torch.ones(1)}, "unsupported LoRA tensor"),
    ({"foreign.layer.lora_A.weight": torch.ones(1, 4), "foreign.layer.lora_B.weight": torch.ones(4, 1)},
     "unsupported LoRA tensor"),
    ({"diffusion_model.layer.lora_A.weight": torch.ones(1, 4)}, "incomplete LoRA tensor pair"),
    ({"diffusion_model.layer.alpha": torch.tensor(1.0)}, "incomplete LoRA tensor pair"),
    ({**lora_tensors("diffusion_model.layer"), "diffusion_model.layer.lokr_w1": torch.ones(2, 2)},
     "incomplete LoRA tensor pair"),
    ({**lora_tensors("diffusion_model.layer"), "diffusion_model.layer.lora_down.weight": torch.ones(2, 4)},
     "duplicate LoRA tensor"),
    (lora_tensors("diffusion_model.layer", alpha=[1.0, 2.0]), "alpha must be a finite scalar"),
    (lora_tensors("diffusion_model.layer", alpha=math.inf), "alpha must be a finite scalar"),
    ({"diffusion_model.layer.lora_A.weight": torch.ones(2, 4),
      "diffusion_model.layer.lora_B.weight": torch.ones(6, 3)}, "invalid LoRA rank"),
    ({"diffusion_model.layer.lora_A.weight": torch.ones(2, 4, 1, 1),
      "diffusion_model.layer.lora_B.weight": torch.ones(6, 2, 1, 1)}, "invalid LoRA rank"),
])
def test_parser_rejects_malformed_adapters(state, message):
    def mapper(stem):
        return native(stem) if stem.startswith("diffusion_model.") else None

    with pytest.raises(ValueError, match=message):
        lora.lora_pairs(state, mapper)


def test_kohya_names_resolve_against_the_model_modules():
    mapper = lora.with_kohya_names(["blocks.0.attn.wq"], native)

    assert mapper("lora_unet_blocks_0_attn_wq") == "blocks.0.attn.wq"
    assert mapper("diffusion_model.blocks.1.attn.wq") == "blocks.1.attn.wq"


# --- Alpha rule ------------------------------------------------------------------------

def pair(alpha=None, rank=4):
    return lora.lora_pairs(lora_tensors("diffusion_model.layer", rank=rank, alpha=alpha), native)["layer"]


@pytest.mark.parametrize(("alpha", "metadata_alpha", "expected"), [
    (None, None, 0.5),        # alpha defaults to the rank
    (2.0, None, 0.25),        # the per-key alpha tensor
    (None, 8.0, 1.0),         # the file's ss_network_alpha
    (2.0, 8.0, 0.25),         # the alpha tensor wins over the metadata
])
def test_lora_scale_follows_kohya_alpha_precedence(alpha, metadata_alpha, expected):
    assert lora.lora_scale(pair(alpha), 0.5, metadata_alpha) == pytest.approx(expected)


def test_full_matrix_lokr_scale_ignores_alpha():
    lokr = lora.lora_pairs({
        "layer.lokr_w1": torch.ones(2, 2),
        "layer.lokr_w2": torch.ones(2, 2),
        "layer.alpha": torch.tensor(99840.0),
    }, str)["layer"]

    assert lora.lora_scale(lokr, 0.75, 32.0) == 0.75


@pytest.mark.parametrize(("metadata", "expected"), [
    (None, None),
    ({}, None),
    ({"ss_network_alpha": "32"}, 32.0),
    ({"ss_network_alpha": "1.6"}, 1.6),
    ({"ss_network_alpha": "None"}, None),
    ({"ss_network_alpha": "0"}, None),
    ({"ss_network_alpha": "-4"}, None),
    ({"ss_network_alpha": "inf"}, None),
])
def test_network_alpha_reads_positive_finite_metadata(metadata, expected):
    assert lora.network_alpha(metadata) == expected


def test_load_lora_file_reads_tensors_and_network_alpha(tmp_path):
    path = tmp_path / "adapter.safetensors"
    tensors = lora_tensors("diffusion_model.layer")
    save_file(tensors, str(path), metadata={"ss_network_alpha": "1.0", "ss_network_dim": "2"})

    adapter = lora.load_lora_file(path)

    assert adapter.network_alpha == 1.0
    assert adapter.tensors.keys() == tensors.keys()


def test_apply_lora_uses_metadata_alpha_without_alpha_tensors():
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 6, bias=False)
    before = model.layer.weight.detach().clone()
    tensors = lora_tensors("diffusion_model.layer", rank=2)

    lora.apply_lora(model, lora.LoraFile(tensors, network_alpha=1.0), 0.8, native)

    expected = before + 0.8 * 0.5 * (
        tensors["diffusion_model.layer.lora_B.weight"] @ tensors["diffusion_model.layer.lora_A.weight"]
    )
    assert torch.allclose(model.layer.weight, expected, atol=1e-6)


# --- Header validation -----------------------------------------------------------------

def test_header_validation_checks_target_shapes_and_formats(tmp_path):
    targets = {"layer": (6, 4)}
    good = write_weight_shapes(tmp_path / "good.safetensors", {
        "diffusion_model.layer.lora_A.weight": (2, 4),
        "diffusion_model.layer.lora_B.weight": (6, 2),
        "diffusion_model.layer.alpha": (),
    })
    lokr = write_weight_shapes(tmp_path / "lokr.safetensors", {
        "diffusion_model.layer.lokr_w1": (2, 2),
        "diffusion_model.layer.lokr_w2": (3, 2),
    })
    wrong = write_weight_shapes(tmp_path / "wrong.safetensors", {
        "diffusion_model.layer.lora_A.weight": (2, 5),
        "diffusion_model.layer.lora_B.weight": (6, 2),
    })
    foreign = write_weight_shapes(tmp_path / "foreign.safetensors", {
        "diffusion_model.other.lora_A.weight": (2, 4),
        "diffusion_model.other.lora_B.weight": (6, 2),
    })

    lora.validate_lora_file(good, native, targets, label="Test")
    lora.validate_lora_file(lokr, native, targets, label="Test")
    with pytest.raises(ValueError, match="Test does not support LoKR"):
        lora.validate_lora_file(lokr, native, targets, label="Test", lokr=False)
    with pytest.raises(ValueError, match=r"has shape \(6, 5\), but Test requires \(6, 4\)"):
        lora.validate_lora_file(wrong, native, targets, label="Test")
    with pytest.raises(ValueError, match="not compatible with Test: other"):
        lora.validate_lora_file(foreign, native, targets, label="Test")


def test_meta_weight_shapes_builds_without_memory():
    shapes = lora.meta_weight_shapes(lambda: torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.LayerNorm(5)))

    assert shapes == {"0": (5, 3), "1": (5,)}


# --- Family key mappers ----------------------------------------------------------------

@pytest.mark.parametrize(("stem", "target"), [
    ("lora_unet_layers_3_proj_q", "layers.3.q"),
    ("lora_unet_layers_3_ffn_down", "layers.3.ffn_down"),
    ("lora_unet_layers_0_proj_qkv", "layers.0.qkv"),
    ("diffusion_model.layers.7.proj.ffn_up_gate", "layers.7.ffn_up_gate"),
    ("transformer.layers.7.o", "layers.7.o"),
    ("model.diffusion_model.layers.1.proj.v", "layers.1.v"),
    ("layers.2.k", "layers.2.k"),
    ("diffusion_model.layers.2.norm1", None),
    ("diffusion_model.text_embedder.proj", None),
    ("lora_unet_layers_x_proj_q", None),
])
def test_moss_key_mapper(stem, target):
    assert moss_lora.lora_target(stem) == target


def test_moss_lora_targets_come_from_the_meta_model():
    from imago.models.moss_image import MOSSImageTransformer

    with torch.device("meta"):
        defaults = MOSSImageTransformer()
    targets = moss_lora.lora_targets()
    layers = len(defaults.layers)
    dim, ffn_dim = defaults.config.dim, defaults.config.ffn_dim

    assert len(targets) == 7 * layers
    assert targets[f"layers.{layers - 1}.q"] == (dim, dim)
    assert targets["layers.0.qkv"] == (3 * dim, dim)
    assert targets["layers.0.ffn_up_gate"] == (2 * ffn_dim, dim)
    assert targets["layers.0.ffn_down"] == (dim, ffn_dim)
    assert f"layers.{layers}.q" not in targets


def test_moss_lora_validation_rejects_lokr_and_unknown_layers(tmp_path):
    good = write_weight_shapes(tmp_path / "good.safetensors", {
        "lora_unet_layers_0_proj_qkv.lora_down.weight": (4, 3072),
        "lora_unet_layers_0_proj_qkv.lora_up.weight": (9216, 4),
        "lora_unet_layers_0_proj_qkv.alpha": (),
    })
    lokr = write_weight_shapes(tmp_path / "lokr.safetensors", {
        "diffusion_model.layers.0.q.lokr_w1": (48, 48),
        "diffusion_model.layers.0.q.lokr_w2": (64, 64),
    })
    beyond = write_weight_shapes(tmp_path / "beyond.safetensors", {
        "diffusion_model.layers.42.q.lora_A.weight": (4, 3072),
        "diffusion_model.layers.42.q.lora_B.weight": (3072, 4),
    })

    moss_lora.validate_moss_lora(good)
    with pytest.raises(ValueError, match="MOSS does not support LoKR"):
        moss_lora.validate_moss_lora(lokr)
    with pytest.raises(ValueError, match="not compatible with MOSS: layers.42.q"):
        moss_lora.validate_moss_lora(beyond)


@pytest.mark.parametrize(("stem", "target"), [
    ("text_encoders.transformer.model.layers.0.self_attn.q_proj", "text:layers.0.self_attn.q_proj"),
    ("text_encoders.transformer.visual.blocks.0.attn.qkv", "visual:blocks.0.attn.qkv"),
    ("model.visual.blocks.1.mlp.fc1", "visual:blocks.1.mlp.fc1"),
    ("model.language_model.layers.2.mlp.up_proj", "text:layers.2.mlp.up_proj"),
    ("language_model.layers.2.mlp.up_proj", "text:layers.2.mlp.up_proj"),
    ("model.layers.3.mlp.down_proj", "text:layers.3.mlp.down_proj"),
    ("diffusion_model.blocks.0.attn.wq", None),
])
def test_text_encoder_key_mapper(stem, target):
    assert Qwen3VLTextEncoder.lora_target(stem) == target


# --- MOSS INT8 text encoder ------------------------------------------------------------

def _marker(config):
    return torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)


def _old_int8_text_encoder_parse(path):
    """The hand-rolled parser the shared one replaced, for equivalence."""
    from safetensors.torch import load_file

    raw = load_file(str(path))
    for key in [k for k in raw if k.startswith("visual.")]:
        raw.pop(key)
    quantized = {}
    for prefix in sorted({k[:-len(".comfy_quant")] for k in raw if k.endswith(".comfy_quant")}):
        weight = raw.pop(prefix + ".weight")
        scale = raw.pop(prefix + ".weight_scale")
        config = json.loads(bytes(raw.pop(prefix + ".comfy_quant").tolist()).decode())
        quantized[prefix + ".weight"] = (weight, scale, int(config.get("convrot_groupsize", 256)))
    return quantized, raw


def _int8_text_encoder(path, *, group_size=16, scale_rows=8):
    torch.manual_seed(0)
    config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group_size}
    state = {
        "language_model.embed_tokens.weight": torch.randn(10, 32).to(torch.bfloat16),
        "language_model.norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "language_model.layers.0.input_layernorm.weight": torch.ones(32),
        "visual.blocks.0.attn.qkv.weight": torch.randn(96, 32).to(torch.bfloat16),
    }
    for name in ("q_proj", "k_proj"):
        prefix = f"language_model.layers.0.self_attn.{name}"
        state[prefix + ".weight"] = torch.randint(-127, 127, (8, 32), dtype=torch.int8)
        state[prefix + ".weight_scale"] = torch.rand(scale_rows) + 0.5
        state[prefix + ".comfy_quant"] = _marker(config)
    save_file(state, str(path), metadata={"quantization": json.dumps(config)})
    return path


def test_moss_int8_text_encoder_parse_matches_the_replaced_parser(tmp_path):
    path = _int8_text_encoder(tmp_path / "te.safetensors")
    old_quantized, old_rest = _old_int8_text_encoder_parse(path)

    checkpoint = _read_int8_text_encoder(path)

    assert checkpoint.kind == "int8"
    assert set(checkpoint.int8_specs) == set(old_quantized)
    for key, (weight, scale, group_size) in old_quantized.items():
        spec = checkpoint.int8_specs[key]
        assert torch.equal(checkpoint.state[key], weight)
        assert torch.equal(spec.scale.reshape(-1, 1), scale.float().reshape(-1, 1))
        assert spec.group_size == group_size and spec.convrot
    rest = {k: v for k, v in checkpoint.state.items() if k not in checkpoint.int8_specs}
    assert rest.keys() == old_rest.keys()
    for key, value in old_rest.items():
        assert rest[key].dtype == value.dtype and torch.equal(rest[key], value)


@pytest.mark.parametrize(("options", "message"), [
    ({"group_size": 12}, "invalid ConvRot group size"),
    ({"group_size": 64}, "not divisible by ConvRot group size"),
    ({"scale_rows": 4}, "row scales"),
])
def test_moss_int8_text_encoder_parse_validates_convrot_specs(tmp_path, options, message):
    path = _int8_text_encoder(tmp_path / "te.safetensors", **options)

    with pytest.raises(ValueError, match=message):
        _read_int8_text_encoder(path)


def test_moss_int8_text_encoder_rejects_unquantized_files(tmp_path):
    path = tmp_path / "te.safetensors"
    save_file({"language_model.norm.weight": torch.ones(4)}, str(path))

    with pytest.raises(ValueError, match="not INT8 ConvRot"):
        _read_int8_text_encoder(path)


def test_checkpoint_prefixes_strip_to_the_model_module_name():
    from imago.quantization import strip_checkpoint_prefix

    for key in ("model.diffusion_model.layers.0.q.weight", "diffusion_model.layers.0.q.weight",
                "transformer.layers.0.q.weight", "layers.0.q.weight"):
        assert strip_checkpoint_prefix(key) == "layers.0.q.weight"
    assert strip_checkpoint_prefix("transformer_blocks.0.weight") == "transformer_blocks.0.weight"


def test_low_rank_adapters_run_beside_plain_and_packed_linears():
    from torch import nn

    from imago.quantization import AdaptedLinear, attach_low_rank_adapter

    class Packed(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features, self.input_dtype = 4, 3, torch.float32
            self.register_buffer("qweight", torch.zeros(3, 4, dtype=torch.int8))
            self.adapters = nn.ModuleList()

        def add_adapter(self, adapter):
            self.adapters.append(adapter)

    model = nn.Module()
    model.block = nn.ModuleDict({"q": nn.Linear(4, 3, bias=False), "packed": Packed(), "act": nn.GELU()})
    base = model.block["q"]
    down, up = torch.randn(2, 4), torch.randn(3, 2)
    attach_low_rank_adapter(model, "block.q", down, up, 0.5, torch.float64)
    attach_low_rank_adapter(model, "block.q", down, up, 0.25)
    wrapped = model.block["q"]
    assert isinstance(wrapped, AdaptedLinear) and wrapped.linear is base and len(wrapped.adapters) == 2
    assert not wrapped._forward_hooks and torch.equal(wrapped.weight, base.weight)
    x = torch.randn(5, 4)
    expected = (base(x).double() + 0.75 * (x.double() @ down.double().T @ up.double().T)).float()
    torch.testing.assert_close(wrapped(x), expected)

    attach_low_rank_adapter(model, "block.packed", down, up, 1.0)
    assert len(model.block["packed"].adapters) == 1
    with pytest.raises(TypeError, match="not a linear layer"):
        attach_low_rank_adapter(model, "block.act", down, up, 1.0)
    with pytest.raises(ValueError, match="produced shape"):
        attach_low_rank_adapter(model, "block.q", down, up[:2], 1.0)
