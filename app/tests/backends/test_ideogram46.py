"""Unit tests for the Ideogram 4.6 dev model, backend, schedule, and bundles."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from imago import bundles, memory_admission, planning, sampling, validation, workflow_config
from imago.backends import registry
from imago.backends.base import RedrawRequest, RenderInputs, RenderRequest
from imago.backends.refine_tiling import redraw
from imago.backends.render_planning import DenoisePhase, DenoiseProgram, GuidancePlan, guidance_plan
from imago.backends.ideogram46 import (
    Ideogram46Backend,
    Ideogram46Models,
    Ideogram46Runtime,
    compile_render,
    encode_text,
    format_prompt_style,
)
from imago.backends.ideogram46_contract import (
    DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
    DESCRIPTOR as IDEOGRAM46_DESCRIPTOR,
)
from imago.model_layout import parse_checkpoint_display
from imago.models.ideogram46 import (
    DETAIL_MU,
    DETAIL_STD,
    IMAGE_POSITION_OFFSET,
    LATENT_SCALE,
    LATENT_SHIFT,
    QWEN3_VL_ACTIVATION_LAYERS,
    Ideogram46Config,
    Ideogram46Transformer,
    build_sequence_positions,
    fuse_diffusers_attention_keys,
    load_ideogram46_transformer,
    normalize_and_pack_reference_latent,
    patch_and_normalize_latent,
    schedule_params_for,
    schedule_sigmas,
    unpatch_and_denormalize_latent,
)
from imago.models.qwen_chat import chat_conversation
from imago.models.text_encoder import LayerOutputs, Qwen3VLTextEncoder
from imago.tiled_redraw import TiledRedrawParams
from imago import workflows


# The declared bundle names Ideogram's shared text encoder, VAE and adapter.
_BUNDLE = bundles.declared_bundle("ideogram-46-dev")
DEFAULT_IDEOGRAM46_TEXT_ENCODER = _BUNDLE.component("text_encoder").name
DEFAULT_IDEOGRAM46_VAE = _BUNDLE.component("vae").name
DEFAULT_IDEOGRAM46_MAGIC_PROMPT_LORA = _BUNDLE.component("magic_prompt_lora").name


def validate_settings(cfg: workflow_config.WorkflowConfig) -> None:
    """Every backend's requests are checked from its descriptor by planning."""
    planning.resolve_execution_plan(cfg)


def _render_inputs(**updates) -> RenderInputs:
    """A default configuration's render inputs, seed 0, with ``updates``."""
    from dataclasses import replace

    return replace(RenderInputs.from_config(workflow_config.WorkflowConfig(), "text"), **{"seed": 0, **updates})


def _tiny_config() -> Ideogram46Config:
    return Ideogram46Config(
        emb_dim=64,
        num_layers=2,
        num_heads=2,
        intermediate_size=128,
        adaln_dim=16,
        in_channels=128,
        ref_in_channels=512,
        llm_features_dim=52,
        rope_theta=5_000_000.0,
        mrope_section=(6, 5, 5),
        norm_eps=1e-5,
    )


def test_full_config_matches_exact_461_tensor_checkpoint_layout():
    with torch.device("meta"):
        model = Ideogram46Transformer(Ideogram46Config())
    sd = model.state_dict()
    assert len(sd) == 461

    expected_top_level = {
        "adaln_proj.weight": (512, 4608),
        "adaln_proj.bias": (512,),
        "embed_image_indicator.weight": (2, 4608),
        "reference_latent_indicator.weight": (2, 4608),
        "input_proj.weight": (4608, 128),
        "input_proj.bias": (4608,),
        "ref_latent_proj.weight": (4608, 512),
        "ref_latent_proj.bias": (4608,),
        "llm_cond_norm.weight": (53248,),
        "llm_cond_proj.weight": (4608, 53248),
        "llm_cond_proj.bias": (4608,),
        "t_embedding.mlp_in.weight": (4608, 4608),
        "t_embedding.mlp_in.bias": (4608,),
        "t_embedding.mlp_out.weight": (4608, 4608),
        "t_embedding.mlp_out.bias": (4608,),
        "final_layer.adaln_modulation.weight": (4608, 512),
        "final_layer.adaln_modulation.bias": (4608,),
        "final_layer.linear.weight": (128, 4608),
        "final_layer.linear.bias": (128,),
    }
    for key, shape in expected_top_level.items():
        assert tuple(sd[key].shape) == shape

    expected_layer = {
        "adaln_modulation.weight": (18432, 512),
        "adaln_modulation.bias": (18432,),
        "attention.qkv.weight": (13824, 4608),
        "attention.o.weight": (4608, 4608),
        "attention.norm_q.weight": (256,),
        "attention.norm_k.weight": (256,),
        "attention_norm1.weight": (4608,),
        "attention_norm2.weight": (4608,),
        "ffn_norm1.weight": (4608,),
        "ffn_norm2.weight": (4608,),
        "feed_forward.w1.weight": (12288, 4608),
        "feed_forward.w2.weight": (4608, 12288),
        "feed_forward.w3.weight": (12288, 4608),
    }
    for i in range(34):
        for suffix, shape in expected_layer.items():
            assert tuple(sd[f"layers.{i}.{suffix}"].shape) == shape


#: Token kinds of the reference implementation's full-sequence forward.
OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
INPUT_IMAGE_LATENT_INDICATOR = 5


def _full_sequence_forward(model, llm_features, x, ref_latents, t, position_ids, indicator):
    """The reference implementation's forward over one ``[text | references |
    image]`` sequence, every token projected by its kind: the oracle
    ``forward_step`` must match."""
    dtype = model.embed_image_indicator.weight.dtype
    is_img = indicator == OUTPUT_IMAGE_INDICATOR
    is_ref = indicator == INPUT_IMAGE_LATENT_INDICATOR
    is_llm = indicator == LLM_TOKEN_INDICATOR
    h = torch.zeros((x.shape[0], x.shape[1], model.config.emb_dim), dtype=dtype)
    h = torch.where(is_llm.unsqueeze(-1), model.llm_cond_proj(model.llm_cond_norm(llm_features.to(dtype))), h)
    h = torch.where(is_ref.unsqueeze(-1), model.ref_latent_proj(ref_latents.to(dtype)), h)
    h = torch.where(is_img.unsqueeze(-1), model.input_proj(x.to(dtype)), h)
    h = h + model.embed_image_indicator(is_img.long()) + model.reference_latent_indicator(is_ref.long())
    adaln_input = model._embed_timestep(t.to(dtype=torch.float32))
    cos, sin = model.rotary_emb(position_ids)
    return model.final_layer(model._run_blocks(h, adaln_input, cos, sin), adaln_input)


def test_forward_step_matches_reference_forward_for_t2i_and_edit():
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = Ideogram46Transformer(cfg).eval()

    n_txt, grid_h, grid_w = 5, 2, 2
    n_img = grid_h * grid_w
    ref_grids = [(2, 2)]
    n_ref = 4
    total = n_txt + n_ref + n_img

    llm_txt = torch.randn(1, n_txt, cfg.llm_features_dim)
    ref_tok = torch.randn(1, n_ref, cfg.ref_in_channels)
    x_img = torch.randn(1, n_img, cfg.in_channels)
    t = torch.tensor([0.35], dtype=torch.float32)

    pos_ids = build_sequence_positions(n_txt, ref_grids, grid_h, grid_w)

    # Full-sequence reference tensors
    llm_full = torch.zeros(1, total, cfg.llm_features_dim)
    llm_full[:, :n_txt] = llm_txt
    ref_full = torch.zeros(1, total, cfg.ref_in_channels)
    ref_full[:, n_txt : n_txt + n_ref] = ref_tok
    x_full = torch.zeros(1, total, cfg.in_channels)
    x_full[:, -n_img:] = x_img
    ind = torch.cat([
        torch.full((1, n_txt), LLM_TOKEN_INDICATOR, dtype=torch.long),
        torch.full((1, n_ref), INPUT_IMAGE_LATENT_INDICATOR, dtype=torch.long),
        torch.full((1, n_img), OUTPUT_IMAGE_INDICATOR, dtype=torch.long),
    ], dim=1)

    with torch.no_grad():
        ref_out = _full_sequence_forward(model, llm_full, x_full, ref_full, t, pos_ids, ind)[:, -n_img:]
        llm_emb, ref_emb = model.project_conditioning(llm_txt, ref_tok)
        cos, sin = model.rotary_emb(pos_ids)
        fast_out = model.forward_step(x_img, llm_emb, ref_emb, t, cos, sin)

    assert torch.allclose(fast_out, ref_out, atol=1e-5, rtol=1e-5)

    # Also verify T2I (no references)
    pos_t2i = build_sequence_positions(n_txt, [], grid_h, grid_w)
    total_t2i = n_txt + n_img
    llm_full_t2i = torch.zeros(1, total_t2i, cfg.llm_features_dim)
    llm_full_t2i[:, :n_txt] = llm_txt
    ref_full_t2i = torch.zeros(1, total_t2i, cfg.ref_in_channels)
    x_full_t2i = torch.zeros(1, total_t2i, cfg.in_channels)
    x_full_t2i[:, -n_img:] = x_img
    ind_t2i = torch.cat([
        torch.full((1, n_txt), LLM_TOKEN_INDICATOR, dtype=torch.long),
        torch.full((1, n_img), OUTPUT_IMAGE_INDICATOR, dtype=torch.long),
    ], dim=1)

    with torch.no_grad():
        ref_t2i = _full_sequence_forward(model, llm_full_t2i, x_full_t2i, ref_full_t2i, t, pos_t2i, ind_t2i)[:, -n_img:]
        llm_emb2, ref_emb2 = model.project_conditioning(llm_txt, None)
        assert ref_emb2 is None
        cos2, sin2 = model.rotary_emb(pos_t2i)
        fast_t2i = model.forward_step(x_img, llm_emb2, None, t, cos2, sin2)

    assert torch.allclose(fast_t2i, ref_t2i, atol=1e-5, rtol=1e-5)


def test_mrope_preserves_float32_inv_freq_across_bf16_cast():
    model = Ideogram46Transformer(_tiny_config())
    model = model.to(dtype=torch.bfloat16)
    assert model.rotary_emb.inv_freq.dtype == torch.float32
    pos = build_sequence_positions(4, [], 2, 2)
    assert int(pos[:, 0, -1].min()) == IMAGE_POSITION_OFFSET
    cos, sin = model.rotary_emb(pos)
    assert cos.dtype == torch.float32
    assert sin.dtype == torch.float32


def _unfused_state(model) -> dict[str, torch.Tensor]:
    """The model's state with each fused MLP gate/up projection split back
    into the checkpoint's ``w1`` (gate) and ``w3`` (up) weights."""
    state = dict(model.state_dict())
    for key in [key for key in state if key.endswith("feed_forward._gate_up.weight")]:
        base = key[: -len("_gate_up.weight")]
        w1, w3 = state.pop(key).chunk(2, dim=0)
        state[f"{base}w1.weight"], state[f"{base}w3.weight"] = w1, w3
    return state


def test_diffusers_key_fusion_and_sharded_and_single_file_loading(tmp_path: Path):
    cfg = _tiny_config()
    model = Ideogram46Transformer(cfg).eval()
    fused_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Convert fused qkv/o into diffusers split to_q/to_k/to_v/to_out.0
    diffusers_sd: dict[str, torch.Tensor] = {}
    for k, v in fused_sd.items():
        if k.endswith(".attention.qkv.weight"):
            prefix = k[: -len(".qkv.weight")]
            q, kk, vv = v.chunk(3, dim=0)
            diffusers_sd[f"{prefix}.to_q.weight"] = q.contiguous()
            diffusers_sd[f"{prefix}.to_k.weight"] = kk.contiguous()
            diffusers_sd[f"{prefix}.to_v.weight"] = vv.contiguous()
        elif k.endswith(".attention.o.weight"):
            prefix = k[: -len(".o.weight")]
            diffusers_sd[f"{prefix}.to_out.0.weight"] = v.contiguous()
        else:
            diffusers_sd[k] = v

    re_fused = fuse_diffusers_attention_keys(diffusers_sd)
    assert set(re_fused.keys()) == set(fused_sd.keys())
    for k in fused_sd:
        assert torch.equal(re_fused[k], fused_sd[k])

    # Save as HF repo layout: <dir>/transformer/ with 2 shards + index + config.json
    repo_dir = tmp_path / "ideogram-4.6-dev"
    tr_dir = repo_dir / "transformer"
    tr_dir.mkdir(parents=True)
    keys = sorted(diffusers_sd.keys())
    mid = len(keys) // 2
    shard1 = {k: diffusers_sd[k] for k in keys[:mid]}
    shard2 = {k: diffusers_sd[k] for k in keys[mid:]}
    save_file(shard1, str(tr_dir / "diffusion_pytorch_model-00001-of-00002.safetensors"))
    save_file(shard2, str(tr_dir / "diffusion_pytorch_model-00002-of-00002.safetensors"))
    weight_map = {
        **{k: "diffusion_pytorch_model-00001-of-00002.safetensors" for k in shard1},
        **{k: "diffusion_pytorch_model-00002-of-00002.safetensors" for k in shard2},
    }
    (tr_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8",
    )
    (tr_dir / "config.json").write_text(
        json.dumps({
            "_class_name": "Ideogram46Transformer2DModel",
            "mrope_section": list(cfg.mrope_section),
            "rope_theta": cfg.rope_theta,
            "norm_eps": cfg.norm_eps,
        }),
        encoding="utf-8",
    )

    loaded_sharded = load_ideogram46_transformer(repo_dir, device="cpu", dtype=torch.float32)
    assert loaded_sharded.config == cfg
    loaded_state = _unfused_state(loaded_sharded)
    for k in fused_sd:
        assert torch.equal(loaded_state[k], fused_sd[k])

    # Also test single-file BF16 loading
    single_file = tmp_path / "ideogram_4.6_bf16.safetensors"
    save_file(fused_sd, str(single_file))
    loaded_single = load_ideogram46_transformer(single_file, device="cpu", dtype=torch.float32)
    assert loaded_single.config.emb_dim == cfg.emb_dim
    assert loaded_single.config.num_layers == cfg.num_layers


def test_prequantized_int8_convrot_checkpoint_loading(tmp_path: Path):
    from imago.quantization.int8 import regular_hadamard

    torch.manual_seed(7)
    cfg = _tiny_config()
    model = Ideogram46Transformer(cfg).eval()
    ref_sd = {k: v.detach().clone().to(torch.float32) for k, v in model.state_dict().items()}

    groupsize = 16
    hadamard = regular_hadamard(groupsize, device=torch.device("cpu"), dtype=torch.float32)
    quant_meta = torch.tensor(
        list(
            json.dumps({
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": groupsize,
            }).encode("utf-8")
        ),
        dtype=torch.uint8,
    )
    attn_meta = torch.tensor(
        list(json.dumps([{"attention": "comfy_kitchen_int8"}]).encode("utf-8")),
        dtype=torch.uint8,
    )

    quant_sd: dict[str, torch.Tensor] = {}
    quantized_bases = {
        f"layers.{i}.{suffix}"
        for i in range(cfg.num_layers)
        for suffix in (
            "adaln_modulation",
            "attention.qkv",
            "attention.o",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
        )
    }
    for k, v in ref_sd.items():
        if k.endswith(".weight") and k[: -len(".weight")] in quantized_bases:
            base = k[: -len(".weight")]
            rotated = (v.float().reshape(-1, groupsize) @ hadamard).reshape_as(v)
            scale = (rotated.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            q_weight = torch.clamp(torch.round(rotated / scale), -127, 127).to(torch.int8)
            quant_sd[f"{base}.weight"] = q_weight
            quant_sd[f"{base}.weight_scale"] = scale.to(torch.float32)
            quant_sd[f"{base}.comfy_quant"] = quant_meta.clone()
        else:
            quant_sd[k] = v
    for i in range(cfg.num_layers):
        quant_sd[f"layers.{i}.attention.comfy_attention.config"] = attn_meta.clone()

    ckpt = tmp_path / "ideogram_4.6_int8_convrot.safetensors"
    save_file(quant_sd, str(ckpt))

    loaded = load_ideogram46_transformer(
        ckpt, device="cpu", dtype=torch.float32, int8_backend="convert",
    )
    assert loaded.config.emb_dim == cfg.emb_dim
    assert loaded._checkpoint_int8_attention is True
    loaded_state = _unfused_state(loaded)
    for base in quantized_bases:
        assert torch.allclose(
            loaded_state[f"{base}.weight"], ref_sd[f"{base}.weight"], atol=0.05, rtol=0.05,
        )

    llm_txt = torch.randn(1, 4, cfg.llm_features_dim)
    x_img = torch.randn(1, 4, cfg.in_channels)
    t = torch.tensor([0.5], dtype=torch.float32)
    pos = build_sequence_positions(4, [], 2, 2)
    with torch.no_grad():
        llm_emb, _ = loaded.project_conditioning(llm_txt, None)
        cos, sin = loaded.rotary_emb(pos)
        out = loaded.forward_step(x_img, llm_emb, None, t, cos, sin)
    assert out.shape == (1, 4, cfg.in_channels)
    assert torch.isfinite(out).all()


def test_latent_norm_roundtrip_and_reference_packing():
    assert len(LATENT_SHIFT) == 128
    assert len(LATENT_SCALE) == 128

    z_tokens = torch.randn(2, 6, 128)
    z_vae = unpatch_and_denormalize_latent(z_tokens, grid_h=2, grid_w=3)
    assert z_vae.shape == (2, 32, 4, 6)
    recovered = patch_and_normalize_latent(z_vae)
    assert torch.allclose(recovered, z_tokens, atol=1e-5, rtol=1e-5)

    ref_lat = torch.randn(1, 32, 8, 12)
    ref_tokens, ref_grid = normalize_and_pack_reference_latent(ref_lat)
    assert ref_grid == (2, 3)
    assert ref_tokens.shape == (6, 512)


def test_logit_normal_schedule_and_denoise_slice():
    sigmas_512 = schedule_sigmas(512, 512)(12)
    assert len(sigmas_512) == 13
    assert 1.0 - float(sigmas_512[0]) < 0.01
    assert bool((sigmas_512[1:] < sigmas_512[:-1]).all())
    assert float(sigmas_512[-1]) == 0.0

    # Higher resolution shifts schedule toward higher noise (larger sigma at midpoint)
    sigmas_1024 = schedule_sigmas(1024, 1024)(12)
    assert sigmas_1024[6] > sigmas_512[6]

    # Partial denoise runs exactly ``steps`` intervals of the schedule
    # stretched to steps / denoise, ending clean (executed-steps semantics).
    partial = sampling.executed_sigmas(schedule_sigmas(1024, 1024), 4, 0.35)
    assert len(partial) == 5
    assert float(partial[-1]) == 0.0
    assert torch.equal(partial, schedule_sigmas(1024, 1024)(int(4 / 0.35))[-5:])


def test_diff_snapback_preserves_unedited_pixels():
    from imago.snapback import diff_snapback

    src = torch.full((1, 128, 128, 3), 0.2, dtype=torch.float32)
    edited = src.clone()
    # Edit a 40x40 bright patch in the center, plus slight global quantization drift
    edited = (edited + 0.005).clamp(0.0, 1.0)
    edited[:, 44:84, 44:84, :] = 0.9
    snapped = diff_snapback(src, edited)
    assert snapped.shape == edited.shape
    # Far corner should snap back to original 0.2 rather than drifted 0.205
    assert float((snapped[0, 5, 5] - src[0, 5, 5]).abs().max()) < 0.003
    # Center edited patch remains close to 0.9
    assert float(snapped[0, 64, 64].mean()) > 0.85


def test_ideogram46_text_encoder_template_and_layer_interleaving():
    class _FakeLayer(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.idx + 1)

    class _FakeQwenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer(i) for i in range(36)])

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = torch.zeros((input_ids.shape[0], input_ids.shape[1], 4), dtype=torch.float32)
            for layer in self.layers:
                h = layer(h)
            return h

    enc = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    nn.Module.__init__(enc)
    enc.model = _FakeQwenModel()
    enc.device = "cpu"
    enc.tokenizer = lambda text, add_special_tokens=False: {"input_ids": [1, 2, 3]}

    out = encode_text(enc, "test prompt", add_generation_prompt=True)
    assert out.shape == (1, 3, 4 * len(QWEN3_VL_ACTIVATION_LAYERS))
    # Verify exact (B, L, hidden, layer) interleaving: channel h=0..3, layer slot l=0..12
    reshaped = out.view(1, 3, 4, len(QWEN3_VL_ACTIVATION_LAYERS))
    expected_sums = [sum(range(1, idx + 2)) for idx in QWEN3_VL_ACTIVATION_LAYERS]
    for slot, expected in enumerate(expected_sums):
        assert float(reshaped[0, 0, 0, slot]) == pytest.approx(expected)


def _create_shared_pool(model_root: Path) -> None:
    """The text encoders and VAE of both declared Ideogram bundles."""
    for bundle_id in ("ideogram-46-dev", "ideogram-46-dev-int8"):
        for component in bundles.declared_bundle(bundle_id).components:
            if component.role in {"text_encoder", "vae"}:
                path = model_root / component.asset
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(component.role.encode())


def test_bundle_discovery_for_sharded_dir_and_single_file(tmp_path: Path):
    _create_shared_pool(tmp_path)

    # 1. Sharded HF repo layout under diffusion_models/ideogram46/ideogram-4.6-dev/transformer/
    tr = tmp_path / "diffusion_models" / "ideogram46" / "ideogram-4.6-dev" / "transformer"
    tr.mkdir(parents=True)
    (tr / "config.json").write_text(
        json.dumps({"_class_name": "Ideogram46Transformer2DModel", "emb_dim": 4608, "ref_in_channels": 512}),
        encoding="utf-8",
    )
    (tr / "diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(b"shard1")
    (tr / "diffusion_pytorch_model-00002-of-00002.safetensors").write_bytes(b"shard2")
    (tr / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                "b": "diffusion_pytorch_model-00002-of-00002.safetensors",
            }
        }),
        encoding="utf-8",
    )

    # 2. Single-file safetensors checkpoints (BF16 and INT8 ConvRot names)
    for fname in ("ideogram_4.6_bf16.safetensors", "ideogram_4.6_int8_convrot.safetensors"):
        single = tmp_path / "diffusion_models" / "ideogram46" / fname
        save_file(
            {
                "input_proj.weight": torch.zeros(4, 4),
                "ref_latent_proj.weight": torch.zeros(4, 4),
                "llm_cond_proj.weight": torch.zeros(4, 4),
                "embed_image_indicator.weight": torch.zeros(2, 4),
                "reference_latent_indicator.weight": torch.zeros(2, 4),
            },
            str(single),
        )

    cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )

    assert bundles.checkpoint_family(str(tmp_path), "ideogram46/ideogram-4.6-dev") == "ideogram46"
    assert bundles.checkpoint_family(str(tmp_path), "ideogram46/ideogram_4.6_bf16.safetensors") == "ideogram46"
    assert bundles.checkpoint_family(str(tmp_path), "ideogram46/ideogram_4.6_int8_convrot.safetensors") == "ideogram46"
    assert bundles.backend_for_model(str(tmp_path), "ideogram46/ideogram-4.6-dev") == "ideogram46"
    assert bundles.backend_for_model(str(tmp_path), "ideogram46/ideogram_4.6_bf16.safetensors") == "ideogram46"
    assert bundles.backend_for_model(str(tmp_path), "ideogram46/ideogram_4.6_int8_convrot.safetensors") == "ideogram46"

    found = bundles.installed_bundles(cfg, "ideogram46")
    found_models = [b.model for b in found]
    assert "ideogram46/ideogram-4.6-dev" in found_models
    assert "ideogram46/ideogram_4.6_bf16.safetensors" in found_models
    assert "ideogram46/ideogram_4.6_int8_convrot.safetensors" in found_models

    # The INT8 checkpoint is its own declared bundle; the BF16 file and the
    # undeclared sharded directory use the BF16 bundle's encoder and VAE.
    for model_name in found_models:
        resolved = bundles.resolve_bundle(cfg, model_name, "ideogram46")
        assert resolved.missing(str(tmp_path)) == ()
        expected = "qwen3-vl-8b__int8_convrot.safetensors" if "int8" in model_name else DEFAULT_IDEOGRAM46_TEXT_ENCODER
        assert resolved.component("text_encoder").name == expected
        assert resolved.component("vae").name == DEFAULT_IDEOGRAM46_VAE


def test_declared_int8_bundle_uses_its_own_text_encoder(tmp_path: Path):
    int8 = bundles.declared_bundle("ideogram-46-dev-int8")
    for component in int8.components:
        if component.optional:
            continue
        path = tmp_path / component.asset
        path.parent.mkdir(parents=True, exist_ok=True)
        if component.role == "dit":
            save_file(
                {
                    "input_proj.weight": torch.zeros(4, 4),
                    "ref_latent_proj.weight": torch.zeros(4, 4),
                    "llm_cond_proj.weight": torch.zeros(4, 4),
                    "embed_image_indicator.weight": torch.zeros(2, 4),
                    "reference_latent_indicator.weight": torch.zeros(2, 4),
                },
                str(path),
            )
        else:
            path.write_bytes(b"asset")

    cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_int8_convrot.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    resolved = bundles.resolve_bundle(cfg, "ideogram46/ideogram_4.6_int8_convrot.safetensors", "ideogram46")
    assert resolved.bundle_id == "ideogram-46-dev-int8"
    assert resolved.missing(str(tmp_path)) == ()
    assert resolved.component("text_encoder").name == "qwen3-vl-8b__int8_convrot.safetensors"
    assert resolved.component("vae").name == DEFAULT_IDEOGRAM46_VAE

    # Validation & execution planning succeed cleanly for T2I, Edit, and Refine
    validation.validate_settings(cfg)
    plan = planning.resolve_execution_plan(cfg)
    assert plan.render.foundation.backend_id == "ideogram46"
    assert plan.render.denoise.program_id == "ideogram-4.6"

    edit_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_int8_convrot.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    ).with_references("instruction", (("source", "ref1.png", ""), ("reference", "ref2.png", "")))
    edit_plan = planning.resolve_execution_plan(edit_cfg)
    assert edit_plan.render.conditioning.protocol == "edit"
    assert edit_plan.render.conditioning.reference_roles == ("source", "reference-1")

    refine_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_int8_convrot.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
        run_tiled_redraw=True,
        tiled_redraw_steps=12,
        tiled_redraw_denoise=0.35,
        tiled_redraw_sampler_name="euler",
        tiled_redraw_scheduler="logit_normal",
    )
    validation.validate_settings(refine_cfg)


def test_validation_rejects_unsupported_settings():
    """Ideogram declares its limits; the generic checks enforce them."""
    base = dict(prompt_adherence_strength=0.0,
        dit_model_name="ideogram46/ideogram-4.6-dev",
        loras=[],
        width=1024,
        height=1024,
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    validate_settings(workflow_config.WorkflowConfig(**base))
    # Detail schedule + tapered CFG (e.g. Fine Cinema preset) are supported.
    validate_settings(
        workflow_config.WorkflowConfig(
            **{
                **base,
                "steps": 16,
                "cfg": 1.35,
                "sampler_name": "er_sde",
                "scheduler": "logit_normal_detail",
            }
        )
    )

    with pytest.raises(ValueError, match="CFG"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "cfg": 0.5}))
    with pytest.raises(ValueError, match="sampler must be one of"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "sampler_name": "bogus_sampler"}))
    with pytest.raises(ValueError, match="logit_normal"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "scheduler": "simple"}))
    with pytest.raises(ValueError, match="multiples of 16"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "width": 1000, "height": 1000}))
    with pytest.raises(ValueError, match="at least 256px"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "width": 128, "height": 256}))
    with pytest.raises(ValueError, match="aspect ratio"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "width": 2048, "height": 256}))
    with pytest.raises(ValueError, match="does not support LoRAs"):
        validate_settings(workflow_config.WorkflowConfig(**{**base, "loras": (("a.safetensors", 1.0),)}))
    edit = workflow_config.WorkflowConfig(**base)
    with pytest.raises(ValueError, match="does not take 'mask' images"):
        validate_settings(edit.with_references(
            "instruction", (("source", "s.png", ""), ("mask", "m.png", "")),
        ))
    with pytest.raises(ValueError, match="at most 9 'reference'"):
        validate_settings(edit.with_references(
            "instruction",
            (("source", "s.png", ""), *(("reference", f"r{i}.png", "") for i in range(10))),
        ))


def test_backend_prepare_render_sample_and_redraw_with_mocks(tmp_path: Path):
    cfg = _tiny_config()
    dit = Ideogram46Transformer(cfg).eval()

    class _FakeTextEncoder:
        def layer_outputs(self, _conversation: str, layers, **_kwargs):
            return LayerOutputs(tuple(torch.randn(1, 6, cfg.llm_features_dim // len(layers)) for _ in layers), [], _conversation)

    class _FakeVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def encode(self, x: torch.Tensor):
            b, _, h, w = x.shape
            mean = torch.zeros((b, 32, h // 8, w // 8), dtype=torch.float32)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mean))

        def decode(self, z: torch.Tensor, return_dict: bool = False):
            b, _, lh, lw = z.shape
            out = torch.zeros((b, 3, lh * 8, lw * 8), dtype=torch.float32)
            return (out,) if not return_dict else SimpleNamespace(sample=out)

    models = Ideogram46Models(
        dit=tmp_path / "dit",
        text_encoder=tmp_path / "te.safetensors",
        vae=tmp_path / "vae.safetensors",
        device="cpu",
        dtype=torch.float32,
    )
    runtime = Ideogram46Runtime(models)
    runtime.install("dit", dit)
    runtime.install("text_encoder", _FakeTextEncoder())
    runtime.install("vae", _FakeVAE())

    backend = Ideogram46Backend()
    _create_shared_pool(tmp_path)
    wf_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram-4.6-dev",
        width=64,
        height=64,
        steps=2,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    # Build a synthetic plan for 64x64 test execution
    denoise_plan = DenoiseProgram(
        "ideogram-4.6", 1, "euler", "logit_normal", 2, 1.0, (DenoisePhase(0, 2),),
        guidance=GuidancePlan("none", 1.0),
    )
    fake_plan = SimpleNamespace(
        render=SimpleNamespace(denoise=denoise_plan),
        intent=SimpleNamespace(batch_size=1),
    )
    req = RenderRequest(
        plan=fake_plan,
        inputs=_render_inputs(vae_degrid=False),
        prompt="a bright red cube",
        width=64,
        height=64,
        references=(),
    )
    session = backend.prepare_render(
        runtime, req, stage=lambda _name: nullcontext(), say=lambda _msg: None,
    )
    img = session.decode(session.sample_latent(42))
    assert img.shape == (1, 64, 64, 3)

    # Single-reference edit (also exercises snapback)
    ref_img = torch.full((1, 256, 256, 3), 0.4, dtype=torch.float32)
    edit_req = RenderRequest(
        plan=fake_plan,
        inputs=_render_inputs(reference_mode="instruction", reference_source_size=True, vae_degrid=False),
        prompt="make it brighter",
        width=256,
        height=256,
        references=(ref_img,),
        reference_keys=("sha256-ref",),
    )
    edit_session = backend.prepare_render(
        runtime, edit_req, stage=lambda _name: nullcontext(), say=lambda _msg: None,
    )
    assert edit_session.snapback_source is not None
    assert edit_session.sample_args["ref_grids"] == ((8, 8),)
    edited = edit_session.decode(edit_session.sample_latent(7))
    assert edited.shape == (1, 256, 256, 3)

    # Redraw / refine
    redraw_req = RedrawRequest(
        image=torch.full((1, 256, 256, 3), 0.5, dtype=torch.float32),
        conditioning=runtime.encode_prompt("crisp texture"),
        negative=runtime.encode_negative("blurry"),
        upscale_model=None,
        params=TiledRedrawParams(
            steps=2,
            denoise=0.5,
            cfg=1.35,
            seed=11,
            upscale_by=1.0,
            sampler_name="euler",
            scheduler="logit_normal_detail",
        ),
        guidance=guidance_plan(1.35),
        vae_degrid=False,
    )
    refined = redraw(backend.descriptor.refine_tiling, runtime, redraw_req)
    assert refined.shape == (1, 256, 256, 3)


def test_logit_normal_detail_schedule_and_tapered_cfg_with_independent_mrope(tmp_path: Path):
    assert schedule_params_for("logit_normal") == (1.25, 2.25)
    assert schedule_params_for("logit_normal_detail") == (DETAIL_MU, DETAIL_STD)
    with pytest.raises(ValueError, match="unknown Ideogram 4.6 scheduler"):
        schedule_params_for("simple")

    # Detail schedule spends more steps in mid-to-low noise than stock logit_normal.
    stock_sigmas = schedule_sigmas(1024, 1024)(16)
    detail_sigmas = schedule_sigmas(1024, 1024, mu=DETAIL_MU, std=DETAIL_STD)(16)
    assert float(detail_sigmas[8]) < float(stock_sigmas[8])
    assert float(detail_sigmas[-1]) == 0.0

    # compile_render honors CFG=1.0 -> guidance.none and CFG>1.0 -> guidance.cfg.
    stock_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    cinema_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        loras=[],
        steps=16,
        cfg=1.35,
        sampler_name="er_sde",
        scheduler="logit_normal_detail",
        negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
    )
    assert compile_render(stock_cfg).denoise.guidance == GuidancePlan("none", 1.0)
    assert compile_render(cinema_cfg).denoise.guidance == GuidancePlan("cfg", 1.35)
    assert compile_render(cinema_cfg).denoise.scheduler == "logit_normal_detail"

    # Tapered CFG uses independent MRoPE lengths and tapers off after 75% of steps.
    torch.manual_seed(0)
    cfg = _tiny_config()
    dit = Ideogram46Transformer(cfg).eval()
    models = Ideogram46Models(
        dit=tmp_path / "dit",
        text_encoder=tmp_path / "te.safetensors",
        vae=tmp_path / "vae.safetensors",
        device="cpu",
        dtype=torch.float32,
    )
    runtime = Ideogram46Runtime(models)
    runtime.install("dit", dit)

    pos_feat = torch.randn(1, 7, cfg.llm_features_dim)
    neg_feat = torch.randn(1, 3, cfg.llm_features_dim)

    seen_text_lens: list[int] = []
    orig_forward_step = dit.forward_step

    def _counting_forward_step(x_img, llm_embeds, ref_embeds, t, cos, sin):
        seen_text_lens.append(int(llm_embeds.shape[1]))
        return orig_forward_step(x_img, llm_embeds, ref_embeds, t, cos, sin)

    dit.forward_step = _counting_forward_step  # type: ignore[method-assign]

    # CFG=1.0 fast path: strictly 4 DiT forward passes, zero negative branch evaluations.
    out_nocfg = runtime.sample_latent(
        pos_feat,
        width=64,
        height=64,
        steps=4,
        seed=42,
        sampler_name="euler",
        scheduler="logit_normal_detail",
        batch_size=1,
        negative=neg_feat,
        guidance=guidance_plan(1.0),
    )
    assert seen_text_lens == [7, 7, 7, 7]

    # CFG=1.35 with 75% taper over 4 Euler steps: 3 dual passes (pos+neg) + 1 final pos-only polish = 7 calls.
    seen_text_lens.clear()
    out_cfg = runtime.sample_latent(
        pos_feat,
        width=64,
        height=64,
        steps=4,
        seed=42,
        sampler_name="euler",
        scheduler="logit_normal_detail",
        batch_size=1,
        negative=neg_feat,
        guidance=guidance_plan(1.35, cutoff=0.75),
    )
    assert seen_text_lens == [7, 3, 7, 3, 7, 3, 7]
    assert not torch.allclose(out_cfg, out_nocfg)


def test_ideogram46_structured_json_prompt_styles_and_magic_prompt_merge(tmp_path: Path):
    from imago.prompt_styles import PROMPT_STYLE_PRESETS

    # 1. All 16 curated cinema styles format into native Ideogram 4.6 JSON captions.
    for preset in PROMPT_STYLE_PRESETS:
        formatted = format_prompt_style("故宫红墙下的少女，自然电影光影", preset.style_id)
        parsed = json.loads(formatted)
        assert parsed["high_level_description"] == "故宫红墙下的少女，自然电影光影"
        sd = parsed["style_description"]
        assert sd["medium"] == "photograph"
        assert sd["aesthetics"] and sd["lighting"] and sd["photo"]
        assert len(sd["color_palette"]) == 5
        assert all(c.startswith("#") and len(c) == 7 for c in sd["color_palette"])
        # Idempotent re-application and UTF-8 preservation.
        assert "故宫红墙" in formatted
        assert format_prompt_style(formatted, preset.style_id) == formatted

    # 2. "off" leaves prompts untouched; "custom" uses standard prose prefixing.
    assert format_prompt_style("a red apple", "off") == "a red apple"
    assert format_prompt_style("a red apple", "custom", "35mm still,") == "35mm still, a red apple"

    # 3. Existing Ideogram JSON caption receives merged style_description cleanly.
    existing = json.dumps(
        {
            "high_level_description": "A rainy alley",
            "compositional_deconstruction": {"background": "wet stone", "elements": []},
        },
        separators=(",", ":"),
    )
    merged = json.loads(format_prompt_style(existing, "director-wong-kar-wai"))
    assert merged["compositional_deconstruction"]["background"] == "wet stone"
    assert "Wong Kar-wai" in merged["style_description"]["aesthetics"]

    # 4. WorkflowConfig dispatches through descriptor.prompt_style_formatter for T2I,
    # defers when magic_prompt=True, and leaves edit instructions unstyled.
    t2i_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        prompt="A lone traveler in misty bamboo",
        prompt_style="genre-wuxia-jianghu",
        magic_prompt=False,
    )
    t2i_effective = json.loads(t2i_cfg.resolve_effective_prompt())
    assert t2i_effective["high_level_description"] == "A lone traveler in misty bamboo"
    assert "wuxia" in t2i_effective["style_description"]["aesthetics"].lower()

    magic_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        prompt="A lone traveler in misty bamboo",
        prompt_style="genre-wuxia-jianghu",
        magic_prompt=True,
    )
    assert magic_cfg.resolve_effective_prompt() == "A lone traveler in misty bamboo"

    edit_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        prompt="Turn the coat crimson",
        prompt_style="director-zhang-yimou",
        magic_prompt=False,
    ).with_references("instruction", (("source", "src.png", ""),))
    # An instruction edits the source; a style describing a picture would override it.
    assert edit_cfg.resolve_effective_prompt() == "Turn the coat crimson"

    # 5. prepare_render encodes negative when CFG>1 and merges style_description onto Magic Prompt output.
    encoded_prompts: list[str] = []

    class _RecordingEncoder:
        def layer_outputs(self, conversation: str, layers, **_kwargs):
            encoded_prompts.append(conversation)
            return LayerOutputs(tuple(torch.zeros(1, 4, 4) for _ in layers), [], conversation)

    lora_file = tmp_path / "magic.safetensors"
    lora_file.write_bytes(b"placeholder")
    models = Ideogram46Models(
        dit=tmp_path / "dit",
        text_encoder=tmp_path / "te.safetensors",
        vae=tmp_path / "vae.safetensors",
        magic_prompt_lora=lora_file,
        device="cpu",
        dtype=torch.float32,
    )
    runtime = Ideogram46Runtime(models)
    runtime.install("text_encoder", _RecordingEncoder())
    # prepare_render loads the DiT while the prompt encodes.
    runtime.install("dit", object())
    runtime.expand_magic_prompt = lambda *_a, **_kw: existing  # type: ignore[method-assign]

    backend = Ideogram46Backend()
    denoise_plan = DenoiseProgram(
        "ideogram-4.6", 1, "er_sde", "logit_normal_detail", 16, 1.35, (DenoisePhase(0, 16),),
        guidance=GuidancePlan("cfg", 1.35),
    )
    fake_plan = SimpleNamespace(
        render=SimpleNamespace(denoise=denoise_plan),
        intent=SimpleNamespace(batch_size=1),
    )
    req = RenderRequest(
        plan=fake_plan,
        inputs=_render_inputs(
            magic_prompt=True,
            prompt_style="director-wes-anderson",
            negative_prompt="blurry, deformed hands",
            vae_degrid=False,
        ),
        prompt="A grand hotel concierge",
        width=1024,
        height=576,
        references=(),
    )
    session = backend.prepare_render(
        runtime, req, stage=lambda _name: nullcontext(), say=lambda _msg: None,
    )
    session_prompt = json.loads(session.rendered_prompt)
    assert session_prompt["compositional_deconstruction"]["background"] == "wet stone"
    assert "Wes Anderson" in session_prompt["style_description"]["aesthetics"]
    assert session.sample_args["scheduler"] == "logit_normal_detail"
    assert session.sample_args["guidance"].scale == 1.35
    assert session.sample_args["negative"] is not None
    assert len(encoded_prompts) == 2
    assert "blurry, deformed hands" in encoded_prompts[1]


def test_descriptor_workflows_and_display_helpers():
    assert registry.descriptor_for("ideogram46") is IDEOGRAM46_DESCRIPTOR
    assert IDEOGRAM46_DESCRIPTOR.latent_arch == "flux2_32ch"
    assert registry.get_backend("ideogram46").edit_canvas_dimensions(1000, 500, None) == (992, 496)
    assert parse_checkpoint_display("ideogram46/ideogram-4.6-dev") == ("Ideogram 4.6 Dev", "")
    assert parse_checkpoint_display("ideogram46/ideogram-4.6-dev__bf16.safetensors") == (
        "Ideogram 4.6 Dev", "BF16",
    )
    # Studio workflows follow the tasks and edit modes the descriptor declares.
    meta = IDEOGRAM46_DESCRIPTOR.as_json()
    published = workflows.available_studio_workflows(
        ["ideogram46/ideogram_4.6_bf16.safetensors"],
        {"ideogram46/ideogram_4.6_bf16.safetensors": meta},
        guidance_available=False,
    )
    assert {wf["id"] for wf in published} >= {"text-to-image", "image-edit"}


def test_magic_prompt_aspect_ratio_and_json_helpers():
    from imago.models.ideogram46_magic_prompt import (
        extract_first_json_object,
        is_magic_prompt_brief,
        is_magic_prompt_caption,
        magic_prompt_aspect_ratio,
        prepare_magic_prompt_reference,
    )

    assert magic_prompt_aspect_ratio(1024, 1024) == "1:1"
    assert magic_prompt_aspect_ratio(1920, 1080) == "16:9"
    assert magic_prompt_aspect_ratio(7000, 1000) == "6:1"
    assert magic_prompt_aspect_ratio(1000, 7000) == "1:6"
    with pytest.raises(ValueError, match="positive"):
        magic_prompt_aspect_ratio(0, 512)

    assert extract_first_json_object('{"a":1,"b":{"c":2}}') == {"a": 1, "b": {"c": 2}}
    assert extract_first_json_object('```json\n{"prompt":"hello"}\n```') == {"prompt": "hello"}
    assert extract_first_json_object('prefix text {"k": "v"} trailing') == {"k": "v"}
    assert extract_first_json_object("no json here") is None

    assert is_magic_prompt_caption('{"high_level_description":"a cat"}')
    assert is_magic_prompt_caption('{"compositional_deconstruction":{"background":"sky","elements":[]}}')
    assert is_magic_prompt_caption('{"instruction_caption":{"high_level_instruction":"change sky"}}')
    assert not is_magic_prompt_caption("a cat on a mat")
    assert not is_magic_prompt_caption('{"unrelated": 1}')

    yaml_brief = (
        "medium: photograph\n"
        "scene: A rainy alley at night.\n"
        "elements:\n"
        "  - A swordswoman in dark indigo robes\n"
        "description: 35mm cinema film grain."
    )
    assert is_magic_prompt_brief(yaml_brief)
    assert not is_magic_prompt_brief("medium: photograph\nscene: missing description")
    assert not is_magic_prompt_brief("a cinematic scene with medium: photograph inside")

    small = torch.rand((1, 512, 768, 3), dtype=torch.float32)
    assert torch.equal(prepare_magic_prompt_reference(small), small)

    large = torch.rand((1, 1200, 2400, 3), dtype=torch.float32)
    shrunk = prepare_magic_prompt_reference(large)
    assert shrunk.shape == (1, 512, 1024, 3)
    assert 0.0 <= float(shrunk.min()) and float(shrunk.max()) <= 1.0


def test_expand_magic_prompt_t2i_and_edit_protocols(tmp_path: Path):
    import json
    from imago.models.ideogram46_magic_prompt import (
        MAGIC_PROMPT_EDIT,
        MAGIC_PROMPT_T2I_BRIEF,
        MAGIC_PROMPT_T2I_CAPTION,
        expand_magic_prompt,
    )

    lora_path = tmp_path / "magic_prompt.safetensors"
    lora_path.write_bytes(b"placeholder")

    calls: list[dict] = []

    class _FakeEncoder:
        def __init__(self, replies: list[str]) -> None:
            self._replies = list(replies)
            self.lora_contexts: list[tuple[Path, bool]] = []

        def temporary_lora_adapters(self, path, *, include_visual: bool = False):
            self.lora_contexts.append((Path(path), include_visual))
            return nullcontext(4)

        def generate_chat(self, user_prompt: str, *, system_prompt: str, images=(), **kwargs):
            calls.append(
                {
                    "system": system_prompt,
                    "user": user_prompt,
                    "image_count": len(images),
                    "kwargs": kwargs,
                }
            )
            return self._replies.pop(0)

    # 1. T2I two-stage expansion (brief -> caption), strips aspect_ratio & bbox, orders keys
    t2i_enc = _FakeEncoder(
        [
            json.dumps({"aspect_ratio": "16:9", "prompt": "medium: photograph\nscene: Neon café"}),
            json.dumps(
                {
                    "aspect_ratio": "16:9",
                    "high_level_description": "A neon café at night",
                    "compositional_deconstruction": {
                        "background": "Rain-slick street",
                        "elements": [
                            {
                                "desc": "Glowing sign",
                                "bbox": [0, 0, 1, 1],
                                "text": "CAFÉ",
                                "type": "text",
                                "extra_note": "warm glow",
                            }
                        ],
                    },
                }
            ),
        ]
    )
    t2i_out = expand_magic_prompt(
        t2i_enc,
        lora_path,
        "a neon cafe at night",
        width=1920,
        height=1080,
        seed=123,
    )
    assert t2i_enc.lora_contexts == [(lora_path, False)]
    assert len(calls) == 2
    assert calls[0]["system"] == MAGIC_PROMPT_T2I_BRIEF
    assert calls[0]["user"] == "Aspect ratio: 16:9\nPrompt: a neon cafe at night"
    assert calls[1]["system"] == MAGIC_PROMPT_T2I_CAPTION
    assert "medium: photograph" in calls[1]["user"]
    parsed_t2i = json.loads(t2i_out)
    assert "aspect_ratio" not in parsed_t2i
    elem = parsed_t2i["compositional_deconstruction"]["elements"][0]
    assert "bbox" not in elem
    assert list(elem.keys()) == ["type", "text", "desc", "extra_note"]
    assert "CAFÉ" in t2i_out  # UTF-8 preserved (ensure_ascii=False)
    assert " " not in t2i_out.split('"high_level_description"')[0]  # minified

    # Already-structured caption bypasses the LoRA completely
    already = expand_magic_prompt(t2i_enc, lora_path, t2i_out, width=1024, height=1024)
    assert already == t2i_out
    assert len(t2i_enc.lora_contexts) == 1

    # Structured Stage-1 YAML brief skips Stage 1 and runs only Stage 2 translation
    calls.clear()
    brief_prompt = (
        "medium: photograph\n"
        "scene: A rainy neon alley.\n"
        "elements:\n"
        "  - Two swordsmen clashing blades\n"
        "description: 35mm anamorphic film still, natural grain."
    )
    brief_enc = _FakeEncoder(
        [
            json.dumps(
                {
                    "aspect_ratio": "16:9",
                    "high_level_description": "A 35mm film still of two swordsmen in a rainy neon alley.",
                    "compositional_deconstruction": {
                        "background": "Rain-slick alley",
                        "elements": [{"type": "obj", "desc": "Two swordsmen clashing blades"}],
                    },
                }
            )
        ]
    )
    brief_out = expand_magic_prompt(
        brief_enc,
        lora_path,
        brief_prompt,
        width=1920,
        height=1080,
        seed=55,
    )
    assert brief_enc.lora_contexts == [(lora_path, False)]
    assert len(calls) == 1
    assert calls[0]["system"] == MAGIC_PROMPT_T2I_CAPTION
    assert calls[0]["user"] == f"Aspect ratio: 16:9\nPrompt: {brief_prompt}"
    assert json.loads(brief_out)["high_level_description"].startswith("A 35mm film still")

    # 2. Edit single-stage multimodal expansion
    calls.clear()
    edit_enc = _FakeEncoder(
        [
            json.dumps(
                {
                    "target_canvas": "4:3",
                    "instruction_caption": {
                        "style_that_stay_the_same": [{"desc": "film grain", "type": "style", "bbox": [0]}],
                        "high_level_instruction": "Turn the jacket blue",
                        "content_change_instructions": [{"desc": "Blue denim jacket", "type": "obj"}],
                        "content_that_stay_the_same": [{"desc": "Subject face", "type": "obj"}],
                        "style_change_instructions": [],
                        "ignored_key": "drop me",
                    },
                }
            )
        ]
    )
    refs = (
        torch.zeros((1, 600, 800, 3), dtype=torch.float32),
        torch.zeros((1, 512, 512, 3), dtype=torch.float32),
    )
    edit_out = expand_magic_prompt(
        edit_enc,
        lora_path,
        "make the jacket blue",
        references=refs,
        seed=7,
    )
    assert edit_enc.lora_contexts == [(lora_path, True)]
    assert len(calls) == 1
    assert calls[0]["system"] == MAGIC_PROMPT_EDIT
    assert calls[0]["image_count"] == 2
    assert "  image 1: 4:3\n  image 2: 1:1" in calls[0]["user"]
    parsed_edit = json.loads(edit_out)
    assert list(parsed_edit.keys()) == ["instruction_caption"]
    ic = parsed_edit["instruction_caption"]
    assert list(ic.keys()) == [
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    ]
    assert ic["style_that_stay_the_same"] == [{"type": "style", "desc": "film grain"}]


def test_qwen3vl_untied_lm_head_and_reversible_lora_hooks(tmp_path: Path):
    import threading

    # Synthetic untied checkpoint containing lm_head.weight
    ckpt_path = tmp_path / "qwen3_untied.safetensors"
    head_weight = torch.randn((16, 8), dtype=torch.float32)
    save_file({"lm_head.weight": head_weight}, str(ckpt_path))

    # Build a minimal Qwen3VLTextEncoder shell without loading the 8B weights
    enc = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    nn.Module.__init__(enc)
    enc.device = torch.device("cpu")
    enc.dtype = torch.float32
    enc.checkpoint = str(ckpt_path)
    enc.lm_head = None
    enc._lm_head_lock = threading.Lock()
    enc._fp8_backend = "auto"
    enc._int8_backend = "auto"
    enc.config = SimpleNamespace(text_config=SimpleNamespace(tie_word_embeddings=False))

    # Minimal text and vision module trees matching Qwen3-VL paths
    text_proj = nn.Linear(8, 8, bias=False)
    vis_proj = nn.Linear(6, 6, bias=False)
    enc.model = nn.Module()
    enc.model.layers = nn.ModuleList([nn.Module()])
    enc.model.layers[0].self_attn = nn.Module()
    enc.model.layers[0].self_attn.q_proj = text_proj
    enc._visual = nn.Module()
    enc._visual.blocks = nn.ModuleList([nn.Module()])
    enc._visual.blocks[0].attn = nn.Module()
    enc._visual.blocks[0].attn.qkv = vis_proj

    # 1. Lazy untied lm_head loading
    loaded_head = enc._ensure_lm_head()
    assert loaded_head is not None
    assert torch.allclose(loaded_head.weight, head_weight)

    # Missing lm_head.weight on an untied checkpoint must fail loudly
    empty_ckpt = tmp_path / "qwen3_missing_head.safetensors"
    save_file({"model.embed_tokens.weight": torch.zeros((16, 8))}, str(empty_ckpt))
    enc.lm_head = None
    enc.checkpoint = str(empty_ckpt)
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        enc._ensure_lm_head()

    # 2. Reversible LoRA hooks for text + vision linears
    lora_path = tmp_path / "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
    a_text = torch.randn((2, 8), dtype=torch.float32)
    b_text = torch.randn((8, 2), dtype=torch.float32)
    a_vis = torch.randn((2, 6), dtype=torch.float32)
    b_vis = torch.randn((6, 2), dtype=torch.float32)
    save_file(
        {
            "text_encoders.transformer.model.layers.0.self_attn.q_proj.lora_A.weight": a_text,
            "text_encoders.transformer.model.layers.0.self_attn.q_proj.lora_B.weight": b_text,
            "text_encoders.transformer.model.layers.0.self_attn.q_proj.alpha": torch.tensor(4.0),
            "text_encoders.transformer.visual.blocks.0.attn.qkv.lora_A.weight": a_vis,
            "text_encoders.transformer.visual.blocks.0.attn.qkv.lora_B.weight": b_vis,
            "text_encoders.transformer.visual.blocks.0.attn.qkv.alpha": torch.tensor(2.0),
        },
        str(lora_path),
    )

    x_text = torch.randn((1, 3, 8), dtype=torch.float32)
    x_vis = torch.randn((1, 4, 6), dtype=torch.float32)
    base_text_out = text_proj(x_text).clone()
    base_vis_out = vis_proj(x_vis).clone()
    base_text_weight = text_proj.weight.detach().clone()

    # T2I (include_visual=False): only text hook fires
    with enc.temporary_lora_adapters(lora_path, include_visual=False) as count:
        assert count == 1
        expected_text = base_text_out + torch.nn.functional.linear(
            torch.nn.functional.linear(x_text, a_text), b_text
        ) * (4.0 / 2.0)
        assert torch.allclose(text_proj(x_text), expected_text, atol=1e-5)
        assert torch.equal(vis_proj(x_vis), base_vis_out)
    assert torch.equal(text_proj(x_text), base_text_out)
    assert torch.equal(text_proj.weight, base_text_weight)

    # Edit (include_visual=True): both text and vision hooks fire, cleaned up even on error
    with pytest.raises(RuntimeError, match="boom"):
        with enc.temporary_lora_adapters(lora_path, include_visual=True) as count:
            assert count == 2
            expected_vis = base_vis_out + torch.nn.functional.linear(
                torch.nn.functional.linear(x_vis, a_vis), b_vis
            ) * (2.0 / 2.0)
            assert torch.allclose(vis_proj(x_vis), expected_vis, atol=1e-5)
            raise RuntimeError("boom")
    assert torch.equal(text_proj(x_text), base_text_out)
    assert torch.equal(vis_proj(x_vis), base_vis_out)


def test_magic_prompt_bundle_discovery_validation_and_prepare_render(tmp_path: Path):
    from imago import job_requests
    from imago.bundles import resolve_bundle

    _create_shared_pool(tmp_path)
    (tmp_path / "diffusion_models" / "ideogram46").mkdir(parents=True, exist_ok=True)
    (tmp_path / "diffusion_models" / "ideogram46" / "ideogram_4.6_bf16.safetensors").write_bytes(b"dit")

    # Optional component does not make bundle incomplete when absent
    base_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    bundle = resolve_bundle(base_cfg, "ideogram46/ideogram_4.6_bf16.safetensors", "ideogram46")
    assert bundle.missing(str(tmp_path)) == ()
    assert not bundle.component("magic_prompt_lora").installed(str(tmp_path))

    # Job validation rejects magic_prompt on non-Ideogram backends and when LoRA is absent
    with pytest.raises(ValueError, match="Magic Prompt"):
        validation.validate_settings(workflow_config.WorkflowConfig(magic_prompt=True))
    with pytest.raises(job_requests.InvalidJobRequest, match="magic_prompt_lora"):
        job_requests.JobParameters.from_json(
            {"model": "ideogram46/ideogram_4.6_bf16.safetensors", "magic_prompt": True}
        ).apply_recipe(base_cfg, "a red barn", validate_model=True)

    # Installing the LoRA in canonical _internal/ideogram46/ enables discovery & job submission
    lora_file = tmp_path / bundle.component("magic_prompt_lora").asset
    lora_file.parent.mkdir(parents=True, exist_ok=True)
    lora_file.write_bytes(b"lora")
    assert bundle.component("magic_prompt_lora").installed(str(tmp_path))

    resolved_cfg = job_requests.JobParameters.from_json(
        {"model": "ideogram46/ideogram_4.6_bf16.safetensors", "magic_prompt": True}
    ).apply_recipe(base_cfg, "a red barn", validate_model=True)
    assert resolved_cfg.magic_prompt is True

    # Real RuntimeEnvironment must work with model_config and the reservation
    from imago.backends.configuration import RuntimeEnvironment
    from imago.backends.ideogram46 import model_config
    from imago.planning import resolve_execution_plan

    env = RuntimeEnvironment.from_config(resolved_cfg)
    plan = resolve_execution_plan(resolved_cfg)
    models = model_config(env, plan)
    assert models.magic_prompt_lora == lora_file
    assert models.fp8_backend == "auto"
    assert models.int8_backend == "auto"
    cpu_env = RuntimeEnvironment(model_root=env.model_root, device="cpu")
    assert memory_admission.render_reservation(cpu_env, resolved_cfg, plan, (), reference_sizes=()) is None

    # prepare_render runs Magic Prompt expansion and records rendered_prompt on session
    cfg = _tiny_config()
    encoded_prompts: list[str] = []

    class _MockEncoder:
        def temporary_lora_adapters(self, _path, *, include_visual: bool = False):
            return nullcontext(1)

        def generate_chat(self, _user, *, system_prompt: str, images=(), **_kw):
            if "YAML-style" in system_prompt:
                return '{"aspect_ratio":"1:1","prompt":"medium: photograph\\nscene: Red barn"}'
            return '{"aspect_ratio":"1:1","high_level_description":"A red barn","compositional_deconstruction":{"background":"Meadow","elements":[]}}'

        def layer_outputs(self, conversation: str, layers, **_kwargs):
            encoded_prompts.append(conversation)
            return LayerOutputs(tuple(torch.randn(1, 6, cfg.llm_features_dim // len(layers)) for _ in layers), [], conversation)

    runtime = Ideogram46Runtime(
        Ideogram46Models(
            dit=tmp_path / "dit",
            text_encoder=tmp_path / "te.safetensors",
            vae=tmp_path / "vae.safetensors",
            magic_prompt_lora=lora_file,
            device="cpu",
            dtype=torch.float32,
        )
    )
    runtime.install("text_encoder", _MockEncoder())
    # prepare_render loads the DiT while the prompt encodes.
    runtime.install("dit", object())
    denoise_plan = DenoiseProgram(
        "ideogram-4.6", 1, "euler", "logit_normal", 2, 1.0, (DenoisePhase(0, 2),),
        guidance=GuidancePlan("none", 1.0),
    )
    fake_plan = SimpleNamespace(
        render=SimpleNamespace(denoise=denoise_plan),
        intent=SimpleNamespace(batch_size=1),
    )
    from contextlib import contextmanager

    stages: list[str] = []

    @contextmanager
    def _track_stage(name: str):
        stages.append(name)
        yield

    session = Ideogram46Backend().prepare_render(
        runtime,
        RenderRequest(
            plan=fake_plan,
            inputs=_render_inputs(vae_degrid=False, magic_prompt=True, seed=99),
            prompt="a red barn",
            width=1024,
            height=1024,
        ),
        stage=_track_stage,
        say=lambda _msg: None,
    )
    assert "magic_prompt" in stages
    assert session.rendered_prompt.startswith('{"high_level_description":"A red barn"')
    assert encoded_prompts == [chat_conversation(session.rendered_prompt)]


def test_ideogram46_supported_samplers_and_const_duality(tmp_path: Path):
    from imago.backends.ideogram46 import compile_render

    assert IDEOGRAM46_DESCRIPTOR.backend_params == ("magic_prompt", "snapback")
    assert IDEOGRAM46_DESCRIPTOR.default_sampler == "er_sde"
    assert IDEOGRAM46_DESCRIPTOR.samplers == (
        "euler",
        "res_multistep",
        "er_sde",
        "sa_solver_pece",
    )

    base = dict(prompt_adherence_strength=0.0,
        dit_model_name="ideogram46/ideogram-4.6-dev",
        loras=[],
        width=1024,
        height=1024,
        steps=12,
        cfg=1.0,
        scheduler="logit_normal",
    )
    for name in IDEOGRAM46_DESCRIPTOR.samplers:
        wf = workflow_config.WorkflowConfig(**{**base, "sampler_name": name})
        validate_settings(wf)
        compiled = compile_render(wf)
        assert compiled.denoise.sampler == name

    cfg = _tiny_config()
    dit = Ideogram46Transformer(cfg).eval()
    runtime = Ideogram46Runtime(
        Ideogram46Models(
            dit=tmp_path / "dit",
            text_encoder=tmp_path / "te.safetensors",
            vae=tmp_path / "vae.safetensors",
            device="cpu",
            dtype=torch.float32,
        )
    )
    runtime.install("dit", dit)
    feats = torch.randn(1, 6, cfg.llm_features_dim)

    outputs: dict[str, torch.Tensor] = {}
    for name in IDEOGRAM46_DESCRIPTOR.samplers:
        options = {
            "sampler_name": name, "scheduler": "logit_normal", "batch_size": 1,
            "negative": None, "guidance": GuidancePlan(),
        }
        out = runtime.sample_latent(feats, width=64, height=64, steps=4, seed=123, **options)
        assert out.shape == (1, 16, cfg.in_channels)
        assert torch.isfinite(out).all()
        refined = runtime.sample_latent(
            feats,
            width=64,
            height=64,
            steps=4,
            seed=123,
            init_latent=out,
            denoise=0.5,
            **options,
        )
        assert refined.shape == out.shape
        assert torch.isfinite(refined).all()
        outputs[name] = out

    # Non-Euler samplers should produce distinct trajectories from Euler
    assert not torch.allclose(outputs["euler"], outputs["er_sde"])

    # Verify CONST duality (sigma = 1 - t, model_output = -v) matches direct Euler exactly
    llm_embeds, ref_embeds = dit.project_conditioning(feats, None)
    pos_ids = build_sequence_positions(6, [], 4, 4, device=torch.device("cpu"))
    cos, sin = dit.rotary_emb(pos_ids)
    sigmas = schedule_sigmas(64, 64)(4)
    gen = torch.Generator(device="cpu").manual_seed(sampling.item_seed(123, 0))
    noise = torch.randn((1, 16, cfg.in_channels), generator=gen, dtype=torch.float32)

    def _denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        t_tensor = (1.0 - sigma.float()).clamp(0.0, 1.0)
        return -dit.forward_step(x, llm_embeds, ref_embeds, t_tensor, cos, sin).float()

    const_euler = sampling.sample(
        _denoise,
        noise,
        torch.zeros_like(noise),
        sigmas,
        "euler",
        sampling.FlowModelSampling(shift=0.0),
        seed=sampling.item_seed(123, 0),
    )
    assert torch.allclose(outputs["euler"], const_euler, atol=1e-3)


def test_rubber_duck_fixes_quantized_dit_and_magic_prompt_json(tmp_path: Path):
    from imago.models.ideogram46_magic_prompt import (
        _normalize_t2i_caption,
        extract_first_json_object,
    )

    # 1. Truncated outer JSON must return None rather than extracting nested dicts
    assert extract_first_json_object('{"outer": {"inner": 1}') is None
    assert extract_first_json_object('```json\n{"outer": {"inner": 1}\n```') is None
    with pytest.raises(ValueError, match="high_level_description"):
        _normalize_t2i_caption({"compositional_deconstruction": {"background": "sky"}})
    with pytest.raises(ValueError, match="compositional_deconstruction"):
        _normalize_t2i_caption({"high_level_description": "ok", "compositional_deconstruction": "bad"})

    # 2. Wrapped input_proj without .weight must still work in project_conditioning/forward_step
    cfg = _tiny_config()
    dit = Ideogram46Transformer(cfg).eval()
    inner_proj = dit.input_proj

    class _WrappedNoWeight(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self._mod = mod

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._mod(x)

    dit.input_proj = _WrappedNoWeight(inner_proj)
    feats = torch.randn(1, 4, cfg.llm_features_dim)
    x_img = torch.randn(1, 16, cfg.in_channels)
    llm_h, ref_h = dit.project_conditioning(feats, None)
    assert ref_h is None
    pos_ids = build_sequence_positions(4, [], 4, 4, device=torch.device("cpu"))
    cos, sin = dit.rotary_emb(pos_ids)
    step_out = dit.forward_step(x_img, llm_h, None, torch.tensor([0.5]), cos, sin)
    assert step_out.shape == (1, 16, cfg.in_channels)

    # 3. A schedule with denoise=0 runs no steps
    assert len(sampling.executed_sigmas(schedule_sigmas(1024, 1024), 12, 0.0)) == 0


def test_rubber_duck_fixes_prepare_render_redraw_validation_and_planning(tmp_path: Path, monkeypatch):
    from imago import cli_options
    from imago.backends.configuration import RuntimeEnvironment
    from imago.backends.ideogram46 import model_config
    from imago.planning import resolve_execution_plan

    _create_shared_pool(tmp_path)
    save_file({"w": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(tmp_path / "text_encoders" / DEFAULT_IDEOGRAM46_TEXT_ENCODER))
    save_file({"w": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(tmp_path / "vae" / DEFAULT_IDEOGRAM46_VAE))
    dit_dir = tmp_path / "diffusion_models" / "ideogram46" / "ideogram-4.6-dev"
    dit_dir.mkdir(parents=True, exist_ok=True)
    (dit_dir / "config.json").write_text('{"emb_dim": 4608, "ref_in_channels": 512}', encoding="utf-8")
    save_file({"w1": torch.zeros((8, 8), dtype=torch.bfloat16)}, str(dit_dir / "model-00001-of-00002.safetensors"))
    save_file({"w2": torch.zeros((8, 8), dtype=torch.bfloat16)}, str(dit_dir / "model-00002-of-00002.safetensors"))

    # 2. Planning resolves Ideogram's real Qwen3-VL-8B & Flux2 VAE (not Krea defaults)
    #    and model_config propagates fp8_backend / int8_backend
    wf_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram-4.6-dev",
        loras=[],
        width=1024,
        height=1024,
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
        fp8_backend="native",
        int8_backend="convrot",
    )
    plan = resolve_execution_plan(wf_cfg)
    assert plan.render.foundation.text_encoder == DEFAULT_IDEOGRAM46_TEXT_ENCODER
    assert plan.render.foundation.vae == DEFAULT_IDEOGRAM46_VAE
    assert plan.render.foundation.decode_vae == DEFAULT_IDEOGRAM46_VAE
    env = RuntimeEnvironment.from_config(wf_cfg)
    models = model_config(env, plan)
    assert models.fp8_backend == "native"
    assert models.int8_backend == "convrot"

    # 3. A sharded DiT reserves every shard, and turbo does not discount
    #    unquantized peak weights
    # Reservations only exist on CUDA; the estimate itself needs no device.
    monkeypatch.setattr(memory_admission, "uses_cuda", lambda _environment: True)
    cuda_env = RuntimeEnvironment(model_root=str(tmp_path), device="cuda")
    backend = Ideogram46Backend()
    res_std = memory_admission.render_reservation(
        cuda_env, wf_cfg, plan, backend.isolated_runtime(wf_cfg, plan).components.values(),
        reference_sizes=(),
    )
    assert res_std is not None
    assert [name for role, name in res_std.assets if role == "dit"] == [
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    ]
    turbo_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram-4.6-dev",
        loras=[],
        width=1024,
        height=1024,
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
        acceleration_mode="turbo",
    )
    turbo_plan = resolve_execution_plan(turbo_cfg)
    res_turbo = memory_admission.render_reservation(
        cuda_env, turbo_cfg, turbo_plan, backend.isolated_runtime(turbo_cfg, turbo_plan).components.values(),
        reference_sizes=(),
    )
    assert res_turbo is not None
    assert res_turbo.weights_bytes == res_std.weights_bytes

    # 4. expand_magic_prompt short-circuits structured caption even without LoRA
    rt = Ideogram46Runtime(
        Ideogram46Models(
            dit=dit_dir,
            text_encoder=tmp_path / "te.safetensors",
            vae=tmp_path / "vae.safetensors",
            magic_prompt_lora=None,
            device="cpu",
            dtype=torch.float32,
        )
    )
    structured = '{"high_level_description":"A red barn"}'
    assert rt.expand_magic_prompt(structured, width=1024, height=1024) == structured
    assert rt.expand_magic_prompt("   ", width=1024, height=1024) == "   "

    # 5. prepare_render: reference_source_size matches edit_canvas_dimensions (16-aligned)
    #    and over-budget reference tokens fail BEFORE VAE encode
    vae_encode_calls = 0

    class _CountingVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def encode(self, x: torch.Tensor):
            nonlocal vae_encode_calls
            vae_encode_calls += 1
            b, _, h, w = x.shape
            mean = torch.zeros((b, 32, h // 8, w // 8), dtype=torch.float32)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mean))

    class _SimpleTE:
        def layer_outputs(self, _conversation: str, layers, **_kwargs):
            dim = _tiny_config().llm_features_dim // len(layers)
            return LayerOutputs(tuple(torch.randn(1, 4, dim) for _ in layers), [], _conversation)

    rt.install("vae", _CountingVAE())
    rt.install("text_encoder", _SimpleTE())
    # prepare_render loads the DiT while the prompt encodes.
    rt.install("dit", object())
    denoise_plan = DenoiseProgram(
        "ideogram-4.6", 1, "euler", "logit_normal", 2, 1.0, (DenoisePhase(0, 2),),
        guidance=GuidancePlan("none", 1.0),
    )
    fake_plan = SimpleNamespace(
        render=SimpleNamespace(denoise=denoise_plan),
        intent=SimpleNamespace(batch_size=1),
    )
    backend = Ideogram46Backend()

    # Over-budget refs: 2 refs each at 4096x4096 -> 2 * 16384 = 32768 > MAX_REFERENCE_TOKENS
    huge_ref = torch.zeros((1, 4096, 4096, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="reference tokens"):
        backend.prepare_render(
            rt,
            RenderRequest(
                plan=fake_plan,
                inputs=_render_inputs(reference_mode="instruction", vae_degrid=False),
                prompt="edit",
                width=1024,
                height=1024,
                references=(huge_ref, huge_ref),
            ),
            stage=lambda _n: nullcontext(),
            say=lambda _m: None,
        )
    assert vae_encode_calls == 0

    # Source-size 1000x500 -> planned edit_canvas_dimensions is (992, 496)
    src_1000x500 = torch.full((1, 500, 1000, 3), 0.3, dtype=torch.float32)
    session = backend.prepare_render(
        rt,
        RenderRequest(
            plan=fake_plan,
            inputs=_render_inputs(reference_mode="instruction", reference_source_size=True, vae_degrid=False),
            prompt="edit",
            width=992,
            height=496,
            references=(src_1000x500,),
            reference_keys=("sha256-src",),
        ),
        stage=lambda _n: nullcontext(),
        say=lambda _m: None,
    )
    assert (session.sample_args["width"], session.sample_args["height"]) == (992, 496)
    assert session.snapback_source is not None
    assert session.snapback_source.shape == (1, 496, 992, 3)

    session_no_snapback = backend.prepare_render(
        rt,
        RenderRequest(
            plan=fake_plan,
            inputs=_render_inputs(
                reference_mode="instruction",
                reference_source_size=True,
                vae_degrid=False,
                snapback=False,
            ),
            prompt="edit",
            width=992,
            height=496,
            references=(src_1000x500,),
            reference_keys=("sha256-src",),
        ),
        stage=lambda _n: nullcontext(),
        say=lambda _m: None,
    )
    assert (session_no_snapback.sample_args["width"], session_no_snapback.sample_args["height"]) == (992, 496)
    assert session_no_snapback.snapback_source is None

    # 6. redraw: disabled / denoise=0 skip sampling; invalid sampler/scheduler/size raise
    base_img = torch.full((1, 256, 256, 3), 0.4, dtype=torch.float32)
    vae_before = vae_encode_calls
    out_zero = redraw(
        backend.descriptor.refine_tiling,
        rt,
        RedrawRequest(
            image=base_img,
            conditioning=None,
            negative=None,
            upscale_model=None,
            params=TiledRedrawParams(steps=2, denoise=0.0, upscale_by=1.0, scheduler="logit_normal", sampler_name="euler"),
            guidance=GuidancePlan(),
        ),
    )
    assert torch.equal(out_zero, base_img)
    assert vae_encode_calls == vae_before

    out_disabled = redraw(
        backend.descriptor.refine_tiling,
        rt,
        RedrawRequest(
            image=base_img,
            conditioning=None,
            negative=None,
            upscale_model=None,
            params=TiledRedrawParams(steps=2, denoise=0.4, upscale_by=2.0, order="disabled", scheduler="logit_normal", sampler_name="euler"),
            guidance=GuidancePlan(),
        ),
    )
    assert out_disabled.shape == (1, 512, 512, 3)
    assert vae_encode_calls == vae_before

    # Shared validation rejects a refine sampler or scheduler the model does
    # not declare, for every backend alike (tests/runtime/test_validation.py).

    # 7. CLI config parser accepts --tiled-redraw-scheduler logit_normal
    parser = cli_options.build_config_parser()
    parsed = parser.parse_args(["--tiled-redraw-scheduler", "logit_normal"])
    assert parsed.tiled_redraw_scheduler == "logit_normal"





def test_fused_mlp_matches_the_separate_projections():
    from imago.models.ideogram46 import Ideogram46MLP

    torch.manual_seed(0)
    mlp = Ideogram46MLP(32, 64)
    x = torch.randn(2, 5, 32)
    expected = mlp(x)

    assert mlp.fuse_projections() is True
    assert not hasattr(mlp, "w1") and not hasattr(mlp, "w3")
    torch.testing.assert_close(mlp(x), expected)
    assert mlp.fuse_projections() is True  # idempotent


def test_magic_prompt_renders_one_image_per_job():
    """A batch would share one expansion, so its images would not equal the
    single renders of their own seeds."""
    from types import SimpleNamespace

    from imago.backends.ideogram46 import compile_render

    with pytest.raises(ValueError, match="one image per job"):
        compile_render(SimpleNamespace(magic_prompt=True, batch_size=2))
