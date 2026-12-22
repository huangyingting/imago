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

from imago import bundles, planning, validation, workflow
from imago.backends import registry
from imago.backends.base import RedrawRequest, RenderInputs, RenderRequest
from imago.backends.descriptors import IDEOGRAM46_DESCRIPTOR
from imago.backends.ideogram46 import (
    Ideogram46Backend,
    Ideogram46Models,
    Ideogram46Runtime,
    edit_canvas_dimensions,
    validate_settings,
)
from imago.model_layout import (
    DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    DEFAULT_IDEOGRAM46_VAE,
    parse_checkpoint_display,
)
from imago.models.ideogram46 import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LATENT_SCALE,
    LATENT_SHIFT,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    Ideogram46Config,
    Ideogram46Transformer,
    build_sequence_positions,
    checkpoint_is_quantized,
    compute_schedule_steps,
    diff_snapback,
    fuse_diffusers_attention_keys,
    load_ideogram46_transformer,
    normalize_and_pack_reference_latent,
    patch_and_normalize_latent,
    unpatch_and_denormalize_latent,
)
from imago.models.text_encoder import (
    IDEOGRAM46_TAP_LAYERS,
    Qwen3VLTextEncoder,
    ideogram46_prompt_text,
)
from imago.tiled_redraw import TiledRedrawParams
from imago.workflows import STUDIO_WORKFLOWS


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
    seg_ids = torch.ones((1, total), dtype=torch.long)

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
        ref_out = model(llm_full, x_full, ref_full, t, pos_ids, seg_ids, ind)[:, -n_img:]
        llm_emb, ref_emb = model.project_conditioning(llm_txt, ref_tok)
        cos, sin = model.rotary_emb(pos_ids)
        fast_out = model.forward_step(x_img, llm_emb, ref_emb, t, cos, sin, segment_ids=None)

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
    seg_t2i = torch.ones((1, total_t2i), dtype=torch.long)

    with torch.no_grad():
        ref_t2i = model(llm_full_t2i, x_full_t2i, ref_full_t2i, t, pos_t2i, seg_t2i, ind_t2i)[:, -n_img:]
        llm_emb2, ref_emb2 = model.project_conditioning(llm_txt, None)
        assert ref_emb2 is None
        cos2, sin2 = model.rotary_emb(pos_t2i)
        fast_t2i = model.forward_step(x_img, llm_emb2, None, t, cos2, sin2, segment_ids=None)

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
    for k in fused_sd:
        assert torch.equal(loaded_sharded.state_dict()[k], fused_sd[k])

    # Also test single-file BF16 loading
    single_file = tmp_path / "ideogram_4.6_bf16.safetensors"
    save_file(fused_sd, str(single_file))
    assert not checkpoint_is_quantized(single_file)
    loaded_single = load_ideogram46_transformer(single_file, device="cpu", dtype=torch.float32)
    assert loaded_single.config.emb_dim == cfg.emb_dim
    assert loaded_single.config.num_layers == cfg.num_layers


def test_prequantized_int8_convrot_checkpoint_loading(tmp_path: Path):
    from imago.int8 import regular_hadamard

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
    assert checkpoint_is_quantized(ckpt)

    loaded = load_ideogram46_transformer(
        ckpt, device="cpu", dtype=torch.float32, int8_backend="convert",
    )
    assert loaded.config.emb_dim == cfg.emb_dim
    assert loaded._checkpoint_int8_attention is True
    for base in quantized_bases:
        assert torch.allclose(
            loaded.state_dict()[f"{base}.weight"], ref_sd[f"{base}.weight"], atol=0.05, rtol=0.05,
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
    pairs_512, t_start_full = compute_schedule_steps(512, 512, 12)
    assert len(pairs_512) == 12
    assert t_start_full < 0.01
    for t_curr, t_next in pairs_512:
        assert t_next > t_curr
    assert pairs_512[-1][1] == pytest.approx(1.0)

    # Higher resolution shifts schedule toward higher noise (smaller t at midpoint)
    pairs_1024, _ = compute_schedule_steps(1024, 1024, 12)
    assert pairs_1024[6][0] < pairs_512[6][0]

    # Partial denoise runs the final round(steps * denoise) intervals
    pairs_ref, t_start_ref = compute_schedule_steps(1024, 1024, 12, denoise=0.35)
    assert len(pairs_ref) == 4
    assert pairs_ref[0][0] == pytest.approx(t_start_ref)
    assert pairs_ref[-1][1] == pytest.approx(pairs_1024[-1][1])


def test_diff_snapback_preserves_unedited_pixels():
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
    assert ideogram46_prompt_text("hello", add_generation_prompt=True) == (
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    )
    assert ideogram46_prompt_text("hello", add_generation_prompt=False) == (
        "<|im_start|>user\nhello<|im_end|>\n"
    )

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
    enc.keep_loaded = True
    enc._on_device = True
    enc.tokenizer = lambda text, add_special_tokens=False: {"input_ids": [1, 2, 3]}

    out = enc.encode_ideogram46("test prompt", add_generation_prompt=True)
    assert out.shape == (1, 3, 4 * len(IDEOGRAM46_TAP_LAYERS))
    # Verify exact (B, L, hidden, layer) interleaving: channel h=0..3, layer slot l=0..12
    reshaped = out.view(1, 3, 4, len(IDEOGRAM46_TAP_LAYERS))
    expected_sums = [sum(range(1, idx + 2)) for idx in IDEOGRAM46_TAP_LAYERS]
    for slot, expected in enumerate(expected_sums):
        assert float(reshaped[0, 0, 0, slot]) == pytest.approx(expected)


def _create_shared_pool(model_root: Path) -> None:
    te = model_root / "text_encoders" / DEFAULT_IDEOGRAM46_TEXT_ENCODER
    te.parent.mkdir(parents=True, exist_ok=True)
    te.write_bytes(b"te")
    vae = model_root / "vae" / DEFAULT_IDEOGRAM46_VAE
    vae.parent.mkdir(parents=True, exist_ok=True)
    vae.write_bytes(b"vae")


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

    cfg = workflow.WorkflowConfig(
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

    for model_name in found_models:
        resolved = bundles.bundle_for_model(cfg, model_name, "ideogram46")
        assert resolved.missing(str(tmp_path)) == ()
        assert resolved.component("text_encoder").name == DEFAULT_IDEOGRAM46_TEXT_ENCODER
        assert resolved.component("vae").name == DEFAULT_IDEOGRAM46_VAE


def test_bundle_discovery_accepts_upstream_shared_pool_filenames(tmp_path: Path):
    (tmp_path / "text_encoders").mkdir(parents=True)
    (tmp_path / "text_encoders" / "qwen3vl_8b_int8_convrot.safetensors").write_bytes(b"te")
    (tmp_path / "vae").mkdir(parents=True)
    (tmp_path / "vae" / "flux2-vae.safetensors").write_bytes(b"vae")
    dit = tmp_path / "diffusion_models" / "ideogram46" / "ideogram_4.6_int8_convrot.safetensors"
    dit.parent.mkdir(parents=True)
    save_file(
        {
            "input_proj.weight": torch.zeros(4, 4),
            "ref_latent_proj.weight": torch.zeros(4, 4),
            "llm_cond_proj.weight": torch.zeros(4, 4),
            "embed_image_indicator.weight": torch.zeros(2, 4),
            "reference_latent_indicator.weight": torch.zeros(2, 4),
        },
        str(dit),
    )

    cfg = workflow.WorkflowConfig(
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_int8_convrot.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    resolved = bundles.bundle_for_model(cfg, "ideogram46/ideogram_4.6_int8_convrot.safetensors", "ideogram46")
    assert resolved.missing(str(tmp_path)) == ()
    assert resolved.component("text_encoder").name == "qwen3vl_8b_int8_convrot.safetensors"
    assert resolved.component("vae").name == "flux2-vae.safetensors"

    # Validation & execution planning succeed cleanly for T2I, Edit, and Refine
    validation.validate_settings(cfg)
    plan = planning.resolve_execution_plan(cfg)
    assert plan.render.foundation.backend_id == "ideogram46"
    assert plan.render.denoise.program_id == "ideogram-4.6"

    edit_cfg = workflow.WorkflowConfig(
        model_root=str(tmp_path),
        dit_model_name="ideogram46/ideogram_4.6_int8_convrot.safetensors",
        loras=[],
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
        edit_mode="instruction",
        edit_source_image="ref1.png",
        edit_reference_images=("ref2.png",),
    )
    edit_plan = planning.resolve_execution_plan(edit_cfg)
    assert edit_plan.render.conditioning.protocol == "edit"
    assert edit_plan.render.conditioning.reference_roles == ("source", "reference-2")

    refine_cfg = workflow.WorkflowConfig(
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
    base = dict(
        dit_model_name="ideogram46/ideogram-4.6-dev",
        loras=[],
        width=1024,
        height=1024,
        steps=12,
        cfg=1.0,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    validate_settings(workflow.WorkflowConfig(**base))

    with pytest.raises(ValueError, match="CFG-free"):
        validate_settings(workflow.WorkflowConfig(**{**base, "cfg": 2.0}))
    with pytest.raises(ValueError, match="euler"):
        validate_settings(workflow.WorkflowConfig(**{**base, "sampler_name": "er_sde"}))
    with pytest.raises(ValueError, match="logit_normal"):
        validate_settings(workflow.WorkflowConfig(**{**base, "scheduler": "simple"}))
    with pytest.raises(ValueError, match="multiples of 16"):
        validate_settings(workflow.WorkflowConfig(**{**base, "width": 1000, "height": 1000}))
    with pytest.raises(ValueError, match="at least 256px"):
        validate_settings(workflow.WorkflowConfig(**{**base, "width": 128, "height": 256}))
    with pytest.raises(ValueError, match="aspect ratio"):
        validate_settings(workflow.WorkflowConfig(**{**base, "width": 2048, "height": 256}))
    with pytest.raises(ValueError, match="LoRAs"):
        validate_settings(workflow.WorkflowConfig(**{**base, "loras": (("a.safetensors", 1.0),)}))
    with pytest.raises(ValueError, match="masked inpainting"):
        validate_settings(workflow.WorkflowConfig(**{**base, "edit_mode": "instruction", "edit_mask_image": "m.png"}))


def test_backend_prepare_render_sample_and_redraw_with_mocks(tmp_path: Path):
    cfg = _tiny_config()
    dit = Ideogram46Transformer(cfg).eval()

    class _FakeTextEncoder:
        def encode_ideogram46(self, prompt: str, *, add_generation_prompt: bool = True):
            return torch.randn(1, 6, cfg.llm_features_dim)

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
    runtime._dit = dit
    runtime._text_encoder = _FakeTextEncoder()
    runtime._vae = _FakeVAE()

    backend = Ideogram46Backend()
    _create_shared_pool(tmp_path)
    wf_cfg = workflow.WorkflowConfig(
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
    denoise_plan = planning.DenoiseProgram(
        "ideogram-4.6", 1, "euler", "logit_normal", 2, 1.0, (planning.DenoisePhase(0, 2),),
        guidance=planning.GuidancePlan("none", 1.0),
    )
    fake_plan = SimpleNamespace(
        render=SimpleNamespace(denoise=denoise_plan),
        intent=SimpleNamespace(batch_size=1),
    )
    req = RenderRequest(
        plan=fake_plan,
        inputs=RenderInputs(vae_degrid=False),
        prompt="a bright red cube",
        width=64,
        height=64,
        references=(),
    )
    session = backend.prepare_render(
        runtime, req, stage=lambda _name: nullcontext(), say=lambda _msg: None,
    )
    img = session.sample(seed=42)
    assert img.shape == (1, 64, 64, 3)

    # Single-reference edit (also exercises snapback)
    ref_img = torch.full((1, 256, 256, 3), 0.4, dtype=torch.float32)
    edit_req = RenderRequest(
        plan=fake_plan,
        inputs=RenderInputs(edit_mode="instruction", edit_use_source_size=True, vae_degrid=False),
        prompt="make it brighter",
        width=256,
        height=256,
        references=(ref_img,),
    )
    edit_session = backend.prepare_render(
        runtime, edit_req, stage=lambda _name: nullcontext(), say=lambda _msg: None,
    )
    assert edit_session.snapback_source is not None
    assert edit_session.ref_grids == ((8, 8),)
    edited = edit_session.sample(seed=7)
    assert edited.shape == (1, 256, 256, 3)

    # Redraw / refine
    redraw_req = RedrawRequest(
        image=torch.full((1, 256, 256, 3), 0.5, dtype=torch.float32),
        conditioning=None,
        negative=None,
        upscale_model=None,
        params=TiledRedrawParams(
            steps=2,
            denoise=0.5,
            cfg=1.0,
            seed=11,
            upscale_by=1.0,
            sampler_name="euler",
            scheduler="logit_normal",
        ),
        prompt="crisp texture",
        vae_degrid=False,
    )
    refined = backend.redraw(runtime, redraw_req)
    assert refined.shape == (1, 256, 256, 3)


def test_descriptor_workflows_and_display_helpers():
    assert registry.descriptor_for("ideogram46") is IDEOGRAM46_DESCRIPTOR
    assert IDEOGRAM46_DESCRIPTOR.latent_arch == "flux2_32ch"
    assert edit_canvas_dimensions(1000, 500) == (992, 496)
    assert parse_checkpoint_display("ideogram46/ideogram-4.6-dev") == ("Ideogram 4.6 Dev", "")
    assert parse_checkpoint_display("ideogram46/ideogram-4.6-dev__bf16.safetensors") == (
        "Ideogram 4.6 Dev", "BF16",
    )
    wf_by_id = {wf.workflow_id: wf for wf in STUDIO_WORKFLOWS}
    assert "ideogram46" in wf_by_id["text-to-image"].allowed_families
    assert "ideogram46" in wf_by_id["image-edit"].allowed_families
