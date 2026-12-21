"""Native Z-Image Turbo backend (text-to-image & cross-model refinement)."""

from __future__ import annotations

import gc
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .. import accel, image_ops, loaders, performance, upscale
from ..bundles import resolve_bundle
from ..loaders import normalize_model_root
from ..memory_admission import GIB, batch_activation_bytes, weights_reservation
from ..models.vae import decode_tiled, decode_within_memory, diffusers_tiling_suspended
from ..residency import RESIDENCY, ComponentKey, MemoryReservation, tensor_bytes
from .base import RedrawRequest, RenderRequest, StageTimer
from .configuration import RuntimeEnvironment, model_dtype
from .descriptors import Z_IMAGE_DESCRIPTOR
from .render_planning import CompiledRender

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow import WorkflowConfig

BACKEND_ID = "z_image"

_QWEN3_CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

# Full-frame Z-Image img2img stays fast and seam-free up to ~4.2 MP (e.g. 2048x2048).
# Larger canvases automatically switch to overlapping 1536px tiles with feathered blend.
_FULL_FRAME_MAX_PIXELS = 4_200_000
#: Untiled FLUX.1 AE decode working set per output pixel (measured 1,792 B/px
#: on an H100, 7 GiB at 2048x2048), with headroom.
_DECODE_BYTES_PER_PIXEL = 1920
_REFINE_TILE_SIZE = 1536
_REFINE_TILE_OVERLAP = 256


@dataclass(frozen=True)
class ZImageModels:
    dit: Path
    text_encoder: Path
    tokenizer: Path
    vae: Path
    device: str
    dtype: torch.dtype
    asset_identity: tuple[tuple[str, int, int, int, int], ...] = ()
    acceleration_mode: str = "standard"


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> ZImageModels:
    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    files = dict.fromkeys(
        path for component in bundle.components for path in component.paths(environment.model_root)
    )
    return ZImageModels(
        dit=root / bundle.component("dit").asset,
        text_encoder=root / bundle.component("text_encoder").asset,
        tokenizer=root / bundle.component("tokenizer").asset,
        vae=root / bundle.component("vae").asset,
        device=environment.device,
        dtype=model_dtype(plan),
        asset_identity=tuple(
            (str(path), stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
            for path in files
            if path.is_file()
            for stat in (path.stat(),)
        ),
        acceleration_mode=foundation.acceleration_mode,
    )


def validate_settings(cfg: WorkflowConfig) -> None:
    unsupported = {
        "LoRAs": any(strength for _, strength in cfg.loras),
        "Identity Edit": cfg.edit_enabled,
        "Style Reference": cfg.style_reference_enabled,
        "structure control": cfg.structure_control_enabled,
        "visual relay": cfg.visual_relay_mode != "off",
        "Fast performance": cfg.performance_mode != "standard",
        "Explore variation": cfg.variation_mode != "stable",
        "anatomy review": cfg.anatomy_review,
        "seed variance": bool(cfg.seed_variance_strength),
        "prompt adherence": bool(cfg.prompt_adherence_strength) or cfg.prompt_adherence_text_scale != 1,
        "negative-conditioning guidance": bool(cfg.negative_guidance_strength),
        "separate decode VAE": cfg.decode_vae_name is not None,
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"Z-Image Turbo does not support {feature}")
    if cfg.cfg != 1:
        raise ValueError("Z-Image Turbo requires CFG 1 (no CFG)")
    if cfg.sampler_name != "euler" or cfg.scheduler != "simple":
        raise ValueError("Z-Image Turbo requires sampler=euler and scheduler=simple")
    width, height = cfg.resolve_size()
    if width % 16 or height % 16:
        raise ValueError("Z-Image Turbo dimensions must be multiples of 16")


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    from ..planning import DenoisePhase, DenoiseProgram, GuidancePlan

    validate_settings(cfg)
    return CompiledRender(
        strategy="single-pass",
        conditioning="text",
        roles=(),
        denoise=DenoiseProgram(
            "z-image-turbo",
            1,
            "euler",
            "simple",
            cfg.steps,
            1.0,
            (DenoisePhase(0, cfg.steps),),
            guidance=GuidancePlan("none", 1.0),
        ),
        static_adapters=(),
    )


def _tensor_to_pil(image: Tensor) -> Image.Image:
    if image.ndim == 4:
        image = image[0]
    arr = (image.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_to_tensor(image: Image.Image) -> Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _output_to_bhwc(images: Any, *, device: str | torch.device = "cpu") -> Tensor:
    """Convert diffusers ``output_type='pt'`` (BCHW) or PIL outputs to BHWC float32 [0, 1]."""
    if isinstance(images, Tensor):
        t = images.detach().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t.movedim(1, -1).clamp(0.0, 1.0).to(device)
    if isinstance(images, (list, tuple)) and images:
        if isinstance(images[0], Tensor):
            return _output_to_bhwc(torch.stack(list(images), dim=0), device=device)
        return torch.cat([_pil_to_tensor(img) for img in images], dim=0).to(device)
    return _pil_to_tensor(images).to(device)


def _apply_rotary_emb_real(x_in: Tensor, freqs_cis: Tensor) -> Tensor:
    """Real-arithmetic RoPE equivalent to complex multiplication (TorchInductor-fusible)."""
    freqs = torch.view_as_real(freqs_cis).unsqueeze(2)
    xr = x_in.float().reshape(*x_in.shape[:-1], -1, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    cos, sin = freqs[..., 0], freqs[..., 1]
    out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(3)
    return out.type_as(x_in)


def _build_z_attn_processor(use_int8_attention: bool):
    from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor

    class _FastZSingleStreamAttnProcessor(ZSingleStreamAttnProcessor):
        def __init__(self, int8_attn: bool):
            super().__init__()
            self.use_int8_attention = int8_attn

        def __call__(
            self,
            attn,
            hidden_states: Tensor,
            encoder_hidden_states: Tensor | None = None,
            attention_mask: Tensor | None = None,
            freqs_cis: Tensor | None = None,
        ) -> Tensor:
            fused = getattr(attn, "_fused_qkv", None)
            if fused is not None:
                query, key, value = fused(hidden_states).split(attn._fused_qkv_dims, dim=-1)
            else:
                query = attn.to_q(hidden_states)
                key = attn.to_k(hidden_states)
                value = attn.to_v(hidden_states)

            query = query.unflatten(-1, (attn.heads, -1))
            key = key.unflatten(-1, (attn.heads, -1))
            value = value.unflatten(-1, (attn.heads, -1))

            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)

            if freqs_cis is not None:
                query = _apply_rotary_emb_real(query, freqs_cis)
                key = _apply_rotary_emb_real(key, freqs_cis)

            dtype_q = query.dtype
            q = query.to(dtype_q).transpose(1, 2)
            k = key.to(dtype_q).transpose(1, 2)
            v = value.to(dtype_q).transpose(1, 2)

            if attention_mask is not None and attention_mask.ndim == 2:
                attention_mask = attention_mask[:, None, None, :]

            if (
                self.use_int8_attention
                and attention_mask is None
                and q.is_cuda
                and q.shape[-1] in (64, 128)
            ):
                import comfy_kitchen as ck

                out = ck.int8_attention(q, k, v)
            else:
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
                )

            hidden_states = out.transpose(1, 2).flatten(2, 3).to(dtype_q)
            output = attn.to_out[0](hidden_states)
            if len(attn.to_out) > 1:
                output = attn.to_out[1](output)
            return output

    return _FastZSingleStreamAttnProcessor(use_int8_attention)


def _optimize_z_image_transformer(model: torch.nn.Module, *, use_int8_attention: bool = False) -> int:
    """Fuse QKV projections and install the TorchInductor-friendly attention processor."""
    from ..int8 import ConvRotInt8Linear, fuse_convrot_int8_linears

    proc = _build_z_attn_processor(use_int8_attention)
    fused_count = 0
    for mod in model.modules():
        if not (
            hasattr(mod, "to_q")
            and hasattr(mod, "to_k")
            and hasattr(mod, "to_v")
            and hasattr(mod, "set_processor")
        ):
            continue
        mod.set_processor(proc)
        if getattr(mod, "_fused_qkv", None) is not None:
            continue
        q, k, v = mod.to_q, mod.to_k, mod.to_v
        if q is None or k is None or v is None:
            continue
        if any(getattr(layer, "_forward_hooks", None) for layer in (q, k, v)):
            continue
        if all(isinstance(layer, ConvRotInt8Linear) for layer in (q, k, v)):
            mod._fused_qkv = fuse_convrot_int8_linears([q, k, v])
            mod._fused_qkv_dims = (q.out_features, k.out_features, v.out_features)
            mod.to_q = mod.to_k = mod.to_v = None
            fused_count += 1
        elif all(type(layer) is torch.nn.Linear for layer in (q, k, v)):
            has_bias = any(layer.bias is not None for layer in (q, k, v))
            out_dim = q.out_features + k.out_features + v.out_features
            fused = torch.nn.Linear(
                q.in_features,
                out_dim,
                bias=has_bias,
                device=q.weight.device,
                dtype=q.weight.dtype,
            )
            with torch.no_grad():
                fused.weight.copy_(torch.cat([q.weight, k.weight, v.weight], dim=0))
                if has_bias:
                    fused.bias.copy_(
                        torch.cat(
                            [
                                layer.bias
                                if layer.bias is not None
                                else torch.zeros(
                                    layer.out_features,
                                    device=q.weight.device,
                                    dtype=q.weight.dtype,
                                )
                                for layer in (q, k, v)
                            ],
                            dim=0,
                        )
                    )
            mod._fused_qkv = fused
            mod._fused_qkv_dims = (q.out_features, k.out_features, v.out_features)
            mod.to_q = mod.to_k = mod.to_v = None
            fused_count += 1
    return fused_count


def _feather_mask(h: int, w: int, top: int, left: int, full_h: int, full_w: int, overlap: int) -> Tensor:
    wy = torch.ones(h, dtype=torch.float32)
    wx = torch.ones(w, dtype=torch.float32)
    ramp = min(overlap, h // 2, w // 2)
    if ramp > 0:
        curve = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, ramp + 2)[1:-1]))
        if top > 0:
            wy[:ramp] *= curve
        if top + h < full_h:
            wy[-ramp:] *= curve.flip(0)
        if left > 0:
            wx[:ramp] *= curve
        if left + w < full_w:
            wx[-ramp:] *= curve.flip(0)
    return (wy[:, None] * wx[None, :]).unsqueeze(-1)


class ZImageRuntime:
    def __init__(self, models: ZImageModels):
        self.models = models
        self._dit = None
        self._text_encoder = None
        self._tokenizer = None
        self._vae = None
        self._scheduler = None
        self._prompt_cache: OrderedDict[str, list[Tensor]] = OrderedDict()

    @property
    def scheduler(self):
        if self._scheduler is None:
            from diffusers import FlowMatchEulerDiscreteScheduler

            self._scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=3.0,
                use_dynamic_shifting=False,
            )
        return self._scheduler

    @property
    def dit(self):
        if self._dit is None:
            from diffusers import ZImageTransformer2DModel
            from diffusers.loaders.single_file_utils import (
                convert_z_image_transformer_checkpoint_to_diffusers,
            )
            from safetensors.torch import load_file

            with performance.PERFORMANCE.measure(
                "model_load", "z_image:dit", model=self.models.dit.name
            ):
                raw = load_file(str(self.models.dit))
                converted = convert_z_image_transformer_checkpoint_to_diffusers(raw)
                del raw
                with torch.device("meta"):
                    model = ZImageTransformer2DModel()
                model.load_state_dict(converted, strict=True, assign=True)
                del converted
                model = model.to(self.models.device, dtype=self.models.dtype).eval().requires_grad_(False)
                is_cuda = torch.device(self.models.device).type == "cuda"
                use_int8_attn = False
                if self.models.acceleration_mode == "turbo" and hasattr(model, "layers"):
                    from ..int8 import (
                        device_supports_int8,
                        device_supports_int8_attention,
                        quantize_blocks_to_int8_convrot,
                    )

                    if device_supports_int8(self.models.device, self.models.dtype):
                        converted = quantize_blocks_to_int8_convrot(model.layers)
                        if converted > 0:
                            torch.cuda.empty_cache()
                            logger.info(
                                "Z-Image: quantized %d transformer linears to ConvRot INT8 (turbo)",
                                converted,
                            )
                    use_int8_attn = device_supports_int8_attention(
                        self.models.device, self.models.dtype
                    )
                if is_cuda:
                    accel.tune_backends()
                    fused = _optimize_z_image_transformer(
                        model, use_int8_attention=use_int8_attn
                    )
                    if fused > 0:
                        torch.cuda.empty_cache()
                    if hasattr(model, "layers"):
                        accel.compile_repeated_blocks(model.layers)
                self._dit = model
        return self._dit

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import PreTrainedTokenizerFast

            tok = PreTrainedTokenizerFast(tokenizer_file=str(self.models.tokenizer))
            if tok.pad_token is None:
                tok.pad_token = "<|endoftext|>"
            if tok.eos_token is None:
                tok.eos_token = "<|im_end|>"
            if not getattr(tok, "chat_template", None):
                tok.chat_template = _QWEN3_CHAT_TEMPLATE
            self._tokenizer = tok
        return self._tokenizer

    @property
    def text_encoder(self):
        if self._text_encoder is None:
            from safetensors.torch import load_file
            from transformers import Qwen3Config, Qwen3Model
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

            with performance.PERFORMANCE.measure(
                "model_load", "z_image:text_encoder", model=self.models.text_encoder.name
            ):
                qcfg = Qwen3Config(
                    vocab_size=151936,
                    hidden_size=2560,
                    intermediate_size=9728,
                    num_hidden_layers=36,
                    num_attention_heads=32,
                    num_key_value_heads=8,
                    head_dim=128,
                    rms_norm_eps=1e-6,
                    rope_theta=1000000.0,
                    max_position_embeddings=40960,
                    tie_word_embeddings=True,
                )
                with torch.device("meta"):
                    model = Qwen3Model(qcfg)
                raw = load_file(str(self.models.text_encoder))
                stripped = {
                    (k[6:] if k.startswith("model.") else k): v for k, v in raw.items()
                }
                del raw
                model.load_state_dict(stripped, strict=True, assign=True)
                del stripped
                model.rotary_emb = Qwen3RotaryEmbedding(config=qcfg)
                model = model.to(self.models.device, dtype=self.models.dtype).eval().requires_grad_(False)
                self._text_encoder = model
        return self._text_encoder

    @property
    def vae(self):
        if self._vae is None:
            from diffusers import AutoencoderKL
            from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
            from safetensors.torch import load_file

            with performance.PERFORMANCE.measure(
                "model_load", "z_image:vae", model=self.models.vae.name
            ):
                vae = AutoencoderKL(
                    in_channels=3,
                    out_channels=3,
                    down_block_types=("DownEncoderBlock2D",) * 4,
                    up_block_types=("UpDecoderBlock2D",) * 4,
                    block_out_channels=(128, 256, 512, 512),
                    layers_per_block=2,
                    act_fn="silu",
                    latent_channels=16,
                    norm_num_groups=32,
                    sample_size=1024,
                    scaling_factor=0.3611,
                    shift_factor=0.1159,
                    use_quant_conv=False,
                    use_post_quant_conv=False,
                )
                raw = load_file(str(self.models.vae))
                converted = convert_ldm_vae_checkpoint(raw, vae.config)
                del raw
                vae.load_state_dict(converted, strict=True)
                del converted
                vae = vae.to(self.models.device, dtype=self.models.dtype).eval().requires_grad_(False)
                vae.enable_tiling()
                if torch.device(self.models.device).type == "cuda":
                    accel.tune_backends()
                    vae = accel.channels_last(vae)
                self._vae = vae
        return self._vae

    def _t2i_pipeline(self):
        from diffusers import ZImagePipeline

        return ZImagePipeline(
            scheduler=self.scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            transformer=self.dit,
        )

    def _img2img_pipeline(self):
        from diffusers import ZImageImg2ImgPipeline

        return ZImageImg2ImgPipeline(
            scheduler=self.scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            transformer=self.dit,
        )

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> list[Tensor]:
        cached = self._prompt_cache.get(prompt)
        if cached is not None:
            self._prompt_cache.move_to_end(prompt)
            return list(cached)
        pipe = self._t2i_pipeline()
        embeds, _ = pipe.encode_prompt(
            prompt=prompt,
            device=self.models.device,
            do_classifier_free_guidance=False,
        )
        self._prompt_cache[prompt] = list(embeds)
        if len(self._prompt_cache) > 16:
            self._prompt_cache.popitem(last=False)
        return embeds

    @torch.inference_mode()
    def sample(
        self,
        prompt_embeds: list[Tensor],
        *,
        width: int,
        height: int,
        steps: int,
        seed: int,
        batch_size: int = 1,
    ) -> Tensor:
        pipe = self._t2i_pipeline()
        generators = [
            torch.Generator(device=self.models.device).manual_seed((seed + idx) % (1 << 64))
            for idx in range(batch_size)
        ]
        out = pipe(
            prompt_embeds=prompt_embeds,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=0.0,
            num_images_per_prompt=batch_size,
            generator=generators[0] if batch_size == 1 else generators,
            output_type="latent",
        ).images
        return self.decode_latents(out)

    @torch.inference_mode()
    def decode_latents(self, latents: Tensor) -> Tensor:
        """Decode pipeline latents to BHWC [0, 1], one image at a time, in one
        pass when it fits and otherwise in 1024 px tiles."""
        vae = self.vae
        latents = latents / vae.config.scaling_factor + vae.config.shift_factor

        def decode(latent: Tensor) -> Tensor:
            return vae.decode(latent.to(vae.dtype), return_dict=False)[0]

        images = []
        with diffusers_tiling_suspended(vae):
            for item in latents.split(1):
                image = decode_within_memory(
                    item,
                    untiled=decode,
                    tiled=lambda latent: decode_tiled(decode, latent, scale=8),
                    bytes_needed=item.shape[-2] * item.shape[-1] * 8 * 8 * _DECODE_BYTES_PER_PIXEL,
                    device=self.models.device,
                    label="Z-Image",
                )
                images.append((image.float() / 2 + 0.5).clamp(0, 1).movedim(1, -1).cpu())
        return torch.cat(images)

    @torch.inference_mode()
    def refine_image(
        self,
        image: Tensor,
        prompt_embeds: list[Tensor],
        *,
        steps: int,
        denoise: float,
        seed: int,
    ) -> Tensor:
        strength = max(0.0, min(1.0, float(denoise)))
        if strength <= 0.0:
            return image.detach().float().cpu()
        # Ensure at least one active denoising step in diffusers img2img schedule.
        effective_steps = max(int(steps), int(math.ceil(1.0 / max(strength, 1e-3))))
        pipe = self._img2img_pipeline()
        if image.ndim == 3:
            image = image.unsqueeze(0)
        batch_results: list[Tensor] = []
        for idx in range(image.shape[0]):
            item = image[idx : idx + 1]
            _, h, w, _ = item.shape
            item_seed = (seed + idx) % (1 << 64)
            if h * w <= _FULL_FRAME_MAX_PIXELS:
                gen = torch.Generator(device=self.models.device).manual_seed(item_seed)
                item_bchw = item.detach().float().clamp(0.0, 1.0).movedim(-1, 1)
                out = pipe(
                    prompt_embeds=prompt_embeds,
                    image=item_bchw,
                    strength=strength,
                    num_inference_steps=effective_steps,
                    guidance_scale=0.0,
                    generator=gen,
                    output_type="pt",
                ).images
                batch_results.append(_output_to_bhwc(out, device="cpu"))
            else:
                batch_results.append(
                    self._refine_tiled(
                        pipe, item, prompt_embeds, effective_steps, strength, item_seed
                    )
                )
        return torch.cat(batch_results, dim=0)

    def _refine_tiled(
        self,
        pipe: Any,
        image: Tensor,
        prompt_embeds: list[Tensor],
        steps: int,
        strength: float,
        seed: int,
    ) -> Tensor:
        _, full_h, full_w, _ = image.shape
        tile_h = min(_REFINE_TILE_SIZE, (full_h // 16) * 16)
        tile_w = min(_REFINE_TILE_SIZE, (full_w // 16) * 16)
        step_y = max(16, tile_h - _REFINE_TILE_OVERLAP)
        step_x = max(16, tile_w - _REFINE_TILE_OVERLAP)

        def positions(full: int, size: int, step: int) -> list[int]:
            if full <= size:
                return [0]
            coords = list(range(0, full - size, step))
            if not coords or coords[-1] != full - size:
                coords.append(full - size)
            return coords

        ys = positions(full_h, tile_h, step_y)
        xs = positions(full_w, tile_w, step_x)
        accum_device = self.models.device
        accum = torch.zeros((full_h, full_w, 3), dtype=torch.float32, device=accum_device)
        weights = torch.zeros((full_h, full_w, 1), dtype=torch.float32, device=accum_device)
        tile_index = 0
        for top in ys:
            for left in xs:
                crop_bchw = (
                    image[:, top : top + tile_h, left : left + tile_w, :]
                    .detach()
                    .float()
                    .clamp(0.0, 1.0)
                    .movedim(-1, 1)
                )
                gen = torch.Generator(device=self.models.device).manual_seed(
                    (seed + tile_index) % (1 << 64)
                )
                out_raw = pipe(
                    prompt_embeds=prompt_embeds,
                    image=crop_bchw,
                    strength=strength,
                    num_inference_steps=steps,
                    guidance_scale=0.0,
                    generator=gen,
                    output_type="pt",
                ).images
                out_t = _output_to_bhwc(out_raw, device=accum_device)[0]
                mask = _feather_mask(
                    tile_h, tile_w, top, left, full_h, full_w, _REFINE_TILE_OVERLAP
                ).to(accum_device)
                accum[top : top + tile_h, left : left + tile_w, :] += out_t * mask
                weights[top : top + tile_h, left : left + tile_w, :] += mask
                tile_index += 1
        blended = (accum / weights.clamp_min(1e-6)).clamp(0.0, 1.0)
        return blended.unsqueeze(0).cpu()

    def component_bytes(self, role: str) -> int:
        return tensor_bytes(getattr(self, f"_{role}"))

    def release(self) -> None:
        self._dit = self._text_encoder = self._tokenizer = self._vae = self._scheduler = None
        self._prompt_cache.clear()

    def release_component(self, role: str) -> None:
        if role not in {"dit", "text_encoder", "vae"}:
            raise ValueError(f"unknown Z-Image model component: {role}")
        setattr(self, f"_{role}", None)
        if role == "text_encoder":
            self._tokenizer = None
            self._prompt_cache.clear()


@dataclass
class ZImageRenderSession:
    runtime: ZImageRuntime
    conditioning: list[Tensor]
    negative_conditioning: None
    rendered_prompt: str
    width: int
    height: int
    steps: int
    batch_size: int = 1

    def sample(self, seed: int) -> Tensor:
        return self.runtime.sample(
            self.conditioning,
            width=self.width,
            height=self.height,
            steps=self.steps,
            seed=seed,
            batch_size=self.batch_size,
        )


class ZImageBackend:
    descriptor = Z_IMAGE_DESCRIPTOR

    def __init__(self, residency=RESIDENCY):
        self._lock = threading.RLock()
        self._runtimes: dict[ZImageModels, ZImageRuntime] = {}
        self.residency = residency

    def _register_runtime(self, runtime: ZImageRuntime) -> ZImageRuntime:
        dtype_name = str(runtime.models.dtype).removeprefix("torch.")
        for role, label in (
            ("dit", runtime.models.dit.name),
            ("text_encoder", runtime.models.text_encoder.name),
            ("vae", runtime.models.vae.name),
        ):
            def release_role(rt=runtime, name=role):
                with self._lock:
                    rt.release_component(name)
                    self.residency.forget_owner(BACKEND_ID, (name,))

            self.residency.register(
                ComponentKey(BACKEND_ID, role, label, dtype_name),
                release_role,
                lambda rt=runtime, name=role: rt.component_bytes(name),
            )
        return runtime

    @staticmethod
    def capabilities() -> dict[str, Any]:
        from ..planning import Z_IMAGE_CAPABILITIES

        return dict(Z_IMAGE_CAPABILITIES)

    @staticmethod
    def compile_render(cfg: Any) -> CompiledRender:
        return compile_render(cfg)

    def validate_assets(self, model_root: str, bundle) -> None:
        missing = bundle.missing(model_root)
        if missing:
            detail = ", ".join(f"{c.role} ({c.asset})" for c in missing)
            raise FileNotFoundError(
                f"Z-Image bundle {bundle.bundle_id!r} is incomplete: missing {detail}"
            )

    def validate_lora(
        self,
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        del name, model_root, model_path
        raise ValueError(f"{self.descriptor.display_name} does not support LoRAs")

    def installed_models(self, model_root: str) -> list[str]:
        return loaders.installed_bundle_models(self, model_root)

    @staticmethod
    def edit_canvas_dimensions(width: int, height: int, resolution: int | None) -> None:
        del width, height, resolution
        return None

    def memory_reservation(
        self,
        environment: RuntimeEnvironment,
        cfg: Any,
        plan: ExecutionPlan,
    ) -> MemoryReservation | None:
        models = model_config(environment, plan)
        width, height = cfg.resolve_size()
        return weights_reservation(
            BACKEND_ID,
            environment,
            (
                ("dit", models.dit),
                ("text_encoder", models.text_encoder),
                ("vae", models.vae),
            ),
            element_bytes=2,
            # The untiled VAE decode is the per-pixel peak; the pipeline samples a
            # batch together, ~1.75 GiB per further image at 1024 and 2048 alike.
            activation_bytes=batch_activation_bytes(
                width, height, cfg.batch_size, base=2 * GIB,
                first_per_pixel=_DECODE_BYTES_PER_PIXEL, extra_per_image=2 * GIB,
            ),
            signature=(
                models.dit.name,
                models.text_encoder.name,
                models.vae.name,
                str(models.dtype),
                width,
                height,
                cfg.batch_size,
            ),
        )

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> ZImageRuntime:
        from ..planning import resolve_execution_plan

        environment = RuntimeEnvironment.from_config(cfg)
        resolved = plan or resolve_execution_plan(cfg)
        models = model_config(environment, resolved)
        with self._lock:
            runtime = self._runtimes.get(models)
            if runtime is None:
                for previous in self._runtimes.values():
                    previous.release()
                self._runtimes.clear()
                self.residency.forget_owner(BACKEND_ID)
                gc.collect()
                runtime = ZImageRuntime(models)
                self._runtimes[models] = runtime
            return self._register_runtime(runtime)

    def conditioning_runtime(self, cfg: Any) -> ZImageRuntime:
        return self.runtime(cfg)

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> ZImageRuntime:
        models = model_config(RuntimeEnvironment.from_config(cfg), plan)
        return ZImageRuntime(models)

    def prepare_render(
        self,
        runtime: ZImageRuntime,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say,
    ) -> ZImageRenderSession:
        say("[1/8] encoding prompt (Z-Image)")
        with stage("text_encode"):
            prompt_embeds = runtime.encode_prompt(request.prompt)
        return ZImageRenderSession(
            runtime=runtime,
            conditioning=prompt_embeds,
            negative_conditioning=None,
            rendered_prompt=request.prompt,
            width=request.width,
            height=request.height,
            steps=request.plan.render.denoise.steps,
            batch_size=request.plan.intent.batch_size,
        )

    def redraw(self, runtime: ZImageRuntime, request: RedrawRequest) -> Tensor:
        image = request.image
        params = request.params
        _, src_h, src_w, _ = image.shape
        target_w = max(16, int(round((src_w * float(params.upscale_by)) / 16.0)) * 16)
        target_h = max(16, int(round((src_h * float(params.upscale_by)) / 16.0)) * 16)
        prepared = image
        if target_w != src_w or target_h != src_h:
            if request.upscale_model is not None:
                prepared = upscale.upscale_with_model(
                    request.upscale_model,
                    prepared,
                    device=runtime.models.device,
                    output_size=(target_w, target_h),
                    **({} if request.upscale_degrid else {"degrid": False}),
                )
            else:
                prepared = image_ops.resize_bhwc(prepared, "lanczos", target_w, target_h)
        prompt_embeds = (
            request.conditioning
            if isinstance(request.conditioning, list)
            else runtime.encode_prompt(
                request.prompt
                or (request.conditioning if isinstance(request.conditioning, str) else "")
            )
        )
        return runtime.refine_image(
            prepared,
            prompt_embeds,
            steps=params.steps,
            denoise=params.denoise,
            seed=params.seed,
        )

    def release(self) -> None:
        with self._lock:
            for runtime in self._runtimes.values():
                runtime.release()
            self._runtimes.clear()
            self.residency.forget_owner(BACKEND_ID)
        gc.collect()
