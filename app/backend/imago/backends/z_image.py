"""Native Z-Image Turbo backend (text-to-image & cross-model refinement)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from .. import accel, loaders, sampling
from ..quantization import parse_quantized_checkpoint
from ..vae_decode import decode_items, diffusers_tiling_suspended
from ..components import COMPONENTS, Component, ComponentCache, ComponentRuntime, model_part
from .component_backend import ComponentBackend, RuntimeSession
from .base import RefineSettings, RenderRequest, StageTimer
from .configuration import RuntimeEnvironment, bundle_assets, runtime_settings, settings_options
from .z_image_contract import DENOISE_PROGRAM_ID, DESCRIPTOR, SAMPLER, SCHEDULER
from .render_planning import CompiledRender, single_pass
from ..int8 import device_supports_int8_attention, fuse_parallel_linears, quantize_turbo, scaled_dot_product_attention


if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow_config import WorkflowConfig

BACKEND_ID = "z_image"
#: Turbo's flow-matching shift.
SHIFT = 3.0

_QWEN3_CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@dataclass(frozen=True)
class ZImageModels:
    dit: Path
    text_encoder: Path
    tokenizer: Path
    vae: Path
    device: str
    dtype: torch.dtype
    acceleration_mode: str = "standard"
    fp8_backend: str = "auto"
    int8_backend: str = "auto"


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> ZImageModels:
    return ZImageModels(
        **bundle_assets(environment, plan, "dit", "text_encoder", "tokenizer", "vae"),
        **runtime_settings(environment, plan),
    )


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return single_pass(cfg, DENOISE_PROGRAM_ID)


def turbo_sigmas(count: int) -> Tensor:
    """Turbo's schedule, as the reference pipeline computes it: ``count``
    evenly spaced sigmas from 1 shifted by :data:`SHIFT` (in float32), then 0."""
    base = np.array(torch.linspace(1.0, 1 / count, count).tolist()).astype(np.float32)
    shifted = SHIFT * base / (1 + (SHIFT - 1) * base)
    return torch.cat([torch.from_numpy(shifted).to(torch.float32), torch.zeros(1)])


def build_z_image_sigmas(
    model_sampling: sampling.FlowModelSampling,
    scheduler: str,
    steps: int,
    *,
    denoise: float = 1.0,
) -> Tensor:
    """Build Z-Image's denoise schedule; ``simple`` preserves Turbo's exact
    shifted linspace while other schedulers use the shared FlowMatch curve."""
    if scheduler == SCHEDULER:
        return sampling.executed_sigmas(turbo_sigmas, steps, denoise)
    return sampling.executed_sigmas(
        lambda total: sampling.calculate_sigmas(model_sampling, scheduler, total, denoise=1.0),
        steps,
        denoise,
    )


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

            out = scaled_dot_product_attention(q, k, v, use_int8=self.use_int8_attention, attn_mask=attention_mask)

            hidden_states = out.transpose(1, 2).flatten(2, 3).to(dtype_q)
            output = attn.to_out[0](hidden_states)
            if len(attn.to_out) > 1:
                output = attn.to_out[1](output)
            return output

    return _FastZSingleStreamAttnProcessor(use_int8_attention)


def _optimize_z_image_transformer(model: torch.nn.Module, *, use_int8_attention: bool = False) -> int:
    """Fuse QKV projections and install the TorchInductor-friendly attention processor."""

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
        fused = fuse_parallel_linears((q, k, v))
        if fused is None:
            continue
        mod._fused_qkv = fused
        mod._fused_qkv_dims = (q.out_features, k.out_features, v.out_features)
        mod.to_q = mod.to_k = mod.to_v = None
        fused_count += 1
    return fused_count


class ZImageRuntime(ComponentRuntime):
    def __init__(self, models: ZImageModels, components: ComponentCache = COMPONENTS):
        super().__init__(components)
        self.models = models
        dtype = str(models.dtype)
        self.components = {
            "dit": Component(BACKEND_ID, "dit", (models.dit,), settings_options(models), models.device, immutable=True),
            "text_encoder": Component(BACKEND_ID, "text_encoder", (models.text_encoder,), (dtype,), models.device, immutable=True),
            "vae": Component(BACKEND_ID, "vae", (models.vae,), (dtype,), models.device, immutable=True),
        }
        self._tokenizer = None
        self._scheduler = None
        # SHIFT as the shared sampler's exponential shift.
        self._model_sampling = sampling.FlowModelSampling(shift=math.log(SHIFT))

    @property
    def scheduler(self):
        if self._scheduler is None:
            from diffusers import FlowMatchEulerDiscreteScheduler

            self._scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=SHIFT,
                use_dynamic_shifting=False,
            )
        return self._scheduler

    @model_part
    def dit(self):
        from diffusers import ZImageTransformer2DModel
        from diffusers.loaders.single_file_utils import (
            convert_z_image_transformer_checkpoint_to_diffusers,
        )
        from safetensors.torch import load_file

        model = loaders.build_quantized_dit(
            parse_quantized_checkpoint(
                convert_z_image_transformer_checkpoint_to_diffusers(load_file(str(self.models.dit))), label="Z-Image",
            ),
            lambda _state: ZImageTransformer2DModel(),
            label="Z-Image", device=self.models.device, dtype=self.models.dtype,
            fp8_backend=self.models.fp8_backend, int8_backend=self.models.int8_backend,
        )
        is_cuda = torch.device(self.models.device).type == "cuda"
        use_int8_attn = False
        if self.models.acceleration_mode == "turbo":

            quantize_turbo(model, model.layers, self.models.device, self.models.dtype, label="Z-Image")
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
            accel.compile_repeated_blocks(model.layers)
        return model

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

    @model_part
    def text_encoder(self):
        from safetensors.torch import load_file
        from transformers import Qwen3Config, Qwen3Model
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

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
        return model

    @model_part
    def vae(self):
        from diffusers import AutoencoderKL
        from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
        from safetensors.torch import load_file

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
        return vae

    def _t2i_pipeline(self):
        from diffusers import ZImagePipeline

        return ZImagePipeline(
            scheduler=self.scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            transformer=self.dit,
        )

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> list[Tensor]:
        def encode() -> list[Tensor]:
            embeds, _ = self._t2i_pipeline().encode_prompt(
                prompt=prompt,
                device=self.models.device,
                do_classifier_free_guidance=False,
            )
            return list(embeds)

        return list(self.role_cache("text_encoder", "prompts", max_entries=16).get_or_compute(prompt, encode))

    @torch.inference_mode()
    def sample_latent(
        self,
        prompt_embeds: list[Tensor],
        *,
        width: int,
        height: int,
        steps: int,
        seed: int,
        batch_size: int,
        negative: list[Tensor] | None = None,
        cfg: float = 1.0,
        sampler_name: str = SAMPLER,
        scheduler: str = SCHEDULER,
        init_latent: Tensor | None = None,
        denoise: float = 1.0,
        cfg_cutoff: float = DESCRIPTOR.cfg_cutoff,
    ) -> Tensor:
        """Sample the whole batch in one DiT call per step (the transformer
        takes a list of images); supports multi-sampler/scheduler schedules,
        optional tapered CFG via ``cfg_cutoff``, and partial denoise redraws
        from ``init_latent``."""
        dit = self.dit
        device = self.models.device
        scale = DESCRIPTOR.latent_downsample * 2
        # Seeded CPU noise, as every backend draws it: a seed renders the same
        # image on any device, and each batch item equals its own seed alone.
        noise = sampling.seeded_noise(
            (batch_size, dit.in_channels, 2 * (height // scale), 2 * (width // scale)), seed,
        ).to(device)
        latent_image = (
            init_latent.to(device=device, dtype=torch.float32) if init_latent is not None
            else torch.zeros_like(noise)
        )
        conditioning = (
            list(prompt_embeds) if len(prompt_embeds) == batch_size
            else [embeds for embeds in prompt_embeds for _ in range(batch_size)]
        )
        cfg_val = float(cfg)
        use_cfg = cfg_val != 1.0 and negative is not None
        neg_conditioning = (
            (
                list(negative) if len(negative) == batch_size
                else [embeds for embeds in negative for _ in range(batch_size)]
            )
            if use_cfg
            else None
        )
        sigmas = build_z_image_sigmas(self._model_sampling, scheduler, steps, denoise=denoise).to(device)
        guided = sampling.guided_steps(sigmas, cfg_cutoff) if use_cfg else (None, None)

        def predict(x: Tensor, sigma: Tensor, cond: list[Tensor]) -> Tensor:
            timestep = (1000 - sigma * 1000) / 1000
            output = dit(
                list(x.to(dit.dtype).unsqueeze(2).unbind(dim=0)), timestep, cond, return_dict=False,
            )[0]
            # The model predicts the direction toward the noise.
            return -torch.stack([item.float() for item in output]).squeeze(2)

        def velocity(x: Tensor, sigma: Tensor) -> Tensor:
            pos = predict(x, sigma, conditioning)
            if neg_conditioning is not None and sampling.within_step_bounds(sigma, guided):
                neg = predict(x, sigma, neg_conditioning)
                return sampling.cfg_combine(pos, neg, cfg_val)
            return pos

        return sampling.sample(
            velocity, noise, latent_image, sigmas, sampler_name,
            self._model_sampling, seed=seed, disable_pbar=True,
        )

    @torch.inference_mode()
    def decode_vae(self, latents: Tensor) -> Tensor:
        """Decode pipeline latents to BHWC [0, 1], one image at a time, in one
        pass when it fits and otherwise in 1024 px tiles."""
        vae = self.vae
        latents = latents / vae.config.scaling_factor + vae.config.shift_factor

        def decode(latent: Tensor) -> Tensor:
            return vae.decode(latent.to(vae.dtype), return_dict=False)[0]

        with diffusers_tiling_suspended(vae):
            return decode_items(
                latents, decode, scale=DESCRIPTOR.latent_downsample, bytes_per_pixel=DESCRIPTOR.memory.decode_per_pixel,
                device=self.models.device, label="Z-Image", finish=lambda pixels: pixels.movedim(1, -1),
            )

    @torch.inference_mode()
    def encode_vae(self, frame: Tensor) -> Tensor:
        """BHWC ``[0, 1]`` pixels to the sampling latent space: the VAE
        posterior mean, as every backend encodes a redraw's frame."""
        vae = self.vae
        pixels = frame[..., :3].detach().to(self.models.device, vae.dtype).movedim(-1, 1) * 2 - 1
        latent = vae.encode(pixels).latent_dist.mode().float()
        return (latent - vae.config.shift_factor) * vae.config.scaling_factor

    @torch.inference_mode()
    def refine_frame(
        self, frame: Tensor, conditioning: list[Tensor], negative: list[Tensor] | None, seed: int, settings: RefineSettings,
    ) -> Tensor:
        """Partially denoise one BHWC ``[0, 1]`` frame (RefineRuntime)."""
        batch, height, width, _ = frame.shape
        samples = self.sample_latent(
            conditioning,
            width=width,
            height=height,
            steps=settings.steps,
            seed=seed,
            batch_size=batch,
            negative=negative,
            cfg=settings.cfg,
            sampler_name=settings.sampler,
            scheduler=settings.scheduler,
            init_latent=self.encode_vae(frame),
            denoise=settings.denoise,
            cfg_cutoff=settings.cfg_cutoff,
        )
        return self.decode_vae(samples)


class ZImageBackend(ComponentBackend):
    descriptor = DESCRIPTOR
    model_config = staticmethod(model_config)
    runtime_class = ZImageRuntime

    def prepare_render(
        self,
        runtime: ZImageRuntime,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say,
    ) -> RuntimeSession:
        denoise = request.plan.render.denoise
        with self.encoding_prompt(stage, say, runtime):
            prompt_embeds = runtime.encode_prompt(request.prompt)
            negative_embeds = (
                runtime.encode_prompt(request.inputs.negative_prompt or "")
                if request.uses_negative
                else None
            )
        return RuntimeSession(
            runtime,
            prompt_embeds,
            request.prompt,
            sample_args={
                "width": request.width,
                "height": request.height,
                "steps": denoise.steps,
                "batch_size": request.plan.intent.batch_size,
                "negative": negative_embeds,
                "cfg": float(denoise.cfg),
                "sampler_name": denoise.sampler,
                "scheduler": denoise.scheduler,
                "cfg_cutoff": denoise.guidance.cutoff,
            },
        )
