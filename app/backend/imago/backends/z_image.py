"""Native Z-Image Turbo backend (text-to-image & cross-model refinement)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from .. import accel, sampling
from ..bundles import resolve_bundle
from ..loaders import normalize_model_root
from ..vae_decode import decode_items, diffusers_tiling_suspended
from ..components import COMPONENTS, Component, ComponentCache, ComponentRuntime
from .component_backend import ComponentBackend
from .base import RefineSettings, RenderRequest, StageTimer, progress_label
from .configuration import RuntimeEnvironment, model_dtype
from .z_image_contract import DENOISE_PROGRAM_ID, DESCRIPTOR, SAMPLER, SCHEDULER
from .render_planning import CompiledRender, single_pass


if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow import WorkflowConfig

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


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> ZImageModels:
    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    return ZImageModels(
        dit=root / bundle.component("dit").asset,
        text_encoder=root / bundle.component("text_encoder").asset,
        tokenizer=root / bundle.component("tokenizer").asset,
        vae=root / bundle.component("vae").asset,
        device=environment.device,
        dtype=model_dtype(plan),
        acceleration_mode=foundation.acceleration_mode,
    )


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return single_pass(cfg, DENOISE_PROGRAM_ID, cfg_scale=1.0, sampler=SAMPLER, scheduler=SCHEDULER)


def turbo_sigmas(count: int) -> Tensor:
    """Turbo's schedule, as the reference pipeline computes it: ``count``
    evenly spaced sigmas from 1 shifted by :data:`SHIFT` (in float32), then 0."""
    base = np.array(torch.linspace(1.0, 1 / count, count).tolist()).astype(np.float32)
    shifted = SHIFT * base / (1 + (SHIFT - 1) * base)
    return torch.cat([torch.from_numpy(shifted).to(torch.float32), torch.zeros(1)])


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
    from ..int8 import fuse_parallel_linears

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
            "dit": Component(BACKEND_ID, "dit", (models.dit,), (dtype, models.acceleration_mode), models.device, immutable=True),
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

    @property
    def dit(self):
        return self.component("dit", self._load_dit)

    def _load_dit(self):
        from diffusers import ZImageTransformer2DModel
        from diffusers.loaders.single_file_utils import (
            convert_z_image_transformer_checkpoint_to_diffusers,
        )
        from safetensors.torch import load_file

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
        if self.models.acceleration_mode == "turbo":
            from ..int8 import device_supports_int8_attention, quantize_turbo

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

    @property
    def text_encoder(self):
        return self.component("text_encoder", self._load_text_encoder)

    def _load_text_encoder(self):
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

    @property
    def vae(self):
        return self.component("vae", self._load_vae)

    def _load_vae(self):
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
    ) -> Tensor:
        """Turbo's Euler sampling, without guidance, of the whole batch in one
        DiT call per step (the transformer takes a list of images)."""
        dit = self.dit
        device = self.models.device
        scale = DESCRIPTOR.latent_downsample * 2
        # Seeded CPU noise, as every backend draws it: a seed renders the same
        # image on any device, and each batch item equals its own seed alone.
        noise = sampling.seeded_noise(
            (batch_size, dit.in_channels, 2 * (height // scale), 2 * (width // scale)), seed,
        ).to(device)
        conditioning = [embeds for embeds in prompt_embeds for _ in range(batch_size)]
        sigmas = turbo_sigmas(steps).to(device)

        def velocity(x: Tensor, sigma: Tensor) -> Tensor:
            timestep = (1000 - sigma * 1000) / 1000
            output = dit(
                list(x.to(dit.dtype).unsqueeze(2).unbind(dim=0)), timestep, conditioning, return_dict=False,
            )[0]
            # The model predicts the direction toward the noise.
            return -torch.stack([item.float() for item in output]).squeeze(2)

        return sampling.sample(
            velocity, noise, torch.zeros_like(noise), sigmas, SAMPLER,
            self._model_sampling, seed=seed, disable_pbar=True,
        )

    @torch.inference_mode()
    def decode_latents(self, latents: Tensor) -> Tensor:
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
    def refine_frame(
        self, frame: Tensor, conditioning: list[Tensor], negative: Any, seed: int, settings: RefineSettings,
    ) -> Tensor:
        """Partially denoise one BHWC ``[0, 1]`` frame (RefineRuntime); the
        model takes no negative conditioning.

        Redraws keep the reference image-to-image pipeline, unlike every
        other sampling path: it draws the frame's VAE posterior sample and
        then the noise from one seeded CPU generator, and it starts at step
        ``int(n - n * strength)`` of an ``n``-step schedule, which can run one
        step more than ``steps`` (the default 3 steps at 0.35 run 4 of 9).
        :func:`imago.sampling.executed_sigmas` with seeded noise would change
        every Turbo redraw."""
        del negative
        strength = max(0.0, min(1.0, float(settings.denoise)))
        # The smallest schedule whose int(n * strength) covers ``steps``.
        inference_steps = max(settings.steps, round(settings.steps / strength))
        while int(inference_steps * strength) < settings.steps:
            inference_steps += 1
        out = self._img2img_pipeline()(
            prompt_embeds=conditioning,
            image=frame.detach().float().clamp(0.0, 1.0).movedim(-1, 1),
            strength=strength,
            num_inference_steps=inference_steps,
            guidance_scale=0.0,
            # Seeded on the CPU, like every backend's noise.
            generator=torch.Generator(device="cpu").manual_seed(seed),
            output_type="latent",
        ).images
        return self.decode_latents(out)

@dataclass
class ZImageRenderSession:
    runtime: ZImageRuntime
    conditioning: list[Tensor]
    rendered_prompt: str
    width: int
    height: int
    steps: int
    batch_size: int

    def sample_latent(self, seed: int) -> Tensor:
        return self.runtime.sample_latent(
            self.conditioning,
            width=self.width,
            height=self.height,
            steps=self.steps,
            seed=seed,
            batch_size=self.batch_size,
        )

    def decode(self, latent: Tensor) -> Tensor:
        return self.runtime.decode_latents(latent)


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
    ) -> ZImageRenderSession:
        say(progress_label(1, "encoding prompt (Z-Image)"))
        with stage("text_encode"):
            prompt_embeds = runtime.encode_prompt(request.prompt)
        return ZImageRenderSession(
            runtime=runtime,
            conditioning=prompt_embeds,
            rendered_prompt=request.prompt,
            width=request.width,
            height=request.height,
            steps=request.plan.render.denoise.steps,
            batch_size=request.plan.intent.batch_size,
        )
