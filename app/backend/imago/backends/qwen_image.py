"""Native Qwen-Image-2.1 backend (text-to-image, multi-image editing, RGBA alpha, and refine)."""

from __future__ import annotations

import re
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import torch
from torch import Tensor

from .. import accel, image_ops, loaders, sampling
from ..quantization import parse_quantized_checkpoint, strip_checkpoint_prefix
from ..resolution import fit_dimensions
from ..models.qwen_image21 import (
    QwenImage21Transformer2DModel,
    prefix_kv_cache,
    process_latent_in,
    process_latent_out,
)
from ..models.qwen_chat import IMAGE_SLOT, chat_template
from ..models.text_encoder import (
    IM_START,
    Qwen3VLTextEncoder,
    load_qwen3vl_8b_from,
    qwen3vl_8b_component,
)
from ..degrid import suppress_vae_nyquist_grid
from ..vae_decode import decode_items
from ..components import COMPONENTS, Component, ComponentCache, ComponentRuntime, model_part
from .component_backend import ComponentBackend, RuntimeSession
from .base import RefineSettings, RenderRequest, StageTimer, progress_label
from .configuration import RuntimeEnvironment, bundle_assets, runtime_settings, settings_options
from .qwen_image_contract import DENOISE_PROGRAM_ID, DESCRIPTOR
from .render_planning import CompiledRender, single_pass


if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow_config import WorkflowConfig

BACKEND_ID = "qwen_image"
# Upstream Qwen-Image-2.1 FlowMatchEulerDiscreteScheduler dynamic exponential shift parameters.
QWEN_IMAGE21_BASE_SEQ_LEN = 256
QWEN_IMAGE21_MAX_SEQ_LEN = 8192
QWEN_IMAGE21_BASE_SHIFT = 0.5
QWEN_IMAGE21_MAX_SHIFT = 0.9
QWEN_IMAGE21_SHIFT_TERMINAL = 0.02
_ALPHA_PROMPT_RE = re.compile(
    r"transparent|alpha\s+channel|\brgba\b|output\s+a\s+png|透明|去背景|无背景",
    re.IGNORECASE,
)


def dynamic_shift_mu(width: int, height: int) -> float:
    """Resolution-adaptive exponential time-shift ``mu`` matching upstream Qwen-Image-2.1."""
    scale = DESCRIPTOR.latent_downsample
    seq_len = max(1, (height // scale) * (width // scale))
    slope = (QWEN_IMAGE21_MAX_SHIFT - QWEN_IMAGE21_BASE_SHIFT) / (
        QWEN_IMAGE21_MAX_SEQ_LEN - QWEN_IMAGE21_BASE_SEQ_LEN
    )
    intercept = QWEN_IMAGE21_BASE_SHIFT - slope * QWEN_IMAGE21_BASE_SEQ_LEN
    return float(seq_len * slope + intercept)


def stretch_sigmas_to_terminal(
    sigmas: Tensor,
    terminal: float = QWEN_IMAGE21_SHIFT_TERMINAL,
) -> Tensor:
    """Stretch non-zero sigmas so the final non-zero step lands at ``terminal``."""
    if sigmas.numel() < 2 or terminal <= 0.0:
        return sigmas
    nonzero = sigmas[:-1]
    tail = float(nonzero[-1].item())
    if tail <= 0.0 or tail >= 1.0:
        return sigmas
    one_minus = 1.0 - nonzero
    scale_factor = float(one_minus[-1].item()) / (1.0 - terminal)
    if scale_factor <= 0.0:
        return sigmas
    stretched = 1.0 - (one_minus / scale_factor)
    return torch.cat([stretched, sigmas[-1:]])


def build_qwen_schedule(
    scheduler: str,
    width: int,
    height: int,
    steps: int,
    *,
    denoise: float = 1.0,
) -> tuple[sampling.FlowModelSampling, Tensor]:
    """Build the resolution-shifted, terminal-stretched sigma schedule for ``(width, height)``."""
    model_sampling = sampling.FlowModelSampling(shift=dynamic_shift_mu(width, height))
    sigmas = sampling.executed_sigmas(
        lambda total: stretch_sigmas_to_terminal(
            sampling.calculate_sigmas(model_sampling, scheduler, total, denoise=1.0)
        ),
        steps,
        denoise,
    )
    return model_sampling, sigmas


def prompt_requests_alpha(prompt: str) -> bool:
    """Return True when the prompt explicitly asks for transparent/RGBA PNG output."""
    return bool(_ALPHA_PROMPT_RE.search(prompt or ""))


_OPAQUE_ALPHA_THRESHOLD = 253.0 / 255.0

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
#: Qwen-Image-2.1's chat template; ``{}`` takes the prompt.
PROMPT_TEMPLATE = chat_template(system=SYSTEM_PROMPT)


def prompt_template(image_count: int) -> str:
    """The chat template with ``<image1>...<imageN>`` reference slots before the prompt."""
    if image_count <= 0:
        return PROMPT_TEMPLATE
    refs = " ".join(
        f"<image{index}>{IMAGE_SLOT}"
        for index in range(1, image_count + 1)
    )
    return chat_template(system=SYSTEM_PROMPT, user_prefix=refs)


def encode_text(
    encoder: Qwen3VLTextEncoder,
    prompt: str,
    images: Sequence[Tensor] = (),
    *,
    reference_keys: tuple[str, ...] | None = None,
) -> tuple[Tensor, list[int]]:
    """Qwen-Image-2.1 conditioning for ``prompt`` and its reference images.

    * Uses the last decoder layer output BEFORE final RMSNorm.
    * Drops the system turn (everything before the second ``<|im_start|>``).
    * Drops ``<|image_pad|>`` vision spans and returns their splice indices
      (the image slots) so the DiT inserts reference VAE latents between
      ``<|vision_start|>`` and ``<|vision_end|>``.
    """
    conversation = prompt_template(len(images)).format(prompt if prompt else " ")
    (out,), tokens = encoder.decoder_layer_outputs(
        conversation, (-1,), images=images, reference_keys=reference_keys,
    )
    im_starts = [i for i, tok in enumerate(tokens) if tok == IM_START]
    keep = torch.ones(out.shape[1], dtype=torch.bool)
    if len(im_starts) > 1:
        keep[: im_starts[1]] = False

    slots: list[int] = []
    if images:
        image_token = encoder.config.image_token_id
        i = 0
        total = len(tokens)
        while i < total:
            if tokens[i] == image_token:
                start = i
                while i < total and tokens[i] == image_token:
                    i += 1
                keep[start:i] = False
                slots.append(int(keep[:start].sum()))
            else:
                i += 1

    return out[:, keep.to(out.device)].contiguous(), slots


@dataclass(frozen=True)
class QwenImageModels:
    dit: Path
    text_encoder: Path
    vae: Path
    device: str
    dtype: torch.dtype
    acceleration_mode: str = "standard"
    fp8_backend: str = "auto"
    int8_backend: str = "auto"


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> QwenImageModels:
    return QwenImageModels(
        **bundle_assets(environment, plan, "dit", "text_encoder", "vae"),
        **runtime_settings(environment, plan),
    )


def edit_canvas_dimensions(
    width: int,
    height: int,
    resolution: int | None = 1024,
) -> tuple[int, int]:
    """Edit dimensions matching the Qwen-Image-2.1 reference spec: the
    source's aspect at ``resolution`` squared pixels (0 keeps its size),
    each side clamped to the model's limits."""
    if width <= 0 or height <= 0:
        raise ValueError("source image dimensions must be positive")
    budget = 1024 if resolution is None else int(resolution)
    return fit_dimensions(
        width, height, multiple=DESCRIPTOR.resolution.multiple,
        max_side=DESCRIPTOR.resolution.max_dimension, area=budget * budget if budget > 0 else None,
        keep_aspect=False,
    )


def prepare_reference_image(
    image: Tensor,
    resolution: int | None = 1024,
) -> tuple[Tensor, Tensor]:
    """Resize one BHWC reference image to 32-aligned size for both VLM and RGBA VAE.

    Returns ``(vlm_rgb, vae_rgba)`` where ``vlm_rgb`` composites any alpha over
    white (matching the Qwen-Image-2.1 conditioning spec) and ``vae_rgba`` preserves
    all 4 channels (padding opaque alpha ``1.0`` for RGB inputs).
    """
    if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] not in (3, 4):
        raise ValueError("each Qwen Image 2.1 reference must be a BHWC RGB or RGBA tensor")
    single = image[:1].float().clamp(0.0, 1.0)
    src_h, src_w = int(single.shape[1]), int(single.shape[2])
    target_w, target_h = edit_canvas_dimensions(src_w, src_h, resolution)
    if (target_w, target_h) != (src_w, src_h):
        resized = image_ops.resize_bhwc(single, "lanczos", target_w, target_h)
    else:
        resized = single
    if resized.shape[-1] == 4:
        rgb = resized[..., :3]
        alpha = resized[..., 3:4]
        vlm_rgb = (rgb * alpha + (1.0 - alpha)).clamp(0.0, 1.0)
        vae_rgba = resized
    else:
        vlm_rgb = resized
        opaque = torch.ones_like(resized[..., :1])
        vae_rgba = torch.cat([resized, opaque], dim=-1)
    return vlm_rgb, vae_rgba


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return single_pass(cfg, DENOISE_PROGRAM_ID, cfg_scale=float(cfg.cfg))


def _detect_dit_config(state_dict: dict[str, Tensor]) -> dict[str, Any]:
    head_dim = int(state_dict["transformer_blocks.0.attn.norm_q.weight"].shape[0])
    inner_dim = int(state_dict["img_in.weight"].shape[0])
    in_channels = int(state_dict["img_in.weight"].shape[1])
    out_channels = int(state_dict["proj_out.weight"].shape[0])
    context_in_dim = int(state_dict["txt_in.text_norm.weight"].shape[0])
    block_indices = {
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith("transformer_blocks.") and key.split(".")[1].isdigit()
    }
    num_layers = max(block_indices) + 1 if block_indices else 32
    gate_up = state_dict.get("transformer_blocks.0.img_mlp.gate_up.weight")
    if gate_up is not None:
        mlp_ratio = int(gate_up.shape[0]) // 2 // inner_dim
        fused_mlp = True
    else:
        mlp_ratio = int(state_dict["transformer_blocks.0.img_mlp.proj.weight"].shape[0]) // inner_dim
        fused_mlp = False
    return {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "num_layers": num_layers,
        "attention_head_dim": head_dim,
        "num_attention_heads": inner_dim // head_dim,
        "context_in_dim": context_in_dim,
        "mlp_ratio": mlp_ratio,
        "fused_mlp": fused_mlp,
    }


class QwenImageRuntime(ComponentRuntime):
    """Lazy, residency-managed runtime for Qwen-Image-2.1."""

    def __init__(self, models: QwenImageModels, components: ComponentCache = COMPONENTS):
        super().__init__(components)
        self.models = models
        dtype = str(models.dtype)
        self.components = {
            "dit": Component(BACKEND_ID, "dit", (models.dit,), settings_options(models), models.device, immutable=True),
            "text_encoder": qwen3vl_8b_component(BACKEND_ID, models),
            "vae": Component(BACKEND_ID, "vae", (models.vae,), (dtype,), models.device, immutable=True),
        }

    @model_part
    def dit(self) -> QwenImage21Transformer2DModel:
        from safetensors.torch import load_file

        model = loaders.build_quantized_dit(
            parse_quantized_checkpoint(
                {strip_checkpoint_prefix(key): val for key, val in load_file(str(self.models.dit)).items()},
                label="Qwen-Image",
            ),
            lambda state: QwenImage21Transformer2DModel(**_detect_dit_config(state)),
            label="Qwen-Image", device=self.models.device, dtype=self.models.dtype,
            fp8_backend=self.models.fp8_backend, int8_backend=self.models.int8_backend,
        )
        accel.tune_backends()
        model.optimize_for_inference(int8_turbo=(self.models.acceleration_mode == "turbo"))
        if torch.device(self.models.device).type == "cuda":
            for block in model.transformer_blocks:
                block._compiled_cached = accel.compile_module(
                    block._forward_cached_impl, dynamic=True
                )
            accel.compile_repeated_blocks(model.transformer_blocks)
        return model

    @model_part
    def text_encoder(self) -> Qwen3VLTextEncoder:
        return load_qwen3vl_8b_from(self.models)

    @model_part
    def vae(self):
        from diffusers import AutoencoderKLQwenImage21
        from safetensors.torch import load_file

        with torch.device("meta"):
            vae = AutoencoderKLQwenImage21()
        state = load_file(str(self.models.vae))
        vae.load_state_dict(state, strict=True, assign=True)
        del state
        vae = vae.to(self.models.device, dtype=self.models.dtype).eval().requires_grad_(False)
        if torch.device(self.models.device).type == "cuda":
            # Compiled, the decoder runs ~1.4-1.7x faster; channels-last is slower here.
            vae.decoder = accel.compile_module(vae.decoder)
        return vae

    @torch.no_grad()
    def encode_vae(self, image_rgba_bhwc: Tensor) -> Tensor:
        """Encode BHWC [0, 1] RGBA (or RGB) tensor -> normalized 64-ch latent ``(B, 64, H//16, W//16)``."""
        img = image_rgba_bhwc.to(self.models.device, dtype=self.models.dtype)
        if img.shape[-1] == 3:
            img = torch.cat([img, torch.ones_like(img[..., :1])], dim=-1)
        x = (img * 2.0 - 1.0).movedim(-1, 1).unsqueeze(2)  # (B, 4, 1, H, W)
        latent = self.vae.encode(x).latent_dist.mode().squeeze(2)  # (B, 64, H//16, W//16)
        return process_latent_in(latent)

    @torch.no_grad()
    def decode_vae(
        self,
        latent: Tensor,
        *,
        preserve_alpha: bool = False,
        degrid: bool = True,
    ) -> Tensor:
        """Decode normalized 64-ch latent -> BHWC float32 [0, 1] (RGBA if transparent or requested, else RGB)."""
        z = process_latent_out(latent.to(self.models.device, dtype=self.models.dtype)).unsqueeze(2)

        def finish(pixels: Tensor) -> Tensor:
            pixels = pixels.squeeze(2)  # (1, 4, H, W): RGB plus alpha
            rgb = suppress_vae_nyquist_grid(pixels[:, :3]) if degrid else pixels[:, :3]
            return torch.cat([rgb, pixels[:, 3:4]], dim=1)

        # 1024 px tiles (latent / 16) blending over 256 px.
        rgba = decode_items(
            z, lambda part: self.vae.decode(part).sample, scale=16, tile=64, overlap=16,
            bytes_per_pixel=DESCRIPTOR.memory.decode_per_pixel, device=self.models.device, label="Qwen Image", finish=finish,
        )
        if preserve_alpha or float(rgba[:, 3].min()) < _OPAQUE_ALPHA_THRESHOLD:
            return rgba.movedim(1, -1).contiguous()
        return rgba[:, :3].movedim(1, -1).contiguous()

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> Tensor:
        cond, _ = self.encode_conditioning(prompt)
        return cond

    @torch.no_grad()
    def encode_conditioning(
        self,
        prompt: str,
        vlm_images: Sequence[Tensor] = (),
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> tuple[Tensor, list[int]]:
        prompts = self.role_cache("text_encoder", "prompts", max_entries=16, max_bytes=256 * 1024**2)
        # Reference images are remembered by content (``reference_keys``) and
        # the size they were encoded at; ad-hoc images are not remembered.
        if not vlm_images:
            key: Hashable | None = prompt
        elif reference_keys is not None:
            key = (prompt, tuple(reference_keys), tuple(tuple(image.shape) for image in vlm_images))
        else:
            key = None
        cached = prompts.get(key) if key is not None else None
        if cached is not None:
            return cached[0], list(cached[1])
        cond, slots = encode_text(
            self.text_encoder,
            prompt,
            vlm_images,
            reference_keys=reference_keys,
        )
        if key is not None:
            prompts.put(key, (cond, list(slots)))
        return cond, slots

    @torch.no_grad()
    def sample_latent(
        self,
        positive: Tensor,
        *,
        negative: Tensor | None,
        ref_latents: Sequence[Tensor],
        image_slots: Sequence[int],
        negative_image_slots: Sequence[int],
        width: int,
        height: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        batch_size: int = 1,
        init_latent: Tensor | None = None,
        denoise: float = 1.0,
        cfg_cutoff: float = 1.0,
    ) -> Tensor:
        batch = init_latent.shape[0] if init_latent is not None else batch_size
        accel.tune_backends()
        dit = self.dit
        device = self.models.device
        dtype = self.models.dtype

        model_sampling, sigmas = build_qwen_schedule(
            scheduler, width, height, steps, denoise=denoise,
        )
        sigmas = sigmas.to(device)
        guided = sampling.guided_steps(sigmas, cfg_cutoff)
        scale = DESCRIPTOR.latent_downsample
        refs = tuple(ref.to(device=device, dtype=dtype) for ref in ref_latents)
        cfg_val = float(cfg)

        def render(index: int, item_seed: int) -> Tensor:
            latent_image = (
                init_latent[index : index + 1].to(device=device, dtype=torch.float32) if init_latent is not None
                else torch.zeros(
                    (1, DESCRIPTOR.latent_channels, height // scale, width // scale),
                    device=device, dtype=torch.float32,
                )
            )
            noise = sampling.prepare_noise(latent_image, item_seed).to(device)
            pos_cond = sampling.batch_item(positive, index, batch).to(device=device, dtype=dtype)
            neg_cond = (
                sampling.batch_item(negative, index, batch).to(device=device, dtype=dtype)
                if negative is not None and cfg_val != 1.0 else None
            )
            with prefix_kv_cache() as kv_cache:
                def velocity(x_in: Tensor, sigma: Tensor) -> Tensor:
                    sigma_1d = sigma.reshape(-1)
                    x_cast = x_in.to(dtype)
                    pred_pos = dit(
                        x_cast,
                        sigma_1d,
                        pos_cond,
                        ref_latents=refs,
                        image_slots=image_slots,
                        prefix_cache=kv_cache,
                        cache_key="pos",
                    ).float()
                    if neg_cond is not None and sampling.within_step_bounds(sigma, guided):
                        pred_neg = dit(
                            x_cast,
                            sigma_1d,
                            neg_cond,
                            ref_latents=refs,
                            image_slots=negative_image_slots,
                            prefix_cache=kv_cache,
                            cache_key="neg",
                        ).float()
                        return sampling.cfg_combine(pred_pos, pred_neg, cfg_val)
                    return pred_pos

                return sampling.sample(
                    velocity, noise, latent_image, sigmas, sampler_name, model_sampling,
                    seed=item_seed, disable_pbar=True,
                )

        # One image per sampling run: each runs the same compiled batch-1
        # graph as a single render (turbo's batched INT8 rounded
        # differently), and batching gained at most ~5% on an H100.
        return sampling.per_item(batch, seed, render)

    @torch.no_grad()
    def refine_frame(
        self, frame: Tensor, conditioning: Tensor, negative: Tensor | None, seed: int, settings: RefineSettings,
    ) -> Tensor:
        """Partially denoise one BHWC ``[0, 1]`` RGB frame (RefineRuntime)."""
        _, height, width, _ = frame.shape
        samples = self.sample_latent(
            conditioning,
            negative=negative,
            ref_latents=(),
            image_slots=(),
            negative_image_slots=(),
            width=width,
            height=height,
            steps=settings.steps,
            cfg=settings.cfg,
            sampler_name=settings.sampler,
            scheduler=settings.scheduler,
            seed=seed,
            init_latent=self.encode_vae(frame),
            denoise=settings.denoise,
            cfg_cutoff=settings.cfg_cutoff,
        )
        # decode_vae adds alpha whenever the decode is not fully opaque.
        return self.decode_vae(samples, degrid=settings.degrid)[..., :3]


class QwenImageBackend(ComponentBackend):
    descriptor = DESCRIPTOR
    model_config = staticmethod(model_config)
    runtime_class = QwenImageRuntime

    edit_canvas_dimensions = staticmethod(edit_canvas_dimensions)

    def prepare_render(
        self,
        runtime: QwenImageRuntime,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say,
    ) -> RuntimeSession:
        inputs = request.inputs
        denoise = request.plan.render.denoise
        mode = self.descriptor.reference_mode(inputs.reference_mode)
        raw_refs = list(request.references)
        prompt = request.prompt

        vlm_images: list[Tensor] = []
        ref_latents: list[Tensor] = []
        width, height = request.width, request.height
        if raw_refs:
            say(progress_label(1, f"preparing {len(raw_refs)} reference image{'s' if len(raw_refs) != 1 else ''} ({self.descriptor.display_name})"))
            with stage("edit_source_encode"):
                resolution = inputs.reference_resolution
                for index, ref in enumerate(raw_refs):
                    vlm_rgb, vae_rgba = prepare_reference_image(ref, resolution=resolution)
                    if index == 0 and inputs.reference_source_size:
                        height, width = int(vae_rgba.shape[1]), int(vae_rgba.shape[2])
                    vlm_images.append(vlm_rgb)
                    ref_latents.append(runtime.encode_vae(vae_rgba))

        with self.encoding_prompt(stage, say, runtime):
            pos, pos_slots = runtime.encode_conditioning(
                prompt,
                vlm_images,
                reference_keys=request.reference_keys if vlm_images else None,
            )
            neg: Tensor | None = None
            neg_slots: list[int] = []
            if request.uses_negative:
                neg, neg_slots = runtime.encode_conditioning(
                    inputs.negative_prompt or "",
                    vlm_images,
                    reference_keys=request.reference_keys if vlm_images else None,
                )

        preserve_alpha = bool((mode is not None and mode.alpha_output) or prompt_requests_alpha(prompt))
        return RuntimeSession(
            runtime,
            pos,
            prompt,
            sample_args={
                "negative": neg,
                "ref_latents": tuple(ref_latents),
                "image_slots": tuple(pos_slots),
                "negative_image_slots": tuple(neg_slots),
                "width": width,
                "height": height,
                "steps": denoise.steps,
                "cfg": float(denoise.cfg),
                "sampler_name": denoise.sampler,
                "scheduler": denoise.scheduler,
                "cfg_cutoff": denoise.guidance.cutoff,
                "batch_size": request.plan.intent.batch_size,
            },
            decode_args={"preserve_alpha": preserve_alpha, "degrid": inputs.vae_degrid},
        )

