# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.

from typing import List, Optional, Tuple
import torch
from omegaconf import DictConfig, ListConfig
from torch import Tensor

from imago.gpu_memory import available_cuda_bytes, retry_on_oom
from imago.seedvr2.config import create_object
from imago.seedvr2.logger import get_logger, log_on_entry, log_runtime
from imago.seedvr2.diffusion import (
    classifier_free_guidance_dispatcher,
    create_sampler_from_config,
    create_sampling_timesteps_from_config,
    create_schedule_from_config,
)
from imago.seedvr2.parallel import (
    ensure_model_device,
    get_device,
    meta_non_persistent_buffer_init_fn,
)

from imago.seedvr2.dit import na
from imago.quantization.marlin import WEIGHT_ONLY_FP8_BACKENDS


def load_checkpoint_state(path: str, dtype: torch.dtype, device="cpu") -> dict[str, Tensor]:
    """A ``.pth`` or ``.safetensors`` checkpoint on ``device`` with its
    floating-point tensors in ``dtype``."""
    from imago.loaders import load_state_dict

    return {
        key: (value.to(dtype) if value.is_floating_point() else value)
        for key, value in load_state_dict(str(path), device=device).items()
    }


#: Measured SeedVR2 VAE working set per 1088x1088 tile on H100 (41.8 GiB peak
#: at 4 tiles vs 30.7 GiB at 2), rounded up; scales with tile area.
VAE_TILE_WORKING_BYTES = 6 * 1024**3
VAE_TILE_REFERENCE_PIXELS = 1088 * 1088
#: Headroom left for allocator fragmentation and concurrent stages.
VAE_TILE_RESERVE_BYTES = 4 * 1024**3
#: Largest tile batch measured to help. Hopper gains from 4 tiles (H100 4K
#: SeedVR2 7.98 s -> 7.77 s live); Ampere loses 4-6% and nears its 80 GB
#: limit, so A100s keep 2.
VAE_MAX_TILE_BATCH_HOPPER = 4
VAE_MAX_TILE_BATCH = 2


def adaptive_tile_batch_size(device: torch.device, tile_size: Tuple[int, int]) -> int:
    """Largest power-of-two tile batch that fits in free VRAM for this GPU.

    Free memory, not total memory, decides: an 80 GB A100 holding the base
    DiT may have less room than the same card running SeedVR2 alone. The
    architecture caps the batch because the speed benefit is Hopper-only.
    """
    free = available_cuda_bytes(device)
    if free is None:
        return 1
    capability = torch.cuda.get_device_capability(device)
    max_batch = VAE_MAX_TILE_BATCH_HOPPER if capability >= (9, 0) else VAE_MAX_TILE_BATCH
    per_tile = VAE_TILE_WORKING_BYTES * max(
        1.0, tile_size[0] * tile_size[1] / VAE_TILE_REFERENCE_PIXELS,
    )
    batch = 1
    while (
        batch * 2 <= max_batch
        and batch * 2 * per_tile + VAE_TILE_RESERVE_BYTES <= free
    ):
        batch *= 2
    return batch


class VideoDiffusionInfer():
    def __init__(self, config: DictConfig, device: str | torch.device | None = None):
        self.config = config
        self.device = get_device(device)
        #: ``((tile_h, tile_w), (overlap_h, overlap_w))`` for spatial VAE tiling
        #: ``None`` keeps whole-frame behaviour.
        self.vae_tiling: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        #: Tiles per VAE call; ``None`` sizes the batch from free VRAM.
        self.vae_tile_batch_size: Optional[int] = 1

    def _tiling_kwargs(self) -> dict:
        if self.vae_tiling is None:
            return {}
        size, overlap = self.vae_tiling
        batch = self.vae_tile_batch_size
        if batch is None:
            batch = adaptive_tile_batch_size(self.device, size)
        return {
            "tiled": True,
            "tile_size": size,
            "tile_overlap": overlap,
            "tile_batch_size": batch,
        }

    def _run_tiled(self, call, tiling: dict):
        """Run a tiled VAE call, halving the tile batch after a CUDA OOM.

        The adaptive batch is sized from free memory, but A100s and H100s
        share VRAM with other resident models, so a concurrent allocation can
        still exhaust it; a smaller batch gives identical results.
        """
        def step_down(tiling: dict) -> dict | None:
            batch = int(tiling.get("tile_batch_size") or 1)
            if batch <= 1:
                return None
            get_logger(__name__).warning(
                "SeedVR2 VAE ran out of memory; retrying with %d tiles per batch", batch // 2,
            )
            return {**tiling, "tile_batch_size": batch // 2}

        return retry_on_oom(lambda tiling: call(**tiling), tiling, step_down)

    @staticmethod
    def get_condition(noise: Tensor, latent_blur: Tensor) -> Tensor:
        """The super-resolution condition: the encoded input and a ones mask,
        in ``noise``'s dtype."""
        t, h, w, c = noise.shape
        cond = torch.zeros([t, h, w, c + 1], device=noise.device, dtype=noise.dtype)
        cond[..., :-1] = latent_blur
        cond[..., -1:] = 1.0
        return cond

    @log_on_entry
    @log_runtime
    def configure_dit_model(
        self,
        checkpoint=None,
        fp8_backend="auto",
        acceleration_mode="standard",
    ):
        from imago import loaders
        from imago.quantization import cuda_free_memory, parse_quantized_checkpoint

        dtype = getattr(torch, self.config.dit.get("dtype", "bfloat16"))
        if fp8_backend not in WEIGHT_ONLY_FP8_BACKENDS:
            raise ValueError(f"unsupported SeedVR2 FP8 backend {fp8_backend!r}")
        if fp8_backend == "native":
            loaders.resolve_fp8_backend("native", self.device, dtype)

        # Without a checkpoint the DiT is built on the CPU with its initial
        # weights; otherwise on the meta device, and loading assigns the tensors.
        init_device = "cpu" if checkpoint is None else "meta"

        # Create dit model.
        with torch.device(init_device):
            self.dit = create_object(self.config.dit.model)
        self.dit.set_gradient_checkpointing(self.config.dit.gradient_checkpoint)
        num_params = sum(p.numel() for p in self.dit.parameters())

        selected_backend = None
        if checkpoint:
            # Free memory is measured before the weights reach the device,
            # which they load straight onto: they are ~16 GB, so staging them
            # through host memory costs seconds. The norms and modulation
            # cast their parameters at use, so the DiT keeps mixed storage.
            available_bytes = cuda_free_memory(self.device)
            loaders.load_quantized_into(
                self.dit,
                parse_quantized_checkpoint(
                    loaders.load_state_dict(str(checkpoint), device=str(self.device)),
                    label="SeedVR2",
                ),
                device=self.device,
                dtype=dtype,
                fp8_backend=fp8_backend,
                int8_backend="convert",
                marlin_fallback=True,
                mixed_storage=True,
                available_bytes=available_bytes,
            )
            plan = getattr(self.dit, "_fp8_load_plan", None)
            selected_backend = plan.backend if plan is not None else None
            get_logger(__name__).info(
                "loaded SeedVR2 DiT weights from %s (storage=%s, compute=%s)",
                checkpoint,
                f"{selected_backend} FP8/mixed" if selected_backend else str(dtype),
                dtype,
            )
            self.dit = meta_non_persistent_buffer_init_fn(self.dit)
            loaders.finalize_dit_quantization(self.dit, label="SeedVR2")

        if selected_backend == "native":
            self.dit.to(device=self.device)
        else:
            self.dit.to(device=self.device, dtype=dtype)
        self.dit.eval().requires_grad_(False)
        if self.device.type == "cuda":
            from imago import accel

            accel.tune_backends()

        if acceleration_mode == "turbo" and self.device.type == "cuda":
            from imago.quantization.int8 import enable_int8_attention, quantize_turbo
            from imago.seedvr2.dit.attention import FlashAttentionVarlen

            if selected_backend not in ("native", "marlin") and hasattr(self.dit, "blocks"):
                quantize_turbo(self.dit, self.dit.blocks, self.device, dtype, label="SeedVR2")
            enable_int8_attention(
                (module for module in self.dit.modules() if isinstance(module, FlashAttentionVarlen)),
                self.device, dtype, label="SeedVR2",
            )

        # Print model size.
        get_logger(__name__).info("SeedVR2 DiT parameters: %s", f"{num_params:,}")

    @log_on_entry
    @log_runtime
    def configure_vae_model(self):
        # Create vae model on CPU and assign checkpoint tensors directly to avoid
        # transiently duplicating VAE weights on CUDA.
        dtype = getattr(torch, self.config.vae.dtype)
        self.vae = create_object(self.config.vae.model)
        self.vae.requires_grad_(False).eval()

        # Load vae checkpoint.
        state = load_checkpoint_state(self.config.vae.checkpoint, dtype, device=str(self.device))
        expected_keys = set(self.vae.state_dict())
        checkpoint_keys = set(state)
        missing = sorted(expected_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - expected_keys)
        if missing or unexpected:
            raise RuntimeError(
                "SeedVR2 VAE checkpoint mismatch: "
                f"missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        loading_info = self.vae.load_state_dict(state, strict=True, assign=True)
        self.vae.to(device=self.device, dtype=dtype)
        self.vae.requires_grad_(False).eval()
        if self.device.type == "cuda":
            from imago import accel

            accel.tune_backends()
        get_logger(__name__).info(
            "loaded SeedVR2 VAE weights from %s (%s)",
            self.config.vae.checkpoint,
            loading_info,
        )

        # Set causal slicing.
        if hasattr(self.vae, "set_causal_slicing") and hasattr(self.config.vae, "slicing"):
            self.vae.set_causal_slicing(**self.config.vae.slicing)

    # ------------------------------ Diffusion ------------------------------ #

    def configure_diffusion(self):
        self.schedule = create_schedule_from_config(
            config=self.config.diffusion.schedule,
            device=self.device,
        )
        self.sampling_timesteps = create_sampling_timesteps_from_config(
            config=self.config.diffusion.timesteps.sampling,
            schedule=self.schedule,
            device=self.device,
        )
        self.sampler = create_sampler_from_config(
            config=self.config.diffusion.sampler,
            schedule=self.schedule,
            timesteps=self.sampling_timesteps,
        )

    # -------------------------------- Helper ------------------------------- #

    @torch.no_grad()
    def vae_encode(
        self, samples: List[Tensor], generator: Optional[torch.Generator] = None,
    ) -> List[Tensor]:
        latents = []
        if len(samples) > 0:
            device = self.device
            dtype = getattr(torch, self.config.vae.dtype)
            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            batches = [sample.unsqueeze(0) for sample in samples]

            tiling = self._tiling_kwargs()

            # Vae process by each group.
            for sample in batches:
                sample = sample.to(device)
                if hasattr(self.vae, "preprocess"):
                    sample = self.vae.preprocess(sample)
                # Preserve float32 encoder inputs for the highest-accuracy VAE path.
                vae_dtype = next(self.vae.parameters()).dtype
                with torch.autocast(device.type, vae_dtype,
                                    enabled=vae_dtype != sample.dtype):
                    latent = self._run_tiled(
                        lambda **kwargs: self.vae.encode(sample, generator=generator, **kwargs),
                        tiling,
                    ).latent
                latent = latent.unsqueeze(2) if latent.ndim == 4 else latent
                latent = latent.movedim(1, -1)
                latent = (latent - shift) * scale
                latents.append(latent)

            latents = [latent.squeeze(0) for latent in latents]

        return latents

    @torch.no_grad()
    def vae_decode(self, latents: List[Tensor]) -> List[Tensor]:
        samples = []
        if len(latents) > 0:
            device = self.device
            dtype = getattr(torch, self.config.vae.dtype)
            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            latents = [latent.unsqueeze(0) for latent in latents]

            tiling = self._tiling_kwargs()

            # Vae process by each group.
            for latent in latents:
                latent = latent.to(device, dtype)
                latent = latent / scale + shift
                latent = latent.movedim(-1, 1)
                latent = latent.squeeze(2)
                sample = self._run_tiled(
                    lambda **kwargs: self.vae.decode(latent, **kwargs), tiling,
                ).sample
                if hasattr(self.vae, "postprocess"):
                    sample = self.vae.postprocess(sample)
                samples.append(sample)

            samples = [sample.squeeze(0) for sample in samples]

        return samples

    def timestep_transform(self, timesteps: Tensor, latents_shapes: Tensor):
        # Skip if not needed.
        if not self.config.diffusion.timesteps.get("transform", False):
            return timesteps

        # Compute resolution.
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        heights = latents_shapes[:, 1] * vs
        widths = latents_shapes[:, 2] * vs

        # Compute shift factor.
        def get_lin_function(x1, y1, x2, y2):
            m = (y2 - y1) / (x2 - x1)
            b = y1 - m * x1
            return lambda x: m * x + b

        # Imago renders single frames, so only the image shift applies.
        img_shift_fn = get_lin_function(x1=256 * 256, y1=1.0, x2=1024 * 1024, y2=3.2)
        shift = img_shift_fn(heights * widths)

        # Shift timesteps.
        timesteps = timesteps / self.schedule.T
        timesteps = shift * timesteps / (1 + (shift - 1) * timesteps)
        timesteps = timesteps * self.schedule.T
        return timesteps

    @torch.no_grad()
    def inference_latents(
        self,
        noises: List[Tensor],
        conditions: List[Tensor],
        texts_pos: List[Tensor],
        texts_neg: Optional[List[Tensor]] = None,
        dit_offload: bool = False,
    ) -> List[Tensor]:
        assert len(noises) == len(conditions) == len(texts_pos)
        batch_size = len(noises)
        if texts_neg is not None and len(texts_neg) not in (0, batch_size):
            raise ValueError("negative text batch must match the latent batch")

        # Return if empty.
        if batch_size == 0:
            return []

        cfg_scale = self.config.diffusion.cfg.scale
        uses_negative = (
            cfg_scale != 1.0
            and 1 / len(self.sampler.timesteps)
            <= self.config.diffusion.cfg.get("partial", 1)
        )
        if uses_negative and not texts_neg:
            raise ValueError("negative text embeddings are required when CFG is active")

        # Text embeddings.
        text_pos_embeds, text_pos_shapes = na.flatten(texts_pos)
        if uses_negative:
            text_neg_embeds, text_neg_shapes = na.flatten(texts_neg)

        # Flatten.
        latents, latents_shapes = na.flatten(noises)
        latents_cond, _ = na.flatten(conditions)

        ensure_model_device(self.dit, self.device)

        # Sampling.
        try:
            latents = self.sampler.sample(
                x=latents,
                f=lambda args: classifier_free_guidance_dispatcher(
                    pos=lambda: self.dit(
                        vid=torch.cat([args.x_t, latents_cond], dim=-1),
                        txt=text_pos_embeds,
                        vid_shape=latents_shapes,
                        txt_shape=text_pos_shapes,
                        timestep=args.t.repeat(batch_size),
                    ).vid_sample,
                    neg=lambda: self.dit(
                        vid=torch.cat([args.x_t, latents_cond], dim=-1),
                        txt=text_neg_embeds,
                        vid_shape=latents_shapes,
                        txt_shape=text_neg_shapes,
                        timestep=args.t.repeat(batch_size),
                    ).vid_sample,
                    scale=(
                        cfg_scale
                        if (args.i + 1) / len(self.sampler.timesteps)
                        <= self.config.diffusion.cfg.get("partial", 1)
                        else 1.0
                    ),
                    rescale=self.config.diffusion.cfg.rescale,
                ),
            )
        finally:
            if dit_offload:
                ensure_model_device(self.dit, "cpu")

        # Unflatten.
        latents = na.unflatten(latents, latents_shapes)

        return latents

    @torch.no_grad()
    def inference(
        self,
        noises: List[Tensor],
        conditions: List[Tensor],
        texts_pos: List[Tensor],
        texts_neg: Optional[List[Tensor]] = None,
        dit_offload: bool = False,
    ) -> List[Tensor]:
        latents = self.inference_latents(
            noises, conditions, texts_pos, texts_neg, dit_offload=dit_offload,
        )
        ensure_model_device(self.vae, self.device)
        return self.vae_decode(latents)
