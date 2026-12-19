"""Native MOSS SFT and DMD backends using the shared model library."""

from __future__ import annotations

import gc
import logging
import math
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ... import accel, performance
from ...bundles import resolve_bundle
from ...loaders import normalize_model_root
from ...memory_admission import GIB, weights_reservation
from ...moss_profiles import moss_profile
from ...residency import RESIDENCY, ComponentKey, MemoryReservation, tensor_bytes
from ..base import RenderRequest, StageTimer
from ..configuration import RuntimeEnvironment, model_dtype
from ..descriptors import MOSS_IMAGE_DESCRIPTOR, MOSS_IMAGE_DMD_DESCRIPTOR

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ...planning import DenoisePassPlan, ExecutionPlan
    from ...workflow import WorkflowConfig


@dataclass(frozen=True)
class MossModels:
    dit: Path
    text_encoder: Path
    tokenizer: Path
    vae: Path
    adapters: tuple[tuple[Path, float, bool], ...]
    device: str
    dtype: torch.dtype
    dmd: bool
    asset_identity: tuple[tuple[str, int, int, int, int], ...] = ()
    int8_backend: str = "auto"
    fp8_backend: str = "auto"
    acceleration_mode: str = "standard"


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> MossModels:
    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    files = dict.fromkeys((
        *(path for component in bundle.components for path in component.paths(environment.model_root)),
        *(root / "loras" / adapter.model for adapter in foundation.static_adapters),
    ))
    return MossModels(
        dit=root / bundle.component("dit").asset,
        text_encoder=root / "text_encoders" / foundation.text_encoder,
        tokenizer=root / bundle.component("tokenizer").asset,
        vae=root / "vae" / foundation.vae,
        adapters=tuple(
            (
                root / "loras" / adapter.model, adapter.strength,
                any(c.asset == f"loras/{adapter.model}" and c.role == "adapter" for c in bundle.components),
            )
            for adapter in foundation.static_adapters
        ),
        device=environment.device, dtype=model_dtype(plan),
        dmd=foundation.backend_id == "moss_image_dmd",
        int8_backend=foundation.int8_backend,
        fp8_backend=foundation.fp8_backend,
        acceleration_mode=foundation.acceleration_mode,
        asset_identity=tuple(
            (str(path), stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
            for path in files if path.is_file()
            for stat in (path.stat(),)
        ),
    )


def apply_adapter(model: nn.Module, weights: dict[str, Tensor], strength: float = 1, *, complete: bool = False) -> int:
    """Preserve small FP32 LoRA updates without merging into BF16 weights."""
    from ...quantization import LowRankAdapter

    targets = {
        f"diffusion_model.{name}.": module
        for name, module in model.named_modules()
        if name.startswith("layers.") and isinstance(module, nn.Linear)
        and name.rsplit(".", 1)[-1] in {"q", "k", "v", "o", "ffn_up_gate", "ffn_down"}
    }
    suffixes = ("lora_down.weight", "lora_up.weight")
    prefixes = {key.removesuffix("lora_down.weight") for key in weights if key.endswith("lora_down.weight")}
    required = {prefix + suffix for prefix in prefixes for suffix in suffixes}
    allowed = required | {prefix + "alpha" for prefix in prefixes}
    if (
        not prefixes or not prefixes <= targets.keys()
        or complete and prefixes != targets.keys()
        or not required <= weights.keys() or not weights.keys() <= allowed
        or not math.isfinite(strength)
    ):
        raise ValueError("MOSS adapter must contain matching native projection LoRA pairs")
    prepared = []
    for prefix in sorted(prefixes):
        module = targets[prefix]
        down, up = (weights[prefix + suffix] for suffix in suffixes)
        alpha = weights.get(prefix + "alpha")
        if (
            down.ndim != 2 or up.ndim != 2
            or down.shape[0] < 1 or up.shape[1] != down.shape[0]
            or (up.shape[0], down.shape[1]) != tuple(module.weight.shape)
            or not down.is_floating_point() or not up.is_floating_point()
            or alpha is not None and (alpha.numel() != 1 or not math.isfinite(float(alpha.item())))
        ):
            raise ValueError(f"Invalid MOSS adapter tensors for {prefix}")
        scale = strength * (float(alpha.item()) / down.shape[0] if alpha is not None else 1)
        prepared.append((module, down, up, scale))

    def forward(module, inputs, output):
        result = output.float()
        for adapter in module._moss_adapters:
            result = result + adapter(inputs[0].float())
        return result.to(output.dtype)

    for module, down, up, scale in prepared:
        if not hasattr(module, "_moss_adapters"):
            module.add_module("_moss_adapters", nn.ModuleList())
            module.register_forward_hook(forward)
        module._moss_adapters.append(LowRankAdapter(down, up, scale, torch.float32, module.weight.device))
    return len(prepared)


class MossRuntime:
    def __init__(self, models: MossModels):
        self.models = models
        self._dit = self._text_encoder = self._tokenizer = self._vae = None

    @property
    def dit(self):
        if self._dit is None:
            from ...models.moss_image import MOSSImageTransformer
            from ...lora import load_lora_file

            with performance.PERFORMANCE.measure("model_load", "moss_image:dit", model=self.models.dit.name):
                if self.models.dit.is_file():
                    from .checkpoint import load_checkpoint

                    model = load_checkpoint(
                        self.models.dit, dtype=self.models.dtype, device=self.models.device,
                        int8_backend=self.models.int8_backend,
                        fp8_backend=self.models.fp8_backend,
                    )
                else:
                    model = MOSSImageTransformer.from_pretrained(
                        self.models.dit, torch_dtype=self.models.dtype, local_files_only=True,
                    ).eval().requires_grad_(False).to(self.models.device)
            for path, strength, managed in self.models.adapters:
                with performance.PERFORMANCE.measure("model_load", "moss_image:adapter", model=path.name):
                    count = apply_adapter(model, load_lora_file(str(path)), strength, complete=managed)
                logger.info("MOSS: attached %d unmerged FP32 projections from %s", count, path)
            if (
                self.models.acceleration_mode == "turbo"
                and not (
                    getattr(model, "_uses_int8", False)
                    or getattr(model, "_uses_native_fp8", False)
                    or getattr(model, "_uses_marlin", False)
                )
                and hasattr(model, "layers")
            ):
                from ...int8 import device_supports_int8, quantize_blocks_to_int8_convrot

                if device_supports_int8(self.models.device, self.models.dtype):
                    converted = quantize_blocks_to_int8_convrot(model.layers)
                    if converted > 0:
                        model._uses_int8 = True
                        torch.cuda.empty_cache()
                        logger.info(
                            "MOSS: quantized %d transformer linears to ConvRot INT8 (turbo)",
                            converted,
                        )
            accel.tune_backends()
            if hasattr(model, "optimize_for_inference"):
                model.optimize_for_inference(
                    int8_turbo=self.models.acceleration_mode == "turbo",
                )
            if torch.device(self.models.device).type == "cuda" and hasattr(model, "layers"):
                accel.compile_repeated_blocks(model.layers)
            self._dit = model
        return self._dit

    @torch.inference_mode()
    def encode(self, prompt: str) -> Tensor:
        if self._text_encoder is None:
            from transformers import AutoModel, AutoTokenizer

            with performance.PERFORMANCE.measure("model_load", "moss_image:text_encoder", model=self.models.text_encoder.name):
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.models.tokenizer, local_files_only=True, trust_remote_code=False,
                )
                self._text_encoder = AutoModel.from_pretrained(
                    self.models.text_encoder, dtype=self.models.dtype,
                    local_files_only=True, trust_remote_code=False,
                ).eval().requires_grad_(False).to(self.models.device)
        formatted = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True,
        )
        inputs = self._tokenizer(formatted, return_tensors="pt")
        if inputs.input_ids.shape[1] > 4096:
            raise ValueError("MOSS prompt exceeds 4096 tokens including the chat template")
        return self._text_encoder(
            **inputs.to(self.models.device), use_cache=False, return_dict=True,
        ).last_hidden_state

    @torch.inference_mode()
    def sample(self, positive: Tensor, negative: Tensor | None, **kwargs) -> Tensor:
        return self.decode(self.sample_latent(positive, negative, **kwargs))

    @torch.inference_mode()
    def sample_latent(
        self, positive: Tensor, negative: Tensor | None, *, width: int, height: int,
        steps: int, cfg: float, seed: int, batch_size: int = 1,
        sampler: str = "euler", scheduler: str = "moss",
        uncond_skip_layers: tuple[int, ...] = (22,),
        uncond_skip_start_percent: float = 0.0,
        uncond_skip_end_percent: float = 1.0,
        passes: tuple[DenoisePassPlan, ...] = (),
    ) -> Tensor:
        from ...models.moss_image import moss_sigmas
        from .sampling import MossFlowSampling

        if self.models.dmd and (steps != 8 or cfg != 1 or negative is not None):
            raise ValueError("MOSS DMD requires 8 steps, CFG 1, and no negative conditioning")
        if cfg != 1 and negative is None:
            raise ValueError("MOSS CFG requires negative conditioning")
        positive = positive.expand(batch_size, -1, -1)
        if negative is not None:
            negative = negative.expand(batch_size, -1, -1)
        if passes:
            if self.models.dmd:
                raise ValueError("MOSS DMD does not support two-pass sampling")
            noise = self._sample_passes(positive, negative, cfg, seed, batch_size, passes)
        else:
            model_sampling = MossFlowSampling()
            sigma_start = model_sampling.percent_to_sigma(uncond_skip_start_percent)
            sigma_end = model_sampling.percent_to_sigma(uncond_skip_end_percent)

            def skip_layers_for(sigma: Tensor) -> tuple[int, ...]:
                if not uncond_skip_layers:
                    return ()
                if uncond_skip_start_percent <= 0 and uncond_skip_end_percent >= 1:
                    return uncond_skip_layers
                value = float(sigma.reshape(-1)[0].detach().cpu())
                return uncond_skip_layers if sigma_end <= value <= sigma_start else ()

            prepared_cache: dict[str, tuple[Tensor, Tensor] | None] = {}

            def velocity(latent: Tensor, sigma: Tensor) -> Tensor:
                dit = self.dit
                if "pos" not in prepared_cache:
                    prepare = getattr(dit, "prepare_conditioning", None)
                    prepared_cache["pos"] = (
                        prepare(positive, height // 16, width // 16)
                        if callable(prepare) else None
                    )
                    prepared_cache["neg"] = (
                        prepare(negative, height // 16, width // 16)
                        if callable(prepare) and cfg != 1 and negative is not None else None
                    )
                pos_prepared = prepared_cache["pos"]
                if pos_prepared is not None:
                    prediction = dit(
                        latent, sigma * 1000, positive, prepared=pos_prepared,
                    ).float()
                else:
                    prediction = dit(latent, sigma * 1000, positive).float()
                if cfg != 1:
                    neg_prepared = prepared_cache["neg"]
                    if neg_prepared is not None:
                        uncond = dit(
                            latent, sigma * 1000, negative,
                            skip_layers=skip_layers_for(sigma),
                            prepared=neg_prepared,
                        ).float()
                    else:
                        uncond = dit(
                            latent, sigma * 1000, negative,
                            skip_layers=skip_layers_for(sigma),
                        ).float()
                    prediction = uncond + cfg * (prediction - uncond)
                return prediction

            noise = torch.randn(
                (batch_size, 128, height // 16, width // 16),
                generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32,
            ).to(self.models.device)
            if scheduler == "moss":
                sigmas = moss_sigmas(steps)
            elif scheduler in {"beta", "simple"}:
                from ... import sampling

                sigmas = sampling.calculate_sigmas(MossFlowSampling(), scheduler, steps)
            else:
                raise ValueError(f"unsupported MOSS single-pass scheduler {scheduler!r}")
            sigmas = sigmas.to(self.models.device)
            if sampler == "euler":
                for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
                    noise = noise + (next_sigma - sigma) * velocity(noise, sigma)
            else:
                from ... import sampling

                noise = sampling.sample(
                    velocity, noise, torch.zeros_like(noise), sigmas, sampler,
                    model_sampling, seed=seed,
                )
        return noise

    @torch.inference_mode()
    def decode(self, noise: Tensor) -> Tensor:
        if self._vae is None:
            from diffusers import AutoencoderKLFlux2

            with performance.PERFORMANCE.measure("model_load", "moss_image:vae", model=self.models.vae.name):
                vae = AutoencoderKLFlux2.from_pretrained(
                    self.models.vae, torch_dtype=torch.float32, local_files_only=True,
                ).eval().requires_grad_(False).to(self.models.device)
                vae.enable_tiling()
                if torch.device(self.models.device).type == "cuda":
                    accel.tune_backends()
                    vae = accel.channels_last(vae)
                    if hasattr(vae, "decoder"):
                        vae.decoder = accel.compile_module(vae.decoder)
                self._vae = vae
        bn, eps = self._vae.bn, self._vae.config.batch_norm_eps
        z = noise * (bn.running_var + eps).sqrt().view(1, -1, 1, 1) + bn.running_mean.view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        if z.is_cuda:
            z = z.contiguous(memory_format=torch.channels_last)
        image = self._vae.decode(z, return_dict=False)[0]
        return ((image.float().clamp(-1, 1) + 1) / 2).movedim(1, -1).cpu()

    @torch.inference_mode()
    def _sample_passes(
        self, positive: Tensor, negative: Tensor | None, cfg: float,
        seed: int, batch_size: int, passes: tuple[DenoisePassPlan, ...],
    ) -> Tensor:
        from torch.nn import functional as F

        from ... import sampling
        from .sampling import MossFlowSampling

        model_sampling = MossFlowSampling()
        latent = None

        for item in passes:
            size = (item.height // 16, item.width // 16)
            prepared_cache: dict[str, tuple[Tensor, Tensor] | None] = {}

            def velocity(x, sigma, _size=size, _cache=prepared_cache):
                dit = self.dit
                if "pos" not in _cache:
                    prepare = getattr(dit, "prepare_conditioning", None)
                    _cache["pos"] = (
                        prepare(positive, _size[0], _size[1])
                        if callable(prepare) else None
                    )
                    _cache["neg"] = (
                        prepare(negative, _size[0], _size[1])
                        if callable(prepare) and cfg != 1 and negative is not None else None
                    )
                pos_prepared = _cache["pos"]
                if pos_prepared is not None:
                    prediction = dit(x, sigma * 1000, positive, prepared=pos_prepared).float()
                else:
                    prediction = dit(x, sigma * 1000, positive).float()
                if cfg != 1:
                    neg_prepared = _cache["neg"]
                    if neg_prepared is not None:
                        uncond = dit(x, sigma * 1000, negative, prepared=neg_prepared).float()
                    else:
                        uncond = dit(x, sigma * 1000, negative).float()
                    prediction = uncond + cfg * (prediction - uncond)
                return prediction
            if latent is None:
                latent = torch.zeros(batch_size, 128, *size, device=self.models.device)
            else:
                latent = F.interpolate(latent, size=size, mode="bicubic", align_corners=False)
            pass_seed = (seed + item.seed_offset) % (1 << 64)
            noise = torch.randn(
                latent.shape, generator=torch.Generator("cpu").manual_seed(pass_seed),
                dtype=torch.float32,
            ).to(self.models.device)
            sigmas = sampling.slice_sigmas(
                sampling.calculate_sigmas(model_sampling, item.scheduler, item.steps),
                item.start_step, item.end_step, item.force_full_denoise,
            )
            logger.info(
                "MOSS two-pass %s: %d steps @ %dx%d, %s/%s, seed=%d",
                item.pass_id, len(sigmas) - 1, item.width, item.height,
                item.sampler, item.scheduler, pass_seed,
            )
            latent = sampling.sample(
                velocity, noise, latent, sigmas, item.sampler, model_sampling,
                seed=pass_seed,
            )
        if latent is None:
            raise ValueError("MOSS two-pass sampling requires planned denoising passes")
        return latent

    def component_bytes(self, role: str) -> int:
        return tensor_bytes(getattr(self, f"_{role}"))

    def release(self) -> None:
        self._dit = self._text_encoder = self._tokenizer = self._vae = None

    def release_component(self, role: str) -> None:
        if role not in {"dit", "text_encoder", "vae"}:
            raise ValueError(f"unknown MOSS model component: {role}")
        setattr(self, f"_{role}", None)
        if role == "text_encoder":
            self._tokenizer = None


@dataclass
class MossRenderSession:
    runtime: Any
    conditioning: Tensor
    negative_conditioning: Tensor | None
    rendered_prompt: str
    width: int
    height: int
    steps: int
    cfg: float
    batch_size: int = 1
    sampler: str = "euler"
    scheduler: str = "moss"
    uncond_skip_layers: tuple[int, ...] = (22,)
    uncond_skip_start_percent: float = 0.0
    uncond_skip_end_percent: float = 1.0
    passes: tuple[DenoisePassPlan, ...] = ()
    split_stages: bool = True

    def sample(self, seed: int) -> Tensor:
        if self.split_stages:
            return self.decode(self.sample_latent(seed))
        return self.runtime.sample(self.conditioning, self.negative_conditioning, width=self.width,
            height=self.height, steps=self.steps, cfg=self.cfg, seed=seed, batch_size=self.batch_size,
            sampler=self.sampler, scheduler=self.scheduler, uncond_skip_layers=self.uncond_skip_layers,
            uncond_skip_start_percent=self.uncond_skip_start_percent, uncond_skip_end_percent=self.uncond_skip_end_percent,
            passes=self.passes)

    def decode(self, latent: Tensor) -> Tensor:
        return self.runtime.decode(latent)

    def sample_latent(self, seed: int) -> Tensor:
        return self.runtime.sample_latent(
            self.conditioning, self.negative_conditioning, width=self.width,
            height=self.height, steps=self.steps, cfg=self.cfg, seed=seed,
            batch_size=self.batch_size,
            sampler=self.sampler,
            scheduler=self.scheduler,
            uncond_skip_layers=self.uncond_skip_layers,
            uncond_skip_start_percent=self.uncond_skip_start_percent,
            uncond_skip_end_percent=self.uncond_skip_end_percent,
            passes=self.passes,
        )


class MossBackend:
    descriptor = MOSS_IMAGE_DESCRIPTOR

    def __init__(self, residency=RESIDENCY, runtime_factory=MossRuntime):
        self.residency, self.runtime_factory = residency, runtime_factory
        self._runtime = self._models = None
        self._lock = threading.RLock()

    @staticmethod
    def validate_assets(model_root, bundle):
        from .assets import validate_assets

        validate_assets(model_root, bundle)

    def generation_metadata(self, cfg, plan=None):
        model = plan.render.foundation.model if plan is not None else cfg.dit_model_name
        bundle = resolve_bundle(cfg, model, self.descriptor.backend_id)
        profile = moss_profile(model, cfg.moss_workflow)
        skip_layers = (
            ()
            if self.descriptor.variant == "dmd" or cfg.moss_workflow == "two-pass"
            else profile.uncond_skip_layers
        )
        protocol = {
            "revision": bundle.requirements["revision"],
            "shift": 5.0,
            "uncond_skip_layers": list(skip_layers),
            "uncond_skip_percent_range": (
                [profile.uncond_skip_start_percent, profile.uncond_skip_end_percent]
                if skip_layers else []
            ),
            "max_sequence_length": 4096,
            "noise_dtype": "float32",
            "vae_dtype": "float32",
            "workflow": cfg.moss_workflow,
            "sampling_profile": (
                "dmd"
                if self.descriptor.variant == "dmd"
                else "two-pass"
                if cfg.moss_workflow == "two-pass"
                else profile.profile_id
            ),
        }
        if cfg.moss_workflow == "two-pass":
            from ...planning import resolve_execution_plan

            denoise = (plan or resolve_execution_plan(cfg)).render.denoise
            protocol["passes"] = [item.as_json() for item in denoise.passes]
            protocol["latent_upscale"] = {"method": "bicubic", "scale": 2}
        if self.descriptor.variant == "dmd":
            protocol["distillation"] = {
                "repo": "lodestones/MOSS-Image-SFT-8-steps-dmd",
                "revision": bundle.requirements["adapter_revision"],
                "file": "lora.safetensors",
                "asset": bundle.component("adapter").asset,
                "strength": 1.0,
                "dtype": "float32",
                "merged": False,
            }
        return {
            "models": {
                "diffusion": bundle.model,
                "text_encoder": bundle.component("text_encoder").name,
                "vae": bundle.component("vae").name,
                "decode_vae": bundle.component("vae").name,
            },
            "base": {"moss_image": protocol},
        }

    def asset_files(self, environment: RuntimeEnvironment, request: WorkflowConfig, plan: ExecutionPlan) -> tuple[Path, ...]:
        foundation = plan.render.foundation
        bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
        return tuple(dict.fromkeys((
            *(path for c in bundle.components for path in c.paths(environment.model_root)),
            *(
                Path(normalize_model_root(environment.model_root)) / "loras" / a.model
                for a in plan.render.foundation.static_adapters
            ),
        )))

    def image_working_bytes(self, request: WorkflowConfig, plan: ExecutionPlan) -> int:
        width, height = request.resolve_size()
        return width * height * request.batch_size * (1280 if plan.render.denoise.passes else 1024)

    def memory_reservation(
        self, environment: RuntimeEnvironment, request: WorkflowConfig, plan: ExecutionPlan,
    ) -> MemoryReservation | None:
        models = model_config(environment, plan)
        assets = self.asset_files(environment, request, plan)
        adapter_paths = {path for path, _strength, _managed in models.adapters}
        fp32_files = {path for path in assets if path.parent == models.vae or path in adapter_paths}
        regular = weights_reservation(
            self.descriptor.backend_id, environment,
            tuple(("model", path) for path in assets if path not in fp32_files),
            element_bytes=torch.empty((), dtype=models.dtype).element_size(),
            activation_bytes=2 * GIB + self.image_working_bytes(request, plan) * 4,
            signature=(models, request.resolve_size(), request.batch_size, plan.render.denoise),
            keep_foreign=True,
        )
        if regular is None:
            return None
        fp32 = weights_reservation(
            self.descriptor.backend_id, environment,
            tuple(("fp32", path) for path in assets if path in fp32_files),
            element_bytes=4, activation_bytes=0, signature=(models.vae, models.adapters),
        )
        assert fp32 is not None
        return replace(
            regular, workload=f"{regular.workload}:{fp32.workload}",
            weights_bytes=regular.weights_bytes + fp32.weights_bytes,
            assets=tuple((role, getattr(models, role).name) for role in ("dit", "text_encoder", "vae")),
        )

    def runtime(self, environment, plan):
        models = model_config(environment, plan)
        with self._lock:
            if self._runtime is None or self._models != models:
                self.release()
                self._runtime = self.runtime_factory(models)
                self._models = models
            runtime = self._runtime
            for role in ("dit", "text_encoder", "vae"):
                path = getattr(models, role)

                def release(role=role):
                    with self._lock:
                        if self._runtime is runtime:
                            runtime.release_component(role)
                            self.residency.forget_owner(self.descriptor.backend_id, (role,))

                self.residency.register(
                    ComponentKey(
                        self.descriptor.backend_id, role, path.name,
                        "float32" if role == "vae" else str(models.dtype).removeprefix("torch."),
                    ),
                    release,
                    lambda role=role: runtime.component_bytes(role) if self._runtime is runtime else 0,
                )
            return runtime

    def conditioning_runtime(self, environment):
        raise NotImplementedError("MOSS conditioning requires a render plan")

    def isolated_runtime(self, environment, plan):
        return self.runtime_factory(model_config(environment, plan))

    def prepare_render(self, runtime, request: RenderRequest, *, stage: StageTimer, say) -> MossRenderSession:
        denoise = request.plan.render.denoise
        profile = moss_profile(
            request.plan.render.foundation.model,
            request.inputs.workflow,
        )
        say(f"[1/8] encoding prompt with Qwen3.5 ({self.descriptor.display_name})")
        # Accelerate's meta-initialization hooks are process-global: never prefetch DiT here.
        with stage("text_encode"):
            positive = runtime.encode(request.prompt)
            negative = runtime.encode(request.inputs.negative_prompt) if denoise.cfg != 1 else None
        return MossRenderSession(
            runtime=runtime,
            conditioning=positive,
            negative_conditioning=negative,
            rendered_prompt=request.prompt,
            width=request.width,
            height=request.height,
            steps=denoise.steps,
            cfg=denoise.cfg,
            batch_size=request.inputs.batch_size,
            sampler=denoise.sampler,
            scheduler=denoise.scheduler,
            uncond_skip_layers=profile.uncond_skip_layers,
            uncond_skip_start_percent=profile.uncond_skip_start_percent,
            uncond_skip_end_percent=profile.uncond_skip_end_percent,
            passes=denoise.passes,
            split_stages=getattr(type(runtime), "sample", None) is MossRuntime.sample,
        )

    def refiner(self, session):
        raise NotImplementedError("MOSS has no latent refiner")

    def release(self):
        with self._lock:
            if self._runtime is not None:
                self._runtime.release()
            self._runtime = self._models = None
            self.residency.forget_owner(self.descriptor.backend_id)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MossDmdBackend(MossBackend):
    descriptor = MOSS_IMAGE_DMD_DESCRIPTOR
