"""Krea 2 diffusion pipeline: LoRAs, text conditioning, sampling, and VAE."""

from __future__ import annotations

import gc
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from numbers import Real

import torch
from torch import Tensor

from . import accel, edit, loaders, performance, sampling, style_reference
from .models import vae as vae_module
from .models.dit import SingleStreamDiT
from .models.vae import WanVAE
from .prompting import EXPANSION_SYSTEM_PROMPT
from .residency import HOST_TIER

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Krea2Models:
    model_root: str = loaders.DEFAULT_MODEL_ROOT
    dit_model_name: str = "krea2/krea2-moody-mix__v7.0-bf16.safetensors"
    text_encoder_model_name: str = "qwen3-vl-4b__bf16.safetensors"
    vae_name: str = "qwen-image-16ch__bf16.safetensors"
    decode_vae_name: str = "qwen-image-16ch__bf16.safetensors"
    loras: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    runtime_loras: tuple[tuple[str, str, float], ...] = field(
        default_factory=tuple
    )
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    fp8_backend: str = "auto"
    int8_backend: str = "auto"
    compile_blocks: bool = True
    optimize_dit: bool = True
    acceleration_mode: str = "standard"

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_root", loaders.normalize_model_root(self.model_root))
        object.__setattr__(self, "loras", tuple(
            (name, strength) for name, strength in self.loras
        ))
        object.__setattr__(self, "runtime_loras", tuple(
            (adapter, name, strength)
            for adapter, name, strength in self.runtime_loras
        ))

    @property
    def text_encoder_key(self) -> tuple:
        return (
            self.model_root, self.text_encoder_model_name, self.device,
            self.dtype, self.fp8_backend, self.int8_backend,
        )

    @property
    def vae_key(self) -> tuple:
        return (self.model_root, self.vae_name, self.device, self.dtype)

    @property
    def decode_vae_key(self) -> tuple:
        return (
            self.model_root,
            self.decode_vae_name,
            self.device,
            self.dtype,
        )

    @property
    def dit_key(self) -> tuple:
        return (
            self.model_root, self.dit_model_name, self.loras, self.device,
            self.runtime_loras,
            self.dtype, self.fp8_backend, self.int8_backend,
            self.compile_blocks, self.optimize_dit, self.acceleration_mode,
        )


#: Untiled WanVAE decode working set per output pixel (measured 1,261 B/px on
#: an H100: 4.9 GiB at 2048x2048), with headroom.
_DECODE_BYTES_PER_PIXEL = 1536


@dataclass(frozen=True)
class RuntimeAdapterWindow:
    """Half-open active step range for one runtime-gated adapter."""

    adapter_id: str
    start_step: int
    end_step: int


def _host_key(kind: str, key: tuple) -> tuple:
    return ("krea2", kind, key)


def _park(kind: str, key: tuple, model: object) -> None:
    if isinstance(model, torch.nn.Module):
        HOST_TIER.park(_host_key(kind, key), model, (model,))


class SharedModels:
    """Keep at most one Qwen and one VAE, independently of DiT/LoRA identity.

    Models leaving the GPU are parked in host memory when they fit.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: dict[str, tuple[tuple, object]] = {}

    def get(self, kind: str, key: tuple, load):
        with self._lock:
            entry = self._models.get(kind)
            if entry is not None and entry[0] == key:
                return entry[1]
            self._models.pop(kind, None)
            replacing = entry is not None
            if replacing:
                _park(kind, *entry)
            del entry
            if replacing:
                gc.collect()
            model = load()
            self._models[kind] = (key, model)
            return model

    def discard(self, kind: str, key: tuple) -> bool:
        with self._lock:
            entry = self._models.get(kind)
            if entry is not None and entry[0] == key:
                del self._models[kind]
                _park(kind, *entry)
                return True
            return False

    def discard_kind(self, kind: str) -> bool:
        with self._lock:
            entry = self._models.pop(kind, None)
            if entry is None:
                return False
            _park(kind, *entry)
            del entry
            gc.collect()
            return True

    def clear(self) -> None:
        with self._lock:
            self._models.clear()


class Krea2Pipeline:
    """Own the lazily loaded models and expose generation operations."""

    def __init__(
        self,
        config: Krea2Models | None = None,
        *,
        shared_models: SharedModels | None = None,
    ):
        self.config = config or Krea2Models()
        self.device = self.config.device
        self.dtype = self.config.dtype
        self.model_sampling = sampling.FlowModelSampling(shift=1.15)
        self._dit: SingleStreamDiT | None = None
        self._runtime_adapter_gates: dict[str, Tensor] = {}
        self._dit_lock = threading.Lock()
        self._vae: WanVAE | None = None
        self._decode_vae: WanVAE | None = None
        self._text_encoder = None
        self._shared_models = shared_models
        self._sampler_cache_lock = threading.Lock()
        self._prepared_contexts: OrderedDict[tuple, tuple[Tensor, Tensor]] = (
            OrderedDict()
        )
        self._prompt_cache: OrderedDict[str, tuple[int | None, Tensor]] = OrderedDict()
        self._frequency_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._schedule_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._weighted_prompt_cache: OrderedDict[str, Tensor] = OrderedDict()
        self._grounded_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._edit_source_cache: OrderedDict[tuple, tuple[Tensor, ...]] = OrderedDict()
        self._projected_source_cache: OrderedDict[
            tuple, edit.PreparedSources
        ] = OrderedDict()

    # --- lazy loaders ----------------------------------------------------------
    @property
    def dit(self) -> SingleStreamDiT:
        if self._dit is not None:
            return self._dit
        with self._dit_lock:
            if self._dit is not None:
                return self._dit
            parked = HOST_TIER.take(_host_key("dit", self.config.dit_key), self.device)
            if parked is not None:
                self._dit, self._runtime_adapter_gates = parked
                return self._dit
            self._runtime_adapter_gates.clear()
            with performance.PERFORMANCE.measure("model_load", "krea2:dit", model=self.config.dit_model_name):
                dit = loaders.load_dit(
                    self.config.dit_model_name,
                    self.device,
                    self.dtype,
                    self.config.model_root,
                    self.config.fp8_backend,
                    self.config.int8_backend,
                )
            for lora_name, strength in self.config.loras:
                from .lora import apply_lora, load_lora_file

                path = loaders.require_model(
                    "loras", lora_name, self.config.model_root, f"LoRA {lora_name!r}"
                )
                with performance.PERFORMANCE.measure("model_load", "krea2:adapter", model=lora_name):
                    apply_lora(
                        dit,
                        load_lora_file(path),
                        strength,
                        lora_name=lora_name,
                    )
            runtime_adapter_gates: dict[str, Tensor] = {}
            for adapter_id, lora_name, strength in self.config.runtime_loras:
                from .lora import apply_lora, load_lora_file

                if adapter_id in runtime_adapter_gates:
                    raise ValueError(
                        f"runtime adapter ID {adapter_id!r} is duplicated"
                    )
                gate = torch.zeros(
                    (),
                    device=self.device,
                    dtype=self.dtype,
                )
                path = loaders.require_model(
                    "loras",
                    lora_name,
                    self.config.model_root,
                    f"runtime LoRA {lora_name!r}",
                )
                with performance.PERFORMANCE.measure("model_load", "krea2:adapter", model=lora_name):
                    apply_lora(
                        dit,
                        load_lora_file(path),
                        strength,
                        lora_name=lora_name,
                        runtime_gate=gate,
                        adapter_id=adapter_id,
                    )
                runtime_adapter_gates[adapter_id] = gate
            loaders.finalize_dit_quantization(dit)
            if self.config.optimize_dit:
                with performance.PERFORMANCE.measure(
                    "model_load", "krea2:optimize", model=self.config.dit_model_name
                ):
                    if hasattr(dit, "optimize_for_inference"):
                        dit.optimize_for_inference(
                            int8_turbo=self.config.acceleration_mode == "turbo",
                        )
            # Compute-dtype and ConvRot INT8 (torch.ops.comfy_kitchen) weights
            # benefit from one reusable compiled graph across repeated blocks.
            # Marlin and Native FP8 currently graph-break inside their GEMMs.
            if self.config.compile_blocks and not (
                getattr(dit, "_uses_marlin", False)
                or getattr(dit, "_uses_native_fp8", False)
            ):
                with performance.PERFORMANCE.measure("model_load", "krea2:compile", model=self.config.dit_model_name):
                    accel.compile_repeated_blocks(dit.blocks)
            self._runtime_adapter_gates = runtime_adapter_gates
            self._dit = dit
            return dit

    @property
    def vae(self) -> WanVAE:
        if self._vae is not None:
            return self._vae
        def load():
            parked = HOST_TIER.take(_host_key("vae", self.config.vae_key), self.device)
            if parked is not None:
                return parked
            with performance.PERFORMANCE.measure("model_load", "krea2:vae", model=self.config.vae_name):
                return loaders.load_vae(
                    self.config.vae_name, self.device, self.dtype, self.config.model_root
                )
        if self._shared_models is not None:
            return self._shared_models.get("vae", self.config.vae_key, load)
        self._vae = load()
        return self._vae

    @property
    def decode_vae(self) -> WanVAE:
        if self.config.decode_vae_name == self.config.vae_name:
            if self._shared_models is not None:
                self._shared_models.discard_kind("decode_vae")
            return self.vae
        if self._decode_vae is not None:
            return self._decode_vae

        def load():
            parked = HOST_TIER.take(_host_key("decode_vae", self.config.decode_vae_key), self.device)
            if parked is not None:
                return parked
            with performance.PERFORMANCE.measure("model_load", "krea2:decode_vae", model=self.config.decode_vae_name):
                return loaders.load_vae(
                    self.config.decode_vae_name,
                    self.device,
                    self.dtype,
                    self.config.model_root,
                )

        if self._shared_models is not None:
            return self._shared_models.get(
                "decode_vae",
                self.config.decode_vae_key,
                load,
            )
        self._decode_vae = load()
        return self._decode_vae

    @property
    def text_encoder(self):
        if self._text_encoder is not None:
            return self._text_encoder
        def load():
            parked = HOST_TIER.take(_host_key("text_encoder", self.config.text_encoder_key), self.device)
            if parked is not None:
                return parked
            with performance.PERFORMANCE.measure("model_load", "krea2:text_encoder", model=self.config.text_encoder_model_name):
                return loaders.load_text_encoder(
                    self.config.text_encoder_model_name,
                    self.device,
                    self.dtype,
                    self.config.model_root,
                    self.config.fp8_backend,
                    self.config.int8_backend,
                )
        if self._shared_models is not None:
            return self._shared_models.get(
                "text_encoder", self.config.text_encoder_key, load
            )
        self._text_encoder = load()
        return self._text_encoder

    def park_dit(self) -> None:
        """Release the DiT, keeping it and its adapter gates in host memory if
        they fit."""
        with self._dit_lock:
            if self._dit is not None:
                HOST_TIER.park(
                    _host_key("dit", self.config.dit_key),
                    (self._dit, self._runtime_adapter_gates), (self._dit,),
                )
        self.release_dit()

    def release_dit(self) -> None:
        """Release the previous DiT before loading a different model/adapter set."""
        with self._dit_lock:
            self._dit = None
            self._runtime_adapter_gates.clear()
            with self._sampler_cache_lock:
                self._prepared_contexts.clear()
                self._frequency_cache.clear()
                self._projected_source_cache.clear()

    def component_bytes(self, role: str) -> int:
        from .residency import tensor_bytes

        direct = getattr(self, f"_{role}", None)
        if direct is not None:
            return tensor_bytes(direct)
        if self._shared_models is not None and role in ("text_encoder", "vae", "decode_vae"):
            key = getattr(self.config, f"{role}_key")
            with self._shared_models._lock:
                entry = self._shared_models._models.get(role)
                if entry is not None and entry[0] == key:
                    return tensor_bytes(entry[1])
        return 0

    def release_component(self, role: str) -> None:
        if role == "dit":
            self.release_dit()
            return
        if role == "text_encoder":
            self.free_text_encoder()
            return
        if role in ("vae", "decode_vae"):
            setattr(self, f"_{role}", None)
            if self._shared_models is not None:
                self._shared_models.discard(role, getattr(self.config, f"{role}_key"))
            if role == "vae":
                with self._sampler_cache_lock:
                    self._edit_source_cache.clear()
                    self._projected_source_cache.clear()
            return
        raise ValueError(f"unknown Krea 2 model component: {role}")

    def release(self) -> None:
        self.release_dit()
        self.free_text_encoder()
        self.release_component("vae")
        self.release_component("decode_vae")
        with self._sampler_cache_lock:
            self._schedule_cache.clear()
            self._prompt_cache.clear()
            self._weighted_prompt_cache.clear()
            self._grounded_cache.clear()
            self._edit_source_cache.clear()
            self._projected_source_cache.clear()
            self._prepared_contexts.clear()
            self._frequency_cache.clear()

    def inherit_conditioning(self, previous: Krea2Pipeline) -> None:
        """Carry model-independent inputs across a serialized DiT replacement."""
        with previous._sampler_cache_lock:
            if self.config.text_encoder_key == previous.config.text_encoder_key:
                self._prompt_cache = previous._prompt_cache.copy()
                self._weighted_prompt_cache = previous._weighted_prompt_cache.copy()
                self._grounded_cache = previous._grounded_cache.copy()
            if self.config.vae_key == previous.config.vae_key:
                self._edit_source_cache = previous._edit_source_cache.copy()

    def inherit_dit(self, previous: Krea2Pipeline) -> None:
        """Transfer, rather than duplicate, an unchanged resident DiT."""
        if self.config.dit_key != previous.config.dit_key:
            raise ValueError("cannot reuse a different DiT or adapter configuration")
        with previous._dit_lock:
            self._dit, previous._dit = previous._dit, None
            self._runtime_adapter_gates = previous._runtime_adapter_gates
            previous._runtime_adapter_gates = {}
        with previous._sampler_cache_lock:
            self._frequency_cache = previous._frequency_cache.copy()
            if self.config.text_encoder_key == previous.config.text_encoder_key:
                self._prepared_contexts = previous._prepared_contexts.copy()
            if self.config.vae_key == previous.config.vae_key:
                self._projected_source_cache = previous._projected_source_cache.copy()

    def free_text_encoder(self) -> None:
        """Drop the Qwen3-VL weights once conditioning has been computed."""
        released = self._text_encoder is not None
        self._text_encoder = None
        if self._shared_models is not None:
            released = self._shared_models.discard(
                "text_encoder", self.config.text_encoder_key
            ) or released
        with self._sampler_cache_lock:
            self._prompt_cache.clear()
            self._weighted_prompt_cache.clear()
            self._grounded_cache.clear()
        if released:
            gc.collect()
            torch.cuda.empty_cache()

    # --- conditioning and latent operations -----------------------------------
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode text; cached conditioning should be treated as read-only."""
        with self._sampler_cache_lock:
            entry = self._prompt_cache.get(prompt)
            if entry is not None:
                version, conditioning = entry
                if version is not None and self._tensor_version(conditioning) == version:
                    self._prompt_cache.move_to_end(prompt)
                    return conditioning
                del self._prompt_cache[prompt]
        conditioning = self.text_encoder.encode(prompt)
        with self._sampler_cache_lock:
            self._remember(
                self._prompt_cache,
                prompt,
                (self._tensor_version(conditioning), conditioning),
                max_entries=8,
                max_bytes=256 * 1024**2,
            )
        return conditioning

    def encode_prompt_weighted(self, prompt: str) -> Tensor:
        """Encode CFG negative text with ``(concept:weight)`` syntax."""
        with self._sampler_cache_lock:
            cached = self._weighted_prompt_cache.get(prompt)
            if cached is not None:
                self._weighted_prompt_cache.move_to_end(prompt)
                return cached
        conditioning = self.text_encoder.encode_weighted(prompt)
        with self._sampler_cache_lock:
            return self._remember(
                self._weighted_prompt_cache,
                prompt,
                conditioning,
                max_entries=8,
                max_bytes=256 * 1024**2,
            )

    def encode_grounded(
        self,
        prompt: str,
        references: list[Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode an edit instruction with its Qwen3-VL image references."""
        cache_key = (
            prompt,
            grounding_px,
            system_prompt,
            reference_keys,
        )
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._grounded_cache.get(cache_key)
                if cached is not None:
                    self._grounded_cache.move_to_end(cache_key)
                    return cached
        conditioning = self.text_encoder.encode_grounded(
            prompt,
            references,
            grounding_px,
            system_prompt,
            reference_keys=reference_keys,
        )
        if reference_keys is None:
            return conditioning
        with self._sampler_cache_lock:
            return self._remember(
                self._grounded_cache,
                cache_key,
                conditioning,
                max_entries=8,
                max_bytes=256 * 1024**2,
            )

    def encode_grounded_weighted(
        self,
        prompt: str,
        references: list[Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode grounded CFG negative text with weighted concepts."""
        cache_key = (
            "weighted",
            prompt,
            grounding_px,
            system_prompt,
            reference_keys,
        )
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._grounded_cache.get(cache_key)
                if cached is not None:
                    self._grounded_cache.move_to_end(cache_key)
                    return cached
        conditioning = self.text_encoder.encode_grounded_weighted(
            prompt,
            references,
            grounding_px,
            system_prompt,
            reference_keys=reference_keys,
        )
        if reference_keys is None:
            return conditioning
        with self._sampler_cache_lock:
            return self._remember(
                self._grounded_cache,
                cache_key,
                conditioning,
                max_entries=8,
                max_bytes=256 * 1024**2,
            )

    def encode_style_references(
        self,
        prompt: str,
        references: list[Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode the prompt and references for an Ostris style LoRA."""
        cache_key = (
            "style-reference",
            prompt,
            reference_keys,
        )
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._grounded_cache.get(cache_key)
                if cached is not None:
                    self._grounded_cache.move_to_end(cache_key)
                    return cached
        conditioning = self.text_encoder.encode_style_references(
            prompt,
            references,
            reference_keys=reference_keys,
        )
        if reference_keys is None:
            return conditioning
        with self._sampler_cache_lock:
            return self._remember(
                self._grounded_cache,
                cache_key,
                conditioning,
                max_entries=8,
                max_bytes=256 * 1024**2,
            )

    def expand_theme(
        self,
        theme: str,
        seed: int,
        system_prompt: str = EXPANSION_SYSTEM_PROMPT,
    ) -> str:
        """Generate one image prompt with the same resident Qwen model used for encoding."""
        return self.text_encoder.generate_prompt(theme, seed, system_prompt=system_prompt)

    def analyze_images(
        self,
        images: list[Tensor],
        prompt: str,
        **kwargs,
    ) -> str:
        """Flag only proven severe extra, missing, detached, or displaced anatomy."""
        return self.text_encoder.analyze_images(images, prompt, **kwargs)

    @staticmethod
    def empty_latent(width: int, height: int, batch_size: int = 1) -> Tensor:
        """Create an empty 16-channel latent batch."""
        return torch.zeros([batch_size, 16, height // 8, width // 8], dtype=torch.float32)

    @torch.no_grad()
    def vae_encode(self, image: Tensor) -> Tensor:
        """Encode BHWC pixels in ``[0, 1]`` to ``(B, 16, h, w)`` latents."""
        pixels = image[:, :, :, :3]
        h = (pixels.shape[1] // 8) * 8
        w = (pixels.shape[2] // 8) * 8
        if h != pixels.shape[1] or w != pixels.shape[2]:
            y_off = (pixels.shape[1] % 8) // 2
            x_off = (pixels.shape[2] % 8) // 2
            pixels = pixels[:, y_off:y_off + h, x_off:x_off + w]
        x = pixels.movedim(-1, 1).unsqueeze(2).to(self.device, self.dtype)  # B,C,1,H,W
        x = x * 2.0 - 1.0
        latent = self.vae.encode(x)
        return latent.squeeze(2).float()

    @torch.no_grad()
    def vae_decode(self, latent: Tensor, *, degrid: bool = True) -> Tensor:
        """Decode ``(B, 16, h, w)`` latents to BHWC pixels in ``[0, 1]``.

        Items decode one at a time: VAE activation memory grows with the
        batch, its throughput does not (a 2048x2048 batch of four ran out of
        memory decoding together).
        """
        z = latent.to(self.device, self.dtype)
        if z.ndim == 4:
            z = z.unsqueeze(2)
        vae = self.decode_vae
        images = []
        for item in z.split(1):
            pixels = vae_module.decode_within_memory(
                item,
                untiled=vae.decode,
                tiled=lambda latent: vae_module.decode_tiled(vae.decode, latent, scale=8),
                bytes_needed=item.shape[-2] * item.shape[-1] * 8 * 8 * _DECODE_BYTES_PER_PIXEL,
                device=self.device,
                label="Krea 2",
            )
            pixels = torch.clamp((pixels.float() + 1.0) / 2.0, min=0.0, max=1.0)
            pixels = pixels.squeeze(2)
            if degrid:
                pixels = vae_module.suppress_vae_nyquist_grid(pixels)
            images.append(pixels.movedim(1, -1).cpu())
        return torch.cat(images)

    @staticmethod
    def _tensor_version(tensor: Tensor) -> int | None:
        try:
            return tensor._version
        except RuntimeError:
            return None

    @staticmethod
    def _remember(
        cache: OrderedDict,
        key: object,
        value,
        max_entries: int = 4,
        max_bytes: int | None = None,
    ):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)
        if max_bytes is not None:
            def nbytes(item):
                if isinstance(item, Tensor):
                    return item.nbytes
                if isinstance(item, (tuple, list)):
                    return sum(nbytes(part) for part in item)
                return 0
            size = sum(nbytes(item) for item in cache.values())
            while cache and size > max_bytes:
                _, removed = cache.popitem(last=False)
                size -= nbytes(removed)
        return value

    def _prepare_context(
        self,
        cond: Tensor,
        batch_size: int,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
    ) -> Tensor:
        dit = self.dit
        version = self._tensor_version(cond)
        key = (
            id(cond),
            version,
            batch_size,
            prompt_adherence_strength,
            prompt_adherence_text_scale,
        )
        with self._sampler_cache_lock:
            if version is None:
                return dit.prepare_context(
                    cond.to(self.device, self.dtype),
                    batch_size,
                    prompt_adherence_strength,
                    prompt_adherence_text_scale,
                )
            entry = self._prepared_contexts.get(key)
            if entry is not None:
                self._prepared_contexts.move_to_end(key)
                return entry[1]
            stale = [
                old_key for old_key in self._prepared_contexts
                if old_key[0] == id(cond) and old_key[1] != version
            ]
            for old_key in stale:
                del self._prepared_contexts[old_key]
            context = dit.prepare_context(
                cond.to(self.device, self.dtype),
                batch_size,
                prompt_adherence_strength,
                prompt_adherence_text_scale,
            )
            self._remember(
                self._prepared_contexts,
                key,
                (cond, context),
                max_entries=8,
                max_bytes=256 * 1024**2,
            )
            return context

    def _prepare_frequencies(self, latent: Tensor, text_length: int) -> Tensor:
        dit = self.dit
        key = (
            latent.shape[0],
            latent.shape[-2],
            latent.shape[-1],
            text_length,
            str(latent.device),
        )
        with self._sampler_cache_lock:
            freqs = self._frequency_cache.get(key)
            if freqs is not None:
                self._frequency_cache.move_to_end(key)
                return freqs
            return self._remember(
                self._frequency_cache,
                key,
                dit.prepare_frequencies(
                    latent.shape[0],
                    latent.shape[-2],
                    latent.shape[-1],
                    text_length,
                    latent.device,
                ),
            )

    def _prepare_sigmas(
        self,
        scheduler: str,
        steps: int,
        denoise: float,
        start_step: int | None,
        last_step: int | None,
        force_full_denoise: bool,
    ) -> Tensor:
        key = (
            scheduler,
            steps,
            denoise,
            start_step,
            last_step,
            force_full_denoise,
        )
        with self._sampler_cache_lock:
            sigmas = self._schedule_cache.get(key)
            if sigmas is not None:
                self._schedule_cache.move_to_end(key)
                return sigmas
            sigmas = sampling.calculate_sigmas(
                self.model_sampling,
                scheduler,
                steps,
                denoise,
            )
            sigmas = sampling.slice_sigmas(
                sigmas,
                start_step,
                last_step,
                force_full_denoise,
            )
            return self._remember(self._schedule_cache, key, sigmas)

    def _make_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
    ):
        dit = self.dit
        context = self._prepare_context(
            cond,
            latent.shape[0],
            prompt_adherence_strength,
            prompt_adherence_text_scale,
        )
        freqs = self._prepare_frequencies(latent, context.shape[1])
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            if context.shape[0] not in (1, x.shape[0]):
                raise ValueError(
                    f"conditioning batch {context.shape[0]} cannot drive latent batch {x.shape[0]}"
                )
            out = dit(
                x.to(self.dtype),
                sigma.to(self.device).float(),
                context,
                context_is_prepared=True,
                freqs=freqs,
            )
            return out.float()

        return denoise

    def _make_edit_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        source_latents: list[Tensor],
        *,
        subject_boost: float,
        scene_boost: float,
        subject_boost_mask: Tensor | None,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
        prepared_sources: edit.PreparedSources | None = None,
    ):
        context = self._prepare_context(
            cond,
            latent.shape[0],
            prompt_adherence_strength,
            prompt_adherence_text_scale,
        )
        prepared = edit.prepare_edit(
            self.dit,
            source_latents,
            latent,
            context.shape[1],
            subject_boost=subject_boost,
            scene_boost=scene_boost,
            subject_boost_mask=subject_boost_mask,
            prepared_sources=prepared_sources,
        )
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            output = edit.edit_forward(
                self.dit,
                x.to(self.dtype),
                sigma.to(self.device).float(),
                context,
                prepared,
            )
            return output.float()

        return denoise

    def _make_style_reference_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        source_latents: list[Tensor],
        *,
        prepared_sources: edit.PreparedSources | None = None,
    ):
        context = self._prepare_context(cond, latent.shape[0], 0.0, 1.0)
        prepared = style_reference.prepare_style_reference(
            self.dit,
            source_latents,
            latent,
            context.shape[1],
            prepared_sources=prepared_sources,
        )

        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            return style_reference.style_reference_forward(
                self.dit,
                x.to(self.dtype),
                sigma.to(self.device).float(),
                context,
                prepared,
            ).float()

        return denoise

    @staticmethod
    def _guided_denoiser(positive, negative, cfg: float):
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            negative_output = negative(x, sigma)
            positive_output = positive(x, sigma)
            return negative_output + cfg * (
                positive_output - negative_output
            )

        return denoise

    @staticmethod
    def _negative_conditioning_denoiser(
        positive,
        negative,
        strength: float,
        guidance_steps: int,
    ):
        step = 0

        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            nonlocal step
            if step >= guidance_steps:
                return positive(x, sigma)
            step += 1
            negative_output = negative(x, sigma)
            positive_output = positive(x, sigma)
            return positive_output + strength * (
                positive_output - negative_output
            )

        return denoise

    @staticmethod
    def _validate_guidance_settings(
        cfg: float,
        negative_cond: Tensor | None,
        negative_guidance_strength: float,
        negative_guidance_steps: int,
    ) -> None:
        strength = negative_guidance_strength
        if (
            isinstance(strength, bool)
            or not isinstance(strength, Real)
            or not math.isfinite(strength)
            or not 0 <= strength <= 1
        ):
            raise ValueError(
                "negative-conditioning guidance strength must be between 0 and 1"
            )
        if cfg != 1.0 and strength:
            raise ValueError(
                "negative-conditioning guidance requires cfg=1"
            )
        if (cfg != 1.0 or strength) and negative_cond is None:
            raise ValueError(
                "guided sampling requires negative conditioning"
            )
        if (
            isinstance(negative_guidance_steps, bool)
            or not isinstance(negative_guidance_steps, int)
            or negative_guidance_steps <= 0
        ):
            raise ValueError(
                "negative-conditioning guidance steps must be a positive integer"
            )

    def _run_sample(
        self,
        make_denoiser,
        latent: Tensor,
        seed: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        start_step: int | None,
        last_step: int | None,
        force_full_denoise: bool,
        add_noise: bool,
        disable_pbar: bool,
        latent_is_empty: bool | None,
        runtime_adapter_windows: tuple[RuntimeAdapterWindow, ...] = (),
    ) -> Tensor:
        full_sigmas = self._prepare_sigmas(
            scheduler,
            steps,
            denoise,
            None,
            None,
            False,
        )
        sigmas = sampling.slice_sigmas(
            full_sigmas,
            start_step,
            last_step,
            force_full_denoise,
        )
        if len(sigmas) <= 1:
            return latent

        windows_by_adapter: dict[
            str,
            list[tuple[float | None, float | None]],
        ] = {}
        for window in runtime_adapter_windows:
            if window.adapter_id not in self._runtime_adapter_gates:
                raise ValueError(
                    f"runtime adapter {window.adapter_id!r} is not loaded"
                )
            if not 0 <= window.start_step < window.end_step <= steps:
                raise ValueError(
                    f"runtime adapter {window.adapter_id!r} has invalid "
                    f"step window {window.start_step}:{window.end_step}"
                )
            high = (
                float(
                    (
                        full_sigmas[window.start_step - 1]
                        + full_sigmas[window.start_step]
                    )
                    / 2
                )
                if window.start_step
                else None
            )
            low = (
                float(
                    (
                        full_sigmas[window.end_step - 1]
                        + full_sigmas[window.end_step]
                    )
                    / 2
                )
                if window.end_step < steps
                else None
            )
            windows_by_adapter.setdefault(window.adapter_id, []).append(
                (high, low)
            )

        if add_noise:
            noise = sampling.prepare_noise(latent, seed).to(self.device)
        else:
            noise = torch.zeros_like(latent, device=self.device)
        latent_image = latent.to(self.device)
        if latent_is_empty is None:
            latent_is_empty = bool(torch.count_nonzero(latent_image) == 0)
        if not latent_is_empty:
            latent_image = vae_module.process_latent_in(latent_image)

        denoise = make_denoiser(latent_image)

        def gated_denoise(x: Tensor, sigma: Tensor) -> Tensor:
            sigma_value = sigma.flatten()[0]
            for adapter_id, gate in self._runtime_adapter_gates.items():
                active = torch.zeros(
                    (),
                    dtype=torch.bool,
                    device=sigma_value.device,
                )
                for high, low in windows_by_adapter.get(adapter_id, ()):
                    in_window = torch.ones_like(active)
                    if high is not None:
                        in_window.logical_and_(sigma_value <= high)
                    if low is not None:
                        in_window.logical_and_(sigma_value > low)
                    active.logical_or_(in_window)
                gate.copy_(active.to(dtype=gate.dtype, device=gate.device))
            return denoise(x, sigma)

        for gate in self._runtime_adapter_gates.values():
            gate.zero_()
        try:
            samples = sampling.sample(
                gated_denoise,
                noise,
                latent_image,
                sigmas,
                sampler_name,
                self.model_sampling,
                seed=seed,
                disable_pbar=disable_pbar,
            )
            return vae_module.process_latent_out(samples.float())
        finally:
            for gate in self._runtime_adapter_gates.values():
                gate.zero_()

    @torch.no_grad()
    def sample(
        self,
        cond: Tensor,
        latent: Tensor,
        seed: int,
        steps: int,
        cfg: float = 1.0,
        sampler_name: str = "euler_ancestral",
        scheduler: str = "sgm_uniform",
        denoise: float = 1.0,
        start_step: int | None = None,
        last_step: int | None = None,
        force_full_denoise: bool = True,
        add_noise: bool = True,
        disable_pbar: bool = False,
        latent_is_empty: bool | None = None,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        negative_cond: Tensor | None = None,
        negative_guidance_strength: float = 0.0,
        negative_guidance_steps: int = 5,
        runtime_adapter_windows: tuple[RuntimeAdapterWindow, ...] = (),
    ) -> Tensor:
        """Sample a latent batch; known empty/non-empty inputs can skip a device sync."""
        batch = latent.shape[0]
        if batch > 1:
            # One image per sampling run, seeded seed + i: each runs the same
            # compiled batch-1 graph as a single render, so it is bit-identical
            # to one. Batched sampling gained at most ~4% on an H100, where one
            # image already saturates the GPU.
            def item(value: Tensor | None, index: int) -> Tensor | None:
                if value is not None and value.shape[0] == batch:
                    return value[index : index + 1]
                return value

            return torch.cat([
                self.sample(
                    item(cond, index), latent[index : index + 1],
                    sampling.item_seed(seed, index), steps, cfg,
                    sampler_name=sampler_name, scheduler=scheduler, denoise=denoise,
                    start_step=start_step, last_step=last_step,
                    force_full_denoise=force_full_denoise, add_noise=add_noise,
                    disable_pbar=disable_pbar, latent_is_empty=latent_is_empty,
                    prompt_adherence_strength=prompt_adherence_strength,
                    prompt_adherence_text_scale=prompt_adherence_text_scale,
                    negative_cond=item(negative_cond, index),
                    negative_guidance_strength=negative_guidance_strength,
                    negative_guidance_steps=negative_guidance_steps,
                    runtime_adapter_windows=runtime_adapter_windows,
                )
                for index in range(batch)
            ])
        self._validate_guidance_settings(
            cfg,
            negative_cond,
            negative_guidance_strength,
            negative_guidance_steps,
        )

        def make_denoiser(latent_image: Tensor):
            positive = self._make_denoiser(
                cond,
                latent_image,
                prompt_adherence_strength,
                prompt_adherence_text_scale,
            )
            if cfg == 1.0 and not negative_guidance_strength:
                return positive
            negative = self._make_denoiser(
                negative_cond,
                latent_image,
                prompt_adherence_strength,
                prompt_adherence_text_scale,
            )
            if negative_guidance_strength:
                return self._negative_conditioning_denoiser(
                    positive,
                    negative,
                    negative_guidance_strength,
                    negative_guidance_steps,
                )
            return self._guided_denoiser(positive, negative, cfg)

        return self._run_sample(
            make_denoiser,
            latent,
            seed,
            steps,
            sampler_name,
            scheduler,
            denoise,
            start_step,
            last_step,
            force_full_denoise,
            add_noise,
            disable_pbar,
            latent_is_empty,
            runtime_adapter_windows,
        )

    @torch.no_grad()
    def prepare_edit_sources(
        self,
        references: list[Tensor],
        width: int,
        height: int,
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> list[Tensor]:
        """Pixel-fit and VAE-encode clean reference latents before sampling."""
        cache_key = (reference_keys, width, height)
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._edit_source_cache.get(cache_key)
                if cached is not None:
                    self._edit_source_cache.move_to_end(cache_key)
                    return list(cached)
        target = self.empty_latent(width, height)
        source_latents: list[Tensor] = []
        for reference in references:
            fitted = edit.fit_reference_pixels(
                reference,
                target.shape[-2],
                target.shape[-1],
            )
            source = self.vae_encode(fitted)
            source = vae_module.process_latent_in(
                source.to(self.device)
            ).to(self.dtype)
            source_latents.append(source)
        if reference_keys is not None:
            with self._sampler_cache_lock:
                self._remember(
                    self._edit_source_cache,
                    cache_key,
                    tuple(source_latents),
                    max_entries=4,
                )
        return source_latents

    def prepare_edit_mask(
        self,
        mask: Tensor,
        reference: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """Apply the subject reference's pixel geometry to its fidelity mask."""
        target = self.empty_latent(width, height)
        return edit.fit_reference_mask(
            mask,
            reference,
            target.shape[-2],
            target.shape[-1],
        )

    @torch.no_grad()
    def prepare_style_reference_sources(
        self,
        references: list[Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> list[Tensor]:
        """Area-fit and VAE-encode references for an Ostris style LoRA."""
        if not 1 <= len(references) <= 2:
            raise ValueError("style reference requires one or two images")
        cache_key = ("style-reference", reference_keys)
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._edit_source_cache.get(cache_key)
                if cached is not None:
                    self._edit_source_cache.move_to_end(cache_key)
                    return list(cached)
        source_latents = []
        for reference in references:
            fitted = style_reference.fit_area_pixels(
                reference,
                style_reference.REFERENCE_MAX_PIXELS,
                style_reference.REFERENCE_SNAP,
            )
            source = self.vae_encode(fitted)
            source = vae_module.process_latent_in(
                source.to(self.device)
            ).to(self.dtype)
            source_latents.append(source)
        if reference_keys is not None:
            with self._sampler_cache_lock:
                self._remember(
                    self._edit_source_cache,
                    cache_key,
                    tuple(source_latents),
                    max_entries=4,
                )
        return source_latents

    @torch.no_grad()
    def sample_edit(
        self,
        cond: Tensor,
        source_latents: list[Tensor],
        latent: Tensor,
        seed: int,
        steps: int,
        cfg: float = 1.0,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        *,
        negative_cond: Tensor | None = None,
        subject_boost: float = 1.0,
        scene_boost: float = 1.0,
        subject_boost_mask: Tensor | None = None,
        disable_pbar: bool = False,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        source_cache_key: tuple | None = None,
        negative_guidance_strength: float = 0.0,
        negative_guidance_steps: int = 5,
    ) -> Tensor:
        """Sample a Krea2 in-context edit from clean source references."""
        self._validate_guidance_settings(
            cfg,
            negative_cond,
            negative_guidance_strength,
            negative_guidance_steps,
        )

        def make_denoiser(latent_image: Tensor):
            options = {
                "subject_boost": subject_boost,
                "scene_boost": scene_boost,
                "subject_boost_mask": subject_boost_mask,
                "prompt_adherence_strength": prompt_adherence_strength,
                "prompt_adherence_text_scale": prompt_adherence_text_scale,
            }
            projected_key = (
                source_cache_key,
                tuple(latent_image.shape),
                str(latent_image.device),
            )
            prepared_sources = None
            if source_cache_key is not None:
                with self._sampler_cache_lock:
                    prepared_sources = self._projected_source_cache.get(
                        projected_key
                    )
                    if prepared_sources is not None:
                        self._projected_source_cache.move_to_end(projected_key)
            if prepared_sources is None:
                prepared_sources = edit.project_edit_sources(
                    self.dit,
                    source_latents,
                    latent_image,
                )
                if source_cache_key is not None:
                    with self._sampler_cache_lock:
                        self._remember(
                            self._projected_source_cache,
                            projected_key,
                            prepared_sources,
                            max_entries=4,
                        )
            positive = self._make_edit_denoiser(
                cond,
                latent_image,
                source_latents,
                prepared_sources=prepared_sources,
                **options,
            )
            if cfg == 1.0 and not negative_guidance_strength:
                return positive
            negative = self._make_edit_denoiser(
                negative_cond,
                latent_image,
                source_latents,
                prepared_sources=prepared_sources,
                **options,
            )
            if negative_guidance_strength:
                return self._negative_conditioning_denoiser(
                    positive,
                    negative,
                    negative_guidance_strength,
                    negative_guidance_steps,
                )
            return self._guided_denoiser(positive, negative, cfg)

        return self._run_sample(
            make_denoiser,
            latent,
            seed,
            steps,
            sampler_name,
            scheduler,
            1.0,
            None,
            None,
            True,
            True,
            disable_pbar,
            True,
        )

    @torch.no_grad()
    def txt2img(self, cond: Tensor, width: int, height: int, seed: int, steps: int,
                sampler_name: str = "euler_ancestral", scheduler: str = "sgm_uniform",
                cfg: float = 1.0, prompt_adherence_strength: float = 0.0,
                prompt_adherence_text_scale: float = 1.0) -> Tensor:
        latent = self.empty_latent(width, height)
        out = self.sample(
            cond,
            latent,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            latent_is_empty=True,
            prompt_adherence_strength=prompt_adherence_strength,
            prompt_adherence_text_scale=prompt_adherence_text_scale,
        )
        return self.vae_decode(out)

    @torch.no_grad()
    def sample_style_reference(
        self,
        cond: Tensor,
        source_latents: list[Tensor],
        latent: Tensor,
        seed: int,
        steps: int = 8,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        *,
        disable_pbar: bool = False,
        source_cache_key: tuple | None = None,
    ) -> Tensor:
        """Sample with the protocol expected by the Ostris style-reference LoRA."""

        def make_denoiser(latent_image: Tensor):
            projected_key = (
                "style-reference",
                source_cache_key,
                tuple(latent_image.shape),
                str(latent_image.device),
            )
            prepared_sources = None
            if source_cache_key is not None:
                with self._sampler_cache_lock:
                    prepared_sources = self._projected_source_cache.get(
                        projected_key
                    )
                    if prepared_sources is not None:
                        self._projected_source_cache.move_to_end(projected_key)
            if prepared_sources is None:
                prepared_sources = edit.project_edit_sources(
                    self.dit,
                    source_latents,
                    latent_image,
                )
                if source_cache_key is not None:
                    with self._sampler_cache_lock:
                        self._remember(
                            self._projected_source_cache,
                            projected_key,
                            prepared_sources,
                            max_entries=4,
                        )
            return self._make_style_reference_denoiser(
                cond,
                latent_image,
                source_latents,
                prepared_sources=prepared_sources,
            )

        return self._run_sample(
            make_denoiser,
            latent,
            seed,
            steps,
            sampler_name,
            scheduler,
            1.0,
            None,
            None,
            True,
            True,
            disable_pbar,
            True,
        )
