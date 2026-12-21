"""Native MOSS SFT and DMD backends using the shared model library."""

from __future__ import annotations

import gc
import logging
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ... import accel, loaders, performance
from ...bundles import resolve_bundle
from ...loaders import normalize_model_root
from ...memory_admission import GIB, weights_reservation
from ...moss_profiles import moss_profile
from ...residency import RESIDENCY, ComponentKey, MemoryReservation, tensor_bytes
from ..base import RedrawRequest, RenderRequest, StageTimer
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


def _environment(cfg: Any) -> RuntimeEnvironment:
    return cfg if isinstance(cfg, RuntimeEnvironment) else RuntimeEnvironment.from_config(cfg)


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> MossModels:
    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    vae_name = foundation.decode_vae or foundation.vae
    vae_path = root / "vae" / vae_name
    from ...model_layout import DEFAULT_MOSS_INT8_TEXT_ENCODER
    int8_te = root / "text_encoders" / DEFAULT_MOSS_INT8_TEXT_ENCODER
    use_int8_te = (
        int8_te.is_file()
        and torch.device(environment.device).type == "cuda"
        and torch.cuda.is_available()
    )
    te_path = int8_te if use_int8_te else root / "text_encoders" / foundation.text_encoder
    files = dict.fromkeys((
        *(path for component in bundle.components for path in component.paths(environment.model_root)),
        *(root / "loras" / adapter.model for adapter in foundation.static_adapters),
        *((vae_path,) if vae_path.is_file() else ()),
        *((int8_te,) if use_int8_te else ()),
    ))
    return MossModels(
        dit=root / bundle.component("dit").asset,
        text_encoder=te_path,
        tokenizer=root / bundle.component("tokenizer").asset,
        vae=vae_path,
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


def _read_lora_default_alpha(path: Path) -> float | None:
    """Read optional ``ss_network_alpha`` from safetensors metadata when present."""
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        return None
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
    except Exception:
        return None
    raw = meta.get("ss_network_alpha")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


_KOHYA_MOSS_KEY_RE = re.compile(
    r"^lora_unet_layers_(\d+)_(?:proj_)?(ffn_up_gate|ffn_down|qkv|[qkvo])$"
)


def _normalize_moss_adapter_key(key: str) -> tuple[str, str] | None:
    """Normalize MOSS LoRA tensor keys across kohya (down/up) and PEFT (A/B) layouts."""
    slot: str | None = None
    stem = key
    for suffix, mapped in (
        (".lora_down.weight", "down"),
        (".lora_up.weight", "up"),
        (".lora_A.weight", "down"),
        (".lora_B.weight", "up"),
        (".alpha", "alpha"),
    ):
        if key.endswith(suffix):
            slot = mapped
            stem = key[: -len(suffix)]
            break
    if slot is None:
        return None
    kohya = _KOHYA_MOSS_KEY_RE.match(stem)
    if kohya is not None:
        return f"layers.{kohya.group(1)}.{kohya.group(2)}", slot
    for prefix in ("diffusion_model.", "transformer.", "model.diffusion_model."):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    parts = stem.split(".")
    # Accept both layers.<idx>.<proj> and layers.<idx>.proj.<proj>
    if len(parts) == 3 and parts[0] == "layers" and parts[1].isdigit():
        layer_idx, proj = parts[1], parts[2]
    elif len(parts) == 4 and parts[0] == "layers" and parts[1].isdigit() and parts[2] == "proj":
        layer_idx, proj = parts[1], parts[3]
    else:
        return None
    if proj not in {"q", "k", "v", "qkv", "o", "ffn_up_gate", "ffn_down"}:
        return None
    return f"layers.{layer_idx}.{proj}", slot


class _AdaptedLinear(nn.Module):
    """Hook-free compute-dtype linear with unmerged FP32 LoRA adapters (torch.compile safe)."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.input_dtype = torch.float32
        self.adapters = nn.ModuleList()

    @property
    def weight(self) -> Tensor:
        return self.linear.weight

    @property
    def bias(self) -> Tensor | None:
        return self.linear.bias

    def add_adapter(self, adapter: nn.Module) -> None:
        self.adapters.append(adapter)

    def forward(self, inputs: Tensor) -> Tensor:
        result = self.linear(inputs).float()
        x_f32 = inputs.float()
        for adapter in self.adapters:
            result = result + adapter(x_f32)
        return result.to(inputs.dtype)


def apply_adapter(
    model: nn.Module,
    weights: dict[str, Tensor],
    strength: float = 1,
    *,
    complete: bool = False,
    default_alpha: float | None = None,
) -> int:
    """Preserve small FP32 LoRA updates without merging into BF16/INT8/FP8 weights.

    Supports both ``lora_down/lora_up`` (lodestones DMD) and ``lora_A/lora_B``
    (CivitAI/SimpleTuner/Spine) layouts, with or without ``.proj.``, including
    fused ``qkv`` projections (automatically split across ``q``, ``k``, ``v``
    or attached directly to ``_qkv_fused``).
    """
    from ...quantization import LowRankAdapter

    if not math.isfinite(strength):
        raise ValueError("MOSS adapter strength must be finite")

    targets: dict[str, tuple[nn.Module, str, nn.Module]] = {}
    layer_blocks: dict[str, nn.Module] = {}
    for name, module in model.named_modules():
        if name.startswith("layers.") and name.count(".") == 1:
            layer_blocks[name] = module
        if (
            name.startswith("layers.")
            and (hasattr(module, "weight") or hasattr(module, "qweight"))
        ):
            parts = name.split(".")
            if len(parts) == 3 and parts[1].isdigit() and parts[2] in {"q", "k", "v", "o", "ffn_up_gate", "ffn_down"}:
                parent = layer_blocks.get(f"layers.{parts[1]}") or model.get_submodule(f"layers.{parts[1]}")
                targets[f"layers.{parts[1]}.{parts[2]}"] = (parent, parts[2], module)
            elif len(parts) == 4 and parts[1].isdigit() and parts[2] == "proj" and parts[3] in {"q", "k", "v", "o", "ffn_up_gate", "ffn_down"}:
                parent = model.get_submodule(f"layers.{parts[1]}.proj")
                targets[f"layers.{parts[1]}.{parts[3]}"] = (parent, parts[3], module)

    grouped: dict[str, dict[str, Tensor]] = {}
    for key, tensor in weights.items():
        parsed = _normalize_moss_adapter_key(key)
        if parsed is None:
            raise ValueError(f"MOSS adapter must contain matching native projection LoRA pairs (unsupported key: {key})")
        target_key, slot = parsed
        slot_map = grouped.setdefault(target_key, {})
        if slot in slot_map:
            raise ValueError(f"MOSS adapter must contain matching native projection LoRA pairs (duplicate key: {target_key}.{slot})")
        slot_map[slot] = tensor

    if not grouped:
        raise ValueError("MOSS adapter must contain matching native projection LoRA pairs")
    if complete:
        expected_complete = {k for k in targets if not k.endswith(".qkv")}
        if set(grouped.keys()) != expected_complete:
            raise ValueError("MOSS adapter must contain matching native projection LoRA pairs")

    prepared: list[tuple[nn.Module, str, nn.Module, Tensor, Tensor, float]] = []
    for target_key in sorted(grouped):
        pair = grouped[target_key]
        if "down" not in pair or "up" not in pair:
            raise ValueError(f"MOSS adapter must contain matching native projection LoRA pairs (missing pair for {target_key})")
        down, up = pair["down"], pair["up"]
        alpha_tensor = pair.get("alpha")
        if (
            down.ndim != 2 or up.ndim != 2
            or down.shape[0] < 1 or up.shape[1] != down.shape[0]
            or not down.is_floating_point() or not up.is_floating_point()
        ):
            raise ValueError(f"Invalid MOSS adapter tensors for {target_key}")
        if alpha_tensor is not None:
            if alpha_tensor.numel() != 1 or not math.isfinite(float(alpha_tensor.item())):
                raise ValueError(f"Invalid MOSS adapter alpha for {target_key}")
            alpha_val = float(alpha_tensor.item())
            scale = strength * (alpha_val / down.shape[0])
        elif default_alpha is not None:
            scale = strength * (default_alpha / down.shape[0])
        else:
            scale = strength

        layer_prefix, proj = target_key.rsplit(".", 1)
        if proj == "qkv":
            block = layer_blocks.get(layer_prefix)
            if block is None:
                raise ValueError(f"MOSS adapter targets unknown layer: {layer_prefix}")
            fused = getattr(block, "_qkv_fused", None)
            if fused is not None:
                out_f = getattr(fused, "out_features", fused.weight.shape[0] if hasattr(fused, "weight") else 0)
                in_f = getattr(fused, "in_features", fused.weight.shape[1] if hasattr(fused, "weight") else 0)
                if (up.shape[0], down.shape[1]) != (out_f, in_f):
                    raise ValueError(f"Invalid MOSS adapter tensors for {target_key}")
                prepared.append((block, "_qkv_fused", fused, down, up, scale))
            else:
                q_entry = targets.get(f"{layer_prefix}.q")
                k_entry = targets.get(f"{layer_prefix}.k")
                v_entry = targets.get(f"{layer_prefix}.v")
                if q_entry is None or k_entry is None or v_entry is None:
                    raise ValueError(f"MOSS adapter targets missing q/k/v in {layer_prefix}")
                q_mod = q_entry[2]
                dim = q_mod.weight.shape[0] if hasattr(q_mod, "weight") else getattr(q_mod, "out_features", 0)
                in_f = q_mod.weight.shape[1] if hasattr(q_mod, "weight") else getattr(q_mod, "in_features", 0)
                if up.shape[0] != 3 * dim or down.shape[1] != in_f:
                    raise ValueError(f"Invalid MOSS adapter tensors for {target_key}")
                for idx, (parent, attr, mod) in enumerate((q_entry, k_entry, v_entry)):
                    prepared.append((parent, attr, mod, down, up[idx * dim : (idx + 1) * dim].contiguous(), scale))
        else:
            entry = targets.get(target_key)
            if entry is None:
                raise ValueError(f"MOSS adapter targets unknown projection: {target_key}")
            parent, attr, module = entry
            out_f = getattr(module, "out_features", module.weight.shape[0] if hasattr(module, "weight") else 0)
            in_f = getattr(module, "in_features", module.weight.shape[1] if hasattr(module, "weight") else 0)
            if (up.shape[0], down.shape[1]) != (out_f, in_f):
                raise ValueError(f"Invalid MOSS adapter tensors for {target_key}")
            prepared.append((parent, attr, module, down, up, scale))

    for parent, attr, _module, down, up, scale in prepared:
        # Always resolve the live module on parent so overlapping projections
        # (e.g. both q and qkv in one adapter) append instead of overwriting.
        module = parent[attr] if isinstance(parent, nn.ModuleDict) else getattr(parent, attr)
        dev = next(
            (t.device for t in (*module.parameters(), *module.buffers())),
            torch.device("cpu"),
        )
        native_adapters = getattr(module, "adapters", None)
        if not isinstance(native_adapters, nn.ModuleList):
            if isinstance(module, nn.Linear):
                wrapped = _AdaptedLinear(module)
                if isinstance(parent, nn.ModuleDict):
                    parent[attr] = wrapped
                else:
                    setattr(parent, attr, wrapped)
                module = wrapped
                native_adapters = module.adapters
            else:
                def _hook(mod, inputs, output):
                    result = output.float()
                    for adapter in mod._moss_adapters:
                        result = result + adapter(inputs[0].float())
                    return result.to(output.dtype)

                if not hasattr(module, "_moss_adapters"):
                    module.add_module("_moss_adapters", nn.ModuleList())
                    module.register_forward_hook(_hook)
                module._moss_adapters.append(LowRankAdapter(down, up, scale, torch.float32, dev))
                continue
        # NativeFP8Linear / ConvRotInt8Linear / _AdaptedLinear execute self.adapters
        # directly inside forward() so torch.compile traces every layer cleanly.
        adapter_dtype = getattr(module, "input_dtype", torch.float32)
        adapter = LowRankAdapter(down, up, scale, adapter_dtype, dev)
        if hasattr(module, "add_adapter"):
            module.add_adapter(adapter)
        else:
            native_adapters.append(adapter)
    return len(prepared)


def load_flux2_vae(path: Path, device: str) -> Any:
    """Load a single-file FLUX.2 32-channel VAE ``.safetensors`` checkpoint.

    Supports both LDM full checkpoints (512-ch decoder) and OpenMOSS
    diffusers single-file slim checkpoints (384-ch ``decoder_block_out_channels``).
    """
    from diffusers import AutoencoderKLFlux2
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    from safetensors.torch import load_file

    raw = load_file(str(path))
    is_diffusers = any(key.startswith("decoder.up_blocks.") for key in raw)
    conv_in = raw.get("decoder.conv_in.weight")
    decoder_ch = int(conv_in.shape[0]) if conv_in is not None else 512
    decoder_block_out_channels = (
        (96, 192, 384, 384) if decoder_ch == 384 else None
    )
    vae_kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(128, 256, 512, 512),
        layers_per_block=2,
        act_fn="silu",
        latent_channels=32,
        norm_num_groups=32,
        sample_size=1024,
        use_quant_conv=True,
        use_post_quant_conv=True,
        mid_block_add_attention=True,
        batch_norm_eps=1e-4,
        batch_norm_momentum=0.1,
        patch_size=(2, 2),
    )
    if decoder_block_out_channels is not None:
        vae_kwargs["decoder_block_out_channels"] = decoder_block_out_channels
    vae = AutoencoderKLFlux2(**vae_kwargs)
    if is_diffusers:
        converted = dict(raw)
    else:
        converted = convert_ldm_vae_checkpoint(raw, vae.config)
        for key, tensor in raw.items():
            if key.startswith("bn."):
                converted[key] = tensor
            elif key.startswith("encoder.quant_conv."):
                converted[key.removeprefix("encoder.")] = tensor
            elif key.startswith("decoder.post_quant_conv."):
                converted[key.removeprefix("decoder.")] = tensor
        target_sd = vae.state_dict()
        for key in list(converted):
            if key in target_sd and converted[key].ndim == 4 and target_sd[key].ndim == 2:
                converted[key] = converted[key].squeeze(-1).squeeze(-1)
    vae.load_state_dict(converted, strict=True)
    return vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def _load_int8_qwen35_text_encoder(
    weights_path: Path,
    config_dir: Path,
    device: str,
    dtype: torch.dtype,
) -> nn.Module:
    """Load single-file ConvRot INT8 Qwen3.5-9B text encoder (~8.35 GiB VRAM on CUDA)."""
    import json
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    from ...int8 import ConvRotInt8Linear, ConvRotSpec

    cfg = AutoConfig.from_pretrained(config_dir, local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        model = AutoModel.from_config(cfg)
    raw = load_file(str(weights_path))
    # Drop vision tower keys — MOSS text encoding only uses language_model.
    for key in [k for k in raw if k.startswith("visual.")]:
        raw.pop(key)
    q_prefixes = sorted({k[:-len(".comfy_quant")] for k in raw if k.endswith(".comfy_quant")})
    for prefix in q_prefixes:
        parent_name, _, leaf = prefix.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        w = raw.pop(prefix + ".weight").to(device)
        scale = raw.pop(prefix + ".weight_scale").to(device)
        meta_bytes = bytes(raw.pop(prefix + ".comfy_quant").tolist()).decode()
        group_size = int(json.loads(meta_bytes).get("convrot_groupsize", 256))
        bias = raw.pop(prefix + ".bias", None)
        setattr(parent, leaf, ConvRotInt8Linear(w, ConvRotSpec(scale=scale, group_size=group_size), dtype, bias))
    model.load_state_dict(raw, strict=False, assign=True)
    del raw
    if hasattr(model, "language_model") and hasattr(model.language_model, "rotary_emb"):
        rot_cls = type(model.language_model.rotary_emb)
        model.language_model.rotary_emb = rot_cls(config=cfg.text_config).to(device)
    if hasattr(model, "visual"):
        model.visual = None
    return model.to(device).eval().requires_grad_(False)


class MossRuntime:
    def __init__(self, models: MossModels):
        self.models = models
        self._dit = self._text_encoder = self._tokenizer = self._vae = None
        self._prompt_cache: OrderedDict[str, Tensor] = OrderedDict()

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
            loaded_adapters = []
            uses_split_qkv = False
            for path, strength, managed in self.models.adapters:
                with performance.PERFORMANCE.measure("model_load", "moss_image:adapter", model=path.name):
                    w = load_lora_file(str(path))
                    default_alpha = _read_lora_default_alpha(path)
                if any(
                    (_normalize_moss_adapter_key(k) or ("", ""))[0].rsplit(".", 1)[-1] in {"q", "k", "v"}
                    for k in w
                ):
                    uses_split_qkv = True
                loaded_adapters.append((path, w, strength, managed, default_alpha))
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
            if not uses_split_qkv and hasattr(model, "optimize_for_inference"):
                model.optimize_for_inference(
                    int8_turbo=self.models.acceleration_mode == "turbo",
                )
            for path, w, strength, managed, default_alpha in loaded_adapters:
                count = apply_adapter(
                    model, w, strength, complete=managed, default_alpha=default_alpha,
                )
                logger.info("MOSS: attached %d unmerged FP32 projections from %s", count, path)
            if uses_split_qkv and hasattr(model, "optimize_for_inference"):
                model.optimize_for_inference(
                    int8_turbo=self.models.acceleration_mode == "turbo",
                )
            if torch.device(self.models.device).type == "cuda" and hasattr(model, "layers"):
                accel.compile_repeated_blocks(model.layers)
            self._dit = model
        return self._dit

    @torch.inference_mode()
    def encode(self, prompt: str) -> Tensor:
        cached = self._prompt_cache.get(prompt)
        if cached is not None:
            self._prompt_cache.move_to_end(prompt)
            return cached
        if self._text_encoder is None:
            from transformers import AutoModel, AutoTokenizer

            with performance.PERFORMANCE.measure("model_load", "moss_image:text_encoder", model=self.models.text_encoder.name):
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.models.tokenizer, local_files_only=True, trust_remote_code=False,
                )
                if self.models.text_encoder.is_file():
                    from ...model_layout import DEFAULT_MOSS_BF16_TEXT_ENCODER
                    config_dir = self.models.text_encoder.parent / DEFAULT_MOSS_BF16_TEXT_ENCODER
                    self._text_encoder = _load_int8_qwen35_text_encoder(
                        self.models.text_encoder,
                        config_dir,
                        self.models.device,
                        self.models.dtype,
                    )
                    logger.info("MOSS: loaded INT8 ConvRot Qwen3.5-9B text encoder (%s)", self.models.text_encoder.name)
                else:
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
        runner = (
            self._text_encoder.language_model
            if getattr(self._text_encoder, "visual", True) is None and hasattr(self._text_encoder, "language_model")
            else self._text_encoder
        )
        hidden = runner(
            **inputs.to(self.models.device), use_cache=False, return_dict=True,
        ).last_hidden_state
        self._prompt_cache[prompt] = hidden
        if len(self._prompt_cache) > 16:
            self._prompt_cache.popitem(last=False)
        return hidden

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

                # Run full ER-SDE steps without solver-space linear extrapolation:
                # ER-SDE is a 3rd-order stochastic solver whose 2nd/3rd finite
                # differences overshoot on extrapolated denoised estimates and
                # distort fine anatomy (e.g. PornMaster MOSS V2).
                noise = sampling.sample(
                    velocity, noise, torch.zeros_like(noise), sigmas, sampler,
                    model_sampling, seed=seed,
                )
        return noise

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> Tensor:
        return self.encode(prompt)

    def _ensure_vae(self) -> Any:
        if self._vae is None:
            with performance.PERFORMANCE.measure("model_load", "moss_image:vae", model=self.models.vae.name):
                vae = load_flux2_vae(self.models.vae, self.models.device)
                vae.enable_tiling()
                if torch.device(self.models.device).type == "cuda":
                    accel.tune_backends()
                    vae = accel.channels_last(vae)
                    if hasattr(vae, "decoder"):
                        vae.decoder = accel.compile_module(vae.decoder)
                self._vae = vae
        return self._vae

    @torch.inference_mode()
    def encode_image(self, image: Tensor) -> Tensor:
        """Encode BHWC [0, 1] RGB tensor to patchified normalized 128-ch MOSS latent."""
        vae = self._ensure_vae()
        x = image.detach().float().clamp(0.0, 1.0).movedim(-1, 1).to(
            device=self.models.device, dtype=torch.float32,
        ) * 2.0 - 1.0
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        z = vae.encode(x).latent_dist.mode()
        b, c, h2, w2 = z.shape
        h, w = h2 // 2, w2 // 2
        z = z.reshape(b, c, h, 2, w, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h, w)
        bn, eps = vae.bn, vae.config.batch_norm_eps
        return (z - bn.running_mean.view(1, -1, 1, 1)) / (bn.running_var + eps).sqrt().view(1, -1, 1, 1)

    @torch.inference_mode()
    def decode(self, noise: Tensor) -> Tensor:
        vae = self._ensure_vae()
        bn, eps = vae.bn, vae.config.batch_norm_eps
        z = noise * (bn.running_var + eps).sqrt().view(1, -1, 1, 1) + bn.running_mean.view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        if z.is_cuda:
            z = z.contiguous(memory_format=torch.channels_last)
        image = vae.decode(z, return_dict=False)[0]
        return ((image.float().clamp(-1, 1) + 1) / 2).movedim(1, -1).cpu()

    @torch.inference_mode()
    def _refine_single_frame(
        self,
        image: Tensor,
        positive: Tensor,
        negative: Tensor | None,
        *,
        steps: int,
        denoise: float,
        cfg: float,
        seed: int,
        sampler: str,
        scheduler: str,
    ) -> Tensor:
        from ... import sampling
        from ...models.moss_image import moss_sigmas
        from .sampling import MossFlowSampling

        _, height, width, _ = image.shape
        latent = self.encode_image(image)
        model_sampling = MossFlowSampling()
        if scheduler == "moss":
            full_sigmas = moss_sigmas(steps)
        else:
            full_sigmas = sampling.calculate_sigmas(model_sampling, scheduler, steps)
        start_step = max(0, min(steps - 1, int(round(steps * (1.0 - denoise)))))
        sigmas = sampling.slice_sigmas(full_sigmas, start_step, steps, force_full_denoise=True).to(self.models.device)

        dit = self.dit
        prepare = getattr(dit, "prepare_conditioning", None)
        pos_batch = positive.expand(image.shape[0], -1, -1)
        neg_batch = negative.expand(image.shape[0], -1, -1) if negative is not None and cfg != 1.0 else None
        pos_prepared = prepare(pos_batch, height // 16, width // 16) if callable(prepare) else None
        neg_prepared = prepare(neg_batch, height // 16, width // 16) if callable(prepare) and neg_batch is not None else None

        def velocity(x: Tensor, sigma: Tensor) -> Tensor:
            pred = (
                dit(x, sigma * 1000, pos_batch, prepared=pos_prepared).float()
                if pos_prepared is not None
                else dit(x, sigma * 1000, pos_batch).float()
            )
            if cfg != 1.0 and neg_batch is not None:
                uncond = (
                    dit(x, sigma * 1000, neg_batch, prepared=neg_prepared).float()
                    if neg_prepared is not None
                    else dit(x, sigma * 1000, neg_batch).float()
                )
                pred = uncond + cfg * (pred - uncond)
            return pred

        noise = torch.randn(
            latent.shape,
            generator=torch.Generator("cpu").manual_seed(seed),
            dtype=torch.float32,
        ).to(self.models.device)
        refined = sampling.sample(velocity, noise, latent, sigmas, sampler, model_sampling, seed=seed)
        return self.decode(refined)

    @torch.inference_mode()
    def refine_image(
        self,
        image: Tensor,
        positive: Tensor,
        negative: Tensor | None,
        *,
        upscale_model: Any | None = None,
        upscale_by: float = 1.5,
        steps: int = 25,
        denoise: float = 0.2,
        cfg: float = 2.5,
        seed: int = 0,
        sampler: str = "er_sde",
        scheduler: str = "beta",
        upscale_degrid: bool = True,
    ) -> Tensor:
        """Refine BHWC [0, 1] RGB image via whole-frame 2K MOSS img2img (or cosine-feathered tiles above ~4.7 MP)."""
        from ... import upscale as upscale_mod

        strength = max(0.0, min(1.0, float(denoise)))
        if image.ndim == 3:
            image = image.unsqueeze(0)
        _, h0, w0, _ = image.shape
        target_w = max(16, round((w0 * float(upscale_by)) / 16.0) * 16)
        target_h = max(16, round((h0 * float(upscale_by)) / 16.0) * 16)
        if upscale_model is not None and (target_w != w0 or target_h != h0):
            scaled = upscale_mod.upscale_with_model(
                upscale_model,
                image,
                device=self.models.device,
                output_size=(target_w, target_h),
                **({} if upscale_degrid else {"degrid": False}),
            )
        elif target_w != w0 or target_h != h0:
            scaled = torch.nn.functional.interpolate(
                image.movedim(-1, 1).float(),
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            ).movedim(1, -1).clamp(0.0, 1.0)
        else:
            scaled = image.detach().float().cpu()

        if strength <= 0.0:
            return scaled

        eff_sampler = sampler if sampler in MOSS_IMAGE_DESCRIPTOR.samplers else "er_sde"
        eff_scheduler = scheduler if scheduler in MOSS_IMAGE_DESCRIPTOR.schedulers else "beta"
        eff_steps = max(1, int(steps))
        eff_cfg = 2.5 if (not self.models.dmd and float(cfg) <= 1.0) else float(cfg)
        if eff_cfg != 1.0 and negative is None:
            negative = self.encode("")

        # Prefer seamless whole-frame img2img up to ~2176x2176 (4.72 MP);
        # automatically switch to cosine-feathered overlapping tiles for larger canvases.
        whole_frame_max_pixels = 4_718_592
        if target_w * target_h <= whole_frame_max_pixels:
            return self._refine_single_frame(
                scaled, positive, negative,
                steps=eff_steps, denoise=strength, cfg=eff_cfg, seed=seed,
                sampler=eff_sampler, scheduler=eff_scheduler,
            )

        tile_w = max(64, min(1536, ((target_w // 2 + 96 + 15) // 16) * 16))
        tile_h = max(64, min(1536, ((target_h // 2 + 96 + 15) // 16) * 16))
        tile_w = min(tile_w, (target_w // 16) * 16)
        tile_h = min(tile_h, (target_h // 16) * 16)
        overlap_x = min(192, max(16, (tile_w // 4 // 16) * 16))
        overlap_y = min(192, max(16, (tile_h // 4 // 16) * 16))

        def positions(full: int, size: int, ov: int) -> list[int]:
            if full <= size:
                return [0]
            step = max(16, size - ov)
            coords = list(range(0, full - size, step))
            if not coords or coords[-1] != full - size:
                coords.append(full - size)
            return coords

        xs = positions(target_w, tile_w, overlap_x)
        ys = positions(target_h, tile_h, overlap_y)
        acc = torch.zeros_like(scaled, dtype=torch.float32)
        wsum = torch.zeros((scaled.shape[0], target_h, target_w, 1), dtype=torch.float32)
        ramp_x = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, overlap_x)))
        ramp_y = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, overlap_y)))
        tile_idx = 0
        for yi, y in enumerate(ys):
            for xi, x in enumerate(xs):
                tile = scaled[:, y : y + tile_h, x : x + tile_w, :]
                out_tile = self._refine_single_frame(
                    tile, positive, negative,
                    steps=eff_steps, denoise=strength, cfg=eff_cfg,
                    seed=(seed + tile_idx) % (1 << 64),
                    sampler=eff_sampler, scheduler=eff_scheduler,
                )
                my = torch.ones(tile_h, dtype=torch.float32)
                mx = torch.ones(tile_w, dtype=torch.float32)
                if yi > 0:
                    my[:overlap_y] = ramp_y
                if yi < len(ys) - 1:
                    my[-overlap_y:] = ramp_y.flip(0)
                if xi > 0:
                    mx[:overlap_x] = ramp_x
                if xi < len(xs) - 1:
                    mx[-overlap_x:] = ramp_x.flip(0)
                mask = (my[:, None] * mx[None, :])[None, :, :, None]
                acc[:, y : y + tile_h, x : x + tile_w, :] += out_tile * mask
                wsum[:, y : y + tile_h, x : x + tile_w, :] += mask
                tile_idx += 1
        return (acc / wsum.clamp_min(1e-6)).clamp(0.0, 1.0)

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
            num_pass_steps = len(sigmas) - 1
            logger.info(
                "MOSS two-pass %s: %d steps @ %dx%d, %s/%s, seed=%d",
                item.pass_id, num_pass_steps, item.width, item.height,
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
        self._prompt_cache.clear()

    def release_component(self, role: str) -> None:
        if role not in {"dit", "text_encoder", "vae"}:
            raise ValueError(f"unknown MOSS model component: {role}")
        setattr(self, f"_{role}", None)
        if role == "text_encoder":
            self._tokenizer = None
            self._prompt_cache.clear()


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
    def capabilities() -> dict[str, Any]:
        from ...planning import MOSS_IMAGE_CAPABILITIES

        return dict(MOSS_IMAGE_CAPABILITIES)

    @staticmethod
    def compile_render(cfg: Any) -> Any:
        from .planning import compile_render

        return compile_render(cfg)

    @staticmethod
    def validate_assets(model_root, bundle):
        from .assets import validate_assets

        validate_assets(model_root, bundle)

    def validate_lora(
        self,
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        del model_path
        if self.descriptor.variant == "dmd":
            raise ValueError(f"{self.descriptor.display_name} does not support LoRAs")
        return Path(loaders.require_moss_lora(name, model_root))

    def installed_models(self, model_root: str) -> list[str]:
        return loaders.installed_bundle_models(self, model_root)

    @staticmethod
    def edit_canvas_dimensions(width: int, height: int, resolution: int | None) -> None:
        del width, height, resolution
        return None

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
            protocol["latent_upscale"] = {"method": "bicubic", "scale": 1.5}
        if self.descriptor.variant == "dmd" or cfg.moss_workflow == "fast":
            from ...bundles import template_bundle

            dmd_bundle = bundle if self.descriptor.variant == "dmd" else template_bundle("moss_image_dmd")
            if dmd_bundle is not None:
                protocol["distillation"] = {
                    "repo": "lodestones/MOSS-Image-SFT-8-steps-dmd",
                    "revision": dmd_bundle.requirements["adapter_revision"],
                    "file": "lora.safetensors",
                    "asset": dmd_bundle.component("adapter").asset,
                    "strength": 1.0 if self.descriptor.variant == "dmd" else 0.5,
                    "dtype": "float32",
                    "merged": False,
                }
        decode_vae_name = (
            plan.render.foundation.decode_vae
            if plan is not None
            else cfg.decode_vae_name or bundle.component("vae").name
        )
        return {
            "models": {
                "diffusion": bundle.model,
                "text_encoder": bundle.component("text_encoder").name,
                "vae": bundle.component("vae").name,
                "decode_vae": decode_vae_name,
            },
            "base": {"moss_image": protocol},
        }

    def asset_files(self, environment: RuntimeEnvironment, request: WorkflowConfig, plan: ExecutionPlan) -> tuple[Path, ...]:
        del request
        models = model_config(environment, plan)
        foundation = plan.render.foundation
        bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
        files: list[Path] = []
        for component in bundle.components:
            if component.role == "text_encoder" and models.text_encoder.is_file():
                files.append(models.text_encoder)
            elif component.role == "vae" and models.vae.is_file():
                files.append(models.vae)
            else:
                files.extend(component.paths(environment.model_root))
        for adapter in foundation.static_adapters:
            files.append(Path(normalize_model_root(environment.model_root)) / "loras" / adapter.model)
        return tuple(dict.fromkeys(files))

    def image_working_bytes(self, request: WorkflowConfig, plan: ExecutionPlan) -> int:
        width, height = request.resolve_size()
        return width * height * request.batch_size * (1280 if plan.render.denoise.passes else 1024)

    def memory_reservation(
        self, environment: RuntimeEnvironment, cfg: WorkflowConfig, plan: ExecutionPlan,
    ) -> MemoryReservation | None:
        models = model_config(environment, plan)
        assets = self.asset_files(environment, cfg, plan)
        adapter_paths = {path for path, _strength, _managed in models.adapters}
        fp32_files = {
            path for path in assets
            if path == models.vae or path.parent == models.vae or path in adapter_paths
        }
        regular = weights_reservation(
            self.descriptor.backend_id, environment,
            tuple(("model", path) for path in assets if path not in fp32_files),
            element_bytes=torch.empty((), dtype=models.dtype).element_size(),
            activation_bytes=2 * GIB + self.image_working_bytes(cfg, plan) * 4,
            signature=(models, cfg.resolve_size(), cfg.batch_size, plan.render.denoise),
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

    def runtime(self, cfg, plan=None):
        if plan is None:
            if isinstance(cfg, RuntimeEnvironment):
                raise TypeError("MOSS runtime requires an execution plan when given a RuntimeEnvironment")
            from ...planning import resolve_execution_plan

            plan = resolve_execution_plan(cfg)
        models = model_config(_environment(cfg), plan)
        with self._lock:
            if self._runtime is None or self._models != models:
                prev_rt, prev_models = self._runtime, self._models
                def _identities_match(a: MossModels, b: MossModels, prefixes: tuple[Path, ...]) -> bool:
                    def _filter(ident: tuple[tuple[str, int, int, int, int], ...]) -> tuple:
                        roots = tuple(str(p) for p in prefixes)
                        return tuple(
                            entry for entry in ident
                            if any(entry[0] == r or entry[0].startswith(r + "/") for r in roots)
                        )
                    return _filter(a.asset_identity) == _filter(b.asset_identity)

                reused_te = (
                    prev_rt is not None
                    and prev_models is not None
                    and prev_models.text_encoder == models.text_encoder
                    and prev_models.tokenizer == models.tokenizer
                    and prev_models.device == models.device
                    and prev_models.dtype == models.dtype
                    and prev_rt._text_encoder is not None
                    and _identities_match(prev_models, models, (models.text_encoder, models.tokenizer))
                )
                reused_vae = (
                    prev_rt is not None
                    and prev_models is not None
                    and prev_models.vae == models.vae
                    and prev_models.device == models.device
                    and prev_rt._vae is not None
                    and _identities_match(prev_models, models, (models.vae,))
                )
                reused_dit = (
                    prev_rt is not None
                    and prev_models is not None
                    and prev_models.dit == models.dit
                    and prev_models.adapters == models.adapters
                    and prev_models.device == models.device
                    and prev_models.dtype == models.dtype
                    and prev_models.int8_backend == models.int8_backend
                    and prev_models.fp8_backend == models.fp8_backend
                    and prev_models.acceleration_mode == models.acceleration_mode
                    and prev_rt._dit is not None
                    and _identities_match(
                        prev_models,
                        models,
                        (models.dit, *(p for p, _s, _m in models.adapters)),
                    )
                )
                saved_te = (prev_rt._text_encoder, prev_rt._tokenizer) if reused_te else (None, None)
                saved_prompt_cache = (
                    prev_rt._prompt_cache.copy()
                    if reused_te and hasattr(prev_rt, "_prompt_cache")
                    else None
                )
                saved_vae = prev_rt._vae if reused_vae else None
                saved_dit = prev_rt._dit if reused_dit else None
                if prev_rt is not None:
                    if reused_te:
                        prev_rt._text_encoder = prev_rt._tokenizer = None
                    if reused_vae:
                        prev_rt._vae = None
                    if reused_dit:
                        prev_rt._dit = None
                    prev_rt.release()
                self.residency.forget_owner(self.descriptor.backend_id)
                gc.collect()
                if torch.cuda.is_available() and not (reused_te and reused_vae and reused_dit):
                    torch.cuda.empty_cache()
                new_rt = self.runtime_factory(models)
                new_rt._text_encoder, new_rt._tokenizer = saved_te
                if saved_prompt_cache is not None and hasattr(new_rt, "_prompt_cache"):
                    new_rt._prompt_cache = saved_prompt_cache
                new_rt._vae = saved_vae
                new_rt._dit = saved_dit
                self._runtime = new_rt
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

    def conditioning_runtime(self, cfg):
        return self.runtime(cfg)

    def isolated_runtime(self, cfg, plan):
        return self.runtime_factory(model_config(_environment(cfg), plan))

    def prepare_render(self, runtime, request: RenderRequest, *, stage: StageTimer, say) -> MossRenderSession:
        denoise = request.plan.render.denoise
        profile = moss_profile(
            request.plan.render.foundation.model,
            request.inputs.workflow,
        )
        say(f"[1/8] encoding prompt with Qwen3.5 ({self.descriptor.display_name})")
        # Accelerate's meta-initialization hooks are process-global: never prefetch DiT here.
        with stage("text_encode"):
            encode_fn = getattr(runtime, "encode_prompt", None) or runtime.encode
            positive = encode_fn(request.prompt)
            negative = encode_fn(request.inputs.negative_prompt) if denoise.cfg != 1 else None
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

    def redraw(self, runtime, request: RedrawRequest) -> Tensor:
        if self.descriptor.variant == "dmd":
            raise ValueError("MOSS DMD does not support tiled redraw")
        params = request.params
        return runtime.refine_image(
            request.image,
            request.conditioning,
            request.negative,
            upscale_model=request.upscale_model,
            upscale_by=params.upscale_by,
            steps=params.steps,
            denoise=params.denoise,
            cfg=params.cfg,
            seed=params.seed,
            sampler=params.sampler_name,
            scheduler=params.scheduler,
            **({} if request.upscale_degrid else {"upscale_degrid": False}),
        )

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

    @staticmethod
    def capabilities() -> dict[str, Any]:
        from ...planning import MOSS_IMAGE_DMD_CAPABILITIES

        return dict(MOSS_IMAGE_DMD_CAPABILITIES)

    @staticmethod
    def compile_render(cfg: Any) -> Any:
        from .planning import compile_dmd_render

        return compile_dmd_render(cfg)
