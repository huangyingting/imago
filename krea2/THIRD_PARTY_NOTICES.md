# Third-party notices

The names below identify legal, dependency, checkpoint, or validation
boundaries only. They are not Krea2Pipe APIs or runtime stage names.

## Included and adapted software

- MOSS-Image (<https://github.com/OpenMOSS/MOSS-Image>) — Apache-2.0,
  copyright 2026 OpenMOSS Team. `src/krea2pipe/models/moss_image.py` adapts
  the official `OpenMOSS-Team/MOSS-Image-SFT/pipeline_moss_image.py` at
  `fc5de0d56fc910cbca6f6625a70f5f582b26deb1`: native DiT equations,
  FP32 rotary frequencies, and the V2 nearest-grid flow schedule.
  The Apache-2.0 license text is retained in `src/krea2pipe/seedvr2/LICENSE`.
  The local integration never downloads or executes remote Python.
  Model weights are downloaded separately and retain their upstream terms.

- MOSS eight-step DMD adapter
  (<https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd>) — Apache-2.0,
  published by lodestones, pinned to `f95df83b5e90ae91ea412434b3f9b7f1c8c6314f`.
  Downloaded separately, not redistributed. The native integration uses
  `lora.safetensors` at strength 1 on the official MOSS base with flow Euler,
  shift 5, eight steps and no CFG; it does not use the deprecated data-space
  sampler or remote Python.

- DLSS5NR-PyTorch, ported from the local `~/DLSS5NR-PyTorch` checkout at
  `24c6974d114aac777c63a6378ca3410826965f3b` — MIT, copyright 2026
  DLSS5NR-PyTorch contributors. The inference graph, geometry, preprocessing,
  layouts and optional kernels are retained in `src/krea2pipe/dlss5nr/`;
  its license is `src/krea2pipe/dlss5nr/LICENSE`. The optional Triton import
  is lazy; the pipeline uses upstream's native FP16 default. This is an
  independent OpenDLSS-NR-derived port, not NVIDIA's official DLSS SDK.
  No NVIDIA SDK, DLL, or model weights are distributed. Locally supplied
  weights retain the terms of the user's source artifact.

- ByteDance SeedVR / SeedVR2
  (<https://github.com/ByteDance-Seed/SeedVR>) — Apache-2.0. The retained
  license is `src/krea2pipe/seedvr2/LICENSE`.
- Identity-edit routines derived from
  `lbouaraba/comfyui-krea2edit` at
  `86f886dac23013d88996e3a2e99093ba44d322fb` — Apache-2.0 and copyright
  2026 lbouaraba. The retained license is
  `src/krea2pipe/third_party/identity-edit.Apache-2.0.txt`.
- Style-reference conditioning derived from
  `ostris/ComfyUI-Krea2-Ostris-Edit` at
  `7756566160c4a1b24bb1bd9f0ff3ced1a83d7547` — MIT and copyright 2026
  Ostris, LLC. The retained license is
  `src/krea2pipe/third_party/ostris-style-reference.MIT.txt`.
- Prompt-adherence activation shaping derived from
  `capitan01R/ComfyUI-Krea2T-Enhancer` at
  `6666ffb729b2afc8ecdffd3cb6f121555ec948cb` — MIT and copyright 2026
  capitan01R. The retained license is
  `src/krea2pipe/third_party/prompt-adherence.MIT.txt`.
- Seed-variance conditioning derived from
  `harukimix/KreaSeedVarianceEnhancer` at
  `1515d23a5b399a44ccd97482e1105a43937268ae` — MIT-0 and copyright 2026
  HARUKI. The retained license is
  `src/krea2pipe/third_party/seed-variance.MIT-0.txt`.
- Idle prompt generation code, seed templates, and wildcard catalogs adapted
  from the local `wldga` tooling — MIT, copyright 2025 J Greely. The retained
  license is `src/krea2pipe/idle_prompt_data/LICENSE`.
- Tiled-redraw crop, traversal, and compositing behavior derives in part from
  Ultimate SD Upscale and Stable Diffusion Web UI routines distributed under
  GPL-3.0. See
  <https://github.com/Coyote-A/ultimate-upscale-for-automatic1111>.
- Krea 2 architecture reference — <https://github.com/krea-ai/krea-2>.
- The bundled local interface uses React and React DOM
  (<https://react.dev/>) under the MIT License.
- Interface icons use Lucide (<https://lucide.dev/>) under the ISC License;
  icons derived from Feather are under the MIT License.
- The interface includes Latin subsets of Inter
  (<https://github.com/rsms/inter>) and Space Mono
  (<https://github.com/googlefonts/spacemono>), plus a user-interface subset of
  Noto Sans SC (<https://github.com/notofonts/noto-cjk>) for Chinese text. All
  three are distributed under the SIL Open Font License 1.1. Their license
  texts are in `frontend/src/fonts/`.

## Runtime and checkpoint boundaries

- `comfy-kitchen` is an installed third-party package used only through its
  published Python and `torch.ops.comfy_kitchen` interfaces.
- `torchsde` (<https://github.com/google-research/torchsde>) is used under
  Apache-2.0 through its published Brownian-tree interface to provide seeded
  device-local noise for `dpmpp_sde_gpu`.
- `.comfy_quant` is a serialized field present in supported third-party
  checkpoints. Krea2Pipe reads the field without exposing it as a project API.
- The deployment model library remains at `/data/ComfyUI/models`.

Model artifact provenance:

| Artifact | Source |
| --- | --- |
| `krea2_turbo_fp8_scaled.safetensors` | <https://huggingface.co/Comfy-Org/Krea-2_ComfyUI> |
| `qwen3vl_4b_fp8_scaled.safetensors` | <https://huggingface.co/AlperKTS/Krea2_FP8> |
| `Krea2-Turbo-int8-ConvRot.safetensors` | <https://huggingface.co/lilcheaty/Krea2-INT8-ConvRot> |
| `qwen3-vl-4b-heretic_int8.safetensors` | <https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic-ComfyUI> |
| `krea2-turbo-distill-4step__v1.0.0.safetensors` | <https://huggingface.co/lvladikov/Krea2-Turbo-Distill-4step-LoRA> |
| `krea2-turbo-sda__v1.0.0.safetensors` | <https://huggingface.co/F16/krea2-turbo-sda> |

The four-step distillation and SDA adapters are derivatives of Krea 2 Turbo
and are subject to the Krea 2 Community License Agreement and Krea Acceptable
Use Policy. They are not official Krea products and are not endorsed by
Krea.ai, Inc. The four-step adapter modifies Krea 2 Turbo through distillation
to a four-step schedule; its upstream notice is retained at
`src/krea2pipe/third_party/krea2-distill.NOTICE.txt`.

## Optional validation

`tools/seedvr2_reference.py` can compare fixed tensors with a separately
installed copy of the official SeedVR2 implementation. It is never imported by
the production package.
