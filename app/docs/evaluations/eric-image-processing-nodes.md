# Eric Image Processing Nodes evaluation

## Decision

Do not copy or package code from
`EricRollei/Eric_Image_Processing_Nodes`. The reviewed revision,
`842f640842e4454741e579a633ffcf1243954671`, is licensed under CC BY-NC
4.0 and includes model-download behavior whose checkpoint rights and
provenance are not consistently established.

Imago instead has an independent implementation of one conventional idea in
`restoration.py`: luminance-only smart sharpening. The default-off
`restoration` finishing stage offers Smart Sharpen, SCUNet real-PSNR, SCUNet
real-GAN, and DnCNN color-blind; the neural modes run through the shared
`upscale.apply_tiled_model` tiler and blend with the input by the stage
strength. SCUNet real-PSNR remains the strongest denoising candidate and
SwinIR classical x4 the strongest synthetic super-resolution candidate.

No checkpoint is bundled or provisioned: a neural mode needs its checkpoint
placed under the model root's `restoration_models/`, and the default workflow
leaves the stage off.

## Review boundary

The upstream repository was inspected at the fixed commit above. Its code was
used only to identify algorithm families and claimed checkpoint sources; no
source was copied or adapted. The conventional operators measured below are
clean-room Torch implementations based on standard published methods and Imago's
existing tensor conventions.

Downloaded checkpoints and generated comparisons are intentionally outside
Git:

```text
/data/imago/evaluation/eric-image-nodes/
```

The local checkpoint set is about 1.2 GB. Benchmark inputs were existing local
generated images and were not uploaded.

Primary retrieval origins were:

- DeepInv DnCNN:
  <https://huggingface.co/deepinv/dncnn>
- KAIR DnCNN and SCUNet release assets:
  <https://github.com/cszn/KAIR/releases/tag/v1.0>
- SCUNet source:
  <https://github.com/cszn/SCUNet>
- SwinIR source and release assets:
  <https://github.com/JingyunLiang/SwinIR>
- NAFNet source and its linked official Google Drive models:
  <https://github.com/megvii-research/NAFNet>
- Real-ESRGAN comparator assets:
  <https://github.com/xinntao/Real-ESRGAN/releases>

## Provenance and licensing assessment

| Family | Source/code status | Checkpoint status | Evaluation decision |
| --- | --- | --- | --- |
| Upstream plugin | CC BY-NC 4.0 / proprietary for commercial purposes | Mixed download hosts and incomplete provenance | Reject direct code adoption and redistribution |
| DnCNN | Working KAIR release assets; URLs embedded upstream are broken and mutable | No separate checkpoint terms identified | Evaluate locally only; do not redistribute |
| SCUNet | Official implementation is Apache-2.0; KAIR utilities are MIT | Official assets load, but checkpoint terms are not separately stated | Best denoising candidate; legal approval still required |
| SwinIR | Official source is Apache-2.0 | Official release assets load; checkpoint terms are not separately stated | Keep classical x4 and JPEG models as candidates |
| NAFNet | Official source is MIT | Official Google Drive assets load; checkpoint and training-data terms are not separately stated | Reject current checkpoints on measured behavior |
| Noise-DA | Upstream terms are non-commercial without separate permission | Not downloaded | Reject |
| FGA-NN, progressive CNN, SFHformer | No usable public pretrained weights found; wrapper paths can use random initialization | No evaluable checkpoint | Reject |
| Restormer wrapper entries | Referenced URLs are unavailable | Not downloaded | Reject the wrapper path |
| DiffBIR | Complex transitive model and training-data provenance; wrapper also requires an unavailable Stable Diffusion checkpoint | Approximately 16.7 GB for the referenced set | Defer; not downloaded |

Real-ESRGAN checkpoints were included only as already well-understood
super-resolution comparators, not as evidence that the reviewed plugin is
safe to adopt.

## Evaluated checkpoints

These hashes identify the exact local evaluation artifacts:

| Checkpoint | SHA-256 |
| --- | --- |
| DeepInv DnCNN color sigma 2 | `a405031e6bf63712d87fb09535531fda83ba77e40e5a66320e725cc302ae2bb8` |
| KAIR DnCNN sigma 25 | `0451a70de9b672ae037270498fbb1c17a1c1c4403785df586ff65df5b858e5b0` |
| KAIR DnCNN color blind | `dfe11a6b703304df82cdf236f431fc6492766c7b9119d97e943edeb392c710a3` |
| SCUNet color sigma 25 | `6b4e572fe69b1530aade8b7856b18b9e6ddf9cf2bd87c21bf045b51662096320` |
| SCUNet color real PSNR | `fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e` |
| SCUNet color real GAN | `892c83f812c59173273b74f4f34a14ecaf57a2fdb68df056664589beb55c966e` |
| SwinIR color denoise sigma 25 | `39e264322ba762682de5acee4705aaeda7077b947204b9ce1899519ebd540724` |
| SwinIR classical SR x4 | `4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215` |
| SwinIR real SR x4 GAN | `b9afb61e65e04eb7f8aba5095d070bbe9af28df76acd0c9405aeb33b814bcfc6` |
| SwinIR grayscale JPEG quality 20 | `5df7c0416cf4d4722a7797017d8491fc46e0cc2bd21685f6b958003d5bb0a75e` |
| NAFNet SIDD width 64 | `cd685efaae01f7c4e9951f2deab05780079c8eb1e49ed664b72f6db04dabb445` |
| NAFNet GoPro width 32 | `19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c` |
| Real-ESRGAN x4plus comparator | `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` |
| RealESR-general x4v3 comparator | `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292` |

The evaluator calls `torch.load(..., weights_only=True)` before handing
recognized state dictionaries to the existing Spandrel dependency. It does
not execute checkpoint pickles as arbitrary Python.

Because no third-party source or checkpoint is bundled, this evaluation does
not add a third-party notice. Any later checkpoint integration must add the
applicable attribution and license text after legal review.

## Method

Three deterministic 512 x 512 center crops from existing 4096 x 4096 local
generated images were used for aggregate comparisons. Denoising adds seeded
Gaussian noise at sigma 25/255. Sharpening starts from a 5 x 5 average blur.
Super-resolution downsamples by the model scale with antialiased bicubic
interpolation. JPEG restoration encodes at quality 20. Deblurring uses a 7 x 7
average blur.

PSNR measures reconstruction fidelity and edge MAE measures luminance-gradient
error. These synthetic tests are useful for ranking restoration fidelity but
do not establish perceptual preference, especially for GAN upscalers. Neural
timings use an NVIDIA H100 NVL after one warm-up pass. Models were run
sequentially because the GPU was shared with an existing service; that service
was not stopped or modified.

## Results

### Clean-room operators

Across the three 512 x 512 crops:

| Operation | Baseline PSNR | Output PSNR | Change |
| --- | ---: | ---: | ---: |
| Haar wavelet denoise | 21.609 dB | 22.392 dB | +0.783 dB |
| Non-local means | 21.609 dB | 22.473 dB | +0.864 dB |
| Smart sharpen | 30.318 dB | 30.687 dB | +0.369 dB |

On one 4096 x 4096 image with sigma 0.025 noise:

| Operation | Output PSNR | Time | Peak CUDA allocation |
| --- | ---: | ---: | ---: |
| Haar wavelet denoise | 33.411 dB | 0.251 s | 3.15 GB |
| Non-local means | 33.413 dB | 0.104 s | 3.64 GB |
| Smart sharpen | 39.434 dB | 0.105 s | 3.64 GB |

The conventional methods provide measurable but modest gains, not a
justification for enabling a new default post-processing stage. Only Smart
sharpen is kept in `restoration.py`.

### Neural denoising

Aggregate results across three 512 x 512 crops, using 256-pixel tiles:

| Model | Output PSNR | Gain over noisy input | Time per crop | Peak CUDA |
| --- | ---: | ---: | ---: | ---: |
| SCUNet real PSNR | 35.306 dB | +13.689 dB | 0.442 s | 299 MiB |
| SCUNet real GAN | 32.971 dB | +11.353 dB | 0.471 s | 299 MiB |
| SCUNet sigma 25 | 31.771 dB | +10.153 dB | 0.593 s | 299 MiB |
| SwinIR sigma 25 | 31.627 dB | +10.009 dB | 17.085 s | 829 MiB |
| DnCNN color blind | 31.318 dB | +9.700 dB | 0.021 s | 46 MiB |
| DnCNN sigma 25 | 30.561 dB | +9.031 dB | 0.022 s | 77 MiB |

SCUNet real-PSNR also completed a tiled 4096 x 4096 test at 39.223 dB versus
the 21.791 dB noisy baseline in 7.20 seconds, with 1.46 GiB peak CUDA
allocation. DnCNN is the speed candidate; SwinIR denoising is not competitive
for this application at the measured speed.

### Super-resolution, JPEG restoration, and deblurring

Across three 512 x 512 super-resolution targets:

| Model | Output PSNR | Change from bicubic |
| --- | ---: | ---: |
| SwinIR classical x4 | 33.666 dB | +4.181 dB |
| RealESR-general x4v3 | 28.238 dB | -1.246 dB |
| Real-ESRGAN x4plus | 27.819 dB | -1.665 dB |
| SwinIR real x4 GAN | 27.237 dB | -2.247 dB |

The GAN results require visual review because PSNR penalizes generated texture.
They do not support replacing Imago's current upscaling choices on this
evidence.

SwinIR JPEG quality-20 restoration averaged 35.733 dB versus a 33.243 dB
baseline, a +2.489 dB gain, but required about 17.05 seconds per 448 x 448
crop. It is effective but too slow for an automatic finish stage.

NAFNet GoPro deblurring averaged 24.907 dB versus a 25.259 dB blurred
baseline, a -0.352 dB regression. NAFNet SIDD produced extreme unclamped
values and approximately 4-10 dB after clamping at representative sizes.
The failure reproduced with Spandrel and the official NAFNet architecture and
persisted with cuDNN disabled. Both NAFNet paths are rejected pending a
separate numerical investigation.

## Recommendation

1. Keep Smart Sharpen as the lightweight general finishing option.
2. Keep SCUNet real-PSNR, SCUNet real-GAN, and DnCNN color-blind optional and
   default-off while representative production-image A/B review continues.
3. Prefer SCUNet real-PSNR for fidelity and DnCNN color-blind for latency;
   reserve SCUNet real-GAN for cases where perceptual texture is preferred.
4. Require explicit legal approval for checkpoint use and redistribution.
5. Consider SwinIR classical x4 only for fidelity-oriented upscaling and
   SwinIR JPEG only as an explicit offline tool.
6. Reject or defer Noise-DA, NAFNet, Restormer wrapper links, random-weight
   placeholders, and DiffBIR for the reasons above.
