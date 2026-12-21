import type { Locale } from "../../i18n";
import {
  MAX_COMPOSER_STEPS,
  MAX_DIMENSION,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MAX_PROMPT_LENGTH,
  MAX_VISUAL_RELAY_PREFIX_LENGTH,
  MIN_COMPOSER_STEPS,
} from "./capabilities";
import type { GenerationErrors } from "./form";

const ZH_GENERATION_ERRORS: Record<string, string> = {
  "MOSS DMD requires 8 steps and CFG 1, without negative prompts.":
    "MOSS DMD 要求 8 步、CFG 1，且不使用负面提示词。",
  "MOSS Fast requires a MOSS SFT model.":
    "MOSS 快速模式需要 MOSS SFT 模型。",
  "MOSS-Image-SFT uses its bundled FLUX.2 VAE.":
    "MOSS-Image-SFT 使用自带的 FLUX.2 VAE。",
  "MOSS-Image-SFT does not support Krea-only features.":
    "MOSS-Image-SFT 不支持 Krea 专用功能。",
  "MOSS-Image-SFT dimensions must be multiples of 16.":
    "MOSS-Image-SFT 的图像尺寸必须是 16 的倍数。",
  "Model upscale cannot be combined with tiled redraw, SeedVR2, or blend.":
    "模型直接放大不能与分块重绘、SeedVR2 或混合同时启用。",
  "DLSS 5 needs at least 33 pixels on each input side.":
    "DLSS 5 要求输入图像的每一边至少为 33 像素。",
  "Choose before upscaling or the final step for DLSS 5.":
    "请选择在放大前或最后一步运行 DLSS 5。",
  "Fast performance and Explore variation cannot be combined.":
    "快速性能与探索变化不能同时启用。",
  "Explore variation uses the base model without LoRAs.":
    "探索变化仅使用基础模型，不支持 LoRA。",
  "Fast and Explore are available only for direct text generation.":
    "快速与探索模式仅支持直接文本生成。",
  "Fast and Explore do not support tiled redraw.":
    "快速与探索模式不支持分块重绘。",
  "Fast and Explore do not support negative guidance.":
    "快速与探索模式不支持负向引导。",
  "Output subdirectory must be at most 1,024 characters.":
    "输出子目录最多可包含 1,024 个字符。",
  "Use a relative path with forward slashes.": "请使用以正斜杠分隔的相对路径。",
  "Output subdirectory cannot contain “..”.":
    "输出子目录不能包含“..”。",
  "Output subdirectory cannot contain hidden path components.":
    "输出子目录不能包含隐藏路径组件。",
  "The comparisons directory is reserved for evaluations.":
    "comparisons 目录由评测系统专用。",
  [`Use at most ${MAX_LORAS} LoRAs.`]: `最多可使用 ${MAX_LORAS} 个 LoRA。`,
  "Use a safe LoRA library identifier.": "请输入安全的 LoRA 库标识符。",
  [`LoRA strength must be between -${MAX_LORA_STRENGTH} and ${MAX_LORA_STRENGTH}.`]:
    `LoRA 强度必须介于 -${MAX_LORA_STRENGTH} 和 ${MAX_LORA_STRENGTH} 之间。`,
  "Use a valid LoRA prompt trigger.": "请输入有效的 LoRA 提示词触发短语。",
  "ColorMatch requires tiled redraw.": "ColorMatch 需要启用分块重绘。",
  "Blend requires SeedVR2.": "混合需要启用 SeedVR2。",
  "Visual Relay requires CFG 1.": "Visual Relay 要求 CFG 为 1。",
  "Visual Relay does not support negative guidance.":
    "Visual Relay 不支持负向引导。",
  "Visual Relay does not support anatomy review.":
    "Visual Relay 不支持人体结构审查。",
  "Visual Relay does not support tiled redraw.":
    "Visual Relay 不支持分块重绘。",
  "Visual Relay cannot be combined with uploaded Identity Edit references.":
    "Visual Relay 不能与已上传的身份编辑参考图同时使用。",
  "Visual Relay target must not exceed 4,300,000 pixels; use SeedVR2 for larger output.":
    "Visual Relay 目标不能超过 4,300,000 像素；如需更大输出，请使用 SeedVR2。",
  "Structure control is unavailable on this worker.":
    "此工作节点暂不支持结构参考图。",
  "Upload the structure reference again.":
    "请重新上传结构参考图。",
  "Structure control type must be depth.":
    "结构控制类型必须为 depth。",
  "Structure control mode must be Fast or High fidelity.":
    "结构控制模式必须为快速或高保真。",
  "Structure control requires CFG 1.":
    "结构控制要求 CFG 为 1。",
  "Structure control does not support negative guidance.":
    "结构控制不支持负向引导。",
  "Structure control does not support anatomy review.":
    "结构控制不支持人体结构审查。",
  "Structure control does not support tiled redraw.":
    "结构控制不支持分块重绘。",
  "Structure control cannot be combined with Visual Relay.":
    "结构控制不能与 Visual Relay 同时使用。",
  "Structure control cannot be combined with Identity Edit.":
    "结构控制不能与身份编辑同时使用。",
  "Structure-controlled target must not exceed 4,300,000 pixels; use SeedVR2 for larger output.":
    "结构控制目标不能超过 4,300,000 像素；如需更大输出，请使用 SeedVR2。",
  "Style Reference is unavailable on this worker.":
    "此工作节点暂不支持风格参考。",
  "Add one or two Style Reference images.":
    "请添加一张或两张风格参考图。",
  "Upload the Style Reference images again.":
    "请重新上传风格参考图。",
  "A Style Reference image is no longer available; replace or remove it.":
    "一张风格参考图已不可用；请替换或移除。",
  "Style Reference images must be different.":
    "两张风格参考图不能相同。",
  "Style Reference cannot be combined with another image-guidance mode.":
    "风格参考不能与其他图像引导模式同时使用。",
  "Style Reference uses Standard performance and Stable variation.":
    "风格参考使用标准性能与稳定变化。",
  "Style Reference requires exactly 8 base-render steps.":
    "风格参考要求基础渲染严格使用 8 步。",
  "Style Reference requires CFG 1.":
    "风格参考要求 CFG 为 1。",
  "Style Reference supports one character and only LoRAs explicitly marked compatible in the worker catalog.":
    "风格参考支持一个角色，并且仅可同时使用工作节点清单中明确标记为兼容的 LoRA。",
  "Style Reference does not support negative guidance.":
    "风格参考不支持负向引导。",
  "Style Reference does not support anatomy review.":
    "风格参考不支持人体结构审查。",
  "Style Reference does not support tiled redraw.":
    "风格参考不支持分块重绘。",
  "Enter a prompt to generate an image.": "请输入用于生成图像的提示词。",
  [`Prompt must be at most ${MAX_PROMPT_LENGTH.toLocaleString()} characters.`]:
    `提示词最多可包含 ${MAX_PROMPT_LENGTH.toLocaleString()} 个字符。`,
  "Choose a framing.": "请选择画幅。",
  "Dimensions must be greater than zero.": "图像尺寸必须大于零。",
  "Dimensions must be multiples of 8.": "图像尺寸必须是 8 的倍数。",
  [`Dimensions cannot exceed ${MAX_DIMENSION.toLocaleString()} px.`]:
    `图像尺寸不能超过 ${MAX_DIMENSION.toLocaleString()} 像素。`,
  "Base image cannot exceed 16,777,216 pixels.":
    "基础图像不能超过 16,777,216 像素。",
  "Set the number of steps.": "请设置步数。",
  [`Steps must be between ${MIN_COMPOSER_STEPS} and ${MAX_COMPOSER_STEPS}.`]:
    `步数必须介于 ${MIN_COMPOSER_STEPS} 和 ${MAX_COMPOSER_STEPS} 之间。`,
  "Choose a random or fixed seed.": "请选择随机或固定种子。",
  "Seed must be “random” or an unsigned 64-bit integer.":
    "种子必须为“random”或无符号 64 位整数。",
  "Seed must not exceed 18,446,744,073,709,551,615.":
    "种子不能超过 18,446,744,073,709,551,615。",
  "Select a model.": "请选择模型。",
  "Use a checkpoint ID or filename, not a path.":
    "请使用检查点 ID 或文件名，而不是路径。",
  "Negative prompt must be at most 32,768 characters.":
    "负向提示词最多可包含 32,768 个字符。",
  "Set CFG.": "请设置 CFG。",
  "CFG must be greater than zero.": "CFG 必须大于零。",
  "Select a sampler.": "请选择采样器。",
  "Select a scheduler.": "请选择调度器。",
  "Set negative guidance strength.": "请设置负向引导强度。",
  "Negative guidance strength must be between 0 and 1.":
    "负向引导强度必须介于 0 和 1 之间。",
  "Set negative guidance steps.": "请设置负向引导步数。",
  "Negative guidance steps must be between 1 and 100.":
    "负向引导步数必须介于 1 和 100 之间。",
  "CFG must be 1 when negative guidance is enabled.":
    "启用负向引导时，CFG 必须为 1。",
  "Add a negative prompt when negative guidance is enabled.":
    "启用负向引导时，请添加负向提示词。",
  "Visual Relay mode must be off, fast, or fidelity.":
    "Visual Relay 模式必须为 off、fast 或 fidelity。",
  [`Visual Relay source instructions must be at most ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} characters.`]:
    `视觉中继源媒介指令最多可包含 ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} 个字符。`,
  [`Visual Relay target instructions must be at most ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} characters.`]:
    `视觉中继目标媒介指令最多可包含 ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} 个字符。`,
  "Choose PNG, JPEG, or WebP.": "请选择 PNG、JPEG 或 WebP。",
  "Choose a framing before saving reusable settings.":
    "保存可复用设置前，请选择画幅。",
  "Select a model before saving reusable settings.":
    "保存可复用设置前，请选择模型。",
  "Select a sampler before saving reusable settings.":
    "保存可复用设置前，请选择采样器。",
  "Select a scheduler before saving reusable settings.":
    "保存可复用设置前，请选择调度器。",
  "Set CFG before saving reusable settings.":
    "保存可复用设置前，请设置 CFG。",
  "Set guidance strength before saving reusable settings.":
    "保存可复用设置前，请设置引导强度。",
  "Set guidance steps before saving reusable settings.":
    "保存可复用设置前，请设置引导步数。",
};

const ZH_GENERATION_LABELS: Record<string, string> = {
  Width: "宽度",
  Height: "高度",
  Steps: "步数",
  "Tiled redraw upscaler": "分块重绘放大模型",
  "Tiled redraw scale": "分块重绘倍率",
  "Tiled redraw steps": "分块重绘步数",
  "Tiled redraw sampler": "分块重绘采样器",
  "Tiled redraw scheduler": "分块重绘调度器",
  "Tiled redraw denoise": "分块重绘降噪强度",
  "Tiled redraw traversal": "分块重绘遍历方式",
  "Tiled redraw seed": "分块重绘种子",
  "ColorMatch method": "ColorMatch 方法",
  "ColorMatch strength": "ColorMatch 强度",
  "SeedVR2 model": "SeedVR2 模型",
  "SeedVR2 target": "SeedVR2 目标尺寸",
  "SeedVR2 maximum": "SeedVR2 最大尺寸",
  "SeedVR2 color correction": "SeedVR2 色彩校正",
  "SeedVR2 seed": "SeedVR2 种子",
  "Blend upscaler": "混合放大模型",
  "Blend refiner": "混合精修模型",
  "Blend strength": "混合强度",
  "Blend mode": "混合模式",
  "Pipeline preset revision": "流程预设版本",
  CFG: "CFG",
  "Negative guidance strength": "负向引导强度",
  "Negative guidance steps": "负向引导步数",
  "Visual Relay mode": "Visual Relay 模式",
  "Visual Relay source instructions": "视觉中继源媒介指令",
  "Visual Relay target instructions": "视觉中继目标媒介指令",
  "Structure strength": "结构强度",
};

function localizeGenerationError(message: string, locale: Locale): string {
  if (locale !== "zh-CN") return message;
  const exact = ZH_GENERATION_ERRORS[message];
  if (exact) return exact;
  const duplicate = /^(.*) is listed twice\.$/.exec(message);
  if (duplicate) return `${duplicate[1]} 被重复添加。`;
  const patterns: Array<[RegExp, (label: string, value?: string, max?: string) => string]> = [
    [/^(.+) must be a whole number\.$/, (label) => `${label}必须是整数。`],
    [/^(.+) is too large\.$/, (label) => `${label}过大。`],
    [/^(.+) must be a finite number\.$/, (label) => `${label}必须是有限数值。`],
    [/^(.+) is required\.$/, (label) => `${label}为必填项。`],
    [/^(.+) must be a model ID, not a path\.$/, (label) =>
      `${label}必须是模型 ID，不能是路径。`],
    [/^(.+) must be at least (.+)\.$/, (label, value) =>
      `${label}必须至少为 ${value}。`],
    [/^(.+) must be between (.+) and (.+)\.$/, (label, value, max) =>
      `${label}必须介于 ${value} 和 ${max} 之间。`],
    [/^(.+) must be an unsigned integer\.$/, (label) =>
      `${label}必须是无符号整数。`],
  ];
  for (const [pattern, format] of patterns) {
    const match = pattern.exec(message);
    if (match) {
      return format(
        ZH_GENERATION_LABELS[match[1]] ?? match[1],
        match[2],
        match[3],
      );
    }
  }
  return message;
}

export function localizeGenerationErrors(
  errors: GenerationErrors,
  locale: Locale,
): GenerationErrors {
  if (locale !== "zh-CN") return errors;
  return Object.fromEntries(
    Object.entries(errors).map(([field, message]) => [
      field,
      localizeGenerationError(message, locale),
    ]),
  ) as GenerationErrors;
}
