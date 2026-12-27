import type { Locale } from "../../i18n";
import type { GenerationErrors } from "./form";

const ZH_GENERATION_ERRORS: Record<string, string> = {
  "This workflow uses the base model without LoRAs.":
    "此工作流仅使用基础模型，不支持 LoRA。",
  "This workflow uses a fixed CFG.":
    "此工作流使用固定的 CFG。",
  "This workflow does not support negative guidance.":
    "此工作流不支持负向引导。",
  "Style Reference uses the Standard workflow.":
    "风格参考使用标准工作流。",
  "Model upscale cannot be combined with tiled redraw, SeedVR2, or blend.":
    "模型直接放大不能与分块重绘、SeedVR2 或混合同时启用。",
  "Use a relative path with forward slashes.": "请使用以正斜杠分隔的相对路径。",
  "Output subdirectory cannot contain “..”.":
    "输出子目录不能包含“..”。",
  "Output subdirectory cannot contain hidden path components.":
    "输出子目录不能包含隐藏路径组件。",
  "The comparisons directory is reserved for evaluations.":
    "comparisons 目录由评测系统专用。",
  "Use a safe LoRA library identifier.": "请输入安全的 LoRA 库标识符。",
  "Use valid LoRA prompt triggers.": "请输入有效的 LoRA 提示词触发短语。",
  "ColorMatch requires tiled redraw.": "ColorMatch 需要启用分块重绘。",
  "Blend requires SeedVR2.": "混合需要启用 SeedVR2。",
  "Visual Relay requires CFG 1.": "Visual Relay 要求 CFG 为 1。",
  "Visual Relay does not support negative guidance.":
    "Visual Relay 不支持负向引导。",
  "Visual Relay does not support tiled redraw.":
    "Visual Relay 不支持分块重绘。",
  "Visual Relay cannot be combined with uploaded Identity Edit references.":
    "Visual Relay 不能与已上传的身份编辑参考图同时使用。",
  "Structure control is unavailable on this worker.":
    "此工作节点暂不支持结构参考图。",
  "Upload the structure reference again.":
    "请重新上传结构参考图。",
  "Choose a structure control mode this model offers.":
    "请选择该模型提供的结构控制模式。",
  "Structure control requires CFG 1.":
    "结构控制要求 CFG 为 1。",
  "Structure control does not support negative guidance.":
    "结构控制不支持负向引导。",
  "Structure control does not support tiled redraw.":
    "结构控制不支持分块重绘。",
  "Structure control cannot be combined with Visual Relay.":
    "结构控制不能与 Visual Relay 同时使用。",
  "Structure control cannot be combined with Identity Edit.":
    "结构控制不能与身份编辑同时使用。",
  "Style Reference is unavailable on this worker.":
    "此工作节点暂不支持风格参考。",
  "Add a Style Reference image.":
    "请添加风格参考图。",
  "Too many Style Reference images for the selected model.":
    "风格参考图数量超出所选模型的上限。",
  "Upload the Style Reference images again.":
    "请重新上传风格参考图。",
  "A Style Reference image is no longer available; replace or remove it.":
    "一张风格参考图已不可用；请替换或移除。",
  "Style Reference images must be different.":
    "两张风格参考图不能相同。",
  "Style Reference cannot be combined with another image-guidance mode.":
    "风格参考不能与其他图像引导模式同时使用。",
  "Style Reference supports one character and only LoRAs explicitly marked compatible in the worker catalog.":
    "风格参考支持一个角色，并且仅可同时使用工作节点清单中明确标记为兼容的 LoRA。",
  "Style Reference does not support negative guidance.":
    "风格参考不支持负向引导。",
  "Style Reference does not support tiled redraw.":
    "风格参考不支持分块重绘。",
  "Enter a prompt to generate an image.": "请输入用于生成图像的提示词。",
  "Choose a framing.": "请选择画幅。",
  "Dimensions must be greater than zero.": "图像尺寸必须大于零。",
  "Set the number of steps.": "请设置步数。",
  "Choose a random or fixed seed.": "请选择随机或固定种子。",
  "Seed must be “random” or an unsigned integer.":
    "种子必须为“random”或无符号整数。",
  "Select a model.": "请选择模型。",
  "Use a checkpoint ID or filename, not a path.":
    "请使用检查点 ID 或文件名，而不是路径。",
  "Set CFG.": "请设置 CFG。",
  "CFG must be greater than zero.": "CFG 必须大于零。",
  "Select a sampler.": "请选择采样器。",
  "Select a scheduler.": "请选择调度器。",
  "Set negative guidance strength.": "请设置负向引导强度。",
  "Set negative guidance steps.": "请设置负向引导步数。",
  "Set prompt adherence strength.": "请设置提示词遵循强度。",
  "Add a negative prompt when negative guidance is enabled.":
    "启用负向引导时，请添加负向提示词。",
  "Choose a Visual Relay mode.":
    "请选择 Visual Relay 模式。",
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
  "Choose a workflow the selected model offers.":
    "请选择所选模型支持的工作流。",
  "Choose a supported restoration mode.":
    "请选择支持的修复模式。",
  "This model does not offer structure control.":
    "所选模型不支持结构控制。",
  "This model does not offer Style Reference.":
    "所选模型不支持风格参考。",
  "This model does not support this edit mode.":
    "所选模型不支持此编辑模式。",
  "Upload a source image before editing.":
    "开始编辑前请先上传源图。",
  "This edit mode requires a mask.":
    "此编辑模式需要提供蒙版。",
  "Image editing cannot be combined with other reference modes.":
    "图像编辑不能与其他参考模式同时使用。",
  "LoRA trigger_disabled must be a boolean.":
    "LoRA 触发词开关必须是布尔值。",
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
  "Tiled redraw CFG": "分块重绘 CFG",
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
  "Direct upscaler": "直接放大模型",
  "Model upscale target": "模型放大目标尺寸",
  "Pipeline preset revision": "流程预设版本",
  CFG: "CFG",
  "Negative guidance strength": "负向引导强度",
  "Negative guidance steps": "负向引导步数",
  "Prompt adherence": "提示词遵循强度",
  "Restoration strength": "修复强度",
  "Final cleanup strength": "最终清理强度",
  "Edit strength": "编辑强度",
  "DLSS 5 intensity": "DLSS 5 强度",
  "DLSS 5 position": "DLSS 5 处理顺序",
  "Output format": "输出格式",
  "Reference resolution": "参考尺寸",
  "Visual Relay mode": "Visual Relay 模式",
  "Visual Relay source instructions": "视觉中继源媒介指令",
  "Visual Relay target instructions": "视觉中继目标媒介指令",
  "Structure strength": "结构强度",
  "LoRA strength": "LoRA 强度",
};

/** Messages that carry a bound the service or the selected model publishes. */
const ZH_BOUNDED_ERRORS: Array<[RegExp, (...values: string[]) => string]> = [
  [/^Use at most (.+) LoRAs\.$/, (count) => `最多可使用 ${count} 个 LoRA。`],
  [/^Output subdirectory must be at most (.+) characters\.$/, (count) =>
    `输出子目录最多可包含 ${count} 个字符。`],
  [/^DLSS 5 needs at least (.+) pixels on each input side\.$/, (pixels) =>
    `DLSS 5 要求输入图像的每一边至少为 ${pixels} 像素。`],
  [/^Reference resolution must be (.+) or a multiple of (.+) up to (.+)\.$/, (none, multiple, max) =>
    `参考尺寸必须为 ${none}，或不超过 ${max} 的 ${multiple} 的倍数。`],
  [/^Prompt must be at most (.+) characters\.$/, (count) =>
    `提示词最多可包含 ${count} 个字符。`],
  [/^Negative prompt must be at most (.+) characters\.$/, (count) =>
    `负向提示词最多可包含 ${count} 个字符。`],
  [/^Custom prefix must be at most (.+) characters\.$/, (count) =>
    `自定义前缀最多可包含 ${count} 个字符。`],
  [/^Visual Relay source instructions must be at most (.+) characters\.$/, (count) =>
    `视觉中继源媒介指令最多可包含 ${count} 个字符。`],
  [/^Visual Relay target instructions must be at most (.+) characters\.$/, (count) =>
    `视觉中继目标媒介指令最多可包含 ${count} 个字符。`],
  [/^Visual Relay target must not exceed (.+) pixels; use SeedVR2 for larger output\.$/, (pixels) =>
    `Visual Relay 目标不能超过 ${pixels} 像素；如需更大输出，请使用 SeedVR2。`],
  [/^Structure-controlled target must not exceed (.+) pixels; use SeedVR2 for larger output\.$/, (pixels) =>
    `结构控制目标不能超过 ${pixels} 像素；如需更大输出，请使用 SeedVR2。`],
  [/^(.+) cannot render this canvas above (.+) pixels; use SeedVR2 for larger output\.$/, (model, pixels) =>
    `${model} 在此模式下的画布不能超过 ${pixels} 像素；如需更大输出，请使用 SeedVR2。`],
  [/^(.+) dimensions must be multiples of (.+)\.$/, (model, multiple) =>
    `${model} 的图像尺寸必须是 ${multiple} 的倍数。`],
  [/^(.+) dimensions must be at least (.+) px\.$/, (model, size) =>
    `${model} 的图像尺寸不能小于 ${size} 像素。`],
  [/^(.+) dimensions cannot exceed (.+) px\.$/, (model, size) =>
    `${model} 的图像尺寸不能超过 ${size} 像素。`],
  [/^(.+) canvas cannot exceed (.+) pixels\.$/, (model, pixels) =>
    `${model} 的画布不能超过 ${pixels} 像素。`],
  [/^(.+) aspect ratio must be at most (.+)\.$/, (model, ratio) =>
    `${model} 的宽高比不能超过 ${ratio}。`],
  [/^(.+) does not support this feature\.$/, (model) =>
    `${model} 不支持此功能。`],
  [/^(.+) does not support a separate decode VAE\.$/, (model) =>
    `${model} 不支持独立解码 VAE。`],
  [/^(.+) does not support this decode VAE\.$/, (model) =>
    `${model} 不支持此解码 VAE。`],
  [/^(.+) requires CFG 1\.$/, (model) =>
    `${model} 要求 CFG 为 1。`],
  [/^(.+) contains a duplicate prompt trigger\.$/, (name) =>
    `${name} 包含重复的提示词触发短语。`],
  [/^This model supports at most (.+) edit reference image\(s\)\.$/, (max) =>
    `所选模型最多支持 ${max} 张编辑参考图。`],
];

function localizeGenerationError(message: string, locale: Locale): string {
  if (locale !== "zh-CN") return message;
  const exact = ZH_GENERATION_ERRORS[message];
  if (exact) return exact;
  for (const [pattern, format] of ZH_BOUNDED_ERRORS) {
    const match = pattern.exec(message);
    if (match) return format(...match.slice(1));
  }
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
    [/^(.+) must be one of: (.+)\.$/, (label, choices) =>
      `${label}必须是以下之一：${choices}。`],
    [/^Style Reference requires exactly (\d+) base-render steps\.$/, (steps) =>
      `风格参考要求基础渲染严格使用 ${steps} 步。`],
    [/^Style Reference requires CFG (.+)\.$/, (cfg) =>
      `风格参考要求 CFG 为 ${cfg}。`],
    [/^Seed must not exceed (.+)\.$/, (max) =>
      `种子不能超过 ${max}。`],
    [/^CFG must be (.+) when negative guidance is enabled\.$/, (cfg) =>
      `启用负向引导时，CFG 必须为 ${cfg}。`],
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
