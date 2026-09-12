import {
  BookmarkPlus,
  Check,
  CircleAlert,
  Dices,
  Ellipsis,
  ImagePlus,
  Info,
  LoaderCircle,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  memo,
  type ClipboardEvent,
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  ImageDescriptionPanel,
  type ImageDescriptionSession,
} from "../components/ImageDescriptionPanel";
import { Modal } from "../components/Modal";
import { Select } from "../components/Select";
import { SettingsSection } from "../components/SettingsSection";
import { Tooltip } from "../components/Tooltip";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import type { NotificationInput } from "../hooks/useNotifications";
import { useI18n, type Locale, type Translate } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";
import { clipboardImage, descriptionImageError } from "../lib/imageDescription";
import {
  DEFAULT_COMPOSER_STEPS,
  INITIAL_GENERATION_FORM,
  MAX_COMPOSER_STEPS,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MAX_VISUAL_RELAY_PREFIX_LENGTH,
  MIN_COMPOSER_STEPS,
  OUTPUT_FORMATS,
  VISUAL_RELAY_MODES,
  SCHEDULERS,
  SAMPLERS,
  clampSteps,
  expectedOutputSize,
  generationFormFromEnhancement,
  type GenerationErrors,
  type GenerationDraft,
  type GenerationField,
  type GenerationFormValues,
  type PendingGenerationRemix,
  validateGenerationForm,
  validateGenerationSettings,
} from "../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  GenerationDefaults,
  Recipe,
  RecipeDraft,
  Job,
  LoraCollectionItem,
  LoraSelection,
  VisualRelayPresetOption,
  VisualRelayMode,
  ServiceStatus,
  SizePresetOption,
} from "../types/api";

type ComposerTextParams = Record<string, string | number>;

const ZH_COMPOSER_TEXT: Record<string, string> = {
  "About {label}": "关于{label}",
  Optional: "可选",
  "Neutral 0": "中性 0",
  "Off 0": "关闭 0",
  "Automatic prompt trigger": "自动提示词触发短语",
  "Choose one required prompt trigger": "请选择一个必需的提示词触发短语",
  "Optional trigger": "可选触发短语",
  "Optional triggers": "可选触发短语",
  "Automatic LoRA triggers": "自动 LoRA 触发词",
  "These prefixes are added only when you generate. Your prompt stays unchanged.":
    "这些前缀只在生成时添加；你输入的提示词保持不变。",
  "Required trigger": "必需触发词",
  "Available triggers": "可选触发词",
  "Enable {trigger}": "启用触发词 {trigger}",
  "Disable {trigger}": "停用触发词 {trigger}",
  "Trigger: {trigger}": "触发短语：{trigger}",
  "Concept trigger required": "需要选择概念触发短语",
  Other: "其他",
  "Could not load {surface} configuration: {error}":
    "无法加载{surface}配置：{error}",
  "Could not load recipes": "无法加载配方",
  "Recipe saved": "配方已保存",
  "Recipe updated": "配方已更新",
  "Could not update recipe": "无法更新配方",
  "Recipe deleted": "配方已删除",
  "Could not delete recipe": "无法删除配方",
  "Default recipe changed": "默认配方已更改",
  "Could not change default recipe": "无法更改默认配方",
  "Queued for generation": "已加入生成队列",
  "Could not queue that prompt": "无法将该提示词加入队列",
  "The local service is unreachable. Prompts cannot be queued right now.":
    "无法连接本地服务，目前不能提交生成任务。",
  "The service is not ready yet. Prompts will queue until it recovers.":
    "服务尚未就绪；任务会先进入队列并等待服务恢复。",
  "8 is the tuned default for this pipeline.": "8 步是此流程调优后的默认值。",
  "Fewer steps render sooner with looser detail.":
    "减少步数可更快渲染，但细节会更宽松。",
  "More steps sharpen detail and take longer.":
    "增加步数可强化细节，但耗时更长。",
  "{width} × {height} · the long side is always 2048.":
    "{width} × {height} · 长边固定为 2048。",
  "{width} × {height} · carried over from a remix.":
    "{width} × {height} · 从再创作设置中保留。",
  "Pick a framing; the long side is always 2048.":
    "请选择画幅；长边固定为 2048。",
  Custom: "自定义",
  "{count} checkpoint in the model library.": "模型库中有 {count} 个检查点。",
  "{count} checkpoints in the model library.": "模型库中有 {count} 个检查点。",
  "Filename or model ID only; paths are not accepted.":
    "只能使用文件名或模型 ID，不接受路径。",
  "Adapter stack full at {count}.": "适配器堆栈已达到 {count} 个上限。",
  "Selected visual styles are blended after character controls.":
    "所选视觉风格会在角色控制之后混合。",
  "Custom controls": "自定义控制",
  "No character": "无角色",
  "Select one named character. Strength is tuned by the collection.":
    "选择一个具名角色；强度由该集合调优。",
  "Base image": "基础图像",
  "{count} control": "{count} 个控制",
  "{count} controls": "{count} 个控制",
  "Base model": "基础模型",
  "{count} style": "{count} 个风格",
  "{count} styles": "{count} 个风格",
  "Loading guidance": "正在加载引导设置",
  "Negative guidance {strength}": "负向引导 {strength}",
  "Negative guidance off": "负向引导已关闭",
  "Prompt set": "已设置提示词",
  "No negative prompt": "无负向提示词",
  "Review on": "审查已开启",
  "Review off": "审查已关闭",
  "Cleanup on": "清理已开启",
  "Cleanup off": "清理已关闭",
  "Tonal balance on": "中性色阶已开启",
  "Tonal balance off": "中性色阶已关闭",
  "Base only": "仅基础生成",
  Off: "关闭",
  On: "开启",
  Studio: "创作",
  "Generation recipes": "生成配方",
  Recipe: "配方",
  "Choose recipe": "选择配方",
  "Saved recipe": "已保存配方",
  "Built-in recovery point": "内置恢复点",
  Original: "初始配方",
  Default: "默认",
  Modified: "已修改",
  Temporary: "临时配置",
  "Discard changes": "放弃修改",
  "Discard temporary settings": "放弃临时设置",
  "Save changes": "保存修改",
  "Save changes to {name} before switching to {target}?":
    "切换到 {target} 前，是否保存对 {name} 的修改？",
  "Save temporary settings before switching to {target}?":
    "切换到 {target} 前，是否保存当前临时配置？",
  "Unsaved recipe changes": "未保存的配方修改",
  "Save a copy before switching": "切换前另存副本",
  "Close recipe switch dialog": "关闭配方切换对话框",
  Back: "返回",
  "Save & switch": "保存并切换",
  "Save copy & switch": "另存并切换",
  "Discard & switch": "放弃并切换",
  "Delete {name}?": "删除 {name}？",
  "Delete recipe": "删除配方",
  "This removes the saved recipe. Current settings and prompt will stay on the canvas.":
    "这会移除已保存的配方；当前设置和提示词会保留在画布中。",
  "Set default recipe": "设置默认配方",
  "Close recipe dialog": "关闭配方对话框",
  Delete: "删除",
  Cancel: "取消",
  "Use {name} for new renders?": "将 {name} 用于新的渲染任务？",
  "Set default": "设为默认",
  "Save as": "另存为",
  "Save as new recipe": "另存为新配方",
  "Duplicate recipe": "复制配方",
  "More recipe actions": "更多配方操作",
  "Close recipe editor": "关闭配方编辑器",
  "{name} copy": "{name} 副本",
  "Set as default": "设为默认",
  "Delete {name}": "删除 {name}",
  "Save recipe": "保存配方",
  "Recipe name": "配方名称",
  Description: "说明",
  "Saving…": "正在保存…",
  "Description (optional)": "说明（可选）",
  "Remixing {name}": "正在再创作 {name}",
  Prompt: "提示词",
  "Describing…": "正在描述…",
  "Describe image": "描述图像",
  "Describe the portrait, clothing, lighting, and scene...":
    "描述人像、服装、光照和场景…",
  "A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence...":
    "电影感编辑人像，柔和窗光，富有质感的面料，从容自信…",
  "Review the highlighted fields before generating.": "生成前请检查高亮字段。",
  "Submitting…": "正在提交…",
  Generate: "生成",
  "Generation settings": "生成设置",
  "Generation setup": "生成设置",
  "Collapse all": "全部收起",
  "Expand all": "全部展开",
  Image: "图像",
  Framing: "画幅",
  "Framing & upscale": "画幅与放大",
  "Choose framing": "选择画幅",
  "This service does not publish framings; the configured size is used.":
    "此服务未提供画幅选项，将使用已配置的尺寸。",
  Model: "模型",
  "Service checkpoint": "服务检查点",
  "Loading checkpoints…": "正在加载检查点…",
  Character: "角色",
  "Human controls": "人物控制",
  "Show all": "显示全部",
  "Extreme range": "极限范围",
  "No controls": "无控制",
  Style: "风格",
  "Style stack": "风格堆栈",
  "No visual style — the base checkpoint renders on its own.":
    "未选择视觉风格，将仅使用基础检查点渲染。",
  "Remove {label}": "移除{label}",
  "Automatic prompt trigger:": "自动提示词触发短语：",
  "Prompt concept": "提示词概念",
  "Prompt concept for {label}": "{label} 的提示词概念",
  "{label} strength": "{label}强度",
  "Add a style": "添加风格",
  "Add a style…": "添加风格…",
  Sampling: "采样",
  "{count} steps": "{count} 步",
  loading: "加载中",
  Sampler: "采样器",
  Scheduler: "调度器",
  "Base steps": "基础步数",
  "Faster · Finer": "更快 · 更精细",
  "Seed {seed} restored from the source.": "已从来源恢复种子 {seed}。",
  Randomize: "改为随机",
  "Negative prompt": "负向提示词",
  "What to steer away from, and how hard. The prompt is only applied when CFG is above 1 or negative guidance has a strength.":
    "设置需要避开的内容及引导强度。仅当 CFG 大于 1 或负向引导强度大于零时应用。",
  "About negative prompting": "关于负向提示词",
  "Artifacts, text, blur": "伪影、文字、模糊",
  "Must be 1 when negative guidance is enabled.": "启用负向引导时必须为 1。",
  Required: "必填",
  Strength: "强度",
  "Negative guidance strength, 0–1. Values above zero require a negative prompt.":
    "负向引导强度范围为 0–1；大于零时需要负向提示词。",
  "Range 0–1. Values above zero require a negative prompt.":
    "范围为 0–1；大于零时需要负向提示词。",
  "Lead steps": "前导步数",
  "How many leading sampling steps evaluate negative guidance.":
    "使用负向引导的前导采样步数。",
  "Delivery & safety": "交付与安全",
  "Anatomy review": "人体结构审查",
  "Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken.":
    "使用视觉模型检查基础渲染；发现明显人体结构错误时会更换种子重试或中止。",
  "Visual Relay": "视觉中继",
  "Translates a generated flat/illustrated intermediate into the profile's target medium.":
    "将生成的扁平/插画中间结果转译为当前配置的目标媒介。",
  "Generate the requested image directly.":
    "直接生成所请求的图像。",
  "Faster, using grounded reference + Depth.":
    "更快，使用 grounded reference + Depth。",
  "Slower, adding Identity + 1024 clean-latent.":
    "更慢，增加 Identity + 1024 clean-latent。",
  "Source medium": "源媒介",
  "Target medium": "目标媒介",
  "Source instructions": "源媒介指令",
  "Target instructions": "目标媒介指令",
  "The first stage generates this intermediate medium. Editing the instructions switches the preset to Custom.":
    "第一阶段生成此中间媒介；编辑指令会自动切换为“自定义”。",
  "The second stage translates the intermediate into this medium. Editing the instructions switches the preset to Custom.":
    "第二阶段将中间结果转译为此媒介；编辑指令会自动切换为“自定义”。",
  "Use an exact built-in source template": "使用精确的内置源媒介模板",
  "Use an exact built-in target template": "使用精确的内置目标媒介模板",
  "Write custom source-medium instructions": "编写自定义源媒介指令",
  "Write custom target-medium instructions": "编写自定义目标媒介指令",
  "Editorial caricature": "编辑讽刺画",
  "Bold flat shapes and exaggerated anatomy for strong pose transfer.":
    "使用醒目的平面造型和夸张人体结构，增强姿势传递。",
  "Graphic novel": "图像小说",
  "Inked contours, readable silhouettes, and expressive panel staging.":
    "墨线轮廓、清晰剪影和富有表现力的分镜调度。",
  "Animation keyframe": "动画关键帧",
  "Clean animated shapes with expressive poses and coherent staging.":
    "干净的动画造型、富有表现力的姿势和连贯的场景调度。",
  "Cinematic photograph": "电影感摄影",
  "Realistic live-action rendering while preserving the source geometry.":
    "在保留源图几何结构的同时生成写实真人画面。",
  "Cinematic 3D": "电影感 3D",
  "Physically based 3D character rendering with dimensional lighting.":
    "使用物理材质与立体光照生成 3D 角色画面。",
  "Editorial illustration": "编辑插画",
  "Refined print-ready illustration with dimensional color and linework.":
    "使用立体色彩和精细线稿生成可印刷插画。",
  "Final cleanup": "最终画面清理",
  "Cleanup strength": "清理强度",
  "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.":
    "抑制平坦区域中的低对比度杂纹，同时保护发丝、五官、衣料和结构边缘。",
  "0.4 is validated for 4096-pixel output; stronger values may soften fine textures.":
    "0.4 已通过 4096 像素输出验证；更高数值可能软化细微纹理。",
  "Storage format": "存储格式",
  "Neutral tonal range": "中性色阶",
  "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.":
    "保留图像色彩，同时保守校正整体偏色，并将感知端点映射到深黑与真白。",
  "Pipeline preset": "流程预设",
  "Selects a complete built-in enhancement flow.": "选择一套完整的内置增强流程。",
  "Matches tiled-redraw color back to the base render. It is unavailable when tiled redraw is disabled.":
    "将分块重绘后的色彩匹配回基础图；未启用分块重绘时此选项不可用。",
  "Final image: {width} × {height}": "最终图像：{width} × {height}",
  "{percent}% conventional detail": "{percent}% 常规细节",
  "Copies a versioned fixed-order enhancement configuration. Editing any stage changes the selection to Custom.":
    "复制带版本、顺序固定的增强配置；编辑任一阶段后将切换为自定义。",
  "Stage settings differ from every preset": "阶段设置与所有预设均不同",
  "Tiled redraw": "分块重绘",
  "Native tiled redraw. It runs before SeedVR2.":
    "原生分块重绘，在 SeedVR2 之前运行。",
  "Tiled redraw settings": "分块重绘设置",
  Upscaler: "放大模型",
  Scale: "倍率",
  Steps: "步数",
  Denoise: "降噪",
  Traversal: "遍历方式",
  "Color method": "色彩方法",
  "Color strength": "色彩强度",
  "SeedVR2 settings": "SeedVR2 设置",
  Checkpoint: "检查点",
  Target: "目标尺寸",
  "Long-edge cap": "长边上限",
  "Color correction": "色彩校正",
  Blend: "混合",
  "Final blend": "最终混合",
  "Blends a conventional model upscale into SeedVR2 output.":
    "将常规模型放大结果混合到 SeedVR2 输出中。",
  Refiner: "精修模型",
  "No refiner": "无精修模型",
  Mode: "模式",
  None: "无",
  "Return the base render without enhancement": "直接返回基础渲染，不进行增强",
  "Upscale the base render with SeedVR2": "使用 SeedVR2 放大基础渲染",
  "SeedVR2 + Blend": "SeedVR2 + 混合",
  "Upscale with SeedVR2, then blend conventional detail":
    "先用 SeedVR2 放大，再混合常规细节",
  "Use the native tiled redraw stage": "使用原生分块重绘阶段",
  "Redraw fine detail while preserving the framing":
    "在保留画幅的同时重绘精细细节",
  "Maximum detail": "最高细节",
  "Apply the complete high-detail enhancement flow":
    "应用完整的高细节增强流程",
  "2x tiled redraw, then ColorMatch": "2 倍分块重绘，然后执行 ColorMatch",
  "Tiled redraw, ColorMatch, SeedVR2, then conventional blend":
    "依次执行分块重绘、ColorMatch、SeedVR2 和常规混合",
};

function composerText(
  locale: Locale,
  key: string,
  params: ComposerTextParams = {},
): string {
  const recipe = locale === "zh-CN" ? (ZH_COMPOSER_TEXT[key] ?? key) : key;
  return Object.entries(params).reduce(
    (message, [name, value]) => message.replaceAll(`{${name}}`, String(value)),
    recipe,
  );
}

function fallbackVisualRelayLabel(mode: VisualRelayMode): string {
  switch (mode) {
    case "off":
      return "Off";
    case "fast":
      return "Fast";
    case "fidelity":
      return "Fidelity";
  }
}

function visualRelayDescription(
  locale: Locale,
  mode: VisualRelayMode,
): string {
  switch (mode) {
    case "off":
      return composerText(locale, "Generate the requested image directly.");
    case "fast":
      return composerText(locale, "Faster, using grounded reference + Depth.");
    case "fidelity":
      return composerText(
        locale,
        "Slower, adding Identity + 1024 clean-latent.",
      );
  }
}

function visualRelayHint(locale: Locale): string {
  return composerText(
    locale,
    "Translates a generated flat/illustrated intermediate into the profile's target medium.",
  );
}

function composeVisualRelayModes(
  locale: Locale,
  options: ComposerChoiceOption<VisualRelayMode>[] | undefined,
): ComposerChoiceOption<VisualRelayMode>[] {
  const provided = new Map(
    (options ?? [])
      .filter((option) => VISUAL_RELAY_MODES.includes(option.id))
      .map((option) => [option.id, option] as const),
  );
  return VISUAL_RELAY_MODES
    .filter((mode) => mode === "off" || provided.get(mode)?.available !== false)
    .map((mode) => ({
      id: mode,
      label:
        provided.get(mode)?.label.trim() || fallbackVisualRelayLabel(mode),
      native_label: provided.get(mode)?.native_label,
      description: visualRelayDescription(locale, mode),
      available: provided.get(mode)?.available,
    }));
}

function normalizeVisualRelayMode(value: unknown): VisualRelayMode {
  return typeof value === "string" &&
      (VISUAL_RELAY_MODES as readonly string[]).includes(value)
    ? value as VisualRelayMode
    : "off";
}

function matchingVisualRelayPreset(
  prefix: string,
  presets: VisualRelayPresetOption[] | undefined,
): string {
  return presets?.find((preset) => preset.prefix === prefix.trim())?.id ??
    "custom";
}

function restoreVisualRelayPresetSelections(
  values: Partial<GenerationFormValues>,
  presets: ComposerOptions["visual_relay_presets"],
): Partial<GenerationFormValues> {
  const restored = { ...values };
  if (typeof values.visualRelaySourcePrefix === "string") {
    restored.visualRelaySourcePreset = matchingVisualRelayPreset(
      values.visualRelaySourcePrefix,
      presets?.source,
    );
  }
  if (typeof values.visualRelayTargetPrefix === "string") {
    restored.visualRelayTargetPreset = matchingVisualRelayPreset(
      values.visualRelayTargetPrefix,
      presets?.target,
    );
  }
  return restored;
}

function localizedLoraItem(
  item: LoraCollectionItem,
  locale: Locale,
  inheritedGuidance?: string,
): LoraCollectionItem {
  const translation = item.translations?.[locale];
  return {
    ...item,
    label: translation?.label ?? item.label,
    description: translation?.description ?? item.description,
    category: translation?.category ?? item.category,
    low_label: translation?.low_label ?? item.low_label,
    high_label: translation?.high_label ?? item.high_label,
    guidance: translation?.guidance ?? inheritedGuidance ?? item.guidance,
  };
}

function localizedImageError(
  error: string | null,
  t: Translate,
): string | null {
  if (
    error === "Choose a PNG, JPEG, or WebP image." ||
    error === "The selected image is empty." ||
    error === "Choose an image no larger than 20 MB."
  ) {
    return t(error);
  }
  return error;
}

interface CreateViewProps {
  status: ServiceStatus | null;
  statusError: unknown;
  draft?: GenerationDraft | null;
  onDraftChange?: (draft: GenerationDraft) => void;
  onDraftFlush?: () => void;
  remix?: PendingGenerationRemix | null;
  onRemixHandled?: (token: number) => void;
  onAccepted: (job: Job) => void;
  onNotify: (input: NotificationInput) => void;
}

interface FieldProps {
  id: string;
  label: string;
  error?: string;
  hint?: string;
  optional?: boolean;
  /** Put the label beside the control instead of above it, so short controls
   * share one baseline and cost a single row of rail. */
  inline?: boolean;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

/** Pixels remain internal while still providing a stable value for the ratio
 * selector and off-catalogue remixes. */
function sizeKey(width: number | string, height: number | string) {
  return `${width}x${height}`;
}

function matchingSize(
  sizes: SizePresetOption[],
  width: string,
  height: string,
): SizePresetOption | null {
  return (
    sizes.find(
      (preset) =>
        String(preset.width) === width && String(preset.height) === height,
    ) ?? null
  );
}

function remapFraming(
  values: GenerationFormValues,
  fromSizes: SizePresetOption[],
  toSizes: SizePresetOption[],
): GenerationFormValues {
  if (
    matchingSize(toSizes, values.width, values.height) ||
    toSizes.length === 0
  ) {
    return values;
  }
  const ratio = matchingSize(fromSizes, values.width, values.height)?.ratio;
  const target =
    toSizes.find((preset) => preset.ratio === ratio) ??
    toSizes.find((preset) => preset.ratio === "1:1") ??
    toSizes[0];
  return {
    ...values,
    width: String(target.width),
    height: String(target.height),
  };
}

/** Service defaults become concrete field values so nothing reads "Default". */
function formFromDefaults(
  current: GenerationFormValues,
  defaults: GenerationDefaults,
): GenerationFormValues {
  const params = defaults.params;
  const sourcePrefix =
    params.visual_relay_source_prefix ??
    current.visualRelaySourcePrefix;
  const targetPrefix =
    params.visual_relay_target_prefix ??
    current.visualRelayTargetPrefix;
  return {
    ...current,
    prompt: defaults.prompt,
    width: String(params.width),
    height: String(params.height),
    seed: String(params.seed),
    // The slider cannot represent a service default outside its band, so the
    // form clamps rather than carrying a value it cannot show or submit.
    steps: String(clampSteps(params.steps)),
    model: params.model,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    finalCleanup: params.final_cleanup ?? false,
    finalCleanupStrength: String(params.final_cleanup_strength ?? 0.4),
    tonalBalance: params.tonal_balance ?? false,
    visualRelayMode: normalizeVisualRelayMode(
      params.visual_relay_mode,
    ),
    visualRelaySourcePreset: matchingVisualRelayPreset(
      sourcePrefix,
      defaults.options.visual_relay_presets?.source,
    ),
    visualRelaySourcePrefix: sourcePrefix,
    visualRelayTargetPreset: matchingVisualRelayPreset(
      targetPrefix,
      defaults.options.visual_relay_presets?.target,
    ),
    visualRelayTargetPrefix: targetPrefix,
    outputSubdir: defaults.output.subdir,
    outputFormat: defaults.output.format,
    loras: params.loras,
    ...(defaults.enhancement
      ? generationFormFromEnhancement(defaults.enhancement)
      : {}),
  };
}

function formFromRecipe(
  current: GenerationFormValues,
  recipe: Recipe,
  presets?: ComposerOptions["visual_relay_presets"],
): GenerationFormValues {
  const params = recipe.params;
  const sourcePrefix =
    params.visual_relay_source_prefix ??
    current.visualRelaySourcePrefix;
  const targetPrefix =
    params.visual_relay_target_prefix ??
    current.visualRelayTargetPrefix;
  return {
    ...current,
    width: String(params.width),
    height: String(params.height),
    steps: String(clampSteps(params.steps)),
    seed: String(params.seed),
    model: params.model,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    finalCleanup: params.final_cleanup ?? false,
    finalCleanupStrength: String(params.final_cleanup_strength ?? 0.4),
    tonalBalance: params.tonal_balance ?? false,
    visualRelayMode: normalizeVisualRelayMode(
      params.visual_relay_mode,
    ),
    visualRelaySourcePreset: matchingVisualRelayPreset(
      sourcePrefix,
      presets?.source,
    ),
    visualRelaySourcePrefix: sourcePrefix,
    visualRelayTargetPreset: matchingVisualRelayPreset(
      targetPrefix,
      presets?.target,
    ),
    visualRelayTargetPrefix: targetPrefix,
    outputSubdir: recipe.output.subdir,
    outputFormat: recipe.output.format ?? current.outputFormat,
    loras: params.loras,
    ...(recipe.enhancement
      ? generationFormFromEnhancement(recipe.enhancement)
      : {}),
  };
}

function recipeFormSnapshot(values: GenerationFormValues): string {
  return JSON.stringify({ ...values, prompt: "" });
}

const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";
const SETTINGS_GROUPS = [
  "upscale",
  "model",
  "sampling",
  "style",
  "image",
  "character",
  "human",
  "negative",
  "delivery",
] as const;
type SettingsGroup = (typeof SETTINGS_GROUPS)[number];

const SETTINGS_FIELDS: Record<SettingsGroup, readonly GenerationField[]> = {
  model: ["model"],
  character: ["loras"],
  human: ["loras"],
  image: ["loras"],
  style: ["loras"],
  negative: [
    "negativePrompt",
    "negativeGuidanceStrength",
    "negativeGuidanceSteps",
  ],
  sampling: ["steps", "sampler", "scheduler", "cfg"],
  delivery: [
    "anatomyReview",
    "finalCleanup",
    "finalCleanupStrength",
    "tonalBalance",
    "outputSubdir",
    "outputFormat",
  ],
  upscale: [
    "dimensions",
    "width",
    "height",
    "visualRelayMode",
    "visualRelaySourcePreset",
    "visualRelaySourcePrefix",
    "visualRelayTargetPreset",
    "visualRelayTargetPrefix",
    "enhancementPreset",
    "enhancementRevision",
    "tiledRedrawEnabled",
    "tiledRedrawUpscaleModel",
    "tiledRedrawUpscaleBy",
    "tiledRedrawSteps",
    "tiledRedrawSampler",
    "tiledRedrawScheduler",
    "tiledRedrawDenoise",
    "tiledRedrawTraversal",
    "colorMatchEnabled",
    "colorMatchMethod",
    "colorMatchStrength",
    "seedvr2Enabled",
    "seedvr2Model",
    "seedvr2Resolution",
    "seedvr2MaxResolution",
    "seedvr2ColorCorrection",
  ],
};

function Field({
  id,
  label,
  error,
  hint,
  optional = false,
  inline = false,
  action,
  children,
  className = "",
}: FieldProps) {
  const { locale } = useI18n();
  const c = (key: string, params?: ComposerTextParams) =>
    composerText(locale, key, params);
  return (
    <div
      className={`field ${inline ? "field--inline" : ""} ${
        error ? "field--error" : ""
      } ${className}`}
    >
      <div className="field__label-row">
        <span className="field__label">
          <label htmlFor={id}>{label}</label>
          {hint && (
            <Tooltip label={hint} placement="top">
              <button
                type="button"
                className="field__info"
                aria-label={c("About {label}", { label })}
              >
                <Info size={13} aria-hidden="true" />
              </button>
            </Tooltip>
          )}
        </span>
        {action ?? (optional && !inline && <span>{c("Optional")}</span>)}
      </div>
      {children}
      {/* Errors have to be seen, but a standing line of hint prose under every
          control costs more rail than the guidance is worth; the hint moves to
          the label tooltip and stays readable to assistive technology. */}
      {error ? (
        <p className="field__error" id={`${id}-error`}>
          <CircleAlert size={14} aria-hidden="true" />
          {error}
        </p>
      ) : hint ? (
        <p className="sr-only" id={`${id}-hint`}>
          {hint}
        </p>
      ) : null}
    </div>
  );
}

function controlDescription(id: string, error?: string, hint?: string) {
  if (error) {
    return `${id}-error`;
  }
  return hint ? `${id}-hint` : undefined;
}

function formatStrengthEndpoint(value: number): string {
  return `${value > 0 ? "+" : ""}${value}`;
}

function zeroStrengthLabel(
  minimum: number,
  maximum: number,
  locale: Locale,
): string {
  return composerText(
    locale,
    minimum < 0 && maximum > 0 ? "Neutral 0" : "Off 0",
  );
}

function loraMetadataHint(
  item: LoraCollectionItem | undefined,
  locale: Locale,
): string | null {
  if (!item) {
    return null;
  }
  const parts: string[] = [];
  if (item.description) {
    parts.push(item.description);
  }
  if (item.trigger_words?.length) {
    const prefix =
      item.trigger_policy === "required_one"
        ? item.trigger_words.length === 1
          ? composerText(locale, "Automatic prompt trigger")
          : composerText(locale, "Choose one required prompt trigger")
        : composerText(
            locale,
            item.trigger_words.length === 1
              ? "Optional trigger"
              : "Optional triggers",
          );
    parts.push(`${prefix}: ${item.trigger_words.join("; ")}.`);
  }
  if (item.guidance) {
    parts.push(item.guidance);
  }
  return parts.length > 0 ? parts.join(" ") : null;
}

function initialLoraTriggers(item: LoraCollectionItem): string[] {
  return item.trigger_policy === "required_one" && item.trigger_words?.[0]
    ? [item.trigger_words[0]]
    : [];
}

const LORA_CATEGORY_ORDER = [
  "Global",
  "Women",
  "Men",
  "Face & hair",
  "Skin & appearance",
  "Body proportions",
  "Adult anatomy",
  "Framing & composition",
  "Lighting & color",
  "Detail",
];

type LocalizedLoraItem = LoraCollectionItem & {
  categoryOrder?: string;
  topCategory?: string;
};

function groupLoraItems(items: LocalizedLoraItem[], locale: Locale) {
  const groups = new Map<
    string,
    { category: string; order: string; items: LocalizedLoraItem[] }
  >();
  for (const item of items) {
    const order = item.categoryOrder ?? "Other";
    const category = item.category ?? composerText(locale, "Other");
    const current = groups.get(order);
    groups.set(order, {
      category,
      order,
      items: [...(current?.items ?? []), item],
    });
  }
  return [...groups.values()].sort((left, right) => {
    const leftIndex = LORA_CATEGORY_ORDER.indexOf(left.order);
    const rightIndex = LORA_CATEGORY_ORDER.indexOf(right.order);
    return (
      (leftIndex < 0 ? LORA_CATEGORY_ORDER.length : leftIndex) -
        (rightIndex < 0 ? LORA_CATEGORY_ORDER.length : rightIndex) ||
      left.order.localeCompare(right.order)
    );
  });
}

interface SemanticControlGroupListProps {
  groups: Array<{
    category: string;
    order: string;
    items: LocalizedLoraItem[];
  }>;
  idPrefix: string;
  stack: LoraSelection[];
  onStrengthChange: (item: LoraCollectionItem, strength: number) => void;
}

type SemanticSliderStyle = CSSProperties & {
  "--recommended-start": string;
  "--recommended-end": string;
};

function toggleSetItem(current: Set<string>, key: string): Set<string> {
  const next = new Set(current);
  if (next.has(key)) {
    next.delete(key);
  } else {
    next.add(key);
  }
  return next;
}

function recommendedStrengthRange(
  item: LoraCollectionItem,
): [number, number] {
  return [
    item.recommended_min_strength ?? item.min_strength,
    item.recommended_max_strength ?? item.max_strength,
  ];
}

function SemanticControlGroupList({
  groups,
  idPrefix,
  stack,
  onStrengthChange,
}: SemanticControlGroupListProps) {
  const { locale } = useI18n();
  const c = (key: string, params?: ComposerTextParams) =>
    composerText(locale, key, params);
  const [showAllCategories, setShowAllCategories] = useState<Set<string>>(
    () => new Set(),
  );
  const [extremeRangeCategories, setExtremeRangeCategories] = useState<
    Set<string>
  >(() => new Set());

  useEffect(() => {
    const activeExtremeCategories = groups
      .filter(({ items }) =>
        items.some((item) => {
          const strength = stack.find(
            (entry) => entry.name === item.path,
          )?.strength;
          const [recommendedMinimum, recommendedMaximum] =
            recommendedStrengthRange(item);
          return (
            strength !== undefined &&
            (strength < recommendedMinimum || strength > recommendedMaximum)
          );
        }),
      )
      .map(({ category, order }) => `${order}:${category}`);
    if (activeExtremeCategories.length === 0) return;
    setExtremeRangeCategories((current) => {
      const next = new Set(current);
      activeExtremeCategories.forEach((key) => next.add(key));
      return next.size === current.size ? current : next;
    });
  }, [groups, stack]);

  return groups.map(({ category, order, items }) => {
    const categoryKey = `${order}:${category}`;
    const showAll = showAllCategories.has(categoryKey);
    const useExtremeRange = extremeRangeCategories.has(categoryKey);
    const hasUncommon = items.some((item) => item.default_visible === false);
    const hasExtendedRange = items.some((item) => {
      const [recommendedMinimum, recommendedMaximum] =
        recommendedStrengthRange(item);
      return (
        recommendedMinimum > item.min_strength ||
        recommendedMaximum < item.max_strength
      );
    });
    const visibleItems = items.filter(
      (item) =>
        item.default_visible !== false ||
        showAll ||
        stack.some((entry) => entry.name === item.path),
    );

    return (
      <div className="semantic-controls__group" key={order}>
        <div className="semantic-controls__group-heading">
          <span className="semantic-controls__category">{category}</span>
          <span className="semantic-controls__switches">
            {hasUncommon && (
              <button
                type="button"
                className="semantic-controls__switch"
                role="switch"
                aria-checked={showAll}
                aria-label={`${c("Show all")}: ${category}`}
                onClick={() =>
                  setShowAllCategories((current) =>
                    toggleSetItem(current, categoryKey),
                  )
                }
              >
                <span
                  className="semantic-controls__switch-track"
                  aria-hidden="true"
                />
                <span>{c("Show all")}</span>
              </button>
            )}
            {hasExtendedRange && (
              <button
                type="button"
                className="semantic-controls__switch semantic-controls__switch--extreme"
                role="switch"
                aria-checked={useExtremeRange}
                aria-label={`${c("Extreme range")}: ${category}`}
                onClick={() =>
                  setExtremeRangeCategories((current) =>
                    toggleSetItem(current, categoryKey),
                  )
                }
              >
                <span
                  className="semantic-controls__switch-track"
                  aria-hidden="true"
                />
                <span>{c("Extreme range")}</span>
              </button>
            )}
          </span>
        </div>
        {visibleItems.map((item) => {
          const strength =
            stack.find((entry) => entry.name === item.path)?.strength ?? 0;
          const inputId = `${idPrefix}-${item.id}`;
          const [recommendedMinimum, recommendedMaximum] =
            recommendedStrengthRange(item);
          const sliderMinimum = useExtremeRange
            ? item.min_strength
            : recommendedMinimum;
          const sliderMaximum = useExtremeRange
            ? item.max_strength
            : recommendedMaximum;
          const rangeSpan = item.max_strength - item.min_strength;
          const sliderStyle: SemanticSliderStyle = {
            "--recommended-start": `${
              ((recommendedMinimum - item.min_strength) / rangeSpan) *
              100
            }%`,
            "--recommended-end": `${
              ((recommendedMaximum - item.min_strength) / rangeSpan) *
              100
            }%`,
          };

          return (
            <label
              className="semantic-control"
              key={item.path}
              htmlFor={inputId}
            >
              <span className="semantic-control__label">
                <span>{item.label}</span>
                {item.guidance && (
                  <Tooltip label={item.guidance} placement="top">
                    <span
                      className="field__info"
                      role="img"
                      tabIndex={0}
                      aria-label={c("About {label}", { label: item.label })}
                    >
                      <Info size={13} aria-hidden="true" />
                    </span>
                  </Tooltip>
                )}
              </span>
              <span
                className={
                  sliderMinimum < recommendedMinimum
                    ? "semantic-control__endpoint semantic-control__endpoint--extreme"
                    : "semantic-control__endpoint"
                }
              >
                {formatStrengthEndpoint(sliderMinimum)}
              </span>
              <input
                id={inputId}
                className={
                  useExtremeRange
                    ? "slider semantic-control__slider semantic-control__slider--extreme"
                    : "slider semantic-control__slider"
                }
                type="range"
                min={sliderMinimum}
                max={sliderMaximum}
                step={item.step}
                value={strength}
                style={sliderStyle}
                list={`${inputId}-ticks`}
                disabled={strength === 0 && stack.length >= MAX_LORAS}
                onChange={(event) =>
                  onStrengthChange(item, Number(event.target.value))
                }
              />
              <datalist id={`${inputId}-ticks`}>
                <option
                  value={0}
                  label={zeroStrengthLabel(
                    item.min_strength,
                    item.max_strength,
                    locale,
                  )}
                />
              </datalist>
              <span
                className={
                  sliderMaximum > recommendedMaximum
                    ? "semantic-control__endpoint semantic-control__endpoint--extreme"
                    : "semantic-control__endpoint"
                }
              >
                {formatStrengthEndpoint(sliderMaximum)}
              </span>
              <output>{strength.toFixed(1)}</output>
            </label>
          );
        })}
      </div>
    );
  });
}

function styleOptionHint(
  item: LoraCollectionItem,
  locale: Locale,
): string | undefined {
  const trigger =
    item.trigger_policy === "required_one" && item.trigger_words?.length
      ? composerText(locale, "Concept trigger required")
      : undefined;
  return [item.category, trigger].filter(Boolean).join(" · ") || undefined;
}

function CreateViewComponent({
  status,
  statusError,
  draft = null,
  onDraftChange,
  onDraftFlush,
  remix = null,
  onRemixHandled,
  onAccepted,
  onNotify,
}: CreateViewProps) {
  const { locale, t } = useI18n();
  const c = useCallback(
    (key: string, params?: ComposerTextParams) =>
      composerText(locale, key, params),
    [locale],
  );
  const initialRemixRef = useRef(remix);
  const initialRemix = initialRemixRef.current;
  const initialDraftRef = useRef(draft);
  const initialDraft = initialDraftRef.current;
  const initialOverrides =
    initialRemix?.values ?? initialDraft?.values ?? {};
  const restoredSeedRef = useRef(
    initialOverrides.seed && initialOverrides.seed !== "random"
      ? initialOverrides.seed
      : null,
  );
  const overridesRef = useRef<Partial<GenerationFormValues>>(initialOverrides);
  const [values, setValues] = useState<GenerationFormValues>(() => ({
    ...INITIAL_GENERATION_FORM,
    ...overridesRef.current,
  }));
  const [defaults, setDefaults] = useState<GenerationDefaults | null>(null);
  const [options, setOptions] = useState<ComposerOptions | null>(null);
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [recipesLoaded, setRecipesLoaded] = useState(false);
  const [defaultRecipeId, setDefaultRecipeId] = useState("");
  const [originalRecipeId, setOriginalRecipeId] = useState("");
  const [selectedRecipeId, setSelectedRecipeId] = useState(
    initialRemix ? "" : (initialDraft?.recipeId ?? ""),
  );
  const recipeSelectionEstablishedRef = useRef(
    Boolean(initialRemix || initialDraft),
  );
  const [recipeEditorOpen, setRecipeEditorOpen] = useState(false);
  const [recipeName, setRecipeName] = useState("");
  const [recipeDescription, setRecipeDescription] = useState("");
  const [recipeBusy, setRecipeBusy] = useState(false);
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [confirmingRecipeAction, setConfirmingRecipeAction] = useState<
    "defaults" | "delete" | "switch" | null
  >(null);
  const [pendingRecipeId, setPendingRecipeId] = useState<string | null>(
    null,
  );
  const [switchCopyEditorOpen, setSwitchCopyEditorOpen] = useState(false);
  const [recipeMenuOpen, setRecipeMenuOpen] = useState(false);
  const [openSettings, setOpenSettings] = useState<Set<SettingsGroup>>(
    () =>
      new Set(
        initialRemix
          ? SETTINGS_GROUPS
          : ["upscale"],
      ),
  );
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<GenerationField>>(new Set());
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [configurationError, setConfigurationError] = useState<string | null>(
    null,
  );
  const recipeDataReady = defaults !== null && recipesLoaded;
  const [descriptionDialog, setDescriptionDialog] = useState<
    ImageDescriptionSession & { open: boolean }
  >({
    open: false,
    file: null,
    description: "",
    loading: false,
    error: null,
  });
  const descriptionRequestRef = useRef(0);
  const latestValuesRef = useRef(values);
  latestValuesRef.current = values;
  const validation = useMemo(
    () => validateGenerationForm(values, locale),
    [values, locale],
  );
  const settingsValidation = useMemo(
    () => validateGenerationSettings(values, locale),
    [values, locale],
  );
  const formRef = useRef<HTMLFormElement>(null);
  const recipeNameRef = useRef<HTMLInputElement>(null);
  const saveRecipeRef = useRef<HTMLButtonElement>(null);
  const recipeMenuRef = useRef<HTMLDivElement>(null);
  const recipeMenuButtonRef = useRef<HTMLButtonElement>(null);
  const recipeMenu = useDismissiblePopover({
    open: recipeMenuOpen,
    containerRef: recipeMenuRef,
    triggerRef: recipeMenuButtonRef,
    onClose: () => setRecipeMenuOpen(false),
  });
  const recipeEditorReturnTargetRef = useRef<"save" | "more">("save");
  const recipeSwitchCancelRef = useRef<HTMLButtonElement>(null);
  const recipeManagementCancelRef = useRef<HTMLButtonElement>(null);
  const restoreRecipeFocusRef = useRef(false);
  const standardSizes = options?.sizes ?? [];
  const visualRelayModes = useMemo(
    () => composeVisualRelayModes(locale, options?.visual_relay_modes),
    [locale, options?.visual_relay_modes],
  );
  const visualRelayFieldHint = useMemo(
    () => visualRelayHint(locale),
    [locale],
  );
  const visualRelayPresets = options?.visual_relay_presets;
  const selectedEnhancementPreset = options?.enhancement?.presets.find(
    (preset) => preset.id === values.enhancementPreset,
  );
  const carriedPresetSizes = options?.enhancement?.presets
    .map((preset) => preset.sizes)
    .find(
      (presetSizes) =>
        presetSizes &&
        matchingSize(presetSizes, values.width, values.height),
    );
  const sizes =
    selectedEnhancementPreset?.sizes ?? carriedPresetSizes ?? standardSizes;
  const selectedSize = matchingSize(sizes, values.width, values.height);
  const toggleSettings = (group: SettingsGroup) => {
    setOpenSettings((current) => {
      const next = new Set(current);
      if (next.has(group)) next.delete(group);
      else next.add(group);
      return next;
    });
  };

  const revealInvalidSettings = (errors: GenerationErrors) => {
    setOpenSettings((current) => {
      const next = new Set(current);
      for (const group of SETTINGS_GROUPS) {
        if (SETTINGS_FIELDS[group].some((field) => errors[field])) {
          next.add(group);
        }
      }
      return next;
    });
  };

  useEffect(() => {
    onDraftChange?.({
      values: { ...overridesRef.current },
      recipeId: selectedRecipeId,
      identityEnabled: false,
      identity: {
        subject: null,
        scene: null,
      },
    });
  }, [values, selectedRecipeId, onDraftChange]);

  useEffect(() => onDraftFlush, [onDraftFlush]);

  useEffect(() => {
    if (recipeEditorOpen || switchCopyEditorOpen) {
      recipeNameRef.current?.focus();
      recipeNameRef.current?.select();
    } else if (restoreRecipeFocusRef.current) {
      restoreRecipeFocusRef.current = false;
      const target =
        recipeEditorReturnTargetRef.current === "more"
          ? recipeMenuButtonRef.current
          : saveRecipeRef.current;
      target?.focus({ preventScroll: true });
    }
  }, [switchCopyEditorOpen, recipeEditorOpen]);

  const reportConfigurationLoadError = useEffectEvent((error: unknown) => {
    setConfigurationError(
      c("Could not load {surface} configuration: {error}", {
        surface: c("Studio"),
        error: errorMessage(error),
      }),
    );
  });

  const reportRecipeLoadError = useEffectEvent((error: unknown) => {
    onNotify({
      key: "studio:recipes",
      tone: "error",
      title: c("Could not load recipes"),
      description: errorMessage(error),
    });
  });

  useEffect(() => {
    const controller = new AbortController();
    api
      .defaults(controller.signal)
      .then((response) => {
        setConfigurationError(null);
        setDefaults(response);
        setOptions(response.options);
        setDefaultRecipeId(response.default_recipe_id);
        setOriginalRecipeId(response.original_recipe_id);
        if (!recipeSelectionEstablishedRef.current) {
          recipeSelectionEstablishedRef.current = true;
          setSelectedRecipeId(response.default_recipe_id);
        }
        if (initialRemix) {
          overridesRef.current = restoreVisualRelayPresetSelections(
            overridesRef.current,
            response.options.visual_relay_presets,
          );
        }
        setValues((current) => {
          return {
            ...formFromDefaults(current, response),
            ...overridesRef.current,
          };
        });
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          reportConfigurationLoadError(error);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .recipes(controller.signal)
      .then((response) => {
        setRecipes(response.recipes);
        setRecipesLoaded(true);
        setDefaultRecipeId(response.default_recipe_id);
        setOriginalRecipeId(response.original_recipe_id);
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          reportRecipeLoadError(error);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!initialRemix) {
      return;
    }
    onRemixHandled?.(initialRemix.token);
    const frame = window.requestAnimationFrame(() => {
      formRef.current?.querySelector<HTMLTextAreaElement>("#prompt")?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [initialRemix, onRemixHandled]);

  const displayedError = (field: GenerationField): string | undefined => {
    if (!attempted && !touched.has(field)) {
      return undefined;
    }
    return validation.errors[field];
  };

  const setField = useCallback(
    <K extends keyof GenerationFormValues>(
      field: K,
      value: GenerationFormValues[K],
    ) => {
      overridesRef.current = { ...overridesRef.current, [field]: value };
      setValues((current) => ({ ...current, [field]: value }));
      setSubmitError(null);
    },
    [],
  );

  const selectVisualRelayPreset = (
    stage: "source" | "target",
    presetId: string,
  ) => {
    const preset = visualRelayPresets?.[stage].find(
      (entry) => entry.id === presetId,
    );
    const updates: Partial<GenerationFormValues> = stage === "source"
      ? {
          visualRelaySourcePreset: presetId,
          ...(preset ? { visualRelaySourcePrefix: preset.prefix } : {}),
        }
      : {
          visualRelayTargetPreset: presetId,
          ...(preset ? { visualRelayTargetPrefix: preset.prefix } : {}),
        };
    overridesRef.current = { ...overridesRef.current, ...updates };
    setValues((current) => ({ ...current, ...updates }));
    setSubmitError(null);
  };

  const customizeVisualRelayPrefix = (
    stage: "source" | "target",
    prefix: string,
  ) => {
    const updates: Partial<GenerationFormValues> = stage === "source"
      ? {
          visualRelaySourcePreset: matchingVisualRelayPreset(
            prefix,
            visualRelayPresets?.source,
          ),
          visualRelaySourcePrefix: prefix,
        }
      : {
          visualRelayTargetPreset: matchingVisualRelayPreset(
            prefix,
            visualRelayPresets?.target,
          ),
          visualRelayTargetPrefix: prefix,
        };
    overridesRef.current = { ...overridesRef.current, ...updates };
    setValues((current) => ({ ...current, ...updates }));
    setSubmitError(null);
  };

  const selectEnhancementPreset = (presetId: string) => {
    const preset = options?.enhancement?.presets.find(
      (entry) => entry.id === presetId,
    );
    if (!preset) return;
    const targetSizes = preset.sizes ?? standardSizes;
    const next = remapFraming(
      {
        ...values,
        ...generationFormFromEnhancement(preset.settings),
      },
      sizes,
      targetSizes,
    );
    overridesRef.current = { ...overridesRef.current, ...next };
    setValues(next);
    setSubmitError(null);
  };

  const setColorMatchEnabled = (enabled: boolean) => {
    const updates = {
      colorMatchEnabled: enabled,
      enhancementPreset: "custom",
      enhancementRevision: "",
    } satisfies Partial<GenerationFormValues>;
    overridesRef.current = { ...overridesRef.current, ...updates };
    setValues((current) => ({ ...current, ...updates }));
    setSubmitError(null);
  };

  const prefillNegativePrompt = useCallback(() => {
    if (
      defaults &&
      !values.negativePrompt &&
      overridesRef.current.negativePrompt === undefined
    ) {
      setField("negativePrompt", c(NEGATIVE_PROMPT_SUGGESTION));
    }
  }, [defaults, values.negativePrompt, setField, c]);

  useEffect(() => {
    if (
      formRef.current?.querySelector("#negative-prompt") ===
      document.activeElement
    ) {
      prefillNegativePrompt();
    }
  }, [prefillNegativePrompt]);

  const touch = (field: GenerationField) => {
    setTouched((current) => {
      const next = new Set(current);
      next.add(field);
      return next;
    });
  };

  const describeFile = async (file: File) => {
    const validationError = localizedImageError(descriptionImageError(file), t);
    if (validationError) {
      descriptionRequestRef.current += 1;
      setDescriptionDialog({
        open: true,
        file: null,
        description: "",
        loading: false,
        error: validationError,
      });
      return;
    }

    const request = descriptionRequestRef.current + 1;
    descriptionRequestRef.current = request;
    setDescriptionDialog({
      open: true,
      file,
      description: "",
      loading: true,
      error: null,
    });
    try {
      const response = await api.describeImage(file);
      if (descriptionRequestRef.current !== request) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        description: response.description,
        loading: false,
      }));
    } catch (error) {
      if (descriptionRequestRef.current !== request) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        loading: false,
        error: errorMessage(error),
      }));
    }
  };

  const handlePromptPaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const file = clipboardImage(event.clipboardData);
    if (!file) {
      return;
    }
    event.preventDefault();
    if (descriptionDialog.loading) {
      setDescriptionDialog((current) => ({ ...current, open: true }));
      return;
    }
    void describeFile(file);
  };

  const handleNegativePromptPaste = (
    event: ClipboardEvent<HTMLInputElement>,
  ) => {
    const text = event.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(text)) return;
    event.preventDefault();
    const input = event.currentTarget;
    input.setRangeText(
      text.replace(/[\r\n]+/g, ", "),
      input.selectionStart ?? input.value.length,
      input.selectionEnd ?? input.value.length,
      "end",
    );
    setField("negativePrompt", input.value);
  };

  const useImageDescription = () => {
    const description = descriptionDialog.description.trim();
    if (!description) {
      return;
    }
    setField("prompt", description);
    descriptionRequestRef.current += 1;
    setDescriptionDialog({
      open: false,
      file: null,
      description: "",
      loading: false,
      error: null,
    });
    window.requestAnimationFrame(() => {
      formRef.current?.querySelector<HTMLTextAreaElement>("#prompt")?.focus();
    });
  };

  const selectSize = (key: string) => {
    const preset = sizes.find(
      (option) => sizeKey(option.width, option.height) === key,
    );
    if (!preset) return;
    overridesRef.current = {
      ...overridesRef.current,
      width: String(preset.width),
      height: String(preset.height),
    };
    setValues((current) => ({
      ...current,
      width: String(preset.width),
      height: String(preset.height),
    }));
    setSubmitError(null);
  };

  const setLoras = (update: (stack: LoraSelection[]) => LoraSelection[]) => {
    setValues((current) => {
      const loras = update(current.loras ?? []);
      overridesRef.current = { ...overridesRef.current, loras };
      return { ...current, loras };
    });
    setSubmitError(null);
  };

  const stack = values.loras;
  const semanticItems = useMemo(
    () =>
      (options?.lora_collections ?? []).flatMap((collection) => {
        const translation = collection.translations?.[locale];
        const localizedCollection = {
          ...collection,
          label: translation?.label ?? collection.label,
          category: translation?.category ?? collection.category,
          description: translation?.description ?? collection.description,
        };
        return collection.items.map((item) => ({
          ...localizedLoraItem(item, locale, translation?.guidance),
          kind: collection.kind,
          topCategory: collection.category ?? collection.label,
          topCategoryLabel:
            localizedCollection.category ?? localizedCollection.label,
          collectionDescription: localizedCollection.description,
          collectionGuidance: translation?.guidance,
          categoryOrder: item.category ?? "Other",
        }));
      }),
    [options?.lora_collections, locale],
  );
  const semanticItemsByPath = useMemo(
    () => new Map(semanticItems.map((item) => [item.path, item])),
    [semanticItems],
  );
  const characterItems = semanticItems.filter(
    (item) => item.kind === "character",
  );
  const allControlItems = semanticItems.filter(
    (item) => item.kind === "control",
  );
  const imageControlItems = allControlItems.filter(
    (item) => item.topCategory === "Image controls",
  );
  const controlItems = allControlItems.filter(
    (item) => item.topCategory !== "Image controls",
  );
  const styleItems = semanticItems.filter(
    (item) => item.kind === "style",
  );
  const characterPaths = new Set(characterItems.map((item) => item.path));
  const imageControlPaths = new Set(imageControlItems.map((item) => item.path));
  const humanControlPaths = new Set(controlItems.map((item) => item.path));
  const controlPaths = new Set(allControlItems.map((item) => item.path));
  const stylePaths = new Set(styleItems.map((item) => item.path));
  const selectedCharacter =
    stack.find((entry) => characterPaths.has(entry.name)) ?? null;
  const styleStack = stack.filter(
    (entry) =>
      stylePaths.has(entry.name) ||
      (!characterPaths.has(entry.name) && !controlPaths.has(entry.name)),
  );
  const unusedStyles = styleItems.filter(
    (item) => !stack.some((entry) => entry.name === item.path),
  );
  const triggerBuckets = stack.flatMap((entry) => {
    const item = semanticItemsByPath.get(entry.name);
    return item?.trigger_words?.length ? [{ entry, item }] : [];
  });
  const controlGroups = groupLoraItems(controlItems, locale);
  const imageControlGroups = groupLoraItems(imageControlItems, locale);

  const setLoraTriggers = (path: string, triggers: string[]) => {
    setLoras((current) =>
      current.map((entry) =>
        entry.name === path ? { ...entry, triggers } : entry,
      ),
    );
  };

  const setCharacter = (path: string) => {
    const selected = characterItems.find((item) => item.path === path);
    setLoras((current) => {
      const withoutCharacters = current.filter(
        (entry) => !characterPaths.has(entry.name),
      );
      return selected
        ? [
            {
              name: selected.path,
              strength: selected.default_strength,
              triggers: initialLoraTriggers(selected),
            },
            ...withoutCharacters,
          ]
        : withoutCharacters;
    });
  };

  const setSemanticStrength = (item: LoraCollectionItem, strength: number) => {
    setLoras((current) => {
      const index = current.findIndex((entry) => entry.name === item.path);
      if (strength === 0) {
        return index < 0
          ? current
          : current.filter((_, position) => position !== index);
      }
      if (index >= 0) {
        return current.map((entry, position) =>
          position === index ? { ...entry, strength } : entry,
        );
      }
      if (current.length >= MAX_LORAS) return current;
      const targetRank = imageControlPaths.has(item.path) ? 2 : 1;
      const insertionIndex = current.findIndex((entry) => {
        if (characterPaths.has(entry.name)) return 0 > targetRank;
        if (humanControlPaths.has(entry.name)) return 1 > targetRank;
        if (imageControlPaths.has(entry.name)) return 2 > targetRank;
        return 3 > targetRank;
      });
      const insertion = insertionIndex < 0 ? current.length : insertionIndex;
      return [
        ...current.slice(0, insertion),
        {
          name: item.path,
          strength,
          triggers: initialLoraTriggers(item),
        },
        ...current.slice(insertion),
      ];
    });
  };

  const selectedRecipe =
    recipes.find((recipe) => recipe.id === selectedRecipeId) ?? null;
  const recipeDisplayName = (recipe: Recipe) =>
    recipe.id === originalRecipeId ? c("Original") : recipe.name;
  const formForRecipe = (recipe: Recipe) => ({
    ...formFromRecipe(
      defaults
        ? formFromDefaults(INITIAL_GENERATION_FORM, defaults)
        : INITIAL_GENERATION_FORM,
      recipe,
      visualRelayPresets,
    ),
    ...(recipe.id === originalRecipeId && restoredSeedRef.current !== null
      ? { seed: restoredSeedRef.current }
      : {}),
  });
  const selectedRecipeForm = selectedRecipe
    ? formForRecipe(selectedRecipe)
    : null;
  const recipeDirty =
    selectedRecipeForm !== null &&
    recipeFormSnapshot(selectedRecipeForm) !==
      recipeFormSnapshot(values);
  const currentRecipeSnapshot = recipeFormSnapshot(values);
  const matchingSavedRecipe =
    recipes.find(
      (recipe) =>
        recipe.id === defaultRecipeId &&
        recipeFormSnapshot(formForRecipe(recipe)) === currentRecipeSnapshot,
    ) ??
    recipes.find(
      (recipe) =>
        recipeFormSnapshot(formForRecipe(recipe)) === currentRecipeSnapshot,
    ) ??
    null;
  const matchesSavedRecipe = matchingSavedRecipe !== null;
  const hasUnsavedRecipeChanges = selectedRecipe
    ? recipeDirty
    : recipeDataReady && !matchesSavedRecipe;
  const pendingRecipe =
    recipes.find((recipe) => recipe.id === pendingRecipeId) ?? null;

  useEffect(() => {
    if (!recipeDataReady || selectedRecipeId || !matchingSavedRecipe) {
      return;
    }
    recipeSelectionEstablishedRef.current = true;
    setSelectedRecipeId(matchingSavedRecipe.id);
  }, [matchingSavedRecipe?.id, recipeDataReady, selectedRecipeId]);

  const revealSettingsErrors = () => {
    setAttempted(true);
    revealInvalidSettings(settingsValidation.errors);
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLElement>('[aria-invalid="true"]')
        ?.focus();
    });
  };

  const recipeDraft = (
    name: string,
    description: string,
  ): RecipeDraft | null => {
    if (!settingsValidation.settings) {
      revealSettingsErrors();
      return null;
    }
    return {
      name,
      description,
      ...settingsValidation.settings,
    };
  };

  const restoreRecipeSelectorFocus = () => {
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLButtonElement>("#generation-recipe")
        ?.focus({ preventScroll: true });
    });
  };

  const restoreRecipeMenuFocus = () => {
    window.requestAnimationFrame(() => {
      recipeMenuButtonRef.current?.focus({ preventScroll: true });
    });
  };

  const applyRecipe = (recipeId: string, restoreFocus = false) => {
    const recipe = recipes.find((item) => item.id === recipeId);
    if (!recipe) return;
    recipeSelectionEstablishedRef.current = true;
    setSelectedRecipeId(recipeId);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);
    setSwitchCopyEditorOpen(false);
    setRecipeMenuOpen(false);
    setRecipeError(null);
    const recipeValues = {
      ...formFromRecipe(
        latestValuesRef.current,
        recipe,
        visualRelayPresets,
      ),
      ...(recipe.id === originalRecipeId &&
      restoredSeedRef.current !== null
        ? { seed: restoredSeedRef.current }
        : {}),
    };
    overridesRef.current = recipeValues;
    setValues(recipeValues);
    setTouched(new Set());
    setAttempted(false);
    setSubmitError(null);
    if (restoreFocus) {
      restoreRecipeSelectorFocus();
    }
  };

  const requestRecipeSelection = (recipeId: string) => {
    if (
      recipeBusy ||
      !recipeDataReady ||
      recipeId === selectedRecipeId
    ) {
      return;
    }
    if (hasUnsavedRecipeChanges) {
      setPendingRecipeId(recipeId);
      setConfirmingRecipeAction("switch");
      setRecipeError(null);
      return;
    }
    applyRecipe(recipeId);
  };

  const openRecipeEditor = (
    continuePendingSwitch = false,
    returnTarget: "save" | "more" = "save",
  ) => {
    setRecipeError(null);
    setRecipeMenuOpen(false);
    setRecipeName(
      selectedRecipe
        ? c("{name} copy", {
            name: recipeDisplayName(selectedRecipe).slice(0, 75),
          })
        : "",
    );
    setRecipeDescription(selectedRecipe?.description ?? "");
    if (continuePendingSwitch) {
      setSwitchCopyEditorOpen(true);
    } else {
      recipeEditorReturnTargetRef.current = returnTarget;
      setRecipeEditorOpen(true);
      setConfirmingRecipeAction(null);
      setPendingRecipeId(null);
    }
  };

  const createRecipe = async (name: string, description: string) => {
    if (!recipeDataReady) {
      return;
    }
    const draft = recipeDraft(name, description);
    if (!draft) {
      return;
    }
    const submittedValues = recipeFormSnapshot(values);
    setRecipeBusy(true);
    setRecipeError(null);
    try {
      const switchTargetId = pendingRecipeId;
      const response = await api.createRecipe(draft);
      setRecipes((current) =>
        [...current, response.recipe].sort((left, right) =>
          left.name.localeCompare(right.name),
        ),
      );
      setSwitchCopyEditorOpen(false);
      if (switchTargetId) {
        if (
          recipeFormSnapshot(latestValuesRef.current) ===
          submittedValues
        ) {
          applyRecipe(switchTargetId, true);
        } else {
          recipeSelectionEstablishedRef.current = true;
          setSelectedRecipeId(response.recipe.id);
          setConfirmingRecipeAction("switch");
          restoreRecipeSelectorFocus();
        }
        restoreRecipeFocusRef.current = false;
      } else {
        overridesRef.current = { ...values, ...overridesRef.current };
        recipeSelectionEstablishedRef.current = true;
        setSelectedRecipeId(response.recipe.id);
        recipeEditorReturnTargetRef.current = "more";
        restoreRecipeFocusRef.current = true;
      }
      setRecipeEditorOpen(false);
      setRecipeName("");
      setRecipeDescription("");
      onNotify({
        tone: "success",
        title: c("Recipe saved"),
      });
    } catch (error) {
      setRecipeError(errorMessage(error));
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveRecipeOnEnter = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) {
      return;
    }
    event.preventDefault();
    if (recipeBusy || !recipeName.trim()) {
      return;
    }
    void createRecipe(recipeName.trim(), recipeDescription.trim());
  };

  const closeRecipeEditor = () => {
    const restoreSelectorFocus = pendingRecipeId !== null;
    restoreRecipeFocusRef.current = !restoreSelectorFocus;
    setRecipeEditorOpen(false);
    setRecipeError(null);
    setPendingRecipeId(null);
    setConfirmingRecipeAction(null);
    if (restoreSelectorFocus) {
      restoreRecipeSelectorFocus();
    }
  };

  const updateRecipe = async (): Promise<boolean> => {
    if (
      !recipeDataReady ||
      !selectedRecipe ||
      selectedRecipe.id === originalRecipeId
    ) {
      return false;
    }
    const draft = recipeDraft(
      selectedRecipe.name,
      selectedRecipe.description,
    );
    if (!draft) {
      return false;
    }
    setRecipeBusy(true);
    try {
      const response = await api.updateRecipe(selectedRecipe.id, draft);
      setRecipes((current) =>
        current.map((item) =>
          item.id === response.recipe.id ? response.recipe : item,
        ),
      );
      if (response.recipe.id === defaultRecipeId) {
        setDefaults((current) =>
          current
            ? {
                ...current,
                  params: response.recipe.params,
                enhancement: response.recipe.enhancement,
                output: {
                  ...current.output,
                  subdir: response.recipe.output.subdir,
                  format:
                    response.recipe.output.format ?? current.output.format,
                },
              }
            : current,
        );
      }
      onNotify({
        tone: "success",
        title: c("Recipe updated"),
      });
      return true;
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not update recipe"),
        description: errorMessage(error),
      });
      return false;
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveAndSwitchRecipe = async () => {
    const targetId = pendingRecipeId;
    const submittedValues = recipeFormSnapshot(values);
    if (!targetId || !(await updateRecipe())) {
      return;
    }
    if (
      recipeFormSnapshot(latestValuesRef.current) !== submittedValues
    ) {
      return;
    }
    applyRecipe(targetId, true);
  };

  const discardAndSwitchRecipe = () => {
    if (!pendingRecipeId) {
      return;
    }
    applyRecipe(pendingRecipeId, true);
  };

  const cancelRecipeSwitch = () => {
    setPendingRecipeId(null);
    setConfirmingRecipeAction(null);
    setSwitchCopyEditorOpen(false);
    setRecipeError(null);
  };

  const closeRecipeManagementDialog = () => {
    if (recipeBusy) {
      return;
    }
    setConfirmingRecipeAction(null);
    restoreRecipeMenuFocus();
  };

  const returnToRecipeSwitch = () => {
    setSwitchCopyEditorOpen(false);
    setRecipeError(null);
    window.requestAnimationFrame(() => {
      recipeSwitchCancelRef.current?.focus({ preventScroll: true });
    });
  };

  const deleteRecipe = async () => {
    if (
      !recipeDataReady ||
      !selectedRecipe ||
      selectedRecipe.id === originalRecipeId ||
      selectedRecipe.id === defaultRecipeId
    ) {
      return;
    }
    setRecipeBusy(true);
    try {
      const deletedRecipe = selectedRecipe;
      const nextRecipes = recipes.filter(
        (item) => item.id !== deletedRecipe.id,
      );
      await api.deleteRecipe(selectedRecipe.id);
      const currentSnapshot = recipeFormSnapshot(
        latestValuesRef.current,
      );
      const matchingRecipe =
        nextRecipes.find(
          (recipe) =>
            recipe.id === defaultRecipeId &&
            recipeFormSnapshot(formForRecipe(recipe)) === currentSnapshot,
        ) ??
        nextRecipes.find(
          (recipe) =>
            recipeFormSnapshot(formForRecipe(recipe)) === currentSnapshot,
        ) ??
        null;
      setRecipes(nextRecipes);
      recipeSelectionEstablishedRef.current = true;
      setSelectedRecipeId(matchingRecipe?.id ?? "");
      setConfirmingRecipeAction(null);
      setRecipeMenuOpen(false);
      restoreRecipeSelectorFocus();
      onNotify({
        tone: "success",
        title: c("Recipe deleted"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not delete recipe"),
        description: errorMessage(error),
      });
    } finally {
      setRecipeBusy(false);
    }
  };

  const setAsDefault = async () => {
    if (!recipeDataReady || !selectedRecipe || recipeDirty) {
      return;
    }
    setRecipeBusy(true);
    try {
      const response = await api.setDefaultRecipe(selectedRecipe.id);
      setDefaults(response);
      setOptions(response.options);
      setDefaultRecipeId(response.default_recipe_id);
      setOriginalRecipeId(response.original_recipe_id);
      setSelectedRecipeId(response.default_recipe_id);
      setConfirmingRecipeAction(null);
      restoreRecipeMenuFocus();
      onNotify({
        tone: "success",
        title: c("Default recipe changed"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not change default recipe"),
        description: errorMessage(error),
      });
    } finally {
      setRecipeBusy(false);
    }
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setAttempted(true);
    setSubmitError(null);
    const nextValidation = validateGenerationForm(values, locale);
    if (!nextValidation.payload) {
      revealInvalidSettings(nextValidation.errors);
      window.requestAnimationFrame(() => {
        const invalid = formRef.current?.querySelector<HTMLElement>(
          '[aria-invalid="true"]',
        );
        invalid?.focus();
      });
      return;
    }
    setSubmitting(true);
    try {
      const response = await api.submitJob(nextValidation.payload);
      onNotify({
        key: `job:${response.job.id}`,
        tone: "success",
        title: c("Queued for generation"),
      });
      onAccepted(response.job);
    } catch (error) {
      const message = errorMessage(error);
      setSubmitError(message);
      onNotify({
        tone: "error",
        title: c("Could not queue that prompt"),
        description: message,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const dimensionsError =
    displayedError("dimensions") ??
    displayedError("width") ??
    displayedError("height");
  const promptError = displayedError("prompt");
  const serviceWarning = statusError
    ? c("The local service is unreachable. Prompts cannot be queued right now.")
    : status && !status.ready && status.state !== "running"
      ? c("The service is not ready yet. Prompts will queue until it recovers.")
      : null;
  const stepsValue = clampSteps(Number(values.steps) || DEFAULT_COMPOSER_STEPS);
  const stepsHint =
    stepsValue === DEFAULT_COMPOSER_STEPS
      ? c("8 is the tuned default for this pipeline.")
      : stepsValue < DEFAULT_COMPOSER_STEPS
        ? c("Fewer steps render sooner with looser detail.")
        : c("More steps sharpen detail and take longer.");
  // A remix can carry a size this deployment no longer offers, so it gets an
  // entry of its own rather than leaving the control looking unset.
  const sizeChoices = useMemo(() => {
    // The glyph carries the framing's shape, so the descriptive word it used
    // to spell out ("Widescreen", "Tall Portrait") is redundant.
    const listed = sizes.map((preset) => ({
      value: sizeKey(preset.width, preset.height),
      label: preset.ratio,
      icon: (
        <span
          className="ratio-glyph"
          data-ratio={preset.ratio}
          aria-hidden="true"
        />
      ),
    }));
    if (!selectedSize && values.width && values.height) {
      listed.push({
        value: sizeKey(values.width, values.height),
        label: c("Custom"),
        icon: (
          <span
            className="ratio-glyph"
            data-ratio="custom"
            aria-hidden="true"
          />
        ),
      });
    }
    return listed;
  }, [selectedSize, sizes, values.height, values.width, c]);
  // The seed is no longer an input: new work is always random, and only a
  // remix can pin one, which is worth saying out loud.
  const modelChoices = options?.models ?? [];
  const modelHint = options
    ? c(
        modelChoices.length === 1
          ? "{count} checkpoint in the model library."
          : "{count} checkpoints in the model library.",
        { count: modelChoices.length },
      )
    : c("Filename or model ID only; paths are not accepted.");
  const styleHint =
    stack.length >= MAX_LORAS
      ? c("Adapter stack full at {count}.", { count: MAX_LORAS })
      : c("Selected visual styles are blended after character controls.");
  const pinnedSeed =
    values.seed && values.seed !== "random" ? values.seed : null;
  const characterSummary = selectedCharacter
    ? (semanticItemsByPath.get(selectedCharacter.name)?.label ??
      selectedCharacter.name.replace(/\.[^.]+$/, ""))
    : c("No character");
  const selectedCharacterItem = selectedCharacter
    ? semanticItemsByPath.get(selectedCharacter.name)
    : undefined;
  const characterHint =
    loraMetadataHint(selectedCharacterItem, locale) ??
    c("Select one named character. Strength is tuned by the collection.");
  const activeHumanControlCount = controlItems.filter((item) =>
    stack.some((entry) => entry.name === item.path),
  ).length;
  const humanSummary =
    activeHumanControlCount === 0
      ? c("No controls")
      : c(
          activeHumanControlCount === 1
            ? "{count} control"
            : "{count} controls",
          { count: activeHumanControlCount },
        );
  const activeImageControlCount = imageControlItems.filter((item) =>
    stack.some((entry) => entry.name === item.path),
  ).length;
  const imageSummary =
    activeImageControlCount === 0
      ? c("Base image")
      : c(
          activeImageControlCount === 1
            ? "{count} control"
            : "{count} controls",
          { count: activeImageControlCount },
        );
  const styleSummary =
    styleStack.length === 0
      ? c("Base model")
      : c(styleStack.length === 1 ? "{count} style" : "{count} styles", {
          count: styleStack.length,
        });
  const guidanceSummary =
    values.negativeGuidanceStrength === ""
      ? c("Loading guidance")
      : Number(values.negativeGuidanceStrength) > 0
        ? c("Negative guidance {strength}", {
            strength: values.negativeGuidanceStrength,
          })
        : c("Negative guidance off");
  const outputFormatLabel =
    values.outputFormat === "jpg" ? "JPEG" : values.outputFormat.toUpperCase();
  const visibleSettingsGroups = SETTINGS_GROUPS.filter((group) => {
    if (group === "character") return characterItems.length > 0;
    if (group === "human") return controlItems.length > 0;
    if (group === "image") return imageControlItems.length > 0;
    return true;
  });
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const finalSize = expectedOutputSize(values);
  const upscaleSummary = `${
    selectedSize?.ratio ?? c("Custom")
  } · ${c(selectedEnhancementPreset?.label ?? "Custom")}${
    finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""
  }`;
  const recipeEditor = (switching: boolean) => {
    const nameId = switching ? "recipe-switch-name" : "recipe-name";
    const descriptionId = switching
      ? "recipe-switch-description"
      : "recipe-description";
    const errorId = switching ? "recipe-switch-error" : "recipe-save-error";
    return (
      <div className="recipe-editor-dialog">
        {switching && (
          <p className="recipe-switch-dialog__message">
            {selectedRecipe
              ? c(
                  "Save changes to {name} before switching to {target}?",
                  {
                    name: recipeDisplayName(selectedRecipe),
                    target: pendingRecipe
                      ? recipeDisplayName(pendingRecipe)
                      : "",
                  },
                )
              : c(
                  "Save temporary settings before switching to {target}?",
                  {
                    target: pendingRecipe
                      ? recipeDisplayName(pendingRecipe)
                      : "",
                  },
                )}
          </p>
        )}
        <label className="recipe-switch-dialog__field">
          <span>{c("Recipe name")}</span>
          <input
            id={nameId}
            ref={recipeNameRef}
            value={recipeName}
            maxLength={80}
            onChange={(event) => {
              setRecipeName(event.target.value);
              setRecipeError(null);
            }}
            onKeyDown={saveRecipeOnEnter}
            disabled={recipeBusy}
            aria-invalid={Boolean(recipeError)}
            aria-describedby={recipeError ? errorId : undefined}
            required
          />
        </label>
        <label className="recipe-switch-dialog__field">
          <span>{c("Description (optional)")}</span>
          <input
            id={descriptionId}
            value={recipeDescription}
            maxLength={280}
            disabled={recipeBusy}
            onChange={(event) => setRecipeDescription(event.target.value)}
            onKeyDown={saveRecipeOnEnter}
          />
        </label>
        {recipeError && (
          <p
            className="recipe-switch-dialog__error"
            id={errorId}
            role="alert"
          >
            {recipeError}
          </p>
        )}
        <div className="recipe-switch-dialog__actions">
          {switching && (
            <button
              type="button"
              className="text-button"
              onClick={returnToRecipeSwitch}
              disabled={recipeBusy}
            >
              {c("Back")}
            </button>
          )}
          <button
            type="button"
            className="button button--secondary"
            ref={switching ? recipeSwitchCancelRef : undefined}
            onClick={
              switching ? cancelRecipeSwitch : closeRecipeEditor
            }
            disabled={recipeBusy}
          >
            {c("Cancel")}
          </button>
          <button
            type="button"
            className="button button--primary"
            disabled={recipeBusy || !recipeName.trim()}
            aria-busy={recipeBusy}
            onClick={() =>
              void createRecipe(
                recipeName.trim(),
                recipeDescription.trim(),
              )
            }
          >
            {recipeBusy ? (
              <LoaderCircle className="spin" size={15} aria-hidden="true" />
            ) : (
              <Save size={15} aria-hidden="true" />
            )}
            {c(switching ? "Save & switch" : "Save recipe")}
          </button>
        </div>
      </div>
    );
  };

  return (
    <div className="view create-view">
      <h1 className="sr-only">{c("Studio")}</h1>
      <form
        className="composer"
        onSubmit={handleSubmit}
        noValidate
        ref={formRef}
      >
        <section className="composer__canvas">
          <section
            className="recipe-bar"
            aria-label={c("Generation recipes")}
          >
            <div className="recipe-bar__identity">
              <span className="recipe-bar__mark">
                <BookmarkPlus size={17} aria-hidden="true" />
              </span>
              <div>
                <label htmlFor="generation-recipe">
                  {c("Recipe")}
                </label>
              </div>
            </div>
            {(
              <>
                <div className="recipe-bar__picker">
                  <Select
                    id="generation-recipe"
                    compact
                    disabled={recipeBusy || !recipeDataReady}
                    value={selectedRecipeId}
                    onChange={requestRecipeSelection}
                    placeholder={c("Choose recipe")}
                    options={recipes.map((recipe) => ({
                      value: recipe.id,
                      label: recipeDisplayName(recipe),
                      hint:
                        recipe.id === originalRecipeId
                          ? c("Built-in recovery point")
                          : recipe.description || c("Saved recipe"),
                    }))}
                  />
                  {selectedRecipe &&
                    (!recipeDirty ||
                      selectedRecipe.id !== originalRecipeId) && (
                      <div
                        className="recipe-actions-menu"
                        ref={recipeMenuRef}
                        onBlur={recipeMenu.onBlur}
                      >
                        <button
                          type="button"
                          className="icon-button"
                          ref={recipeMenuButtonRef}
                          onClick={() =>
                            setRecipeMenuOpen((current) => !current)
                          }
                          disabled={recipeBusy || !recipeDataReady}
                          aria-label={c("More recipe actions")}
                          aria-expanded={recipeMenuOpen}
                          aria-controls="recipe-actions-menu"
                        >
                          <Ellipsis size={17} aria-hidden="true" />
                        </button>
                        {recipeMenuOpen && (
                          <div
                            className="recipe-actions-menu__popover"
                            id="recipe-actions-menu"
                            role="group"
                            aria-label={c("More recipe actions")}
                          >
                            <button
                              type="button"
                              onClick={() =>
                                openRecipeEditor(false, "more")
                              }
                            >
                              <BookmarkPlus size={15} aria-hidden="true" />
                              {c(
                                recipeDirty
                                  ? "Save as new recipe"
                                  : "Duplicate recipe",
                              )}
                            </button>
                            {!recipeDirty &&
                              selectedRecipe.id !== defaultRecipeId && (
                              <button
                                type="button"
                                onClick={() => {
                                  setRecipeMenuOpen(false);
                                  setConfirmingRecipeAction("defaults");
                                }}
                              >
                                <Check size={15} aria-hidden="true" />
                                {c("Set as default")}
                              </button>
                            )}
                            {!recipeDirty &&
                              selectedRecipe.id !== originalRecipeId &&
                              selectedRecipe.id !== defaultRecipeId && (
                              <button
                                type="button"
                                className="is-danger"
                                onClick={() => {
                                  setRecipeMenuOpen(false);
                                  setConfirmingRecipeAction("delete");
                                }}
                              >
                                <Trash2 size={15} aria-hidden="true" />
                                {c("Delete")}
                              </button>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  {selectedRecipe?.id === defaultRecipeId && (
                    <span className="recipe-bar__state" role="status">
                      {c("Default")}
                    </span>
                  )}
                  {recipeDirty && (
                    <span
                      className="recipe-bar__state is-dirty"
                      role="status"
                    >
                      {c("Modified")}
                    </span>
                  )}
                  {!selectedRecipe && hasUnsavedRecipeChanges && (
                    <span
                      className="recipe-bar__state is-temporary"
                      role="status"
                    >
                      {c("Temporary")}
                    </span>
                  )}
                </div>
                <div className="recipe-bar__actions">
                  {selectedRecipe && recipeDirty && (
                    <>
                      <button
                        type="button"
                        className="button button--secondary button--small"
                        onClick={() =>
                          applyRecipe(selectedRecipe.id, true)
                        }
                        disabled={recipeBusy || !recipeDataReady}
                      >
                        <RotateCcw size={15} aria-hidden="true" />
                        {c("Discard changes")}
                      </button>
                      {selectedRecipe.id !== originalRecipeId && (
                        <button
                          type="button"
                          className="button button--secondary button--small"
                          onClick={updateRecipe}
                          disabled={recipeBusy || !recipeDataReady}
                        >
                          <Save size={15} aria-hidden="true" />
                          {c("Save changes")}
                        </button>
                      )}
                    </>
                  )}
                  {!selectedRecipe && hasUnsavedRecipeChanges && (
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      onClick={() => applyRecipe(defaultRecipeId, true)}
                      disabled={recipeBusy || !recipeDataReady}
                    >
                      <RotateCcw size={15} aria-hidden="true" />
                      {c("Discard temporary settings")}
                    </button>
                  )}
                  {((selectedRecipe?.id === originalRecipeId &&
                    recipeDirty) ||
                    (!selectedRecipe && hasUnsavedRecipeChanges)) && (
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      ref={saveRecipeRef}
                      onClick={() => openRecipeEditor()}
                      disabled={recipeBusy || !recipeDataReady}
                    >
                      <BookmarkPlus size={15} aria-hidden="true" />
                      {c("Save as new recipe")}
                    </button>
                  )}
                </div>
              </>
            )}
          </section>

          {initialRemix && (
            <div className="composer__remix" role="status">
              <Sparkles size={17} aria-hidden="true" />
              <div>
                <strong>
                  {c("Remixing {name}", {
                    name: fileName(initialRemix.source),
                  })}
                </strong>
              </div>
            </div>
          )}

          <Field
            id="prompt"
            label={c("Prompt")}
            error={promptError}
            className="field--grow"
            action={
              triggerBuckets.length > 0 ? (
                <div
                  className="prompt-trigger-buckets"
                  aria-label={c("Automatic LoRA triggers")}
                >
                  {triggerBuckets.flatMap(({ entry, item }) => {
                    const available = item.trigger_words ?? [];
                    const active = entry.triggers.filter((trigger) =>
                      available.includes(trigger),
                    );
                    if (item.trigger_policy === "required_one") {
                      return [
                        available.length === 1 ? (
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <span
                              className="prompt-trigger-tag"
                              tabIndex={0}
                            >
                              {available[0]}
                            </span>
                          </Tooltip>
                        ) : (
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <div className="prompt-trigger-select">
                              <Select
                                id={`prompt-trigger-${item.id}`}
                                compact
                                ariaLabel={c("Prompt concept for {label}", {
                                  label: item.label,
                                })}
                                value={active[0] ?? ""}
                                placeholder={c("Required trigger")}
                                onChange={(trigger) =>
                                  setLoraTriggers(entry.name, [trigger])
                                }
                                options={available.map((trigger) => ({
                                  value: trigger,
                                  label: trigger.split(",", 1)[0],
                                  hint: trigger,
                                }))}
                              />
                            </div>
                          </Tooltip>
                        ),
                      ];
                    }
                    return available.map((trigger) => {
                      const enabled = active.includes(trigger);
                      return (
                        <Tooltip
                          label={item.label}
                          placement="top"
                          key={`${entry.name}:${trigger}`}
                        >
                          <button
                            type="button"
                            className="prompt-trigger-chip"
                            aria-pressed={enabled}
                            aria-label={c(
                              enabled
                                ? "Disable {trigger}"
                                : "Enable {trigger}",
                              { trigger },
                            )}
                            onClick={() =>
                              setLoraTriggers(
                                entry.name,
                                enabled
                                  ? entry.triggers.filter(
                                      (candidate) => candidate !== trigger,
                                    )
                                  : [...entry.triggers, trigger],
                              )
                            }
                          >
                            {enabled && <Check size={12} aria-hidden="true" />}
                            {trigger}
                          </button>
                        </Tooltip>
                      );
                    });
                  })}
                </div>
              ) : undefined
            }
          >
            <div className="prompt-input">
              <textarea
                id="prompt"
                name="prompt"
                rows={6}
                value={values.prompt}
                onChange={(event) => setField("prompt", event.target.value)}
                onPaste={handlePromptPaste}
                onBlur={() => {
                  if (values.prompt.trim()) touch("prompt");
                }}
                placeholder={c(
                  "A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence...",
                )}
                aria-invalid={Boolean(promptError)}
                aria-describedby={controlDescription("prompt", promptError)}
                autoFocus
              />
              <span className="prompt-input__count" aria-hidden="true">
                {values.prompt.length.toLocaleString()}
              </span>
            </div>
          </Field>

          {descriptionDialog.open && (
            <ImageDescriptionPanel
              session={descriptionDialog}
              hasPrompt={Boolean(values.prompt.trim())}
              onClose={() => {
                setDescriptionDialog((current) => ({
                  ...current,
                  open: false,
                }));
                window.requestAnimationFrame(() => {
                  formRef.current
                    ?.querySelector<HTMLButtonElement>(".button--describe")
                    ?.focus();
                });
              }}
              onFile={(file) => void describeFile(file)}
              onDescriptionChange={(description) =>
                setDescriptionDialog((current) => ({ ...current, description }))
              }
              onRetry={() => {
                if (descriptionDialog.file) {
                  void describeFile(descriptionDialog.file);
                }
              }}
              onUse={useImageDescription}
            />
          )}

          {serviceWarning && (
            <p className="composer__service-note" role="status">
              <CircleAlert size={15} aria-hidden="true" />
              {serviceWarning}
            </p>
          )}

          {configurationError ||
          (attempted && !validation.payload) ||
          submitError ? (
            <div className="composer__error-summary" role="alert">
              <CircleAlert size={17} aria-hidden="true" />
              <span>
                {configurationError ??
                  submitError ??
                  c("Review the highlighted fields before generating.")}
              </span>
            </div>
          ) : null}

          <footer className="composer__footer">
            <div className="composer__submit">
              <div className="composer__primary-actions">
                <button
                  type="button"
                  className="button button--secondary button--describe"
                  aria-expanded={descriptionDialog.open}
                  aria-controls="image-description"
                  aria-busy={descriptionDialog.loading}
                  onClick={() =>
                    setDescriptionDialog((current) => ({
                      ...current,
                      open: true,
                    }))
                  }
                >
                  {descriptionDialog.loading ? (
                    <LoaderCircle className="spin" size={15} aria-hidden="true" />
                  ) : (
                    <ImagePlus size={15} aria-hidden="true" />
                  )}
                  {c("Describe image")}
                </button>
                <button
                  type="submit"
                  className="button button--primary button--generate"
                  disabled={submitting || defaults === null}
                  aria-busy={submitting}
                >
                  {submitting ? (
                    <LoaderCircle
                      className="spin"
                      size={15}
                      aria-hidden="true"
                    />
                  ) : (
                    <Sparkles size={15} aria-hidden="true" />
                  )}
                  {c("Generate")}
                </button>
              </div>
            </div>
          </footer>
        </section>

        <aside
          className="composer__rail"
          aria-label={c("Generation settings")}
        >
          <div className="inspector-heading">
            <div>
              <span>{c("Studio")}</span>
              <h2>{c("Generation setup")}</h2>
            </div>
            <button
              type="button"
              className="advanced__toggle"
              onClick={() =>
                setOpenSettings(
                  new Set(allVisibleSettingsOpen ? [] : visibleSettingsGroups),
                )
              }
              aria-expanded={allVisibleSettingsOpen}
              aria-controls="advanced-controls"
            >
              {c(allVisibleSettingsOpen ? "Collapse all" : "Expand all")}
            </button>
          </div>
          <div className="composer__rail-scroll">
            <div id="advanced-controls">
              <SettingsSection
                id="settings-upscale"
                title={c("Framing & upscale")}
                summary={upscaleSummary}
                open={openSettings.has("upscale")}
                onToggle={() => toggleSettings("upscale")}
              >
                <div className="advanced-grid">
                  <Field
                    id="size-preset"
                    label={c("Framing")}
                    inline
                    error={dimensionsError}
                    className="field--wide"
                  >
                    {sizeChoices.length > 0 ? (
                      <Select
                        id="size-preset"
                        compact
                        describedBy={controlDescription(
                          "size-preset",
                          dimensionsError,
                        )}
                        value={sizeKey(values.width, values.height)}
                        onChange={selectSize}
                        options={sizeChoices}
                        placeholder={c("Choose framing")}
                        invalid={Boolean(dimensionsError)}
                      />
                    ) : (
                      <p className="field__hint">
                        {c(
                          "This service does not publish framings; the configured size is used.",
                        )}
                      </p>
                    )}
                  </Field>
                  <Field
                    id="pipeline-preset"
                    label={c("Pipeline preset")}
                    inline
                    hint={c(
                      "Selects a complete built-in enhancement flow.",
                    )}
                    className="field--wide"
                  >
                    <Select
                      id="pipeline-preset"
                      compact
                      value={values.enhancementPreset}
                      onChange={selectEnhancementPreset}
                      options={[
                        ...(values.enhancementPreset === "custom"
                          ? [
                              {
                                value: "custom",
                                label: c("Custom"),
                                hint: c(
                                  "Stage settings differ from every preset",
                                ),
                              },
                            ]
                          : []),
                        ...(options?.enhancement?.presets ?? []).map(
                          (preset) => ({
                            value: preset.id,
                            label: c(preset.label),
                            hint: c(preset.description),
                          }),
                        ),
                      ]}
                    />
                  </Field>
                  <Field
                    id="visual-relay-mode"
                    label={c("Visual Relay")}
                    inline
                    error={displayedError("visualRelayMode")}
                    hint={visualRelayFieldHint}
                    className="field--wide"
                  >
                    <Select
                      id="visual-relay-mode"
                      compact
                      value={values.visualRelayMode}
                      invalid={Boolean(displayedError("visualRelayMode"))}
                      describedBy={controlDescription(
                        "visual-relay-mode",
                        displayedError("visualRelayMode"),
                        visualRelayFieldHint,
                      )}
                      onChange={(value) =>
                        setField(
                          "visualRelayMode",
                          value as GenerationFormValues["visualRelayMode"],
                        )
                      }
                      options={visualRelayModes.map((mode) => ({
                        value: mode.id,
                        label: mode.label,
                        hint: mode.description,
                      }))}
                    />
                  </Field>
                  {values.visualRelayMode !== "off" && (
                    <>
                      <Field
                        id="visual-relay-source-preset"
                        label={c("Source medium")}
                        inline
                        hint={c("Use an exact built-in source template")}
                        className="field--wide"
                      >
                        <Select
                          id="visual-relay-source-preset"
                          compact
                          value={values.visualRelaySourcePreset}
                          onChange={(value) =>
                            selectVisualRelayPreset("source", value)
                          }
                          options={[
                            ...(visualRelayPresets?.source ?? []).map(
                              (preset) => ({
                                value: preset.id,
                                label: c(preset.label),
                                hint: c(preset.description),
                              }),
                            ),
                            {
                              value: "custom",
                              label: c("Custom"),
                              hint: c(
                                "Write custom source-medium instructions",
                              ),
                            },
                          ]}
                        />
                      </Field>
                      <Field
                        id="visual-relay-source-prefix"
                        label={c("Source instructions")}
                        error={displayedError("visualRelaySourcePrefix")}
                        hint={c(
                          "The first stage generates this intermediate medium. Editing the instructions switches the preset to Custom.",
                        )}
                        className="field--wide"
                      >
                        <textarea
                          id="visual-relay-source-prefix"
                          rows={3}
                          maxLength={MAX_VISUAL_RELAY_PREFIX_LENGTH + 1}
                          value={values.visualRelaySourcePrefix}
                          onChange={(event) =>
                            customizeVisualRelayPrefix(
                              "source",
                              event.target.value,
                            )
                          }
                          onBlur={() => touch("visualRelaySourcePrefix")}
                          aria-invalid={Boolean(
                            displayedError("visualRelaySourcePrefix"),
                          )}
                          aria-describedby={controlDescription(
                            "visual-relay-source-prefix",
                            displayedError("visualRelaySourcePrefix"),
                          )}
                        />
                      </Field>
                      <Field
                        id="visual-relay-target-preset"
                        label={c("Target medium")}
                        inline
                        hint={c("Use an exact built-in target template")}
                        className="field--wide"
                      >
                        <Select
                          id="visual-relay-target-preset"
                          compact
                          value={values.visualRelayTargetPreset}
                          onChange={(value) =>
                            selectVisualRelayPreset("target", value)
                          }
                          options={[
                            ...(visualRelayPresets?.target ?? []).map(
                              (preset) => ({
                                value: preset.id,
                                label: c(preset.label),
                                hint: c(preset.description),
                              }),
                            ),
                            {
                              value: "custom",
                              label: c("Custom"),
                              hint: c(
                                "Write custom target-medium instructions",
                              ),
                            },
                          ]}
                        />
                      </Field>
                      <Field
                        id="visual-relay-target-prefix"
                        label={c("Target instructions")}
                        error={displayedError("visualRelayTargetPrefix")}
                        hint={c(
                          "The second stage translates the intermediate into this medium. Editing the instructions switches the preset to Custom.",
                        )}
                        className="field--wide"
                      >
                        <textarea
                          id="visual-relay-target-prefix"
                          rows={3}
                          maxLength={MAX_VISUAL_RELAY_PREFIX_LENGTH + 1}
                          value={values.visualRelayTargetPrefix}
                          onChange={(event) =>
                            customizeVisualRelayPrefix(
                              "target",
                              event.target.value,
                            )
                          }
                          onBlur={() => touch("visualRelayTargetPrefix")}
                          aria-invalid={Boolean(
                            displayedError("visualRelayTargetPrefix"),
                          )}
                          aria-describedby={controlDescription(
                            "visual-relay-target-prefix",
                            displayedError("visualRelayTargetPrefix"),
                          )}
                        />
                      </Field>
                    </>
                  )}
                  {values.tiledRedrawEnabled && (
                    <Field
                      id="color-match-enabled"
                      label="ColorMatch"
                      inline
                      optional
                      hint={c(
                        "Matches tiled-redraw color back to the base render. It is unavailable when tiled redraw is disabled.",
                      )}
                      className="field--wide"
                    >
                      <label
                        className="field__switch"
                        htmlFor="color-match-enabled"
                      >
                        <input
                          id="color-match-enabled"
                          type="checkbox"
                          checked={values.colorMatchEnabled}
                          onChange={(event) =>
                            setColorMatchEnabled(event.target.checked)
                          }
                          aria-describedby={controlDescription(
                            "color-match-enabled",
                            undefined,
                            c(
                              "Matches tiled-redraw color back to the base render. It is unavailable when tiled redraw is disabled.",
                            ),
                          )}
                        />
                        <span>
                          {c(values.colorMatchEnabled ? "On" : "Off")}
                        </span>
                      </label>
                    </Field>
                  )}
                  {finalSize && (
                    <p className="pipeline-summary field--wide">
                      {c("Final image: {width} × {height}", finalSize)}
                    </p>
                  )}
                  {values.blendEnabled && (
                    <div
                      id="pipeline-blend-summary"
                      className="pipeline-stage-summary field--wide"
                    >
                      <span>{c("Final blend")}</span>
                      <strong>
                        {c("{percent}% conventional detail", {
                          percent: Math.round(Number(values.blendFactor) * 100),
                        })}
                      </strong>
                    </div>
                  )}
                </div>
              </SettingsSection>

              <SettingsSection
                id="settings-model"
                title={c("Model")}
                summary={
                  values.model.replace(/\.[^.]+$/, "") ||
                  c("Service checkpoint")
                }
                open={openSettings.has("model")}
                onToggle={() => toggleSettings("model")}
              >
                <div className="advanced-grid">
                  <Field
                    id="model"
                    label={c("Model")}
                    inline
                    error={displayedError("model")}
                    hint={modelHint}
                    className="field--wide"
                  >
                    {options ? (
                      <Select
                        id="model"
                        compact
                        invalid={Boolean(displayedError("model"))}
                        describedBy={controlDescription(
                          "model",
                          displayedError("model"),
                          modelHint,
                        )}
                        value={values.model}
                        onChange={(value) => setField("model", value)}
                        options={modelChoices.map((name) => ({
                          value: name,
                          label: name.replace(/\.[^.]+$/, ""),
                          hint: /\.[^.]+$/.exec(name)?.[0],
                        }))}
                      />
                    ) : (
                      <p className="field__hint">{c("Loading checkpoints…")}</p>
                    )}
                  </Field>
                </div>
              </SettingsSection>

              <SettingsSection
                  id="settings-style"
                  title={c("Style")}
                  summary={styleSummary}
                  open={openSettings.has("style")}
                  onToggle={() => toggleSettings("style")}
                >
                  <div className="advanced-grid">
                    <Field
                      id="style-stack"
                      label={c("Style stack")}
                      optional
                      error={displayedError("loras")}
                      hint={styleHint}
                      className="field--wide"
                    >
                      <div
                        className="lora-stack"
                        id="style-stack"
                        tabIndex={-1}
                        aria-invalid={Boolean(displayedError("loras"))}
                        aria-describedby={controlDescription(
                          "style-stack",
                          displayedError("loras"),
                          styleHint,
                        )}
                      >
                        {styleStack.length === 0 && (
                          <p className="lora-stack__empty">
                            {c(
                              "No visual style — the base checkpoint renders on its own.",
                            )}
                          </p>
                        )}
                        {styleStack.map((entry) => {
                          const item = semanticItemsByPath.get(entry.name);
                          const metadataHint = item?.guidance;
                          return (
                            <div className="lora-row" key={entry.name}>
                              <div className="lora-row__head">
                                {metadataHint ? (
                                  <Tooltip label={metadataHint} placement="top">
                                    <span
                                      className="lora-row__name lora-row__name--hint"
                                      tabIndex={0}
                                      aria-label={c("About {label}", {
                                        label: item?.label ?? entry.name,
                                      })}
                                    >
                                      {item?.label ??
                                        entry.name.replace(/\.[^.]+$/, "")}
                                      <Info size={13} aria-hidden="true" />
                                    </span>
                                  </Tooltip>
                                ) : (
                                  <Tooltip label={entry.name} placement="top">
                                    <span
                                      className="lora-row__name"
                                      tabIndex={0}
                                    >
                                      {item?.label ??
                                        entry.name.replace(/\.[^.]+$/, "")}
                                    </span>
                                  </Tooltip>
                                )}
                                <span className="lora-row__strength">
                                  {entry.strength.toFixed(2)}
                                </span>
                                <Tooltip
                                  label={c("Remove {label}", {
                                    label: item?.label ?? entry.name,
                                  })}
                                  placement="left"
                                >
                                  <button
                                    type="button"
                                    className="icon-button icon-button--quiet icon-button--danger"
                                    aria-label={c("Remove {label}", {
                                      label: item?.label ?? entry.name,
                                    })}
                                    onClick={() =>
                                      setLoras((current) =>
                                        current.filter(
                                          (candidate) =>
                                            candidate.name !== entry.name,
                                        ),
                                      )
                                    }
                                  >
                                    <X size={15} aria-hidden="true" />
                                  </button>
                                </Tooltip>
                              </div>
                              <input
                                className="slider"
                                type="range"
                                min={item?.min_strength ?? -MAX_LORA_STRENGTH}
                                max={item?.max_strength ?? MAX_LORA_STRENGTH}
                                step={item?.step ?? 0.05}
                                value={entry.strength}
                                aria-label={c("{label} strength", {
                                  label: item?.label ?? entry.name,
                                })}
                                onChange={(event) => {
                                  const strength = Number(event.target.value);
                                  setLoras((current) =>
                                    current.map((candidate) =>
                                      candidate.name === entry.name
                                        ? { ...candidate, strength }
                                        : candidate,
                                    ),
                                  );
                                }}
                              />
                            </div>
                          );
                        })}
                        {unusedStyles.length > 0 &&
                          stack.length < MAX_LORAS && (
                            <Select
                              id="style-add"
                              compact
                              ariaLabel={c("Add a style")}
                              value=""
                              placeholder={c("Add a style…")}
                              onChange={(path) => {
                                const selected = unusedStyles.find(
                                  (item) => item.path === path,
                                );
                                if (selected) {
                                  setLoras((current) => [
                                    ...current,
                                    {
                                      name: selected.path,
                                      strength: selected.default_strength,
                                      triggers: initialLoraTriggers(selected),
                                    },
                                  ]);
                                }
                              }}
                              options={unusedStyles.map((item) => ({
                                value: item.path,
                                label: item.label,
                                hint: styleOptionHint(item, locale),
                              }))}
                            />
                          )}
                      </div>
                    </Field>
                  </div>
                </SettingsSection>
              {characterItems.length > 0 && (
                <SettingsSection
                  id="settings-character"
                  title={c("Character")}
                  summary={characterSummary}
                  open={openSettings.has("character")}
                  onToggle={() => toggleSettings("character")}
                >
                  <div className="advanced-grid">
                    <Field
                      id="character"
                      label={c("Character")}
                      inline
                      hint={characterHint}
                      className="field--wide"
                    >
                      <Select
                        id="character"
                        compact
                        value={selectedCharacter?.name ?? ""}
                        placeholder={c("No character")}
                        onChange={setCharacter}
                        options={[
                          { value: "", label: c("No character") },
                          ...characterItems.map((item) => ({
                            value: item.path,
                            label: item.label,
                            hint:
                              item.trigger_words?.join(", ") ||
                              item.native_label ||
                              `v${item.version}`,
                          })),
                        ]}
                      />
                    </Field>
                  </div>
                </SettingsSection>
              )}

              {controlItems.length > 0 && (
                <SettingsSection
                  id="settings-human"
                  title={c("Human controls")}
                  summary={humanSummary}
                  open={openSettings.has("human")}
                  onToggle={() => toggleSettings("human")}
                >
                  <div className="semantic-controls">
                    <SemanticControlGroupList
                      groups={controlGroups}
                      idPrefix="human-control"
                      stack={stack}
                      onStrengthChange={setSemanticStrength}
                    />
                  </div>
                </SettingsSection>
              )}

              {imageControlItems.length > 0 && (
                <SettingsSection
                  id="settings-image"
                  title={c("Image")}
                  summary={imageSummary}
                  open={openSettings.has("image")}
                  onToggle={() => toggleSettings("image")}
                >
                  <div className="semantic-controls">
                    <SemanticControlGroupList
                      groups={imageControlGroups}
                      idPrefix="image-control"
                      stack={stack}
                      onStrengthChange={setSemanticStrength}
                    />
                  </div>
                </SettingsSection>
              )}

              <SettingsSection
                id="settings-sampling"
                title={c("Sampling")}
                summary={`${c("{count} steps", { count: stepsValue })} · ${values.sampler || c("loading")} / ${values.scheduler || c("loading")} · CFG ${values.cfg || c("loading")}`}
                open={openSettings.has("sampling")}
                onToggle={() => toggleSettings("sampling")}
              >
                <div className="advanced-grid">
                  <Field id="sampler" label={c("Sampler")} inline>
                    <Select
                      id="sampler"
                      compact
                      value={values.sampler}
                      onChange={(value) =>
                        setField(
                          "sampler",
                          value as GenerationFormValues["sampler"],
                        )
                      }
                      options={SAMPLERS.map((sampler) => ({
                        value: sampler,
                        label: sampler,
                      }))}
                    />
                  </Field>

                  <Field id="scheduler" label={c("Scheduler")} inline>
                    <Select
                      id="scheduler"
                      compact
                      value={values.scheduler}
                      onChange={(value) =>
                        setField(
                          "scheduler",
                          value as GenerationFormValues["scheduler"],
                        )
                      }
                      options={SCHEDULERS.map((scheduler) => ({
                        value: scheduler,
                        label: scheduler,
                      }))}
                    />
                  </Field>
                  <Field
                    id="cfg"
                    label="CFG"
                    inline
                    error={displayedError("cfg")}
                    hint={c("Must be 1 when negative guidance is enabled.")}
                  >
                    <input
                      id="cfg"
                      type="number"
                      inputMode="decimal"
                      min="0.01"
                      step="0.1"
                      value={values.cfg}
                      onChange={(event) => setField("cfg", event.target.value)}
                      onBlur={() => touch("cfg")}
                      placeholder={c("Required")}
                      aria-invalid={Boolean(displayedError("cfg"))}
                      aria-describedby={controlDescription(
                        "cfg",
                        displayedError("cfg"),
                        c("Must be 1 when negative guidance is enabled."),
                      )}
                    />
                  </Field>
                </div>
                <Field
                  id="steps"
                  label={c("Base steps")}
                  error={displayedError("steps")}
                  hint={stepsHint}
                  action={<span className="field__readout">{stepsValue}</span>}
                >
                  <input
                    id="steps"
                    className="slider"
                    type="range"
                    min={MIN_COMPOSER_STEPS}
                    max={MAX_COMPOSER_STEPS}
                    step={1}
                    value={stepsValue}
                    onChange={(event) => setField("steps", event.target.value)}
                    aria-invalid={Boolean(displayedError("steps"))}
                    aria-describedby={controlDescription(
                      "steps",
                      displayedError("steps"),
                      stepsHint,
                    )}
                  />
                  <div className="slider__scale" aria-hidden="true">
                    <span>{MIN_COMPOSER_STEPS}</span>
                    <span>{c("Faster · Finer")}</span>
                    <span>{MAX_COMPOSER_STEPS}</span>
                  </div>
                </Field>
                {pinnedSeed && (
                  <p className="seed-note" role="status">
                    <Dices size={15} aria-hidden="true" />
                    <span>
                      {c("Seed {seed} restored from the source.", {
                        seed: pinnedSeed,
                      })}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        restoredSeedRef.current = null;
                        setField("seed", "random");
                      }}
                    >
                      {c("Randomize")}
                    </button>
                  </p>
                )}
              </SettingsSection>

              <SettingsSection
                id="settings-negative"
                title={c("Negative prompt")}
                summary={`${c(values.negativePrompt.trim() ? "Prompt set" : "No negative prompt")} · ${guidanceSummary}`}
                open={openSettings.has("negative")}
                onToggle={() => toggleSettings("negative")}
              >
                  <div className="advanced-grid">
                    <Field
                      id="negative-prompt"
                      label={c("Prompt")}
                      optional
                      error={displayedError("negativePrompt")}
                      className="field--wide"
                    >
                      <input
                        id="negative-prompt"
                        type="text"
                        value={values.negativePrompt.replace(/[\r\n]+/g, ", ")}
                        onChange={(event) =>
                          setField("negativePrompt", event.target.value)
                        }
                        onFocus={prefillNegativePrompt}
                        onBlur={() => touch("negativePrompt")}
                        onPaste={handleNegativePromptPaste}
                        placeholder={c(NEGATIVE_PROMPT_SUGGESTION)}
                        aria-invalid={Boolean(displayedError("negativePrompt"))}
                        aria-describedby={controlDescription(
                          "negative-prompt",
                          displayedError("negativePrompt"),
                        )}
                      />
                    </Field>

                    <Field
                      id="negative-guidance-strength"
                      label={c("Strength")}
                      inline
                      error={displayedError("negativeGuidanceStrength")}
                      hint={c(
                        "Negative guidance strength, 0–1. Values above zero require a negative prompt.",
                      )}
                    >
                      <input
                        id="negative-guidance-strength"
                        type="number"
                        inputMode="decimal"
                        min="0"
                        max="1"
                        step="0.05"
                        value={values.negativeGuidanceStrength}
                        onChange={(event) =>
                          setField(
                            "negativeGuidanceStrength",
                            event.target.value,
                          )
                        }
                        onBlur={() => touch("negativeGuidanceStrength")}
                        placeholder={c("Required")}
                        aria-invalid={Boolean(
                          displayedError("negativeGuidanceStrength"),
                        )}
                        aria-describedby={controlDescription(
                          "negative-guidance-strength",
                          displayedError("negativeGuidanceStrength"),
                          c(
                            "Range 0–1. Values above zero require a negative prompt.",
                          ),
                        )}
                      />
                    </Field>

                    <Field
                      id="negative-guidance-steps"
                      label={c("Lead steps")}
                      inline
                      error={displayedError("negativeGuidanceSteps")}
                      hint={c(
                        "How many leading sampling steps evaluate negative guidance.",
                      )}
                    >
                      <input
                        id="negative-guidance-steps"
                        type="number"
                        inputMode="numeric"
                        min="1"
                        max="100"
                        step="1"
                        value={values.negativeGuidanceSteps}
                        onChange={(event) =>
                          setField("negativeGuidanceSteps", event.target.value)
                        }
                        onBlur={() => touch("negativeGuidanceSteps")}
                        placeholder={c("Required")}
                        aria-invalid={Boolean(
                          displayedError("negativeGuidanceSteps"),
                        )}
                        aria-describedby={controlDescription(
                          "negative-guidance-steps",
                          displayedError("negativeGuidanceSteps"),
                          c(
                            "How many leading sampling steps evaluate negative guidance.",
                          ),
                        )}
                      />
                    </Field>
                  </div>
              </SettingsSection>

              <SettingsSection
                id="settings-delivery"
                title={c("Delivery & safety")}
                summary={`${c(values.anatomyReview ? "Review on" : "Review off")} · ${c(values.finalCleanup ? "Cleanup on" : "Cleanup off")} · ${c(values.tonalBalance ? "Tonal balance on" : "Tonal balance off")} · ${outputFormatLabel}`}
                open={openSettings.has("delivery")}
                onToggle={() => toggleSettings("delivery")}
              >
                <div className="advanced-grid">
                  <Field
                    id="anatomy-review"
                    label={c("Anatomy review")}
                    inline
                    optional
                    hint={c(
                      "Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="anatomy-review">
                      <input
                        id="anatomy-review"
                        type="checkbox"
                        checked={values.anatomyReview}
                        onChange={(event) =>
                          setField("anatomyReview", event.target.checked)
                        }
                        aria-describedby={controlDescription(
                          "anatomy-review",
                          undefined,
                          c(
                            "Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken.",
                          ),
                        )}
                      />
                      <span>{c(values.anatomyReview ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  <Field
                    id="final-cleanup"
                    label={c("Final cleanup")}
                    inline
                    optional
                    hint={c(
                      "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="final-cleanup">
                      <input
                        id="final-cleanup"
                        type="checkbox"
                        checked={values.finalCleanup}
                        onChange={(event) =>
                          setField("finalCleanup", event.target.checked)
                        }
                        aria-describedby={controlDescription(
                          "final-cleanup",
                          undefined,
                          c(
                            "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.",
                          ),
                        )}
                      />
                      <span>{c(values.finalCleanup ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  <Field
                    id="final-cleanup-strength"
                    label={c("Cleanup strength")}
                    inline
                    error={displayedError("finalCleanupStrength")}
                    hint={c(
                      "0.4 is validated for 4096-pixel output; stronger values may soften fine textures.",
                    )}
                    className="field--wide"
                  >
                    <input
                      id="final-cleanup-strength"
                      type="number"
                      min="0"
                      max="1"
                      step="0.05"
                      value={values.finalCleanupStrength}
                      disabled={!values.finalCleanup}
                      onChange={(event) =>
                        setField("finalCleanupStrength", event.target.value)
                      }
                      onBlur={() => touch("finalCleanupStrength")}
                      aria-invalid={Boolean(
                        displayedError("finalCleanupStrength"),
                      )}
                      aria-describedby={controlDescription(
                        "final-cleanup-strength",
                        displayedError("finalCleanupStrength"),
                        c(
                          "0.4 is validated for 4096-pixel output; stronger values may soften fine textures.",
                        ),
                      )}
                    />
                  </Field>

                  <Field
                    id="tonal-balance"
                    label={c("Neutral tonal range")}
                    inline
                    optional
                    hint={c(
                      "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="tonal-balance">
                      <input
                        id="tonal-balance"
                        type="checkbox"
                        checked={values.tonalBalance}
                        onChange={(event) =>
                          setField("tonalBalance", event.target.checked)
                        }
                        aria-describedby={controlDescription(
                          "tonal-balance",
                          undefined,
                          c(
                            "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.",
                          ),
                        )}
                      />
                      <span>{c(values.tonalBalance ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  <Field
                    id="output-format"
                    label={c("Storage format")}
                    inline
                    error={displayedError("outputFormat")}
                  >
                    <Select
                      id="output-format"
                      compact
                      value={values.outputFormat}
                      onChange={(value) =>
                        setField(
                          "outputFormat",
                          value as GenerationFormValues["outputFormat"],
                        )
                      }
                      options={OUTPUT_FORMATS.map((format) => ({
                        value: format,
                        label: format === "jpg" ? "JPEG" : format.toUpperCase(),
                      }))}
                    />
                  </Field>
                </div>
              </SettingsSection>
            </div>
          </div>
        </aside>
      </form>
      {recipeEditorOpen && (
        <Modal
          title={c(
            selectedRecipe && !recipeDirty
              ? "Duplicate recipe"
              : "Save as new recipe",
          )}
          onClose={closeRecipeEditor}
          closeLabel={c("Close recipe editor")}
          closeDisabled={recipeBusy}
          className="recipe-switch-modal"
          initialFocusRef={recipeNameRef}
        >
          {recipeEditor(false)}
        </Modal>
      )}
      {confirmingRecipeAction === "defaults" && selectedRecipe && (
        <Modal
          title={c("Set default recipe")}
          onClose={closeRecipeManagementDialog}
          closeLabel={c("Close recipe dialog")}
          closeDisabled={recipeBusy}
          className="recipe-switch-modal"
          initialFocusRef={recipeManagementCancelRef}
        >
          <div className="recipe-switch-dialog">
            <p className="recipe-switch-dialog__message">
              {c("Use {name} for new renders?", {
                name: recipeDisplayName(selectedRecipe),
              })}
            </p>
            <div className="recipe-switch-dialog__actions">
              <button
                type="button"
                className="button button--secondary"
                ref={recipeManagementCancelRef}
                onClick={closeRecipeManagementDialog}
                disabled={recipeBusy}
              >
                {c("Cancel")}
              </button>
              <button
                type="button"
                className="button button--primary"
                onClick={() => void setAsDefault()}
                disabled={recipeBusy || !recipeDataReady}
              >
                {c("Set default")}
              </button>
            </div>
          </div>
        </Modal>
      )}
      {confirmingRecipeAction === "delete" && selectedRecipe && (
        <Modal
          title={c("Delete recipe")}
          onClose={closeRecipeManagementDialog}
          closeLabel={c("Close recipe dialog")}
          closeDisabled={recipeBusy}
          className="recipe-switch-modal"
          initialFocusRef={recipeManagementCancelRef}
        >
          <div className="recipe-switch-dialog">
            <p className="recipe-switch-dialog__message">
              {c("Delete {name}?", {
                name: recipeDisplayName(selectedRecipe),
              })}
            </p>
            <p className="recipe-switch-dialog__message">
              {c(
                "This removes the saved recipe. Current settings and prompt will stay on the canvas.",
              )}
            </p>
            <div className="recipe-switch-dialog__actions">
              <button
                type="button"
                className="button button--secondary"
                ref={recipeManagementCancelRef}
                onClick={closeRecipeManagementDialog}
                disabled={recipeBusy}
              >
                {c("Cancel")}
              </button>
              <button
                type="button"
                className="button button--danger"
                onClick={() => void deleteRecipe()}
                disabled={recipeBusy || !recipeDataReady}
              >
                {c("Delete")}
              </button>
            </div>
          </div>
        </Modal>
      )}
      {confirmingRecipeAction === "switch" && pendingRecipe && (
        <Modal
          title={c(
            switchCopyEditorOpen
              ? "Save a copy before switching"
              : "Unsaved recipe changes",
          )}
          onClose={cancelRecipeSwitch}
          closeLabel={c("Close recipe switch dialog")}
          closeDisabled={recipeBusy}
          className="recipe-switch-modal"
          initialFocusRef={recipeSwitchCancelRef}
        >
          {switchCopyEditorOpen ? (
            recipeEditor(true)
          ) : (
            <div className="recipe-switch-dialog">
              <>
                <p className="recipe-switch-dialog__message">
                  {selectedRecipe
                    ? c(
                        "Save changes to {name} before switching to {target}?",
                        {
                          name: recipeDisplayName(selectedRecipe),
                          target: recipeDisplayName(pendingRecipe),
                        },
                      )
                    : c(
                        "Save temporary settings before switching to {target}?",
                        {
                          target: recipeDisplayName(pendingRecipe),
                        },
                      )}
                </p>
                <div className="recipe-switch-dialog__actions">
                  <button
                    type="button"
                    className="button button--secondary"
                    ref={recipeSwitchCancelRef}
                    onClick={cancelRecipeSwitch}
                    disabled={recipeBusy}
                  >
                    {c("Cancel")}
                  </button>
                  <button
                    type="button"
                    className="button button--danger-quiet"
                    onClick={discardAndSwitchRecipe}
                    disabled={recipeBusy || !recipeDataReady}
                  >
                    {c("Discard & switch")}
                  </button>
                  {selectedRecipe &&
                  selectedRecipe.id !== originalRecipeId ? (
                    <button
                      type="button"
                      className="button button--primary"
                      onClick={() => void saveAndSwitchRecipe()}
                      disabled={recipeBusy || !recipeDataReady}
                    >
                      <Save size={15} aria-hidden="true" />
                      {c("Save & switch")}
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="button button--primary"
                      onClick={() => openRecipeEditor(true)}
                      disabled={recipeBusy || !recipeDataReady}
                    >
                      <BookmarkPlus size={15} aria-hidden="true" />
                      {c("Save copy & switch")}
                    </button>
                  )}
                </div>
              </>
            </div>
          )}
        </Modal>
      )}
    </div>
  );
}

function serviceWarningVisible(status: ServiceStatus | null): boolean {
  return Boolean(status && !status.ready && status.state !== "running");
}

export const CreateView = memo(
  CreateViewComponent,
  (previous, next) =>
    serviceWarningVisible(previous.status) ===
      serviceWarningVisible(next.status) &&
    Boolean(previous.statusError) === Boolean(next.statusError) &&
    previous.remix?.token === next.remix?.token &&
    previous.onRemixHandled === next.onRemixHandled &&
    previous.onDraftChange === next.onDraftChange &&
    previous.onDraftFlush === next.onDraftFlush &&
    previous.onAccepted === next.onAccepted &&
    previous.onNotify === next.onNotify,
);
