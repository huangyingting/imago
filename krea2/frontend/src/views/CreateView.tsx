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
import { IdentityReferenceInput } from "../components/IdentityReferenceInput";
import { Modal } from "../components/Modal";
import { Select } from "../components/Select";
import { SettingsSection } from "../components/SettingsSection";
import { Tooltip } from "../components/Tooltip";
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
  MIN_COMPOSER_STEPS,
  OUTPUT_FORMATS,
  SCHEDULERS,
  SAMPLERS,
  clampSteps,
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
  ComposerOptions,
  GenerationDefaults,
  Recipe,
  RecipeDraft,
  IdentityReference,
  Job,
  LoraCollectionItem,
  LoraSelection,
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
  "Uncategorized adapter.": "未分类的适配器。",
  Other: "其他",
  "Face transfer is unavailable because its local models are not ready.":
    "本地换脸模型尚未就绪，暂时无法使用换脸。",
  "Could not load {surface} configuration: {error}":
    "无法加载{surface}配置：{error}",
  "Could not load recipes": "无法加载配方",
  "Recipe saved": "配方已保存",
  "{name} is ready to reuse.": "{name} 已可复用。",
  "Recipe updated": "配方已更新",
  "{name} now matches the canvas.": "{name} 现已与当前画布设置一致。",
  "Could not update recipe": "无法更新配方",
  "Recipe deleted": "配方已删除",
  "{name} was removed.": "已移除 {name}。",
  "Could not delete recipe": "无法删除配方",
  "Default recipe changed": "默认配方已更改",
  "{name} will be used for new jobs and source renders.":
    "新任务和来源渲染将使用 {name}。",
  "Could not change default recipe": "无法更改默认配方",
  "Wait for the reference images to finish preparing.":
    "请等待参考图处理完成。",
  "Choose a clear subject image for Identity Edit.":
    "请为身份编辑选择一张主体清晰的图像。",
  "Queued for generation": "已加入生成队列",
  "You will be notified the moment it is ready.": "生成完成后会立即通知你。",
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
  "{width} × {height} · kept within Identity Edit’s 2 MP base limit.":
    "{width} × {height} · 保持在身份编辑 200 万像素的基础限制内。",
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
  "Subject ready": "主体已就绪",
  "Subject required": "需要主体图",
  "Base only": "仅基础生成",
  Off: "关闭",
  On: "开启",
  Studio: "创作",
  "Face transfer": "换脸",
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
  "Transfer face": "开始换脸",
  Generate: "生成",
  "Face transfer settings": "换脸设置",
  "Generation settings": "生成设置",
  "Transfer setup": "换脸设置",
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
  References: "参考图",
  "Identity Edit": "身份编辑",
  "Choose a clear subject face and optionally a scene. References stay on this machine and use the dedicated identity pipeline.":
    "请选择一张主体面部清晰的图像，并可选添加场景图。参考图仅保存在本机，并使用专用身份流程。",
  "Recent references could not be loaded:": "无法加载最近参考图：",
  Subject: "主体",
  "Use a clear image with one prominent face.":
    "使用一张只有一个突出面部的清晰图像。",
  "Scene / composition": "场景／构图",
  "Add a composition reference only when needed.": "仅在需要时添加构图参考图。",
  "Guides layout and environment and may compete with the prompt. Leave empty when the prompt defines a different scene.":
    "用于引导布局和环境，可能与提示词竞争。若提示词描述了不同场景，请留空。",
  "The required local face-transfer models are unavailable.":
    "所需的本地换脸模型不可用。",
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
  "Storage format": "存储格式",
  "Pipeline preset": "流程预设",
  "Selects a complete built-in enhancement flow.": "选择一套完整的内置增强流程。",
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
  "Legacy tiled redraw + SeedVR2 + Blend": "旧版分块重绘 + SeedVR2 + 混合",
  "Schema-3 compatibility settings without ColorMatch":
    "不含 ColorMatch 的 Schema 3 兼容设置",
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

interface IdentityInputState {
  file: File | null;
  reference: IdentityReference | null;
  loading: boolean;
  error: string | null;
}

function identityInputState(
  reference: IdentityReference | null = null,
): IdentityInputState {
  return { file: null, reference, loading: false, error: null };
}

function mergeIdentityReferences(
  ...groups: Array<readonly (IdentityReference | null | undefined)[]>
): IdentityReference[] {
  const seen = new Set<string>();
  const merged: IdentityReference[] = [];
  for (const group of groups) {
    for (const reference of group) {
      if (!reference || seen.has(reference.id)) continue;
      seen.add(reference.id);
      merged.push(reference);
    }
  }
  return merged;
}

/** Pixels remain internal while still providing a stable value for the ratio
 * selector and off-catalogue remixes. */
function sizeKey(width: number | string, height: number | string) {
  return `${width}x${height}`;
}

function finalOutputSize(
  values: GenerationFormValues,
): { width: number; height: number } | null {
  let width = Number(values.width);
  let height = Number(values.height);
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return null;
  }
  if (values.tiledRedrawEnabled) {
    const factor = Number(values.tiledRedrawUpscaleBy);
    if (!Number.isFinite(factor) || factor <= 0) return null;
    width = Math.round((width * factor) / 8) * 8;
    height = Math.round((height * factor) / 8) * 8;
  }
  if (values.seedvr2Enabled) {
    const target = Number(values.seedvr2Resolution);
    const maximum = Number(values.seedvr2MaxResolution);
    if (
      !Number.isFinite(target) ||
      !Number.isFinite(maximum) ||
      target <= 0 ||
      maximum <= 0
    ) {
      return null;
    }
    let scale = target / Math.min(width, height);
    if (Math.max(width, height) * scale > maximum) {
      scale = maximum / Math.max(width, height);
    }
    width = Math.round(width * scale);
    height = Math.round(height * scale);
    width -= width % 16;
    height -= height % 16;
  }
  return { width, height };
}

const LEGACY_LORA_PATHS: Record<string, string> = {
  "human-controls/loraholic-nsfw-helper-slider__v1.0.0.safetensors":
    "image-controls/loraholic-nsfw-helper-slider__v1.0.0.safetensors",
};

function migrateLoraPaths(entries: LoraSelection[]): LoraSelection[] {
  return entries.map((entry) => ({
    ...entry,
    name: LEGACY_LORA_PATHS[entry.name] ?? entry.name,
  }));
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
    outputSubdir: defaults.output.subdir,
    outputFormat: defaults.output.format,
    loras: migrateLoraPaths(params.loras),
    ...(defaults.enhancement
      ? generationFormFromEnhancement(defaults.enhancement)
      : {}),
  };
}

function formFromRecipe(
  current: GenerationFormValues,
  recipe: Recipe,
): GenerationFormValues {
  const params = recipe.params;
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
    outputSubdir: recipe.output.subdir,
    outputFormat: recipe.output.format ?? current.outputFormat,
    loras: migrateLoraPaths(params.loras),
    ...(recipe.enhancement
      ? generationFormFromEnhancement(recipe.enhancement)
      : {}),
  };
}

function recipeFormSnapshot(values: GenerationFormValues): string {
  return JSON.stringify({ ...values, prompt: "" });
}

const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";
const SHOW_TECHNICAL_ENHANCEMENT_SETTINGS = false;
const SHOW_IDENTITY_EDIT_IN_STUDIO = false;
const SETTINGS_GROUPS = [
  "upscale",
  "model",
  "sampling",
  "style",
  "image",
  "character",
  "human",
  "identity",
  "negative",
  "delivery",
  "blend",
] as const;
type SettingsGroup = (typeof SETTINGS_GROUPS)[number];

const SETTINGS_FIELDS: Record<SettingsGroup, readonly GenerationField[]> = {
  model: ["model"],
  character: ["loras"],
  human: ["loras"],
  image: ["loras"],
  style: ["loras"],
  identity: [],
  negative: [
    "negativePrompt",
    "negativeGuidanceStrength",
    "negativeGuidanceSteps",
  ],
  sampling: ["steps", "sampler", "scheduler", "cfg"],
  delivery: ["anatomyReview", "outputSubdir", "outputFormat"],
  upscale: [
    "dimensions",
    "width",
    "height",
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
  blend: [
    "blendEnabled",
    "blendUpscaleModel",
    "blendRefinerModel",
    "blendFactor",
    "blendMode",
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
  const overridesRef = useRef<Partial<GenerationFormValues>>({
    ...initialOverrides,
    ...(initialOverrides.loras
      ? { loras: migrateLoraPaths(initialOverrides.loras) }
      : {}),
  });
  const [values, setValues] = useState<GenerationFormValues>(() => ({
    ...INITIAL_GENERATION_FORM,
    ...overridesRef.current,
  }));
  const [identityEnabled, setIdentityEnabled] = useState(
    () =>
      SHOW_IDENTITY_EDIT_IN_STUDIO &&
      Boolean(
        initialDraft?.identityEnabled ||
          initialRemix?.identity?.subject,
      ),
  );
  const [identityInputs, setIdentityInputs] = useState<{
    subject: IdentityInputState;
    scene: IdentityInputState;
  }>(() => ({
    subject: identityInputState(
      initialRemix?.identity?.subject ??
        initialDraft?.identity?.subject ??
        null,
    ),
    scene: identityInputState(
      initialRemix?.identity?.scene ?? initialDraft?.identity?.scene ?? null,
    ),
  }));
  const [identityReferences, setIdentityReferences] = useState<
    IdentityReference[]
  >(() =>
    mergeIdentityReferences([
      initialRemix?.identity?.subject ?? initialDraft?.identity?.subject,
      initialRemix?.identity?.scene ?? initialDraft?.identity?.scene,
    ]),
  );
  const [identityLibraryError, setIdentityLibraryError] = useState<
    string | null
  >(null);
  const identityUploadSequenceRef = useRef({ subject: 0, scene: 0 });
  const identityLibraryRequestedRef = useRef(false);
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
    image: null,
  });
  const descriptionRequestRef = useRef(0);
  const generationValues = useMemo(
    () =>
      identityEnabled
        ? {
            ...values,
            sampler: "euler" as const,
            scheduler: "simple" as const,
            loras: [],
            tiledRedrawEnabled: false,
            colorMatchEnabled: false,
          }
        : values,
    [identityEnabled, values],
  );
  const latestValuesRef = useRef(values);
  latestValuesRef.current = values;
  const latestGenerationValuesRef = useRef(generationValues);
  latestGenerationValuesRef.current = generationValues;
  const validation = useMemo(
    () => validateGenerationForm(generationValues, locale),
    [generationValues, locale],
  );
  const settingsValidation = useMemo(
    () => validateGenerationSettings(generationValues, locale),
    [generationValues, locale],
  );
  const formRef = useRef<HTMLFormElement>(null);
  const recipeNameRef = useRef<HTMLInputElement>(null);
  const saveRecipeRef = useRef<HTMLButtonElement>(null);
  const recipeMenuRef = useRef<HTMLDivElement>(null);
  const recipeMenuButtonRef = useRef<HTMLButtonElement>(null);
  const recipeEditorReturnTargetRef = useRef<"save" | "more">("save");
  const recipeSwitchCancelRef = useRef<HTMLButtonElement>(null);
  const recipeManagementCancelRef = useRef<HTMLButtonElement>(null);
  const restoreRecipeFocusRef = useRef(false);
  const standardSizes = options?.sizes ?? [];
  const identitySizes = options?.identity_edit?.sizes ?? [];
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
  const sizes = identityEnabled
    ? identitySizes
    : selectedEnhancementPreset?.sizes ??
      carriedPresetSizes ??
      standardSizes;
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
      identityEnabled,
      identity: {
        subject: identityInputs.subject.reference,
        scene: identityInputs.scene.reference,
      },
    });
  }, [
    values,
    selectedRecipeId,
    identityEnabled,
    identityInputs.subject.reference,
    identityInputs.scene.reference,
    onDraftChange,
  ]);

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

  useEffect(() => {
    if (!recipeMenuOpen) {
      return;
    }
    const frame = window.requestAnimationFrame(() => {
      recipeMenuRef.current
        ?.querySelector<HTMLButtonElement>("button")
        ?.focus({ preventScroll: true });
    });
    const closeOutside = (event: PointerEvent) => {
      if (
        event.target instanceof Node &&
        !recipeMenuRef.current?.contains(event.target)
      ) {
        setRecipeMenuOpen(false);
      }
    };
    const closeOnEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") {
        return;
      }
      event.preventDefault();
      setRecipeMenuOpen(false);
      recipeMenuButtonRef.current?.focus({ preventScroll: true });
    };
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [recipeMenuOpen]);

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
    if (
      !identityEnabled ||
      !options?.identity_edit.available ||
      identityLibraryRequestedRef.current
    ) {
      return;
    }
    identityLibraryRequestedRef.current = true;
    const controller = new AbortController();
    api
      .identityReferences(controller.signal)
      .then((response) => {
        setIdentityLibraryError(null);
        setIdentityReferences((current) =>
          mergeIdentityReferences(current, response.references),
        );
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          identityLibraryRequestedRef.current = false;
          setIdentityLibraryError(errorMessage(error));
        }
      });
    return () => {
      controller.abort();
      identityLibraryRequestedRef.current = false;
    };
  }, [identityEnabled, options?.identity_edit.available]);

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

  const setEnhancementField = useCallback(
    <K extends keyof GenerationFormValues>(
      field: K,
      value: GenerationFormValues[K],
    ) => {
      overridesRef.current = {
        ...overridesRef.current,
        [field]: value,
        enhancementPreset: "custom",
        enhancementRevision: "",
      };
      setValues((current) => ({
        ...current,
        [field]: value,
        enhancementPreset: "custom",
        enhancementRevision: "",
      }));
      setSubmitError(null);
    },
    [],
  );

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

  const setIdentityFile = async (role: "subject" | "scene", file: File) => {
    const sequence = identityUploadSequenceRef.current[role] + 1;
    identityUploadSequenceRef.current[role] = sequence;
    const validationError = localizedImageError(descriptionImageError(file), t);
    setIdentityInputs((current) => ({
      ...current,
      [role]: {
        file: validationError ? null : file,
        reference: null,
        loading: !validationError,
        error: validationError,
      },
    }));
    setSubmitError(null);
    if (validationError) {
      return;
    }
    try {
      const response = await api.uploadIdentityReference(file);
      if (identityUploadSequenceRef.current[role] !== sequence) {
        return;
      }
      setIdentityInputs((current) => ({
        ...current,
        [role]: {
          file: null,
          reference: response.reference,
          loading: false,
          error: null,
        },
      }));
      setIdentityReferences((current) =>
        mergeIdentityReferences([response.reference], current),
      );
      setIdentityLibraryError(null);
    } catch (error) {
      if (identityUploadSequenceRef.current[role] !== sequence) {
        return;
      }
      setIdentityInputs((current) => ({
        ...current,
        [role]: {
          file,
          reference: null,
          loading: false,
          error: errorMessage(error),
        },
      }));
    }
  };

  const clearIdentityFile = (role: "subject" | "scene") => {
    identityUploadSequenceRef.current[role] += 1;
    setIdentityInputs((current) => ({
      ...current,
      [role]: identityInputState(),
    }));
    setSubmitError(null);
  };

  const selectIdentityReference = (
    role: "subject" | "scene",
    reference: IdentityReference,
  ) => {
    identityUploadSequenceRef.current[role] += 1;
    setIdentityInputs((current) => ({
      ...current,
      [role]: identityInputState(reference),
    }));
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
        image: null,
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
      image: null,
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
        image: response.image,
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
      image: null,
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
  const publishedStyleItems = semanticItems.filter(
    (item) => item.kind === "style",
  );
  const legacyStyleItems = (
    options && options.lora_collections === undefined ? options.loras : []
  ).map<LoraCollectionItem>((path) => ({
    id: path,
    label: path.replace(/\.[^.]+$/, ""),
    path,
    version: "",
    description: c("Uncategorized adapter."),
    default_strength: 0.5,
    min_strength: -MAX_LORA_STRENGTH,
    max_strength: MAX_LORA_STRENGTH,
    recommended_min_strength: -MAX_LORA_STRENGTH,
    recommended_max_strength: MAX_LORA_STRENGTH,
    step: 0.05,
    default_visible: true,
    sensitive: false,
    compatibility: {},
  }));
  const styleItems = [...publishedStyleItems, ...legacyStyleItems];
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
    ...formFromRecipe(INITIAL_GENERATION_FORM, recipe),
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
      recipeFormSnapshot(generationValues);
  const currentRecipeSnapshot = recipeFormSnapshot(generationValues);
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
      ...formFromRecipe(latestValuesRef.current, recipe),
      ...(recipe.id === originalRecipeId &&
      restoredSeedRef.current !== null
        ? { seed: restoredSeedRef.current }
        : {}),
    };
    let next = identityEnabled
      ? remapFraming(recipeValues, standardSizes, identitySizes)
      : recipeValues;
    if (identityEnabled && next.tiledRedrawEnabled) {
      const compatible = options?.enhancement?.presets.find(
        (preset) => preset.id === "seedvr2-blend",
      );
      next = compatible
        ? {
            ...next,
            ...generationFormFromEnhancement(compatible.settings),
          }
        : {
            ...next,
            enhancementPreset: "custom",
            enhancementRevision: "",
            tiledRedrawEnabled: false,
            colorMatchEnabled: false,
          };
    }
    overridesRef.current = next;
    setValues(next);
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
    const submittedValues = recipeFormSnapshot(generationValues);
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
          recipeFormSnapshot(latestGenerationValuesRef.current) ===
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
        description: c("{name} is ready to reuse.", {
          name: response.recipe.name,
        }),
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
        description: c("{name} now matches the canvas.", {
          name: response.recipe.name,
        }),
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
    const submittedValues = recipeFormSnapshot(generationValues);
    if (!targetId || !(await updateRecipe())) {
      return;
    }
    if (
      recipeFormSnapshot(latestGenerationValuesRef.current) !== submittedValues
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
        latestGenerationValuesRef.current,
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
        description: c("{name} was removed.", {
          name: deletedRecipe.name,
        }),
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
      const selectedName = recipeDisplayName(selectedRecipe);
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
        description: c("{name} will be used for new jobs and source renders.", {
          name: selectedName,
        }),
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
    const nextValidation = validateGenerationForm(generationValues, locale);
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
    if (identityEnabled) {
      if (identityInputs.subject.loading || identityInputs.scene.loading) {
        setSubmitError(c("Wait for the reference images to finish preparing."));
        return;
      }
      if (!identityInputs.subject.reference) {
        setIdentityInputs((current) => ({
          ...current,
          subject: {
            ...current.subject,
            error:
              current.subject.error ??
              c("Choose a clear subject image for Identity Edit."),
          },
        }));
        window.requestAnimationFrame(() => {
          formRef.current
            ?.querySelector<HTMLInputElement>("#identity-subject")
            ?.focus();
        });
        return;
      }
      nextValidation.payload.identity = {
        subject: identityInputs.subject.reference.id,
        ...(identityInputs.scene.reference
          ? { scene: identityInputs.scene.reference.id }
          : {}),
      };
    }

    setSubmitting(true);
    try {
      const response = await api.submitJob(nextValidation.payload);
      onNotify({
        tone: "success",
        title: c("Queued for generation"),
        description: c("You will be notified the moment it is ready."),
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
    if (group === "blend") return false;
    if (group === "identity") return SHOW_IDENTITY_EDIT_IN_STUDIO;
    if (
      identityEnabled &&
      ["character", "human", "image", "style"].includes(group)
    ) {
      return false;
    }
    if (group === "character") return characterItems.length > 0;
    if (group === "human") return controlItems.length > 0;
    if (group === "image") return imageControlItems.length > 0;
    return true;
  });
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const identityBusy =
    identityInputs.subject.loading || identityInputs.scene.loading;
  const identitySubjectError =
    identityInputs.subject.error ??
    (attempted && identityEnabled && !identityInputs.subject.reference
      ? c("Choose a clear subject image for Identity Edit.")
      : null);
  const finalSize = finalOutputSize(values);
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
            onClick={() =>
              void createRecipe(
                recipeName.trim(),
                recipeDescription.trim(),
              )
            }
          >
            {recipeBusy && (
              <LoaderCircle className="spin" size={15} aria-hidden="true" />
            )}
            {c(
              recipeBusy
                ? "Saving…"
                : switching
                  ? "Save & switch"
                  : "Save recipe",
            )}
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
                  {selectedRecipe &&
                    (!recipeDirty ||
                      selectedRecipe.id !== originalRecipeId) && (
                      <div
                        className="recipe-actions-menu"
                        ref={recipeMenuRef}
                        onBlur={(event) => {
                          if (
                            !event.currentTarget.contains(event.relatedTarget)
                          ) {
                            setRecipeMenuOpen(false);
                          }
                        }}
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
                          <span
                            className="prompt-trigger-tag"
                            key={entry.name}
                            title={item.label}
                          >
                            {available[0]}
                          </span>
                        ) : (
                          <div
                            className="prompt-trigger-select"
                            key={entry.name}
                            title={item.label}
                          >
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
                        ),
                      ];
                    }
                    return available.map((trigger) => {
                      const enabled = active.includes(trigger);
                      return (
                        <button
                          key={`${entry.name}:${trigger}`}
                          type="button"
                          className="prompt-trigger-chip"
                          aria-pressed={enabled}
                          aria-label={c(
                            enabled
                              ? "Disable {trigger}"
                              : "Enable {trigger}",
                            { trigger },
                          )}
                          title={item.label}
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
                  {descriptionDialog.loading
                    ? c("Describing…")
                    : c("Describe image")}
                </button>
                <button
                  type="submit"
                  className="button button--primary button--generate"
                  disabled={
                    submitting ||
                    identityBusy ||
                    defaults === null ||
                    (identityEnabled && !options?.identity_edit.available)
                  }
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
                  {submitting ? c("Submitting…") : c("Generate")}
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
                        ...(options?.enhancement?.presets ?? [])
                          .filter(
                            (preset) =>
                              !identityEnabled ||
                              !preset.settings.tiled_redraw.enabled,
                          )
                          .map((preset) => ({
                            value: preset.id,
                            label: c(preset.label),
                            hint: c(preset.description),
                          })),
                      ]}
                    />
                  </Field>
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

                  {SHOW_TECHNICAL_ENHANCEMENT_SETTINGS && (
                    <>
                  <Field
                    id="tiled-redraw-enabled"
                    label={c("Tiled redraw")}
                    inline
                    hint={c("Native tiled redraw. It runs before SeedVR2.")}
                    error={displayedError("tiledRedrawEnabled")}
                  >
                    <label
                      className="field__switch"
                      htmlFor="tiled-redraw-enabled"
                    >
                      <input
                        id="tiled-redraw-enabled"
                        type="checkbox"
                        checked={values.tiledRedrawEnabled}
                        disabled={identityEnabled}
                        onChange={(event) => {
                          setEnhancementField(
                            "tiledRedrawEnabled",
                            event.target.checked,
                          );
                          if (
                            !event.target.checked &&
                            values.colorMatchEnabled
                          ) {
                            setEnhancementField("colorMatchEnabled", false);
                          }
                        }}
                      />
                      <span>{c(values.tiledRedrawEnabled ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  <Field id="seedvr2-enabled" label="SeedVR2" inline>
                    <label className="field__switch" htmlFor="seedvr2-enabled">
                      <input
                        id="seedvr2-enabled"
                        type="checkbox"
                        checked={values.seedvr2Enabled}
                        onChange={(event) => {
                          setEnhancementField(
                            "seedvr2Enabled",
                            event.target.checked,
                          );
                          if (!event.target.checked && values.blendEnabled) {
                            setEnhancementField("blendEnabled", false);
                          }
                        }}
                      />
                      <span>{c(values.seedvr2Enabled ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  {values.tiledRedrawEnabled && (
                    <fieldset className="control-group field--wide">
                      <legend>{c("Tiled redraw settings")}</legend>
                      <div className="advanced-grid">
                        <Field
                          id="tiled-redraw-model"
                          label={c("Upscaler")}
                          inline
                          error={displayedError("tiledRedrawUpscaleModel")}
                        >
                          <Select
                            id="tiled-redraw-model"
                            compact
                            value={values.tiledRedrawUpscaleModel}
                            onChange={(value) =>
                              setEnhancementField(
                                "tiledRedrawUpscaleModel",
                                value,
                              )
                            }
                            options={[
                              values.tiledRedrawUpscaleModel,
                              ...(options?.enhancement?.upscale_models ?? []),
                            ]
                              .filter(
                                (name, index, all) =>
                                  Boolean(name) && all.indexOf(name) === index,
                              )
                              .map((name) => ({
                                value: name,
                                label: name.replace(/\.[^.]+$/, ""),
                              }))}
                          />
                        </Field>
                        <Field
                          id="tiled-redraw-scale"
                          label={c("Scale")}
                          inline
                          error={displayedError("tiledRedrawUpscaleBy")}
                        >
                          <input
                            id="tiled-redraw-scale"
                            type="number"
                            min="0.01"
                            step="0.1"
                            value={values.tiledRedrawUpscaleBy}
                            onChange={(event) =>
                              setEnhancementField(
                                "tiledRedrawUpscaleBy",
                                event.target.value,
                              )
                            }
                          />
                        </Field>
                        <Field
                          id="tiled-redraw-steps"
                          label={c("Steps")}
                          inline
                          error={displayedError("tiledRedrawSteps")}
                        >
                          <input
                            id="tiled-redraw-steps"
                            type="number"
                            min="1"
                            max="100"
                            step="1"
                            value={values.tiledRedrawSteps}
                            onChange={(event) =>
                              setEnhancementField(
                                "tiledRedrawSteps",
                                event.target.value,
                              )
                            }
                          />
                        </Field>
                        <Field
                          id="tiled-redraw-denoise"
                          label={c("Denoise")}
                          inline
                          error={displayedError("tiledRedrawDenoise")}
                        >
                          <input
                            id="tiled-redraw-denoise"
                            type="number"
                            min="0"
                            max="1"
                            step="0.05"
                            value={values.tiledRedrawDenoise}
                            onChange={(event) =>
                              setEnhancementField(
                                "tiledRedrawDenoise",
                                event.target.value,
                              )
                            }
                          />
                        </Field>
                        <Field
                          id="tiled-redraw-sampler"
                          label={c("Sampler")}
                          inline
                        >
                          <Select
                            id="tiled-redraw-sampler"
                            compact
                            value={values.tiledRedrawSampler}
                            onChange={(value) =>
                              setEnhancementField("tiledRedrawSampler", value)
                            }
                            options={(options?.enhancement?.samplers ?? []).map(
                              (name) => ({ value: name, label: name }),
                            )}
                          />
                        </Field>
                        <Field
                          id="tiled-redraw-scheduler"
                          label={c("Scheduler")}
                          inline
                        >
                          <Select
                            id="tiled-redraw-scheduler"
                            compact
                            value={values.tiledRedrawScheduler}
                            onChange={(value) =>
                              setEnhancementField("tiledRedrawScheduler", value)
                            }
                            options={(
                              options?.enhancement?.schedulers ?? []
                            ).map((name) => ({ value: name, label: name }))}
                          />
                        </Field>
                        <Field
                          id="tiled-redraw-traversal"
                          label={c("Traversal")}
                          inline
                        >
                          <Select
                            id="tiled-redraw-traversal"
                            compact
                            value={values.tiledRedrawTraversal}
                            onChange={(value) =>
                              setEnhancementField("tiledRedrawTraversal", value)
                            }
                            options={["checkerboard", "linear", "disabled"].map(
                              (name) => ({ value: name, label: name }),
                            )}
                          />
                        </Field>
                        <Field
                          id="color-match-enabled"
                          label="ColorMatch"
                          inline
                          error={displayedError("colorMatchEnabled")}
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
                                setEnhancementField(
                                  "colorMatchEnabled",
                                  event.target.checked,
                                )
                              }
                            />
                            <span>
                              {c(values.colorMatchEnabled ? "On" : "Off")}
                            </span>
                          </label>
                        </Field>
                        {values.colorMatchEnabled && (
                          <>
                            <Field
                              id="color-match-method"
                              label={c("Color method")}
                              inline
                            >
                              <Select
                                id="color-match-method"
                                compact
                                value={values.colorMatchMethod}
                                onChange={(value) =>
                                  setEnhancementField("colorMatchMethod", value)
                                }
                                options={(
                                  options?.enhancement?.color_match_methods ??
                                  []
                                ).map((name) => ({ value: name, label: name }))}
                              />
                            </Field>
                            <Field
                              id="color-match-strength"
                              label={c("Color strength")}
                              inline
                              error={displayedError("colorMatchStrength")}
                            >
                              <input
                                id="color-match-strength"
                                type="number"
                                min="0"
                                max="1"
                                step="0.01"
                                value={values.colorMatchStrength}
                                onChange={(event) =>
                                  setEnhancementField(
                                    "colorMatchStrength",
                                    event.target.value,
                                  )
                                }
                              />
                            </Field>
                          </>
                        )}
                      </div>
                    </fieldset>
                  )}

                  {values.seedvr2Enabled && (
                    <fieldset className="control-group field--wide">
                      <legend>{c("SeedVR2 settings")}</legend>
                      <div className="advanced-grid">
                        <Field
                          id="seedvr2-model"
                          label={c("Checkpoint")}
                          inline
                          error={displayedError("seedvr2Model")}
                        >
                          <Select
                            id="seedvr2-model"
                            compact
                            value={values.seedvr2Model}
                            onChange={(value) =>
                              setEnhancementField("seedvr2Model", value)
                            }
                            options={[
                              values.seedvr2Model,
                              ...(options?.enhancement?.seedvr2_models ?? []),
                            ]
                              .filter(
                                (name, index, all) =>
                                  Boolean(name) && all.indexOf(name) === index,
                              )
                              .map((name) => ({
                                value: name,
                                label: name.replace(/\.[^.]+$/, ""),
                              }))}
                          />
                        </Field>
                        <Field
                          id="seedvr2-resolution"
                          label={c("Target")}
                          inline
                          error={displayedError("seedvr2Resolution")}
                        >
                          <input
                            id="seedvr2-resolution"
                            type="number"
                            min="1"
                            step="32"
                            value={values.seedvr2Resolution}
                            onChange={(event) =>
                              setEnhancementField(
                                "seedvr2Resolution",
                                event.target.value,
                              )
                            }
                          />
                        </Field>
                        <Field
                          id="seedvr2-max-resolution"
                          label={c("Long-edge cap")}
                          inline
                          error={displayedError("seedvr2MaxResolution")}
                        >
                          <input
                            id="seedvr2-max-resolution"
                            type="number"
                            min="1"
                            step="32"
                            value={values.seedvr2MaxResolution}
                            onChange={(event) =>
                              setEnhancementField(
                                "seedvr2MaxResolution",
                                event.target.value,
                              )
                            }
                          />
                        </Field>
                        <Field
                          id="seedvr2-color-correction"
                          label={c("Color correction")}
                          inline
                        >
                          <Select
                            id="seedvr2-color-correction"
                            compact
                            value={values.seedvr2ColorCorrection}
                            onChange={(value) =>
                              setEnhancementField(
                                "seedvr2ColorCorrection",
                                value,
                              )
                            }
                            options={(
                              options?.enhancement?.color_corrections ?? []
                            ).map((name) => ({ value: name, label: name }))}
                          />
                        </Field>
                      </div>
                    </fieldset>
                  )}
                    </>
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
                                  <span
                                    className="lora-row__name"
                                    title={entry.name}
                                  >
                                    {item?.label ??
                                      entry.name.replace(/\.[^.]+$/, "")}
                                  </span>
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

              {SHOW_IDENTITY_EDIT_IN_STUDIO && (
                <SettingsSection
                  id="settings-identity"
                  title={c("Identity Edit")}
                  summary={
                    identityEnabled
                      ? identityInputs.subject.reference
                        ? c("Subject ready")
                        : c("Subject required")
                      : c("Off")
                  }
                  open={openSettings.has("identity")}
                  onToggle={() => toggleSettings("identity")}
                >
                  <div className="advanced-grid">
                    <Field
                      id="identity-enabled"
                      label={c("Identity Edit")}
                      inline
                      className="field--wide"
                    >
                      <label
                        className="field__switch"
                        htmlFor="identity-enabled"
                      >
                        <input
                          id="identity-enabled"
                          type="checkbox"
                          checked={identityEnabled}
                          disabled={!options?.identity_edit.available}
                          onChange={(event) =>
                            setIdentityEnabled(event.target.checked)
                          }
                        />
                        <span>{c(identityEnabled ? "On" : "Off")}</span>
                      </label>
                    </Field>
                    {identityEnabled && options?.identity_edit.available ? (
                      <div className="identity-inputs field--wide">
                        <p>
                          {c(
                            "Choose a clear subject face and optionally a scene. References stay on this machine and use the dedicated identity pipeline.",
                          )}
                        </p>
                        {identityLibraryError && (
                          <p className="identity-inputs__error" role="status">
                            {c("Recent references could not be loaded:")}{" "}
                            {identityLibraryError}
                          </p>
                        )}
                        <IdentityReferenceInput
                          id="identity-subject"
                          label={c("Subject")}
                          description={c(
                            "Use a clear image with one prominent face.",
                          )}
                          file={identityInputs.subject.file}
                          reference={identityInputs.subject.reference}
                          loading={identityInputs.subject.loading}
                          error={identitySubjectError}
                          references={identityReferences}
                          onFile={(file) =>
                            void setIdentityFile("subject", file)
                          }
                          onSelect={(reference) =>
                            selectIdentityReference("subject", reference)
                          }
                          onClear={() => clearIdentityFile("subject")}
                        />
                        <IdentityReferenceInput
                          id="identity-scene"
                          label={c("Scene / composition")}
                          description={c(
                            "Add a composition reference only when needed.",
                          )}
                          notice={c(
                            "Guides layout and environment and may compete with the prompt. Leave empty when the prompt defines a different scene.",
                          )}
                          optional
                          file={identityInputs.scene.file}
                          reference={identityInputs.scene.reference}
                          loading={identityInputs.scene.loading}
                          error={identityInputs.scene.error}
                          references={identityReferences}
                          onFile={(file) => void setIdentityFile("scene", file)}
                          onSelect={(reference) =>
                            selectIdentityReference("scene", reference)
                          }
                          onClear={() => clearIdentityFile("scene")}
                        />
                      </div>
                    ) : identityEnabled ? (
                      <p className="identity-inputs__error field--wide">
                        {c(
                          "The required local face-transfer models are unavailable.",
                        )}
                      </p>
                    ) : null}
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
                      disabled={identityEnabled}
                      value={identityEnabled ? "euler" : values.sampler}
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
                      disabled={identityEnabled}
                      value={identityEnabled ? "simple" : values.scheduler}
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
                summary={`${c(values.anatomyReview ? "Review on" : "Review off")} · ${outputFormatLabel}`}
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

              {SHOW_TECHNICAL_ENHANCEMENT_SETTINGS && (
              <SettingsSection
                id="settings-blend"
                title={c("Blend")}
                summary={c("Off")}
                open={openSettings.has("blend")}
                onToggle={() => toggleSettings("blend")}
              >
                <div className="advanced-grid">
                  <Field
                    id="blend-enabled"
                    label={c("Final blend")}
                    inline
                    hint={c(
                      "Blends a conventional model upscale into SeedVR2 output.",
                    )}
                    error={displayedError("blendEnabled")}
                  >
                    <label className="field__switch" htmlFor="blend-enabled">
                      <input
                        id="blend-enabled"
                        type="checkbox"
                        checked={values.blendEnabled}
                        disabled={!values.seedvr2Enabled}
                        onChange={(event) =>
                          setEnhancementField(
                            "blendEnabled",
                            event.target.checked,
                          )
                        }
                      />
                      <span>{c(values.blendEnabled ? "On" : "Off")}</span>
                    </label>
                  </Field>
                  {values.blendEnabled && (
                    <>
                      <Field
                        id="blend-upscale-model"
                        label={c("Upscaler")}
                        inline
                        error={displayedError("blendUpscaleModel")}
                      >
                        <Select
                          id="blend-upscale-model"
                          compact
                          value={values.blendUpscaleModel}
                          onChange={(value) =>
                            setEnhancementField("blendUpscaleModel", value)
                          }
                          options={[
                            values.blendUpscaleModel,
                            ...(options?.enhancement?.upscale_models ?? []),
                          ]
                            .filter(
                              (name, index, all) =>
                                Boolean(name) && all.indexOf(name) === index,
                            )
                            .map((name) => ({
                              value: name,
                              label: name.replace(/\.[^.]+$/, ""),
                            }))}
                        />
                      </Field>
                      <Field
                        id="blend-refiner-model"
                        label={c("Refiner")}
                        inline
                        optional
                        error={displayedError("blendRefinerModel")}
                      >
                        <Select
                          id="blend-refiner-model"
                          compact
                          value={values.blendRefinerModel}
                          placeholder={c("No refiner")}
                          onChange={(value) =>
                            setEnhancementField("blendRefinerModel", value)
                          }
                          options={[
                            { value: "", label: c("No refiner") },
                            ...[
                              values.blendRefinerModel,
                              ...(options?.enhancement?.upscale_models ?? []),
                            ]
                              .filter(
                                (name, index, all) =>
                                  Boolean(name) && all.indexOf(name) === index,
                              )
                              .map((name) => ({
                                value: name,
                                label: name.replace(/\.[^.]+$/, ""),
                              })),
                          ]}
                        />
                      </Field>
                      <Field
                        id="blend-factor"
                        label={c("Strength")}
                        inline
                        error={displayedError("blendFactor")}
                      >
                        <input
                          id="blend-factor"
                          type="number"
                          min="0"
                          max="1"
                          step="0.05"
                          value={values.blendFactor}
                          onChange={(event) =>
                            setEnhancementField(
                              "blendFactor",
                              event.target.value,
                            )
                          }
                        />
                      </Field>
                      <Field id="blend-mode" label={c("Mode")} inline>
                        <Select
                          id="blend-mode"
                          compact
                          value={values.blendMode}
                          onChange={(value) =>
                            setEnhancementField("blendMode", value)
                          }
                          options={(
                            options?.enhancement?.blend_modes ?? []
                          ).map((name) => ({ value: name, label: name }))}
                        />
                      </Field>
                    </>
                  )}
                </div>
              </SettingsSection>
              )}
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
