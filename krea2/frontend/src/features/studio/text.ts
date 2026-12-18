import type { Locale } from "../../i18n";

export type ComposerTextParams = Record<string, string | number>;
export type ComposerTranslate = (
  key: string,
  params?: ComposerTextParams,
) => string;

const ZH_COMPOSER_TEXT: Record<string, string> = {
  "Processing flow": "处理流程",
  "Stage connections": "阶段连接",
  "fan-in: multiple inputs · fan-out: shared output": "fan-in：多个输入合并 · fan-out：一个输出复用",
  "Text": "文本",
  "References": "参考图",
  "Final image": "最终图像",
  "Decode": "解码",
  "Sample": "采样并解码",
  "Conditioning": "条件输入",
  "Base render": "基础生成",
  "Review": "检查",
  "Upscale & blend": "放大与混合",
  "Base + SeedVR2 to blend": "基础图 + SeedVR2 合并",
  "Finishing": "最终处理",
  "Save": "保存",
  "Stages run in order. Direct upscale cannot be combined with tiled redraw, SeedVR2, or blend.": "阶段按顺序执行。直接放大不能与分块重绘、SeedVR2 或混合同时使用。",
  "Direct model upscale": "直接模型放大",
  "Redraw scale": "重绘倍率",
  "Redraw steps": "重绘步数",
  "ColorMatch settings": "ColorMatch 设置",
  "Color matching": "颜色匹配方式",
  "Color match strength": "颜色匹配强度",
  "SeedVR2 model": "SeedVR2 模型",
  "Maximum resolution": "最大分辨率",
  "Conventional detail": "常规细节",
  "0 keeps SeedVR2; 1 uses all conventional detail. 0.4 is the default.": "0 保留 SeedVR2；1 完全使用常规细节。默认 0.4。",
  "Blend mode": "混合模式",
  "Blend models": "混合模型",
  "Blend upscaler": "混合放大模型",
  "Optional refiner": "可选精修模型",
  "A 1x model can refine conventional detail before blending.": "可用 1x 模型在混合前精修常规细节。",
  "Plan details": "生成详情",
  "Image editing": "图像编辑",
  "The selected model does not support the current edit mode; edit inputs were cleared.": "所选模型不支持当前编辑模式，已清除编辑输入。",
  "Source image": "源图",
  "Mask": "遮罩",
  "MOSS workflow": "MOSS 工作流",
  "Two-pass (experimental)": "两阶段（实验）",
  "Standard is unchanged. Two-pass is experimental and does not replace existing recipes.": "标准流程保持不变。两阶段流程为实验功能，不替换现有配方。",
  "Experimental: 12 coarse steps, 2x latent resize, then 16 refinement steps. Requested size is the refined image size.": "实验流程：12 步基础生成、潜空间放大 2 倍，再精修 16 步。所选尺寸为精修后的图像尺寸。",
  "Base generation": "基础生成",
  "Advanced settings": "高级设置",
  "{mode}: {steps} steps, euler / simple, CFG 1. Controlled by mode.": "{mode}：{steps} 步，euler / simple，CFG 1，由模式固定。",
  "Style Reference fixes steps and CFG; other sampling controls remain available.": "风格参考固定步数与 CFG，其余采样参数仍可调整。",
  "Model upscale": "模型放大",
  "Upscale with a dedicated model, without diffusion redraw": "使用专用模型放大，不进行扩散重绘",
  "Image enhancements": "画面增强",
  "Tonal correction": "色调校正",
  Seed: "种子",
  "Generation checks": "生成检查",
  "Saving": "保存设置",
  "Optional enhancements": "按需开启，不改变放大方式",
  "Off by default": "默认关闭",
  "Optional enhancements for any recipe. Choose when DLSS runs.": "可附加到任意配方，DLSS 的处理顺序可选。",
  Restoration: "图像修复",
  "Choose one same-resolution finishing method. Neural modes require locally installed weights.":
    "选择一种不改变尺寸的最终处理方式。神经网络模式需要本地安装权重。",
  "Smart sharpen": "智能锐化",
  "SCUNet quality": "SCUNet 高质量降噪",
  "SCUNet texture": "SCUNet 纹理降噪",
  "DnCNN fast": "DnCNN 快速降噪",
  "Restoration strength": "修复强度",
  "1 applies the full result; lower values blend more of the original image back in.":
    "1 表示完整应用处理结果；较低数值会混回更多原图。",
  "Processing order": "处理顺序",
  "Final step (default)": "最后处理（默认）",
  "Before upscaling": "放大前",
  "DLSS 5 before upscaling": "DLSS 5 · 放大前",
  "Before upscaling runs once on the base image, after generation checks. Final step runs after upscaling and all other enhancements.":
    "放大前：生成检查通过后，在基础图像上执行一次。最后处理：在放大及其他增强完成后执行。",
  "Bright natural": "明亮自然",
  "Restore recommended": "恢复推荐",
  "Advanced DLSS settings": "DLSS 高级设置",
  "Intensity": "强度",
  "Tone": "色调",
  "Structure": "结构",
  "Skin response": "肤质响应",
  "Automatic mask": "自动遮罩",
  "Model upscale + DLSS 5": "模型放大 + DLSS 5",
  "Upscale directly to 4K, then enhance with DLSS5NR": "直接使用模型放大至 4K，再以 DLSS5NR 增强",
  "Upscale model": "放大模型",
  "SwinIR classical x4 · Fidelity": "SwinIR 经典 x4 · 保真",
  "Highest-fidelity reconstruction for faces, text, diagrams, and source-preserving work.":
    "面向人脸、文字、图表及原图保真工作的高保真重建。",
  "NomosWebPhoto · Fast photo": "NomosWebPhoto · 快速照片增强",
  "Fast photographic enhancement with stronger texture changes.":
    "快速增强照片质感，但纹理变化更明显。",
  "Output longest side": "输出长边",
  "DLSS 5 final enhancement": "DLSS 5 最终增强",
  "DLSS 5 intensity": "DLSS 5 强度",
  "Runs DLSS5NR without changing image size. Requires locally installed weights.":
    "运行 DLSS5NR，不改变图像尺寸。需要本地安装模型权重。",
  "0.5 is the bright-natural default. Lower values preserve more of the source; 0 leaves it unchanged.":
    "明亮自然预设的默认强度为 0.5。较低的值保留更多原图特征；0 表示不做改变。",
  "DLSS 5 defaults": "DLSS 5 默认设置",
  "Reset to bright natural": "重置为明亮自然",
  "DLSS 5 style": "DLSS 5 风格",
  "Style 0 (recommended)": "风格 0（推荐）",
  "Style 1": "风格 1",
  "Style 2": "风格 2",
  "DLSS 5 tone": "DLSS 5 色调",
  "DLSS 5 structure": "DLSS 5 结构",
  "DLSS 5 skin response": "DLSS 5 肤质响应",
  "DLSS 5 automatic mask": "DLSS 5 自动遮罩",
  "DLSS 5 seed": "DLSS 5 种子",
  "Tone conditioning from 0 to 2. Bright natural uses 1.5; this is not an exposure adjustment.":
    "色调条件范围为 0 到 2。明亮自然预设使用 1.5；这不是曝光调整。",
  "Structure conditioning from 0 to 2. Keep 1 for the recommended natural response.":
    "结构条件范围为 0 到 2。推荐保留为 1，以获得自然响应。",
  "Negative values use automatic skin conditioning. 0 to 2 sets a fixed response, not skin brightness.":
    "负值使用自动肤质条件。0 到 2 设置固定响应，而不是肤色亮度。",
  "Uses automatic mask conditioning. Disable for manual structure conditioning; skin response is then ignored.":
    "使用自动遮罩条件。关闭后使用手动结构条件，肤质响应将被忽略。",
  "Use 0 for bright natural, any integer up to 4294967295, or generation to follow the image seed. Each batch image increments it.":
    "明亮自然预设使用 0，可填入不大于 4294967295 的整数，或输入 generation 跟随图像种子。批次中每张图像依次递增。",
  "About {label}": "关于{label}",
  Optional: "可选",
  "Neutral 0": "中性 0",
  "Off 0": "关闭 0",
  "Automatic prompt trigger": "自动提示词触发短语",
  "Choose one required prompt trigger": "请选择一个必需的提示词触发短语",
  "Choose one automatic prompt trigger": "请选择一个自动提示词触发短语",
  "Optional trigger": "可选触发短语",
  "Optional triggers": "可选触发短语",
  "Automatic LoRA triggers": "自动 LoRA 触发词",
  "These prefixes are added only when you generate. Your prompt stays unchanged.":
    "这些前缀只在生成时添加；你输入的提示词保持不变。",
  "Required trigger": "必需触发词",
  "Available triggers": "可选触发词",
  "Enable {trigger}": "启用触发词 {trigger}",
  "Disable {trigger}": "停用触发词 {trigger}",
  "Remove trigger {trigger}": "移除触发词 {trigger}",
  "Remove trigger for {label}": "移除{label}的触发词",
  "Add trigger": "添加触发词",
  "Add trigger for {label}": "为{label}添加触发词",
  "Trigger: {trigger}": "触发短语：{trigger}",
  "Concept trigger required": "需要选择概念触发短语",
  "Trigger added by default": "默认添加触发词",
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
  "Queue each non-empty line separately": "将每个非空行分别加入队列",
  "Each line uses the same generation settings. Multiline mode accepts up to 2 MB total; each non-empty line remains limited to 32,768 characters.":
    "每一行都使用相同的生成设置。多行模式总大小最多为 2 MB；每个非空行仍最多包含 32,768 个字符。",
  "{count} prompt ready": "已准备 {count} 条提示词",
  "{count} prompts ready": "已准备 {count} 条提示词",
  "Over the 2 MB limit": "已超过 2 MB 上限",
  "Review prompt size": "检查提示词大小",
  "Queue {count} prompt": "将 {count} 条提示词加入队列",
  "Queue {count} prompts": "将 {count} 条提示词加入队列",
  "Queued {count} prompt": "已将 {count} 条提示词加入队列",
  "Queued {count} prompts": "已将 {count} 条提示词加入队列",
  "Queued {queued} of {total} prompts":
    "已将 {queued}/{total} 条提示词加入队列",
  "{count} prompt could not be queued. {error}":
    "有 {count} 条提示词无法加入队列。{error}",
  "{count} prompts could not be queued. {error}":
    "有 {count} 条提示词无法加入队列。{error}",
  "Failed line {lines}: {error}": "第 {lines} 行提交失败：{error}",
  "Failed lines {lines}: {error}": "第 {lines} 行提交失败：{error}",
  "Could not queue these prompts": "无法将这些提示词加入队列",
  "Line {line}: {error}": "第 {line} 行：{error}",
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
  "Structure reference": "结构参考图",
  "Style reference": "风格参考",
  "Style Reference is unavailable on this worker.":
    "此工作节点暂不支持风格参考。",
  "Use one or two images to carry visual language, texture, palette, and lighting into a new composition.":
    "使用一张或两张图片，将视觉语言、质感、色调和光线带入新的构图。",
  "Style Reference keeps the selected model, sampler, and scheduler while using 8 steps and CFG 1. One character and compatible Style, Human, or Image adapters can remain active; strong adapters may soften the transferred style.":
    "风格参考会保留当前模型、采样器与调度器，并使用 8 步和 CFG 1；可继续启用一个角色及清单标记兼容的风格、人物或图像适配器，较强适配器可能弱化风格迁移。",
  "Style Reference accepts at most two images.":
    "风格参考最多接受两张图片。",
  "Choose a different second reference image.":
    "请选择另一张不同的第二参考图。",
  "Add one or two Style Reference images.":
    "请添加一张或两张风格参考图。",
  "Style reference {number} preview":
    "风格参考图 {number} 预览",
  "Reference {number}": "参考图 {number}",
  Ready: "已就绪",
  Replace: "替换",
  "Remove style reference {number}":
    "移除风格参考图 {number}",
  "Choose reference": "选择参考图",
  "Add second reference": "添加第二张参考图",
  "Swap order": "交换顺序",
  "{count} style reference": "{count} 张风格参考图",
  "{count} style references": "{count} 张风格参考图",
  "Visual guidance": "视觉引导",
  "Enable visual guidance": "启用视觉引导",
  "Guidance source": "引导来源",
  "Two-stage": "二阶段",
  "Two-stage fidelity": "二阶段保真度",
  "Generated reference": "系统生成参考图",
  "Uploaded reference": "上传参考图",
  "Reference image": "参考图",
  "Use either a generated intermediate or an uploaded image to guide composition.":
    "使用系统生成的中间图或上传的参考图来引导构图。",
  "Generate an intermediate image, then translate it to the target medium.":
    "先生成中间图，再将其转换为目标媒介。",
  "Use an uploaded image directly for Depth guidance.":
    "直接使用上传图片进行 Depth 引导。",
  "Depth keeps the reference layout and pose while your prompt controls the new image. Use one reference at a time.":
    "Depth 会保留参考图的布局与姿势，提示词用于控制新图。每次只能使用一张参考图。",
  "Upload a reference image before generating.":
    "请先上传参考图再生成。",
  "Structure reference preview": "结构参考图预览",
  "Depth reference ready": "深度参考图已就绪",
  "Normalized upload": "已标准化上传图",
  "Remove structure reference": "移除结构参考图",
  "Uploading reference…": "正在上传参考图…",
  "Structure strength": "结构强度",
  "Reference fidelity": "参考图保真度",
  "High fidelity": "高保真",
  "Fast preserves structure; High fidelity also retains identity and source details.":
    "快速模式保留结构；高保真模式还会加强人物身份和原图细节。",
  "Preserve composition and pose with visual grounding and Depth.":
    "通过视觉定位和 Depth 保留构图与姿势。",
  "Also use Identity guidance and a clean source latent to retain the subject more closely.":
    "同时使用身份引导和原图 clean latent，更准确地保留主体。",
  "Depth keeps the reference layout and pose while your prompt controls the new image.":
    "Depth 会保留参考图的布局和姿势，新图内容由提示词控制。",
  "Higher values follow depth more strictly; lower values give the prompt more freedom.":
    "数值越高越严格遵循深度结构；数值越低，提示词发挥空间越大。",
  "Requires CFG 1. Visual Relay, negative guidance, anatomy review, and tiled redraw must be off.":
    "要求 CFG 为 1，并关闭 Visual Relay、负向引导、人体结构审查和分块重绘。",
  "Uploading a reference turns generated-reference transfer off. Requires CFG 1; negative guidance, anatomy review, and tiled redraw must be off.":
    "上传参考图后会关闭系统生成参考图转换。要求 CFG 为 1，并关闭负向引导、人体结构审查和分块重绘。",
  "The uploaded image is used directly as the reference. Requires CFG 1; negative guidance, anatomy review, and tiled redraw must be off.":
    "上传图片会直接作为参考图。要求 CFG 为 1，并关闭负向引导、人体结构审查和分块重绘。",
  "Upload an image to preserve its layout": "上传图片以保留其布局",
  "Depth · {width} × {height}": "Depth · {width} × {height}",
  "{mode} · Depth · {width} × {height}":
    "{mode} · Depth · {width} × {height}",
  "Generated reference · {mode}": "系统生成参考图 · {mode}",
  "Two-stage · {mode}": "二阶段 · {mode}",
  "Reference image · choose an image": "参考图 · 请选择图片",
  "Reference unavailable · replace or remove":
    "参考图不可用 · 请替换或移除",
  "Off · generate directly": "关闭 · 直接生成",
  unknown: "未知",
  "Structure reference is unavailable on this worker.":
    "此工作节点暂不支持结构参考图。",
  "Choose a PNG, JPEG, or WebP image.":
    "请选择 PNG、JPEG 或 WebP 图片。",
  "Image must be at most {size}.": "图片大小不能超过 {size}。",
  Custom: "自定义",
  "{count} base model is available on this machine.":
    "本机可用 {count} 个基础模型。",
  "{count} base models are available on this machine.":
    "本机可用 {count} 个基础模型。",
  "Choose a base model": "请选择基础模型",
  "Decode VAE": "解码 VAE",
  "Qwen Image VAE (recommended)": "Qwen Image VAE（推荐）",
  "Controls final pixel decoding only. Qwen Image VAE remains responsible for image and reference encoding.":
    "仅控制最终像素解码；图像与参考图编码仍固定使用 Qwen Image VAE。",
  "Loading decode VAEs…": "正在加载解码 VAE…",
  "Filename or model ID only; paths are not accepted.":
    "只能使用文件名或模型 ID，不接受路径。",
  "Adapter stack full at {count}.": "适配器堆栈已达到 {count} 个上限。",
  "Selected visual styles are blended after character controls.":
    "所选视觉风格会在角色控制之后混合。",
  "Custom controls": "自定义控制",
  "No character": "无角色",
  "Select one named character and adjust its weight.":
    "选择一个具名角色，并调整角色权重。",
  "Character weight": "角色权重",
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
  "Anatomy check on": "人体检查已开启",
  "Anatomy check off": "人体检查已关闭",
  "Artifact cleanup on": "杂纹清理已开启",
  "Artifact cleanup off": "杂纹清理已关闭",
  "Tonal correction on": "色调校正已开启",
  "Tonal correction off": "色调校正已关闭",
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
  "Render behavior": "渲染行为",
  Performance: "性能",
  Variation: "变化程度",
  Standard: "标准",
  Fast: "快速",
  Stable: "稳定",
  Explore: "探索",
  "Full quality": "完整质量",
  "4-step": "4 步",
  "More variety": "更多变化",
  "Repeatable style": "稳定风格",
  "Standard preserves recipe sampling; Fast uses a fixed four-step distilled program.":
    "标准模式保留配方采样设置；快速模式使用固定的四步蒸馏程序。",
  "Stable preserves the selected style; Explore uses the base model and increases variation across seeds.":
    "稳定模式保留所选风格；探索模式使用基础模型并提高不同种子之间的变化。",
  "Fixed 4-step distilled rendering for lower latency.":
    "使用固定的 4 步蒸馏渲染来降低延迟。",
  "Uses the SDA adapter only during the first two steps to increase variation across seeds.":
    "仅在前两步使用 SDA 适配器，提高不同种子之间的变化。",
  "Standard and Stable preserve the recipe's model, styles, and advanced sampling.":
    "标准与稳定模式会保留配方中的模型、风格和高级采样设置。",
  "{mode} uses a fixed sampling program.": "{mode}使用固定的采样程序。",
  "Switch to Standard and Stable to edit these advanced controls.":
    "切换到标准与稳定模式后可编辑这些高级控制。",
  "Image pipeline": "图像流程",
  "Output processing": "输出处理",
  "Choose how the generated image is processed before delivery.":
    "选择生成图像在交付前的处理方式。",
  "Two-stage style transfer": "两阶段风格转换",
  "Base render steps": "基础图生成步数",
  "MOSS-Image-SFT: 50 steps, CFG 3, Euler, shift 5.":
    "MOSS-Image-SFT：50 步，CFG 3，Euler，偏移 5。",
  "Moody MOSS V2: 25 steps, CFG 3, Euler, beta schedule, 3 MP.":
    "Moody MOSS V2：25 步，CFG 3，Euler，beta 调度，3 MP。",
  "PornMaster MOSS V2: 25 steps, CFG 2.5, ER-SDE, simple schedule, 1 MP.":
    "PornMaster MOSS V2：25 步，CFG 2.5，ER-SDE，simple 调度，1 MP。",
  "MOSS DMD: 8 steps, no CFG, Euler, shift 5.":
    "MOSS DMD：8 步，无 CFG，Euler，偏移 5。",
  "Content to avoid": "要避免的内容",
  "Negative guidance strength": "负向引导强度",
  "Steps using negative guidance": "应用负向引导的前几步",
  "Finishing & safety checks": "成品处理与安全检查",
  "Check anatomy and retry": "人体结构检查与重试",
  "Artifact cleanup": "画面杂纹清理",
  "Automatic tonal correction": "自动色调校正",
  "Collapse all": "全部收起",
  "Expand all": "全部展开",
  Image: "图像",
  Framing: "画幅",
  "Choose framing": "选择画幅",
  "No framing choices are available. The configured output size will be used.":
    "当前没有可选画幅，将使用服务配置的输出尺寸。",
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
  Fidelity: "高保真转换",
  "Generates an intermediate first, then translates it to the target medium. Selecting it removes an uploaded reference.":
    "先生成中间图，再转译为目标媒介；选择此项会移除当前上传的参考图。",
  "Generates an intermediate first, then translates it to the target medium.":
    "先生成中间图，再转译为目标媒介。",
  "Generate the requested image directly.":
    "直接生成所请求的图像。",
  "Faster. Preserves composition with a reference image and depth guidance.":
    "速度更快；使用参考图和深度引导保留构图。",
  "Slower. Adds identity guidance to preserve the subject more closely.":
    "速度较慢；增加身份引导，更准确地保留主体。",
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
  "Finish preset": "收尾预设",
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

export function composerText(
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
