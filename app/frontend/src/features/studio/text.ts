import { isMessageKey, serviceText, translate, type Locale } from "../../i18n";

export type ComposerTextParams = Record<string, string | number>;
export type ComposerTranslate = (
  key: string,
  params?: ComposerTextParams,
) => string;

const ZH_COMPOSER_TEXT: Record<string, string> = {
  "{model} (not installed)": "{model}（未安装）",
  "Draft only": "仅生成草稿",
  "Parameters": "参数",
  "Expand prompt editor": "展开编辑区",
  "Restore prompt editor": "恢复默认高度",
  "Parameter groups": "参数分组",
  "Show recent creations": "展开近期成片",
  "Hide recent creations": "收起近期成片",
  "Stages run in order. Direct upscale cannot be combined with tiled redraw, SeedVR2, or blend.": "各阶段按顺序执行。纯模型直出放大不能与分块重绘、SeedVR2 或细节混合同时开启。",
  "Direct model upscale": "纯模型直出放大",
  "Enlarge directly with an upscale model only. Fastest, without AI redraw.": "只用放大模型直接拉大分辨率，不做 AI 重绘，速度最快。",
  "Pull tiled-redraw colors back to match the original image.": "把分块重绘后的色调拉回原图，避免偏色。",
  "SeedVR2": "AI 超清放大（SeedVR2）",
  "AI diffusion super-resolution to 4K for rich, realistic textures.": "用扩散超分模型放大到 4K，生成自然逼真的皮肤与材质纹理。",
  "Mix a conventional upscaler into SeedVR2 to keep faces and edges crisp.": "把常规放大模型的结果按比例叠回 SeedVR2，稳住五官、发丝与清晰边缘。",
  "Redraw scale": "重绘倍率",
  "Redraw steps": "重绘步数",
  "ColorMatch settings": "色彩对齐设置",
  "Color matching": "色彩对齐方式",
  "Color match strength": "对齐强度",
  "SeedVR2 model": "SeedVR2 模型",
  "Maximum resolution": "最大分辨率",
  "Conventional detail": "常规细节占比",
  "0% keeps pure SeedVR2; 100% uses only the conventional upscaler. 30–40% balances natural skin and crisp edges.": "0% 全用 SeedVR2，100% 全用常规放大；常用 30%–40% 兼顾自然肤质与清晰轮廓。",
  "Blend preset": "细节模型预设",
  "Recommended upscaler and refiner pairing for conventional detail.": "推荐的放大与 1× 精修组合；也可以展开下方“自定义模型”手动搭配。",
  "Custom models": "自定义模型",
  "Conventional upscaler used for the detail branch.": "用于生成常规细节分支的放大模型。",
  "Fast natural skin": "快速自然肤质",
  "Fastest (~1s), natural skin pores, no stripes or color shift.": "最快（约 1 秒），毛孔自然，无条纹无色偏。",
  "Fast natural skin + 1x clarity": "快速自然肤质 + 1× 清晰精修",
  "Adds clean 1x clarity refinement (~1.6s total) without spots or grid artifacts.": "叠加干净的 1× 清晰精修（总计约 1.6 秒），不起斑、无网格。",
  "Fast 2x smooth": "极速原生 2× 柔顺",
  "Native 2x upscale (~0.9s) with smooth skin transitions.": "原生 2× 放大（约 0.9 秒），肤色过渡柔顺。",
  "Portrait filmic skin": "人像电影肤质",
  "Dedicated portrait model for soft, filmic human skin (~25s).": "专用人像模型，皮肤过渡柔和自然、富电影感（约 25 秒）。",
  "Portrait filmic skin + 1x clarity": "人像电影肤质 + 1× 清晰精修",
  "Soft filmic portrait skin with clean 1x clarity refinement (~26s).": "柔和电影感人像肤质，叠加干净的 1× 清晰精修（约 26 秒）。",
  "SuperScale 1x · Clean clarity refiner": "SuperScale 1× · 纯净清晰精修",
  "Clean 1x micro-clarity refiner (~0.6s at 4K) without skin spots or grid artifacts.": "干净的 1× 清晰度精修模型（4K 约 0.6 秒），不起斑无网格。",
  "Portrait crisp detail": "人像高清细节",
  "Dedicated portrait model for crisp lashes, hair, and fine pores (~25s).": "专用人像模型，睫毛、发丝与毛孔清晰无条纹（约 25 秒）。",
  "Clean HQ photography": "纯净高清摄影",
  "High-fidelity photography and portraits with near-zero color shift (~24s).": "通用摄影与人像兼优，近零色偏、细节纯净（约 24 秒）。",
  "Archival fidelity (SwinIR)": "极高保真（SwinIR）",
  "Non-GAN reconstruction for maximum source fidelity (~13s).": "非 GAN 经典超分，最大程度忠实还原原图（约 13 秒）。",
  "UltraSharp V2 Lite · Fast natural skin": "UltraSharp V2 Lite · 快速自然肤质",
  "Fastest natural skin pores and crisp detail without stripes or color shift.": "最快自然毛孔与清晰细节，无条纹无色偏。",
  "NomosUni 2x · Fast smooth": "NomosUni 2× · 极速柔顺",
  "Native 2x upscale with smooth skin transitions and no downscale aliasing.": "原生 2× 放大，肤色过渡柔顺且无缩图混叠。",
  "FaceUp DAT · Portrait filmic skin": "FaceUp DAT · 人像电影肤质",
  "Dedicated portrait model for soft, natural filmic human skin.": "专用人像模型，呈现柔和自然的电影感肤质。",
  "FaceUp Sharp DAT · Portrait crisp detail": "FaceUp Sharp DAT · 人像高清细节",
  "Dedicated portrait model for crisp eyelashes, hair, and fine skin pores.": "专用人像模型，呈现清晰睫毛、发丝与细腻毛孔。",
  "Nomos2 HQ ATD · Clean photography": "Nomos2 HQ ATD · 纯净摄影",
  "High-fidelity clean photography and portraits with near-zero color shift.": "高保真纯净摄影与人像，近乎零色偏。",
  "Blend mode": "混合模式",
  "Blend upscaler": "放大模型",
  "Optional refiner": "1× 精修模型（可选）",
  "A 1x model can refine conventional detail before blending.": "可选：在混合前再做一遍同尺寸 1× 清晰度微调（不改变分辨率）。",
  "Invalid: 1x required": "无效：必须使用 1× 模型",
  "Image editing": "图像编辑",
  "Text to image": "文生图",
  "Generate from a prompt with any installed model family, optional cross-family refinement, and 4K finishing.":
    "使用任意已安装模型家族按提示词文生图，可选跨家族精修与 4K 后期放大。",
  "Edit or combine reference images (<image1>, <image2>, ...) with natural language instructions.":
    "用自然语言指令编辑或融合多张参考图（<image1>、<image2> 等）。",
  "One-click subject extraction with native 4-channel RGBA transparent PNG output.":
    "一键提取主体，直接输出原生 4 通道 RGBA 透明背景 PNG。",
  "Guide composition or aesthetics using depth structure control, Visual Relay, or Style Reference.":
    "通过深度结构控制、视觉中继或风格参考引导画面构图与美学风格。",
  "Apply edit": "开始编辑",
  "Generate guided": "引导生成",
  "Optional instruction": "可选指令",
  "Add references": "添加参考图",
  "Replace image": "替换源图",
  "Upload image": "上传源图",
  "Upload a source image to extract its subject onto a transparent PNG background. Prompt is optional.":
    "上传一张源图即可一键提取主体并输出透明 PNG 背景，提示词可留空。",
  "Upload up to {max} reference images and reference them in your instruction as <image1>, <image2>, etc.":
    "最多上传 {max} 张参考图，在提示词中用 <image1>、<image2> 等标签引用。",
  "Refine LoRAs": "精修 LoRA",
  "Add refine LoRA": "添加精修 LoRA",
  "Attach independent LoRAs exclusively to the refine diffusion stage.":
    "为精修扩散阶段单独添加 LoRA（自动按精修模型筛选）。",
  "Leave blank for default background removal, or add a custom instruction...":
    "留空将使用默认去背景指令，或输入自定义要求…",
  "Describe how to edit <image1>, <image2>, e.g. keep the subject in <image1> and change the lighting...":
    "用 <image1>、<image2> 描述修改指令，例如：保留 <image1> 的主体，将光线与场景替换为 <image2>…",
  "Reference size": "参考尺寸",
  "Original size": "原始尺寸",
  "Match source": "跟随源图",
  "Custom framing": "自定义画幅",
  "Add transparent PNG": "添加透明 PNG 提示",
  Insert: "插入",
  "The selected model does not support the current edit mode; edit inputs were cleared.": "所选模型不支持当前编辑模式，已清除编辑输入。",
  "Source image": "源图",
  "Mask": "遮罩",
  "Base generation": "基础生成",
  "Advanced settings": "高级设置",
  "{mode}: {steps} steps, {sampler} / {scheduler}. Set by the workflow.":
    "{mode}：{steps} 步，{sampler} / {scheduler}，由工作流固定。",
  "Style Reference fixes steps and CFG; other sampling controls remain available.": "风格参考固定步数与 CFG，其余采样参数仍可调整。",
  "Upscale with a dedicated model, without diffusion redraw": "只用放大模型直接拉大分辨率，不重绘、速度最快",
  "Image enhancements": "画面增强（可选后期）",
  "Tonal correction": "明暗与白平衡",
  "Saving": "保存设置",
  "Optional enhancements": "按需开启，不改变放大方式",
  "Optional enhancements for any recipe. Choose when DLSS runs.": "可附加到任意配方，按需开启。",
  Restoration: "同尺寸降噪 / 锐化",
  "Choose one same-resolution finishing method. Neural modes require locally installed weights.":
    "不改变分辨率，对成图做去噪或智能锐化（神经网络模式需要本地权重）。",
  "Smart sharpen": "智能锐化",
  "SCUNet quality": "SCUNet 高质量降噪",
  "SCUNet texture": "SCUNet 纹理降噪",
  "DnCNN fast": "DnCNN 快速降噪",
  "Restoration strength": "修复强度",
  "1 applies the full result; lower values blend more of the original image back in.":
    "1 表示完整应用处理结果；较低数值会混回更多原图。",
  "Processing order": "处理顺序",
  "Final step": "最后处理",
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
  "Upscale model": "放大模型",
  "Base & composition": "底图与构图",
  "Style & controls": "风格与控制",
  "Refine & upscale": "精修与放大",
  "Finishing & saving": "润色与保存",
  "Execution flow": "执行链路",
  "Repeat count": "连抽数量",
  "Generate ×{count}": "连抽 ×{count}",
  "Generate draft": "生成草稿",
  "Queued {count} renders": "已排队 {count} 张渲染",
  "Enter a fixed seed or click Random for fresh texture per render.":
    "填固定种子可复现，点「随机」则每次生成全新微纹理。",
  "Compute acceleration": "计算加速",
  "Standard uses lossless compute precision. INT8 Turbo runs the DiT and SeedVR2 linears in dynamic ConvRot INT8, and their attention in INT8 on GPUs where that is faster, for quicker inference.":
    "标准模式保持无损计算精度；INT8 加速以动态 ConvRot INT8 运行 DiT 与 SeedVR2 的线性层，并在 INT8 注意力更快的 GPU 上启用它，以加快推理。",
  "Refine model": "精修模型",
  "Refine strength": "精修强度",
  "Advanced redraw settings": "高级重绘参数",
  "Same as base model": "跟随底图模型（默认）",
  "Run a second-stage diffusion pass (same or different model) to refine skin and texture before final upscaling.":
    "在最终放大前再跑一轮扩散精修（可用底图同模型，也可换任意其他模型），补充皮肤与细节纹理。",
  "Reuse the base model or choose any installed refine-capable model; recommended steps and scale update automatically.":
    "默认沿用底图模型，也可任选已安装的支持精修的模型；切换后会自动带入该模型的推荐步数、强度与倍率。",
  "Lower stays closer to the base image; higher redraws more texture and fine detail.":
    "数值越低越贴近底图，越高重画出的皮肤和材质细节越多。",
  "SwinIR classical x4 · Fidelity": "SwinIR 经典 x4 · 保真",
  "Highest-fidelity reconstruction for faces, text, diagrams, and source-preserving work.":
    "面向人脸、文字、图表及原图保真工作的高保真重建。",
  "NomosWebPhoto · Fast photo": "NomosWebPhoto · 快速照片增强",
  "Fast photographic enhancement with stronger texture changes.":
    "快速增强照片质感，但纹理变化更明显。",
  "Output longest side": "输出长边",
  "DLSS 5 intensity": "DLSS 5 强度",
  "Runs DLSS5NR without changing image size. Requires locally installed weights.":
    "用 DLSS 5 提升光影通透感与细节质感（不改变分辨率）。",
  "{intensity} is the bright-natural default. Lower values preserve more of the source; 0 leaves it unchanged.":
    "明亮自然预设的默认强度为 {intensity}。较低的值保留更多原图特征；0 表示不做改变。",
  "Reset to bright natural": "重置为明亮自然",
  "DLSS 5 style": "DLSS 5 风格",
  "Style {style} (recommended)": "风格 {style}（推荐）",
  "Style {style}": "风格 {style}",
  "DLSS 5 tone": "DLSS 5 色调",
  "DLSS 5 structure": "DLSS 5 结构",
  "DLSS 5 skin response": "DLSS 5 肤质响应",
  "DLSS 5 seed": "DLSS 5 种子",
  "Tone conditioning from {min} to {max}. Bright natural uses {tone}; this is not an exposure adjustment.":
    "色调条件范围为 {min} 到 {max}。明亮自然预设使用 {tone}；这不是曝光调整。",
  "Structure conditioning from {min} to {max}. Keep {structure} for the recommended natural response.":
    "结构条件范围为 {min} 到 {max}。推荐保留为 {structure}，以获得自然响应。",
  "Negative values use automatic skin conditioning. 0 to {max} sets a fixed response, not skin brightness.":
    "负值使用自动肤质条件。0 到 {max} 设置固定响应，而不是肤色亮度。",
  "Uses automatic mask conditioning. Disable for manual structure conditioning; skin response is then ignored.":
    "使用自动遮罩条件。关闭后使用手动结构条件，肤质响应将被忽略。",
  "Use {seed} for bright natural, any integer up to {max}, or generation to follow the image seed. Each batch image increments it.":
    "明亮自然预设使用 {seed}，可填入不大于 {max} 的整数，或输入 generation 跟随图像种子。批次中每张图像依次递增。",
  "About {label}": "关于{label}",
  "Automatic prompt trigger": "自动提示词触发短语",
  "Choose one automatic prompt trigger": "请选择一个自动提示词触发短语",
  "Optional trigger": "可选触发短语",
  "Optional triggers": "可选触发短语",
  "Automatic LoRA triggers": "自动 LoRA 触发词",
  "Required trigger": "必需触发词",
  "Enable {trigger}": "启用触发词 {trigger}",
  "Disable {trigger}": "停用触发词 {trigger}",
  "Remove trigger {trigger}": "移除触发词 {trigger}",
  "Remove trigger for {label}": "移除{label}的触发词",
  "Add trigger": "添加触发词",
  "Add trigger for {label}": "为{label}添加触发词",
  "Trigger added by default": "默认添加触发词",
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
  "Each line uses the same generation settings. Multiline mode accepts up to {size} total; each non-empty line remains limited to {count} characters.":
    "每一行都使用相同的生成设置。多行模式总大小最多为 {size}；每个非空行仍最多包含 {count} 个字符。",
  "Each line uses the same generation settings.": "每一行都使用相同的生成设置。",
  "Multiline prompt text must be at most {size}.": "多行提示词文本总大小最多为 {size}。",
  "{count} prompt ready": "已准备 {count} 条提示词",
  "{count} prompts ready": "已准备 {count} 条提示词",
  "Over the {size} limit": "已超过 {size} 上限",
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
  "Fewer steps render sooner; more steps sharpen detail.":
    "减少步数可更快渲染；增加步数可强化细节。",
  "Style Reference is unavailable on this worker.":
    "此工作节点暂不支持风格参考。",
  "Style Reference keeps the selected model, sampler, and scheduler while using {steps} steps and CFG {cfg}. One character and compatible Style, Human, or Image adapters can remain active; strong adapters may soften the transferred style.":
    "风格参考会保留当前模型、采样器与调度器，并使用 {steps} 步和 CFG {cfg}；可继续启用一个角色及清单标记兼容的风格、人物或图像适配器，较强适配器可能弱化风格迁移。",
  "Style Reference accepts at most {count} images.":
    "风格参考最多接受 {count} 张图片。",
  "Choose a different second reference image.":
    "请选择另一张不同的第二参考图。",
  "Add a Style Reference image.":
    "请添加风格参考图。",
  "Add up to {count} Style Reference images.":
    "最多可添加 {count} 张风格参考图。",
  "Style reference {number} preview":
    "风格参考图 {number} 预览",
  "Reference {number}": "参考图 {number}",
  Replace: "替换",
  "Remove style reference {number}":
    "移除风格参考图 {number}",
  "Add another reference": "再添加一张参考图",
  "Swap order": "交换顺序",
  "Visual guidance": "视觉引导",
  "Guidance source": "引导来源",
  "Style Reference": "风格参考",
  "Depth": "深度参考",
  "Two-stage": "二阶段",
  "Source style": "源图风格",
  "Target style": "目标风格",
  "Stage instructions": "阶段指令",
  "Depth keeps the reference layout and pose while your prompt controls the new image. Use one reference at a time.":
    "Depth 会保留参考图的布局与姿势，提示词用于控制新图。每次只能使用一张参考图。",
  "Upload a reference image before generating.":
    "请先上传参考图再生成。",
  "Structure reference preview": "结构参考图预览",
  "Remove structure reference": "移除结构参考图",
  "Uploading reference…": "正在上传参考图…",
  "Structure strength": "结构强度",
  "Reference unavailable · replace or remove":
    "参考图不可用 · 请替换或移除",
  unknown: "未知",
  "Structure reference is unavailable on this worker.":
    "此工作节点暂不支持结构参考图。",
  "Image must be at most {size}.": "图片大小不能超过 {size}。",
  "{count} base model is available on this machine.":
    "本机可用 {count} 个基础模型。",
  "{count} base models are available on this machine.":
    "本机可用 {count} 个基础模型。",
  "Decode VAE": "解码 VAE",
  "Controls final pixel decoding only. The model's own VAE still encodes images and references.":
    "仅控制最终像素解码；图像与参考图编码仍使用该模型自己的 VAE。",
  "Loading decode VAEs…": "正在加载解码 VAE…",
  "Filename or model ID only; paths are not accepted.":
    "只能使用文件名或模型 ID，不接受路径。",
  "Adapter stack full at {count}.": "适配器堆栈已达到 {count} 个上限。",
  "Selected visual styles are blended after character controls.":
    "所选视觉风格会在角色控制之后混合。",
  "No character": "无角色",
  "Select one named character and adjust its weight.":
    "选择一个具名角色，并调整角色权重。",
  "Character weight": "角色权重",
  "Base model": "基础模型",
  "{count} style": "{count} 个风格",
  "{count} styles": "{count} 个风格",
  "Loading guidance": "正在加载引导设置",
  "Negative guidance {strength}": "负向引导 {strength}",
  "Negative guidance off": "负向引导已关闭",
  "Prompt set": "已设置提示词",
  "No negative prompt": "无负向提示词",
  "Built-in anatomy filter": "内置人体负向词",
  "Built-in filter on": "已启用内置负向词",
  "Applies the model's tested anti-distortion negative terms automatically on CFG runs (zero extra render time).": "使用 CFG 时自动启用该模型的内置负向词，不增加生成时间。",
  "Prompt adherence": "提示词遵循强度",
  "Strengthens prompt adherence during text conditioning at zero extra render time (0 disables; {value} is tuned for this model).":
    "在文本条件阶段零耗时增强提示词遵循度（0 表示关闭；{value} 为该模型实测推荐值）。",
  "Strengthens prompt adherence during text conditioning at zero extra render time (0 disables).":
    "在文本条件阶段零耗时增强提示词遵循度（0 表示关闭）。",
  "Model preset": "模型预设",
  "Quickly apply a tested resolution, sampling, and finishing preset for the selected model without changing your aspect ratio or style look.":
    "为当前模型一键套用实测推荐的分辨率、采样与放大组合，不改动当前画幅比例和风格外观。",
  "{description} Optional preset LoRA is not installed on this worker and was skipped.":
    "{description} 该预设可选 LoRA 未安装，已自动跳过。",
  "Style look": "风格外观",
  "Off (use prompt as-is)": "关闭（按原提示词）",
  "Custom prefix": "自定义前置词",
  "Applies a tested photorealistic cinema, film-stock, or photography look (prefix, suffix, and CFG negative terms) without extra render time.":
    "自动套用 16 种实测纯写实电影、胶片或摄影风格（前置词、后置词及 CFG 负向词），全模型通用且不增加生成时间。",
  "Prepended before your prompt on every render and saved in recipes.": "每次生成时自动加在提示词最前，并随配方保存。",
  "e.g. Cinematic 35mm film still, dramatic lighting...": "例如：35mm 电影胶片感、明暗光影...",
  "Modern & Emotional": "现代与情感电影",
  "Eastern & Epic": "东方与史诗电影",
  "Action, Sci-Fi & Suspense": "动作、科幻与悬疑",
  "Auteur Directors": "风格化名导",
  "Modern Urban Drama": "现代都市剧情",
  "Romantic Love Story": "浪漫爱情",
  "Youth Art-House": "青春文艺",
  "Upscale Comedy & Life": "都市轻喜剧",
  "Historical Period Epic": "古装历史史诗",
  "Wuxia Martial Poetics": "武侠江湖",
  "War & Historical Realism": "战争史诗",
  "Live-Action High Fantasy": "写实奇幻史诗",
  "Action Blockbuster": "动作大片",
  "Hard Sci-Fi Cinema": "科幻未来",
  "Mystery & Suspense Thriller": "悬疑惊悚",
  "Modern Neo-Noir Crime": "现代黑色犯罪",
  "Zhang Yimou · Sculptural Color": "张艺谋 · 东方浓烈美学",
  "Wes Anderson · Pastel Symmetry": "韦斯·安德森 · 对称粉彩",
  "Wong Kar-wai · 90s HK 35mm": "王家卫 · 港风迷离",
  "Denis Villeneuve · Monumental": "维伦纽瓦 · 巨物史诗",
  "65mm large-format contemporary prestige cinema — balanced natural daylight and warm practicals, lifelike skin pores, neutral fidelity.":
    "65mm 大画幅顶级现代院线画质，平衡自然建筑日光与温暖实景光、真实毛孔肤质与克制中性色彩。",
  "Luminous late-afternoon golden-rose daylight, flattering natural skin warmth, backlit hair rim glow, and silky shallow-focus bokeh.":
    "通透午后暖金玫瑰落日与温柔逆光发丝轮廓，迷人自然肤色与丝滑大光圈散景，克制浪漫不过曝。",
  "Fresh airy East Asian spring-daylight art-house cinema — sky-cyan and ivory transparency, lifted clean shadows, crisp facial clarity.":
    "清透东亚青春文艺春日日光，天青象牙空气感高光、干净无死黑阴影与清晰眼神发丝。",
  "Bright sunlit contemporary slice-of-life cinema with lively clean natural colors, open shadow detail, and crisp cheerful polish.":
    "明亮阳光都市轻喜剧电影质感，鲜活干净的自然色彩、通透暗部与明快高级商业院线光泽。",
  "Stately 65mm historical epic cinema — dignified architectural depth, warm lantern-gold and daylight harmony, museum-grade fabric.":
    "端庄大气的 65mm 古装历史史诗电影，宫灯暖金与自然日光交融、博物馆级丝绸木雕肌理与克制色调。",
  "Poetic Chinese wuxia cinema — drifting mountain mist and fine rain, refined ink-jade and warm bronze contrast, kinetic clarity.":
    "诗意东方武侠江湖电影，山雾细雨氛围与墨青竹翠、古铜暖调对比，雨滴与飘动衣袂清晰锐利。",
  "Disciplined silver-retention historical war realism — desaturated cool-olive and slate tones, weathered textures, clear face light.":
    "克制留银漂白历史战争史诗，低饱和冷橄榄与钢灰色调、真实做旧布料金属质感与清晰可读面光。",
  "Practical-set 65mm live-action fantasy epic — volumetric golden sunbeams through mist, jewel-emerald and antique-gold, zero CGI.":
    "实景 65mm 真人奇幻史诗大片，穿透薄雾的金色体积光束与深邃宝石绿古金影调，零游戏 CG 塑料感。",
  "Anamorphic theatrical action cinema — tasteful steel-teal shadows vs warm amber-copper key light, subtle oval bokeh and cyan flare.":
    "好莱坞宽银幕动作大片，克制钢青暗部碰撞炽热琥珀铜面光、椭圆焦外与青色拉丝耀斑，锐利不糊。",
  "Sleek 65mm prestige hard sci-fi — cool sapphire-titanium architectural precision, balanced warm face light, crisp reflections.":
    "顶级 65mm 硬科幻院线质感，冷冽蓝宝钛金精密建筑空间搭配清晰暖色面光与洁净玻璃金属反光。",
  "Controlled cool slate-teal psychological thriller lighting with crisp directional key light sculpting the face against taut depth.":
    "克制冷青岩灰心理悬疑惊悚布光，精准侧逆窗光勾勒清晰面部神态，紧张深邃却不压黑发闷。",
  "Rain-slicked blue-hour twilight crime cinema — wet street reflections, warm amber practical face key light vs cool twilight.":
    "雨后蓝调暮色现代黑色犯罪电影，湿润街景倒影、温暖琥珀实景面光碰撞冷蓝夜色，凌厉通透。",
  "Monumental Chinese art-cinema visual grandeur — disciplined lacquer-crimson and lantern-gold vs deep slate-jade architecture.":
    "张艺谋式东方视觉史诗美学，克制凝练的朱漆红、宫灯金与青瓦岩灰强烈雕塑性色彩碰撞及宏大构图。",
  "Dead-center planar symmetrical live-action framing with sunlit buttercream, coral-peach, pale mint, and powder-blue design.":
    "韦斯·安德森式中心严格对称实拍构图，奶油黄、珊瑚粉、浅薄荷与天蓝明快童话级粉彩美术。",
  "Refined 1990s Hong Kong auteur cinema — lush emerald-jade ambience, warm tungsten-amber face light, subtle red-orange glow.":
    "王家卫式 90 年代港风迷离电影，雅致翡翠绿氛围搭配温暖琥珀面光与细腻红橙胶片光晕。",
  "Colossal minimalist IMAX 65mm scale — hushed atmospheric mist, sculpted light, disciplined sand-ochre and misty-slate restraint.":
    "维伦纽瓦式 IMAX 65mm 巨物极简史诗，静谧宏大建筑尺度、轻薄空气雾霭与克制沙赭岩灰影调。",
  "Generation recipes": "生成配方",
  "Creation mode": "创作模式",
  Recipe: "配方",
  "No recipe": "无配方",
  "{name} (modified)": "{name}（已微调）",
  "Update {name}": "更新 {name}",
  "Revert changes": "还原修改",
  "{mode} recipes": "{mode}配方",
  "Saved recipes": "已保存配方",
  "No saved recipes for this mode yet.": "当前模式暂无已保存配方。",
  "{name} is default": "{name} 为默认配方",
  "Set {name} as default": "将 {name} 设为默认",
  "Rename {name}": "重命名 {name}",
  "Rename recipe": "重命名配方",
  "Delete {name}": "删除 {name}",
  "Reset to built-in defaults": "恢复初始默认",
  "Save changes to {name}": "保存修改到 {name}",
  Original: "初始默认",
  Default: "默认",
  "Save changes": "保存修改",
  "Delete {name}?": "删除 {name}？",
  "Delete recipe": "删除配方",
  "This removes the saved recipe. Current settings and prompt will stay on the canvas.":
    "这会移除已保存的配方；当前设置和提示词会保留在画布中。",
  "Close recipe dialog": "关闭配方对话框",
  "Save as new recipe": "另存为新配方",
  "Duplicate recipe": "复制配方",
  "Close recipe editor": "关闭配方编辑器",
  "{name} copy": "{name} 副本",
  "Set as default": "设为默认",
  "Save recipe": "保存配方",
  "Recipe name": "配方名称",
  "Description (optional)": "说明（可选）",
  "Remixing {name}": "正在再创作 {name}",
  "Describe image": "描述图像",
  "A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence...":
    "电影感编辑人像，柔和窗光，富有质感的面料，从容自信…",
  "Review the highlighted fields before generating.": "生成前请检查高亮字段。",
  Generate: "生成",
  "{mode} uses a fixed sampling program.": "{mode}使用固定的采样参数。",
  "Switch to the Standard workflow to edit these advanced controls.":
    "切回“标准”工作流后即可修改这些高级参数。",
  "Image pipeline": "尺寸与高清放大",
  "Processing type": "放大方案",
  "Choose a processing type, then adjust its parameters.":
    "先选一套放大方案，需要时再微调下面的参数。",
  "Base render steps": "基础图步数",
  "Content to avoid": "要避开的内容",
  "Negative guidance strength": "避开程度",
  "Steps using negative guidance": "前几步生效",
  "Artifact cleanup": "背景杂纹清理",
  "Removes the faint 2px Nyquist lattice some VAE decoders leave before upscaling, without softening real detail.":
    "在放大前消除部分 VAE 解码留下的 2px 细微网格，不软化真实细节。",
  "Automatic tonal correction": "自动明暗与白平衡",
  "Expands a short prompt into the model's own structured caption, or an edit instruction when references are attached, before encoding.":
    "在编码前将简短提示词扩展为模型专属的结构化描述；附带参考图时则改写为编辑指令。",
  Remove: "移除",
  "Collapse all": "全部收起",
  "Expand all": "全部展开",
  Image: "图像",
  Framing: "画幅",
  "No framing choices are available. The configured output size will be used.":
    "当前没有可选画幅，将使用服务配置的输出尺寸。",
  "Loading checkpoints…": "正在加载检查点…",
  Character: "角色",
  Style: "风格",
  "Style stack": "风格堆栈",
  "No visual style — the base checkpoint renders on its own.":
    "未选择视觉风格，将仅使用基础检查点渲染。",
  "Prompt concept for {label}": "{label} 的提示词概念",
  "{label} strength": "{label}强度",
  "Add a style": "添加风格",
  "Add a style…": "添加风格…",
  loading: "加载中",
  "Seed {seed} restored from the source.": "已从来源恢复种子 {seed}。",
  Randomize: "改为随机",
  "Artifacts, text, blur": "伪影、文字、模糊",
  "Must be {cfg} when negative guidance is enabled.": "启用负向引导时必须为 {cfg}。",
  Strength: "强度",
  "Negative guidance strength, 0–1. Values above zero require a negative prompt.":
    "负向引导强度范围为 0–1；大于零时需要负向提示词。",
  "Range 0–1. Values above zero require a negative prompt.":
    "范围为 0–1；大于零时需要负向提示词。",
  "How many leading sampling steps evaluate negative guidance.":
    "使用负向引导的前导采样步数。",
  "Generate the requested image directly.":
    "直接生成所请求的图像。",
  "Source instructions": "源媒介指令",
  "Target instructions": "目标媒介指令",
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
  "Cleanup strength": "清理强度",
  "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.":
    "平滑背景里的细碎杂点，同时保护头发、五官、衣料和结构边缘。",
  "{strength} is validated for 4096-pixel output; stronger values may soften fine textures.":
    "4K 输出推荐 {strength}；数值太高可能柔化细节纹理。",
  "Storage format": "保存格式",
  "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.":
    "自动校正轻微偏色，让暗部更扎实、亮部更通透，不破坏原有色彩氛围。",
  "This combination of stages has no named processing type.": "当前阶段组合属于自定义方案。",
  Upscaler: "放大模型",
  Scale: "倍率",
  Denoise: "重绘幅度",
  Traversal: "分块顺序",
  "SeedVR2 settings": "SeedVR2 参数设置",
  Target: "目标长边",
  "Color correction": "色彩校正",
  "Final blend": "叠加常规放大细节",
  Mode: "模式",
  None: "无",
  "Return the base render without enhancement": "直接输出基础图，不做高清放大",
  "Upscale the base render with SeedVR2": "仅用 SeedVR2 AI 超清放大到 4K",
  "SeedVR2 + Blend": "AI 超清 + 常规细节混合",
  "Upscale with SeedVR2, then blend conventional detail":
    "先用 SeedVR2 放大到 4K，再混入常规放大细节稳住五官与边缘",
  "Redraw fine detail while preserving the framing":
    "在保留画幅的同时重绘精细细节",
  "Maximum detail": "二阶段精修 + 4K",
  "Apply the complete high-detail enhancement flow":
    "执行二阶段精修、色彩对齐、SeedVR2 4K 与常规细节混合",
  "On preserves unedited pixels when editing; turn Off for major scene, pose, or outfit changes.":
    "开启时在局部编辑中保真未修改区域；做换装、换景或大幅构图重塑时请关闭。",
};

export function composerText(
  locale: Locale,
  key: string,
  params: ComposerTextParams = {},
): string {
  // Words the whole app shares live in its message table, so each string is
  // translated in exactly one place.
  const recipe = serviceText(locale, key)
    ?? (locale === "zh-CN" ? ZH_COMPOSER_TEXT[key] : undefined)
    ?? (isMessageKey(key) ? translate(locale, key) : key);
  return Object.entries(params).reduce(
    (message, [name, value]) => message.replaceAll(`{${name}}`, String(value)),
    recipe,
  );
}
