# BSAI-H3-Film-Factory 渲染管道 / 模式 / LoRA 搭配速查表

> 基于 `extender.py` v14.339 源码整理（2026-11-08；v14.322 起整理，新增第 33 档「视频替换」，v14.337 起该档改为人物区域掩码重绘；v14.339 新增第 34 档 HyperFlow H3 Flash 14B；v14.402 新增第 41 档 Rhythm Music 音乐卡点节奏；v2.219 新增第 60 档 BSAI H3 Temporal Upscaler 4x 时序消拖影）。
> LoRA 一律挂在 H3 Loader 的标准 LoRA 槽，强度按各档推荐。

---

## 一、一镜到底模式（one_shot_mode）

| 选项 | 作用 | 适用 |
|---|---|---|
| **off (storyboard)** | 分镜剪辑模式，每段独立生成，段间 xfade 转场拼接 | 多镜头 MV、广告、有明确切镜的片子 |
| **on (one-shot)** | ①每段自动注入"连续单镜头"指令；②段间强制 motion context 锚定（上段尾 latent 引导下段）；③段间改无缝 concat（零转场） | 一镜到底长镜头、30s+ 连续跟拍 |

### on 时的采样档（one_shot_sampling）

| 档 | 一采+二采 | 接缝漂移 | 配套 |
|---|---|---|---|
| **01 Single (seamless)** | 一采N步（选中回填 20，可手改），跳过二采 | 零漂移（链 latent 不被重绘） | euler/beta 完整曲线到 σ=0 |
| **02 Dual-pass HD (seam risk)** | 1采/2采步数全按面板 | 有像素漂移（模糊/抖动） | 纯手动档：不覆盖、不夹取、不过结构闸门 |
| **03 Dual-pass seamless (6+2)** | 6一采跑满 σ=0 + 2二采，denoise 0.45 | 已修双采接缝锚点 | 常规一镜到底（默认推荐） |
| **04 Dual-pass seamless 2K (8+4)** | 8一采 + 4二采，denoise 0.45 + 强制输出宽2560（1280→x2.0 / 1920→x1.33） | 已修 | 直出2K成片 |

---

## 二、速度档（speed_preset）

| 档 | 一采+二采 | denoise | 单段耗时 | 说明 |
|---|---|---|---|---|
| **custom** | 手填 | 手填 | — | 默认，用下方滑块值 |
| **Turbo** | 4+3 | 0.5 | ~20min | 快速预览 |
| **Balanced** | 6+4 | 0.5 | ~28min | 日常出片 |
| **Fine** | 8+6 | 0.5 | ~40min | 高质量 |
| Turbo-VDN / Balanced-VDN / Fine-VDN | 同左 | — | — | 配 VDN 工作流专用 |

> **注意**：选了 render_pipeline 配方档后 speed_preset 自动变 custom，两源互斥不叠加。

---

## 三、渲染管道（render_pipeline）全 63 档

### A. 默认/通用

| # | 管道 | 一采+二采 | sampler / shift | 推荐 LoRA 与基模 | 适用 |
|---|---|---|---|---|---|
| 1 | **Sol-H3 Self-Lift Dual-Pass（默认）** | 自定义 | 默认 shift 12/3 | 不强制 LoRA；SelfLift TST 默认开(tau 0.2) | 日常通用、HD refine |
| 2 | **MV Dual-Pass（电影工厂v3.2原版）** | 自定义 | 默认 | 无 | 老工作流兼容 |

### B. 直播带货 / 对口型

| # | 管道 | 一采+二采 | 关键参数 | 配套 | 适用 |
|---|---|---|---|---|---|
| 3 | **Live Dub HD** | 12+4 | audio redraw 0.7 | 需非8步蒸馏模型 `minimax_h3_ref2va_int8_convrot` | ref_audio 配音 |
| 13 | **Live Commerce 01 Text Dubbing** | 12+4 | 同上 | 不接任何音频口，模型默认声读台词 | 纯文本配音 |
| 14 | **Live Commerce 02 ref_audio** | 12+4 | 同上 | 声音跟随 ref_audio | 音色参考 |
| 15 | **Live Commerce 03 lip_voice** | 12+4 | 同上 | 模型不生成音频，lip_voice 驱动对口型 | TTS 对口型 |
| 16 | **Live Commerce（全自动）** | 12+4 | denoise 0.55，3D latent x2.0，audio redraw 0.7，shift 12/3，TST 0.2，tiled 4x128，clip2起关 motion context | 一键档 | 直播带货成片 |

### C. 加速蒸馏（LoRA 配方）

| # | 管道 | NFE | sampler / shift | 推荐 LoRA（文件名） | 适用 |
|---|---|---|---|---|---|
| 5 | **FastH3 4-step VSA** | 4+2=6 | 默认 | 4步蒸馏 + VSA LoRA | 快速预览 |
| 6 | **Turbo-v4** | 6+4 | shift 12/3 | `minimax_h3_turbo_v4_step600`(0.5~0.8) + `MysticXXX_MMH3-V4`(0.3~0.5 去油光) | 日常加速 |
| 7 | **DMAD 4-step** | 4+2=6 | 强制 lcm，shift 12/2 | DMAD 4步蒸馏 LoRA | 动作镜头 |
| 8 | **Action Combo** | 8+4 | euler | action/DMAD LoRA 由 H3LoraStack 注入 | 动作片 |
| 18 | **H25 Hybrid 8-step Multi-Ref** | 8单采 | euler+simple，shift 12/3 | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16`(1.0)；基模 FL2VA + Ref2VA 叠加(b25-49) | 多参考图 |
| 26 | **PDMD 4-step SelfLift Dual-Pass** | 4+2=6 | shift 12/3 | `minimax_h3_pdmd_4step_lora_avg_rank_57_bf16`（Kijai/MiniMax-H3-experimental） | 少步高质量 |
| 27 | **PDMD 2-step Turbo Draft** | 2单采 | 默认 | `minimax_h3_pdmd_2step_lora_avg_rank_38_bf16` | **仅草稿，不出成片** |
| 28 | **PTD 4-step Ref2VA** | 4单采 | 默认 | per-hop Ref2VA 加速 LoRA；需 Ref2VA 基模 | 参考图加速 |
| 29 | **PIKA H3 Flex 6+2** | 6单采（refine跳过） | 强制 lcm，ManualSigmas knots 1000/750/500/250/100/40，shift 12/3，cfg 1.0 | `pika_h3_flex_ref2va_v1_bf16`(1.0，**禁叠第二个加速LoRA**)；基模 hybrid b25-49 | 直出1080p(960x544 latent→VAE原生1920x1088) |
| 30 | **TaoMate HD 3-Step Progressive** | 2+1=3 | euler+simple，cfg 1.0，shift 12/3 | `TaoMate-HD-preview-comfy.safetensors`(1.0，**禁叠第二个加速LoRA**)；节点 slmonker/ComfyUI-TaoMateHD | 1080p直出，0.625x低采→bislerp x1.6→1步精修 |
| 31 | **TaoMate HD 8+4 Progressive** | 8+4=12 | euler+simple，cfg 1.0，shift 12/3；二采 denoise 0.45，latent x2.0，3D latent upscaler，tiled 16x128 | `TaoMate-HD-preview-comfy.safetensors`(1.0，**禁叠第二个加速LoRA**)；节点 slmonker/ComfyUI-TaoMateHD | 1080p直出画质版，半分辨率一采8步→3D latent x2.0→4步精修 |
| 32 | **SingularityV2+Pika H3 8步 高动态长视频** | 8+3=11 | euler+simple，cfg 1.0，shift 12/3；二采 denoise 0.40，latent x2.0，3D upscaler，tiled 4x128，音频锁定 | 基模 `Minimax-h3_Singularity_ref2va_v2_int8`（链式一镜到底可留 hybrid b25-49）；加速 LoRA `pika_h3_flex_turbo_8step_hd_ref2va`(1.0，style 0.6 已烘焙) 或 `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16`；动作 LoRA **三选一** `Motion_Repair_V2` / `H3_Fight_Flow_V1` / `H3_Combat_V2` | 高动态动作 + 27s/30s 导演台长视频（BV1y8446DExi） |

### D. 分辨率/画质档

| # | 管道 | 目标分辨率 | 关键参数 | 配套 | 适用 |
|---|---|---|---|---|---|
| 9 | **4K Direct Secret Sauce** | 4K | 6步低采+x2 boost + 3步细节+DLSS5像素超分 | `minimax_h3_turbo_v4_step600`(0.5~0.8)+`MysticXXX_MMH3-V4`(0.3~0.5) | 4K成片，修高光过曝 |
| 11 | **Dual-Pass 2K (HyperVAE 2x)** | 2K | 8+4，latent factor 1.0（refine快4x） | VAE: `models/vae/hyper*2x*.safetensors` | 2K快速出片 |
| 19 | **4K Regenerate OpenH3Regenerate2K** | 2560x1440 | 768P草稿(1344x768, 4步)→latent x1.9(aligned 32)→3步重生成，**二采 sigmas 固定注入官方 [0.909375, 0.857143, 0.666667, 0]**，euler，CFG off | 合并LoRA: OpenH3 Refiner 5000步(0.7)+fl2v turbo(1.0)+lms sharp(1.0)；**许可不含EU/UK/KR/US** | 768P 草稿直出 2K |
| 24 | **Director Turbo Dual-Pass** | 1920x1088 | 8步低采(0.4MP=864x480)+4步refine(latent x2.0, denoise 0.45) | refine_sampler=euler；二采跟随 Director 控制视频而非 ref2va | 导演分镜控制 |
| 25 | **Dual-Pass 2K (official condition upscale)** | 2K | 8+4，denoise 0.45，euler，shift 12/3 | 官方 MiniMaxH3LatentUpscaleCombined，ref2va condition 同步放大 | 官方路径2K |

### E. 模型/架构专用

| # | 管道 | 关键参数 | 基模/配套 | 适用 |
|---|---|---|---|---|
| 4 | **FastH3-Trim** | 8+4 | nvfp4 剪枝模型 | 省显存 |
| 10 | **FastH3 Omni 8-step Single-Pass** | 8步单采，guidance 1.0，shift 12/3 | `fasth3_omniref_8step_pruned_int8_convrot` + BlockSparseAttention VSA keep_percent=10 | 极速单采 |
| 12 | **QAD-v2 8-step** | 8步单采，shift 10/3，refine跳过 | QAD-v2 NVFP4 全套（118GB→30GB） | 量化省显存 |
| 17 | **FastH3 Omni x SelfLift Upscale** | 4步(0.4x骨架)+3D latent放大+4步refine=8NFE | Omni 8步蒸馏 + SelfLift 渐进放大 | 蒸馏+放大组合 |
| 20 | **PRISM 10-step Motion** | euler+simple 10步，无LoRA | Singularity v2 x 10Eros-Max 合并模型 | 运动表现 |
| 21 | **Transparent Video Single-Pass Keying** | 10步单采，refine跳过 | 纯色背景(绿/蓝/黑)；配 BSAI_H3_TransparentKey + BSAI_H3_SaveTransparentVideo | 抠像/透明视频 |
| 22 | **4-in-1 Ultimate Speedup** | 6+2，latent x2.0 | DMAD 4步LoRA + SegAttention 2.2.0 + 半分辨率参考输入 + SelfLift 双采 | 极限加速 |
| 23 | **SolarRenderer Structure Control** | 4+4=8NFE，ref_image_size强制max | 控制LoRA(逐帧读3D灰盒/法线/姿态/深度) + 4步LoRA(强度~0.8)；基模 FastH3-Omni/Singularity V2 | 结构控制 |

### F. 视频人物替换 / Video Recast (V2V character swap · v14.335，v14.337 改为人物区域掩码）

| # | 管道 | 一采+二采 | 关键参数 | 配套 | 适用 |
|---|---|---|---|---|---|
| 33 | **视频替换 (V2V 人物替换)**<br>`Video Recast (H3 V2V character swap)` | 8 步单采（**refine 强制关**） | euler + simple，shift 12/3；denoise 0.72（用户显式改过 widget 则用用户值并夹到 0.35~0.95）；`noise_mask` = 视频**人物区域掩码**（人区 1 重绘 / 背景 0 锁死源像素，v14.337）/ 音频全 0 | 源视频放资产库 → `@视频N`；替换的人物参考图放资产库 → `@图N`；LoRA 槽建议 `minimax_h3_角色替换character_swap_v1.5.safetensors`(0.6~0.8，**该权重名尚未在本机目录核实，不可当既有事实引用**) | V2V 人物替换：保留源片机位/运动/构图/剪辑点/口型，只换人物身份 |

**链路**：源片段 → ffmpeg 精确 seek（`-ss` 在 `-i` 之后）抽 24fps、等比放大 + 居中裁切到画布、帧数对齐 17k+5 网格 → `vae.encode()` 得 `[1,24,T,h/16,w/16]`；源原声 → 重采样到 audio_vae 采样率、裁/补到 `round(dur*40)` 行 → `audio_vae.encode()` 得 `[1,32,2,Ta]`。两者装进 `NestedTensor` 作为一采初始化 latent：视频行按**人物掩码**放行重绘，音频行锁死（mask=0），所以替换后对白/环境声/口型与原视频逐帧对齐，**不需要另接 lip_audio**。

**人物掩码（v14.337，为什么必须有）**：早期版本视频 mask 全 1，等于整幅画面都允许重绘，denoise 0.65 下夜景街景被换成室内、衣服也沿用了源片 —— 实测出片正是这么坏的。现在逐帧向本机 NPU 服务取：`POST /detect_pose`（YOLO11-pose 人体框）+ `POST /segment_foreground`（RMBG-1.4 alpha，**JSON `{"image": <base64>}`，返回 `data:image/png;base64` 前缀需剥掉**），**GrabCut（框内初值）∪ RMBG alpha 后限制在人体框内**，去碎块 → 闭运算补洞 → 外扩 13px → 羽化 10px，按 17 帧步长取代表帧 `INTER_AREA` 下采样到 latent 网格（v14.338 起代表帧改由 `_RECAST_MASK_SAMPLES` 封顶默认 24 个，因实测 `vae.encode` 对 362 帧给出 **107** 个 latent 行，逐行打 NPU 太慢；每行取最近的已采样帧）。掩码语义见 `comfy/model_base.py::process_timestep` —— `denoise_mask * timestep → patchify`，0 表示该 token 不做去噪（保持源 latent）。掩码失败（NPU 掉线）才退回全 1 并告警。相关环境变量：`BSAI_H3_RECAST_SUBJECT_MASK=0` 关闭、`BSAI_H3_RECAST_MASK_DILATE`、`BSAI_H3_RECAST_MASK_FEATHER`、`BSAI_H3_RECAST_MASK_SAMPLES`、`BSAI_H3_RECAST_MASK_PORT`。

**分段（15s 契约）**：`n = ceil(源时长 / 15s)`（对齐 MiniMax H3 Recast 单镜头 ≤15s），每段时长 = 源时长 / n 并对齐帧网格。45s 源视频 → 3 段 × ≈15s，分镜不足自动补 CLIP（`id` 后缀 `_recast_k`，`context_enabled=False`），分镜多于所需则把多余段 `render_enabled=False` 跳过并打印说明。

**刻意不做的事（都是踩过的坑）**：
- 不跑二采：latent 放大会抹平源片细节，身份转移在二采会散掉；
- 不做段间 motion context 续链：每段必须各自被源视频对应片段驱动，否则会把"上段生成出来的画面"当上下文，越链越偏；
- 提示词里的 `<Video N>` 会被替换成"原视频"字样：源视频已经作为 V2V latent 进入采样，保留标签会让 H3 把它再当 ref2v 参考视频二次注入，动作被重演一遍；
- 忽略 `lip_audio_segments`：另灌一套音频行会与"锁定源原声"冲突。

### G. HyperFlow H3 Flash 14B（v14.339，Bilibili BV13oWJ6uEQZ）

| # | 管道 | 一采+二采 | 关键参数 | 配套 | 适用 |
|---|---|---|---|---|---|
| 34 | **HyperFlow H3 Flash 14B 单采 (4/6/8步 GGUF)**<br>`HyperFlow H3 Flash 14B Single-Pass (4/6/8-step GGUF)` | 4/6/8 步单采（**refine 强制关**） | euler + `hyperflow_manual` 固定 sigma（官方 4/6/8 曲线，flow shift 12 已烘焙，**不再注入 dual-track shift**）；CFG 1.0 单前向；denoise 1.0；无负面提示词；TST 关闭；跳过 H3 底座音频 12 步提步保护 | 权重 `minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf`(9.1GB) / `minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf`(9.2GB) → `models/diffusion_models/`；必须用 **HyperFlow GGUF Loader**（节点包 ComfyUI-GGUF + ComfyUI-HyperFlow-Flash）；全量 H3 的加速 LoRA **不兼容** | 低显存 24GB 级快速出片；官方默认 1344x768 / 124帧(5.2s) / 24fps / 32kHz 立体声；16GB 未实测 |

**官方固定 sigma（已乘 flow shift 12，取自 ComfyUI-HyperFlow-Flash/integrations/README.md，与 loader_nodes.py 的 RAW_SIGMAS 一致）**：
- 4 步：`1.0, 0.962575793, 0.755781889, 0.312497854, 0.0`
- 6 步：`1.0, 0.982655942, 0.914642572, 0.674755692, 0.385223746, 0.159055322, 0.0`
- 8 步：`1.0, 0.993909776, 0.9842875, 0.966063738, 0.923076928, 0.8349424, 0.696852028, 0.468753308, 0.0`

**权重选择**：纯文生/首帧/首尾帧 → `fl2va_gguf/`；参考图 Ref2VA（电影工厂 `@图N` 链路）→ `ref2va_gguf/`。二采在官方四套模板中均不存在，本档保持单采。

### H. 高低噪切分采样（v14.401 SplitSigmas 6+2；v14.407 追加 42–46 五档源工作流对齐）

| # | 管道 | 一采+二采 | 关键参数 | 配套 | 适用 |
|---|---|---|---|---|---|
| 40 | **BSAI6+2高低噪采样**<br>`BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)` | 6+2=8（放大不计步） | **同一条** 8 步 beta 曲线（denoise 1）在 step=6 处 SplitSigmas 切开；两段都 euler + BasicGuider(CFG 1.0)；shift 12/3；二采起点 σ = 切点直送（不做 0.45~0.55 夹取）；二采前 3D latent x2.0 / align 32 / tiled 16x128 | 模型侧照参考工作流：hybrid b25-49 int8 基模 + `DMAD full_dareties_v4_step600` 类加速 LoRA(0.8) + Sol-Attn；权重名以本机目录为准 | 一采只跑到切点、二采续算低噪段的高/低噪分档路线 |
| 41 | **音乐卡点节奏**<br>`Rhythm Music` | 6+2=8（放大不计步） | 采样段同档 40：同一条 8 步 beta 在 step=6 切开，两段 euler + BasicGuider(CFG 1.0)，shift 12/3，二采切点 σ 直送；二采走源工作流极速链路：分离 AV 潜空间 → 3D latent 放大（`minimax_h3_latent_upscaler_3d_fp32.pth`，target dimensions，align 32，时序分块 / force unload / cuda fp16）→ 合并 AV → 低噪 2 步续采；**另带 librosa 全曲节拍分析一次 + 每段卡点指令前置注入**（强拍定点造型 / 跨段流动 / 手持呼吸运镜） | 模型侧同档 40：hybrid b25-49 int8 + DMAD v4 step600 LoRA(0.8) + Sol-Attn；卡点参数照源 #513：Bai Lin / 4 拍小节 / 仅强拍 / grid 14.0 / cycle 6.0 / sway 2.5 / roll 2.0 / offset 0 / 呼吸运镜 | 卡点舞蹈 MV：按强拍定点造型 + 手持呼吸运镜；源工作流其余四条二采链路（标准 4 步 / SelfLift-Avatar / BSAI 极速 4 步 / 分块 2 采）不采用 |
| 42 | **BSAI极速一采**<br>`BSAI Ultra-Fast 1st Pass (6+2 split at 6, 0.5MP draft -> 3D latent x2 -> 1080p)` | 6+2=8（放大不计步） | 逐项照 v1.5.3 1 采：`#115` 16:9/0.5MP/align32 低采 → `#507` beta 8 步 denoise 1 → `#604` SplitSigmas step=6 → `#502` 高噪 6 步 + `#610` 低噪 2 步，两段 euler + BasicGuider CFG 1.0，shift 12/3；3D latent target dimensions / align 32 / 时序分块，权重 `minimax_h3_latent_upscaler_3d_fp32.pth`；`#611` 2.0MP 目标画布 | 模型侧照源：hybrid b25-49 int8 + DMAD v4 step600 LoRA(0.8) + SigmaShift 12/3 + Sol-Attn(1.3/0.2) + ChunkFF(2,4096) + LowVRAM(4) | 1 采直出（源 #488） |
| 43 | **BSAI标准二采 (lms 低噪2步)**<br>`BSAI Standard 2nd Pass (lms low-sigma 2-step)` | 6+2 | 一采 euler 跑切点；二采 **lms**（源 `#638`）吃同一条 8 步 beta 的低噪尾段（2 点），CFG 1.0；3D latent x2.0/align 32 | 同档 42 模型侧；对应源链路 `#639 → #640 → #641` | 源「BSAI标准二采」 |
| 44 | **BSAI极速二采 (euler beta 4步 0.55)**<br>`BSAI Turbo 2nd Pass (euler beta 4-step denoise 0.55)` | 6+4=10 | 一采 euler 跑切点；二采独立 `BasicScheduler(beta, 4, 0.55)`（源 `#663`）+ 采样器 euler（源 `#676`）；3D latent x2.0/align 32 | 同档 42 模型侧；对应源链路 `#676 → #677 → #678` | 源「BSAI极速二采4步」 |
| 45 | **BSAI SelfLift二采 (lcm + cosine 微雕)**<br>`BSAI SelfLift 2nd Pass (lcm + refiner 0.7, global memory)` | 5+2=7 | 精确还原源 `#679`（widgets 实测 `cfg=1 / transition_step=5 / lowres_scale=0.5 / rho=0 / w_min=0.5 / w_max=1.0 / upscaler=h3_upscaler_lms_v0.1_fp32 / highres_tiling=False`，`global_stream` 是关闭后的残留值）：σ 曲线 = `#669 BasicScheduler(beta,6,0.55)` → `#672 H3SigmaRefiner(1,0.7,0,cosine)`，实算 7 步 `[0.9549 0.9234 0.8724 0.7866 0.6294 0.4721 0.1574 0]`，在 `transition_step=5` 切开 = 1 采 5 步 @0.5 倍画布 / 2 采 2 步 @2MP；二采采样器 lcm（源 `#673`） | 同档 42 模型侧；对照源链路 `#679 → #681 → #682`，σ 变换在 `_bsai_selflift_split` 内逐行复刻 YCNodes `h3_sigma_refiner.py` | 源「极速 SelfLift 二采」 |
| 46 | **BSAI分块二采 (n_tiles=2 pad128 batch4)**<br>`BSAI Tiled 2nd Pass (n_tiles 2, pad 128, batch 4)` | 6+2 | 一采 euler 跑切点；二采 euler 吃低噪 2 点 + **真分块 n_tiles=2 / pad 128 / batch 4**（源 `#699`）；3D latent x2.0/align 32 | 同档 42 模型侧；对应源链路 `#699 → #704 → #705` | 源「极速分块 2 采」 |

**参数出处**：用户参考工作流 `卡点舞蹈MV工作流_纯音乐版.json` 的采样段，逐节点核对过（节点号见 `extender.py` 该分支注释）：

| 工作流节点 | 值 | 在电影工厂里的等价物 |
|---|---|---|
| Int「一采步数」(600) | 6 | `steps`，同时 = SplitSigmas 切点 |
| Int「二采步数」(601) | 2 | `refine_steps` |
| MathExpression `a+b`(602) | 8 | 总步数（`_BSAI6P2_TOTAL_STEPS`） |
| BasicScheduler(507) | beta / steps=8 / denoise 1 | 一次算出的 8 步 beta 曲线 |
| SplitSigmas(604) | step=6 | `_bsai_6plus2_split()`：高噪 7 点(6 步) / 低噪 3 点(2 步) |
| SamplerCustomAdvanced(502/610) + KSamplerSelect(506/609) | euler ×2 | `sampler_name = euler` / `refine_sampler = euler` |
| BasicGuider(503/608) | CFG 1.0 单前向 | `_BasicGuider` |
| MinimaxH3LatentUpscaler3D(606) | `minimax_h3_latent_upscaler_3d_fp16` / target dimensions / align 32 | `refine_upscaler_model` + `refine_upscale_factor=2.0` + `refine_align_to=32` |

**实测切点 σ（`comfy.samplers.calculate_sigmas` + `ModelSamplingDiscreteFlow(shift=12)`，8 步 beta）**：

```
1.0  0.99499  0.98251  0.96074  0.92336  0.85529 | 0.72073  0.42491  0.0
└──────────── 高噪 6 步（一采）────────────┘   └── 低噪 2 步（二采）──┘
```

三点必须一起看，否则很容易"看着像、其实不是这条路"：

1. **一采不能按 steps=6 单独算 beta**。独立 6 步 beta 的 σ 是 `1.0 0.99173 0.96936 0.92336 0.82061 0.54871 0`，切点落在 0.5487 而不是 0.7207 —— 二采起点整体偏掉，等于换了一条调度曲线。本档因此用哨兵调度 `bsai6plus2_high` / `bsai6plus2_low`，两段都从**同一次** 8 步 beta 计算结果里切。
2. **二采不重加噪**。一采在 σ≈0.72 收工，输出 latent 本身就是 `σ·ε+(1-σ)·x0` 的半噪底；再按 CONST 口径加一次噪会叠到等效 σ≈0.92（`σ·ε+(1-σ)·x` 二次混合），2 步二采就成了从零重画。本档直接沿用一采噪声状态，只补一步 `inverse_noise_scaling`（`x -> x/(1-σ)`）抵掉采样器内部的 `(1-σ)` 缩放，净结果是原样喂入。
3. **内容锁 / 结构闸门对该档让位**。v14.389 的 0.45~0.55 denoise 夹取与 0.85 结构相似度闸门都是为"一采已跑完整条曲线到 σ=0"的常规双采设计的。本档一采的合法产物就是半噪 latent，拿它当闸门基准会把正确二采判成"换了画面"并回退到半噪底（比不跑二采更糟）。该档连续性由"同一曲线 + 切点 σ 直送"保证。

**已知偏差**：空间放大是对半噪 latent 做的（与参考工作流一致），放大会在噪声上引入轻微插值痕迹，由二采 2 步低噪段吸收；`refine_upscale_factor` 与 `refine_align_to` 可按目标分辨率调整，工作流里的 1280x704 + align 32 即 `x2.0 + align 32` 的实测组合。

---

## 四、全局关键开关

| 参数 | 默认 | 说明 |
|---|---|---|
| dual_track_shift | **on** | 官方双轨迹采样，视频/音频独立 shift，默认开 |
| shift_video | **12.0** | 视频流 shift（官方12，DMAD用12，QAD用10） |
| shift_audio | **3.0** | 音频流 shift（官方3，DMAD用2） |
| selflift_tst_enable | **on** | SelfLift TST 少步画质补偿（闪屏/身份漂移/运动异常） |
| selflift_tst_tau | **0.2** | 论文推荐0.2，0.5太强，0=诊断 |
| temporal_chunk_tokens | **0（关）** | v14.307里程碑已全线关闭时间分块；空间分块(tile_count=4)保留 |
| semantic_bridge_enable | off | 语义桥 MLP（~11MB），增强指令遵循；默认关 |
| face_lock_mode | off | off / auto(参考图锁脸) / refine(小脸inpaint，需BSAI-FaceRefine插件) |
| refine_mem_mode | spatial (tiled) | spatial=4块空间分块；global=全序列注意力无接缝 |

---

## 五、常用搭配推荐

| 场景 | render_pipeline | one_shot_mode | one_shot_sampling | LoRA |
|---|---|---|---|---|
| **日常一镜到底 MV** | Sol-H3 Self-Lift Dual-Pass | on | 03 Dual-pass seamless (6+2) | 无（默认）或 Turbo-v4 |
| **一镜到底 2K 成片** | 同上 | on | 04 Dual-pass seamless 2K (8+4) | 同上 |
| **极速预览/草稿** | PDMD 2-step Turbo Draft | off | — | pdmd_2step_lora |
| **少步高质量一镜到底** | PDMD 4-step SelfLift Dual-Pass | on | 01 Single (seamless) | pdmd_4step_lora |
| **直出1080p** | PIKA H3 Flex 6+2 | on | 01 Single (seamless) | pika_h3_flex_ref2va_v1 |
| **高动态动作/长视频** | SingularityV2+Pika H3 8步 高动态长视频 | on | 04 Dual-pass seamless 2K (8+4) 或 01 Single (seamless) | pika_h3_flex_turbo_8step_hd_ref2va + 动作LoRA三选一（一采 0.5~0.6 / 二采 0.3~0.4） |
| **结构控制分镜** | SolarRenderer Structure Control | off 或 on | 按需 | solarrenderer 控制LoRA + 4步LoRA |
| **直播带货一键出片** | Live Commerce (fully automatic) | off | — | 无（12+4 配方） |
| **4K 电影感** | 4K Direct Secret Sauce | off | — | turbo_v4_step600 + MysticXXX_V4 |

---

## 六、新增 / 改名 / 调序档位的维护规程（必读）

`render_pipeline` 下拉**不是** ComfyUI 原生 combo，而是插件在 `web/extender.js` 里用自定义 DOM 下拉渲染的，取值来自**后端枚举 + 三份硬编码数据**。任何新增/改名/调序（含改快捷按钮）必须一次改全，顺序如下：

| 序 | 位置 | 文件 | 改什么 |
|---|---|---|---|
| 1 | 后端枚举 | `extender.py` `render_pipeline` options | 追加/改英文档名（必须与前端取值逐字一致） |
| 2 | 英文→中文映射 | `extender.py` `_RENDER_PIPELINE_EN2ZH` | 新英文档名 → 中文分支 label |
| 3 | 分支实现 | `extender.py` `elif _rp_mode == "<中文label>":` | 写该档配方，末尾由 `_rp_handled` 收口 |
| 4 | cycle | `extender.js` `QUICK_DEFS.render_pipeline` | 与后端 options 逐字一致、顺序一致 |
| 5 | cycleLabels | 同上一条 def | 按钮显示名，长度必须 = cycle |
| 6 | tints | 同上一条 def | 颜色梯度，长度必须 = cycle |
| 7 | cycleAliases | 同上一条 def | 旧中文 label → 新英文值（既有档位改名时必须补） |
| 8 | 旧值兼容表-白名单 | `extender.js` `H3LegacyCompat.OPTIONS.render_pipeline` | 值不在白名单会被 `norm()` 静默回落默认档 |
| 9 | 旧值兼容表-别名 | `extender.js` `H3LegacyCompat.ALIAS_CANON.render_pipeline` | 中文旧标签 → 英文规范值 |
| 10 | DEFAULTS | `extender.js` `H3LegacyCompat.DEFAULTS` 第 65 位 | 仅在改默认档时才动 |
| 11 | 跑自检 | `node --check web/extender.js`、`py_compile extender.py`、三表逐字比对、重启后 `/object_info/BSAIH3FilmFactory` 计 63 项（档数随版本递增，以 combo 长度为准） | 全通过才算改完 |

两条硬约束：任何新 widget 只能追加在 `optional` 最末尾（现役最后一项是 `refine_sigmas`），不得挤占既有 widget index；只改后端不改前端的效果是"UI 里选不到新档 + 含新档的旧工作流加载被打回默认档"。

---

## 七、Regenerate 2K 二采的适用面（BV1Yh4j6gEt3）

教程（《MiniMax H3又被玩出新花样了！潜空间重绘直冲2K！》）与 NVlabs/Sana `Open-H3-Regenerate-2K` 的做法只有四件事：

1. 低清草稿（384P~768P）只负责构图/运动；
2. 3D 卷积 latent 上采样器**直接放大到目标网格**（不解码再编码）；
3. 放大后的 latent **重噪到 sigma 0.909375**，3 步 Euler（`[0.909375, 0.857143, 0.666667, 0]`），CFG off；
4. 合并 LoRA（Refiner rank384 + LightX2V FL2VA Turbo v1.2 rank128 + LMS Sharp rank64）承担"少步 + 重新画细节"。

**结论：这不是一次"全管道升级"，而是一种只在特定档位成立的二采模式。** 是否可挂，按下表判断（`refine_sigmas` 端口本身就接受外部 SIGMAS，无需改代码即可试）：

| 档位 | 可否挂 regenerate 二采 | 原因 |
|---|---|---|
| 19 OpenH3Regenerate2K | **已内置** | 本档就是该方案，二采 sigmas 已固定注入 |
| 9 4K直出秘制酱料 / 11 双采2K HyperVAE / 25 双采2K官方条件放大 / 31 TaoMate 8+4 / 32 Singularity 8+3 / 24 Director / 17 Omni SelfLift / 22 4合1 / 1 默认 Sol-H3 / 4 FastH3-Trim / 5 6 7 8 26 | 可试，需单独验收 | 都有"latent 放大 + 少步二采"结构，起点改成 0.9 会从"抛光"变"重画"，细节更强但人物/道具会出现局部重绘 |
| 3 / 13 / 14 / 15 / 16 直播带货·对口型 / 29 PIKA 锁脸 | **不要挂** | 高 sigma 重绘会改嘴型、改产品 logo/文字，直接毁掉对口型与货品一致性 |
| 10 Omni 单采 / 12 QAD-v2 / 18 H25 / 21 透明视频 / 27 PDMD 2步 / 28 PTD | **无二采环节** | 单采档没有第二遍，挂不上 |
| 一镜到底链式（one_shot_mode=on） | **不要全片挂** | 段间靠 motion context 锚上一段尾 latent，0.9 重绘会让每段各自重画 → 人物漂移、接缝跳变 |

前提条件（缺一不可）：`models/loras` 里要有 Kijai 转换的 `minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors`（或 father558/DrakenZA 的全量合并版），配 LightX2V FL2VA Turbo v1.2 + LMS Sharp 一起挂；latent 上采样器用 `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`。**自制转换必须做 SwiGLU 变换，单纯改 key 名会得到发灰/噪点画面。**

---

*本表由 extender.py 源码自动提取整理，如管道参数在后续版本变更请以源码为准。*

---

## I. 「1采管线」+「2采管线」双下拉（v14.408）

源工作流 `v1.5.3` 的采样是**两段可独立换配方**的：1 采（`#502` 高噪段，低分辨率草稿）
与 2 采（`#610`/`#639`/`#676`/`#679`/`#699` 各自的低噪精修，高分辨率）。
单枚 `render_pipeline` 只能表达整链，无法组合；因此追加两个下拉（**都在 `optional` 最末尾**，
前面的 widget index 一个都不动，旧工作流零 NaN）：

| 下拉 | 选项 | 作用 |
|---|---|---|
| `first_pass_pipeline`<br>1采管线 | `Follow render_pipeline (default)`<br>`BSAI Fast Draft 6-step @0.5MP (euler, beta split)`<br>`BSAI SelfLift 5-step @0.5x (euler, cosine refiner)`<br>`Full-res 6-step (euler, no draft)` | 只覆盖 1 采的 步数/采样器/调度族（`bsai6plus2_high` 或 `bsai_selflift_high` 或保持原调度） |
| `second_pass_pipeline`<br>2采管线 | `Follow render_pipeline (default)`<br>`Off - 1st pass only (single-pass output)`<br>`BSAI Standard 2nd (lms, low-sigma 2-step)`<br>`BSAI Turbo 2nd (euler, beta 4-step 0.55)`<br>`BSAI SelfLift 2nd (lcm + cosine refiner 0.7)`<br>`BSAI Tiled 2nd (n_tiles 2, pad 128, batch 4)` | 只覆盖 2 采的 步数/采样器/低噪 σ 段/分块/显存策略；`Off` 直接出 1 采结果 |

**规则**

1. 两个下拉默认都是 `Follow render_pipeline (default)` —— 默认值下这段覆盖逻辑一个变量都不碰，
   46 个既有档（含 42–46）行为与 v14.407 逐项一致。
2. 低噪 σ 段**从 1 采所用的那条曲线切出来**（`_bsai_selflift_split` 或 `_bsai_6plus2_split`），
   保证 1采→2采 起点连续、不跳段。
3. 只有 `BSAI Turbo 2nd` 例外：它按源 `#663 BasicScheduler(beta,4,0.55)` 走独立曲线，不复用切分段。
4. `Off` 只在 `refine_enable` 上生效，画布与放大策略保持主档值，便于做"一采直出"试稿。

**组合示例**

| 想要的链路 | 1采下拉 | 2采下拉 | 总步数 |
|---|---|---|---|
| 源 `#488` 一采直出 | `BSAI Fast Draft 6-step @0.5MP` | `Off - 1st pass only` | 6（+低噪 2 段随族） |
| 源「BSAI标准二采」 | `Follow` | `BSAI Standard 2nd (lms)` | 6+2 |
| 源「BSAI极速二采4步」 | `Follow` | `BSAI Turbo 2nd` | 6+4 |
| 源「极速 SelfLift 二采」 | `BSAI SelfLift 5-step @0.5x` | `BSAI SelfLift 2nd (lcm)` | 5+2=7 |
| 源「极速分块 2 采」 | `Follow` | `BSAI Tiled 2nd` | 6+2（2 tiles/pad128/batch4） |


## II. 长视频 5 档（v2.202 · 跨段边界策略）

`render_pipeline` 从 54 档变为 **59 档**，最后 5 档是「长视频」族：采样全部沿用 6+2（1 采 6 步 / 2 采 2 步），
**只改段与段之间怎么接**。选它们不会改你的画布朝向、时长、帧数，只改边界语义。

| # | 档位（写回值，英文规范值） | 中文别名 | 边界语义 | 段头锁 video | audio | context / audio ctx |
|---|---|---|---|---|---|---|
| 55 | `LongVideo Inherit Chain (latent carry 22f)` | 长视频·继承链路（latent 直承） | 钉住上一段已放大的 2x 尾 latent，等于现在工厂的默认接法 | 6 行（22 帧） | 6 行 | `22` / `24` |
| 56 | `LongVideo Visual Cut (0f, chain reset)` | 长视频·视觉切换（0帧换场） | 整链复位：不带上段 motion context、不写锁尾缓存、掩码全放开 | 0 | 0 | `0` / `0` |
| 57 | `LongVideo Guide 22 (camera change)` | 长视频·引导22帧（换机位） | 给 22 帧参考但不锁：机位/景别可以换，人物仍连续 | 0（只给引导） | 0 | `22` / `0` |
| 58 | `LongVideo Hard AV 39 (locked A/V seam)` | 长视频·硬衔接39帧（锁音画） | 39 帧画面 + 音频一起锁死（11 行 / 62 tick），接缝完全不重画 | 11 行（39 帧） | 11 行 / 62 tick | `39` / `39` |
| 59 | `LongVideo Soft AV 39 (video exact, audio feather)` | 长视频·软衔接39帧（画面锁死·音频羽化） | 画面与 58 一致锁死；音频前 54 tick 锁 0，末 8 tick 半余弦 0→1 羽化 | 11 行 | 54 锁 + 8 羽化 | `39` / `39` |
| 60 | `BSAI H3 Temporal Upscaler 4x (de-smear, 0.5MP -> 2.0x, exact 24fps)` | BSAI 时序4x放大 (0.5MP→2.0x 消拖影) | 段内就地 4 倍时序潜空间放大：高运动块沿时间轴膨胀（最多 4x，插入 token 由 De-Smear V2 重生成）+ 高运动窗口 2 步蒸馏重绘 + 标量 2.0x 空间放大，解码后按 hold_map 收回精确 24fps。一采 0.5MP(960×544)→1920×1088 | 沿用用户参数（本档不锁段头） | 不重绘（音频不参与） | 跟随用户 |

**第 60 档「BSAI H3 Temporal Upscaler 4x」怎么用（v2.219）**

| 项 | 口径 |
|---|---|
| 一采画布 | **0.5MP 面积目标**（960×544 @16:9，32px 对齐），只走 Director 面积接管，**不注入绝对横版尺寸**（竖版仍是竖版） |
| 空间档位 | **标量 2.0x** → 1920×1088；2.857x 方案作废 |
| 时序档位 | `auto_adaptive_4x (1x/2x/3x/4x)`，平均膨胀上限 2.40（教程 02 生产档同款） |
| 重绘 | 只重绘 mask 命中的高运动窗口，`distilled_2step`=[0.80,0.42,0.0] + euler，`handle_blocks=1` |
| 步数/采样器/调度器 | **完全沿用用户手动参数**（本档不内置固定配方）；手动只设一采就跑一采 |
| 工厂二采 | 自动关闭（`refine_enable=False`），二采由本档的时序重绘承担 |
| 帧数/时长 | 与不修时**完全一致**（hold_map 取每组首帧回到原始 24fps） |
| 权重 | `models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors`（659MiB）+ `models/latent_upscale_models/h3_temporal_models/TaoMate-RefVSR-upsampler.safetensors`（1318MiB），两者可同目录管理 |
| 节点包 | `custom_nodes/Minimax-H3-Temporal-Latent-Upscaler`（v2.1.0）；缺件在派发时**直接报错**，不静默降级 |
| 成片解码 | 逐段单独解码（膨胀时钟不做 latent 级 pair 拼接），接缝不做 pair 校正、`seam_shift=0` |

**选档口诀**

- 同一场景、同一镜位、想接着往下演 → **55 继承**（最省、最连贯）。
- 换场景 / 换时间 / 换地点 → **56 切场**（一定要它，否则上段内容会渗进来）。
- 同场景换机位、换景别 → **57 引导**（给参考不给锁，画面才敢动）。
- 有对白 / 演唱、接缝不能有一帧抖动 → **58 硬衔接**（音画一起钉）。
- 要「看不出接缝」的成片 → **59 软衔接**（画面钉死，只让音频淡入，规避爆音）。

**硬约束（改这几档时必看）**

1. **AV 前缀只允许 39 / 90 / 141 / 192 / 243 帧**：1 latent 行 = 3.4 帧、1 帧 = 5/3 audio tick，
   只有这些长度能整除到整 tick。22 帧 → 36.7 tick 非整点，做音画锁会在接缝留半 tick 爆音，
   所以 57 档只做视频引导不给音画锁；`snap_av_frames(22) = (39, True)` 会抬到 39 并报原因。
2. 段头锁的掩码由 `bsai_h3_longvideo.override_masks()` 统一改写，**只动段头那几行**，其余帧的
   mask 原样保留；切场档（56）会把整段掩码全放开（一采已跳过尾锁/上下文，这是兜底）。
3. 这几档不参与时间分块（`_rp_no_temp_chunk = True`），全局屏蔽 `TEMPORAL_CHUNK_DISABLED=True` 不变。
4. 想临时强制某个边界语义（不改档位）：`BSAI_H3_LONGVIDEO_MODE=inherit|cut|guide22|hard_av|soft_av`。

**自检**：`python tools/check_long_video_boundary.py`（A 换算 / B 掩码数值 / C 接线 / D 与 084 期预设1 对齐）。

---

## III. 局部细节修复档（v2.270 → v2.288 · Bilibili BV1kNS3zGEjq）/ TaoMate-RefVSR-FIX region fix

**档名（逐字）**：枚举值 `BSAI-TaoMate-RefVSR-FIX (SAM3 track + low-noise region redraw)`；内部中文 label `BSAI-TaoMate局部修复 (SAM3追踪+低噪区域重绘)`；前端按钮 `TaoMate RefVSR-FIX (Region Fix)`。

**定位**：**纯手动面板档 + 段内后处理**。一采/二采/步数/采样器/画布/shift 全部沿用用户面板，本档不注入任何生成配方（不强制 0.5MP、不注入倍率、不扳画布朝向）。增量只有「每段采样完成后就地修一次主体细节」。

### 1. 每段做的事（`_sample_h3` 段尾钩子）

| 步 | 动作 | 实现 |
|---|---|---|
| 1 | 解出该段视频 latent 成员 | `_ff_extract_members`（NestedTensor 拆成员，视频取其一带全部 T） |
| 2 | latent → 帧（只解码一次） | `vae.decode`，取 RGB，`_resize_for_track` 把长边缩到 `TRACK_SIDE=720`（跟踪用，不参与出片） |
| 3 | SAM3.1 文本提示跟踪 | `sam3.1_multiplex_fp16` 走 `load_checkpoint_guess_config` 装 MODEL+CLIP；`clip.tokenize`＋`encode_from_tokens_scheduled` 得文本 cond；`SAM3_VideoTrack(images, model, cond, 0.5, 4, 1)` → `SAM3_TrackToMask` → `[N,H,W]` |
| 4 | 帧掩膜 → latent 掩膜 | `_latent_mask_from_frame_masks`：按 17 帧步长取代表帧 → `INTER_AREA` 缩到 latent 网格 → 外扩 `DILATE=24px`、羽化 `FEATHER=12px` |
| 5 | 面积闸 + 窗口 | 掩膜占比 >0.55 或 <0.002 → 该段跳过（日志写原因）；`_region_window` 取包围盒 +12% padding，换算到 latent 网格并对齐偶数；**T 维绝不裁** |
| 6 | 掩膜（v2.271 起不进 sampler） | 影像成员掩膜只在**贴回时**用于 latent 混合；不再作为 `denoise_mask` 交给 sampler（H3 AV `NestedTensor` 上该语义失效，见硬约束 5） |
| 7 | 低噪重绘 | `BasicGuider`(CFG 1.0 单前向) + `euler` + `sigmas=(0.5, 0.34, 0.16, 0.0)` 3 步（v2.295 补结点） + **`prepare_noise` 真噪声**；`TaoMate-RefVSR-1550-raw-PCA-r16` 强度 1.0 挂在 `model.clone()` 上（不污染本体） |
| 8 | 原位混合贴回 | `blend = 原 latent*(1-m) + 重绘*m`，`m=0` 处逐位取自原 latent；音频成员直接取本段原始 latent；一镜到底段头锁行强制 m=0 |
| 9 | **整帧二采细节回补（v2.288）** | 同一颗 RefVSR LoRA 另叠一份到**二采模型副本**上（`BSAI_REFVSR_FIX_LORA_REFINE`，默认 **0.7**）；`model` 本体不被覆盖，第 7 步的重绘仍从原模型挂 1.0，避免叠成 1.7。**不改任何采样参数**（步数/采样器/denoise/画布沿用面板） |

### 2. 五条硬约束（都来自实测，别改回去）

1. **不许整幅 masked 重绘**：1088p 整段约 183K tokens，24GB 卡在 `free 11.66GB` 时直接 abort（v2.261 实测）。只裁空间窗口，窗口超 `max_video_tokens` 就软退出本段。
2. **不许用空噪声**：`prepare_empty_noise` 会让 σ0.5 inpaint 退化成原图直通（看起来"跑了但没修"）。必须 `prepare_noise`。
3. **不许裁时间维**：音频成员要与视频成员同 T，裁 T 会让 AV 对齐崩；音频成员取原 latent 是「锁原声」的唯一正确做法。
4. **不许带着跳步缓存重绘**：LiteCa 特征缓存 / ForecastCache / EasyCache / TeaCache / CacheDiT / blockcache 都是按 timestep 复用主采样那几步的预测，本档只有 2 步、窗口内 token 内容与主采样完全不同，复用必然给出错结果（看着跑了其实没修）。`_strip_step_caches()` 在 clone 上摘三处：`wrappers`（`outer_sample`/`predict_noise`/`diffusion_model` 的 `easycache`/`forecast_cache` 键）、`transformer_options` 里的持有者、`patches_replace["dit"]` 里模块名命中的块补丁；日志按类汇总（如 `已剥离跳步缓存 60 处（liteca 59/forecast 1）`）。
5. **不许把掩膜交给 `denoise_mask`**（v2.271，真机事故）：`KSamplerX0Inpaint` 的 `out = out*mask + latent*(1-mask)` 在 H3 的 AV `NestedTensor` 上没生效，掩膜实际等于全 1 → 整幅 latent 被按 σ0.5 部分去噪，成片整帧彩色块（"全片马赛克模糊"，见 084 clip1 `h3_clip_2456_1_1798266465.mp4`）。掩膜必须在 latent 空间手工混合，并保留细节强度闸（重绘区 std <0.35x / >2.5x 原值 → 整段跳过，宁可不出效果也不糊片）。

### 3. 权重与跨机可移植

| 权重 | 放在哪 | 解析方式 |
|---|---|---|
| `sam3.1_multiplex_fp16.safetensors`（1.63 GB） | `models/checkpoints/` | basename 精确匹配 → `sam3.1_multiplex_*` 前缀回退 |
| `TaoMate-RefVSR-1550-raw-PCA-r16.safetensors`（148 MB） | `models/loras/`（子目录不限） | basename 精确匹配 → `TaoMate-RefVSR-1550-*` 前缀回退 |

- 不写盘符、不写版本目录、不复制权重、不建目录联接、不改启动器；`extra_model_paths.yaml` 映射的 G 盘模型库同样命中。
- 缺任一权重 → `preflight()` **开工前报错**并点明应放位置；**不静默降级**。
- 与「时序4x 档」的 `TaoMate-RefVSR-upsampler.safetensors`（`latent_upscale_models/h3_temporal_models/`）**不是同一个文件**，互不影响。

### 4. 与 Arbor_H3RegionRedraw 的关系

本机未安装 `ComfyUI-Arbor`，教程里的 `Arbor_H3RegionRedraw`(images/model/clip/vae/sampler/sigmas/masks/subject_masks/subject_references/audio/audio_vae → images/original_clips/refined_clips/report) 在插件内用 `bsai_h3_refvsr_fix.apply()` 复刻同语义：**不引入第三方依赖，只升级本插件即可用**。差异两处：① 参考图不单独接，直接用该段 ref2va conditioning 里的 `@图N`；② 重绘在 latent 空间完成、不解码再编码，避免二次编码损失。

### 5. 脚本内指定精修参考图（v2.272）

正文里给要精修的那张加标记：`@图1左手拿起@图2（精修）展示，然后放下，右手举起@图3（精修）展示`。

- 解析：`_ff_split_fix_ref_tags()` + `_FIX_REF_MARK_RE`，认 `（精修）(精修)【精修】[精修]〔精修〕<精修>`（可带"局部"/`fix`/`修复`/`精调`）。
- **只摘括号标记，`@图N` 保留**：主采样与文本编码照常知道用的是第 N 张图。
- 条件：命中槽号 → 取 `ref_items/ref_blocks` 子集 + 同一提示词 → 紧接着主条件再编一份 conditioning（TE 热着，最省）→ 存 `_FF_REFVSR_FIX_CFG["ref_conditioning"]`；主采样 `positive` 不动。
- `apply()` 优先用这份子集条件重绘；日志 `局部修复参考图 = @图2/@图3（…主采样仍用本段全部参考图）`。
- 未标注 / 标注图本段未激活 → 回退整段条件（行为同 v2.271）。开关 `BSAI_REFVSR_FIX_REF_TAGS`（默认 1）。
- 代价：带标记的段多一次 TE encode；不带标记零开销。

### 5.1 「修不修」按窗口判（v2.280）+ 二采全局安全线（v2.281）

真机第二次事故（085 期档61，17.8s 段）暴露两条必须先说清的因果：

1. **糊的不是本档，是二采掉兜底**：`二采 tokens=873,120` + 面板 `mem=global` → `Refine OOM`
   → `v1.92 模型全卸重驻留重跑` → 二采退回 **一采 34×60** → decode 544×960 →
   `输出重采样 bicubic → 1920×1088`，成片整帧 16px 块状马赛克
   （`h3_clip_2456_1_1798274039.mp4`）。本档在那一刻因为旧「整段 token 闸」**一次都没修**。
2. **所以判据必须换成窗口级**：正常成功时钩子拿到的是 68×120 二采 latent（107×68×120 = 873K tokens），
   任何"整段上限"都会让本档永远跳过。

- `_region_windows()`：逐帧掩膜 → `cv2.connectedComponentsWithStats` 连通域 → 各 12% padding →
  相交合并 → latent 偶数对齐 → 按**单窗** `max_video_tokens`（默认 210000）与 `max_windows`（默认 6）
  过滤，面积大者优先；整段超预算只打日志、不再 `return None`。
- `apply()` 逐窗重绘、逐窗细节闸、逐窗混合贴回；`report` 增加 `windows / windows_done / windows_total`。
- refine OOM 兜底（`extender.py`）：新增 `_fb_upscaled`（比较 `samples` 与 `_samples_pre_upscale` 的空间几何），
  放大过的段先尝试分块重绘以**保住 68×120**，不再直接退回一采尺寸重跑。
- `BSAI_H3_REFINE_GLOBAL_MAX_TOKENS`（默认 `700000`）：`mem=global` 的物理安全线，超线自动改分块二采并打日志；
  设 `0` 或调大即回到纯 global。
- `BSAI_H3_REFINE_DYN_MAX_TOKENS`（v2.282，默认 `700000`）：dynamic（`ModelPatcherDynamic`）整帧豁免的上限。
  真机 085 二次复现：v14.199 已判定「873,120 tokens 激活余量不足 → 转 6 块」，却被
  `v14.59x-dyn dynamic 豁免` 撤销 → 整帧照跑 → `allocated 20.44GB + 申请 8.42GB` OOM →
  `v1.92 全卸重驻留` → 3 块重跑（白等 25 分钟）。超线即撤销豁免，直接翻块。
- 每次二采都会打一行 `v2.282 二采 tokens 安全线: mem=… tokens=… cap=… wholeframe=… -> 超线, 改分块 / 整帧直跑`，
  事后可直接确认走的是哪条路。

### 6. 调参与自检

- `plugin_env_defaults.json`：`BSAI_REFVSR_FIX_TARGET / _THRESHOLD / _MAX_OBJECTS / _DETECT_INTERVAL / _TRACK_SIDE / _DILATE / _FEATHER / _LORA_STRENGTH / _SIGMAS / _MAX_SEGMENTS / _REF_TAGS`（默认值见 README 第九节）；窗口上限 `max_windows`（代码默认 6）。
- 二采相关：`BSAI_H3_REFINE_GLOBAL_MAX_TOKENS`（默认 700000，global 二采超线自动分块）。
- 自检：`python tools/check_pipeline_recipes.py`（v2.270 块 17 条 + v2.271 3 条 + v2.272 5 条 + v2.280 3 条 + v2.281 2 条）、`python tools/check_quickbar_enum_sync.py`、`python tools/check_plugin_env_defaults.py`、`node --check web/extender.js`。
- 日志前缀 `[BSAI RefVSR FIX]`，每段一行汇总（跟踪命中 / 掩膜占比 / 窗口 / tokens / LoRA / sigmas / 跳过原因）。
| 63 | BSAI-Hourglass2K (Token Hourglass) | BSAI-Hourglass2K（token 沙漏加速二采） | 采样配方与默认 6+2 双采逐项同参（一采 6 步 euler/beta @0.5MP 960×544 → 二采 2 步 euler denoise 0.45 + 3D latent ×2.0 → 1920×1088），唯一差别是二采 MODEL 挂一层 Token Hourglass（首 6 / 尾 14 层原生，中段 30 层 2×2 合并）；要求二采画布为 64 整数倍，1920×1088 正好满足 | 沿用采样链（本档不分块、不分时序段） | 不重绘（音频不参与） | 跟随用户 |

## V. 档63「BSAI-Hourglass2K」—— token 沙漏加速二采（v2.323 · 教程 BV1AD26zWEGG）

**它是什么**：MiniMax H3 的 **Token Hourglass**。50 层 DiT 里首 6 层与末 14 层保持原生 32×32px token，
中段 30 层把每 2×2 空间格（4 个 token）合并成 1 个 —— 中段注意力要算的 token 变成 1/4，
尾段 14 层回到原生分辨率收细。教程口径就是「加速放在二采、首采别挂」。

**为什么这一档正好贴合电影工厂**：本机 2 采标准输出 1920×1088 = 64×30 × 64×17（latent 68×120，行列皆偶），
是教程里加速最明显的尺寸；一采 960×544 的 544 = 64×8.5，不是 64 的整数倍，上游 `merged_groups`
会直接 raise，所以本档**只挂二采**。

| 项 | 口径 |
|---|---|
| 采样配方 | 与「默认 6+2 双采」**逐项同参**：一采 6 步 euler/beta shift 12，0.5MP 960×544；二采 2 步 euler、denoise 0.45、3D latent 标量 ×2.0 对齐 32 → 1920×1088 |
| 唯一差别 | 二采 MODEL 多挂一层 Hourglass（质量预设：首 6 / 尾 14 原生、face 9%、adaptive 16%、hierarchical） |
| 分块 / 时序段 | **不分块、不分时序段**（`tiled_refine=False`、`spatial_tile_enable=False`、`_rp_no_temp_chunk=True`）；tokens >1.1M 时原有 dense 回退 / 分块兜底仍生效 |
| 画布约束 | 二采宽高必须是 **64 的整数倍**；1920×1088 与竖版 1088×1920 都满足。非整数倍画布（如 4:3 的 1632×1224）由运行时守卫整档退原生 50 层直算，只提示一次，不报错 |
| 微调（环境变量） | `BSAI_H3_HOURGLASS_FIRST` / `LAST` / `FACE` / `ADAPTIVE`；`LAST=26` 人脸更好但更慢 |
| 性能预期 | 中段注意力 token 降到 1/4，二采单段耗时明显低于同参的原生二采（实测请以本机日志为准） |
| 已知弱项 | 小脸、快速运动、小字（教程同款）——这几类镜头建议留档61/档62 |
| 日志生效证据 | `[H3 Extender] v2.323 BSAI-Hourglass2K …`、`沙漏二采` 挂载行、`Hourglass begin/stop = 6/35` |
| 依赖 | 全部内置（`vendor/h3_hourglass/`，GPL-3.0，原样 vendored），不装任何外部节点、不走管理器 |

**怎么用**：渲染管道选 `BSAI-Hourglass2K (Token Hourglass)`，其余按默认 1080p 16:9 跑；
想和默认档比"快多少、画质差多少"，直接切 `BSAI H3 6+2 (default)` 跑同一条脚本即可（两档只差沙漏一层）。
