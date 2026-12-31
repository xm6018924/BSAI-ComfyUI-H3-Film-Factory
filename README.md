# BSAI ComfyUI H3 Film Factory ｜ BSAI ComfyUI H3 Film Factory

**MiniMax H3 电影工厂** — 多 Clip 分镜逐帧生成 + 单 Clip 重渲染 + 参考图资产库 + 二次采样画质修复 + per-Clip 实时预览解码
**A complete film production toolkit for MiniMax H3** — multi-Clip storyboard generation, single-Clip re-render, asset library, dual-sample quality refinement, per-Clip live preview

> 中文说明见下方；English documentation follows each section.

> 🏁 **里程碑 M1 · 2026-12-11 · Tela 引擎 + 字幕自动上屏** —— 出片自带 Tela 三步双采画质与跟口型的字幕，跑完即成品。档案见 **[MILESTONES.md](./MILESTONES.md)**
> Milestone M1 · 2026-12-11 · Native Tela two-pass + speech-timed subtitles — a run now ends with a deliverable. See **[MILESTONES.md](./MILESTONES.md)**

---

| 📖 介绍 | 🏁 **里程碑 M1** | 🔥 **最新升级（v14.474→483）** | 🚀 渲染管道速查 | 🧩 节点 | ⚙️ 参数 | 🎬 透明视频 | 📝 更新说明 | 📦 安装 | 🎬 示例 |
|---|---|---|---|---|---|---|---|---|---|
| [插件介绍](#插件介绍--introduction) | **[Tela + 字幕上屏](./MILESTONES.md)** | **[本次升级与用法](#latest-upgrade)** | [渲染管道速查与画质/速度最佳设置](#渲染管道速查与画质速度最佳设置--render-pipeline-guide) | [节点清单](#节点清单--node-list) | [主节点参数](#主节点参数--main-node-parameters) | [透明视频管道](#透明视频渲染管道--transparent-video-pipeline-v14233) | **[👉 全部更新说明](./CHANGELOG.md)** | [安装](#安装--installation) | [工作流示例](#示例工作流--example-workflows) |



<a id="latest-upgrade"></a>

## 🔥 最新升级与使用说明（v14.474 → v14.488 ｜ 档61 v2.310–v2.315 · 档62 v2.316–v2.321 · 档63 v2.323）/ What's New & How To Use (v14.474 → v14.486)

> 本节是 2026-12-29 ~ 12-30 这批改动的**操作手册版**：多了什么 → 在哪点 → 吃什么权重 → 跑多久 → 日志哪一行才算真生效 → 不满意怎么回退。逐条根因与真机取证在 [CHANGELOG.md](./CHANGELOG.md)，里程碑叙事在 [MILESTONES.md](./MILESTONES.md) 的 M14 系列。
> This is the operator's manual for the 12-29 ~ 12-30 batch: what changed → where to click → which weights it needs → how long it runs → which log line proves it really ran → how to roll back. Per-item root causes and on-machine evidence live in [CHANGELOG.md](./CHANGELOG.md); the narrative lives in MILESTONES.md (M14).

### 版本总览 / Version Overview

| 版本 | 档位 | 这一版解决了什么 / What it fixed |
|---|---|---|
| **v14.488** | **档63 v2.323（新增）** | 新增 BSAI-Hourglass2K (Token Hourglass)：与默认 6+2 双采**逐项同参**，只把二采 MODEL 多挂一层 token 沙漏（首 6 / 尾 14 原生，中段 30 层 2×2 合并），中段注意力 token 降到 1/4 —— 正好命中电影工厂 2 采的 1920×1088（64 整数倍）。上游 GPL-3.0 原样内置，不装外部节点 / New tier: same 6+2 recipe as default, but the 2nd-pass MODEL carries a Token Hourglass (6+14 native blocks, middle 30 merged 2x2), cutting mid-block attention tokens to 1/4 — exactly on our 1920x1088 second pass. Upstream vendored in-tree (GPL-3.0), no external node |
| **v14.486** | 档62 v2.321 | **二采最终出片硬锁 1920×1088**（960×544 × 2.00，align 32 已对齐）：锁在两处声明写入并每轮复位，倍率降级 / 分块 / 后写都改不了成片尺寸 / Second-pass output hard-locked to 1920×1088, applied at both manifest write sites and reset per run |
| **v14.485** | 档62 v2.320b | 产品区**窗口间 / 片间硬回收显存**（`gc.collect` + `soft_empty_cache` + `empty_cache` + `ipc_collect`），治"一步卡 25 分钟" / Hard VRAM recycle between windows and clips, fixing the 25-minute single-step stall |
| **v14.484** | 档62 v2.320 | 产品名抽取改**三级优先 + 噪词清洗**；参考图角色判定补"标签后 10 字"；文件名后缀中英文别名（`_stem_alias`）与 `_prod_stems` 别名比对——同一支产品取名不同也能对上图 / Product-name extraction now has a 3-level priority with noise-word cleaning; reference-image role detection also reads the 10 chars after the label; bilingual file-name suffix aliases (`_stem_alias`), so the same product under different names still matches its image |
| **v14.483** | 档62 v2.318c | `@图K` 名字纠正不再碰人物槽位（只有「××瓶/霜/液/罐/膏」类图名参与纠偏），并新增**人物参考在场校验**日志——出片"不像参考图"时一眼看出链路断在哪 / Name-based `@图K` rebinding now only touches product images, plus a "person reference present?" log line |
| **v14.482** | 档62 v2.317b/318b/319 | ① 高密度画布**真跑起来**（倍率下限生效，672px 窗口不再退回 1.0）；② 跟踪目标改为 `product`（人物区不再白烧）；③ `@图K` 名字纠正的上下文截止到下一个 `@图` 标记；④ 新增**分段时间锚定**纪律，治"两支瓶混在同一段" / HD canvas actually runs now; product-only tracking; context window capped; per-segment product anchoring rule |
| **v14.481** | 档62 v2.317 | 产品区从 384px CNN 4x 插值改回教程 `Arbor_H3RegionRedraw` 口径：**升到自己的高密度画布（短边目标 512px，自适应倍率 1.2–3.0）σ 0.6 起点真重画**，参考图随 conditioning 进每个窗口。产品卡选图改**文件名优先**，资产槽位顺序不再影响 0–5s / 5–10s 的图 / Product region goes back to the tutorial's RegionRedraw path: upscale to its own canvas (512px short side, 1.2–3.0×) and redraw at σ0.6; product card picks by file name |
| v14.480 | 快捷条 | `upscale_engine` 补上 Winky 两档（后端枚举 v14.473 早有、前端 `cycle` 漏写 → 快捷条选不到；两个自检脚本报 DESYNC，已转绿）/ The quick bar now exposes `winky_fast` / `winky_detailed` (backend enum existed since v14.473, the front-end cycle list was missing them) |
| v14.479 | **档62 v2.316（新增）** | 补上教程 BV1kNS3zGEjq 的「另一半」：二采改成**空间 4 块 2K 真采样**（σ 递减 0.62/0.44/0.26），2K 细节由模型生成而不是插值放大。档61 一行未动 / New tier: the second pass itself now resamples on a 4-tile 2K grid (σ descend 0.62/0.44/0.26) instead of interpolating a 1MP latent |
| v14.478 | 档61 v2.315 | 瓶与台词对调的真根因是 `input/bsai_assets/asset_order.json` 的槽位顺序；产品区改走**段首产品卡**；掩膜几何贴片默认关 / Root cause of the bottle/dialogue swap was the on-disk asset order; product legibility now comes from a per-segment **product card**; the mask paste is off by default |
| v14.477 | 档61 v2.314 | 掩膜丢帧不再静默跳过，改整幅带死区高频回灌；掩膜闸提到 4x tile 之前；字幕根因定案（H3 会画引号里的台词）/ Empty-mask frames fall back to whole-frame high-frequency re-injection; mask gate moved ahead of the 4x tiling; subtitle root cause pinned |
| v14.476 | 档61 v2.313 | 高密度再采样的预算闸改成按**单帧画布**判（原来按整窗判，永远过不了闸 → 功能等于不存在）/ HD resample budget gate is now judged per single-frame canvas, so the feature actually runs |
| v14.475 | 档61 v2.312 | HD 再采样按**时间切片**升画布（片间重叠 4 帧梯形拼接）；产品 ROI 精修贴回改乘**主体掩膜**，不再把人脸当产品锐化 / HD resample upscales per time slice; ROI paste-back is multiplied by the subject mask |
| v14.474 | 档61 v2.310–v2.311 | 窗口 latent 逐帧升到 1.5× 画布再低噪采样；产品框像素域精修从「整块 4x」改「分块 4x + 原片高频回灌」 / Windows are resampled on a 1.5× canvas; ROI polish switched from a single 4x block to tiled 4x plus original high-frequency re-injection |

### 一、档62 新增：「Arbor 分块 2K 精修」/ New tier: Arbor Tiled 2K Refine (v2.316 → v2.319)

**它和档61 的分工（两档互不重复，别当成同一条路的 A/B）/ How it differs from 档61 (the two tiers never overlap)**

- **档61 = TaoMate 局部修复**：采样配方**完全沿用你的面板**，增量只有段尾「高密度画布再采样 + SAM3 掩膜内低噪重绘 + 段首产品卡」。
- **档62 = Arbor 分块 2K 精修**：二采是**自包含配方**（不吃面板的 2 步/0.45，也不吃速度预设）——强制空间 4 块、σ 递减 3 步、latent ×2.00；产品区再走**自己的高密度画布**（短边 512px、σ0.6 起点）真重画，不是 384px CNN 4x 插值。
- 档61 = local detail fix on top of **your** sampling recipe. 档62 = a self-contained second pass that **resamples the upscaled latent on a 4-tile 2K grid**, then redraws the product region on its **own high-density canvas** (512px short side, σ0.6) instead of a 384px CNN 4x interpolation. Pick 档61 to keep your own first/second-pass settings; pick 档62 when the 2K detail itself must be sampled rather than upscaled.

**怎么选 / How to select**：渲染管道下拉选 **「BSAI-Arbor分块2K精修 (4块空间二采+σ递减+局部重绘)」**（英文规范值 `BSAI-Arbor Tiled 2K Refine (4-tile spatial, sigma-descend, region redraw)`，快捷条标签 `Arbor Tiled 2K Refine (Tiled+Sig)`）。它是档位表的**末位（最新档）**。

**档62 内置配方（手改面板无效）/ Built-in recipe (panel widgets are overridden)**

| 项 / Item | 值 / Value |
|---|---|
| 一采 / First pass | 沿用面板：示例工作流 = 6 步 euler/beta、denoise 1.0、960×544、context 22 / audio_context 24 |
| 二采步数与曲线 / Refine steps & sigmas | `euler`，**σ 0.62 / 0.44 / 0.26 / 0.0** 三步（外接 `refine_sigmas`，覆盖内部 beta 调度） |
| 二采放大 / Refine upscale | latent **×2.00**，对齐 32px；音频锁定（`refine_audio_denoise=0`） |
| 空间分块 / Spatial tiling | `tiled_refine=True`、`tile_count=4`、`tile_overlap=128`、`spatial_tile_enable=True`，内存档强制 `spatial`（global 与分块互斥） |
| 高低噪切分 / Split-sigma | 关闭（`_FF_SPLIT_SIGMA_MODE=False`）：一采跑满整条曲线，二采是低噪续采而非半噪骨架 |
| 产品区跟踪 / Tracking | SAM3.1 文本跟踪；**档62 只跟 `product`**（`target_text="product"`）——真机首跑把提示设成 `product|person`，4 个窗口里一半是人物区，白烧约 20 分钟，且与档61 定位重复 |
| 产品区画布 / Product canvas（v2.317） | **高密度画布再采样开**（`hd_resample_enable=1`）：窗口升到**短边目标 512px**（自适应倍率 **1.2~3.0**，`hd_scale_min` 强制生效，避免"窗口本来就 672px → 倍率算成 0.76 → 退回 1.0 → HD 等于没跑"的老坑）→ `hd_sigmas=0.6/0.42/0.24/0` 三步 euler → 按时间切片（重叠 4 帧）降噪 → 落回原网格、按掩膜羽化贴回；预算 `hd_max_tokens=320000`、结构闸 `hd_min_corr=0.45`；**参考图随 conditioning 进每个窗口**（Arbor：每块保留全部参考图） |
| CNN 轻层 / CNN light layer | 只保留很轻一层（`roi_detail_back=0.15` / `roi_polish_strength=0.6` / `roi_unsharp=0.3`）：与采样重绘不打架，也不再出"平滑的锐" |
| 段首产品卡 / Product card | **开**（`label_card_enable=1`，1.3s 缓推到标签特写）；**选图按文件名主干**（「精华液」→ 精华液.webp），槽位顺序不再决定对调；掩膜贴片 `label_paste_enable=0` |

**出片尺寸 / Output size（v2.321 硬锁）**：二采最终成片**必须是 1920×1088**（一采 960×544 × 2.00，align 32 已对齐）。锁设在**声明侧**的两处写入上并每轮复位，所以高密度画布、4 块空间分块、二采预算降级、后写覆盖都改不了成片尺寸；日志出现 `v2.321 输出尺寸硬锁: 1920x1088` 即为生效，若推导值不同会打 ⚠️ 并仍按锁出片。
The second-pass output is **hard-locked to 1920×1088** (960×544 × 2.00, already 32-aligned). The lock is applied at both manifest write sites and reset per run, so HD canvas, tiling, budget degradation or the later overwrite cannot change the delivered size.

**成本 / Cost**（真机 243 帧单段实测 + 预估）：一采 6 步约 3 分钟；二采 3 组 × 4 块 = **12 次分块前向约 18 分钟**（225K tokens/块，单块 30–155s）；产品区 VAE 解码 1088×1920×243 + SAM3 跟踪约 2.3 分钟，然后每个产品窗口按时间切片跑 1.5× 画布（约 5 片 × 3 步），**约 +11 分钟/窗口**。整片落在 **45–60 分钟**量级。赶时间请回档61 或普通双采档。
On real footage (243 frames): first pass ≈3 min; the 12 tiled second-pass forwards ≈18 min; product region: decode + SAM3 tracking ≈2.3 min, then each product window runs sliced 1.5× HD sampling ≈+11 min. Total 45–60 min. Use 档61 when you need speed.

**权重 / Weights**：只要 **SAM3.1 multiplex**（`models/checkpoints/sam3.1_multiplex_fp16.safetensors`）+ **TaoMate-RefVSR LoRA**（`models/loras/` 下任意子目录）。开工前校验不过会**直接报错**（不静默降级），报错里点明该放哪。

**生效日志 / Proof in the log**：

```text
[H3 Extender] v2.317 档=BSAI-Arbor分块2K精修: 二采 = 空间 4 块(overlap 128px) × σ 递减 3 步 0.62/0.44/0.26/0 (euler) × 2.00 放大(对齐 32px) + 产品区**高密度画布再采样**(短边目标 512px, 倍率 ×1.2~×3, σ 0.6/0.42/0.24/0, 参考图随 conditioning 进窗, LoRA 1.00) + 段首产品卡; 一采沿用面板 6 步 euler/beta denoise=1.0; 开工前校验: OK
[H3 RefVSR-FIX] 高密度再采样切片：t=243 → 5 片 × ≤64 帧（重叠 4，画布 1088x1920，倍率 ×1.2= 短边 806px / 目标 512px）
[H3 Extender] v2.318 @图2 按段文本点名「精华液」改绑到 @图3（槽位顺序不再决定产品对错）
[H3 Extender] v2.318c 人物参考在场：<Picture 1> = 柳香如4视图1088.png
[H3 Extender] v2.319 clip[0] 单段单产品锚定: 【分段时间锚定】本片按脚本分秒推进 … 0–5 秒画面里出现的是「精华液」这一支；5–10 秒是「精华霜」那一支…
[H3 LabelPaste] v2.315 段首产品卡：62 帧按参考图整瓶铺入 …
```

没有第一行 = 没进档（多半是下拉值没被识别 / 工作流存的是旧值）；`人物参考在场` 若变成 `⚠️ v2.318c 人物参考没进本段`，别怀疑脸，先查脚本 `@图1` 与资产槽位。

**没移植的部分（如实记录）/ Not ported**: 教程里的 `Arbor_H3AddGuide`（每 17 帧锚定引导帧，约 +24% token）。本档二采起点 σ0.62 的底图已经是一采放大后的 latent，构图与运动都在，引导帧在低噪续采里近乎冗余；真要吃它得先把整段 latent 解码一遍取锚帧（解码两次、显存与耗时翻倍）。已记 TODO。

### 二、档61（TaoMate-RefVSR-FIX）v2.310 → v2.315 的五处升级 / Five upgrades in tier 61

1. **高密度画布再采样（模型侧，v2.310 / 切片 v2.312 / 单帧闸 v2.313）**：窗口 latent 逐帧双三次升到 `hd_scale`（默认 **1.5×**）画布 → `hd_sigmas`（默认 **0.45/0.24/0**）低噪再采样 → 落回原网格。升画布**按时间切片**（片间重叠 `hd_slice_overlap`，默认 4 帧，梯形权重拼接），预算按**单帧升画布后的 tokens** 判（`hd_max_tokens` 默认 260000）。三道闸：tokens 预算 / 细节强度闸（0.35×~2.5×）/ 结构相关性闸（掩膜内相关系数 < `hd_min_corr` 0.55 判"改了内容"）。任一不过或抛异常 → **退回原位重绘**，绝不会比旧版更差。
2. **产品 ROI 分块精修（像素域，v2.311）**：`384px` core / `64` overlap / `32` halo 切块，每块外扩取样、超分后只取中间 core（块边伪影留在 halo 里），重叠带加权拼回，再叠**原片高频回灌 0.25 + USM 0.45**。大产品框不再一次性 4x 顶爆显存。
3. **ROI 贴回改乘主体掩膜（v2.312）**：贴回权重从"矩形羽化"改成 `矩形羽化 × 逐帧主体掩膜`（裁框 → 双线性放大 → `max_pool 5` 膨胀 → `avg_pool 9` 羽化）。原来首帧 product 包围盒会把左边人脸一起框进去，人脸被当产品放大锐化成"鳞片纹"（实测 cheeks lap 84.9 → 299.6）；现在掩膜外的皮肤与背景一个数都不动。
4. **掩膜丢帧不再静默跳过（v2.314）**：掩膜在框内覆盖 < `roi_empty_mask_thr`（0.02）的帧不再跳过、也不再拿早已冻结的旧包围盒截静态矩形（会撕硬边），改为该帧**整幅带死区的 3×3 高频回灌**（增益 `roi_empty_mask_usm` 0.45）；同时把掩膜闸提到 4x tile 之前，丢帧批次不再白跑超分。
5. **段首产品卡（v2.315）**：每个脚本时间段开头 `label_card_seconds`（默认 **1.3s**）用**参考图整瓶真像素**铺进画面：本帧高斯模糊 16 + 压暗 0.55 当虚化背景，参考图按 `label_card_height`（0.94 帧高）居中叠上，1.3s 内缓推到 `label_card_max_scale`（2.0×）标签特写，末段补 0.55 USM，进出各 `label_card_fade`（0.18s）交叉淡化，回灌同量级胶片颗粒。**不吃掩膜、不吃瓶型**——模型把瓶画成什么样都不影响这张卡的真字。掩膜几何贴片（`label_paste_enable`）默认 **0**：真机 242/243 帧贴得上但视觉不可用（模型画的瓶型与参考图不是同一支 → 双层字 + 字被拉扁），这条路线不再迭代。

**产品卡参数（写进 `plugin_env_defaults.json` 即长期生效）/ Product-card knobs**：`label_card_enable`(1) / `label_card_seconds`(1.3) / `label_card_fade`(0.18) / `label_card_height`(0.94) / `label_card_zoom`(0.06) / `label_card_max_scale`(2.0) / `label_paste_grain`(0.45)；贴片侧另有 `label_paste_enable`(0) / `label_paste_strength`(0.88) / `label_paste_max_de`(26) / `label_paste_min_cover`(0.2)。

**生效日志 / Proof in the log**：

```text
[H3 RefVSR-FIX] clip1 区域重绘 窗口1/4：... （窗口 = 连通域拆窗）
[H3 RefVSR-FIX] v2.314 产品 ROI 精修：171/243 帧掩膜内 ...
[H3 RefVSR-FIX] v2.314 掩膜丢帧回落：67/243 帧（主体掩膜覆盖 <2%，改整幅高频回灌 USM 0.45）
[H3 LabelPaste] v2.315 段首产品卡：62 帧按参考图整瓶铺入 ...
```

### 三、必踩的坑（这次都是用真机片钉死的）/ Traps proven on real footage

1. **资产槽顺序在 `input/bsai_assets/asset_order.json`，不在画布**。脚本写 `@图2 精华液 / @图3 精华霜`，而磁盘文件写的是 `[人物, 精华霜, 精华液]` 时，渲出来就是**瓶与台词对调**；工作流 JSON 里的 `widgets_values` 顺序是对的也没用。**v2.318 起加了兜底**：段落文本里点名「精华液/精华霜」，`@图K` 就按**图名改绑**（日志留证），产品卡也按**文件名主干**选图 —— 槽位错了不再直接毁片，但这行 `v2.318 @图K 按段文本点名…改绑` 出现就说明磁盘序还是错的，建议顺手改回。人物槽位（`@图1`）永不参与改绑。
2. **工作流文件会被 UI 保存反写**。文件落盘后只要在画布里再点一次保存，画布状态就会把文件覆盖回旧值（真实案例：文件 21:43 落盘，21:52 被覆盖回旧资产顺序与旧脚本，21:53 排队渲的就是被覆盖的那份）。**加载文件后不要在 UI 里点保存；若保存过，先核对资产顺序再渲。**
3. **引号里只放台词，任何指令必须出引号**。H3 会把引号里的文字**直接画成底部字幕**（实测"镜头稳定不晃"被烧成字幕），提示词里写"不要字幕"挡不住。要"原生音色 + 零字幕"只有一条路：先用现脚本跑一遍拿到模型自己生成的声音，再用这条音轨走 `lip_audio` + 去掉时间轴台词重渲一遍（多一遍一采时间）。
4. **一个 clip 里两支产品轮流出现，会被模型混用**。脚本写「0-5s 是精华液 / 5-10s 是精华霜」，模型同时看到两支参考图，就会在 0-5s 里插精华霜的大特写。H3 CFG=1.0 没有负向分支，写"不要出现另一支"无效。**v2.319 起自动前置「分段时间锚定」纪律**（纯正向、只写哪一段出现哪一支、不带 `<Picture N>` 编号），触发条件是"同段 ≥2 个时间段且产品名互不相同"；单产品脚本不生成。

Keep only dialogue inside quotes; any camera/quality instruction must sit outside them, otherwise H3 voices it **and** paints it as burned-in subtitles. For native timbre with zero subtitles the only route is the two-pass method: run once to capture the model's own audio, then re-render with that track on `lip_audio` and the timeline dialogue removed. When two products alternate inside one clip, name only the product of each segment (positive wording, no "do not show the other one") — v2.319 injects that rule automatically.

### 四、回退开关 / Rollback switches

| 开关 / Switch | 默认 / Default | 作用 / Effect |
|---|---|---|
| `hd_resample_enable`（`BSAI_REFVSR_FIX_HD`） | `1` | `0` = 关掉高密度画布再采样（档61 / 档62 都退回原位重绘，等于 v2.303 / v2.316 老行为） |
| `hd_scale` / `hd_target_px` | `1.5` / `512` | 固定倍率 / **自适应目标短边像素**（`0` = 关闭自适应，退回固定 `hd_scale`） |
| `hd_scale_min` / `hd_scale_max` | `1.2` / `3.0` | 自适应倍率上下限；**下限强制生效**——档62 靠它避掉"窗口短边本来就 672px → 算出 0.76 倍 → 退回 1.0 → HD 等于没跑"的老坑 |
| `hd_sigmas` | 档61 `0.45/0.24/0` · **档62 `0.6/0.42/0.24/0`** | 高密度再采样曲线：档61 是润色，档62 是真重画细节 |
| `hd_slice_overlap` | `4` | 时间切片之间的重叠帧数，调小=更快、接缝更硬 |
| `hd_max_tokens` | 档61 `260000` · 档62 `320000` | 单帧升画布后的 tokens 预算，超了退回原位重绘 |
| `hd_min_corr` | 档61 `0.55` · 档62 `0.45` | 结构相关性闸（掩膜内相关系数低于它就判"改了内容"→ 回落原位） |
| `roi_polish_enable` | `1` | `0` = 关掉产品 ROI 精修（CNN 通路整条不跑） |
| `roi_tile_px` / `roi_detail_back` | `384` / 档61 `0.25` · **档62 `0.15`** | 调到 ≥ 裁剪区边长即等价旧单块路径；`0` 去掉原片高频回灌 |
| `roi_polish_strength` / `roi_unsharp` | **档62 `0.6` / `0.3`** | 档62 里 CNN 只当轻层（采样重绘接管产品区，避免"平滑的锐"打架） |
| `roi_empty_mask_thr` / `_usm` | `0.02` / `0.45` | 掩膜丢帧的整幅回落阈值与增益 |
| `label_card_enable` | `1` | `0` = 不插段首产品卡（画面完全回到模型原样） |
| `label_paste_enable` | `0` | `1` = 重新开启掩膜几何贴片（真机判过不可用，不建议） |
| `BSAI_REFVSR_FIX_TARGET` | `product` | 跟踪目标，可写 `face` / `logo` / 中文词；**档62 内部锁 `product`**（写别的也按 product 跑） |

### 五、验收清单 / Acceptance checklist

1. 重启 ComfyUI 后端（改了插件代码必须重启，运行中的进程不会热加载）。
2. 加载工作流后**先核对资产顺序**：`input/bsai_assets/asset_order.json` 与卡片里的 `@图N` 是否一一对应（v2.318 起名字优先会兜底，但磁盘序错会多打一行改绑日志，最好直接改回正确序）。
3. **档62** 日志应依次出现：`v2.317 档=BSAI-Arbor分块2K精修 …` → `高密度再采样切片：… 倍率 ×1.5= 短边 …px / 目标 512px`（倍率必须 >1，等于 1.0 就是没跑 HD）→ `v2.318c 人物参考在场` → 多产品脚本再加一行 `v2.319 单段单产品锚定`。
   **档61** 日志：`窗口N 高密度再采样`、`产品 ROI 精修：N/243 帧`、`[H3 LabelPaste] v2.315 段首产品卡`。
4. 若出现 `高密度再采样失败 …（退回原位重绘）`，说明该机模型不接受异尺寸画布——自动退回原位重绘，不崩、不糊。
5. 验收看四件事：**产品标签真字可读**、**掩膜外人脸不被锐成"鳞片"**、**底部没有模型自画字幕**、**两支瓶不混段**（0–5s 只该出现「精华液」那一支）。

---

<a id="latest-fixes"></a>

## 🔥 历史修复与使用说明（v2.159 → v2.176）/ Earlier Fixes & How To Use (v2.159 → v2.176)

> 本节覆盖 2026-12-10 ~ 12-11 这批改动：**现象 → 根因（通俗版）→ 你要怎么用 → 日志怎么核对 → 怎么回滚**。完整技术记录（根因链、取证数据、桩测）见 [CHANGELOG.md](./CHANGELOG.md)。
> This section covers the 2026-12-10 ~ 12-11 batch: symptom → plain-language root cause → how to use it → how to verify in logs → how to roll back. Full technical detail lives in CHANGELOG.md.

### 版本总览 / Version Overview

| 版本 | 日期 | 你看到的问题 | 一句话改法 |
|---|---|---|---|
| **v2.179** | 12-11 | Tela 档接歌曲 lip_audio 口型不明显 | 新增 tela_lip_priority（默认关）：二采 denoise 0.20→0.10、3→4 步、TaoMate 0.75→0.45，二采少改写脸、保留一采锁定的嘴型；远景全身构图本身看不出，需中近景正面 |
| **v2.178** | 12-11 | 提词结果只在 SRT 里，卡片上看不见，改字得开记事本 | SUB 面板新增「导入提词到卡片」：按分镜回填各卡片 Subtitle 框，改完存盘再渲染走 per_clip，不再跑 ASR（0.03s） |
| **v2.177** | 12-11 | SUB 两个参数行的长标签横向溢出到节点外 | 这两行已有快捷按钮，改用官方可见性 API 隐藏；双语标签缩成一句短中文兜底 |
| **v2.176** | 12-11 | 自动提词只有环境变量能开，快捷条上找不到按钮 | 快捷条新增 `SUB AUTO` 按钮（默认开、随工作流保存）：SUB ON 打开且卡片/提示词都没写字幕时，自动从人声出 SRT 草稿再上屏；关掉则不出稿 |
| **v2.175** | 12-11 | 脚本里没写字幕，但还想让字跟着歌/口播走；自动提取的字又没法改 | 没人写字幕时 demucs 分离人声 + whisper large-v3 自动提词，先落 `output/bsai_subtitles/extender_<节点号>.srt` 再上屏；改这份 SRT 重跑即生效，不再跑 ASR |
| **v2.174** | 12-11 | `BSAI H3 Final Decode & Export` 出片要 **6:18.2s**，改一个字等一轮 | 新增 `merge_mode`，默认 `fast` 直接复用渲染阶段已拼好、已烧字幕的 `preview.mp4`，零重编码 copy 出片（实测 **0.059s**，与预览 MD5 一致）；校验不过自动回退 `quality` 重编码 |
| **v2.173** | 12-11 | 插件根目录挂着一个删不掉、截断不了的 `_crash_faulthandler.log` | 崩溃日志改写到 `logs/`，启动时把遗留文件并入后删除 |
| **v2.172** | 12-11 | IndexTTS 节点被 Ctrl+B 旁路后报 `'IndexTTSBridge' object is not subscriptable` | lip_audio/lip_voice 入口先校验类型，直接说清哪个端口收到什么、怎么修 |
| **v2.171** | 12-11 | 字幕与口型**完全没对上**（开头两句就差 1.5s、同句在相邻两段重复出现） | 句界改成真静音/间隙/包络谷混合候选 DP；每条 cue 只归属一段 |
| **v2.170** | 12-11 | 长句字幕**左右被裁**（开头一两个字没了、句号贴边） | 按画面宽自动折行 1~3 行，2 行不小于原字号 72%，字号只缩不放 |
| **v2.169** | 12-11 | 口播被当成歌曲处理（句界切在句中换气上）、长素材吸附半径不够、末句一路挂到片尾 | 用"停顿里到底有没有能量"分口播/歌曲；吸附半径按句长自适应；片尾只留到最后一次发声 |
| **v2.168** | 12-11 | MV/唱歌（`lip_audio`）的歌词字幕**句界落在正在唱的字中间** | 带伴奏时改吸包络"呼吸点"，字数比例 + 节距做有序子集 DP 全曲对齐 |
| **v2.167** | 12-11 | 全片字幕样式只能一张卡一张卡改 | 点 `SUB` 弹面板，一次性设全片字体/字号/颜色/底板 |
| **v2.166** | 12-11 | 提示词里一行写两句会挤成一条字幕 | 提示词块也按 。！？； 切句（6 行切 8 句） |
| **v2.165** | 12-11 | 字幕轴要靠改 bat 才能开关 | 快捷条新增 `SUB ON/OFF` 按钮，默认关、随工作流保存 |
| **v2.164** | 12-11 | 字幕**越往后越抢拍**，句子说到一半就换字 | 句界吸附到 VAD 实测停顿（单调 DP 匹配），逗号停顿不参与 |
| **v2.163** | 12-11 | 字幕是**整段一张静态字**，和口播语音没有时间关系 | 用 lip_voice 的发声时间轴逐句上屏（VAD + 字符加权对齐） |
| **v2.162** | 12-11 | 口播成片**后半段整段没声音**（约 5.95s 起静音到片尾） | 视频段长锁定音频段长，落在 H3 的 17 帧网格上；渲完不污染分镜模板 |
| **v2.161** | 12-11 | Tela 档出片**声音是对的、口型全不对** | 一采改用 `--audio forced` 强制喂 lip_voice，不再让引擎自造对白音轨 |
| **v2.160** | 12-10 | 预设 1（6+2）**clip2 起每段段首掉画质** | 二采段头锁行内容从 1x 放大块换成上一段真实 2x 尾 latent |
| **v2.159** | 12-10 | 竖版 9:16 工作流**出片被扳成 1920×1088 横版** | 显式目标尺寸与用户画布朝向冲突时转置，面积不变、倍率仍 2.000 |
| **时间分块** | 12-10 | 任何档位都可能被时间分块切段 | 全局屏蔽，唯一闸门 `bsai_feature_guard.TEMPORAL_CHUNK_DISABLED` |

### 〇、两条配套改动：端口校验与日志归位（v2.172–v2.173）/ Two supporting fixes

**音频端口的类型前置校验（v2.172）/ Up-front type check on the audio ports**：IndexTTS 的 Loader / Synthesis 被 Ctrl+B 旁路后，`INDEX_TTS_MODEL` 会沿着 bypass 直通链路灌进 AUDIO 口，以前要一路跑到切段处才抛 `TypeError: 'IndexTTSBridge' object is not subscriptable`，堆栈里既看不出是哪个端口，也没说怎么修。现在 `extend()` 入口先校验 `lip_audio` / `lip_voice`：不是 AUDIO 就直接报出**端口名 + 实际对象类型 + 两种修法**；带 `waveform`/`sample_rate` 属性的对象会自动转成标准 AUDIO。正常音频链路行为完全不变。
When the IndexTTS Loader/Synthesis nodes are bypassed, `INDEX_TTS_MODEL` propagates into an AUDIO port and used to blow up deep inside the slicer. Both lip ports are now validated up front and report the port, the offending object and the two fixes; AUDIO-like objects are adapted silently. Valid AUDIO input behaves exactly as before.

**崩溃日志归位 `logs/`（v2.173）/ Crash log moved out of the plugin root**：faulthandler 原本把 `_crash_faulthandler.log` 直接写在插件根目录，跑久了根目录会积一个运行日志；更麻烦的是它被运行中的进程独占，想删删不掉、想截断也截断不了（`Remove-Item` 与 `WriteAllText` 双双被拒）。现在写入 `<插件>/logs/_crash_faulthandler.log`，启动瞬间把根目录遗留文件的内容并入新日志再删除，删不掉会打印原因。崩溃栈落盘能力不变。
The faulthandler log now lives in `<plugin>/logs/`; on startup any legacy root file is merged into the new log and removed. Crash-stack capture is unchanged.

### 一、口播成片后半段静音（v2.162）/ Second half of the film goes silent

**现象 / Symptom**：一条 10s 的 clip，前半有人声、后半安静。实测 `silencedetect` 给出 `silence_start: 5.954625`，与「音频段 5.95s、画面 10s」严丝合缝。

**根因（三处口径叠加，不是音频坏了）/ Root cause**：

1. TTS 只合成 29.98s 台词，工作流却是 5 个分镜 × `duration=10`（共 50s）；
2. 后端把台词按时长分给前面几段，并把多出来的段自动置 `render_enabled=False`，但切分时总时长仍把这些已关闭段算进去 → 比率虚高到 1.77x，触发「等分」兜底，台词被切成 5×5.95s；
3. 渲染端仍按 `duration=10` 推导 243 帧 → 每段音频只够铺 5.95s，剩下 4s 用零填充 → 成片后半静音。

**现在怎么用 / How to use it**（默认已开启，无需任何设置）：

- 分镜 `duration` 可以照旧写你想要的 10s，**不必**手工对齐台词长度；
- 台词明显短于分镜总时长（>1.3x）时，台词会被**按帧网格均分到全部分镜**，并自动重新启用被关掉的段 —— 画面一个都不丢，代价是每段变短（本例 5.88/5.67/5.67/5.67/7.08s）；
- 台词长于分镜总时长时，前面各段保持整帧，多出来的时长由**末段**吸收；
- 你在卡片里填的 `duration` 只是模板：渲染期间临时改小，**渲染结束会自动还原**，不会把你的模板永久改掉。

**日志核对 / Check the log**（两条都在 = 生效）：

```
[H3 LipSync] v2.162 CLIP总时长(...) > 音频总时长(...): 按 17 帧网格均分到 5 段, 视频段长锁定为音频段长...
[H3 LipSync] v2.162 段时长已写回 clips (5 段): 1:10.00->5.88s, 2:10.00->5.67s, ...
```

成片可用 `ffmpeg -i out.mp4 -af silencedetect=noise=-45dB:d=0.3 -f null -` 复核，正常情况下除片尾外不应再出现长静音段。

**回滚 / Rollback**：`BSAI_H3_LIP_SYNC_VIDEO=0`（只切音频、不改段长的旧口径）。

### 二、Tela 档口型对不上（v2.161）/ Tela lip-sync mismatch

**根因**：Tela 一采缺省按 `--audio generate` 走，引擎会**自己造一条对白音轨**，视频口型跟着那条假音轨动；工厂随后只把音频行换成你的 lip_voice → 声音对、口型错。二采 3 步 denoise 0.20 只能在既成口型上微调，改不了台词。

**现在怎么用 / How to use it**：选 `BSAI Tela 3-step Dual-Pass (Tela engine)` 档、分镜挂上 `lip_voice` 即可，一采会自动把本段 lip 波形作为 `forced` 音轨喂给引擎，并按帧数严格对齐样本数。口型锁选项保持推荐的 `Lock lip-sync (recommended)`。

**日志核对**：`[H3 Tela] 1采强制音频 = lip_voice (10.12s @ forced, 覆盖 243 帧 ≈ 10.12s)`。

**注意**：若日志出现「引擎拒绝 forced，本段回退 generate」并标注口型不同步，说明音轨格式被引擎拒绝 —— 优先检查 lip_voice 是否为 1~2 声道、采样率是否正常（引擎要求单/双声道）。

**回滚 / Rollback**：`BSAI_TELA_FORCE_LIP_AUDIO=0`。

### 三、预设 1 从 clip2 起段首掉画质（v2.160）/ Clip-head quality drop from clip 2

**根因**：一采段头锁行是 **1x 内容**（34×60），二采 latent 已经是 **2x**（68×120），二采又按同样行数 `noise_mask=0` 锁死不重绘 → 段首是「1x 放大块 + 上下叠影」，约 9 帧后突然变清晰。clip1 没有段头锁，所以天然干净、问题只在 clip2+ 出现。

**现在怎么用 / How to use it**：默认已修，无需操作。段头锁**行数与位置完全不变**（连续性不掉），只是内容换成上一段真实的 2x 尾 latent；缓存缺失或形状不符时自动回退旧行为，不会打崩渲染。

**日志核对**：`v14.240 非分块二采段头锁 keep: 段头 N 行锁定为上一段 2x 尾 latent(v2.160 高清源)`。

**回滚 / Rollback**：`BSAI_H3_HEAD_LOCK_SRC=off`。

### 四、竖版被扳成横版（v2.159）/ Portrait forced to landscape

**根因**：`BSAI_H3_REFINE_TARGET=1920x1088` 是常驻的用户级环境变量（原本给参考工作流 #606 写死横版用），二采的「显式目标尺寸直通」分支无条件吃它，用户选 9:16 也照样出横版。

**现在怎么用 / How to use it**：什么都不用改。显式目标尺寸只在**与用户画布朝向冲突**时转置（面积、像素预算、二采倍率 2.000 全部不变），同朝向的横版工作流行为完全不变；收尾还有一层朝向一致性总兜底。

**日志核对**：`v2.159 显式目标尺寸与用户画布朝向冲突: ... -> ...`；若触发兜底会打印 `v2.159 ⚠️ 管线输出画布与用户朝向冲突: ...`。

### 五、时间分块全局屏蔽（2026-12-10）/ Temporal chunking globally disabled

**现状**：所有渲染档位默认禁用时间分块，快捷条上**没有** TmChunk 按钮。入口处强制 `temp_chunk_enable=False` / `temporal_chunk_tokens=0`，`plan_temporal_segments()` 恒返回单段，3D Latent 超清的 chunk_length 一并失效。

**唯一闸门**：`bsai_feature_guard.py` 的 `TEMPORAL_CHUNK_DISABLED = True`。**恢复**需要同时把 `web/extender.js` 的 `BSAI_TEMPORAL_CHUNK_OFF` 改为 `false`，然后重启 ComfyUI。

### 六、PIPE 总开关与预设 1–4 的关系（v14.422 / v14.545）/ PIPE master switch vs presets

**PIPE OFF**：所有配方档（预设 1–4 写入的 render_pipeline、FastH3 Omni 单采、直播带货、Recast、Remix、Viggle、Rhythm 等）**全部旁路不生效**，只剩参数区手动 1采/2采 参数照常工作，日志打印 `v14.423 配方旁路(渲染管线总开关=关)`。

**预设 1–4 快捷按钮**：**故意不进门控**（v14.545 设计）—— PIPE OFF 时点它仍会一键写入配方并把 PIPE 自动切回 ON。也就是说「预设按钮」= 想用配方；「PIPE OFF + 手动参数」= 完全自己配。

### 七、口播字幕自动上屏（v2.163 → v2.173）/ Speech-timed subtitle burn-in

**一句话 / In one line**：把稿子写进提示词，按一下 `SUB`，出片时字幕自己按口播音频的真实时间轴逐句上屏——不用对时间码，不用二次剪辑。
Write the script into the prompt, hit `SUB`, and every line burns in on the real speech timeline at render time — no timecode work, no second pass in an editor.

**三种写稿方式（任选一种）/ Three ways to feed the script**：

1. **全片文案贴一张卡**：把口播稿按句换行，整段贴进**任意一张**分镜卡片的 Subtitle 框（多行 = 全片文案），后端按整条音频对齐后再分发到各段。
   Dump the whole script, one line per sentence, into any single clip's Subtitle box; the backend aligns against the full track and distributes per segment.
2. **每段各写一句**：每张卡片写自己那句，逐段独立对齐，精度最高，推荐。
   One line per clip card, aligned per segment — highest precision, recommended.
3. **什么都不贴**：在全局提示词里留一个引导行，例如 `全片上屏字幕：` 或 `主播讲话内容的上屏字幕：`，后面逐行写稿，遇到 `[分镜1]：` 自动停止抽取。
   Leave it out of the cards and put a lead-in line in the global prompt (`全片上屏字幕：`), one line per sentence; extraction stops at the next `[分镜N]：`.

**开关 / Switches**：快捷条上的 `SUB ON / SUB OFF`（v2.165）是总开关，**默认 OFF = 完全不叠加字幕轨**，成片画面保持原样，状态随工作流保存。环境变量是保底：设了 `BSAI_H3_SUBTITLE_SYNC=1/0` 就以它为准（批量固化用），不设就听按钮。
The `SUB ON / OFF` button is the master switch, **default OFF = no subtitle track at all** and the setting travels with the workflow. `BSAI_H3_SUBTITLE_SYNC=1/0` overrides the button when set (for batch runs).

**SUB AUTO：没写字幕就自动提词（v2.176，默认开）/ Auto-transcribe when there is no text**：紧挨 SUB ON 的第二个按钮。开 = 卡片 Subtitle 与全局提示词字幕块**都为空**时，从 `lip_audio` 人声跑 demucs + whisper large-v3，先落可手改的 `output/bsai_subtitles/extender_<节点号>.srt` 再上屏；关 = 没文案就什么都不出，也不跑 ASR。它只管"要不要提词"，上屏仍由 SUB ON 决定；env `BSAI_H3_SUBTITLE_ASR=0` 是更高优先级总闸。状态随工作流保存。
`SUB AUTO` sits next to SUB ON. ON (default) = when both the card Subtitle boxes and the global-prompt subtitle block are empty, transcribe the `lip_audio` vocals (demucs + whisper large-v3) into an editable SRT draft and burn it; edit the SRT and re-render to use your own text with no ASR. OFF = no transcription. It only decides whether to draft; burning still needs SUB ON. `BSAI_H3_SUBTITLE_ASR=0` overrides everything.

**导入提词到卡片（v2.178）/ Import the draft into the clip cards**：`SUB` 面板最下面那个按钮。点一下，把自动提词的结果按分镜写进每个卡片的 Subtitle 框（段内多句自动换行），卡片上立刻可见。之后就是普通卡片文案：**直接改字 → Ctrl+S 存工作流 → 再渲染按卡片上屏，不再跑 ASR（实测 0.03s）**。草稿本身在 `output/bsai_subtitles/extender_<节点号>.clips.json`，接口 `GET /h3_extender/subtitle_draft?key=extender_<节点号>`。
The bottom button in the `SUB` panel writes the auto-transcription back into every clip card's Subtitle box (multiple sentences per segment become separate lines), so it shows up on the cards immediately. From then on it is ordinary card text: **edit the words, Ctrl+S, re-render — no ASR runs again (0.03s measured)**. Draft lives at `output/bsai_subtitles/extender_<node>.clips.json`, served by `GET /h3_extender/subtitle_draft?key=extender_<node>`.

**样式和原有字幕一模一样 / Same look as the existing subtitles**：逐句 cue 与 v2.140 静态字幕共用同一条 drawtext 链 —— 字体 `subtitle_font`（默认 `msyh.ttc`）、字号 `subtitle_font_size`（默认 24）、颜色 `subtitle_color`（`#FFFFFF`）、底板 `subtitle_box` / `subtitle_box_color` / `subtitle_box_width`、水平居中 + 底部 5% 画高边距、行距 px×0.18。逐句上屏只是多挂了一个 `enable='between(t,a,b)'` 时间窗，没有新增任何样式参数。
Cues share the exact same drawtext chain as the static subtitles; per-line timing only adds an `enable='between(t,a,b)'` window. No new style parameters.

**点 `SUB` 弹面板，一次设完全片（v2.167）/ Film-wide style panel**：字体下拉（读后端 `/h3_extender/fonts` 全量清单）、字号（8–200，按 544 高标定）、颜色（取色器 + `#RRGGBB`）、底板开关 / 底板色 / 边框宽，另有「恢复默认（雅黑 24 白字无底板）」。改的是 `clips_json` 里每个分镜的 `subtitle_*` 字段，逐卡仍可再单独微调；纯前端，**刷新页面即生效，不用重启**。

**字号随画幅自动缩放 / Font size follows the frame**：实际像素 = `subtitle_font_size × 画面高 ÷ 544`，也就是恒定占屏高约 4.4%，横竖版视觉大小一致，差别只在窄画幅必须折行。下表是默认 24 的实测值（`BSAI_H3_SUBTITLE_SCALE` 可覆盖系数）：

| 画幅 / Frame | 字号 / px | 占屏高 / % of H | 短句 / Short | 长句 / Long |
|---|---|---|---|---|
| 1088×1920（9:16） | 85 | 4.43% | 2 行 | 3 行 |
| 1920×1088（16:9） | 48 | 4.41% | 1 行 | 1 行 |
| 1920×1080（16:9） | 48 | 4.44% | 1 行 | 1 行 |
| 1080×1920（9:16） | 85 | 4.43% | 2 行 | 3 行 |
| 1024×1024（1:1） | 45 | 4.39% | 1 行 | 2 行 |
| 720×1280（9:16） | 56 | 4.38% | 2 行 | 3 行 |

竖版长句觉得压画面就把字号调到 20（竖版约 71px），想更醒目调到 28（约 99px，长句会更早折行）。
On portrait, drop `subtitle_font_size` to 20 (~71px) if three lines feel heavy, or raise to 28 (~99px) for more presence.

**时间轴怎么定 / How the timeline is decided**：三步，全部基于真实音频，不靠猜。
Three steps, all driven by the actual audio.

1. **VAD 找发声区间**：10ms/20ms 短时能量切语音段，得到每段起止、有效语音总长。
2. **句界落点**：把三类候选放进**同一个单调 DP**——真静音停顿（基础代价 0）、VAD 间隙（0.25）、包络谷（0.9）；距离项按吸附半径归一化后只占 0.6，另外对 ≤0.30s 的短间隙按缺口长度加罚（句中换气）。含义很直白：**"这里是不是真的停下来了"压过"离按字数算的比例点有多近"**。
3. **归属与收口**：每条 cue 按**句中点**归属唯一一段（跨段句子不再在相邻两段各烧一遍）；片尾若越过最后一次发声，收在最后一次发声 +0.25s；单条最短 0.45s，且不越过下一条起点。

English: VAD gives speech spans; boundaries come from one monotone DP whose candidates are true silences (base cost 0), VAD gaps (0.25) and envelope dips (0.9), with a normalized distance term weighted 0.6 so **evidence of a real stop beats closeness to the character-count estimate**. Each cue belongs to exactly one segment by its midpoint, so a cross-segment line is never burned twice; the tail is clipped to the last voiced frame +0.25s.

**为什么上一版会全错 / Why the previous build was off**：旧路由是二选一——真静音停顿够就用停顿，不够就整条切到"包络呼吸点"。连读的 TTS 常常只够一半（32s 素材：4 个真停顿 vs 7 个句界），于是句界被丢到字与字之间的谷上，开头两句就差 1.5s。
The old router was all-or-nothing: enough true pauses meant pause snapping, otherwise the whole track fell back to envelope dips that sit between characters.

**长句自动折行（v2.170）/ Long captions wrap**：一句话超过画面能放下的宽度时，`drawtext` 的居中算式会算出负偏移，左右一起被裁（1088 宽 + 85px 只放得下约 11 个全角字）。现在烧录前先排版：能一行就一行；放不下就按 2 行、3 行反算字号（**字号只缩不放**，2 行不低于 72%，到 3 行不设下限），断行优先落在标点后、标点不进行首、末行孤字并回上一行，最终宽度恒定在画面 90% 以内。
Captions are laid out before burning: one line if it fits, otherwise 2–3 lines with the font scaled **down only** (2-line floor 72%), breaking after punctuation, width always within 90% of the frame.

**歌曲 / 唱歌（`lip_audio`）也走这套字幕（v2.168）/ Songs are covered too**：`lip_audio` 是最高优先级驱动音轨，`lip_voice` 有值时直接接管，两者任一存在就生成逐句 cue。区别只在候选构成：带伴奏的歌从头到尾都有能量，VAD 静音少、包络谷多，DP 自然多选"谷"当乐句边界；清唱或间奏真空的地方照样能吃到真停顿。日志会写清本次实际用了哪几类候选。
`lip_audio` is the top-priority driver; either port produces cues. Accompanied songs simply end up with more dip candidates and fewer true silences, and the DP picks accordingly — you no longer have to tell it "this is a song".

**日志核对 / Check the log**：

```
[H3 Subtitle] v2.171 口播字幕轴同步: 文案 14 句 (全局提示词字幕块, global),
  语音段 16, 有效语音 28.28s / 全长 31.37s → 14 条 cue 分发到 4/4 段
  | 句界吸附 11/13 | 候选 混合候选 真静音 4 / 间隙 7 / 包络谷 0 | cov=0.9
[H3 Subtitle]   seg2   0.64-  2.30 (1.66s) 把最前沿的模型，
[H3 Subtitle]   seg2   2.32-  3.98 (1.66s) 变成今天就能上手的工作流。
[H3 Subtitle] v2.171 口播字幕已烧 h3_clip_2242_1_xxxx.mp4: 14 条 cue
```

- `句界吸附 A/B`：A 是落在真停顿或间隙上的句界数，B 是句界总数。
- `候选 真静音 / 间隙 / 包络谷`：本次实际选中的三类各多少。**口播片里"包络谷"越接近 0 越可靠**；如果口播片大量落到包络谷，多半是底噪偏大（停顿里能量不低），要么降底噪重录，要么手动收紧 `BSAI_H3_SUBTITLE_SNAP_TOL`。
- 逐条 cue 表就是最终烧录的时间码，错位排查直接对着它看。
- English: `句界吸附 A/B` counts boundaries snapped onto a real pause or gap; the candidate split shows which kind was used — for speech, **envelope dips near 0 means solid alignment**. The per-cue table is the exact burn timeline.

**常见问题 / Troubleshooting**：

- **完全没有字幕**：先看快捷条是不是 `SUB OFF`，日志只会有一行 `开关关闭 → 不叠加任何字幕`。
- **字幕整体偏移**：看 `文案 N 句` 是否和音频内容对得上；句数差太多会打印"文案与音频不匹配"告警——那说明字幕块不是这条音频的稿子，任何对齐算法都救不了。
- **某句重复出现**：v2.171 起已按句中点唯一归属，若仍重复，升级后重启进程再看 cue 表。
- **报 `'IndexTTSBridge' object is not subscriptable`**：上游 IndexTTS 的 Loader / Synthesis 被 Ctrl+B 旁路了，`INDEX_TTS_MODEL` 直通进了音频口。v2.172 起会直接报出端口名和两种修法；修法就是在该节点上按 Ctrl+B 恢复，或把 `lip_voice` 改接已合成好的音频。

**回退 / Rollback**：

| 环境变量 | 作用 / Effect |
|---|---|
| `BSAI_H3_SUBTITLE_SYNC=1/0` | 强制开/关，胜过按钮 / override the button |
| `BSAI_H3_SUBTITLE_BURN=0` | 全局关烧录 / disable burning entirely |
| `BSAI_H3_SUBTITLE_SNAP=0` | 关掉全部吸附，回纯比例口径 / pure proportional layout |
| `BSAI_H3_SUBTITLE_SNAP_TOL` | 吸附半径（不设则 `max(1.5, 0.5×句均发声)`） / snap radius |
| `BSAI_H3_SUBTITLE_MIN_CUE` | 单条最短显示，默认 0.45s / minimum cue length |
| `BSAI_H3_SUBTITLE_SCALE` | 字号系数，默认 1/544 / font scale factor |
| `BSAI_H3_SUBTITLE_ROUTE=legacy` | 退回 v2.169 的"停顿/呼吸点二选一"路由 / legacy router |

#### 没写字幕时：自动提词出稿（v2.175）/ No script text? Auto-transcribe a draft

卡片 Subtitle 与提示词字幕块**都为空**时才触发，有文案时优先级完全不变。

链路：`lip_audio` → demucs `htdemucs` 分离人声 → whisper `large-v3` 转写（自带段级时间戳）→ 草稿 SRT + 当轮直接上屏。

- 草稿位置：`<ComfyUI>/output/bsai_subtitles/extender_<节点号>.srt`。**用记事本/剪映/Premiere 改这份文件，下次渲染就按它上屏，不再跑 ASR**（实测 0.01s）。
- 想重新提词：删掉该 srt，或设 `BSAI_H3_SUBTITLE_ASR_REDO=1`。
- 实测（40s 音频，5090）：demucs 加载 0.5s + 分离 1.7s + whisper 加载 8.3s + 转写 3.4s ≈ **15.7s**；248s 整首歌约 40s。
- ASR 必然有错字，别当成品：先自动出稿、再人工改 SRT 定稿。实测样本「天地多辽阔」被识别成「地多辽阔」。
- 开关：`BSAI_H3_SUBTITLE_ASR=0` 关、`_ASR_SPLIT=0` 跳过人声分离、`_ASR_MODEL`、`_ASR_DEVICE=cpu`、`_ASR_LANG`、`_ASR_DIR`、`_ASR_REDO=1`。
- 显存：demucs 约 1.5GB + whisper 约 3GB，先后跑、跑完即释放；只在渲染结束（Tela 子进程退出）后的字幕阶段执行。

English: triggered only when both the card Subtitle and the global subtitle block are empty. `lip_audio` → demucs `htdemucs` vocal separation → whisper `large-v3` (segment timestamps) → draft SRT plus immediate burn-in. Edit `output/bsai_subtitles/extender_<node>.srt` and the next render uses it instead of re-running ASR. Measured 15.7s for 40s of audio. ASR always has typos — treat the SRT as a draft to correct, not a final cut.

### 八、重启与验收清单 / Restart & acceptance checklist

1. 这批改动都在 Python 侧（`extender.py` / `tela_engine.py` / `bsai_feature_guard.py`），**必须重启 ComfyUI 进程**才生效；只有 `web/*.js` 可以只刷新页面。重启前确认其它端口没有正在跑的渲染。
2. 重渲一条对口型/口播片，先在日志里找齐上面各条 `v2.162` / `v2.161` / `v14.240` / `v2.159` 标记。
3. 成片用 `silencedetect` 查后半段静音，用逐帧口部运动能量对音频包络做互相关查口型（`ncc@0` 应在 0.3 以上；只有 0.0x 说明压根没被音频驱动）。
4. 竖向工作流顺手确认成片分辨率与工作流选择的宽高比一致（9:16 就应是 1088×1920，而不是 1920×1088）。
5. 口播片检查字幕是否**逐句**跟随：日志里要有 `口播字幕轴同步: 文案 N 句 … → M 条 cue`，逐段烧录时有 `口播字幕已烧 …: K 条 cue`；成片应「说到哪句、出哪句」，停顿处字幕消失。若快捷条是 `SUB OFF`，日志只有 `开关关闭 → 不叠加任何字幕` 一行，成片不该有任何字幕——先确认按钮状态再看日志。
   For speech clips, look for `文案 N 句 … → M 条 cue` and `口播字幕已烧 …: K 条 cue`; the film should reveal each line as it is spoken and go clean during pauses. With `SUB OFF` the log holds a single `开关关闭` line and the film must be subtitle-free.
6. MV / 唱歌片（`lip_audio`）开 `SUB ON` 后，日志的 `候选 混合候选` 里「包络谷」占比会明显上升（伴奏让整条音轨都有能量），`句界吸附 A/B` 的 A 应接近 B；成片应当「唱到哪句、出哪句」，副歌不出现整屏糊着的长句。
   For songs on `lip_audio`, expect more `包络谷` candidates (the backing track keeps energy everywhere) and A close to B in `句界吸附 A/B`; the chorus must not collapse into one long caption.
7. 对齐质量就看两个字段：`句界吸附 11/13` 与 `候选 混合候选 真静音 x / 间隙 y / 包络谷 z`。**口播片 z 越接近 0 越可靠**；z 很大通常是底噪偏大（停顿里还有能量），要么降底噪重录，要么手动收紧 `BSAI_H3_SUBTITLE_SNAP_TOL`；若同时提示「文案与音频不匹配」，那是稿子本身不对，别调参数。
   Judge alignment from two fields: snapped boundaries `A/B` and the candidate split. **For speech, dips near 0 means solid alignment.** A large dip count usually means noisy floor — denoise the take or tighten `BSAI_H3_SUBTITLE_SNAP_TOL`; if the "text does not match this audio" warning also appears, the script itself is wrong, not the parameters.
8. 逐条核对：日志新增的 cue 表（`seg2  0.64- 2.30 (1.66s) …`）就是最终烧录时间码，任取中间两句在成片的对应时间点抽帧，字幕内容与时机应完全一致。末句不该在人物停止说话的画面后继续挂着；要临时关掉全部吸附回到纯比例，设 `BSAI_H3_SUBTITLE_SNAP=0`。
   The per-cue table in the log is the final burn timeline — sample the film at those timestamps and the text must match. The last line must not hang past the final voiced frame; `BSAI_H3_SUBTITLE_SNAP=0` falls back to pure proportional layout.

---

## 渲染管道速查与画质/速度最佳设置 / Render Pipeline Guide

> 本节为 v14.311 新增，帮助你在 30 个渲染管道档位中快速选到**最佳画质**或**最佳速度**的搭配。
> This section (added v14.311) helps you pick the best-quality or best-speed recipe among the 30 render-pipeline tiers.

### 〇、Tela 原生双采档怎么用 / Native Tela two-pass

**选档**：`render_pipeline` 选 `BSAI Tela 3-step Dual-Pass (Tela engine)`（日志里写作 `BSAI Tela 三步双采`）。这一档的采样**不经过 ComfyUI** —— 在 tela 子进程里完成，工厂仍然负责分镜、参考图、磁盘缓存与拼接。
Pick `BSAI Tela 3-step Dual-Pass (Tela engine)`. Sampling runs inside the tela subprocess rather than ComfyUI; the factory still owns storyboard, reference images, disk cache and stitching.

**引擎来源**：内嵌在 `pro_v44\tela_runtime`（v0.5.18-cu134），**不依赖 Mie-Tela 插件**，删掉外部插件不影响出片。
The engine ships inside `pro_v44\tela_runtime` (v0.5.18-cu134) and does **not** depend on the Mie-Tela plugin.

**三步结构**：

| 步 | 做什么 | 关键参数 |
|---|---|---|
| 1 采 | Tela Ref2VA int4 + nvfp4 TE，草稿出片 | lcm/Pika 6 步，shift 12/3，草稿分辨率见日志（如 544×960） |
| 转场 | latent 3D 卷积放大 x2.000 | `minimax_h3_latent_upscaler_3d_conv_v1_bf16`，fp16，T 轴 overlap=5 |
| 2 采 | Tela refine 原生直出成片分辨率 | euler 3 步，denoise 0.20 + TaoMate 0.75 |

**口型**：一采用 `--audio forced` 强制喂 `lip_voice`，不再让引擎自造对白音轨（v2.161）。日志核对：`[H3 Tela] 1采强制音频 = lip_voice (8.00s @ forced, 覆盖 192 帧 ≈ 8.00s)`。
Pass 1 is forced to use `lip_voice` via `--audio forced`; the engine no longer invents its own dialogue track (v2.161).

**边界 / Boundaries**：Tela 没有 keyframe/mask 接口，该档**不参与**一镜到底的 motion context 链路；时间分块在本档同样被全局屏蔽（`TEMPORAL_CHUNK_DISABLED`）。竖版只按标量倍率放大，不会被扳成横版。
Tela exposes no keyframe/mask interface, so the motion-context chain is not used in this tier; temporal chunking stays globally disabled. Portrait frames are only scaled, never reoriented.

**回滚**：`BSAI_TELA_FORCE_LIP_AUDIO=0` 让一采回到 `--audio generate`（口型会重新对不上，只用于对照排查）。

### 一、先选模式：分镜剪辑 vs 一镜到底 / Pick the mode first

| 模式 | 何时用 | one_shot_mode | 段间拼接 |
|---|---|---|---|
| **分镜剪辑（默认）** | 多镜头 MV、广告、有明确切镜 | `off (storyboard)` | xfade 转场 |
| **一镜到底** | 30s+ 连续跟拍、长镜头 | `on (one-shot)` | 无缝 concat（零转场） |

**一镜到底时再选采样档 one_shot_sampling：**

| 采样档 | 接缝漂移 | 什么时候选 |
|---|---|---|
| **01 Single (seamless)** | 零漂移 | 快速出片；选中回填 20 步，手改步数即按新步数单采 |
| **02 Dual-pass HD (seam risk)** | 有漂移 | 纯手动档：1采/2采步数、denoise、采样器全按面板，不覆盖不夹取 |
| **03 Dual-pass seamless (6+2)** | 已修复 | 一采 6 步跑满 σ=0 → 3D 放大 x2.0 → 二采 2 步 denoise 0.45（默认推荐） |
| **04 Dual-pass seamless 2K (8+4)** | 已修复 | 一采 8 步 + 二采 4 步 denoise 0.45，一镜到底直出 2K 成片 |

> **v2.236 起四档共用同一套真无缝接缝层**：段头锚点的真锁区**覆盖整个 trim**（不再被裁切刀整块切掉），解冻带落在成片开头；二采段头锁由一采直传（旧版因 mask 语义变更而静默失效，二采 0.45 会重画段头）；`context_length` 填 0 也会被强制提升到 22 帧。另外两个解析器现在认得 `00:00–00:12 S1 会所门口` 这种"时间码在前、无 @图 标签"的标题，段间「同场景延续 / 空间过渡」判定不会再整部片失效。
>
> **v2.236b 解冻带加宽**：解冻带 4 行 → **12 行（≈40.6 帧 / 1.67s）**，曲线由 `t²` 改为 **smoothstep `3t²−2t³`**（两端导数为 0）。原因：4 行 0.57s 的解冻带配二采 2 步，会在成片第 13–40 帧塌成色块与拖影（实测第 13 帧 lapvar 34.9，正常 400–600）。加宽后单行 mask 增量 ≈0.12，是 2 步能吸收的量级。环境变量 `BSAI_H3_ONESHOT_THAW_ROWS` 可调（1–16，默认 12）。
>
> **v2.237 两处结构性根治**：① 段头锁内容**对齐 trim** —— 上段尾只提供 `锁行数−trim行` 行，其余解冻带行重复上段**末行**，成片首帧因此落在上段真末帧上（旧映射让 clip2 首帧接上 clip1 第 254 帧、倒退 39 帧 = 跳变）；② 原先的 `[正面朝向锁定]`（强制"镜头始终在主体正前方"）改成 **`[机位方位锁定]`** —— 机位方位交回脚本（右后方跟随就右后方跟随），只保留"演唱时口型朝镜头"，避免模型在段内绕圈造成"一段里好几个机位"的切镜观感；③ 「空间过渡」只在本文正文开篇真写了入场动作时才注入，否则改判"同场景延续"。
> From v2.236 all four tiers share one true-seam layer: the head anchor's hard-lock now covers the whole trim (it used to be cropped away entirely), the thaw band sits inside the final cut, pass-2 head lock is passed down from pass 1, and `context_length=0` is forced up to 22 frames.
> From v2.236b the thaw band is widened from 4 rows to **12 rows (≈40.6 frames / 1.67s)** and its ramp changed from `t²` to **smoothstep**. A 0.57s band under a 2-step second pass collapsed into blocking/ghosting around frames 13–40 (frame 13 measured lapvar 34.9 vs a normal 400–600). Tunable via `BSAI_H3_ONESHOT_THAW_ROWS` (1–16, default 12).
> From v2.237 the head-lock content is **trim-aligned** (the previous clip only supplies `lock_rows − trim_rows` rows and the rest repeat its true last row, so the cut's first frame lands on the previous clip's actual last frame), and the old forced `[front-facing lock]` becomes **`[camera-side lock]`** — the camera side follows the script (right-rear follow stays right-rear), only the mouth direction is kept for lip-sync.
>
> **v2.239 交接全部搬回 trim 区（机制级修正）**：`n_head` 恒等于 trim 行数，按 **强锁 → 交权 → 全自由** 三段分配（084 期 trim 56 帧 = 17 行 = `3 + 12 + 2`）。强锁段与上一段尾**真帧一一对应**（删除 v2.237 的"末行重复 12 行"，那正是成片里的死帧），交权段走 smoothstep 把控制权交回模型，最后 2 行（≈6.8 帧）已是全自由 —— 所以**成片首帧 mask=1.0，是完全生成的干净画面**，而不是被 2 步二采硬撑出来的冻结贴图。二采（非分块 + 分块首块）按同一条曲线重建 mask，`pad_rows` 归零。对照实验：`BSAI_H3_ONESHOT_SEAM_MODE=legacy` 临时回到 v2.236 旧结构。依据与全球调研见 `docs/一镜到底机制-全球最佳实践调研与v2.239落地-20261223.md`。
> From v2.239 the whole head handoff lives inside the **discarded trim** again: `n_head` equals the trim row count and is split into **hard-lock → hand-off → fully-free** (trim 56 frames = 17 rows = `3 + 12 + 2`). Hard-lock rows map 1:1 onto the previous clip's real tail frames (the v2.237 "repeat the last row" trick is gone — that was the dead frame you saw), the hand-off band is a smoothstep ramp, and the last rows are fully free, so **the first frame of the final cut is mask=1.0, fully generated** instead of a frozen texture held up by a 2-step second pass. Pass 2 (whole-frame and chunked-first-block) rebuilds the same curve; `BSAI_H3_ONESHOT_SEAM_MODE=legacy` restores the old geometry for A/B only.

### 二、最佳画质配置 / Best-Quality Settings

> 目标：细节最锐、色彩最准、动作最稳，单段耗时较长但一次出片不返工。

| 项 | 推荐值 | 原因 |
|---|---|---|
| **render_pipeline** | `Sol-H3 Self-Lift Dual-Pass (default)` | 默认双采 refine，SelfLift TST 校闪屏/身份漂移 |
| **speed_preset** | `Fine`（8+6，denoise 0.5） | 步数最多，细节最足 |
| **one_shot_mode** | off（或 on + Dual-pass seamless 2K） | 一镜到底时选 2K 档 |
| **refine_mem_mode** | `global (full-context, low VRAM)` | 全序列注意力无 tile 接缝 |
| **selflift_tst_enable** | **on**（tau 0.2） | 少步补偿，防闪/防漂移 |
| **dual_track_shift** | on（shift_video=12, shift_audio=3） | 官方双轨迹，A/V 同步最好 |
| **face_lock_mode** | `auto (face-lock)` | 锁五官一致 |
| **block_cache / cache_dit** | **off** | 追求画质时关闭缓存 |
| **LoRA** | 不挂加速 LoRA（用原生 20~24 步）；或 `MysticXXX_MMH3-V4`(0.3~0.5) 去油光 | 加速 LoRA 会损失细节 |
| **分辨率** | 1920×1088（默认双采）或 2K 档 | |

**画质天花板**：`4K Direct Secret Sauce`（4K直出）或 `4K Regenerate OpenH3Regenerate2K`（768P→2560 重生成），适合最终交付的电影感成片。

### 三、最佳速度配置 / Best-Speed Settings

> 目标：单段最快出片，用于分镜预览、草稿、迭代。最终交付前再切画质档。

| 项 | 推荐值 | 单段耗时 | 原因 |
|---|---|---|---|
| **render_pipeline** | `PDMD 2-step Turbo Draft` | ~3 min | 2 NFE 极速单采，**仅草稿** |
| 或 | `TaoMate HD 3-Step Progressive` (2+1) | ~5 min | 3 NFE 直出 1080p，速度/质量平衡最佳 |
| 或 | `PIKA H3 Flex 6+2` | ~8 min | 6步直出 1080p，Ref2VA 锁脸 |
| 或 | `PDMD 4-step SelfLift Dual-Pass` (4+2) | ~10 min | 6 NFE，少步高质量 |
| **speed_preset** | `Turbo`（4+3） | ~20 min | 不换管道时的快速档 |
| **one_shot_sampling** | `Single-pass seamless` | — | 跳过二采，链 latent 不被重绘 |
| **selflift_tst_enable** | on（tau 0.2） | +1~2% | 少步必开，否则闪屏/漂移 |
| **分辨率** | 960×544 latent（VAE 原生解码 1920×1088） | — | PIKA/TaoMate 都走这条 |

**速度 LoRA 必挂**（按管道选）：
- `minimax_h3_pdmd_2step_lora_avg_rank_38_bf16`（2步草稿）
- `minimax_h3_pdmd_4step_lora_avg_rank_57_bf16`（4步双采）
- `TaoMate-HD-preview-comfy.safetensors`（3步渐进，strength 1.0）
- `pika_h3_flex_ref2va_v1_bf16`（6步，strength 1.0，**禁叠第二个加速 LoRA**）

### 四、渲染管道速查（33 档 + 新增 3 档）/ All Pipelines at a Glance

| # | 管道 | NFE | 推荐 LoRA / 基模 | 定位 |
|---|---|---|---|---|
| 1 | Sol-H3 Self-Lift Dual-Pass（默认） | 自定义 | 无强制；SelfLift TST on | **画质默认** |
| 2 | MV Dual-Pass（电影工厂原版） | 自定义 | 无 | 老工作流 |
| 3 | Live Dub HD | 12+4 | ref2va_int8_convrot | 配音 |
| 4 | FastH3-Trim | 8+4 | nvfp4 剪枝 | 省显存 |
| 5 | FastH3 4-step VSA | 4+2 | 4步蒸馏+VSA | 快速预览 |
| 6 | Turbo-v4 | 6+4 | turbo_v4_step600(0.5~0.8)+MysticXXX_V4(0.3~0.5) | 日常加速 |
| 7 | DMAD 4-step | 4+2 | DMAD 4步 LoRA（强制 lcm） | 动作 |
| 8 | Action Combo | 8+4 | action/DMAD via H3LoraStack | 动作片 |
| 9 | **4K Direct Secret Sauce** | 6+3 | turbo_v4+MysticXXX_V4+DLSS5 | **4K画质** |
| 10 | FastH3 Omni 8-step Single-Pass | 8单采 | fasth3_omniref_8step_pruned_int8 + VSA keep=10 | 极速单采 |
| 11 | Dual-Pass 2K (HyperVAE) | 8+4 | VAE: hyper*2x*.safetensors | 2K快速 |
| 12 | QAD-v2 8-step | 8单采 | QAD-v2 NVFP4 全套（118→30GB） | 量化省显存 |
| 13 | Live Commerce 01 Text Dubbing | 12+4 | 无 | 纯文本配音 |
| 14 | Live Commerce 02 ref_audio | 12+4 | 无 | 音色参考 |
| 15 | Live Commerce 03 lip_voice | 12+4 | 无 | TTS对口型 |
| 16 | Live Commerce（全自动） | 12+4 | 无（一键档） | 直播带货 |
| 17 | FastH3 Omni x SelfLift Upscale | 8 | Omni 8步 + SelfLift 渐进 | 蒸馏+放大 |
| 18 | H25 Hybrid 8-step Multi-Ref | 8单采 | fl2v_turbo_8step(1.0)；FL2VA+Ref2VA b25-49 | 多参考图 |
| 19 | **4K Regenerate OpenH3Regenerate2K** | 3 | OpenH3 Refiner(0.7)+fl2v turbo(1.0)+lms sharp(1.0) | **4K画质**（不含EU/UK/KR/US） |
| 20 | PRISM 10-step Motion | 10单采 | Singularity v2 x 10Eros-Max 合并模型 | 运动表现 |
| 21 | Transparent Video Single-Pass | 10单采 | 纯色背景 + BSAI_H3_TransparentKey | 抠像/透明 |
| 22 | 4-in-1 Ultimate Speedup | 6+2 | DMAD 4步+SegAttention 2.2.0+半分辨率参考 | 极限加速 |
| 23 | SolarRenderer Structure Control | 4+4 | 控制LoRA+4步LoRA(0.8)；FastH3-Omni/Singularity V2 | 结构控制 |
| 24 | Director Turbo Dual-Pass | 8+4 | Director 控制视频代替 ref2va | 导演分镜 |
| 25 | Dual-Pass 2K (official condition upscale) | 8+4 | 官方 MiniMaxH3LatentUpscaleCombined | 官方2K |
| 26 | **PDMD 4-step SelfLift Dual-Pass** | 4+2 | pdmd_4step_lora_avg_rank_57_bf16 | **少步高质量** |
| 27 | **PDMD 2-step Turbo Draft** | 2单采 | pdmd_2step_lora_avg_rank_38_bf16 | **极速草稿** |
| 28 | PTD 4-step Ref2VA | 4单采 | per-hop Ref2VA 加速 LoRA | 参考图加速 |
| 29 | **PIKA H3 Flex 6+2** | 6单采 | pika_h3_flex_ref2va_v1(1.0，禁叠加速LoRA) | **直出1080p** |
| 30 | **TaoMate HD 3-Step Progressive** | 2+1 | TaoMate-HD-preview-comfy(1.0，禁叠加速LoRA) | **1080p性价比王** |
| 31 | **TaoMate HD 8+4 Progressive** | 8+4 | TaoMate-HD-preview-comfy(1.0，禁叠加速LoRA) | **1080p画质版** |
| 32 | Singularity V2 + Pika H3 8步 高动态 | 8+3 | Singularity v2 基模 + pika_h3_flex_turbo_8step_hd | 高动态长视频 |
| 33 | **视频替换 (V2V 人物替换)** | 8单采 | 源视频@视频N + 人物参考图@图N；建议 角色替换 LoRA(0.6~0.8) | **人物替换** |
| 34 | **时序4x放大（消拖影）** | 面板 + 内置时序重绘 | 节点包 `Minimax-H3-Temporal-Latent-Upscaler` + 时序权重 + `TaoMate-RefVSR-upsampler` | **高速运动消拖影** |
| 35 | **TaoMate-RefVSR-FIX（档61 局部修复）** | 面板 + 段尾修复 | SAM3.1 multiplex + `TaoMate-RefVSR-1550-raw-PCA-r16`(1.0) | **产品局部细节** |
| 36 | **Arbor 分块 2K 精修（档62）** | 面板一采 + 3步×4块二采 | 同档61（SAM3 + TaoMate LoRA）；产品区短边 512px 高密度画布 σ0.6/0.42/0.24/0，只跟 `product` | **2K 真采样细节（45–60 分钟/段）** |

### 五、全局开关默认值（出片前核对）/ Global Switches

| 参数 | 最佳画质 | 最佳速度 |
|---|---|---|
| `dual_track_shift` | on（12/3） | on（12/3） |
| `selflift_tst_enable` / tau | on / 0.2 | on / 0.2 |
| `temporal_chunk_tokens` | 0（关） | 0（关） |
| `refine_mem_mode` | global（无接缝） | spatial（4块，快） |
| `face_lock_mode` | auto | auto |
| `block_cache` / `cache_dit` | off（画质） | on（速度） |
| `semantic_bridge_enable` | 按需（增强指令遵循） | off |

**这批修复引入的回滚开关 / Rollback switches (v2.159–v2.162)**：

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `BSAI_H3_LIP_SYNC_VIDEO` | `1` | `0` = 回滚 v2.162（只切音频不改段长，会出现段尾补零静音） |
| `BSAI_H3_SUBTITLE_SYNC` | 未设（听按钮） | 设 `1`/`0` 强制开/关口播字幕轴，覆盖快捷条 `SUB ON/OFF` 按钮；不设就只看按钮 |
| `BSAI_H3_SUBTITLE_ASR` | `1` | 设 `0` 关掉自动提词（覆盖快捷条 `SUB AUTO` 按钮）；没文案时不再跑 demucs/whisper |
| `BSAI_H3_SUBTITLE_ASR_REDO` | 未设 | 设 `1` = 忽略已有 SRT 草稿，重新提词一遍（想改稿用记事本改 srt 更快） |
| `BSAI_H3_SUBTITLE_ASR_DIR` | `<ComfyUI>/output/bsai_subtitles` | SRT 草稿目录；想把草稿放别处就设它 |
| `BSAI_H3_SUBTITLE_MIN_CUE` | `0.45` | 单条字幕最短显示秒数 |
| `BSAI_H3_SUBTITLE_SNAP` | `1` | `0` = 关掉句界吸附停顿（回到 v2.163 纯比例口径） |
| `BSAI_H3_SUBTITLE_SNAP_TOL` | `1.5` | 句界离停顿多少秒以内才允许吸附（调小更保守） |
| `BSAI_TELA_FORCE_LIP_AUDIO` | `1` | `0` = 回滚 v2.161（Tela 一采回到 `generate`，口型重新对不上） |
| `BSAI_H3_HEAD_LOCK_SRC` | `2x` | `off` = 回滚 v2.160（二采段头用回 1x 放大块，预设 1 的 clip2+ 段首会再劣化） |
| `TEMPORAL_CHUNK_DISABLED`（`bsai_feature_guard.py`） | `True` | 时间分块总闸，改 `False` 并同步 `BSAI_TEMPORAL_CHUNK_OFF=false` 后重启才恢复 |

### 六、按场景一键选 / Pick by Scenario

| 场景 | render_pipeline | one_shot | LoRA |
|---|---|---|---|
| 电影感最终交付 | 4K Direct Secret Sauce / OpenH3Regenerate2K | off | turbo_v4+MysticXXX_V4 |
| 日常一镜到底 MV | Sol-H3 Self-Lift Dual-Pass | on + Dual-pass seamless 2K | 无 |
| 一镜到底快速预览 | PDMD 4-step / PIKA H3 Flex | on + Single-pass seamless | 对应加速 LoRA |
| 直出 1080p 性价比 | TaoMate HD 3-Step (2+1) | on/off 均可 | TaoMate-HD-preview-comfy |
| 分镜草稿迭代 | PDMD 2-step Turbo Draft | off | pdmd_2step_lora |
| 直播带货成片 | Live Commerce (fully automatic) | off | 无（12+4 一键） |
| 结构控制短片 | SolarRenderer Structure Control | off | 控制LoRA+4步LoRA |
| 抠像/透明素材 | Transparent Video Single-Pass | off | 无 |
| **视频人物替换（换人）** | **视频替换 (V2V 人物替换)** | off | 角色替换 LoRA(0.6~0.8) 可选 |

### 七、视频人物替换（V2V Recast）/ Video Character Replacement (v14.335)

**用途**：把一段视频里的**人**换掉 —— 机位、运镜、剪辑点、走位、口型、原声全部保留，只替换人物身份；支持单人、多人，可跨多个 clip 连续替换。

**四步用法 / Use it in four steps**：
1. `BSAI_AssetLibraryInput` 上传**被替换的源视频**到资产库视频位，记作 `@视频N`（`@vidN` 同义）；
2. 同一资产库上传**替换成的人物参考图**到图片位，记作 `@图1` / `@图2`…（一人一张，多人多张）；
3. 渲染管道下拉选 **「视频替换 (V2V 人物替换)」**（英文规范值 `Video Recast (H3 V2V character swap)`）；快捷条上点 **「Video Recast」** 按钮同样一键到位；
4. 分镜卡片写替换指令：`@图1 替换 @视频1 里的主持人，其余人不变`；要跨段继续换就下一张卡片接着写 `@图2 替换 @视频1 里的女嘉宾`。

**45s 源视频的例子 / 45-second example**：分镜里写一次 `@视频N` 即可。后端探测源视频 45s → `ceil(45/15)=3` 段，每段 ≈15s（帧数对齐 H3 的 17k+5 网格）；分镜只有 1 张就自动补成 3 张（自动补的卡片 `id` 带 `_recast_k` 后缀），逐段替换后按顺序拼接成片。分镜多于所需时，多出来的段没有源画面可换，会被跳过并打印说明。

**后端强制参数（手改 widget 无效，除 denoise）**：一采 8 步 `euler`+`simple`、shift 12/3、denoise 0.72（v14.337 起）、二采关闭、段间 motion context 全关、源原声锁定（音频 `noise_mask=0`）。`denoise` 是唯一开放的旋钮：调高（→0.9）= 更听参考图、换得更彻底，但动作/构图更易偏离原片；调低（→0.35）= 更贴原片、换得不够彻底。

**场景锁定（v14.337 / region-locked redraw）**：视频 `noise_mask` 不再是全 1。后端逐帧调本机 NPU 服务（`POST /detect_pose` + `POST /segment_foreground`，YOLO 人体框 + GrabCut + RMBG-1.4），把「人物区域」做成掩码：**人区 = 1（允许重绘），其余 = 0（直接锁定源像素）**，再按 H3 的 17 帧步长采样到 latent 网格。于是背景、街景、道具、光源是源片本身的像素，模型没有机会把夜景换成室内；人物区连同衣服一起放开重绘，配合提示词纪律块（"原视频服装与配饰一律不得保留"）拿到参考图那套服装。日志会打印 `人物掩码已生成：N/M 帧分割成功，人区占画面 xx%` 与每段 `重绘区=人物掩码 xx%`。掩码失败（NPU 服务掉线）时退回全画幅重绘并告警 —— 此时场景会漂，先查 `GET /health`。

> 环境变量微调：`BSAI_H3_RECAST_SUBJECT_MASK=0` 关掉掩码；`BSAI_H3_RECAST_MASK_DILATE`（默认 13 像素，人区外扩）、`BSAI_H3_RECAST_MASK_FEATHER`（默认 10，边缘羽化）、`BSAI_H3_RECAST_MASK_SAMPLES`（默认 24，每段取多少个代表帧去做分割；15s 一段时约 0.6s 一个点）、`BSAI_H3_RECAST_MASK_PORT`（默认取 ComfyUI 端口）。掩码生成约耗时 2 分钟/段（24 帧 × 2 次 NPU 请求 + GrabCut），这段耗时出现在正式采样之前。


**注意 / Notes**：
- 源视频按**当前画布分辨率**等比放大 + 居中裁切后再编码，源片比例与画布不一致时会被裁边；
- 源视频没有音轨（或没接 `audio_vae`）时，音频行改由模型重新生成，日志会告警 —— 此时口型不再跟随源片；
- 替换档会忽略 `lip_audio` 对口型输入（v14.336 起在分镜重排之前就剔除），日志提示一次 —— 本档口型由源原声逐帧锁定，另接 `lip_audio` 只会把单段拉成 200s 级长段并爆显存；
- v14.336 起：分镜提示词里**没有 `@视频N`**（或资产库 Videos 位没有源视频）时，本档**直接报错中止**，不再静默退回普通渲染；
- 依赖 ffmpeg（整合包自带 / `imageio-ffmpeg` 提供），时长探测走 ffprobe 优先、`ffmpeg -i` 兜底。

> **完整 LoRA 文件名与强度**见 [`RENDER_PIPELINES_REFERENCE.md`](./RENDER_PIPELINES_REFERENCE.md)。
> Full LoRA filenames & strengths: see [RENDER_PIPELINES_REFERENCE.md](./RENDER_PIPELINES_REFERENCE.md).

### 八、时序4x 档权重放哪 + 开工前自动找回（v2.254）/ Temporal-4x weights & auto-discovery

**两个权重文件（合计约 2 GB，按硬约束只放 G/D 等非系统盘）/ Two files, ~2 GB, keep them off the system drive**：

- `minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors`（659 MB，时序 4x + De-Smear，本档默认权重）
- `TaoMate-RefVSR-upsampler.safetensors`（1.3 GB，空间放大器，默认值 `h3_temporal_models/TaoMate-RefVSR-upsampler.safetensors`）

**两种放法都认 / Either layout works**：

1. `ComfyUI/models/latent_upscale_models/h3_temporal_models/` —— 整合包里最常见（跟别的空间放大器放同一层）；
2. `ComfyUI/models/h3_temporal_models/` —— 节点包 `Minimax-H3-Temporal-Latent-Upscaler` 默认注册的那个路径。

**v2.254 起开工前自动找 / v2.254 auto-discovers the folder**：按「已注册路径 → `latent_upscale_models/h3_temporal_models` → `models/h3_temporal_models` → 其它任一已注册模型根下的同名子目录」顺序扫，命中就追加注册并打印一行
`[BSAI H3 Temporal4x] 模型目录自愈: h3_temporal_models 追加注册 1 个位置 (latent_upscale_models/h3_temporal_models)`。
**只追加注册，不复制权重、不建联接、不碰启动器**；`folder_paths.get_full_path` 走 stat 不认缓存，注册完当次运行即生效，不用重启。两处都没有时才报错，报错里直接点明上面两个合法位置。

**常见误判 / Pitfall**：看到 `时序权重解析失败 ... FileNotFoundError` **不等于权重没下载** —— 先确认它是不是躲在 `latent_upscale_models/` 里。v2.254 之前只认 `models/h3_temporal_models`，必须手工挪位或建目录联接；升级到 v2.254 后这一步不再需要。

**节点包也必须真装上（2026-12-30 真机事故记录）/ The node pack must really be installed**：本档派发前会先装载 `custom_nodes/Minimax-H3-Temporal-Latent-Upscaler`，装不上直接报 `渲染管道「BSAI 时序4x放大」缺少时序放大节点包/权重 …`（本档不做静默降级）。两个现场坑：① 目录被改名成 `...-Upscaler.disabled`（ComfyUI-Manager 的禁用约定）等于没装；② 目录是指向**已删除路径的死联接**时看着"存在"、`__init__.py` 却读不到，一样等于没装。确认方法：`custom_nodes/Minimax-H3-Temporal-Latent-Upscaler/__init__.py` 可读且含 `class MiniMaxH3TemporalUpscaler`；装好后**必须重启后端**（失败原因在进程内缓存，不重启不会自愈）。权重侧只要在 `latent_upscale_models/h3_temporal_models/` 放好即可，目录自愈会接管。
The tier loads `custom_nodes/Minimax-H3-Temporal-Latent-Upscaler` before dispatch and fails loudly when it cannot. Two traps seen on real machines: a directory renamed to `...-Upscaler.disabled`, and a **dead junction** pointing at a deleted path (looks present, no `__init__.py` readable). Verify `__init__.py` exists and defines `class MiniMaxH3TemporalUpscaler`, then **restart the backend** — the failure reason is cached per process.

### 九、局部修复档（v2.270 → v2.316）/ TaoMate-RefVSR-FIX local detail fix (v2.270 → v2.316)

> **v2.310 → v2.316 的演进**（高密度画布再采样、产品 ROI 分块精修与掩膜贴回、掩膜丢帧整幅回落、段首产品卡、档62 空间分块 2K 二采）见上方 **[最新升级与使用说明](#latest-upgrade)**。下面保留 v2.270–v2.281 的原始设计与事故记录。
> The v2.310 → v2.316 evolution (HD canvas resampling, tiled ROI polish with mask paste-back, empty-mask fallback, product cards, and the new 档62 tiled-2K refine) is documented in **[What's New](#latest-upgrade)** above. What follows is the original v2.270–v2.281 design and incident record.

**这一档做什么 / What it does**：渲染管道新增 `BSAI-TaoMate-RefVSR-FIX (SAM3 track + low-noise region redraw)`（B站 BV1kNS3zGEjq《H3口播带货强力帮手-局部细节修复》）。它**不改生成配方**——一采/二采/步数/采样器/画布完全按你的手动面板跑；唯一增量是**每段采样完成后，在段内就地做一次局部细节修复**：把该段 latent 解码一次 → ComfyUI 原生 SAM3.1 multiplex 按文本提示（默认 `product`）跟踪主体 → 掩膜映射到 latent 网格 → 只把主体所在的潜空间窗口按 `σ 0.5 / 0.34 / 0.16 / 0.0`（3 步，euler，CFG 1.0 单前向；v2.295 在教程起终点之间补结点）低噪重绘，采样时临时挂 `TaoMate-RefVSR-1550-raw-PCA-r16` LoRA（强度 1.0）→ 窗口原位贴回。
The new `render_pipeline` tier `BSAI-TaoMate-RefVSR-FIX (SAM3 track + low-noise region redraw)` (Bilibili BV1kNS3zGEjq) does **not** replace any generation recipe: first pass / second pass / steps / sampler / canvas all follow your manual panel. The only addition is a per-segment, in-place local detail fix right after a segment finishes sampling: decode the segment latent once → track the subject with ComfyUI's native SAM3.1 multiplex using a text prompt (default `product`) → map the mask onto the latent grid → low-noise redraw **only the subject's latent window** at `σ 0.5 / 0.324324369430542 / 0.0` (2 steps, euler, CFG 1.0 single forward) with `TaoMate-RefVSR-1550-raw-PCA-r16` mounted at 1.0 → paste the window back.

**为什么掩膜外一个数都不动 / Why nothing outside the mask changes**：掩膜在 **latent 空间手工混合**（`blend = 原 latent*(1-m) + 重绘*m`），`m=0` 处逐位取自原 latent，构图、背景、段间接缝与不修时**逐位相同**；时间维不裁（只裁空间窗口），音频成员直接取本段原始 latent，AV 对齐与一采原声都不变；一镜到底的段头锁行强制 m=0，接缝锚点不会被重画。另带**细节强度闸**：重绘区细节 std 落到原值 `<0.35x` 或 `>2.5x`（被洗平 / 炸成色块）就整段跳过，宁可不出效果也不糊片。
The mask is blended **in latent space by hand** (`blend = base*(1-m) + redraw*m`), so every `m=0` value is taken bit-exactly from the original latent: composition, background and inter-segment seams stay **bit-identical**; only the spatial window is cropped (never the temporal axis), the audio member is taken straight from the segment's original latent, and the one-shot head-lock rows are forced to m=0 so seam anchors are never repainted. A detail-strength gate also skips the segment whenever the redrawn region's std falls below `0.35x` or above `2.5x` the original — no effect beats a smeared clip.

**v2.271 修的是什么 / What v2.271 fixes**：首版把掩膜交给 `denoise_mask`，在 H3 的 AV `NestedTensor` 上这个语义**没生效**（掩膜等于全 1），真机 084 双加速 clip1（243 帧 960×544）出片**整帧彩色块、人物只剩剪影**——即"局部精修反而全片马赛克"。v2.271 起掩膜只用于 latent 混合，不再进 sampler；并加了细节强度闸与按类汇总的缓存剥离日志。
The first version handed the mask to `denoise_mask`, which **does not work** on H3's AV `NestedTensor` (mask behaved as all-ones): a real 084 dual-accel clip1 run (243 frames, 960×544) came out as full-frame colour blocks with the subject reduced to a silhouette. Since v2.271 the mask is only used for latent blending, plus a detail-strength gate and per-class cache-strip logging.

**双加速可以照开 / Safe with step-skip accelerators**：重绘那 2 步会先把「按步预测 / 跳步复用」类补丁摘掉（LiteCa 特征缓存、ForecastCache、EasyCache/TeaCache、CacheDiT、blockcache）——这类补丁复用主采样那几步的预测，拿它去修局部只会糊成块；`wrappers`（`outer_sample` / `predict_noise` / `diffusion_model`）、`transformer_options` 持有者、`patches_replace` 里的 dit 块补丁三处都会摘，且只改 clone，主采样链路一条不受影响。日志里会显示 `已剥离跳步缓存 N 处`。
The 2 redraw steps first strip step-skip accelerators (LiteCa / ForecastCache / EasyCache / TeaCache / CacheDiT / blockcache): they reuse the main pass's per-step predictions, which would smear a local fix into blocks. All three attachment points are removed — `wrappers` (`outer_sample` / `predict_noise` / `diffusion_model`), the `transformer_options` holder and the dit entries in `patches_replace` — on a clone only, so the main sampling path is untouched. The log reports `已剥离跳步缓存 N 处`.

**换机只需两个权重（不复制、不建联接、不用第三方插件）/ Two weights, nothing else**：

- `models/checkpoints/sam3.1_multiplex_fp16.safetensors`（1.63 GB，SAM3.1 multiplex，文本提示跟踪）
- `models/loras/`（子目录不限，`H3/` 最常见）`TaoMate-RefVSR-1550-raw-PCA-r16.safetensors`（148 MB，RefVSR 细节还原 LoRA，rank16）

两处都按 **basename 链式解析**（先同名精确匹配，再按 `sam3.1_multiplex_*` / `TaoMate-RefVSR-1550-*` 前缀回退），所以目录层级/中文子目录/盘符变了都能命中；权重缺任何一个，**开工前直接报错**并在报错里点明该放哪，不做静默降级（不会悄悄退化成"跑一遍什么都没修"）。
Both are resolved by **basename chains** (exact name first, then prefix fallback), so a different folder layout, a Chinese sub-directory or another drive still works. If either weight is missing the tier fails **before the run starts** with the exact expected location — never a silent no-op degradation.

**脚本里指定"只精修哪张参考图" / Picking which reference gets fixed (v2.272 / v2.273)**：在分镜正文里给要精修的那张加括号标记即可 ——
`@图1左手拿起@图2（精修）展示，然后放下，右手举起@图3（精修）展示`
这样主采样照旧吃本段全部 `@图N`，**只有 `@图2`、`@图3` 会另编一份条件专供局部修复**。标记写法：`（精修）`/`(精修)`/`【精修】`/`〔精修〕`/`<精修>`/`（局部精修）`/`（fix）`/`（修复）`/`（精调）` 都认；标记本身不是画面内容，一定会从送进文本编码器的提示词里摘掉（图号标签保留）。**v2.273 起图号也认分镜看板的规范形式 `<Picture N>`**（`<Picture 2>（精修）` 与 `@图2（精修）` 等价；看板保存时会把 `@图N` 规范成这种写法）。不写标记 = 整段全部参考图参与修复（与 v2.271 一致）。关掉整套选择可用 `BSAI_REFVSR_FIX_REF_TAGS=0`。
代价：带标记的段会多一次 TE encode（TE 全量约 14.9GB，多花一次编码时间）；不带标记的段零额外开销。
Tag the reference you want fixed — `@图1左手拿起@图2（精修）展示，然后放下，右手举起@图3（精修）展示` — and the main pass still consumes every `@图N` of that clip while **only the tagged pictures get their own conditioning for the local fix**. Accepted markers: `（精修）`/`(精修)`/`【精修】`/`〔精修〕`/`<精修>`/`（局部精修）`/`（fix）`/`（修复）`/`（精调）`. The marker is a directive, never scene content, so it is always stripped before tokenization (`@图N` stays). No marker = the whole clip's references take part (same as v2.271). Disable the whole feature with `BSAI_REFVSR_FIX_REF_TAGS=0`. Cost: a tagged segment pays one extra TE encode (~14.9GB TE); untagged segments pay nothing extra.

**v2.280 / v2.281 修的是什么（第二次真机事故）/ What v2.280 & v2.281 fix**：085 期 17.8s 段（107 latent）出片整帧 16px 块状马赛克，根因**不在本档**——`二采 tokens=873,120` 撞上 `mem=global` 直接 `Refine OOM`，掉 `v1.92` 兜底后二采退回一采 `34×60` 重跑，decode 544×960 再 `bicubic` 拉到 1920×1088；同一轮本档因旧「整段 token 闸」一次都没修。现在 ①「修不修」按**连通域窗口**判（`max_windows` 默认 6），整段超预算只打日志；② 放大过的段 OOM 兜底先试分块重绘以保住 68×120；③ `BSAI_H3_REFINE_GLOBAL_MAX_TOKENS`（默认 700000）给 global 二采加安全线，超线自动改分块，不再掉进"一采尺寸 + bicubic 拉糊"。
The 085 run's blocky mosaic came from the **refine pass**, not this tier: 873,120 tokens with `mem=global` hit `Refine OOM`, the `v1.92` fallback re-ran the second pass at the first pass's `34×60` geometry, decoded 544×960 and `bicubic`-stretched it to 1920×1088 — while this tier had been skipped outright by the old whole-clip token gate. Now: windows are derived per connected component (`max_windows`, default 6) so an over-budget clip is still fixed; an OOM fallback on an already-upscaled clip first tries tiled redraw to keep 68×120; and `BSAI_H3_REFINE_GLOBAL_MAX_TOKENS` (default 700000) caps global refine so it switches to tiling instead of degrading to a stretched first pass.

**调参（可选，写进 `plugin_env_defaults.json` 即长期生效）/ Optional knobs (`plugin_env_defaults.json`)**：`BSAI_REFVSR_FIX_TARGET`（跟踪目标，默认 `product`；也可写 `face` / `logo` / `口红`）、`BSAI_REFVSR_FIX_THRESHOLD`（0.5）、`BSAI_REFVSR_FIX_MAX_OBJECTS`（4）、`BSAI_REFVSR_FIX_DETECT_INTERVAL`（1）、`BSAI_REFVSR_FIX_TRACK_SIDE`（跟踪分辨率长边，720）、`BSAI_REFVSR_FIX_DILATE` / `_FEATHER`（掩膜外扩/羽化，24 / 12 px）、`BSAI_REFVSR_FIX_LORA_STRENGTH`（1.0）、`BSAI_REFVSR_FIX_LORA_REFINE`（**0.7** = 同一颗 RefVSR 细节 LoRA 也叠到整帧二采，给掩膜外的皮肤/发丝/边缘补微纹理；0 = 关；v2.288）、`BSAI_REFVSR_FIX_SIGMAS`（`0.5,0.34,0.16,0.0`）、`BSAI_REFVSR_FIX_MAX_SEGMENTS`（0 = 全片；设 1 可先只修第一段看画质）。

**适用面 / When to use it**：口播带货/美妆/数码这类"画面主体是产品，产品细节被 0.5MP 一采糊掉"的片子；人或产品几乎不动的静态构图收益最大。产品占画面 > 55%、或主体一直在换（多人快速切换）时本档会主动跳过该段并在日志写明原因——那种情况用二采档更划算。
Best for talking-head commerce / beauty / gadget clips where the product detail got blurred by a low-res first pass and the subject is fairly static. If the tracked subject covers >55% of the frame, or keeps changing between clips, the tier skips that segment and says why in the log — use a second-pass tier there instead.

---



**H3 Film Factory** 是 BSAI 出品的 MiniMax H3 一站式电影制作节点集。它把"剧本分镜 → 逐镜头生成 → 画质修复 → 字幕 → 拼接成片"的完整影视流程整合进 ComfyUI：

**H3 Film Factory** is BSAI's all-in-one film production toolkit for MiniMax H3 in ComfyUI. It covers the whole movie pipeline: **storyboard → per-shot generation → quality refinement → subtitles → final assembly**.

### 核心能力 / Core capabilities
- **多 Clip 分镜逐帧生成**：`BSAIH3FilmFactory` 一个节点管理整部片子的分镜（CLIP 卡片），每张卡片独立提示词/字幕/音效/资产引用，逐 clip 生成、可预览可暂停。/ Multi-Clip storyboard: each CLIP card has its own prompt / subtitle / audio / asset refs, rendered clip-by-clip with preview & pause.
- **单 Clip 重渲染**：只重出某一个镜头（改提示词/换资产后重出该段），其余镜头不动。/ Re-render a single Clip only.
- **参考图资产库**：`BSAI_AssetLibraryInput` 上传图片/视频/音频，提示词用 `@图N` / `@视频N` / `@音频N` 引用。/ Asset library with `@图N` / `@视频N` / `@音频N` notation.
- **Sol-H3 Self-Lift 双采（v1.31）**：主采样后 latent 直接放大（不经过 VAE）+ CONST 重加噪 + 二采完整去噪，一采+二采直出 1920×1088 高清视频；音频默认锁定不重绘。/ Sol-H3 Self-Lift dual-sampling (v1.31): latent upscale (no VAE) + CONST re-noise + full second pass, direct 1920×1088 output; audio locked by default.
- **per-Clip 实时预览**：每生成完一个 clip 立即解码预览（图像+音频），可暂停/继续/仅保留当前/合并输出。/ Live preview after each clip with pause / continue / stop / merge controls.
- **字幕系统**：`BSAI_SubtitleConfig` + `BSAI_SubtitleRenderer` 支持旁白/对白字幕渲染。/ Subtitle config + renderer (narration / dialogue).
- **上下文帧提取/加载**：从长视频提取上下文帧建立运动连贯链（RAM/磁盘两种方案）。/ Contextual frame extraction & loading for motion continuity (RAM & disk backends).
- **3D Latent Upscaler**：`BSAI_H3_3DLatentUpscale` 神经网络语义放大 latent，比插值保留更多细节。/ Neural 3D latent upscaling.
- **透明视频管道（v14.233）**：`render_pipeline` 第20档「透明视频 单采抠像」+ `BSAI_H3_TransparentKey` 抠像台 + `BSAI_H3_SaveTransparentVideo` 导出：纯色背景（绿幕/蓝幕/纯黑）生成 → 一键抠像（Matte 预设 + 边缘去溢色）→ 输出带真 Alpha 的 ProRes 4444 / WebM VP9 / RGBA PNG 序列（B站 BV1arJX69E7L 配方）。/ Transparent video pipeline (v14.233): tier-20 single-pass + keying studio + alpha export (ProRes 4444 / WebM VP9 / RGBA PNG) per Bilibili BV1arJX69E7L.

---

## 内置：分镜拆段与顺序渲染节点（storyboard_nodes）/ Storyboard nodes

`storyboard_nodes/` 已**并入本插件**：宿主 `__init__.py` 里 `from .storyboard_nodes import ...`，节点随本插件一起注册，
`custom_nodes/` 里只需要装这一个插件目录；前端脚本在 `web/js/storyboard_ref.js`（随 `WEB_DIRECTORY = "./web"` 加载）。
详见 [storyboard_nodes/README.md](storyboard_nodes/README.md)。

- **`A_MiniMaxH3StoryboardDuration`**
  - `[A] MiniMax H3 官方提示词时长解析`：按分段标记切分提示词，取第 N 段的时长与累计起始时间。
  - `[A] MiniMax H3 分镜段数统计`（2026-11-15 新增）：统计实际段数，替代工作流里写死的 12。
  - `[A] 全段自动续排（一次运行跑完全部分镜）`（2026-11-15 新增）：当前段跑完后自动排下一段（seed+1），末段自停；运行次数填 1 即可跑完全部分镜。
- **`A_MiniMaxH3StoryboardRefVideo`**
  - `[A] MiniMax H3 官方参考提示词逐段提取` / `[A] MiniMax H3 官方参考生视频 (Full Ref2VA)` / `[A] MiniMax H3 官方参考提示词预览看板`。

> 一镜到底多段时，`SeedNode` 既当噪声种子又当片段选择器，用 `(a - 1) % 段数 + 1` 回绕可避免 `clip_index` 越界报错；配合「全段自动续排」实现点一次跑完全部段。
> For one-shot multi-segment runs, wrap the seed with `(a - 1) % segment_count + 1` so `clip_index` never goes out of range, and let the auto-chain node queue the remaining segments by itself.

---

## 节点清单 / Node List

全部位于 `BSAI/H3 Film Factory` 相关分类 / All under BSAI/H3 Film Factory categories:

| 节点 / Node | 作用 / Role |
|---|---|
| **BSAIH3FilmFactory**（核心主节点）| 多 Clip 分镜生成主节点：run_mode/分辨率/采样/上下文/缓存/二次采样/CLIP选择/暂停 全套控制。/ Main multi-Clip generation node with full control set. |
| **BSAIH3FilmFactoryFinalDecode** | 最终解码输出节点（codec/输出路径设置），= MiniMaxH3MotionContextDiskFinalDecode。/ Final decode & export with codec settings. |
| **MiniMaxH3MotionContextRAM** | 内存版运动上下文链（首尾帧衔接，长片连贯）。/ In-RAM motion context chaining. |
| **MiniMaxH3MotionContextDiskJoin** | 磁盘版运动上下文连接。/ Disk-based motion context join. |
| **MiniMaxH3TailFromLatent** | 从 latent 提取尾帧/音频（衔接下一 clip 用）。/ Tail frame/audio extraction from latent. |
| **MiniMaxH3PromptPackBridge** | 动态提示词打包桥（多输入提示词组合）。/ Dynamic prompt input packer. |
| **BSAI_ContextualSeriesExtract** | 上下文帧提取（last_n/first_n/middle_n/custom_range）。/ Contextual frame extraction. |
| **BSAI_ContextualSeriesLoad** | 上下文帧加载（even/sequential/all）。/ Contextual frame loading. |
| **BSAI_AssetLibraryInput** | 资产库：上传图片/视频/音频，索引为 图1,图2…/视频1…/音频1…。/ Asset library uploader with indexing. |
| **BSAI_AssetRefSelector** | 资产引用选择器：按提示词中 `@图N`/`@视频N`/`@音频N` 自动选资产。/ Selects assets referenced by @notation. |
| **BSAI_ImageBatchSplitter** | IMAGE 批次拆分（H3 多参考图输入用）。/ Split image batch for H3 ref inputs. |
| **BSAI_ClipComposer** | 片段编辑器：单 clip 提示词/字幕/音效/资产引用。/ Define a single clip. |
| **BSAI_ClipSequencer** | 分镜编排器：自带纵向 CLIP 卡片故事板。/ Self-contained storyboard sequencer. |
| **BSAI_SubtitleConfig** | 字幕配置（样式/字体/位置）。/ Subtitle styling config. |
| **BSAI_SubtitleRenderer** | 字幕渲染器（旁白/对白上屏）。/ Subtitle renderer. |
| **BSAI_VideoCombiner** | 视频拼接（最多 16 段）。/ Concatenate up to 16 video clips. |
| **BSAI_AudioCombiner** | 音频拼接（最多 16 轨）。/ Concatenate up to 16 audio streams. |
| **BSAI_H3_3DLatentUpscale** | 3D latent 神经网络语义放大（比插值更清晰）。/ Neural 3D latent upscale. |
| **BSAI_H3_TransparentKey** | 透明视频抠像台：绿幕/蓝幕/纯黑/纯白背景一键抠成 Alpha（Matte 预设 + 边缘柔化/choke + 去溢色），输出 straight-alpha RGBA + Matte + 棋盘格预览。/ Transparent keying studio (chroma/luma key + edge refine + de-spill). |
| **BSAI_H3_SaveTransparentVideo** | 透明视频导出：ProRes 4444（真 12bit Alpha）/ WebM VP9 / RGBA PNG 序列，可选音频合流，输出到 `output/H3_transparent_video/<子文件夹>/alpha/` + `preview/`。/ Transparent video writer with real alpha (ProRes 4444 / WebM VP9 / PNG). |
| **BSAI_AutoChainWatchdog** | 内置自动续排看护：常驻守护子进程，段间补排、失败同段重试、崩溃/重启断点续渲；可暂停、继续或切换自动续渲。/ Built-in auto-chain watchdog: resident child process for segment chaining, same-segment retry, crash/reboot breakpoint recovery; pause, resume or toggle auto-resume. |

---

## 主节点参数 / Main Node Parameters

以下为 `BSAIH3FilmFactory`（及 `BSAIH3FilmFactoryFinalDecode`）核心参数中英对照。/ Bilingual reference for the main generation node.

### 基础参数 / Basic
| 参数 / Parameter | 中文说明 / Meaning | 选项 / Options | 默认 / Default | 使用说明 / Notes |
|---|---|---|---|---|
| `run_mode` | 运行模式 | `clip_by_clip` / `full_batch` | `clip_by_clip` | 逐 clip 生成（每 clip 可预览）/ 全批一次生成 |
| `width` | 宽度（手动分辨率）| 32 倍数，≤4096 | `896` | 手动模式渲染宽度 |
| `height` | 高度（手动分辨率）| 32 倍数，≤4096 | `576` | H3 原生最佳 896×576 |
| `ref_image_size` | 参考图尺寸策略 | `match` / `max` | `max` | 匹配参考图尺寸 / 取最大参考图尺寸 |
| `steps` | 采样步数 | 正整数 | `4` | FastH3 蒸馏推荐 4；原生推荐 20-24 |
| `sampler_name` | 采样器 | `euler` 等 | `euler` | **FastH3 必须 euler** |
| `scheduler` | 调度器 | `simple` 等 | `simple` | **FastH3 必须 simple** |
| `denoise` | 降噪强度 | 0.0-1.0 | `1.0` | 1.0=全量重绘；图生视频可降低保留参考结构 |

### 上下文参数 / Context
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `context_length` | 上下文长度（H3 时间上下文帧数）| `22` | 每 clip 的 latent 上下文帧数 |
| `audio_context_length` | 音频上下文长度 | `0` | 0=自动匹配 |

### 分辨率参数 / Resolution
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `resolution_mode` | 分辨率模式 | `auto_from_ref` | 自动（按参考图+MP）/ 手动 width/height |
| `megapixels` | 自动分辨率目标总像素 | `0.40` | 0.40≈896×448 |

### 输出参数 / Output
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `output_mode` | 输出模式 | `none` | none 仅缓存 / per_clip 分段 / merged 合并 / both |
| `filename_prefix` | 文件名前缀 | `H3_Extender` | 输出文件前缀 |
| `output_image_audio` | 每 CLIP 即时解码预览 | `true` | 关闭可加速但无预览 |

### 缓存加速 / Caching
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `block_cache` | 块缓存加速（F1B0 残差，需 T8 插件）| `false` | 追求最佳画质建议关闭 |
| `block_cache_threshold` | 块缓存阈值 | `0.12` | 越高越易命中、越省时 |
| `block_cache_device` | 缓存设备 | `cpu` | cpu 省显存 / gpu 更快 |
| `ref_cache` | 参考图 Ref2VA 编码缓存 | `true` | 调参重跑跳过重复编码，不影响画质 |
| `cache_dit` | DiT 步间缓存（需 CacheDiT 插件）| `false` | 追求最佳画质建议关闭 |

### CLIP 选择与暂停 / Clip Select & Pause
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `clip_select_enable` | CLIP 选择开关 | `false` | 启用后仅渲染指定 clip |
| `clip_select` | CLIP 选择 | `all` | `all` 全部 / `1,3` 多选 / `2-5` 范围 / `3,5,7` 混合多选 / `7-10` 范围；支持中文逗号 `3，5，7` |
| `pause_enable` | 每 clip 生成完暂停 | `false` | 等待用户操作 |
| `pause_timeout` | 暂停超时（秒）| `5` | 超时自动继续（默认 5s 最佳出片节奏） |

### Sol-H3 Self-Lift 双采（v1.31）/ Dual-sample Refine (v1.31)
> v14.138 起默认值已设为 5090 24G 实测最佳参数（8+2 双采）：开箱即用，新拉节点无需调整。
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `refine_enable` | 双采开关 | `true` | 默认开启：一采潜空间直接放大 + CONST 重加噪 + 二采完整去噪，直出高清 |
| `refine_denoise` | CONST 重加噪目标强度 | `0.45` | **默认 0.45=最佳质量与细节平衡（5090 24G 实测）**；1.0=全量重噪重绘；<0.5 有变脸风险 |
| `refine_steps` | 二采步数 | `2` | **默认 2（8+2 双采实测最佳）**；步数越多细节越丰富但时间越长 |
| `refine_upscale_factor` | 潜空间放大倍数 | `2.0` | 直出 1920×1088：一采 960×544 + 2.0x |
| `refine_upscaler_model` | 放大方式 | `(bilinear插值, 无需模型)` | 选 3D latent upscaler 模型=神经网络语义放大（需插件+模型，细节更丰富） |
| `refine_align_to` | 像素对齐步长 | `40` | **默认 40（H3 官方 40px 网格实测最佳）**；其他分辨率自动取整避免边缘色条 |
| `refine_audio_denoise` | 音频重绘强度 | `0.0` | 0=锁定一采音频（推荐）；0.5-1.0=音频随视频重绘 |

### 周报技术升级 P0-P2（v14.150）/ Weekly-Tech Upgrade P0-P2 (v14.150)
> 2026-10-17 落地《H3加速与画质提升技术周报》：官方双轨迹采样、Turbo v4 / DMAD 档位、SelfLift TST 少步数补偿。/ Landing the 2026-10-17 H3 weekly tech report: official dual-track sampling, Turbo v4 / DMAD presets, SelfLift TST few-step compensation.
| 参数 / Parameter | 中文说明 / Meaning | 默认 / Default | 说明 / Notes |
|---|---|---|---|
| `dual_track_shift` | P0 官方双轨迹采样 | `true` | MiniMaxH3SigmaShift 等效：video shift 驱动采样器 sigma 调度，audio schedule 由模型内部推导；改善音视频同步与少步数收敛。关=旧行为 |
| `shift_video` | Video flow shift | `12.0` | 官方默认 12；DMAD 配方 12；Turbo v4 12 |
| `shift_audio` | Audio flow shift | `3.0` | 官方默认 3；DMAD 配方 2 |
| `selflift_tst_enable` | P2 SelfLift H3 TST 补偿 | `true` | 时间状态传输（arXiv:2609.08505）校正闪烁/身份漂移/不合理运动，开销 1-2%；需已安装 `comfyui-SelfLift`（随本版已装） |
| `selflift_tst_tau` | TST 校正强度 | `0.2` | 论文推荐 0.2；0.5 过强；0=仅诊断 |
| `speed_preset`（新增档）| 加速预设 | `custom` | **`Turbo-v4`**=6+4 步、shift 12/3（Turbo LoRA v4 step600 EMA 舒适区，建议手动切 `res_multistep` 采样器贴合官方配方）；**`DMAD-4步`**=4+2 步、shift 12/2、采样器强制 `lcm`（DMAD 官方配方 LCM+simple，无 CFG≈1，需挂 DMAD LoRA）；**`QAD-v2-8步`**=8 步单采直出、shift 10/3（FastH3-QAD-v2 官方 V2 NVFP4 schedule，2026-10-20 海螺发布；推荐从「渲染管道」下拉选 QAD-v2-8步，本档仅供旧工作流兼容） |
| `render_pipeline`（v14.184+）| 渲染管道 | `Sol-H3 Self-Lift 双采 (默认)` | 双采默认档；**`FastH3 Omni 8步单采`**=8 步蒸馏直出、shift 12/3；**`双采2K`**=8+4 步直出 2K；**`QAD-v2-8步`**=8 步单采直出、shift 10/3（FastH3-QAD-v2 官方 schedule，需 Loader 换 QAD-v2 整套 NVFP4 模型 + BlockSparseAttention VSA keep_percent=10，VAE 可选 36层/8层 新 NVFP4 解码器）；**`H25 Hybrid 8步 多参考单采`**（v14.223+）=H25 Hybrid 混合架构（Base=FL2VA + Overlay=Ref2VA，Block Range Additive 25-49）+ LightX2V 8 步 FL2V 加速 LoRA，8 步单采直出、shift 12/3、跳过二采（B站 BV1dygg6EE6W 配方；需 Loader 换 `minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors`，加速 LoRA 槽挂 `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` 强度 1.0；示例工作流 `example_workflows/BSAI_H3_Film_Factory电影工厂-H25Hybrid-8步多参考单采.json`）；**`4K重生成 OpenH3Regenerate2K`**（v14.229+）=768P 草稿直出 2560x1440 2K（NVLabs OpenH3Regenerate2K 开放模型，B站 BV13uxT66EWq 配方；需 Loader 挂合并 LoRA：OpenH3 Refiner 0.7 + fl2v turbo 1.0 + lms sharp 1.0，采样器 CFG=1.0；许可证排除欧盟/英国/韩国/美国）；**`PRISM 10步 运动强化单采`**（v14.231+）=Singularity v2 × 10Eros-Max 合并模型（PRISM，Ref2VA 系，int8 20.3GB），10 步单采直出、euler+simple、denoise 1.0、无 LoRA、跳过二采，提升运动流畅度与连贯性（B站 BV1Vino6qE2F 配方；需 Loader 换 `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors`，建议 5 段式长提示词 + 参考图驱动） |

**配套 LoRA（已下载，loras/ 目录）** / Companion LoRAs (already downloaded):
- `minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors`（Kijai 降秩版，DMAD-4步 档用）
- `minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001.safetensors`（Turbo v4 step600 EMA，Turbo-v4 档用）


### 对口型×二采预设（v14.83）/ Lip-sync × Dual-sample Preset
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `refine_lipsync_mode` | 对口型×二采预设 | `锁定保口型(推荐)` | `锁定保口型(推荐)`=二采音频锁定一采音频不重绘(refine_audio_denoise=0)；`音频参与重绘0.7`=refine_audio_denoise=0.7；`音频全重绘1.0`=refine_audio_denoise=1.0。一采注入 lip_audio → 二采音频锁定保口型或参与重绘，开箱即用 |

### 像素超分旁支（v14.83-84）/ Pixel Upscale Branch
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `upscale_per_clip` | 逐段超分 | `false` | 每 CLIP 解码后逐段像素超分（单段显存可控；CLIP 卡片 H 按钮优先于此总开关）|
| `upscale_final` | 全片超分 | `false` | 全片合并后一次性像素超分（出片前统一处理，更快更省）|
| `upscale_mode` | 超分模式预设 | `平衡(质量+速度)` | 平衡=2.0x auto；质量优先=3.0x REALESR；速度优先=1.5x auto；自定义=按下方参数 |
| `upscale_engine` | 超分引擎 | `auto` | auto 自动选择 / dlss5（N卡）/ realesr（upscale_models）/ bicubic（内置，最快）|
| `upscale_factor` | 超分倍率 | `2.0` | 相对二采输出分辨率的像素放大倍率 |
| `upscale_model` | REALESR 模型 | `realesr-general-x4v3.pth` | `models/upscale_models/` 下的模型 |
| `upscale_tile` | 超分分块像素 | `0` | 0=整幅；显存不足设 512~1024 |
| `upscale_batch` | 超分批量帧数 | `4` | 显存换速度 |
| `upscale_fp16` | 超分 FP16 | `true` | 半精度加速 |
| `upscale_face_restore` | 超分人脸修复 | `false` | FaceRestore 预留（需权重+耗时）|

### 超分引擎对齐 BSAI UPSCALE 4K（v14.405–406）/ Upscale Alignment with BSAI UPSCALE 4K

本节点的超分下拉、引擎档与调参控件，与独立插件 `BSAI-H3-upscale-4K` 的 `model_name` 及同名参数**逐项对齐**。
The upscale dropdown, engine tiers and tuning controls of this node are **aligned item-for-item** with the standalone `BSAI-H3-upscale-4K` plugin (`model_name` plus its same-named parameters).

#### 1. `upscale_model` 下拉 = 33 项，与 4K 的 `model_name` 逐项同序 / 33 entries, identical order

| 序号 / # | 值 / Value | 类型 / Kind |
|---|---|---|
| 1 | Auto Route (content-based) | 引擎 Engine |
| 2 | FlashVSR-v1.1 (diffusion video SR) | 引擎 Engine |
| 3 | RelayVSR (one-step Wan VSR) | 引擎 Engine |
| 4 | SeedVR2 7B (diffusion video SR) | 引擎 Engine |
| 5 | SeedVR2 7B INT8 (native ComfyUI) | 引擎 Engine |
| 6 | NVIDIA RTX Video Super Res | 引擎 Engine |
| 7 | NVIDIA RTX VSR - Denoise/Deblur (VFX) | 引擎 Engine |
| 8 | DLSS 5 (NVIDIA neural SR) | 引擎 Engine |
| 9 | VOSR 2.0 (CVPR2026 generative SR) | 引擎 Engine |
| 10 | VOSR 2.0 + DLSS 5 (dual-engine) | 引擎 Engine |
| 11 | VOSR 2.0 + RTX (recommended 2-stage) | 引擎 Engine |
| 12 | Topaz Starlight 2.6 (generative) | 引擎 Engine |
| 13 | Topaz Astra (generative) | 引擎 Engine |
| 14 | Topaz Wonder 3.5 (generative) | 引擎 Engine |
| 15–33 | 1xDeJPG_realplksr_otf.pth … realesr-general-x4v3.pth（19 个） | 模型 Model |

**选择规则 / Selection rule**
- 选**引擎名**（1–14）→ 运行时把 `upscale_engine` 切到对应引擎，模型项忽略。/ Picking an **engine name** switches `upscale_engine` to that engine; the model slot is ignored.
- 选**模型文件名**（15–33）→ 走 Real-ESRGAN 通道加载该 `.pth`/`.safetensors`。/ Picking a **model file** runs Real-ESRGAN with that weight file.

**兼容性 / Compatibility**：旧工作流存的 `realesr-general-x4v3.pth` 仍在列表内，取值不变，无需迁移。/ The legacy value `realesr-general-x4v3.pth` is still in the list, so existing workflows need no migration.

> `upscale_mode`（Balanced / Quality first / Speed first / Custom）是本节点自有预设，4K 节点没有对应项，二者不冲突。
> `upscale_mode` (Balanced / Quality first / Speed first / Custom) is a preset unique to this node; the 4K plugin has no equivalent, so the two coexist.

#### 2. `u4k_*` 参数按引擎档自动显隐（v14.406）/ Conditional visibility

`upscale_engine` 为 `auto` / `realesr` / `bicubic`（legacy 三档）时，下面 8 个参数行**自动隐藏**；选到 14 个 4K 引擎（或 `upscale_model` 选引擎名）时**自动显示**。切换下拉即刻生效并重算节点高度。
When `upscale_engine` is `auto` / `realesr` / `bicubic`, the 8 rows below are **hidden**; they appear as soon as one of the 14 4K engines is selected. The toggle is instant and re-measures the node height.

#### 3. 8 个可见参数详解 / The 8 visible parameters

| 参数 / Param | 范围 · 默认 / Range · Default | 中文说明 | English |
|---|---|---|---|
| `u4k_scale` | 0.00–8.00（步长 0.01）· **0.00** | `0`=跟随 `upscale_factor`；>0.5 时覆盖它，支持 2.67、3.0 这类非整数倍（内部先超分到最近整数档再重采样到目标，偶数像素对齐）。超过 4.0 基本只增体积 | `0` follows `upscale_factor`; `>0.5` overrides it, non-integer ratios supported. Above 4.0 adds size, not quality |
| `u4k_auto_prefer` | Quality / Speed / Portrait / Anime / UHD · **Quality** | **只对 Auto Route 生效**。Quality=重模型最慢；Speed=general-x4v3，约快 8 倍；Portrait=优先人脸通道；Anime=动画向；UHD=保守不动模型 | **Auto Route only.** Quality = heaviest/slowest; Speed = general-x4v3 (~8× faster); Portrait = face channel; Anime = anime-tuned; UHD = conservative |
| `u4k_input_adaptive` | Auto / Off / UHD Conservative / HD Enhance · **Auto** | 按输入短边自动调后处理强度。Auto=≤720p 走加强、≥1080p 走保守；Off=固定强度；UHD Conservative=4K 输入更克制；HD Enhance=低清素材更激进 | Auto tunes by input short side (≤720p enhance, ≥1080p conservative); Off = fixed; UHD Conservative / HD Enhance force either end |
| `u4k_detail_amount` | 0.00–1.00（步长 0.01）· **0.50** | USM 细节重建强度。0=关闭最干净；0.5=边缘清晰不过火；1.0=很强易出白边光晕。真人 0.40–0.60，动画 0.30–0.45，老片 0.25 | Unsharp-mask detail strength. 0.5 = crisp without halos; 1.0 = strong (ringing risk). Live action 0.40–0.60, anime 0.30–0.45, archival 0.25 |
| `u4k_softness` | 0.00–1.00（步长 0.01）· **0.10** | 锐化后混回少量高斯模糊副本，抑制过冲与振铃。经验值≈`detail_amount×0.2`（detail 0.8 → 0.15–0.2） | Blends back a blurred copy to tame overshoot/ringing. Rule of thumb ≈ `detail_amount × 0.2` |
| `u4k_temporal_strength` | 0.00–1.00（步长 0.01）· **0.20** | 光流运动补偿的跨帧时域稳定。0=每帧独立（快，快速运镜易闪）；0.2=默认；0.5=更稳但快动可能糊；0.8=近似拖影。FlashVSR/RelayVSR/SeedVR2/SeedVR2-INT8/VOSR 2.0 会被强制归零（自带时域建模，避免双重平滑） | Optical-flow temporal blend. 0 = per-frame (fast, may flicker); 0.2 default; 0.5 steadier but softer on motion; 0.8 smear-like. Auto-zeroed for FlashVSR / RelayVSR / SeedVR2 / SeedVR2-INT8 / VOSR 2.0 |
| `u4k_face_restore` | Off / GFPGANv1.4 / CodeFormer / Small-Face (CodeFormer) · **Off** | 逐帧人脸修复，与 `upscale_face_restore` 独立可叠加。GFPGAN=快、皮肤柔和但五官略失个性；CodeFormer=保真可调；Small-Face=远景小脸专用（2× 预放大+更强重建）。1080p 约增 20–40% 耗时 | Per-frame face restoration, stacks with `upscale_face_restore`. GFPGAN = fast/soft; CodeFormer = high fidelity; Small-Face = distant tiny faces. ~20–40% slower at 1080p |
| `u4k_tile_pad` | 0–512（步长 1）· **32** | 分块超分时每块向外扩张的像素量，消接缝。只在显存不足触发分块时有意义；出现条状接缝就加到 64 | Tiling overlap in pixels to remove seams. Only matters when tiling is engaged; raise to 64 if seams appear |

#### 4. 长尾参数走 `u4k_engine_params`（JSON）/ Long-tail via JSON

其余 21 项不占参数行，直接在该 JSON 框内写键值（未知键会在控制台打印允许键名）。
The remaining 21 knobs stay inside the `u4k_engine_params` JSON field (unknown keys print the allowed list to console).

| 键 / Key | 范围 · 默认 / Range · Default | 作用 / Effect |
|---|---|---|
| `detail_mode` | classic / smart · **smart** | smart 额外做局部对比度重建，纹理更像 Topaz |
| `detail_radius` | 0.3–8.0 · **1.8** | USM 半径，小=细纹大=轮廓 |
| `face_det_backend` | Auto / NPU Offload / GPU1 · **Auto** | 人脸检测跑在哪块芯片 |
| `face_det_conf` | 0.05–0.95 · **0.15** | 越低检出越多小脸，也越多误检 |
| `face_blend` | 0.1–1.0 · **0.70** | 修复脸盖回原图的比例 |
| `face_fidelity` | 0.0–1.0 · **0.60** | 0=大改重建 1=保留原结构 |
| `face_temporal` | 0.0–1.0 · **0.50** | 跨帧强度 EMA，消闪烁 |
| `dlss_style` | Cinematic / Default / Natural · **Cinematic** | DLSS 5 风格 |
| `dlss_intensity` / `dlss_detail` | 0.0–2.0 · **1.0** | DLSS 神经渲染叠加强度 / 细节强度 |
| `dlss_motion` | true / false · **true** | 用运动矢量做时序 |
| `rtx_vfx_op` | Denoise / Deblur · **Denoise** | RTX VFX 做什么 |
| `rtx_vfx_level` | LOW / MEDIUM / HIGH / ULTRA · **ULTRA** | VFX 档位 |
| `rtx_strength` | 0.0–1.0 · **1.0** | VFX 效果强度 |
| `vosr_cfg` / `vosr_steps` / `vosr_scale` | -2.0–2.0 · 1–25 · 2–4 · **0.5 / 1 / 2** | VOSR 引导强度 / 采样步数 / 自身倍率 |
| `dlss_chain_scale` / `rtx_chain_scale` | 1–3 · **2** | VOSR+DLSS / VOSR+RTX 串联时第二段倍率 |
| `sv2_steps` / `sv2_cfg` | 1–100 · 0.0–10.0 · **12 / 1.2** | SeedVR2-INT8 采样步数 / CFG |
| `sv2_sampler` / `sv2_scheduler` / `sv2_color` | euler… / normal… / lab… · **euler / normal / lab** | SeedVR2-INT8 采样链与色彩校正 |
| `flashvsr_anti_ghost` | 0.0–1.0 · **0.40** | FlashVSR 抗鬼影，越高细节越少 |
| `relay_weights` / `relay_detail` | Auto-x2-x4 · 0.0–1.0 · **Auto / 1.0** | RelayVSR 权重档 / 细节强度 |

#### 5. 三套现成组合 / Three ready-made presets

| 场景 / Scenario | 引擎 / Engine | scale | auto_prefer | input_adaptive | detail | softness | temporal | face_restore | tile_pad |
|---|---|---|---|---|---|---|---|---|---|---|
| 真人成片（默认） / Live action | RelayVSR / SeedVR2 | 0 | Quality | Auto | 0.50 | 0.10 | 0.20 | Off | 32 |
| MV 特写多 / Many close-ups | SeedVR2 7B | 2.0 | Portrait | Auto | 0.60 | 0.15 | 0.20 | Small-Face | 64 |
| 低成本批量 / Fast batch | realesr / auto | 0 | Speed | Off | 0.35 | 0.10 | 0.20 | GFPGANv1.4 | 32 |

#### 6. 变更记录 / Change log

- **v14.406**：8 个 `u4k_*` 参数按引擎档动态显隐（legacy 三档隐藏，4K 引擎显示），切换即时重算高度。
- **v14.405**：`upscale_model` 下拉并入 4K 的完整引擎表，得到与 `model_name` 逐项相同的 33 项；运行时按引擎名反查覆盖 `upscale_engine`。
- **v14.404（已撤销）**：曾把 9 个模式型下拉做成独立 widget 行，因违反"新增控件只能追加在 optional 末尾、不占用户参数行"的约束被整体回滚。

### 环境音与保脸（v14.83）/ Env Audio & Face Lock
| 参数 | 中文说明 | 默认 | 说明 |
|---|---|---|---|
| `env_audio_enable` | 模型环境音开关 | `global_inherit` | global_inherit 跟随全局 / on 混入 H3 自生成环境音 / off 只留主唱/克隆语音 |
| `env_audio_gain` | 环境音音量 | `0.15` | 0=无声，1=满音量 |
| `face_lock_mode` | 保脸/小脸修复模式 | `off (关闭)` | v14.221 三态枚举：`off (关闭)`=不额外处理 / `auto (常规保脸锁定)`=依靠 @img2.N 脸部特写参考注入 ref2v conditioning 维持五官一致（兼容旧布尔 true）/ `refine (小脸修复·H3局部重绘)`=出片前对每个分镜做 H3 FaceRefine 局部人脸重绘并缝合回去，专治远景小脸崩坏（需安装 BSAI-ComfyUI-FaceRefine 插件，开销较大）。旧工作流布尔 `false`→off，`true`→auto |

### CLIP 级超分开关（v14.85，前端按钮 v14.90 待恢复）
- 后端已支持每个 CLIP 的 `upscale` 三态字段（`跟随`/`强制超分`/`强制不超分`），**CLIP 级优先于总开关 `upscale_per_clip`**。
- 前端 CLIP 卡片内的三态按钮因 v14.86-88 快捷条事件已临时移除，稳定后恢复；在此之前可通过手动编辑 `clips_json` 中每个 clip 的 `"upscale": true/false` 生效。

### 一键化快捷开关条（v14.104-106）/ Quick Toggle Bar (v14.104-106)
- **位置**：CLIP 卡片区底部按钮栏（添加CLIP / 全部删除CLIP）后面，独立一行。/ Below the bottom button bar.
- **20 个一键开关（全部 true/false 布尔全覆盖）**：
  - **高频组（10）**：二采、逐段超分、全片超分、块缓存、参考缓存、输出（none→per_clip→merged→both 循环）、速度（极速→均衡→精细）、口型（锁定保口型→参与重绘0.7→全重绘1.0）、超分模式（平衡→质量→速度→自定义）、暂停。/ Core 10: refine / upscale per-clip / upscale final / block cache / ref cache / output / speed / lipsync / upscale mode / pause.
  - **扩展组（10，v14.106）**：预览（output_image_audio）、DiT缓存（cache_dit）、CLIP选择（clip_select_enable）、超分FP16（upscale_fp16）、人脸修复（upscale_face_restore）、分块二采（tiled_refine）、语义桥（semantic_bridge_enable）、桥对齐（semantic_bridge_magnitude_match）、保脸（face_lock_mode）、恢复缓存（restore_cache）。/ Ext 10: preview / DiT cache / clip select / upscale fp16 / face restore / tiled refine / semantic bridge / mag match / face lock / restore cache.
- **交互**：布尔点一下开/关（绿色=开）；枚举点一下循环下一档；悬停按钮显示完整名称 + 功能简介（中英双语双排）。/ Click to toggle (green=on); hover for full description (bilingual).
- **参数区同步隐藏（v14.105-106）**：被快捷按钮覆盖的参数（共 20 个）从参数区隐藏，一键开关替代原设置栏；其余参数保留。/ The covered params are hidden from the param area; others remain.
- **零风险设计**：隐藏复用 hideNativeWidget（与 clips_json/refs_json 同一成熟机制，computeSize 归零 + 重绘 re-hide），widget 仍保留在 widgets 数组 → widgets_values 对齐不变 → 任意版本旧工作流加载零 NaN 零错位零重连；按钮状态实时读 widget 真实值，保存后参数与按钮一致。/ Pure front-end, no serialization impact, no param reorder → zero NaN for all legacy workflows.

### 参数位置兼容（v14.92）
- 参数区恢复 **v14.85 中间插入布局**（对口型预设/超分系列在 refine_audio_denoise 之后，用户验收过的正常版）。
- 用户工作流目录（ComfyUI `user/default/workflows/` + OneDrive）内 **16 个电影工厂工作流已全部转换为 59 键对齐**（named + 数组），任意版本加载零 NaN/零错位；历史 45/47 键文件缺失的新参数自动补默认值。

---


---


| 📖 介绍 | 🧩 节点 | ⚙️ 参数 | 🎬 透明视频 | 📝 更新说明 | 📦 安装 | 🎬 示例 |
|---|---|---|---|---|---|---|
| [插件介绍](#插件介绍--introduction) | [节点清单](#节点清单--node-list) | [主节点参数](#主节点参数--main-node-parameters) | [透明视频管道](#透明视频渲染管道--transparent-video-pipeline-v14233) | **[👉 全部更新说明](./CHANGELOG.md)** | [安装](#安装--installation) | [工作流示例](#示例工作流--example-workflows) |

---

## 透明视频渲染管道 / Transparent Video Pipeline (v14.233+)

### 这是什么 / What it is

在**纯色背景**上生成 H3 视频，再把背景一键抠成 Alpha，输出**带真实透明通道**的成片——可直接拖进 PR / AE / DaVinci / Final Cut 叠加使用。整套实现参考 B站教程《在 ComfyUI 中使用 MiniMax-H3 轻松制作透明视频》（BV1arJX69E7L）。

Generate H3 video on a **solid-colour backdrop**, key the backdrop out, and export a clip with a **real alpha channel** — drop it straight into Premiere / After Effects / DaVinci / Final Cut. Implementation follows the Bilibili tutorial “Transparent video with MiniMax-H3 in ComfyUI” (BV1arJX69E7L).

### 两种用法 / Two ways to use it

| 方式 / Option | 说明 / Description |
|---|---|
| **一键档位（推荐）** | 主节点 `render_pipeline` 选 **第 20 档 `Transparent Video Single-Pass Keying (H3 Transparent)` / 透明视频 单采抠像**：生成 → 抠像 → 带 Alpha 导出全自动完成。/ Pick the tier-20 pipeline in the main node: generation, keying and alpha export run automatically. |
| **手动节点组合** | 主节点 `images` → `BSAI_H3_TransparentKey` → `BSAI_H3_SaveTransparentVideo`（可单独调参、单独重抠，不重新生成）。/ Wire main node `images` → keying studio → transparent writer to tune keying without re-generating. |

### 管线流程 / Pipeline

```
提示词指定纯色背景（pure green screen background）
        ↓
主节点生成 H3 片段（绿幕 / 蓝幕 / 纯黑 / 纯白）
        ↓
BSAI_H3_TransparentKey   抠像：Matte 预设 + 边缘柔化/choke + 去溢色
        ↓
BSAI_H3_SaveTransparentVideo  导出：ProRes 4444 / WebM VP9 / RGBA PNG 序列
```

> 提示词里务必明确写出背景颜色（如 `pure green screen background, no shadow on background`）。背景越均匀、人物离背景越远，抠像越干净。/ Always state the backdrop explicitly in the prompt; the more even the backdrop and the farther the subject, the cleaner the key.

### BSAI_H3_TransparentKey 参数 / Keying Studio Parameters

| 参数 / Parameter | 中文说明 | English | 默认 / Default |
|---|---|---|---|
| `backdrop_color` | 生成时用的背景色 | Backdrop used at generation time | `Green screen` |
| `matte_preset` | 一键 Matte 预设（平衡毛发 / 硬边 / 火焰 / 暗黑转白） | One-click matte preset | `Balanced (hair/smoke)` |
| `key_strength` | 抠像强度，越大保留主体越多（背景越不容易抠净） | Higher keeps more subject | `0.5` |
| `clip_white` | 白电平：把接近不透明的 alpha 推到 1.0，去掉残雾 | Push near-opaque alpha to 1.0 | `0.0` |
| `shadow_retention` | 阴影保留：把背景上的暗部拉回不透明（保留脚下投影）| Keep shadows cast on the backdrop | `0.0` |
| `fill_holes` | 填孔半径（闭运算），修补主体内部被误抠的洞 | Closing radius for holes inside the subject | `2` |
| `edge_softness` | 边缘柔化半径，毛发/烟雾用 1-3，硬边素材用 0 | Edge blur radius | `1` |
| `edge_choke` | 边缘收缩/扩张，负值收边（去残留绿边） | Negative shrinks, positive expands | `0.0` |
| `de_spill` | 去溢色强度：去掉主体边缘的背景色溢光 | De-spill strength (backdrop halo) | `0.5` |
| `keep_mask` | 打开后跳过抠像，直接用 `mask` 输入当 Alpha | Use the `mask` input as alpha instead of keying | `False` |
| `preview_side` | 棋盘格预览短边像素上限（省显存） | Checkerboard preview short-side cap | `512` |
| `matte_side` | Matte 灰度图短边像素上限，0 = 全分辨率 | Matte short-side cap, 0 = full res | `512` |
| `aspect_ratio` | 目标画幅（Same as upstream = 沿用上游比例）| Target aspect ratio | `Same as upstream` |
| `output_width` / `output_height` | 目标画布尺寸，0 = 跟随上游；等比缩放 + 居中透明补边（不拉伸）| Canvas size, 0 = follow upstream (proportional fit, transparent padding) | `0` / `0` |
| `output_fps` | 目标帧率（H3 上游 24fps，改值会重采样帧数）| Target fps (resampling when ≠ 24) | `24` |

输出 / Outputs: `images_rgba`（straight alpha RGBA）/ `matte`（灰度遮罩）/ `images_preview`（棋盘格预览，仅供观看）。

### BSAI_H3_SaveTransparentVideo 参数 / Transparent Writer Parameters

| 参数 / Parameter | 说明 / Description | 默认 / Default |
|---|---|---|
| `format` | `ProRes 4444 (.mov)` 12bit 真 Alpha，剪辑软件首选 ｜ `WebM VP9 (.webm)` 网页/H5，需 FFmpeg `libvpx-vp9` ｜ `RGBA PNG Sequence (.png)` 逐帧无损 PNG，合成/特效首选 | `ProRes 4444 (.mov)` |
| `fps` | 输出帧率，需与 `output_fps` 一致 | `24` |
| `filename_prefix` | 文件名前缀，实际输出会追加时间戳子目录，不覆盖旧文件 | `h3_transparent` |
| `audio`（可选）| 主节点 `audios` 输出，混流进 MOV / WebM | — |

### 输出目录 / Output Layout

```
output/H3_transparent_video/<时间戳>_h3_transparent/
├── alpha/    h3_transparent.mov    ← 带 Alpha 的成片
└── preview/  ...                   ← 棋盘格预览（便于快速检查抠像质量）
```

### 调参速查 / Tuning Cheat-sheet

| 现象 / Symptom | 处理 / Fix |
|---|---|
| 主体边缘一圈绿色残留 | `de_spill` → `1.0`；`edge_choke` → `-0.10 ~ -0.20` |
| 发丝 / 烟雾 / 纱被抠掉 | `key_strength` → `0.6~0.8`；`edge_softness` → `2~3` |
| 手指、树枝等**细缝被糊成一片** | `fill_holes` → `0`（闭运算会粘连窄缝）；`edge_softness` → `0` |
| 主体内部出现透明小洞 | `fill_holes` → `3~5` |
| 背景仍有半透明残雾 | `clip_white` → `0.1~0.3` |
| 纯黑 / 纯白背景（火焰、烟、墨迹）| `backdrop_color` 切 `Pure black` / `Pure white`，配合 `Fire on green` / `Dark on white` 预设 |
| 快速挥手、甩头等帧糊成一团 | 这是**源片运动模糊**（生成阶段手指已经糊在一起），抠像无法还原；生成提示词加 `minimal motion blur / held still` 可减少 |

### 格式选择 / Which Format

- **ProRes 4444 (.mov)** — 12bit 真 Alpha，剪辑软件（PR/AE/DaVinci/FCP）直接导入，首选。/ First choice for editors.
- **WebM VP9 (.webm)** — 带 Alpha 的网页视频，H5 叠播用；需 FFmpeg 编译 `libvpx-vp9`，缺失时节点会明确报错。/ For web playback.
- **RGBA PNG Sequence (.png)** — 逐帧无损，合成/特效/去背景重做首选。/ Lossless per-frame for compositing.

### 兼容性 / Compatibility

- 输出为 **straight（非预乘）alpha**，导入合成软件请按 Straight/Unpremultiplied 处理。/ Output is **straight (unpremultiplied) alpha**.
- 下拉里的英文项为当前值；旧工作流中保存的中文/双语标签会在运行时自动归一化，无需改 JSON。/ Legacy Chinese dropdown labels in old workflows are normalised at runtime.

---

## 📝 更新说明 / Changelog

> **本插件所有版本的中英双语更新说明已迁移到独立页面，点击下方按钮查看：**
>
> # 👉 [打开 CHANGELOG.md](./CHANGELOG.md)
>
> All version notes (v2.67 → v1.0, bilingual) live on the dedicated changelog page.
>
> **当前版本 / Current: v2.173**（字幕句界改为混合候选 DP、跨段不再重复，根治与口型错位；长句按画宽折行不裁字；字号随画幅等比缩放；音频端口类型前置校验；崩溃日志归位 logs/。此前 v2.169 的口播/歌曲分流判据、吸附半径自适应、末句长挂三项根治，加歌曲字幕呼吸点对齐、口播字幕轴同步、口播后半段静音、Tela 口型、预设 1 段首劣化、竖版朝向七项，用法见页首 [最新修复与使用说明](#latest-fixes) / see the "Latest Fixes" section at the top of this page）

---

## 安装 / Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/xm6018924/BSAI-ComfyUI-H3-Film-Factory.git
cd BSAI-ComfyUI-H3-Film-Factory
python -m pip install -r requirements.txt
```

重启 ComfyUI 后，节点出现在 `BSAI/H3 Film Factory` 分类；前端脚本通过 `web/` 自动加载（CLIP 卡片 UI / 资产库面板 / 实时预览 / 提示词桥）。/ Restart ComfyUI; front-end panels (CLIP cards / asset library / live preview) load automatically via `web/`.

**依赖 / Dependencies**: ComfyUI 0.30.0+ · torch/cuda · `VHS`（Video Helper Suite，视频输出用）· `comfyui-minimax-h3-audio-T8`（可选，块缓存加速）· `CacheDiT`（可选，步间缓存）。

---

## 最佳画质配置 / Recommended Quality Presets

### FastH3 蒸馏模型（4 步）不开二采 / 4-step, no refine
```
steps=4, sampler=euler, scheduler=simple, denoise=1.0
width=896, height=576, resolution_mode=manual
block_cache=false, cache_dit=false, ref_cache=true
refine_enable=false
```

### FastH3 蒸馏模型（4 步）开二采 / 4-step + refine
```
steps=4, sampler=euler, scheduler=simple, denoise=1.0
width=896, height=576, resolution_mode=manual
block_cache=false, cache_dit=false, ref_cache=true
refine_enable=true, refine_denoise=0.45, refine_steps=2, refine_upscale_factor=2.0
```

### 直出 1920×1088 高清成片（Sol-H3 双采，默认配置）/ Direct 1920×1088 output
```
steps=8, sampler=euler, scheduler=simple, denoise=1.0
width=960, height=544, resolution_mode=manual   # 一采小尺寸（960x544 = latent 60x34）
block_cache=false, cache_dit=false, ref_cache=true
refine_enable=true, refine_denoise=0.45, refine_steps=2
refine_upscale_factor=2.0                       # 二采放大 2x → latent 120x68 = 1920x1088
refine_audio_denoise=0.0                        # 音频锁定，保持一采语音/音效
```
**以上即 v14.138 起全部默认值（8+2 双采最佳配置，5090 24G 实测），新拉节点开箱即用。**

**双采流程示意 / Dual-sample flow diagram**：
![Sol-H3 Self-Lift 双采流程示意（直出 1920×1088）](docs/sol_h3_dual_sample_flow.svg)

> 原理 / How it works: 一采 960×544 → latent 直接放大 2x 到 120×68（不经过 VAE，无编解码损失）→ CONST 重加噪 → 二采 2 步完整去噪 → VAE 解码直出 1920×1088。显存 24GB（RTX 4090/5090 Laptop）可流畅运行。/ First pass 960×544 → latent upscale ×2 to 120×68 (no VAE) → CONST re-noise → 2-step full denoise → decode to 1920×1088. Runs on 24GB VRAM.

### 原生 H3 模型（20-24 步）/ Native H3
```
steps=20-24, sampler=euler, scheduler=simple
width=896, height=576, resolution_mode=manual
block_cache=false, cache_dit=false
```

---

## CLIP 卡片生成模式 / CLIP Card Generation Modes

每张 CLIP 卡片顶部有独立控制按钮，左侧边框颜色标识状态：`rendering 生成中（蓝）/ validated 已生成（绿）/ current 当前待生成（橙）/ cached 已缓存（蓝灰）/ future 后续待生成`。卡片顶部按钮：▶ 单 clip 渲染、↻ 重新生成、✓/✗ render_enabled、⏸ 暂停控制条、工具栏「合并输出」。

Each CLIP card has per-card controls; left border color shows status. Card buttons: ▶ render this clip only, ↻ re-render this clip, ✓/✗ render enabled, ⏸ pause bar, and the toolbar "Merge Output" button.

1. **全量渲染（默认）/ Full render**: 所有 CLIP 依次生成，完成自动合并输出。
2. **单 CLIP 独立渲染（▶）/ Single-clip render**: 只渲染该 clip，其余不动，适合精修某个镜头。
3. **单 CLIP 重新生成（↻）/ Re-render**: 仅重出此 clip（换资产后重出某段）；选中时自动清除「合并输出」待定状态。
4. **CLIP 选择渲染（`clip_select`）**: `all` 全部；`2` 从第 2 个连续渲染到结束；`1,3`/`2-5`/`3,5,7`/`7-10` 仅渲染指定段（未选中的保留缓存不重新生成；磁盘缓存不足时自动补齐前置/中段缺口以维持 H3 运动链）。
5. **暂停/继续/仅当前/中止（⏸）**: 当前 clip 生成完暂停 → ▶ 继续 / ⏹ 仅保留当前并停止 / ✖ 中止；`pause_enable` 自动暂停，`pause_timeout` 超时自动继续。
6. **合并输出（工具栏）**: 把已生成 clip 合成完整视频；有「重新生成」状态 clip 时先弹窗确认。
7. **render_enabled（✓/✗）**: 关闭后该 clip 不参与本轮生成。

### v1.31 升级：Sol-H3 Self-Lift 双采集成 / v1.31: Sol-H3 Self-Lift Dual-Sampling
- **二采引擎升级**：原「低 denoise 部分重绘」升级为 Sol-H3 双采技术——latent 直接放大（NestedTensor 感知，只放大视频、音频保持）+ 像素 32px 对齐 + CONST 重加噪（σ·ε+(1-σ)·x）+ DisableNoise 二采完整去噪，直出 1920×1088 高清成片。/ Second pass upgraded to Sol-H3 Self-Lift: latent upscale (video-only, audio preserved) + 32px alignment + CONST re-noise + full second-pass denoise, direct 1920×1088 output.
- **3D latent upscaler 可选**：`refine_upscaler_model` 支持 3D 神经网络语义放大（需 `Comfyui_Minimax_h3_latent_Upscaler` 插件），比 bilinear 保留更多高频细节。/ Optional neural 3D upscaler for the refine pass.
- **音频锁定**：`refine_audio_denoise=0` 时二采不重绘音频（噪声置零 + noise_mask 锁定），保证语音/音效一致。/ Audio lock: no audio re-paint in pass 2 by default.
- **旧工作流兼容**：`refine_denoise=0.55`（旧默认）在新引擎中等价于"保留 45% 底图的 CONST 部分重绘"，行为自然延续，无需改工作流。/ Backward compatible: old refine_denoise values map to partial CONST re-noise.
- **二采 OOM 回退段的解码（保障项）**：显存不足导致二采(refine)失败、回退到一采 latent 时，链上保存的只是「一采 latent 插值放大」，并非采样产物——若按链几何直接 VAE 解码会出现周期 16px（=1 latent cell）的马赛克/玻璃条纹（一镜到底 MV 从第 2 段开始尤为明显）。此类段现在会记录一采几何，解码前先缩回一采再像素放大到链上尺寸：画质等同单采（soft but clean），不再出条纹。二采成功的高清段不受影响。/ When pass 2 OOMs and falls back to the pass-1 latent, the cached latent is only an *interpolated* upscale; decoding it at chain geometry produced a 16px-period mosaic/glass streak artifact (most visible from clip 2 in one-shot MV mode). Such segments now record their pass-1 geometry and are decoded at pass-1 resolution, then pixel-upscaled to the chain size — single-pass quality, no mosaic. Refined segments are unaffected.

### v1.27+ 升级功能 / v1.27+ features
- **per-CLIP 外部提示词端口** `clip_prompt_1..12`：可拖线连接任意文本节点（Muye 反推/PrimitiveStringMultiline 等），支持 `@图N/@视频N/@音频N` 资产引用语法。/ External prompt ports per clip, connectable to any text node, with @asset notation.
- **外部提示词自动同步**：连线即同步，修改/清空事件驱动实时写入卡片（500ms 轮询兜底），删线自动恢复内置提示词。/ Auto-sync external prompts into cards in real time.
- **ref2va 参考图缓存增强**：缓存 key 绑定资产路径签名（路径+修改时间+大小），更换/删除资产自动清空旧缓存，杜绝「换了新资产画面还是旧图」。/ Cache invalidated when assets change.
- **二次采样 Refine 崩溃修复**：`NestedTensor.reshape` → `.to_padded_tensor`，开启二采不再回退主采样。/ Refine crash fix.
- **前端版本标记**：浏览器 Console 输入 `window.__h3ExtenderVersion` 查看版本。

---

## 示例工作流 / Example Workflows

仓库 `workflows/` 提供 3 个可直接运行的示例 / Ready-to-run examples:

### 工作流 1：`BSAI_H3_Film_Factory_v1.5.json` — 完整电影工厂（多 Clip 分镜）/ Full Film Factory

44 节点完整流程：`UNETLoader + CLIPLoader + 2×VAELoader` → `BSAIH3FilmFactory`（多 clip 分镜）→ `BSAIH3FilmFactoryFinalDecode`（解码导出），并带参考视频（`VHS_LoadVideoPath` + `H3FaceTrackCrop`/`H3FaceStitch` 人脸追踪）、图生视频（`EmptyMiniMaxH3LatentAV` + `H3InjectVideoLatent` + `H3PerFrameDenoise`）、二次采样（`MiniMaxH3LatentUpscaleCombined` + `SamplerCustomAdvanced`）和资产库（`BSAI_AssetLibraryInput`）完整示范。

**使用步骤 / How to use**:
1. 拖入 `workflows/BSAI_H3_Film_Factory_v1.5.json`。
2. **UNETLoader**：选 H3 模型文件（如 `minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors`）；**CLIPLoader** 选文本模型；**2×VAELoader** 分别选视频/音频 VAE。
3. **BSAIH3FilmFactory** 节点：填每张 CLIP 卡片的提示词（正向描述画面+音效，`【旁白】`/`【对白】` 写台词）；参考图通过 `BSAI_AssetLibraryInput` 上传并在提示词里用 `@图N` 引用。
4. 参数按「最佳画质配置」预设：FastH3 用 `steps=4/euler/simple`，开二采 `refine_enable=true`。
5. 点「运行」：逐 clip 生成 → 每 clip 可预览 → 全部完成自动合并输出（或手动点「合并输出」）。

### 工作流 2：`BSAI_H3_3DLatentUpscale.json` — 3D Latent 放大示例 / 3D Latent Upscale

10 节点精简流程：生成 → `BSAIH3FilmFactoryFinalDecode` → `BSAI_H3_3DLatentUpscale`（3D latent 神经网络放大）→ `VHS_VideoCombine`。演示如何用 3D upscaler 模型把 latent 语义放大到更高分辨率，比 bilinear 插值保留更多高频细节。

**使用步骤**: 与工作流 1 相同的模型设置；`BSAI_H3_3DLatentUpscale` 节点选择 3D upscaler 模型（`models/latent_upscale_models/` 或 `models/h3_latent_upscalers/`）与放大倍率，运行即可。

### 工作流 3：`BSAI_H3_ClipSelect_Pause.json` — CLIP 选择/暂停示例 / Clip Select & Pause

与工作流 2 相同生成链，演示 `clip_select_enable/clip_select`（只渲染指定镜头段）与 `pause_enable/pause_timeout`（每 clip 生成完暂停等待）的用法。适合做「先生成第 2-5 镜」或「每镜生成完检查一遍」的交互式生产流程。

### 工作流 4：`BSAI_H3_Film_Factory电影工厂-透明视频-单采抠像直出.json` — 透明视频渲染管道示例（极简版）/ Transparent Video Pipeline · Minimal (v14.233)

**B站《在 ComfyUI 中使用 MiniMax-H3 轻松制作透明视频》配方（BV1arJX69E7L）落地·最小链路**：`UNETLoader`（FL2VA int8 底模）→ `LoraLoaderModelOnly`（`minimax_h3_fl2v_turbo_4step_*.safetensors`，强度 0.8）→ `BSAIH3FilmFactory`（`render_pipeline`=「透明视频 单采抠像 (H3 Transparent)」，10 步单采直出、跳过二采、euler/simple）→ `BSAI_H3_TransparentKey`（绿幕/蓝幕/纯黑一键抠像）→ `BSAI_H3_SaveTransparentVideo`（ProRes 4444 真 Alpha / WebM VP9 / RGBA PNG 序列，自动另存棋盘格预览）。`audios` 自动接入导出节点合流声音。8 节点，新手 3 分钟上手；完整链路示例见工作流 5。

**使用步骤 / How to use**:
1. **提示词纪律**：内置绿幕纪律（`flat solid green screen background, no floor, no horizon, no shadows, no props`）；如需蓝幕/纯黑（火焰/烟雾），改分镜提示词并把 `BSAI_H3_TransparentKey` 的 `backdrop_color` 一并切换。
2. **抠像**：保持「绿幕 Green + 平衡（毛发/烟雾）Balanced」即可出片；毛发/烟雾素材调大 `key_strength`，边缘残留绿边提 `de_spill`，内部透底孔洞调大 `fill_holes`。
3. **导出**：剪辑软件（PR/AE/DaVinci/FCP）选 `ProRes 4444 (.mov, 真Alpha)`（straight alpha）；网页/H5 用 `WebM VP9`；逐帧无损用 `RGBA PNG 序列`。
4. 产物目录：`ComfyUI/output/H3_transparent_video/<时间戳_前缀>/alpha/`（透明成品）+ `preview/`（棋盘格预览 MP4）。

### 工作流 5：`BSAI_H3_Film_Factory+透明视频单采抠像-Singularityx10Eros-Max-竖版-H3配音5090_072style.json` — 透明视频渲染管道示例（完整链路改造版）/ Transparent Video Pipeline · Full (v14.233)

**配方同工作流 4，由用户《PRISM10步运动强化-Singularityx10Eros-Max-直播带货竖版-H3配音5090_072style》工作流直接改造**：保留原模型加载链路（Singularityx10Eros-Max PRISM / Sol-H3 Loader + H3Accel LoRA 选配 + qwen3vl 32B + 双 VAE），主节点 `render_pipeline` 切换为「透明视频 单采抠像 (H3 Transparent)」（10 步单采直出、跳过二采、euler/simple），分镜/全局脚本改写为绿幕透明素材配方（纯色背景纪律 + @图1 角色），输出链路追加 `BSAI_H3_TransparentKey`（抠像台）→ `BSAI_H3_SaveTransparentVideo`。104 节点，含参考图/素材库/LoRA 堆栈/直播带货旁支（不接线即不生效）。

### 工作流 6：`BSAI_H3_Film_Factory电影工厂-视频替换V2V人物替换-角色替换LoRA-45s自动分3段-v14.335.json` — 视频人物替换（V2V Recast，渲染管道第 33 档）/ Video Character Replacement (tier 33)

**由用户工作流《BSAI_H3_Film_Factory电影工厂-TaoMate8+4(不带案例）》直接改造**：保留原模型链路（`BSAI_SolH3_Loader`（hybrid fl2va/ref2va b25-49 int8）+ TaoMate HD 预览加速 LoRA + qwen3vl 32B CLIP + 视频/音频双 VAE + 资产库 + 最终解码），主节点 `render_pipeline` 切到 **「视频替换 (V2V 人物替换)」**（英文规范值 `Video Recast (H3 V2V character swap)`），并在模型链末端（风格栈之后、主节点之前）插入 `LoraLoaderModelOnly` 挂 **角色替换 LoRA 0.7**：`H3\H3特效\minimax_h3_角色替换character_swap_v1.5.safetensors`。分镜已写好 **3 个 15s 卡片**，正好对应「45s 源视频自动分 3 段」；每张卡片关掉 Context 续链，并内置一个「视频替换 V2V · 使用说明」Note。

**使用步骤 / How to use**：
1. 拖入本工作流，`BSAI_AssetLibraryInput` **视频位**上传被替换的源视频（45s 或任意时长）→ 分镜里已用 `@视频1` 引用；**图片位**上传替换人物参考图 → `@图1`（第一位人物）/`@图2`（第二位人物）。
2. 分镜卡片里改 `@图N` 与人的对应关系（默认 3 段：① 换主持人 ② 换女嘉宾 ③ 两人身份延续），可跨多个 clip 连续替换。
3. 直接运行：后端探测 `@视频1` 时长 → 45s 按 `ceil(45/15)=3` 段逐段替换（分镜不足会自动补 CLIP，多余段会被跳过），段间不续链、源原声锁定（口型随源片）。
4. 调参只有 `denoise` 一个旋钮（默认 0.65）：换人不够彻底 → 0.8~0.9；动作/脸崩 → 0.5~0.35。角色替换 LoRA 强度同理（0.8 更彻底 / 0.6 更稳）。

> 本档二采关闭、步数 8、euler+simple、shift 12-3 均由后端强制，手改 widget 只对 `denoise` 有效。若本机 `models/loras` 里没有该 LoRA，工作流会显示缺失节点参数（红框），把 `LoraLoaderModelOnly` 的 `lora_name` 改成你实际的权重名，或把该节点静音即可照常跑替换。

---

## 断点续跑与补链说明 / Resume & Chain Recovery (v2.68+)

### 分辨率体系 / Resolution model

- **一采（第一遍采样）固定 960×544**，二采（Refine）用 3D latent upscaler **×2.0 放大到 1920×1088** 输出。/ Pass-1 sampling is **960×544**; pass-2 Refine upscales the latent **×2.0 → 1920×1088** final output.
- **链缓存（`bsai_h3_chain_cache/chain_extender_<id>.h3cache`）存的是 latent**：一采 latent 60×34（=960×544），经 refine ×2.0 后以 **120×68** 入链。/ The chain cache stores latents: pass-1 latent 60×34 (=960×544) is committed as **120×68** after the ×2.0 refine.
- 分辨率比较一律按 **latent 几何语义**（cache `video_w/h` vs 当前一采 latent × refine 倍率）判定，不再用像素×16 直接比——避免「链一有段就误判分辨率变化而清链」。（v2.70/v2.71）/ Resolution-change detection compares **latent geometry** (cache `video_w/h` vs current pass-1 latent × refine factor), not pixel×16 — this prevents the chain from being wiped whenever cached segments exist. (v2.70/v2.71)

### 崩溃后断点续跑 / Resume after a crash

渲染中途崩溃（如 TE 权重读盘 `hostbuf_file_reader_read failed` 等）后，已渲染的 CLIP 全部安全落盘（每段 commit 即自动快照 `chain_extender_<id>.latest.snapshot.h3cache`），**无需从 clip1 重渲**：

1. 修复/确认**分辨率设置为一采 960×544**（ResolutionSelector 百万像素 = 0.5），与链一致；
2. 重启 ComfyUI，重新加载工作流（已渲染的 clip 卡片 `validated` 保持勾选）；
3. 点「Queue」——已渲染的 clip 段会以 `validated from disk` 秒过（metadata join，不重采样），从下一个未渲染 clip 接续渲染。

- **恢复缓存按钮**：一键从最近快照恢复主链并把已渲染 CLIP 标记为 validated，适合快照存在但主链被误清的场景（v2.60+，分辨率预检 v2.71）。/ **Restore Cache button**: one-click restore of the main chain from the latest snapshot and mark rendered clips as validated (v2.60+, resolution pre-check v2.71).
- **不要改动分辨率参数**（百万像素/scale），否则与链几何不匹配会触发清链重建。/ Do NOT change the resolution controls mid-chain — a geometry mismatch invalidates the chain.
- 手动恢复：`bsai_h3_chain_cache/` 下的 `*.preclear.h3cache` / `*.snapshot.h3cache` 都是自动备份，可复制回主链 `chain_extender_<id>.h3cache` + `.json` 完成恢复。/ Manual restore: any `*.preclear.h3cache` / `*.snapshot.h3cache` in the cache dir is an auto-backup; copy it back to the main chain file pair.

### 预览与成片 / Preview & output

- **每 CLIP 渲染完即时出预览**：异步 MP4 编码在下一 CLIP 开始前强制消费，`output/bsai_clips/h3_clip_<id>_<n>_*.mp4` 实时落盘，前端卡片即时可播（v2.68 `_flush_pending_enc`）。/ Per-clip previews flush immediately: async MP4 encode is consumed before the next clip starts, files appear in `output/bsai_clips/` in real time (v2.68).
- **CLIP 卡片预览错位修复**：前端传 1-based 卡片序号，后端 manifest 段为 0-based，`clip_preview` 统一 `-1` 转换（v2.69）。/ CLIP preview off-by-one fixed: frontend passes 1-based index, backend segments are 0-based, handler now subtracts 1 (v2.69).

---


### v2.72+ 补链与独立渲染说明 / Chain & Solo-Render Notes (v2.72+)

- **崩溃续跑不丢链**：渲染中途崩溃（TE 权重读盘等）后已渲染 CLIP 全部安全落盘并自动快照；重启后恢复缓存（♻️）即可续跑，无需从头重渲（v2.72-v2.74 修复 `hostbuf_file_reader_read failed` 重载路径）。/ After a crash every rendered CLIP is on disk with an auto snapshot; restart, hit "♻️ Restore Cache", and resume — no full re-render (v2.72-v2.74 fixed the `hostbuf_file_reader_read failed` reload path).
- **独立渲染渲谁是谁**：单独渲染 CLIP29 输出的一定是 CLIP29（preview/MP4 按全局 CLIP 索引提取，v2.75）。/ Solo-rendering CLIP29 outputs exactly CLIP29 (preview/MP4 extract by global CLIP index, v2.75).
- **独立渲染后静默等待**：单独渲染完成只保留 latent 缓存 + 卡片预览，不自动合并、不输出任何文件；点「合并输出」或续跑才会出片（v2.76）。/ After a solo render only the latent cache + card preview are kept — no auto-merge, no output files; merge or continue explicitly (v2.76).
- **节点底板跟随 CLIP 数量**：默认打开 1 卡视口 + 1 卡底板；「展开CLIP」全部显示、底板全高；收起态不会闪回 0 卡（v2.98-v2.105）。/ The node backdrop tracks CLIP count: default 1-card viewport + 1-card backdrop; "Expand CLIP" shows all with a full-height backdrop; collapsed state never flashes back to 0 cards (v2.98-v2.105).
- **「展开CLIP」按钮底板撑到全高（v2.107 第二轮）**：第一轮修了 click handler 调 `autoGrowNodeToFitAllClips` + `syncDomHeight` 的 bug，但 `afterResize` 钩子(line 6369)二次调 `syncDomHeight` 时读的还是收起态残留的 379px cards.height，导致 _fullNodeH 算成 375 把 autoGrow 设的 12321 覆盖回去。`_h3BtnResizeInFlight` guard 同样生效：click handler 在 autoGrow + syncDomHeight 期间设 true，afterResize 钩子直接 return，让 autoGrow 的 12321 成为最终值。/ "Expand CLIP" now grows the backdrop to fit all cards after the first round was undone by `afterResize` re-running `syncDomHeight` with a stale 379px cards.height. The same `_h3BtnResizeInFlight` guard applies.
- **「收起CLIP」按钮紧贴卡片底板（v2.107 第二轮）**：第一轮修了 click handler 调 `syncDomHeight` 走错位公式的 bug，但 `afterResize` 钩子(line 6369)会无条件把 `_userResize=true` 然后再调一次 `syncDomHeight`，第二次调用走错位公式把节点二次撑高 +411px。加了 `_h3BtnResizeInFlight` guard：click handler 设 true，afterResize 钩子看到 true 直接 return（只做"收起态不低于 1 卡最小高度"的兜底，不再二次调 syncDomHeight），setTimeout(0) 释放 guard。/ "Collapse CLIP" now snaps the node to a 1-card-tight height after the first round's `syncDomHeight` fix was undone by `afterResize` re-running with `_userResize=true`. Added `_h3BtnResizeInFlight` guard: click handler sets it true, the afterResize hook bails out (only doing the "minimum-height floor" sanity check), guard released via setTimeout(0).
- **全局提示词区独立折叠（v2.108）**：收起 CLIP 时**不再隐藏**全局提示词区。显隐改由「全局提示词」标签右侧新增的 `▲`/`▼` 按钮手动控制（默认展开）。折叠状态是会话内 UI 偏好，不写工作流 JSON，刷新后回到默认展开。/ Collapsing CLIPs no longer hides the global prompt area. A new `▲`/`▼` button next to the "全局提示词" label controls it manually (expanded by default). The fold state is a session-only UI preference and resets to expanded on reload.
- **收起态底部按钮栏不再被裁掉（v2.109）**：收起态节点高度改为**实测** `root.scrollHeight`（`applyCollapsedLayout`），不再手工加总。v2.108 的手工公式漏算了提示词区的 `margin-bottom`、toolbar 换行后的真实高度、bottomBar 的真实高度，导致配合 `overflow:hidden` 把底部「CLIPS | 总时长 …」+ 添加/删除按钮整条裁掉。三处收起逻辑（onNodeCreated / onConfigure / syncDomHeight）统一走同一个函数。/ The collapsed-state node height is now measured from `root.scrollHeight` instead of hand-summed. The v2.108 formula missed the prompt section's `margin-bottom`, the toolbar's real height when buttons wrap, and the bottom bar's real height, so `overflow:hidden` clipped the entire bottom bar. All three collapse paths now share one function.
- **展开态黑色底板盖满整个节点（v2.110）**：展开态节点高度同样改为**实测**。旧写法用 `max(available, rootFullH - NON_CARD_FIXED) + NON_CARD_FIXED` 换算，而 `NON_CARD_FIXED=285` 只是估值常量，加上 `cards` 用 `flex:1 1 auto` 被拉伸、读 `scrollHeight` 前没强制 reflow，导致算出的 `node.size` 偏小 —— 节点外框在原生 widgets 之后就结束，toolbar/提示词区/CLIP 卡片/底部按钮栏全部溢出到框外。现在改为：overflow 先设好、cards 用 `0 0 auto`、强制 reflow、读真实 `scrollHeight`，节点高 = `y + 内容全高 + BOTTOM_PAD`，并对当前高度取 `max` 保护用户手动拉大。/ The expanded-state node height is now measured the same way. The old `NON_CARD_FIXED` round-trip used a 285px estimated constant, `cards` was `flex:1 1 auto` (stretched), and `scrollHeight` was read without a forced reflow — so `node.size` came out too small and the toolbar / prompt area / CLIP card / bottom bar all overflowed outside the node frame. Overflow is now set first, `cards` uses `0 0 auto`, one reflow is forced, and the node height is `y + content + BOTTOM_PAD` (taking `max` with the current height to protect a manually enlarged node).
- **默认展开 + 宽度保证「展开/收起CLIP」按钮完整可见（v2.111-v2.112）**：节点打开即为**展开CLIP**状态（按钮初始显示「📦 收起CLIP」），初始化不再套用收起态固定视口。节点宽度增加下限保证：工具栏是 `flex` + `nowrap`，宽度不够时按钮被逐个压缩而不是换行，末尾的展开/收起按钮最容易被挤掉；现在实测工具栏自然宽度（临时 `width:max-content` 量 `offsetWidth`）作为宽度下限，只加宽不缩窄。v2.112 修正了 v2.111 宽度修正**完全没生效**的问题：原实现用 `tb.isConnected` 早退，而 DOM widget 是 ComfyUI 绘制时才挂进 document 的，早期调用时该值为 false 直接 return。改为不早退 + 在 0/120/400/900/1800/3200ms 六个时间点各实测一次（按钮文案、counter 文本、pauseBar 按钮显示状态都会在渲染过程中陆续变化）。/ The node now opens **expanded** (the button starts as "📦 收起CLIP"). The node width has a floor so the trailing expand/collapse button is never squeezed: the toolbar is a non-wrapping flex row, so a too-narrow node compresses buttons instead of wrapping them. v2.112 fixed the fact that the v2.111 width fix **never took effect**: the original bailed out on `tb.isConnected`, which is false until ComfyUI draws the DOM widget. It now re-measures at six time points during startup.
- **默认宽度修复在真实浏览器里跑通（v2.113-v2.114）**：v2.113 修正测量方式 —— 工具栏末尾的 `status` 是弹性留白项（`margin-left:auto` + `max-width:45%` + 省略号截断），在容器 `max-content` 下依然参与压缩，所以改成**逐个子元素**测量：弹性项跳过（改用固定额度 150px 计入），其余子元素逐个临时 `flex:0 0 auto` + `width:max-content` 撑开后连同 gap 求和。v2.114 是**真正的根因**：`scheduleToolbarWidthFix` 一直只挂在 `onConfigure` 上，而 `onConfigure` 只在"从工作流 JSON 恢复节点"时触发 —— 「从搜索框拖到画布」这条路径只走 `onNodeCreated`，宽度修正一次都没跑过，前三轮（v2.111/v2.112/v2.113）因此全部无效。现在 `onNodeCreated` 在 `buildUi` 后和双 rAF 里各调一次。同时加「量到即收手」闩锁：量到一次有效宽度后就停掉全部重试并断开 `ResizeObserver`，避免用户手动拉窄时被立刻顶回去抢拖拽把手。浏览器实测：工具栏全部按钮落在同一行、末尾按钮在节点右框内，节点宽度由默认约 300 提升到约 1480（画布单位）。节点标题版本号同步升到 `v2.114`，方便一眼确认加载的是哪一版。/ v2.113 fixes the measurement: the trailing `status` element is a flexible filler that still participates under a container `max-content`, so each child is now measured individually — flexible items are skipped (covered by a fixed 150px allowance), the rest are temporarily set to `flex:0 0 auto` + `width:max-content` and summed with gaps. **v2.114 is the real root cause**: `scheduleToolbarWidthFix` was only ever wired to `onConfigure`, which only fires when a node is restored from a workflow JSON. Dragging the node from the search box goes through `onNodeCreated` only, so the width fix never ran once and the previous three rounds did nothing. It is now called after `buildUi` and again inside the double-rAF. A "stop as soon as measured" latch stops all retries and disconnects the `ResizeObserver` after the first valid measurement, so a manual narrow is not immediately pushed back. Browser-verified: every toolbar button sits on one line inside the node frame, and the node grew from ~300 to ~1480 canvas units. The node title version is bumped to `v2.115` so the loaded build is obvious at a glance.
- **新建节点现在会渲染 CLIP1 卡片（v2.115）**：从搜索框拖到画布的新建节点，默认就会显示完整的 CLIP1 卡片（▼ CLIP 1、资产/模板、提示词、字幕、上下文参考、参考帧提取、Seed、Duration、Validated、预览），底栏显示「CLIPS | 总时长 10s (1 clip)」，counter 显示「1 clip • 0 refs」。此前卡片整块消失、根部是 v2.76 把 `onNodeCreated` 的初始 `render()` 删掉、认定「onConfigure 是唯一初始渲染」——但 `onConfigure` 只在恢复工作流时触发，新建节点永远走不到，于是 `parseState` 已经解析出的默认 CLIP 从没被构建成 DOM。修复用一个「欠一次渲染」标志 `_needsInitialRender`：`onConfigure` 渲染时清标志，`onNodeCreated` 挂 500ms/1800ms 延时兜底，只在标志仍为 `true` 时补一次 `render`，所以不会重新引入 v2.76 要避免的两套分片链并发。/ A node created from the search box now renders the full CLIP1 card by default. The card was missing entirely because v2.76 removed the initial `render()` from `onNodeCreated` assuming `onConfigure` was the only initial render — but `onConfigure` only fires on workflow restore, so the default clip that `parseState` had already parsed was never turned into DOM. The fix uses an "owes one render" flag (`_needsInitialRender`): `onConfigure` clears it, and a deferred 500 ms / 1800 ms fallback in `onNodeCreated` renders only while it is still `true`, so the concurrent chunked chains v2.76 avoided cannot reappear.

---
## 注意事项 / Notes & FAQ

- **FastH3 蒸馏模型必须 `euler` + `simple` + 4 步**，其他配置画质严重下降。/ FastH3 distilled models REQUIRE euler + simple + 4 steps.
- **H3 原生最佳分辨率 896×576**，超出可能画质下降或伪影。/ Native sweet spot is 896×576.
- **追求最佳画质关闭 `block_cache`/`cache_dit`**（缓存复用可能丢细节）。/ Disable caches for best quality.
- **单 clip 重渲染后不会自动合并**，需手动点「合并输出」。/ Re-rendered clips merge manually.
- **前置 latent 链缺失时**自动从第一个 clip 补渲染建立完整链。/ Missing context chain is auto-rebuilt.
- 资产被删除时，卡片中失效的 `@图N` 引用自动清理。/ Stale @refs are cleaned automatically.
- **前端不显示 CLIP 卡片**？确认浏览器刷新且 `web/` 正常加载；Console 输入 `window.__h3ExtenderVersion` 校验。/ Refresh browser; verify with `window.__h3ExtenderVersion`.

---

## 许可证 / License

MIT

---

## 分镜脚本格式兼容（v14.409 / Storyboard format compatibility）

电影工厂的自动分镜现在同时支持两种脚本格式，判据只看文本内容，不需要任何开关。

### 格式 A：`===== prompt_NN =====`（卡点舞蹈MV v1.5.3 式）

```
## 全局资产档案（@图1–@图10）        ← 进「全局提示词」
[音乐卡点基准]：BPM / 拍长 / 小节
[卡点总表]：段 | 绝对起止(s) | …     ← 自动剔除，不进提示词
===== 分镜列表开始 =====
===== prompt_01 =====
subject_definitions: @图1 identifies … / @图4 identifies … / @图7 identifies …
summary: [reference generation + audio reference] … This clip is 13.589 seconds of screen time …
retention_analysis: @图1 (appears in [Shot 1] to [Shot 6]): fully_preserved - …
detailed_description: 画面风格总述 / [Shot 1] A close-up opens on … / [Shot 6] At 00:12.651, …
overall_soundscape: All audio is supplied externally by the user's audio workflow; …
non_diegetic_music: N/A
===== prompt_02 =====
…
===== prompt_12 =====
```

- **一条 `prompt_NN` 块 = 一条 CLIP**
- 块内 `[Shot N]` 是**镜内切点**，绝不拆 clip
- 时长取 summary 里的 `This clip is N.NNN seconds`（14.999 s 这类压到 H3 上限的值原样沿用）
- 段内 `@图N` 沿用既有内联缩略图机制绑定 `refs_json` 资产

### 格式 B：`[分镜N]`（原有，逐字未变）

```
全局提示：电影级写实风格
[分镜1]
0-3秒 她推开门
[分镜2]
3-6秒 她走向窗前
```

### 判据优先级

| 文本特征 | 走哪套逻辑 |
|---|---|
| 含 `===== prompt_NN =====` 或 `===== 分镜列表开始 =====` | 格式 A（`[Shot N]` 不参与分段） |
| 否则含 `[分镜N]` / `[Shot N]` | 格式 B（与 v14.408 完全一致） |
| 都没有 | 整段进「全局提示词」，不建 CLIP |

### 实测结果（12 段脚本）

| 项 | 结果 |
|---|---|
| 段数 | 12 |
| 时长 | 13.589 / 14.999 / 13.135 / 13.129 / 14.999 / 13.135 / 13.129 / 14.999 / 13.135 / 13.130 / 14.999 / 14.571 |
| 全局提示词 | 1,579 字符（含 `@图1–@图10` 资产档案，不含 `[卡点总表]`） |

## 1采管线 / 2采管线 双下拉（v14.408 / v14.408 dual pass selectors）

电影工厂的采样由两段组成，v14.408 起可以分别选择，自由组合成任何「1采 + 2采」链路。
The sampling chain has two passes; from v14.408 each can be selected separately and combined freely.

| 下拉 / Dropdown | 说明 / Description |
| --- | --- |
| `first_pass_pipeline`<br>1采管线 | 默认 `Follow render_pipeline`（跟随主档，零影响）。其余选项覆盖 1 采的步数 / 采样器 / 调度曲线族。<br>Default `Follow render_pipeline` (obeys the tier, zero change). Other options override only the 1st pass steps / sampler / sigma family. |
| `second_pass_pipeline`<br>2采管线 | 默认 `Follow render_pipeline`。`Off` = 只跑 1 采直出；其余覆盖 2 采的步数 / 采样器 / 低噪 σ 段 / 分块策略。<br>Default `Follow render_pipeline`. `Off` = single-pass output; the rest override the refine steps / sampler / low-noise sigma slice / tiling. |

**规则 / Rules**

1. 两个下拉默认都是 `Follow`，默认值下行为与改动前完全一致（46 档全不受影响）。<br>Both default to `Follow`; behaviour is identical to before for all 46 tiers.
2. 2 采的低噪 σ 段从 1 采所用的那条曲线切出来，起点连续、不跳段。<br>The 2nd pass slices its low-noise sigma from the same curve the 1st pass used, so the hand-off stays continuous.
3. 例外：`BSAI Turbo 2nd` 按源 `BasicScheduler(beta,4,0.55)` 走独立曲线。<br>Exception: `BSAI Turbo 2nd` follows the source's standalone `beta(4, 0.55)` curve.

**组合示例 / Pairing examples**

| 目标 / Target | 1采 / 1st | 2采 / 2nd | 步数 / NFE |
| --- | --- | --- | --- |
| 一采直出 / single-pass output | `BSAI Fast Draft 6-step @0.5MP` | `Off` | 6 |
| 标准二采 / standard refine | `Follow` | `BSAI Standard 2nd (lms)` | 6+2 |
| 极速二采 / turbo refine | `Follow` | `BSAI Turbo 2nd` | 6+4 |
| SelfLift 二采 / selflift refine | `BSAI SelfLift 5-step @0.5x` | `BSAI SelfLift 2nd (lcm)` | 5+2 = 7 |
| 分块二采 / tiled refine | `Follow` | `BSAI Tiled 2nd` | 6+2（2 tiles / pad 128 / batch 4） |

> 兼容性：两个下拉追加在 `optional` 最末尾，既有参数位置一个不动；旧版工作流载入时新项取默认值，不会错位或产生 NaN。<br>
> Compatibility: both dropdowns are appended at the very end of `optional`; existing widget positions are untouched, and legacy workflows simply pick up the defaults.
