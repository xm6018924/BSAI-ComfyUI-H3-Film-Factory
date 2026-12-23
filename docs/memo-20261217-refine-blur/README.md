# 备忘：二采成品糊片根因排查（2026-12-17，gate5 / 8181）

## 现象
- 用户验收 `output\BSAI_H3_Storyboard.mp4`：整段灰蒙、油画涂抹、低对比、细节丢失。
- 离线量化糊片（cache blob / preview.video / output 同源）：lapvar≈14.3，gray_std≈13.5，sat≈21.7，contrast≈113（健康历史档 lapvar≈394 量级）。
- 对照帧：`A_一采放大回退_清晰.png`（一采放大）、`B_二采成品_糊.png`（二采成品）。

## 两轮日志对照（关键反转结论）
同一 clip_1（seed 2438106416455293），gate5 跑了两轮：

| 轮次 | 闸门判定 | 解码对象 | 编码产物 | 大小 | 观感 |
|---|---|---|---|---|---|
| 第一轮（日志 566） | cos 0.768 < 0.85 **丢弃二采**，回退一采放大 128×72 | 一采放大 latent | `_clipdec_..._d2273c02.mp4` | 37.3 MB | 清晰 |
| 第二轮（日志 1167） | median 0.872 ≥ 0.85 **保留二采** | 二采成品 latent | `_clipdec_..._83978da6.mp4` | 31.1 MB（=当前 cache blob/preview.video/output） | 糊 |

> 即：**清晰的是回退的一采放大版；糊的是保留下来的二采成品**。码率/信息量随之一采放大片更高。

## 已排除（勿重复查）
- **链缓存 copy 无损**：cache `decoded_mp4_blob`（offset 77097483 / 31108278B）与 `chain_extender_2242.preview.video.mp4` MD5 一致；fast 合并 `shutil.copy2`，无二次重编码。
- **编码参数不致糊**：libx264 CRF15 / preset veryfast（段片），2048×1152，yuv420p，24fps；output 20.1 Mbps、preview 24.2 Mbps，码率都高；编码器 rawvideo rgb24 直入，无 scale/blur 滤镜。
- **VAE 接线同源**：主节点与 FinalDecode 两个 GetNode 都从同一 SetNode 2151 ← VAELoader 195 取同一 video VAE；audio 同源 2153。
- **despeckle 不整帧柔化**：`_despeckle_frames` 只改彩度与孤立亮点，Y 通道保留；`_deoil_frames` 默认关（env BSAI_H3_DEOIL=0）。
- **VSR 未介入**：引擎 widget 选 RelayVSR（one-step Wan VSR），但两轮日志仅 `v14.405 选中引擎 relayvsr`，之后无任何 VSR 执行/耗时/回退记录；本轮 latent 二采路径不走像素 VSR。
- **非闸门丢弃本轮所致**：本轮闸门放行二采，latent 自检 std 0.439/通道内 0.229/低通 0.158，无塌陷彩噪。

## 当前定位（根因层级，待 GPU 对照坐实到具体点）
糊发生在**二采成品 latent 本身**（同一 VAE decode、同一编码器，变量只有 latent 内容）。

二采退化路径（gate5 日志）：
- 整帧 801,792 tokens；24G 卡模型 19.5G，激活余量 <6.5GB。
- `v14.199` 判定整帧前向必流式 OOM；但 `BSAI_H3_REFINE_AUTOTILE_FALLBACK=0`（默认关），**未真正翻 6 块空间分块**（AMP-PROBE: tile_count=1, overlap=0, _sp_tile_on=False）。
- `v14.543` 余量 <6.5GB → delegate 整块驻留失败，`_refine_model` 保持 **ModelPatcherDynamic 逐层流式**；KJNodes head 分组稀疏补丁 / Sol-Attn override 键**本次不生效**，注意力路径由 DynamicVRAM 流式 model 决定。
- 二采参数：一采 6 步 euler beta；二采 steps=2，denoise=0.45，σ0=0.4381，factor=1.5，3D upscaler `minimax_h3_latent_upscaler_3d_fp32.pth`。
- 二采成品 latent std=0.439（健康历史档≈1.042；当前自检只对 >1.8 超幅报警，未对偏低收缩报警），信号动态范围偏压缩 → 解码灰蒙低对比。

## 对照①静态结论（2026-12-17，prev.log 1142–1161）
- 二采实况（v14.587 行 1151）：`override=function head_chunks=4 sol_max_tokens=None tokens=801,792 model=ModelPatcherDynamic`——流式 model 的 transformer_options **已挂** Sol-Attn override 与 head_chunks=4；1153/1154 判定 801k < 1.1M gate，走 Sol-Attn 稀疏健康区，未回退 dense。
- 1148 说的"delegate 补丁不生效"，指 delegate 克隆对象上重建的 `object_patches`（block.forward/attn.forward MethodType 绑定 delegate 自有 block）未挂载；**原 model 自带的 override/head_chunks 键仍在**。二采并非裸原生 forward。
- 残留待证：流式原 model 的 `object_patches` 里 KJNodes 低显存 `blocks.*.forward` 是否真正被消费（1151 只查 transformer_options 键，未查 object_patches），需渲染日志/断点印证，暂不作主因定论。
- 结论：假设①"流式注意力退化为主因"证据不足，优先级下调；重点转向②。

## 对照②参数对齐（2026-12-17，磁盘已落盘，待 GPU 空闲重跑验收）
- 工作流 JSON 节点 2242，widgets_values 映射（按 INPUT_TYPES 顺序，连接型输入不占 widget 槽）：
  widget5=sampler_name=euler，widget6=scheduler=beta，widget27=refine_denoise，widget28=refine_steps，widget29=refine_upscale_factor。
- 改动：refine_denoise 0.45→**0.55**，refine_steps 2→**6**，factor 保持 **1.5**（一采参数未动）。备份 `.bak_refine62`。
- 依据（tooltip 原文口径）：denoise ≤0.45 多把暗光镜头磨平；2 步只适合 turbo 模型，4 步暗光/特写出不了纹理，6 步明显更扎实。Self-Lift 官方基线 steps=6 / denoise=0.55。
- **事故记录（必须复核）**：改磁盘后前端内存仍是旧草稿，首次提交后端日志 EFFECTIVE-RECIPE 仍打 `steps=2 denoise=0.45`（旧值），已 interrupt。磁盘 JSON 回读确认新值已落盘（27=0.55/28=6/29=1.5）。前端大画布主线程繁忙、LiteGraph graph 闭包内不可枚举，无法从 DOM 读内存 widget 值。
- **重跑闭环核对项**：① 前端须真正从磁盘重载（URL hash UUID=cc3215a9… 与磁盘 JSON id 一致），不能只靠旧草稿；② 提交后立刻查后端日志 EFFECTIVE-RECIPE / REFINE-PARAMS，必须显示 `steps=6 denoise=0.55`；若仍 2/0.45，说明前端内存还是旧图，需重新加载磁盘工作流再提交；③ 对比本轮二采成品 latent std 与成片 lapvar/清晰度（上一轮糊片 std≈0.439 / lapvar≈14.3）。

## 对照③ ε 口径静态复核（2026-12-17）
- 当前 Self-Lift 档（widget65=`Sol-H3 Self-Lift Dual-Pass (default)`）走二采 `else` 分支（extender.py:10182）：`_r_noise = prepare_noise(samples, seed+1, None)` 独立白噪声，再经 `_ff_const_add_noise`（:7770）按 σ₀ 与放大底图混合。
- `_ff_const_add_noise` 用 `model_sampling.noise_scaling(σ₀, ε, 底图)` 统一混合 + inverse_noise_scaling；未见 ε 二次归一、未见 ε/底图能量错配。音频成员噪声按 audio_denoise<0.5 置零锁音频。
- 结论：seed+1 异源白噪声属 Self-Lift refiner 常态（同源 ε 是 6+2 split 分支的要求，见 :10110–10150），不构成系统性灰蒙/油画涂抹主因；ε 异源优先级下调。残留待证仍只是流式 object_patches 的 KJNodes forward 是否被消费（对照①）。

## 待 GPU 空闲对照的假设（按优先级）
1. **二采步数/denoise 不足（主查，静态参数已落盘待跑）**：2 步 + denoise 0.45（σ0 0.4381）精修增益弱，未把一采细节提回反被平滑。磁盘已改 6 步/0.55（factor 1.5），等 GPU 空闲 + 前端从磁盘重载后重跑验收。
2. ~~二采 ε 异源~~（对照③静态已复核，非主因，见上）。
3. **残留待证**：流式 object_patches 的 KJNodes forward 是否被消费（见上）。

## 附：8181 二采 OOM 复现（2026-12-17 21:00 / 21:21，两次）
- 工作流：`workflows\BSAI-词曲MV...v1.1-2027MV赛博跨年一镜到底.json`（128 nodes，节点 2242）。日志 `ComfyUI\user\comfyui_8181.log`。
- EFFECTIVE-RECIPE（行 312）：一镜到底内置配方接管（v14.437 行 311）→ Self-Lift 双采高清，一采 6 步 euler/beta；二采 steps=2 denoise=0.45 **factor=2.0** tile=1 mem=global tiled_refine=False。前端 65 虽选 6+2 Split，但被内置配方回落成 Self-Lift（SPLIT=False，未吃到 6+2 强制分块保护）。
- 二采 latent 96×172，tokens=1,436,544（1.436M）。OOM：首步 allocated 11.44GB / Requested 15.43GB / Free 7.70GB；v1.92 全卸重跑再 OOM，8181 进程退出。

### 兜底分块两条都没生效（根因链）
1. **预算自动翻块被 env 短路**：`BSAI_H3_REFINE_AUTOTILE_FALLBACK=0`（gate5 cmd 行 17；代码 9346 默认值即 "0"）。`_autotile_fb=False` → 9381 `_wf_fallback=False`；v14.199（9372–9378）虽打印"激活余量不足→转 6 块空间分块"承诺日志，但只置 `_act199=True`，不置 tiled_refine；9382 分块条件不成立，tile_count 保持 1。
2. **global 失败回退补块被前端开关挡住**：11311 global 包装抛 `unsupported H3 block patch` → 11342 置 `_r_global_fallback_tiles=True`；但 11354 补块条件要求 `_sp_tile_on=True`，本轮前端 spatial_tile_enable 关（`_sp_tile_on=False`，8026），补块被挡。
3. 结果：整帧 1.436M tokens dense 逐层流式，首步激活爆显存。

### 为什么"以前解决过又来"
- #17/#19/#20 根治时 B 兜底（预算不足自动切 6 块）生效；v14.6xx 起整帧档自动翻块改为 env 门控、**默认关**（9342–9345 注释：整帧档硬跑，仅前端显式开 SpTile 才分块）。兜底被 env 层关闭 + x2.0/1.436M tokens 在 24G 装不下 → 复现 OOM。A 主线（离线 TE/VAE/残留缓冲）未失效。
- 待拍板方向：A 开 `AUTOTILE_FALLBACK=1`（或前端开 spatial_tile_enable）自动翻 6 块保 x2.0（实证 tile=6/overlap128，每块 ~225k tokens、workspace ~1.1GB，2 步可通）；B 降倍率 x2.0→x1.5 压 token（出片像素缩水）；C 修 global 包装（1.3M dense attention 24G 仍可能吃满）；D 查一镜到底内置配方为何把 6+2 选择回落成双采高清。

### 2026-12-17 21:42 第二轮复现 + 根治落地（方向 A：act199 硬信号自动翻 6 块）
- **证伪一采像素假设**：一采用 960×544（小像素）二采照样 OOM，OOM 与一采像素无直接关系。本轮 tokens=709,920（latent 60×34→120×68，x2.0，steps=2/denoise0.45，rp=BSAI level_match，mem=global，6+2 档 whole=1 定稿整帧）。
- **四条分块兜底全被堵死**：①主链 9382 翻块被 `AUTOTILE_FALLBACK=0` + `_sp_tile_on=False` 堵；②方案A token 门 11136 要求 `_sp_tile_on`；③global 回退补块 11354 要求 `_sp_tile_on and _r_global_fallback_tiles`；④v1.92 OOM fallback 12185 要求 `_sp_tile_on`。v14.199 已按真实显存判 `head199=1.03GB<6.5GB` 必 OOM（_act199=True），但翻块被 env/开关二次门控，未接住。
- **根治改动**（备份 `extender.py.bak_20261217_oomGuard`）：
  1. 主链 9381–9387：新增 `_oom_guard199 = _act199 and not HARD`；9382 翻块条件纳入该信号（不再要求 `_autotile_fb`/`_sp_tile_on`）；`tile_min` 对兜底支放宽到 5.0。act199=True 且非单采/非 HARD → 自动 tiled_refine=True, tile_count=6, overlap=128，保 x2.0 倍率。
  2. v1.92 fallback 12185：分块包装条件 `_sp_tile_on or _oom_guard199`，主链翻块仍 OOM 时二次兜底也装分块。
  3. 逃生门：`BSAI_H3_REFINE_WHOLEFRAME_HARD=1` 强制整帧（用户自负 OOM）。
- **静态验证**：py_compile OK；`check_pipeline_recipes`/`check_refine_redraw_chunking` EXIT=0；`check_refine_timing_guards` 6 项 FAIL（v14.383 reserve 闭环/`_probe_ok240`/`_will_tile381` 多行块匹配）经备份 diff 确认为**改动前既存**——本次仅动 9382 条件与 12185 条件，未触及 10600 区域 reserve 闭环。
- **待 GPU 验收**：二采日志应见自动翻 6 块（`Refine 分块二采已启用 n_tiles=6`、tile_count=6/overlap=128），每块 ~118k tokens 健康区。风险：6 块各自独立重构图，潜在横带/重影（level_match 后处理对齐接缝电平）；分块不碰二采时间分块、不降倍率、不改画布朝向。未提交。

### 2026-12-17 22:22 第三轮实机：OOM 已接住，新卡点 PredCache×分块不兼容（已修）
- **兜底生效**：日志见 `v14.157 全帧二采 x2.0 显存不足, 自动启用分块二采(tile_count=6/overlap=128)`、`AMP-PROBE tiled_refine=True tile_count=6 overlap=128`、`Refine 分块二采已启用 n_tiles=6`。6 块全部跑完（step1 每块 ~67s，末块 50s；step2 部分 PredCache CACHE），**未再 OOM**。驻留闭环 16.2→14.4→10.5GB，reserve 11.0GB，free 10.3GB。
- **新崩溃**：第二步采样中途 `The size of tensor a (57340) must match size of tensor b (69172) at dim 0`，二采回退主采样结果。栈：`extender.py:11904 _r_guider.sample` → spatial_tiles 808/775/681/412 → model.py 825 `_run_blocks` → **`bsai_h3_pred_cache.py:177 h + residual`**。
- **根因**：PredCache 残差按整帧 hidden 几何缓存（`residual = h_full - snapshot`，按 uuids+cond 作 stream key，跨 tile 共享）。空间分块下每个 tile 是独立 forward，hidden 几何随 tile 变（57340），与整帧缓存残差（69172）不符，CACHE 命中步 `h + residual` 崩 dim0。整帧一采/整帧二采几何一致，故历史不崩。
- **修复（备份 `bsai_h3_pred_cache.py.bak_20261217_tileCache` / `bsai_h3_spatial_tiles.py.bak_20261217_tileCache`）**：
  1. **tile 段直通（主通道，对齐 TST 先例）**：spatial_tiles 在 tile forward 段内置 builtins 进程级计数器 `_BSAI_PRED_CACHE_TILE_ACTIVE`（+1，finally 复位）；PredCache 钩子入口读到计数 >0 → 直通完整 `original(args)`，不存/不读残差、不推进步间状态（last_sigma/steps），退出分块回整帧时由 sigma 回落判定自动清 stream。
  2. **几何漂移兜底**：CACHE 命中步 `h + residual` 前校验 `residual.shape[0]==h.shape[0]`；不符则丢弃过期残差、连续计数清零、退回 `_full` 完整计算。`_full` 写残差前同样校验 snapshot 几何，不符丢弃快照不写残差。
  3. 自检：`tools/check_pred_cache_tile_skip.py`（10 条，EXIT=0）；`check_tst_tile_skip`(14)/`check_refine_redraw_chunking`(16) 回归 EXIT=0；py_compile OK。
- **待 GPU 验收**：分块二采应跑完两个采样步、出真实二采 latent（不再回退一采）。注意直通后 CACHE 步也跑全 block（无尾部块跳过），峰值激活与已实测跑通的 FULL 步一致，不会更 OOM；代价是分块步略慢。未提交。


## #50 一镜到底段内硬切根治 · 方向A（缩短单段窗口，待 GPU 验收）

- **问题**：一镜到底 12s 单次采样窗口内约 11s 是模型自由行驶区，段内无连续性锚定时整体跳变（段内硬切）。现有 `v14.317` 只是结果层事后检出 → 整段换 seed 重掷最多 2 次兜底，不根治产生。本片 13 段（前 12×12s + 尾段 5.1s），硬切落在 clip0 row56（帧 190，段约 64%）。
- **方向拍板**：用户选 **A 缩短单段窗口**（对齐参考工作流 ~5s 短链）。B 结果层局部锚定、C 生成层约束未采用。
- **落地代码**（`extender.py`，音频网格切分 `_split_lip_audio_by_clips` 调用前，约 21517–21575）：
  - 触发：`one_shot_enabled and clips`，且连 lip_audio；env `BSAI_H3_ONESHOT_SEG_SEC`，**默认 "0" 关闭**（零行为变化，验证通过后再转默认）。
  - 超上限段按 H3 17k+5 帧网格拆 N 短段：`_n=ceil(dur/cap)`，`_raw_total=align(round(dur*FPS))`，末段吸收总帧余数；新段 `deepcopy` 原段，改 `id`（`_split{k}`）/`duration`/`seed_mode=randomize`/`validated=False`；`clip_ref_plans` 按被拆段复制 N 份同步。复用现有 motion-context 衔接链与音频网格切分。
  - 帧数实测（cap=6.0, FPS=24）：12s → 158 帧(6.58s)+141 帧(5.88s)；网格离散残差（拆后略长于原段）由音频端末段吸收缺口兜底。
- **静态验证**：`py_compile` OK；`check_pipeline_recipes` EXIT=0（档位枚举未动）；`check_one_shot_route_rules` 5 项 FAIL（叠化/否定词/逐拍替换/末帧只剩 end）经备份 diff 确认为**改动前既存**——本次仅新增拆分块、零删除、未触碰规则文案。
- **备份**：`extender.py.bak_20261217_oneshotSplit`。
- **待验收**：`BSAI_H3_ONESHOT_SEG_SEC=6.0` 手动渲染，观察段内硬切是否消失、段间接缝是否稳定。已知风险/简化：①段数约翻倍 → 段间 ctx 接缝点增多（段首漂移/叠影需重点看）；②拆出的后半段复制整段 prompt（含前半时间码），未做时间码后移；③未连 lip_audio 的纯画面一镜到底不触发拆分。
- **8183 状态**：21:42:24 二采 OOM 退出（23.24GB allocated / 再要 659.84MiB / free 0；tokens=709,920，120×68），归 #49 线，未在本次处理。

## #52 历史整帧二采回溯（2026-12-17 深夜，里程碑对照）

### 全量历史日志普查（`.log` 二采完成 / 翻块 / OOM）
- `comfyui_8181.diag_20261120_205959.log`：factor=**2.0**，二采完成=1，**翻块=0，OOM=0** —— 唯一一份 2.0x 整帧跑通记录。
- `bsafix2_out`(1.5x 完成/0 翻块)、`gate5.out.prev`(1.5x 完成×2/0 翻块)、`gate3_prev`(1.5x 完成/0 翻块)。
- 当前 8182/8183：翻块=2、OOM=2。

### 历史整帧跑通配置（diag_20261120，11-20）
- 模型 **ModelPatcherDynamic `dynamic=True`**（DynamicVRAM 开启），loaded 10.75GB → v14.427 页出到 **0.00GB**，二采前 free=**22.17GB**。
- tokens=**750,720**（T=92，34×60→68×120，2.0x，4 ref+8 kf）；模型全量 19.5GB；余量 2.67GB。
- v14.435 门控 `free−19.5<6.5` → `_delegate_ok=False`，**保持 dynamic model 交 DynamicVRAM staged 逐层流式**（"跳过手动重驻留"）；sol-attn 4K 稀疏切片（>130k token）。
- 二采 **4 步**，step2 距上步 **277.2s**（流式逐层搬运，非 100–200s；100–200s 是权重整块驻留理想值，24G 装不下 19.5GB 驻留）。成品 std=0.892，闸门 0.990 保留二采。
- 当时 **act199 翻块兜底尚未加入**（v14.199 是 12-15 才写），整帧直接放行流式跑完。

### 当前翻块配置（8182，12-17）
- 启动 bat 带 `--disable-dynamic-vram` → 模型 **ModelPatcher `dyn=False`**（非 dynamic）。
- extender 10392 `if _is_dyn` 走不进，落 10564 **else 非 dynamic 主动重驻留**：`load_models_gpu` 把权重驻留 **16.2GB** → v14.450 封顶 9.5GB，free 10.7GB；二采前 free=**20.88GB**，模型 19.85GB，余量 **1.03GB**。
- act199 判 `1.03<6.5` → 翻 6 块空间分块（token 709,920，120×68，2 步）。

### 决定性差异（启动行 dynamic 开关，非倍率/采样/底模）
三份 H3 bat 的 **生效 main.py 行**（REM 行是备选，不生效）：
- **8181**：`--reserve-vram 4 --disable-fast-disk --disable-mmap ...`（**无** `--disable-dynamic-vram`）→ dynamic 开启，`ModelPatcherDynamic dyn=True`。gate5/bsafix2/11-20 历史跑通全在 8181。
- **8182**：`--reserve-vram 6 --disable-dynamic-vram --disable-mmap ...` → dynamic 关闭，普通 `ModelPatcher dyn=False`（本轮翻块日志）。
- **8183**：同 8182，带 `--disable-dynamic-vram`。

| 项 | 历史 8181 整帧/分段 | 当前 8182 翻块 |
|---|---|---|
| DynamicVRAM | 开启（ModelPatcherDynamic dyn=True）| `--disable-dynamic-vram`（普通 ModelPatcher dyn=False）|
| 二采模型动作 | 页出到 0 → staged 逐层换页 | 主动整块重驻留 16.2GB → 封顶 9.5 |
| 二采前 free | 20.7–22.3GB | 20.88GB |
| 模型全量 | 19.5/19.53GB | 19.85GB |
| tokens | 709k–808k | 709,920 |
| 注意力 | sol-attn 4K 稀疏 | sol-attn 稀疏 |
| 兜底 | 无 act199（11-20）/ act199 翻块（gate5.prev）| act199 翻 6 块 |

### 历史三档实测耗时（8181，dynamic 开启；纠正"整帧 100–200s"预期）
- **整帧流式**（gate5.prev / gate3.prev，801k token，未时间分块）：二采 2 步，**438.6s / 513.7s / 535.0s 每步**（DynamicVRAM 逐层换页，慢）。
- **时间分块二采**（bsafix2，v2.02 切 4–6 段，每块 ~187–236k token）：二采 4 步，**44–53s/步**（极速来源）。
- 11-20 整帧 750k token：4 步，277s/步（流式）。
- 一采整帧（gate5 一采 6 步）：75–127s/步 —— 用户记忆的"100–200s"很可能是一采速度，二采整帧流式历史实测就 277–535s。

### 环境现状（09-15 规避 flag 是否仍必要）
- 当年加 `--disable-dynamic-vram`（09-15）是规避 **ComfyUI 0.35** DynamicVRAM(aimdo)+UniBlockSwap 25GB OOM。
- 当前 ComfyUI **0.49.0**，comfy-aimdo **0.6.2**、comfy-kitchen **0.2.44**、torch 2.11.0+cu130 —— 版本已大幅演进，当年 0.35 的 DynamicVRAM OOM 回归面需实机验证。
- `cli_args.py:344`：去掉该 flag（且无 highvram/novram/gpu-only/cpu）即恢复 `enables_dynamic_vram()`。

### 物理约束（须如实告知用户）
24G + 19.5GB int8 权重下，**整帧与极速不可兼得**：
- 流式整帧（dynamic 路径）：不翻空间块、无横向接缝，但权重逐层过 PCIe 换页，整帧 700k+ token 实测 **277–535s/步**；
- 时间分块（历史极速 44–53s/步）：每块 token 小、换页少，**但时间分块已被全局屏蔽，不可恢复**；
- 部分驻留 + 空间分块：换页少、单步快，但 6 块独立重构有接缝/重影风险。
- 100–200s/步的整帧档需权重整块驻留，19.5GB 在 23.86GB 卡上装不下（驻留后余量 <LoRA+激活 6.5GB）。

### 待拍板方案
- **A 对齐 8182 启动行到 8181（复现历史 dynamic 路径）**：去掉 `--disable-dynamic-vram`，`--reserve-vram 6→4`，加 `--disable-fast-disk`（先备份 bat）。模型回 ModelPatcherDynamic，二采页出→staged 流式整帧；实机盯一采/二采是否复现 0.35 时代 aimdo/UniBlockSwap OOM，可一键改回。注意：时间分块仍屏蔽，整帧流式实测仍是 277–535s/步，不会变 100-200s。
- **B 不动 dynamic，代码层整帧流式兜底**：非 dynamic 分支在 act199 余量不足时不主动整块重驻留，改为页出后交标准按需加载（非 dynamic 无 staged 调度，可能退化成全流式换页，慢）。
- **C 压激活 token 保整帧**：裁剪 ref/kf 条件 latent、上下文帧数，把 2.0x 整帧激活压进 6.5GB 余量。
- **D 降倍率**：2.0→1.4/1.5（1216 基线 1.4x 整帧可跑，token≈343k），出片像素缩水。

### 2026-12-17 深夜 A/B/C 落地（用户拍板"123 都做"，未提交待 GPU 验收）
- **A 启动行对齐 8181（8182.bat）**：生效 main.py 行由 `--reserve-vram 6 --disable-dynamic-vram --disable-mmap …` 改为对齐 8181 `--reserve-vram 4 --disable-fast-disk --disable-mmap …`（去 `--disable-dynamic-vram`），模型回 `ModelPatcherDynamic dyn=True`，走历史页出→staged 流式。备份 `BSAI-Python3.13.12+pytorch2.11+Cu130-8182.bat.bak_20261217_dynamicAlign`；GBK 校验 0 替换符，仅改 ASCII 启动行、未碰中文注释。8183 未动。
- **B 非 dynamic 整帧流式兜底（extender.py）**：10564 非 dynamic 重驻留分支新增 `_skip_init_resident = _act199 and not tiled_refine and not _use_temporal`。命中时：①跳过 `load_models_gpu` 主动整块重驻留（旧路径驻留 ~16.2GB 占满）；②跳过 v14.383 free 闭环与 v14.450 resident 封顶的重驻留调整；模型保持页出，交 ComfyUI 标准按需加载逐层换页（对齐 8181 DynamicVRAM 流式语义）。分块/时间分块路径不受影响。变量全程 `locals().get(…, False)` 兜底。备份 `extender.py.bak_20261217_wholeframeStream`。
- **C 裁剪二采参考块让位激活（extender.py）**：新增 `_ff_trim_ref_image_blocks(conditioning, n)`，把二采 `minimax_refs` 的 image 块保留前 N（slot1 身份主图优先），audio/非图块原样保留；只构造新 list/new_meta，不改写原 meta。调用点在 v14.279 条件几何对齐段后：仅 `_act199 整帧未分块` + env `BSAI_H3_REFINE_MAX_REFS>0` 才触发；**默认 0=不裁，零行为变化**。上下文/motion-context 帧数**不裁**（裁它会丢段间续写锚点，违反真实管线）。
- **静态验证**：py_compile OK；`check_refine_redraw_chunking`(16)/`check_pipeline_recipes`/`check_pred_cache_tile_skip`(10)/`check_tst_tile_skip`(14) 全 EXIT=0；裁剪函数内联单测 PASS（前 N 身份图保留、audio 保留、超量 image 丢弃、n=0 不裁）。
- **待 GPU 验收（8182 重启一条龙）**：①模型清单应为 `ModelPatcherDynamic dyn=True`（不再 dyn=False）；②二采前模型页出到 0、free 回到 22GB 量级，整帧不翻 6 块；③日志见 `v14.59x-ws 非dynamic整帧流式兜底`（若仍落非 dynamic）；④设 `BSAI_H3_REFINE_MAX_REFS=2` 时见 `v14.59x-ref … 裁剪 N 张次要参考图块`；⑤二采两步跑完、出真实二采 latent（配合 #51 PredCache 直通），不回退一采放大底图。
- **风险/预期**：时间分块仍屏蔽，整帧流式实测 277–535s/步，不会变 100–200s；A 若复现 0.35 时代 aimdo/UniBlockSwap OOM，把 bat 生效行改回备份即可。

## 约束（不可违反）
- 只操作 8181；不碰 8183；24G 卡严禁并行双 H3。
- 时间分块全局屏蔽（TEMPORAL_CHUNK_DISABLED=True），未获指令不得恢复。
- 不盲目塞 6 块空间分块；各渲染档定位互不重复。
- 先对齐完美基线参数再调试；验收前不提交、不推 GitHub。
- 模型权重不放 C 盘；临时探针用完即删。

## v14.59x-dyn：dynamic 模型豁免 act199 空间翻块（2026-12-17 23:1x）
- 现象：A 改动后 8182 启动行已对齐 8181（去 `--disable-dynamic-vram`），模型清单已是 `ModelPatcherDynamic dyn=True`，走 DynamicVRAM staged 流式；但 act199 仍按「free−模型全量<6.5GB」判激活余量 0.90GB，自动翻 6 块空间分块（tile_count=6/overlap=128）。用户明确不要空间分块。
- 根因：act199 的 6.5GB 口径假设权重整块驻留；dynamic 模型走 staged 逐层换页、权重不整块常驻，该口径对它不适用。历史 8181 dyn=True 整帧流式 0.84~1.17GB 余量擦线跑完（438~535s/步）。
- 改法（`extender.py` act199 guard 段）：`try: _is_dyn199=bool(model.is_dynamic())`，异常退 False；`_oom_guard199 = _act199 and not hard and not _is_dyn199`。dynamic 豁免主动翻块，交 staged 流式整帧前向；非 dynamic 仍按 act199 翻 6 块。豁免时打 `v14.59x-dyn` 日志。
- 其余空间分块入口在本轮配置下均关闭：方案A token 门（11212，`refine_mem_mode=global` 挡）、global 回退补分块（11430，`_r_global_fallback_tiles` 未置）、v1.92 OOM 兜底（12277，`_sp_tile_on=False` 且 `_oom_guard199=False` → 不装 tiles，退回原始尺寸兜底）。
- 备份：`extender.py.bak_20261217_dynWholeframe`；py_compile OK；check_pipeline_recipes / pred_cache_tile_skip / tst_tile_skip / refine_redraw_chunking / refine_sigma_start 全 EXIT=0。
- 待验收：重启后端加载新代码后，二采日志应出现 `v14.59x-dyn dynamic 模型豁免空间翻块`，`tiled_refine=False tile_count=1`，整帧 staged 流式；核对是否真出二采 latent（不回退一采）、是否 OOM。真 OOM 不翻空间块，走 v1.92 原始尺寸兜底。
- 2026-12-17 23:36：8182 后端已重启（PID 33452，端口 8182），extender 后端加载成功无 Traceback；8182 bat 已补 `BSAI_H3_REFINE_WHOLEFRAME=1` / `AUTOTILE_FALLBACK=0` / `6P2_WHOLEFRAME=1`（备份 `.bak_20261217_wholeframeEnv`）。待前端 Queue 单段实机确认豁免生效。manifest 仅 segments[0] validated（clip_1 已完成），续渲从 clip_2；要复看 clip_1 整帧二采需前端强制重渲首段。
- 注意：整帧流式 709k token 在 24G+19.5GB 权重下偏慢（历史 277~535s/步），整帧与极速不可兼得；时间分块已全局屏蔽不可恢复。

## 2026-12-18 整帧豁免后仍偏柔：对照 079 完美片定位二采力度根因（#57）

- 新成片 `h3_clip_2242_1_1797523611.mp4`（57.5MB，1920×1088，294 帧）：整帧豁免已生效——日志 `v14.59x-dyn 豁免`、`tiled_refine=False tile_count=1`、Sol-Attn 全帧；二采真跑 step2/2（347s/步），latent std=1.029/0.843/0.678，闸门 0.996 保留二采，VAE 真解码 294 帧（57,501,765 字节与 encode 记录一致，非回退一采）。
- 量化：抽帧 lapvar 239–518（健康基线≈394，糊片基线≈14.3），gray_std 50–64，非低清糊片。肉眼：前景正面脸尚可，中远景面部/纹理丢失、人物旁斜向残影线、雪地颗粒粗。**主观偏柔根因 = 二采重绘幅度不足，不是分块/分辨率/模型。**
- 079 完美片（`BSAI_H3_Film_Factory电影工厂-节奏MV-极速渲染4预设.json` + `电影工厂2采极速完美出片日志.txt`）对照：
  - 模式：one_shot=**off(storyboard)**，主档 pipeline=**BSAI 6+2 High/Low-Noise Split**，one_shot_sampling=Single-pass seamless（off 时不生效）。
  - 二采：6+2 一条 8 步 β 曲线 SplitSigmas step=6 切开，一采停切点 σ=0.7207，二采就是低噪尾段续算（同源 ε），`_FF_SPLIT_SIGMA_MODE=True` 豁免内容锁 0.55 夹取与结构闸门；σ0=0.7207，大重绘补细节。二采 latent std=1.078/0.834/0.553；成片 31.9MB。
  - 一采同样 960×544 → 二采 x2.0 → 1920×1088（分辨率与当前相同，排除分辨率）。
- 当前一条龙（2242）：one_shot=**on** + 双采高清(接缝风险) 手动档；one-shot 下外部 pipeline 分派被短路（`extender.py:17703 if _rp_mode and not one_shot_enabled`），6+2 块不触发；二采走独立 β 链路，widget denoise 0.45 → σ0=0.4381，内容锁上限 0.55（env `BSAI_H3_REFINE_DENOISE_MAX`），轻修；一采 960p 模糊末端被当强先验锁死，细节补不回。
- widget 差异（CUR vs PERF）：[63] on one-shot / off storyboard；[65] level_match / 6+2 Split；[66] Dual-pass HD / Single-pass seamless；[17] block_cache True/False；[20] ref_cache True/False；[1][2] 1344×768(实测回 960×544) / 960×544；[27] 0.45/0.45（前端同，0.7207 是后端 6+2 注入）；[28] steps 2/2；[29] factor 2/2。
- 待拍板路径：A 切分镜模式 + 6+2 档（复刻完美片，但一镜到底 xfade 形态改变）；B 保留 one-shot 一镜到底，后端/面板抬二采力度（denoise 0.45→0.55 上限内、steps 2→3；注意普通双采对干净 latent 加噪重绘漂移风险大于 6+2 续算，闸门可能拦截）。注意 6+2 续算机制不能被普通双采抬 denoise 简单复刻。

## 2026-12-18 方向 B 落地：面板抬二采力度（#57）

- 用户拍板 B：保留 one-shot 一镜到底，抬二采力度。改一条龙工作流节点 2242 widget（备份 `.bak_20261218_raiseRefine`；JSON 无 BOM 紧凑单行，写回 separators=(",",":")，节点 128/links 101/clips 13 与备份一致）：
  - [17] block_cache True→False；[20] ref_cache True→False（对齐 079 完美片，缓存复用不再把细节平滑）；
  - [27] refine_denoise 0.45→0.55（= 内容锁上限 `_FF_REFINE_LOCK_DENOISE`，σ0≈0.5427，不触发 `>0.55` 夹取）；[28] refine_steps 2→3；[29] factor 保持 2；[63][65][66] 不动。
- 生效链路核实：one-shot 下保存/基线覆盖段被跳过（`20302/20330 if not one_shot_enabled`），双采高清手动档（`20199`）只强制 refine_enable=True，不覆盖 refine_steps/refine_denoise，面板值直传生效，不会被档位锁回退（pipeline_tunable.json tunable 空，但 one-shot 不进锁定分支）。
- 后端 8182 已重启 PID 7956，extender v14592 加载成功无 Traceback，API OK、22.58GB 空闲、队列空、GPU 1.24GB；整帧 env 在位（WHOLEFRAME=1 / AUTOTILE_FALLBACK=0 / 6P2_WHOLEFRAME=1）。#56 dynamic 豁免仍在。
- 待前端 Queue 验收：二采日志应见 denoise=0.55 / steps=3、σ0≈0.5427、`tiled_refine=False`；核对 latent std、闸门相似度（0.85 兜底防漂移）、成片 lapvar 与中远景面部清晰度。
- 续渲注意：manifest 仅 segments[0] validated（旧 0.45/2 步产物），Queue 后从 clip_2 起用新参数；要在 clip_1 对照新力度，需前端强制重渲首段（或备份后清 manifest segments[0] 标记）。
- 风险：普通双采对干净一采 latent 加噪 55% 重绘，漂移风险高于 6+2 续算；若闸门判相似度<0.85 会回退一采放大底图（仍偏柔但不崩）。3 步不增激活峰值（峰值由 token/帧定），只增耗时。

## 2026-12-18 复核：后端实跑对照（修正"二采幅度不足"初判）

- 当前一条龙后端实跑（`comfyui_8182.log.prev_20261218_backendForce`，5905 版）：
  - `EFFECTIVE-RECIPE`: pipeline=**BSAI level_match** 逐区域接缝对齐；一采 steps=6 euler/beta denoise=1.0；二采 enable=True **steps=2 denoise=0.45** factor=2.0，tiled_refine=False。
  - `[DIAG] refine入口: SPLIT=False prog=False denoise=0.45 sigmas_none=True rp_mode=BSAI level_match`；`SigmaExact σ0=0.4381`，σ表 `[0.4381, 0.2047, 0.0]`；二采成品 latent std=1.031 通道内 0.851 **4x4低通 std=0.673**（另一版 0.678）。
  - `LipSync ... context=39帧`。SemanticBridge 未在实跑日志见到加载记录（磁盘 JSON [56] 选挂权重，实跑是否挂上存疑，待下轮日志核 `semantic_bridge`）。
- 079 完美片后端实跑（完美出片日志）：
  - context=**22帧**（重叠 0.92s）；6+2 SplitSigmas：高噪 6 步 σ 到 0.7207，低噪腿 `[0.7207, 0.4249, 0]` 同源 ε 续算，`_FF_SPLIT_SIGMA_MODE=True` 豁免内容锁/闸门；二采 latent std=1.078/0.834 **低通 0.553**；960×544→x2.0→1920×1088。
- **纠错**：二采 denoise 幅度不是病根。完美片二采是"一采停在半噪切点 σ=0.7207、低噪腿同源续算还原细节"；当前是"一采整条 β 跑到干净 σ=0 后，独立轻加噪 0.45 重绘"。前者承接半噪 ε 断点；后者干净末端被当强先验，二采只能轻微磨平，中远景细节补不回，独立重绘易叠残影/拖影。把 denoise 0.45→0.55/3 步（#57 后端强制点 `extender.py:20208`）仍是同一独立重绘路径，机制上不解决结构性差异，漂移风险更高。
- 主因：one-shot 内置配方块（`20188 if one_shot_enabled`）短路外部 pipeline 分派，6+2 同源续算块（`18465`）不触发；level_match 复用 6+2 采样只在 storyboard 下生效。次因：`context_length` 39（完美 22），运动上下文过长加重前序帧拖尾/残影。
- 路径待拍板：
  - 甲（对齐基线，改动较大）：one-shot 双采高清分支复用 6+2 同源续算——一采 β 曲线截断在切点 σ、注入低噪腿 refine_sigmas、SPLIT=True 豁免闸门；context 39→22。需单段验证 one-shot 尾帧锚点不断链。
  - 乙（当前 #57 方向 B）：保留独立二采，后端强制 3 步/0.55，已落盘待出片对照；机制改善有限。
  - 丙（低风险先对齐）：仅 context→22、关 SemanticBridge，采样链路不动，先出片看残影/拖尾是否减轻。context 对齐**无需改代码**：现成 env 覆盖口 `BSAI_H3_ONESHOT_CONTEXT=22`（`extender.py:17241`，22/5/39/56），8182 启动时注入即可；桥已确认 enable=False 无需动。
- 现场状态（2026-12-18 复核后）：8182 后端 PID 36260 空载 running=0/pending=0；备份 `.bak_20261218_backendForce`。

## 2026-12-18 路径甲落地：one-shot 双采高清复用 6+2 同源续算（#57）

- 用户拍板甲：保留 one-shot 一镜到底形态，在双采高清档对齐 079 完美片 6+2 同源续算；**不做空间分块**；改完不渲染，用户手动出片。
- 改动点：`extender.py` one-shot 内置配方块 `if one_shot_sampling.startswith("双采高清")`（≈20199），替换原独立 β 二采（方向 B 后端强制 3/0.55 已撤）为 6+2 契约：
  - 一采：steps=6 / euler / `scheduler="bsai6plus2_high"` / denoise=1.0 / shift 12·3 —— 吃同一条 8 步 β 曲线 hi 腿，停在切点 σ=0.7207（半噪骨架）。
  - 二采：refine_enable / refine_steps=2 / euler / 3D 放大 x2.0 / align 32；`refine_sigmas=_bsai_6plus2_split(model)[1]`（lo 腿 `[0.7207,0.4249,0]`，余弦加密 2 步）；`refine_denoise=lo[0]`（切点 σ，仅日志/预算口径）；`_FF_SPLIT_SIGMA_MODE=True`；`context_length="22"`。
  - 整帧：`_refine_wholeframe=True / tiled_refine=False / tile_count=1 / tile_overlap=0 / _BSAI_6P2_TILE_FORCE=False`；TST off；`_rp_no_temp_chunk=True`。
- 已核对链路（通用消费点，与 storyboard 无关）：
  - 一采 σ：`_sigmas` 5896 `bsai6plus2_high` 返回 hi 腿；调用点 24086 传 scheduler/steps/denoise。
  - 二采 σ：9794 外接 `refine_sigmas` 非 None → 9808 直送，覆盖内部 beta。
  - 豁免：9084/9091 内容锁夹取与闸门在 SPLIT 下跳过；9846/9882 SPLIT 关时间分块、禁止撤销整段一次。
  - 同源承接：10080 SPLIT 块断点原样承接（不重复逆缩放）+ 同源 ε（env `BSAI_H3_SPLIT_KEEP_EPS` 默认 2）+ 10131 断点归一 std=1.0。
  - 段间续链：`_FF_SEAM_CACHE.prev_video` 回存二采成品（24176 传 sampled、24186 回存）；半噪骨架有 `_half_noise_fallback` 兜底，validated=False 不进合并。
  - 覆盖排查：20336/20364 保存/基线覆盖段 `not one_shot_enabled` 跳过；20443 后无晚于本分支的 scheduler/refine_sigmas/SPLIT 二次赋值。
- 备份：`extender.py.bak_20261218_oneshot6p2`（1554844B，路径甲前）；py_compile EXIT=0。
- 待用户手动出片核对：EFFECTIVE-RECIPE 应见一采 6 步 euler/bsai6plus2_high；REFINE-PARAMS steps=2、denoise≈0.7207；二采入口 `[DIAG] SPLIT=True sigmas_none=False`；日志应出 `v14.532 BSAI6+2: 二采续算(同源 ε...) 承接一采切点 σ=0.7207`；抽帧对照中远景面部/残影线/低通 std（健康≈0.553）。
- 风险待观察：① one-shot 段间锚点取二采成品，半噪骨架不污染下段，但首段→次段承接是否如 6+2 storyboard 顺滑需首段实片确认；② 整帧 1984×1088 二采在 24G 卡的 token/激活压力（#56 dynamic 豁免 act199 翻块仍在）；③ 磁盘工作流面板值未同步（后端分支强制覆盖，面板仅留档）：[8] 仍 39、[27] 0.55、[28] 3、[6] beta，不影响实跑。
- 后端就绪（2026-12-18）：8182 已重启加载新代码，PID 4284 监听，API OK、running=0/pending=0、vram_free 22.58GB；extender backend loaded 无 Traceback；启动日志 `ComfyUI/user/comfyui_8182.out2.log` / `.err2.log`（err2 仅 git 可执行文件既有警告）。8181（PID 25208）未触碰。未 Queue 渲染，交用户手动出片。

## 相关路径
- 插件根：`ComfyUI\custom_nodes\BSAI-ComfyUI-H3-Film-Factory`
- gate5 脚本：`_run_8181_gate5.cmd`（**已于 2026-12-23 删除**，排查收口、口径已内置 `plugin_env_defaults.json`，仅留档此名）；日志：`ComfyUI\user\comfyui_8181_gate5.out.log`（同批删除）
- 工作流副本：`ComfyUI\user\default\workflows\BSAI第084期\...v1.0-5090手动参数.json`（节点 2242；仅 clip_1 enabled）
- 代码符号：delegate 驻留门控 `extender.py:10525`；二采成品自检 `:11970`；空间分块兜底 `:9378`；blob 编码 `motion_context_disk.py:3766`；despeckle `:1799`。

## 2026-12-18 凌晨 接管渲染实录（路径甲实片验收）

### 8181 旧链路判定（模糊，已放弃）
- 8181（PID 25208，旧代码内存）出 clip0 `h3_clip_2242_1_1797529117.mp4` 69.4MB、clip1 `...1797529223.mp4`；旧 Self-Lift 链路：一采 6 步 euler/beta/denoise1.0，二采 steps=3/denoise0.55，SPLIT=False，context=39，960×544→1920×1088。
- 抽帧肉眼复核：中远景五官/纹理丢失，人物裙摆腿部半透明叠边重影，右侧全息屏机器人与文字横向拉丝拖影，雪地砖缝涂抹颗粒粗，皮肤塑料磨皮。**判定模糊不合格**。
- 处置：`/interrupt` 终止后续 CLIP，结束 PID 25208 释放显存；旧两段 mp4 + chain_extender_2242.h3cache/.json/preview 全部归档到 `ComfyUI\bsai_h3_chain_cache\_archive_20261218_blur\`（clips 子目录存旧 mp4），后端 cache 缺失时所有 clips 自动置 validated=False，13 段全新重渲。

### 8182 路径甲实片（clip0 达标）
- 8182（PID 4284，路径甲代码）独占 GPU，一条龙工作流前端 Queue 提交，running=1。
- 日志核对全部命中：一采 6 步 euler/`bsai6plus2_high`/denoise1.0；`v14.401 SplitSigmas one-shot 6+2 续算` β8 步 step=6 切开 hi 停 σ=0.7207；二采 steps=2/denoise=0.7207329869270325，外接 lo 腿 σ=[0.7207,0.6152,0.3604,0.1055,0]（5 段=实跑 4 步），x2.0/align32；context=22；整帧整段 tiled_refine=False/tile=1/时间分块 0 帧；SPLIT=True 豁免内容锁 0.55 夹取与结构闸门；同源 ε 承接切点 0.7207（断点 std=0.991）；DynamicVRAM 流式防 OOM，free 19.6→14.9GB，无 OOM。
- clip0 成片 `h3_clip_2242_1_1797531384.mp4` 35.1MB（旧片 50–69MB），02:16:24 保存。
- 抽帧肉眼复核（2s/6s/10.5s）：人物轮廓干净、无半透明叠边；全息屏机器人三视图线框清晰、无横向拉丝拖影；面部五官自然不塑料；雪地/植物/玻璃纹理正常。**旧片残影/拉丝/叠边基本消除，判定达标可用**。残留：整体偏柔低对比（grayStd≈60.8），远景极小人物面部仍偏小（属远景尺度）。
- 注意：本机抽帧 lapvar 用 `ndimage.laplace(gray)*1000` 口径，数值偏低（clip0 均值 12.1），不可横向套历史 394/14.3 基线；验收以肉眼为准。
- 节奏：一采 6 步 ~25–39s/步；二采 4 步 169–355s/步；VAE decode ~98s；单段约 10–12min。clip1 段间承接正常（头 22 帧从上段尾 latent 延续，凸形渐变锁 keep）。
- clip1 成片 `h3_clip_2242_2_1797533399.mp4` 33.2MB（02:49:59），抽帧 1s/6s/11s 复核达标：近景侧脸五官清晰、背影双人裙摆腿部无叠边重影、全息屏/机器人线框无拉丝、段首承接 clip0 自然无跳变。二采步距随段累积偏慢（217/441/442s，commit 75.7GB/reserved 19.03GB），需盯后续段显存/内存是否恶化 OOM。
- 节奏：单段约 20–23min（一采 6 步 + 二采 4 步 + VAE decode ~85–98s + MP4 encode ~145–214s）。
- clip2 成片 `h3_clip_2242_3_1797535378.mp4` 30.5MB（03:22:58），1s/6s/11s 复核达标：远景背影双人无叠边，白蓝女机器人角色机甲/面部清晰完整，无拉丝拖影。二采步距继续爬升 231/450/451s，commit 78.4GB/reserved 19.22GB（一采前回落到 58.8GB，段间释放正常）。
- clip3 成片 `h3_clip_2242_4_1797537357.mp4` 37.7MB（03:55:57），1s/6s/11s 复核达标：白蓝女机器人+方格羊形机器人角色清晰完整，双人背影无叠边，蓝色发光植物/圆形能量核心/灯带正常，无拉丝。二采 commit 峰值 80.2GB/reserved 19.19GB（安全）。
- clip4（1-based 5）成片 `h3_clip_2242_5_1797539362.mp4` 29.98MB（04:29），1s/6s/11s 复核达标：远景双人干净、女机器人机甲+悬浮圆盘清晰；11s 近景人脸特写五官/睫毛/唇齿/黑发发丝清晰自然，无塑料磨皮糊脸。二采步距 238/460/462s，commit 78.9GB/reserved 19.38GB（安全）。
- clip5（1-based 6）成片 `h3_clip_2242_6_1797541325.mp4` 52.78MB/36.7Mb/s（05:02），12.04s 1920×1088，1s/6s/11s 复核达标：夜景金色灯帘拱门+全息机甲线框+双人/羊机器人背影干净，无叠边拉丝；文件偏大系灯帘串珠+全息数据流高频纹理丰富，非噪点崩坏。二采步距 230/450/450s，commit 77.1GB/reserved 19.09GB（安全）。
- clip6（1-based 7）成片 `h3_clip_2242_7_1797543194.mp4` 29.72MB/20.7Mb/s（05:33），1s/6s/11s 复核达标：高空俯视双人、雪堆旁转向暖光门洞、暖黄竖灯柱长廊，双人与羊机器人背影干净，雪地/灯柱纹理正常，无叠边拉丝。二采步距 213/431/432s，commit 77.1GB/reserved 18.75GB（安全）。
- clip7（1-based 8）成片 `h3_clip_2242_8_1797545221.mp4` 29.06MB/20.2Mb/s（06:07），1s/6s/11s 复核达标：竖灯柱长廊、金色串珠拱门、门口双机器人+悬浮圆盘，双人与机器人背影/机甲清晰，网格地面/全息竖屏正常，无叠边拉丝。二采步距 241/461/465s，commit 78.0GB/reserved 19.31GB（安全）。
- clip8（1-based 9）成片 `h3_clip_2242_9_1797547171.mp4` 26.65MB/18.6Mb/s（06:39），1s/6s/11s 复核达标：俯视双机器人+悬浮圆盘、暖光走廊左侧两站立女机器人、舞台蓝色圆环+橙色竖灯，双人与机器人机甲清晰，网格地面正常，无叠边拉丝。二采步距 225/447/449s，commit 78.2GB/reserved 19.44GB（安全）。
- clip9（1-based 10）成片 `h3_clip_2242_10_1797549117.mp4` 28.72MB/20.0Mb/s（07:12），1s/6s/11s 复核达标：舞台俯视、正面双人开口唱（面部/口型/发丝清晰自然）、右侧双机器人+双悬浮圆盘，背景站立/蹲姿机器人清晰，绿植灯帘正常，无叠边拉丝。二采步距 226/448/448s，commit 78.2GB/reserved 19.38GB（安全）。
- clip10（1-based 11）成片 `h3_clip_2242_11_1797550914.mp4` 35.19MB/24.5Mb/s（07:41），1s/6s/11s 复核达标（断点 std=1.100 未造成劣化）：俯视双圆盘+两机器人、双人牵手暖光拱门、牵手特写背影，羊机器人半透明网格为角色材质设定非叠影，圆盘徽记/绿植/墙面灯带清晰，无叠边拉丝。二采步距 199/418/418s，commit 77.9GB/reserved 18.84GB（安全）。
- clip11（1-based 12）成片 `h3_clip_2242_12_1797552808.mp4` 40.73MB/28.4Mb/s（08:13），1s/6s/11s 复核达标（断点 std=1.168 最高未劣化）：光柱俯视、蓝光点拱门入室、俯视双站立女机器人迎接，主体裙摆腿部干净，机器人机甲/发光关节/绿植花箱清晰，无叠边拉丝；码率偏高系拱门光点+全息竖屏纹理。二采步距 216/437/437s，commit 77.9GB/reserved 19.12GB（安全）。
- clip12（1-based 13，收声段 5.67s）成片 `h3_clip_2242_13_1797553881.mp4` 26.54MB/39.3Mb/s（08:31），1s/5s 复核达标：双人正面行走面部/唇齿/发丝清晰自然，左 LAMB-07 羊机器人+右 UNIT-A7 女机器人机甲完整，金色灯帘/砖墙/玻璃门/地面灯带正常，无叠边拉丝。二采步距 113/169/174s（末段 token 383,520 较小，commit 77.9GB/reserved 12.12GB）。
- **进度 13/13 片段全部达标**。片段出片后队列仅剩节点 7 `BSAIH3FilmFactoryFinalDecode`（终稿无损合并导出，merge_mode=fast 复用预览），pending=0；待终稿完整 mp4 落盘后核对目录与时长。
- 待办：监控 FinalDecode 终稿导出完成；核对 13 段齐全+终稿成片；收尾删监控脚本+状态日志+临时帧目录 `%TEMP%\h3q8181`、`%TEMP%\h3q8182`、`%TEMP%\h3dump`；验收合格前不提交/不推 GitHub。

### 终稿导出完成（2026-12-18 08:39，进程 4284 已退出、8182 停服）
- FinalDecode 无损合并落盘：`output\BSAI_H3_Storyboard.mp4` **439.42MB / 2:31.09 / 1920×1088 / h264 High / 23.92fps / 视频 24.2Mb/s / 音频 aac 32kHz stereo 191kb/s**。
- manifest 实为 **14 段**（index0–13）：前 12 段 311 帧(trim22)、index12 158 帧(trim22)=5.67s 收声段、**index13 39 帧(trim22)=17 帧/0.71s 后端自动补的收尾尾片**（clip14）。`bsai_clips\` 每段有旧时间戳首轮封装版与 1797554374 重封装版（blob 复用，字节一致，内容相同）；clip14 仅一版。
- 终稿抽帧复核：2s/30s/57s/61s/63s/65s/90s/120s/140s/149s 场景、人物、羊/女机器人机甲、灯帘砖墙全息屏均清晰干净，无叠边拉丝；clip14 尾片两帧承接结尾正常。

### 复核更正：clip5（1-based 5，核心装配台段）末段白底人像特写缺陷
- **定位**：终稿约 **58–60s** 窗口；反查落在 clip5 内，约 **9.8s → 12.04s（末段约 2.2s / ~53 帧）**，背景退化为纯白/浅灰，人物变为柳香影@图2 正面白底大特写（含开口/微笑唇形），与全片中庭步道场景脱节。9.5s 仍正常场景，10s 起变白底。
- **对照**：旧版 clip5（1797539362）同位置字节数与新版完全一致（白底帧 1.33–1.36MB vs 正常场景 2.66–2.93MB），证明**首轮一采/二采即生成**，非 FinalDecode 重封装引入。前次 274 行复核把该白底近景误判为"近景人脸特写达标"，背景纯白属场景漂移未识别。
- **画质与缺陷性质**：白底帧本身高清、五官/睫毛/唇齿/发丝清晰，**不是模糊崩坏**；属角色参考图（白底四视图人像）在末段帧的视觉泄漏/混入，场景一致性缺陷。其余 13 段未见同类白底。
- **根因初判（待代码层坐实）**：末段帧参考图锚定/身份图泄漏，需结合 clip5 refs（index4 refs=环形核心/UNIT-A7/柳香如/无头角色卡）与末帧锚点逻辑核查；日志未见末帧泄漏报错、未见 Traceback/OOM。
- **处置选项（待用户验收拍板，未擅自重渲）**：A 单段重渲 clip5（需重启 8182，约 20–25min，换 seed 有新差异风险）；B 裁掉 clip5 末尾白底段（破坏 22 帧 motion-context 接缝，不推荐）；C 保留现状。验收前不提交、不推 GitHub。

### 收尾状态（2026-12-18 重连后复核）
- 全片白底帧扫描（每秒 1 帧，151 帧）：仅 idx 59/60 偏亮低边缘（即 clip5 白底特写），其余帧 mean 45.5–159.6、无 >185 亮帧；109–115 低 lapvar 帧系冷蓝暖橙雾感柔光氛围，人物场景轮廓清晰，非糊片。
- 进程：8182 PID 4284 已退出，8181/8182/8183 端口全部 free；另两个 G 盘 XPU/cuda 实例非本轮对象未触碰。
- 临时清理：已删 `%TEMP%\h3q8181`、`h3q8182`（抽帧/scan/probe/final/scan.py）、`h3q_monitor.ps1`、`h3q_monitor.log`、`h3dump`（历史自检 .pt 残留，575.6MB）；释放约 1.17GB。历史遗留 `h3chk2`(5.3MB)/`h3refgate`(6.8MB)/`h3refdump`/`h3bbknah.xa4` 保留待用户确认是否一并清。
- git：工作区改动未 commit、未推 GitHub；备份 `extender.py.bak_20261218_oneshot6p2` 在位。
- 旧版首轮封装 mp4（时间戳 1797531384…1797553881，13 个）与 1797554374 重封装版同目录并存，blob 复用内容一致，未删除。

### 2026-12-18 复验 clip2（1-based 2）：段首起偏柔、段中段尾偏弱（用户反馈）
- 反馈：`h3_clip_2242_2_1797554374.mp4` 段首开始劣化、段中段尾持续劣化；对照 clip1 已验收"完美"。
- 抽帧肉眼（1/3/5/7/9/11s）：近景侧脸（1/3s）面部/发丝/耳饰清晰，机甲全息线框可辨；中远景双人背影（5/7/9/11s）整体偏柔，右侧两台女机器人机甲偏像素颗粒，地面纹理略糊。无叠边/残影/糊片崩坏。
- 量化（本机 lapvar 口径，相对可比）：c1 全段 lapvar 4730、首3帧 5278/末3帧 3680；c2 全段 4300、首3帧 4114/末3帧 4995。c2 整体边缘能量弱一档，但段内**非单调递减**（后段高值来自灯帘细碎纹理颗粒）。
- 二采 latent 自检对照：
  - clip1（clip=0）：成品 std 0.892 / 整体 0.886 / 通道内 0.776 / 低通 0.631，tokens 709,920。
  - clip2（clip=1）：成品 std 0.906 / 整体 0.889 / 通道内 0.760 / 低通 **0.584**，tokens 750,720。
  - 闸门未回退、真跑二采；低通 0.584 仍在健康区间（079 完美片 0.553），非低通塌陷。
- 配置对照：clip1 refs=5/kf=0；clip2 refs=5/**kf=1**；后续段 refs=4~7/kf=1。二采 keyframe 上限"丢弃头部 7 块只留尾 1 块"为全局行为，非 clip2 独有。**clip2 与 clip1 无系统性参数差异**，偏弱倾向本段 seed/中远景镜头的生成波动（一采 960×544 远景细节量少，二采 x2.0 补有限）。
- 待拍板：A 单段重渲 clip2（换 seed 重试，不保证改善，约 20–25min）；B 先普查 clip3+ 是否普遍偏柔，若普遍再统一调一采分辨率/二采力度（影响全片，需评估 OOM 与一致性）；C 接受现状。未擅自改代码/重渲。

### 2026-12-18 用户逐段复验：clip2 起逐段累积退化，末段最严重（#61）

- 用户反馈链：clip1 完美 → clip2 段首起劣化 → clip3 持续劣化 → clip6 短暂回升仍不够清晰 → clip7 再走弱 → 一路恶化到末段看不下眼。
- 末段实况（clip12/1-based 12，抽帧 1/6/11s）：不是单纯柔化，**脚下地面出现竖向拉丝条纹**，两侧墙面/绿植有横向扫描线与细密噪点残留，整体偏雾低对比；人物/机甲轮廓可辨但细节衰减。
- 全段二采低通 std（健康基线 079=0.553）：seg1 0.631 / 2 0.584 / 3 0.616 / 4 0.625 / 5 0.601 / 6 0.612 / 7 0.607 / 8 0.580 / 9 0.570 / **10 0.513** / 11 0.555 / 12 0.600 / 13 0.605 / 14 0.594。首段最高、后半段（8/9/10）走低，与主观退化趋势吻合；成品/整体 std 全段 0.886–1.044 无塌陷，闸门未回退。
- **079 完美片 vs 当前一条龙 磁盘/实跑对照（节点 2242 widgets）**：

  | 项 | 079 完美片 | 当前一条龙 |
  |---|---|---|
  | 一采分辨率 | 960×544 | 面板 1344×768（实跑回 960×544，待查覆盖点） |
  | context_length | 22 | 面板 39（后端路径甲覆盖 22） |
  | one-shot [63] | **off (storyboard) 独立分段** | **on (one-shot) 续链** |
  | pipeline [65] | BSAI 6+2 Split | BSAI level_match（后端强制 6+2） |
  | 双采档 [66] | Single-pass seamless | Dual-pass HD (seam risk) |
  | 二采 | steps2 / denoise0.45 | 路径甲 steps2 / denoise0.7207 同源续算 |

- **根因坐实（代码点已定位，2026-12-18 复核）**：一采分辨率、context、6+2 配方与 079 对齐，关键差异在 **上下文参考微噪口径**。
  - extender.py:23738/23742：one-shot 模式 `_ctx_noise = 0.0`（上段二采成品 latent **干净、无稀释**复用进下段 conditioning 的 minimax_keyframes）；storyboard（079）模式 `_ctx_noise = 0.05`（注入 5%σ 微噪，打断纯复用累积，模型对段头参考重新采样修复）。
  - 段头锁两分支扰动口径相同（23911 vs 23928，均 8%→20% 凸形），不是差异点。
  - 代码注释 23721–23734 自述：教程方法"给潜空间注入噪声改善后段画质、避免严重劣化，噪声引发采样真实发生、修复画质；纯复用无限长链会累积过度平滑/劣化"。v14.240 为保连续性把 one-shot 微噪关掉，代价正是累积平滑。
  - 链路：上段二采尾 latent → 段头锁 keep 锚进本段头部（23831–23935）+ 零微噪复用进 keyframes 上下文（23763–23766）→ 下段在平滑过的参考上再演化 → 细节逐段被平均，后半段低通 std 走低（seg10 0.513），远景/地面/机甲纹理衰减，末段竖条纹/雾感。079 storyboard 配 0.05 微噪稀释，故不累积。
- **对症修复方向**：
  - **B 最小改动**：one-shot 的 `_ctx_noise` 默认 0.0 → 小值 0.02~0.03，给上下文参考带微噪打断平滑累积，保留段头锁保连续。风险：微噪过大→段间跳帧/重影（v14.240 记录副作用），须小值起步单段 A/B。
  - **A 对齐 079**：切回 storyboard 独立分段，段间不续上段二采 latent；最稳消除累积，但失去一镜到底连续运动，段间可能跳变。
  - **C 先单段对照**：取退化中段（clip7/clip10）单段，分别用零微噪现状与 0.02 微噪重渲抽帧对比，坐实微噪收益再定全片。

### 2026-12-18 02:45 执行 B+C（微噪 0.02 单段对照）
- 备份 `extender.py.bak_20261218_ctxnoise`；one-shot `_ctx_noise` 默认 0.0→0.02（23738/23742），py_compile EXIT=0；env `BSAI_H3_CTX_NOISE` 仍可覆盖。
- 8182 后端 PID 22216 冷启动；前端载入一条龙工作流，点 CLIP7 单段渲染（render-only）。
- 日志确认改动落地：`v14.219 上下文潜空间微噪: clip[6] 8 个 keyframe 注入 0.02σ 噪声`。配方：一采 960×544/6 步 euler/bsai6plus2_high/denoise1.0/shift12-3；二采 steps2/denoise0.7207/factor2.0；context 22；DynamicVRAM 流式（权重 19.5GB 未整块驻留）；时间分块屏蔽、整帧整段。
- 待办：出片后抽帧量化对比旧 clip7（0.0 现状）vs 新 clip7（0.02），看细节/条纹/雾感是否改善、段间是否跳帧；改善且不跳再全片。

#### 对照结果（2026-12-18 11:30，结论：0.02 无效）
- 新 clip7（0.02）自检：成品 std=0.900 / 整体 0.891 / 通道内 0.762 / **低通 0.606**；旧 clip7（0.0）：成品 0.898 / 整体 0.890 / 通道内 0.783 / **低通 0.607**。低通持平（-0.001）。
- 抽帧肉眼（1/6/11s，新旧成对）：画面构图/人物/机位/纹理几乎完全一致，无可见变清晰，也无跳帧/重影。
- 本机 lapvar 量化（相对可比）：sec1 新 64709 vs 旧 64792（-0.13%）；sec6 19070 vs 19075（-0.03%）；sec11 29405 vs 29428（-0.08%）；gstd/对比度三帧完全相同。**差异在噪声级，0.02 未拉回细节**。
- 局限：clip7 承接的 clip1-6 仍是旧 0.0 累积 latent，0.02 只作用于本段 keyframe 注入，累积源头未切断；且 0.02×latent std≈0.018σ 扰动太弱。
- 下一步候选：① 微噪提到 0.05（storyboard 口径）再单段对照，评估跳帧风险；② 方向 A 切 storyboard 独立分段（对齐 079 完美片，最稳消除累积，但失去一镜到底连续运动、段间可能跳变）；③ 全片重渲 0.02（成本高、单段已证剂量不足，不建议）。
- 现状：8182 PID 22216 在线；链路缓存已被 clip7 新 latent 覆盖（snapshot 20261218_112431）；代码改动未提交未推 GitHub；备份 `.bak_20261218_ctxnoise`。
- 段间链代码位置：`_FF_SEAM_CACHE["prev_video"]` 回存上段二采尾 latent（23848，half 存 CPU）；段头锁重采样 2x→1x（23874 trilinear）；二采 keyframe 高清替换取 prev_video 2x 源（9662/9726 上限只留尾 1 块）。
- 待拍板方向：
  - **A 回归 storyboard 独立分段**（对齐 079）：[63] 切 off，段间不续上段二采 latent；最稳消除累积，但失去一镜到底连续运动，段间可能有跳变。
  - **B 保留 one-shot，切断瑕疵累积**：段头锁改用一采干净骨架/高清参考图而非上段二采成品；缩短上下文；加强二采补细节。需逐参数 GPU 调，有漂移/OOM 风险。
  - **C 先单段 A/B 对照**：取 clip2 用 storyboard 模式单段重渲，对比是否消除累积退化，再定全片方案，避免全片返工。
- 约束：验收前不改代码/不重渲/不提交；未恢复空间分块；时间分块仍全局屏蔽。

#### 方向 A 执行（2026-12-18，storyboard 独立分段全片重渲）
- 拍板：切 storyboard 全片重渲；若 A 画质未恢复，回滚 one-shot（一镜到底）继续修改。
- 改动：一条龙工作流 `…v1.1-2027MV赛博跨年一镜到底.json` 节点 2242 `[63] on (one-shot) → off (storyboard)`；备份 `.bak_20261218_storyboard`。其余项未动（[65]=BSAI level_match，[66]=Dual-pass HD，[8]=39，[1][2]=1344×768）。
- 后端分支核对：路径甲 one-shot 6+2 续算块整个包在 `if one_shot_enabled:`（20188）内，off 后不命中；外部 `[65] level_match` 与 `BSAI6+2高低噪采样` 共用 18465 同一块（6 步 euler/bsai6plus2_high/denoise1.0/shift12-3/二采 2 步切点 σ/x2.0 align32/整帧/SPLIT=True），故 [65] 保留即可，采样配方与 079 一致。storyboard 段间承接走渐进锁 keep（23791-23797）+ keyframe 微噪 0.05（23742 非 one-shot 支）。
- 缓存：签名守卫不含 one_shot_mode、6+2 配方两路径相同，旧 validated 段不会自动作废；已归档旧 one-shot 链缓存到 `bsai_h3_chain_cache\_archive_20261218_storyboard_before`（主 h3cache/json/json.bak/preview.mp4/preview.video.mp4/latest.snapshot.h3cache/json，约 3.56GB），强制 13/14 段全量重渲；时间戳 snapshot/preclear 保留。
- 冷启动 8182（新 PID 15692，5090，空闲 24.2GB，队列空）；前端面板 OneShot=Off (shot edit)、OneShotSmp=Single (seamless)、Preset1=6+2 split。
- 待办：盯后端日志确认 ①无「一镜到底旁支模式已启用」；②18465 6+2 块定稿；③storyboard 渐进锁 + 0.05 微噪；全片出片后抽帧 + lapvar 对照旧片，确认段间累积退化（柔化/条纹/雾感）是否消除。若未恢复 → 回滚 one-shot（备份 `.bak_20261218_storyboard` + 归档目录可还原）继续方向 B。

#### 方向 A 首次提交异常：前端内存未吃到磁盘 off（2026-12-18 11:4x）
- 冷启动后面板看似 Off，但首次 Queue 后端日志仍出 `🎬 一镜到底旁支模式已启用`，history 记录 `one_shot_mode=on (one-shot)`、clips=14；已 /interrupt 中止（停在 TE/预检，无有效 latent）。
- **根因**：前端画布恢复的是 localStorage 旧会话草稿（14 段 / on / 某组参数），未从磁盘 v1.1 重载；磁盘 v1.1 是 13 段旧快照。`window.app`/`window.graph` 不可达，/network 不带 body。同工作流 id `cc3215a9…` 另有两个仍为 on 的历史文件（极速渲染4预设 / 预设1-精修版），存在载入歧义。
- history graph（=前端内存快照）与磁盘差异：clips 14 vs 13；第 14 段与第 13 段 prompt+seed+duration 完全相同（seed 8949457754468463，5.1s，纯冗余重复尾段）。

#### 方向 A 落地：API 绕过前端提交 off graph（2026-12-18 12:5x，PID 15692）
- 不再纠结前端载入：取 /history 后端认可的完整 graph（29 节点，节点 2242 inputs 99 项），仅改 `one_shot_mode="off (storyboard)"`；解析 clips_json 去掉重复尾段回 13 段（对齐磁盘/旧片）；其余输入原样保留。
- 与 079 对齐核对：`render_pipeline=BSAI level_match`、`one_shot_sampling=Dual-pass HD (seam risk)`、`first/second_pass_pipeline=Follow render_pipeline (default)`，均与 079 一致；off 后 one_shot_sampling 不参与采样分支。
- POST `/prompt`（client_id=agent-off-storyboard）：prompt_id `4666c993-0e01-4457-9eb7-0350f692ab61`，node_errors=0，running=1。
- 日志坐实 off 生效：无「旁支模式已启用」/提示词纪律日志；CLIP 1–13 共 13 段；`档=BSAI level_match: 采样沿用 6+2 高低噪采样`、`6+2块已置位 SPLIT=True`、EFFECTIVE-RECIPE 一采 steps=6 euler/bsai6plus2_high/denoise1.0/shift12-3，二采 steps=2 denoise=0.720733 factor=2.0 tile=1、整帧、temp_chunk=off；REFINE-PARAMS enable=True（二采保留）。off 后微噪自动回 0.05（23742 非 one-shot 支）、渐进锁 keep 线性渐降（23791-23797）。
- 缓存：主 manifest `chain_extender_2242.json` segments=0、h3cache 11 字节空链，全量重渲；时间戳 snapshot/preclear 仅「恢复按钮」handler 扫描（14788），正常渲染主循环不回退。
- **遗留**：前端画布仍是 on/14 段内存草稿，API 任务与其解耦；后续若在前端再点 Queue 会重新提交 on 版。前端持久化/载入歧义待用户验收后再修。
- 待办：逐段抽帧 + 本机 lapvar/低通 std 对照旧片（旧累积退化：末段竖条纹/雾感、低通 seg10 0.513），确认 storyboard 独立分段是否消除逐段累积退化。

#### 根因实证：加 DEBUG-OS 打印重启坐实（2026-12-18 12:0x）
- 上一轮（PID 15692）API 提交 off 图却执行 on，一度怀疑槽位错位。备份 `extender.py.bak_20261218_debug`，在 17390 后加临时打印 `[DEBUG-OS] kwargs.one_shot_mode / parsed / enabled + shot 相关 keys`，py_compile OK。
- 重启 8182（PID 13500；bat 自愈脚本 Start-Process 引号失败，改为手动复刻 bat env 直启 `python\python.exe -u -s ComfyUI\main.py --port 8182 ...`，env 见 bat 22/26/30-34 行），重新提交 off_graph：日志 `kwargs.one_shot_mode='off (storyboard)' | parsed='off (storyboard)' | enabled=False`，keys=[one_shot_mode, one_shot_clip_duration, render_pipeline, one_shot_sampling, first/second_pass_pipeline, render_pipeline_enable]。**键名归属正确，off 链路工作正常**。
- 上一轮 on 残留疑为前端画布在 API 提交后补提交了旧草稿 on 任务（队列 running 图与实际执行图不一致）；本轮 API 独占提交、前端未介入，enabled=False 稳定。
- 临时调试打印待全片验收后从 `.bak_20261218_debug` 还原删除。

#### 首段实片（clip1，2026-12-18 12:40）
- 成片 `output\bsai_clips\h3_clip_2242_1_1797568810.mp4` 31.25MB / 294 帧 / 1920×1088。
- 二采自检：整体 std 0.902 / 通道内 0.759 / **4x4 低通 0.597**（旧片首段 0.631、079 完美片 0.553，健康区间）。6+2 同源续算 σ0=0.7207、DynamicVRAM 整帧流式 709,920 tokens、Sol-Attn 健康区、dynamic 豁免不翻块、时间分块 0。
- 抽帧 1/6/11s 肉眼：前景面部五官/发丝/耳饰清晰，远景双人背影、雪地、灯串、全息机器人三视图线框正常，无叠边/拉丝/重影，达标（与旧片"完美"首段相当）。
- 关键待验：clip2→末段低通 std 是否保持稳定（旧片后半段跌到 seg10 0.513）；storyboard 渐进锁 + 0.05 微噪是否消除逐段累积。

#### clip2 实片（2026-12-18 13:33）
- 成片 `h3_clip_2242_2_1797572032.mp4` 28.12MB / 1920×1088；二采自检 整体 std 0.960 / 通道内 0.760 / **4x4 低通 0.616**（clip1 0.597，未走低反略升，初步未见逐段平均）。
- 抽帧 1/6/11s：段首/中段/末段双人面部、发丝、耳饰、光环装置、草丛、数据屏正常，无叠边拉丝。

#### 全屏斜向梳条纹排查 + 放大器精度跟随权重修复（2026-12-18 13:4x）
- **现象**：用户反馈 clip2 全屏左上→右下斜条纹（深色头发成组斜向暗纹 + 地面坡面斜向人字纹）。
- **链路定位**：二采 3D latent 放大器 `minimax_h3_latent_upscaler_3d_fp32.pth`（345.28M 参数，原生权重全 fp32）；加载器 `…Upscaler/nodes/minimax_h3_latent_upscaler_3d.py` `load_model(name,device,precision)`，precision 非 fp32 才 `model.to(dtype)` 压半精度。
- **根因代码点**：extender `_ff_upscale_video_latent`（6793 起）旧口径 env `BSAI_H3_UPSCALER_PREC` 默认 **fp16**，把 fp32 权重强压 fp16 跑。代码注释自陈：345M 参数半精度量化误差落成规则网格/交叉网纹，低 denoise 二采抹不掉。fp16 尾数 10 位虽优于 bf16，但 fp32 权重被降精度仍产生定向梳纹。
- **修复（备份 `extender.py.bak_20261218_prec`，py_compile EXIT=0）**：默认改为 `follow`——env 显式指定 fp32/fp16/bf16 按 env；未指定时按权重文件名后缀 `_fp32/_fp16/_bf16` 推断，都不识别默认 fp32；bf16 在 CPU 回退 fp32。打印文案改为「3D 放大器精度: xx (跟随权重原生类型, env=follow)」。本卡 fp32 权重 1317MB vs fp16 659MB，+0.66GB，放大器二采前加载、跑完即清，24G 可承受。
- **缓存坑**：签名守卫（22715）含放大器模型名 `refine_up`，但**不含运行精度**；重启 fp32 后旧 validated 段 render_sig 不变会复用旧 fp16 条纹片。重渲前必须作废旧缓存 segments 0/1（或清主 h3cache/manifest），否则改参不生效。
- **未动**：7269/7317 `half()` 属像素级 REALESR 4K 放大（`upscale_fp16` widget 控制），不在二采 latent 链路；Self-Lift lifter `h3_upscaler_lms_v0.1_fp32` 走 `_prog_enabled` 渐进档，当前 level_match 6+2 未走该路径。
- **待验证**：重启加载新代码 → 作废旧缓存 → 全片重渲，抽帧确认头发/地面斜纹消失；并复核 fp32 放大器不 OOM（二采流式 free ~20.7GB，+0.66GB 余量）。

#### fp32 跟随生效实证（2026-12-18 14:0x，PID 28940，prompt 04a3b85e）
- 停旧 PID 13500；归档旧 fp16 两片缓存到 `_archive_20261218_fp16_stripe`（h3cache/json/bak/latest.snapshot×2/preview×2/134538 快照），主目录留空链全量重渲；8181/8183 未碰。
- 复刻 bat env 直启 `python -u -s ComfyUI\main.py --port 8182 ...`，**不设** `BSAI_H3_UPSCALER_PREC`（走 follow）。DEBUG-OS 仍 enabled=False，off 生效。
- 放大器日志实证：`Loaded upscale model: ...fp32.pth` / `Params 345,280,216 | Precision: fp32` / `3D 放大器精度: fp32 (跟随权重原生类型, env=follow)` / `AMP-PROBE dtypes={torch.float32} params_bytes=1.38GB in_dtype=torch.float32`；fp32 加载 free 20.45→19.01GB 无 OOM，跑完即清。二采 709,920 tokens 整帧流式、Sol-Attn 健康区。
- **另一个半精度点（待定）**：`[BSAI-H3VAE] VideoVAE dtype 对齐: 198 个 fp32 参数已转 torch.float16`。若 fp32 放大器出片后斜纹仍在，下一步排查 VAE dtype 对齐是否参与。
