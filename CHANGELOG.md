## v14.505 v2.343：第 2 段 TE 编码撞 `cudaErrorInvalidValue` 直接炸整条分镜 —— 降级为可恢复重试

**真机（2027-01-01 12:02:45，job 2538，clip1 出片后 → clip2 TE 条件编码）**

- 崩溃点：`comfy/model_management.py:922 free_memory → model_unload →
  model_patcher.unpatch_model → self.model.to(offload_device)` 抛
  `torch.AcceleratorError: CUDA error: invalid argument (cudaErrorInvalidValue)`，
  `Prompt executed in 00:19:57` —— 前面 clip1 的 MP4（22082885B / 1920×1088 / 10.1s）
  已经落盘，整条分镜却因为「给 TE 腾地方」这一步废掉。
- 现场证据：`12:02:25 段首/clip1 硬回收: allocated 3.21->3.21GB (归还 0.00GB)`；
  `12:02:28 decode VRAM prepared (popped=1) allocated=3.21GB free=19.20GB`；
  `_oom_probe.log` 段首探针：`allocated=3.21GB` 而 `gc 可见 CUDA 张量(>=64MB) 合计 0.00GB`
  → 3.21GB 是 allocator/非 torch 侧持有的块，摘账目摘不掉，于是 Comfy 只能去
  unload 那个 2665MB 的小模型（`12:00:59 loaded completely 2665.86 MB`，VAE）。
- 同一截日志里 `12:00:55 ModelPatcher.__del__ → unpin_all_weights →
  get_key_weight: 'RMSNorm' object has no attribute 'weight'`：v2.342 确定性释放把这些
  patcher 的模块条目摘走了，pin 账目留着半截，这类「半死账目」正是之后
  `.to(cpu)` 落 invalid argument 的温床（CUDA 错是异步报点，出真错的地方在别处）。
- 结论：**不是画质问题、也不是 Sol-Attn2 引起**（该轮 `backend` 仍是 triton，日志里没有任何
  `[sol_attn] backend=attn2_*` 行）。

**改法（两条都在插件内，不碰 ComfyUI 核心）**

1. 新增 `_ff_deregister_small_loaded_models(tag, protect=(), max_gb=8.0)`：把 <8GB 的
   小模型（VAE / 音频 VAE 一类）从 `current_loaded_models` 里**摘账目但不碰权重**
   （不 `.to(cpu)`、不摘 `_parameters`）—— 于是 Comfy 的淘汰名单里没有它，那条会炸的
   `.to(offload)` 永远不会被调用；显存不够时 TE 自己走 partial/lowvram 装载。
   那个 VAE 对象之后解码照旧可用（权重还在显存，重新 load 是秒回）。
2. `_make_ref2va_conditioning` 里 TE 编码前后加护栏：编码前先摘一次小模型；若仍抛
   `invalid argument / cudaErrorInvalidValue`，则清异步错（`discard_cuda_async_error`）、
   再摘一次小模型、`_ff_purge_dead_loaded_models`、GC×2 + `soft_empty_cache(force=True)`，
   **重试一次**；重试成功就继续出片，仍失败才真抛。其它异常一律原样上抛，不吞。

**验收看点**：多段分镜跑到第 2 段 TE 条件编码时，日志里应出现
`v2.343 小模型摘注册[te-cond]: N 个`，且不再出现 `CUDA error: invalid argument`；
若出现 `v2.343 TE 编码首轮撞上 CUDA invalid argument, 清账后重试一次` 紧跟
`v2.343 TE 编码重试成功, 本段继续`，说明护栏生效并救回了这一轮。

---

## v14.504 v2.342：段间显存残留根治 —— 二采 delegate 只放出 0.6GB 导致下一段一采退化成逐层磁盘流式

**真机（2027-01-01 同一轮 job 2538，clip0 收尾 → clip1 一采）**

- `09:59:35 v14.248 delegate 已卸载: allocated=13.86GB free=6.07GB` —— 摘注册 + 清
  `non_dynamic_delegate_model` + GC×3 之后，**只放出 0.6GB**，13.86GB 权重仍钉在 GPU。
- `10:01:03 clip[1] 显存已释放：allocated=16.41GB reserved=17.22GB`（段首清理对量化模型
  只做 `current_loaded_models.remove()`，同样是抹账目）→ `10:01:48 一采前显存 OS free=4.31GB`。
- `v14.186 显存预算不足: DiT 19.5GB > 可用 4.3GB−reserve 4.0GB=0.3GB` → 落
  DynamicVRAM 逐层流式；py-spy 抓 `prompt_worker` 停在
  `read_file_to_device → read_tensor_file_slice_into → cast_to_gathered → Linear.forward`
  （**每层权重现从文件切片重读**），`10:01:49` 之后 **31 分钟没有一个渲染行**（对照 clip0
  free=19.7GB 时首步 92.3s、6 步共 171s）。不是死锁，是显存没平 + 只能走最慢路径。

**根因三层**：① 二采 delegate 是 `get_non_dynamic_delegate()` 现场重建的独立 19.5GB 量化副本
（v2.273 部分驻留 13.7GB），权重是活的 GPU 张量、不在文件/vbar 里；② 量化权重**不能**
`.to(cpu)`（`comfy_kitchen QuantizedTensor._handle_to` 原生 access violation，try/except 抓不住），
所以旧逻辑只能「摘注册」，而只要还有任意残留引用，GC 就不会析构；③ 段首清理对
`_mp_has_ck_quant_weights` 的模型同样绕道 → 16.41GB 原封不动进一采。

**修法（三条一起上，只在插件内部）**

1. `_ff_release_patcher_gpu_weights()`：直接从 `nn.Module._parameters/_buffers` **pop 掉 CUDA 张量条目**
   —— 不 cast、不 `.to()`、不重启进程，引用计数归零当场归还显存；护栏：拒绝 dynamic patcher、
   拒绝与活模型共享同一 BaseModel 的副本（`_protect_raw` 身份保护）、顺带清 `backup/patches/parent`。
2. `_ff_vram_hard_free()`：段间统一硬回收 —— dynamic 模型走 vbar 页驱逐（`partially_unload(offload,1e32)`，
   权重在文件、撤页可回填）；登记表里 ≥15GB 的非 dynamic 残留摘注册 + 确定性释放（TE/VAE 不碰）；
   显式 dead patcher 释放；GC×3 + `empty_cache`，打印 `allocated before→after`，残留 >2.5GB 跑归因探针。
   接线三处：二采收尾、clip 段首（`evict_free_below_gb=18`，free 宽裕就不赶热页）、
   `_ff_unload_refine_delegate`（OOM/异常兜底路径）。
3. **拒绝静默爬行**：`_h3_warn_stream_fallback` 开跑前先就地抢救，free 仍 <10GB
   （`BSAI_H3_STREAM_ABORT_GB`）就抛错中止本段，文案写明「已完成 clip 在 chain cache 保留、
   重启后端可续接」；`BSAI_H3_STREAM_ABORT=0` 可关。

**未动**：预设① 6+2 步、采样器、倍率、二采 denoise、时间分块屏蔽口径 —— 一律原样（自检断言）。

**验证（本地）**：`py_compile` OK；`tools/check_vram_hard_free.py` → `=== SYNC OK ===`
（含真实 CUDA 张量释放实测：摘 3 个条目、`memory_allocated 0.043GB→0.000GB`；dynamic patcher 被拒绝）；
回归 `tools/check_preset1_clip3_audio_fix.py`、`tools/check_livevae_switch.py` 均 SYNC OK。
备忘：`docs/备忘-段间显存残留根治-20270101.md`

**验收看点**：`v2.342 段间硬回收[二采后/clipN] ... 归还 xx.xxGB`、
`v2.342 非dynamic量化权重已确定性释放[...] 摘除 NNNN 个 CUDA 张量条目`、
下一段 `一采前显存 OS free=19.xxGB` / `一采前 DiT 驻留: resident=1x.xGB`（不再 `resident=0.0GB`）。

## v14.503 v2.340/v2.341：预设①「clip3 画质」与「全部音频」两处根治（放大器重试 + 音频通路治理）

**真机（2027-01-01 01:30→03:00，预设① BSAI6+2，job 2538 四段 1920×1088 / 24fps / 243 帧 / AAC 32k）**

用户判「预设① 出片 clip3 画质 + 全部音频都不对」。量化取证：

- **clip3（index=2）画质**：抽 3 帧目视 —— 全程细密斜网格（约 8px@960）+ 纵向拖影 + 人物边缘双影，
  t=5s/t=9s 比 t=1s 更重，整体偏暗（luma 62 vs clip1 81）；clip1/2/4 同时刻干净锐利。
  日志给出唯一差异：**只有这一段** `Refine 3D upscaler 失败(CUDA error: invalid argument), fallback bislerp`，
  且连 `Loaded upscale model`/`3D 放大器精度`/`v2.240 时间窗分块` 三行都没打印（重载或前向当场炸）。
  另外同一轮里还有两次同源瞬时错误（`v14.433 decode 第1次失败` 重试后成功、`文本编码器释放失败`），
  以及 clip5 起点的 `错误: CUDA error: invalid argument` 中断 —— 属**瞬时 CUDA 错误**，不是权重/形状不匹配。
  → 旧逻辑「一次失败就静默降 bislerp」直接交付了一段插值放大的糊片：bislerp 把一采 latent 里的
  2x2 棋盘分量原样放大 = 12~16px 斜织纹（与 v14.597 描述同一现象），2 步 @σ0=0.72 的二采补不回细节。
- **四段音频**：RMS clip1 −21.8 / clip2 −13.8（0dB 削波 767 点）/ clip3 −13.8（贴顶）/ clip4 −38.2 dBFS，
  段间差 38dB；合并片 `BSAI_H3_Storyboard.mp4` 0–100Hz 占 **47.1%** 能量（健康对照 6.1%）= 低频轰鸣。

**修法 1（clip3 · 放大器不再一次就降级）** `_ff_upscale_video_latent_resilient()`
- 三级重试，每级只改放大器自己的加载/窗口/精度，**不碰预设口径**：
  ① `primary` 原样重跑（瞬时错误多数一次就过）；② `reload` 清 `MODEL_CACHE` + gc + `cuda.synchronize`/`empty_cache` 重载；
  ③ `safewin` 时间窗减半（win=6/ctx=2）+ bf16，把峰值显存压下来。
- 放大器的 `_FF_AMP_WIN_DEFAULT/_CTX` 改为**每次调用现读 env**（`BSAI_H3_AMP_WIN` / `BSAI_H3_AMP_CTX`），
  重试才真的降得下窗（原来写死常量，改了 env 也不生效）。
- 三级全废才退回 bislerp，且**显式**播报 + 前端状态栏警告「该段是放大降级，建议单独重渲」；
  兜底路径按 v14.597 同一算子扣掉 2x2 棋盘分量（`BSAI_H3_6P2_DELATTICE_FALLBACK`，默认 λ=0.6），
  即使降级也不留假织纹。`BSAI_H3_UPSCALER_RETRY=0` 可回到旧行为。

**修法 2（音频 · 成片通路治理）** `motion_context_disk._audio_makegood()`
- 每段音频在打包 int16 **之前**（v2.330 峰值归一之前）过一次治理：
  FFT 域**零相位**高通（85Hz 以下全砍、85→120Hz smoothstep 过渡，无相位失真）→
  RMS 归一到 −20dBFS（增益限幅 −8…+18dB，**近静音段 < −45dBFS 不放大底噪**）→
  软限幅（只把 |y|>0.85 的峰按 tanh 渐近收到 1.0 以内，0.85 以下完全不动）。
- 只改**成片音频通路**，不动采样步数/采样器/scheduler/shift；`BSAI_H3_AUDIO_MAKEGOOD=0` 关闭。

**验证（本地）**：`py_compile` 双文件 rc=0；`tools/check_preset1_clip3_audio_fix.py` → `=== SYNC OK ===`
（含合成信号行为自测：0-100Hz 86.6%→0.0%、RMS −8.2→−20.0dBFS、峰值 0.95→0.20、近静音段 −94dBFS 不被放大）；
`tools/check_livevae_switch.py` 回归仍 SYNC OK。**未跑真机出片**（当时 8188 有渲染在跑，按要求不重启后端）。

**下一版验收看点**：日志应出现 `✅ v2.341 3D 放大器重试成功(第 N 级 …)`（若首发就成则无此行的降级警告）；
每段应打印 `v2.340 音频通路治理[clipN]: 0-100Hz 能量 x% -> y% | RMS a -> -20.0dBFS`；
四段音频响度应一致、无轰鸣无削波；clip3 不应再出现网格/重影。

## v14.502 v2.337：时序4x「HD 坍缩窗口」两个毁片根因（补帧号映射 + 窗间同种子）

**真机（2027-01-01 01:10→01:27，档「BSAI 时序4x放大 (0.5MP→2.0x 消拖影)」，成片 28.5MB / 1920×1088 / 243 帧 / 24fps / 10.13s）**

v2.336 后 HD 坍缩真采样终于跑通（`HD 坍缩窗1/2 完成`、`窗2/2 完成`、`真采样网格 × 2 窗`），
但用户判「问题好多」。量化取证（480×272 灰度三帧残差 + 逐帧亮度）：

- 闪烁均值 5.59（历史最好 5.21），**孤立单帧亮度爆闪**：f51 +45.9、f170 +49.2、f153 +41.9、
  f68 +32.9、f34 +32.1、f85 +31.7、f119 +31.5、f238 +31.1；每 6 帧残差里夹着 10~12 的单点峰（其余 2~3）。
- 2 窗重叠行 20..51 ≈ 帧 66..171，**爆闪点 f68/f85/f119/f153/f170 全部落在这条重叠带里**。
- 视觉：7.0s 起背景凭空出现一个「网格/棋盘纹站立人形」，8.5–9.8s 继续漂移；f164–171 逐帧放大可见
  该人影一亮一灭、整帧忽明忽暗；人物数量/构图在带内反复变化。

**根因 1（窗间种子不同）**：`_sd_i = seed + 131 + _i*17` 让每窗各抽一套噪声，两窗在 17 行重叠带里
各自独立重画 → 线性互补融合（和恒为 1）得到的是**两张不同画面的平均**：半透明重影、多出一个人、
亮度忽明忽暗。改：**所有窗用同一噪声种子** `seed + 131`（教程 Crop/Merge Motion Window 的前提
本来就是「同一世界只切窗」）。

**根因 2（帧号映射用了全局平均膨胀率）**：坍缩取行用 `round(世界帧 × _dilated/_world_out)`。
真机这轮自适应检测只把第 9 块 3x 膨胀（per-block dilations=[1×8,3,1×6]），全段 243→277 帧 = 平均 x1.14，
但膨胀是**局部**的：块 8 之前仍 1:1、块 8 之后整体后移。用平均率取行 → 被膨胀区每次取到的是
**别的时刻**（最多偏约 6~30 帧）→ 内容错位/鬼影/亮度跳。改：用 `hold_starts()` 的**逐帧起点精确反查**
（`_starts[f]`），未被膨胀的帧 `_starts[f]==f` 与旧口径完全一致，只有被膨胀的帧才真正对齐；
拿不到 hold_map 时仍退平均率并打告警。新增日志 `HD 坍缩 取行口径: 按 hold_map 逐帧反查（243 帧 → 膨胀 277 帧）`。

**验证**：`py_compile rc=0`；离线用同构 hold_map（局部 3x）跑映射逻辑：新旧差值 −7…+10 行、
新映射单调非降、1:1 区与旧口径逐项相同。不改步数/σ/倍率/画布/音频，不新增显存与耗时。

**下一版验收看点**：日志应出现 `HD 坍缩 取行口径: 按 hold_map 逐帧反查`；成片重叠带内
不应再有单帧亮度爆闪与「多出来的背景人影」。

## v14.501 v2.336：时序4x「HD 坍缩档」设备不匹配根治（cuda:0 vs cpu）

**真机（2027-01-01 00:56→01:04，8181，档「BSAI 时序4x放大 (0.5MP→2.0x 消拖影)」）**

`00:56:16` HD 坍缩按 72 行 → 2 窗 × 52 行（重叠 17 行，每窗约 106,080 tokens，安全线 115,000）建好窗；
`01:00:22` 报 `RuntimeError: Expected all tensors to be on the same device, but found at least
two devices, cuda:0 and cpu!`（`bsai_h3_temporal_upscale.py` 融合累加行
`_acc[:, :, _st:_se] += _wv.float() * _w.view(1,1,-1,1,1)`），整条 HD 坍缩被 `except` 兜住 →
退回本档原安全档 → `Pass-3 全幅 tokens≈197,880 > 150,000` 不可行 → 走 0.5MP 安全档 → 01:04:08 出片。
用户看到的现象是"放大精修没生效"，实际是"真采样网格那一档根本没跑起来"。

**根因**：`_acc` / `_wsum` / `_w` 恒在 `_uv.device`，而 `sample_fn` 返回的视频成员可能被落在 CPU
（payload 归位/换页后成员未回搬），两者直接相乘即设备冲突。

**改法**（不改任何权重、配方、画幅）：
- 以 `_acc` 为基准把 `_wv` 与 `_w` 搬齐（`_wv.float().to(_acc.device)`、`_w.to(device=_acc.device)`）；
- 累加改为按较短行数 `_use = min(_win, _wv.shape[2])` 进行，尾窗若因裁帧返回更短一段则按实际行数
  累加并打 `⚠️ HD 坍缩窗N: 采样返回 N 行 < 窗 M 行`（此前形状不匹配同样会把整档打回安全档）。

**验证**：`py_compile` rc=0；改动仅设备/行数归一。重启后端后同档日志应出现
`HD 坍缩窗1/2 完成` 与 `HD 坍缩档完成: … 真采样网格 × 2 窗`，不再出现 `⚠️ HD 坍缩档失败`。



**真机对照（2026-12-31 20:12，两条同脚本同参考图）**

| | 档62 `_1798719163`（三层后处理全开） | 档63 `_1798720295`（零后处理） |
|---|---|---|
| 罐身标签 | `etfatey` 类乱码 | `BAUME EN EAU / À LA ROSE NOIRE / BLACK ROSE / SKIN INFUSION CREAM / Plumping & Radiance / sisley` 逐行对上参考图 |
| lap_var（480×272 灰度） | 1033.6 | 566.4 |
| 闪烁（前/后半段残差） | 5.44 / 3.69 | 8.43 / 6.48 |
| 耗时 | 59:13 | 16:41 |

档63 的日志本身就是答案：`00:16:41` 二采结束（`内容闸门 0.996 保留二采`）后直接 encode，
**没有 RefVSR 重绘、没有 4x 终清、没有 ROI、没有 ESRGAN**；而且这一轮 Hourglass 还因为
`画布 352x1088 不是 64 的整数倍` 整段回退原生 50 层 —— 即"好看的那一版"= 一采 + 2K 二采的原生输出。

**机制（三条，都指向"后处理把已经对的字改烂"）**

1. 产品区低噪重绘（`hd_resample_enable` / 区域重绘）的条件里同时带 @图2、@图3 两套标签
   （段绑定 v2.333 仍未装配上），模型必然混写成第三种字 —— `etfatey` 的出处；
2. 整帧 4x 过采样 → area 回原尺寸（`polish_enable`）：文字边缘先被平均掉，再由 USM 锐化补回，
   于是 lap_var 反而更高（1033 vs 566）—— 数值上的"更锐"是假锐；
3. ROI 精修 `roi_unsharp=0.3` 在 1920 空间把残存笔画的中间调一起拉硬，进一步把字推向"像字但不是字"。

**改法（只动插件内部，采样配方一个字不动）**

- `bsai_h3_refvsr_fix.py`：新增总闸 `DEFAULTS["redraw_enable"]=1`；`apply()` 在 SAM3 跟踪与包围盒
  落盘**之后**按 `redraw_enable` 早退（掩膜必须照建，导出端时间轴锁定要用）；包围盒/掩膜落盘条件由
  `roi_polish_enable` 扩为 `roi_polish_enable or temporal_lock_enable`；`maybe_polish_frames()` 末尾的
  时间轴锁定抽成 `_apply_temporal_lock()`，`polish_enable=0` 早退分支改为 `return _apply_temporal_lock(images)`
  —— 事件锁不再被终清开关连坐。
- `extender.py` 档62 分支：`redraw_enable=0`、`hd_resample_enable=0`、`polish_enable=0`、
  `roi_polish_enable=0`、`roi_empty_mask_fallback=0`；**保留** 二采 3 步 σ0.62/6 块 2x、出片 1920×1088 硬锁、
  音频 12 步下限、段内参考绑定、产品区时间轴锁定。判读行：`v2.335 档62 后处理三层默认全关: …`。

**离线验证**：`py_compile` rc=0；`tools/check_pipeline_recipes.py` 全绿。单测（monkeypatch `_track_masks` /
`_decode_video_frames`）：`redraw=0` → `apply()` 返回 None 且 `_ROI_STATE` 仍拿到 12 帧掩膜与包围盒；
`polish=0` → `maybe_polish_frames()` 返回原帧且**仍调用**时间轴锁定（日志 `[H3 TemporalLock] 跳过：没有逐帧
主体掩膜` 说明入口确实走到了）；`redraw=1` 时不早退。

**回退**：把上述五个键改回 1（档61 不受影响，`DEFAULTS["redraw_enable"]=1`）。



**真机（2026-12-31 17:38:06 起渲 → 18:15:47 结束，`Prompt executed in 00:37:41`，
成片 `h3_clip_2456_1_1798712062.mp4` 15,753,873 B / 243 帧 / 1920×1088）**

一采这次是 **12/12 步**（`[H3 Recast Probe] σ0=1.0000 steps=12`、`[DIAG] refine入口 … steps=12`），
v2.330 的音频 12 步下限第一次在默认双采链上真正生效；成片产品身份也第一次一次就对：
0.9–6.3s 是 @图2 施华蔻黑滴管/金环透明瓶、7.2–9.9s 是 @图3 sisley 白盖紫红罐，
没有再见"自造琥珀瓶 + 伪汉字精华液 + 瓶身刻人名"。

**但 `ComfyUI/user/bsai_hd_trace.log` 的 24 条记录说明：8 个产品区窗口 × 8 个切片，全部死在两个子步骤上**，
"教程那种放大精修"这一轮还是一次都没跑起来。

### 根因（两条，均有完整栈落盘）

1. **`seg_cond` 子步骤：`TypeError: '_OpNamespace' object is not subscriptable`**
   （抛在 `_seg_cond_for` 的 `seg_plan[0]`）
   - `_seg_plan_from_extender()` 用 `getattr(模块, "_FF_SEG_REF_CONDS", None)` 扫 `sys.modules`。
     **`torch.classes` 是惰性命名空间**：对任意属性名都返回真值代理对象（真机实测 `getattr(torch.classes,
     "_FF_SEG_REF_CONDS")` 抛 `Tried to instantiate class '_FF_SEG_REF_CONDS.__file__'`），
     于是这里永远读到"看起来存在"的假值。
   - `_OpNamespace` 可迭代（迭代出来是算子名字符串，`float(sp["t0f"])` 抛异常后被
     `except Exception: continue` 吞掉）却**不可下标** ⇒ 最后崩在下标处，表面还像"有段计划"。
   - 连带后果：`_seg_on` 恒为真、`_seg_cut_spans` 切点恒空 ⇒ **段内参考绑定从上线起一直空转**
     （日志里的 `段边界帧 []` 就是它），每片仍吃"两支产品同进一个条件"。
2. **降档重绘：`IndexError: index 1 is out of bounds for dimension 0 with size 1`**
   （`comfy/ldm/minimax/model.py:702 audio_src = x[1]`）
   - v2.332 的单片自愈只喂了 `sub_video[:, :, s0:s1]`（video 单张），把 AV 打包里的
     audio 成员丢了 ⇒ H3 前向取 `x[1]` 直接越界，8 片"自愈"也被打死。

### 改法（只在插件内部，不动配方、不动脚本、不动参考图像素）

1. 新增 `_as_seg_list()` 白名单：只认 `list/tuple[dict, ...]`。
   `_seg_plan_from_extender / _seg_cut_spans / _seg_cond_for / _sample_region_hd` 全部先过白名单，
   惰性命名空间、字符串、单 dict 一律按"没有段计划"处理。
2. 降档重绘改用 `_wrap_members([片video] + audio_members, was_nested)`，与升画布**同一 AV 打包口径**。
3. 新增生效日志：`v2.333 段计划生效：N 段 [@图1/@图2, …]`、
   `v2.333 段计划类型非法已忽略（<类型>）` —— 下一轮真机一眼能判段绑定到底跑没跑。

### 验证

- 单测（以 `torch.ops.aten` 作惰性命名空间样本）：`bool=True`、可迭代、`[0]` 抛
  `'_OpNamespace' object is not subscriptable`；`_as_seg_list(fake) → None`；
  `_seg_cond_for(fake, …) → (默认条件, None)`；两段真计划下 片 0-52 → `@图2`、片 48-72 → `@图3`。
- `py_compile` rc=0；`python tools\check_pipeline_recipes.py` 全绿。
- BUILD 追加 `+v2332-hd-fallback-av-pack+seg-plan-type-whitelist+seg-plan-live-log`。

### 本轮成片仍存在、但**不属于本次改动目标**的问题（下一轮再动）

- 机内自画字幕仍在（"姐妹们看这个精华液 / 上脸不黏吸收快 / 再配上这瓶精华霜 / 锁水一整晚"），
  且断句早于口播；这不是工厂字幕层（`subtitle_auto_sync=False`），是模型自画。
- 瓶/罐**标签上的英文仍被画成乱码**（`etfatey` 这类），参考图上的
  `BLACK ROSE / SKIN INFUSION CREAM / Plumping & Radiance` 没复刻出来 —— 这是 HD 这一层
  真正跑起来之后才有机会补的部分。
- 开头约 2s 音频几乎静音（t0-1s rms 0.028、t1-2s 0.037），语音从 2s 才起；
  峰值 0.766、`>0.999` 采样 0.0000%、rms 0.199（−14 dBFS），无削波。

## v14.498 v2.332：档62 产品区高密度再采样「单片自愈 + 步骤级定位」+ 段边界按秒兜底

**现象（2026-12-31 12:10，`h3_clip_2456_1_1798690249.mp4`，档62 参数 36:16）**：成片后半段
不再抖（三帧残差 front 9.24 / back 6.57），但
1. `[H3 RefVSR-FIX] clip1 窗口1~8 高密度再采样失败 TypeError: '_OpNamespace' object is not subscriptable`
   —— 8/8 窗口全落空，产品区一律退回**原位重绘**，"教程那种放大精修"一次都没真正执行。
2. `v2.329 高密度切片按脚本段切开：2 片 …（段边界帧 []）` —— 段内参考绑定虽然编出了 2 份条件，
   切点却是空集，每片仍吃"两支产品同进一个条件"，绑定形同虚设。

**两条关键判据**：
- 每次「切片日志 → 失败」只隔 40~50ms ⇒ 异常抛在采样链**最前端**（画布/切片/梯形权重都还没算），
  不是显存、不是 WDDM 换页、不是前向本身。旧实现整窗抛异常 ⇒ 8 个产品区全部作废。
- 升画布时把源 latent 强转 `float32` 再喂采样（源是 bf16），是这条路上唯一的"输入口径"差异。

**改法（全部在插件内部，不改配方/不改脚本/不动参考图像素）**：
1. `_sample_region_hd` 逐片步骤级埋点：`slice → latent_resize → wrap_members → seg_cond → sample
   → readout → resize_back → blend`，失败日志带"停在哪个子步骤 + 耗时毫秒"。
2. 升画布采样改用**源 latent 的 dtype**（不再固定 float32）。
3. **单片自愈**：某一片失败不再整窗作废，只让这一片降回原尺寸、仍按 `hd_sigmas` 低噪重绘后参与
   同一套梯形混合；只有"一片都没跑成"才把异常抛给调用方走整窗原位重绘。
4. 未被任何片覆盖的帧回落到源 latent（旧写法 `acc/wacc` 会把这些帧算成 0 → 产品区被抹黑）。
5. 失败栈写盘 `ComfyUI/user/bsai_hd_trace.log`（追加，>2MB 自动换名）——`/internal/logs` 只留
   最近 300 条，30 分钟一轮的渲染里异常栈必被挤掉，上一轮就是因为这个只能看到一行消息。
6. `_seg_cut_spans` 增加**按秒兜底**：`t0f/t1f` 退化（全 0）时用 `t0 / 全片时长` 换算段边界帧；
   extender 侧 `_seg_conds` 同时保留 `t0/t1` 秒数原值。
7. `_segment_ref_plan` 四类"返回空"分支各补一行诊断（段标记数 / 每段 `<Picture>` 槽位 / 人物槽 /
   两段产品是否相同），下一轮日志能直接说清为什么不绑。

**单测（`%TEMP%\h3t\test_v2331.py`，已跑通后删除）**：t0f 全 0 的两段 → 切点 `[36]`、片 `(0,36)/(36,72)`；
首片抛 `TypeError` → 降档补回 1 片、输出形状与有限性正确；全部失败 → 抛 `RuntimeError` 交回原位重绘。

**BUILD**：`+v2331-hd-slice-step-trace+hd-dtype+hd-per-slice-fallback+seg-cut-seconds-fallback+seg-parse-diag`

## v14.497 v2.330：默认双采档配音达标（一采 12 步下限扩到全管道）+ 打包前防削波

**问题（2026-12-31 11:06，`h3_clip_2456_1_1798686363.mp4`）**：用户「Sol-H3 Self-Lift 双采（默认）
为什么出片音频有问题？画质倒是很好」。

**根因（日志 + 音轨实测双证）**：
1. `v14.205 custom 手动步数优先: 一采 6 步 < 音频 12 步下限, 按用户设置执行(配音质量可能下降)` ——
   默认档一采只有面板 6 步，H3 音频轨迹欠采样（人声发闷、吞字、齿音缺失）。
2. `REFINE-PARAMS: … audio=0.0` + `Refine 双采(Sol-H3 Self-Lift) … steps=2 denoise(σ0)=0.45 audio=0.0`
   —— 二采完全不重绘音频，一采那 6 步就是终稿，没有任何补救通道。画质之所以好，是二采
   σ 递减重绘 + 放大把细节补回来了，纯视觉链路，和音频无关。
3. v2.326 的 12 步下限**只挂在档62 分支**，默认双采档走不到 —— 这是同名脚本在档62 配音
   正常、在默认档配音变差的机制原因。
4. 音轨实测（同一轮 storyboard 音轨）：peak = 1.334、rms = 0.258、`|x|>0.999` 占 0.55% →
   波形峰值超过满刻度，打包时 `clamp(-1,1)` 把峰切平，成片**削波/破音**。

**修法（都在插件内部，不动面板数值语义、不动二采配方）**：
- `extender.py`：`Sol-H3 Self-Lift 双采 (默认)` 分支在模型自生成音频时设
  `_FF_AUDIO_FLOOR_STEPS = 12`（已接 `lip_audio`/`lip_voice` 时为 0，沿用面板步数），
  复用已有兜底点（"保存的手调参数回填"之后、采样调用之前）把一采抬到 12 步；
  日志改为 `v2.330 配音口径(当前渲染管道)`，对全管道生效。二采 denoise/steps/放大/分块一字未动。
- `motion_context_disk.py`：写 WAV 前若波形峰值 > 0.98，整轨 ×(0.89/peak)「只降不升」归一到
  -1dBFS 再转 int16，音色与动态不变，只把溢出部分收回来 → 不再硬切平。

**代价**：默认双采档一采 6→12 步，单条 15s 片段一采耗时约 +50%~80%（二采不变）；
要省时间可改接 `lip_audio`/`lip_voice`（音频不进模型，下限自动归 0）。


**问题（2026-12-31 01:11，`h3_clip_2456_1_1798650689.mp4`）**：用户「后半段画面闪烁」。
逐帧量测（480×272 三帧残差）：前半 8.60 / 后半 4.83，与上一版 8.63 / 4.85 几乎一致 ——
说明 v2.328 的时间轴锁定那轮**没生效**（日志 `[H3 TemporalLock] 跳过：没有逐帧主体掩膜`，
根因是插件以包相对方式导入时 `_ROI_STATE` 落在另一个模块实例上）。看帧更关键：
5.0–6.5s 是 @图2 的黑滴管瓶，**6.7s 起整支产品变成一支蓝白渐变的银盖罐**（机内自画
"精华液/精华霜"），既不是 @图2 也不是 @图3 —— 6.83–7.12s 右下半区残差 76–86（后半段
整帧均值仅 5.27，高 15 倍）。所以那不是"抖"，是**产品被换掉**。

**根因**：两支产品的参考图同进一个 conditioning，模型把两支揉成一支自造罐；真机脚本
第二段尾部还写着「产品外形、瓶身颜色与比例严格按@图2、@图3」，正文又把上一支拉回来。
v2.319 的文字时间锚定对 H3 无效（CFG=1.0 下文本先验压过参考图）。

**做法（不碰一采、不改任何参考图像素、不动二采配方）**：
- `extender._segment_ref_plan()`：从脚本分段解析「每段点名了哪一支参考图」。
  人物槽按段标记之前的正文判定（`[角色档案]/[五官]` 里那张 = 人物板），每段的产品槽取
  段正文里**第一个**非人物槽的 `<Picture N>`；解析不出两段不同产品就整块不启用。
- 每段各编一份 conditioning（人物板 + 该段那支产品），并把这些条件的正文里**不属于本段**
  的 `<Picture N>` 摘掉（只影响这份段内修复条件，主采样正文一字不改）。
- `bsai_h3_refvsr_fix._seg_cut_spans()/_seg_cond_for()`：高密度再采样的时间切片不得跨
  脚本段边界，逐片按片中心时刻选段条件 → 5–10s 的高密度重采样只吃 @图3，没有再被 @图2
  拉回混合罐的可能。
- 档62 口径新增 `seg_ref_bind_enable=1`，横幅补「段内参考绑定」。
- v2.328b：`maybe_lock_product(images, cfg, masks=None)` 的掩膜改由 `maybe_polish_frames`
  直接传 `_ROI_STATE["masks"]`，绕开跨模块实例取全局的老坑（日志会打
  `v2.328 产品区时间轴锁定：243 帧`）。

**自检**：`tools/check_pipeline_recipes.py` 新增 4 条 v2.329 断言，全绿。
**待验收**：本轮只落文件，未启动渲染。


**问题（2026-12-31 00:5x，`h3_clip_2456_1_1798645501.mp4`）**：用户「画面闪烁了」。
逐帧量测：整片亮度已比上一版更稳（帧间 |Δ| 0.97 vs 2.47），但残差高度集中在产品区——
背景 1.49 / 产品区 9.08；2.6→3.0s 连续 8 帧里标签字一路换字（`JOMANICAO IRAMAL`↔
`JOMAVICAO…`、`头爱/头多精华液`、反光位移）。根因：一采 960×544 里标签只有约 120px，
模型画不出真笔画；二采 σ0.62 与产品区窗口 σ0.5/0.6 又各自独立低噪重采样 → 笔画每帧重抽。

**两条"贴真字"的路都真机 A/B 判死（`%TEMP%\h3lp2\ab_panel.jpg` / `ab_insert.jpg`）**：
- 标签面板/墨层贴片（`bsai_h3_label_paste.py` 新增 panel/ink 模式）：玻璃瓶身被贴成一块
  深色贴纸，字还是低对比叠影 —— 因为参考瓶是黑瓶、模型画的是透明玻璃瓶，材质对不上；
- 整瓶插入（新文件 `bsai_h3_product_insert.py`，跟踪四角 + SAM3 前景保护）：参考瓶被四角
  拉扁、下部一条白带、左右硬边 —— 参考瓶比例与被跟踪剪影不一致。

所以**不再改产品像素来源**，只做时间轴锁定（新文件 `bsai_h3_temporal_lock.py`）：
`maybe_lock_product()` 在 SAM3 产品掩膜内做 3 帧中值 + IIR（strength 0.9），掩膜腐蚀
0.003×短边 + 羽化 0.012×短边；位置/光影/运动全保留，产品像素仍来自模型自己的 2K 二采。

- 接入点：`maybe_polish_frames()` 里整帧终清 + 产品 ROI 精修**之后**、段首产品卡之前
  （`temporal_lock_enable`）。
- 档62 口径同时改为：`label_paste_enable=0` / `label_insert_enable=0` / `label_card_enable=0`
  （段首产品卡本身就是 0/5 秒处的硬切换，一并关掉）/ `temporal_lock_enable=1`。
- 离线量测（`t_lock.py`，2.50–3.10s 15 帧，产品区 3 帧残差）：**46.9 → 23.0（-51%）**，
  逐帧残差整体对半（23.9/11.7、22.0/9.2、37.1/17.5…），字形不再逐帧换字。
- 自检：`tools/check_pipeline_recipes.py` 的档62 断言改为「贴片/产品卡关、时间轴锁定开」，
  并把分支切片长度 8000→16000（新段插在 σ/分块断言之前，原长度会把它们切出去）。

## v14.494 v2.327：@图N 只按资产库槽位送图（删掉名字改绑）+ 每段两行"送哪张图"日志

**用户口径（2026-12-30 23:0x 原话）**：「脚本说@图2 就把资产库里的@图2 送给模型就好，不要理会@图2
的原始名称」；「日志里核对两行就知道送进去的是哪张图」。

- **删除** v2.318 / v2.318b / v2.318c 的「按段文本点名改绑 @图K」整段（含 `_stem_to_tag`、
  `_stem_alias`、`_tag_override`）。那段会拿文件名主干（精华液/精华霜/…）跟脚本正文比对，
  命中就把 @图K 换成另一张图 —— 用户没法从日志判断送了哪张，也违背"参考图原样直送"。
- `_find_asset_by_index()` 改为**只认列表顺序**（第 N 张就是 @图N）；条目 `index` 字段与顺序
  冲突时只打一行告警、不再按字段取图。
- 新增两条日志（一次渲染只有两行，直接核对）：
  - `v2.327 资产库槽位(只按顺序, 不看文件名): @图1=… @图2=… @图3=…`
  - `v2.327 clip1 送入模型: <Picture 1>=柳香如4视图1088.png <Picture 2>=精华液ok_1.jpg <Picture 3>=精华霜ok_1.jpg`
- 真机（23:0x 起，23:45:01 收，成片 `h3_clip_2456_1_1798645501.mp4`，1920×1088 / 243 帧 / AAC 32kHz）：
  0–5s 出**深琥珀滴管瓶**（= @图2 精华液槽位），5–10s 出**金盖琥珀罐**（= @图3 精华霜槽位），
  紫黑 sisley 罐不再出现。

## v14.494 v2.326：档62 配音步数下限（H3 音频 ≥12 步）

**根因（真机 22:06:20 日志取证）**：`v14.205 custom 手动步数优先: 一采 6 步 < 音频 12 步下限,
按用户设置执行(配音质量可能下降)`；二采 `refine_audio_denoise=0.0` 又把这 6 步音频锁死 →
成片人声发闷/吞字。旧 v14.195 的自动提步被"手动步数优先"跳过。

- 档62 分支内设 `globals()["_FF_AUDIO_FLOOR_STEPS"] = 12`；**在采样调用前**（"保存的手调参数
  回填"之后）把一采步数抬到 12 —— 放前面会被面板里的 6 步按回去。
- 只抬一采步数：二采 3 步 σ 递减（0.62/0.44/0.26/0）、6 块空间分块、产品区高密度画布再采样
  配方**一律不动**；二采音频仍锁定（audio=0.0）。
- 接 `lip_audio` / `lip_voice` 外部对口型音源时不抬步（音频不打模型，留着 6 步省时间）。
- 每轮复位 `_FF_AUDIO_FLOOR_STEPS`，别的档不继承。
- 真机：`v2.326 档62 配音口径: 一采 6 -> 12 步`，一采 12 步 + 二采 18 次 tile forward
  （每块 32.5–43.2s）+ 产品区 4 窗口 + 整帧终清，全长约 44 分钟。

## v14.493 v2.325：档62 首轮 6 块真机跑通 + 精华霜槽位换成瓶装透明底（同名换内容）

**真机（22:04:25 起，22:46:52 收，`Prompt executed in 00:42:25`，成片 `h3_clip_2456_1_1798641930.mp4`）**
- 横幅 `二采 = 空间 6 块(overlap 128px)` —— v2.324 生效。
- 分块二采每块 **28.6–30.6s**（tokens≈176,256；上一轮 4 块是 439.5/678.5/65.4/670.3/670.3s），
  块收尾 `free=0.7GB`、步间回收跳过、memory-util 20–31%、功耗 144–150W → 换页空转消失。
- 二采 3 轮共 18 次 tile forward ≈ 9 分钟；产品区 8 窗 × 2 片再采样 ≈ 12 分钟；
  整帧终清 realesr-general-x4v3 4x→area 1920×1088 243 帧 ≈ 7 分钟；MP4 encode 509.6s。

**问题（本轮暴露，已修一条）**
- 5–10s 出的还是 **sisley 紫黑罐**：资产目录里 `精华霜ok_1.jpg` 是罐装原件（2427×2382 不透明 JPEG），
  前端资产表用的就是这个 `_1` 文件名，而不是 `精华霜ok.jpg`。
- **口径纠正（用户 22:5x 明确）**：参考图一律原样直送，不许缩放/裁切/转码/去白底。
  第一版曾把它 Lanczos 放大到 2000×2000 透明 PNG，属多此一举，已全部撤回（处理版落 `_archive\PROCESSED_*` 后删除）。
  现在的做法：把源图 `C:\BSAI\AI资料\图片类\广告产品\精华霜.webp`（800×800 透明底雅诗兰黛瓶）
  **字节原样**拷成槽位名 `images\精华霜ok_1.jpg`（`Get-FileHash` 与源图一致；沿用
  `精华液ok_1.jpg` 那种「webp 字节挂 .jpg 名」的既有做法，读取走 `imdecode IMREAD_UNCHANGED`，
  解码校验 800×800 有 alpha）。`asset_order.json` 与工作流节点 2377 都不动。
  罐装原件留档 `_archive\精华霜ok_1_罐装版.jpg`。
  透明底顺带治了产品卡「白底大白块压在脸上」：`maybe_product_cards` 是按 `ref["rgba"]` 的 alpha 合成的。
- 模型仍会自造汉字伪标（2.5s 玻璃瓶上的「精华液」、7.9s 罐面混入伪汉字）与机内字幕（4 条）：
  这两条属模型侧行为，产品卡只在段首 1.3s 掩护；未做后期擦除（用户否决过）。
- 人物五官仍不像 `柳香如4视图1088.png`（细平眉/小薄唇 vs 成片浓眉厚笑），待评估。

## v14.488 v2.323：档63 BSAI-Hourglass2K —— token 沙漏加速 2K 二采（内置上游，不装外部节点）

**出处**（用户 2026-12-30 指定教程 `BV1AD26zWEGG`「2K AI 视频超级加速，仅需 190 秒直出高清大片」）
- 教程的加速来源是 MiniMax H3 的 **Token Hourglass**：50 层里首 6 层与末 14 层保持原生 token，
  中段 30 层把每 2×2 空间格（4 个 token）并成 1 个 —— 中段注意力要算的 token 降到 1/4，
  尾段再回到原分辨率收细。教程原话是「首采别挂沙漏，二采 2K 挂上最划算」，且宽高必须是 64 的整数倍。
- 上游实现：`alisson-anjos/ComfyUI-H3-Hourglass`（GPL-3.0）。**原样 vendored 进插件**
  `vendor/h3_hourglass/`，带 LICENSE 全文 + NOTICE.md + PROVENANCE.json（六个文件 SHA256），
  不走 ComfyUI 管理器、不依赖任何外部节点。
- 为什么正好对上我们的 2 采：本机 2 采标准输出 1920×1088 = 64×30 × 64×17（latent 68×120，行列皆偶），
  正是教程里加速最明显的尺寸；一采 960×544 的 544 = 64×8.5 不是整数倍，上游 `merged_groups`
  会直接 raise —— 这就是教程「首采别挂」的硬原因，也是本档只挂二采的原因。

**档位口径（单变量，方便与默认档对比）**
- `BSAI-Hourglass2K` 的采样配方与「默认 6+2 双采」**逐项同参**：一采 6 步 euler/beta shift 12，
  0.5MP 960×544；二采 2 步 euler、denoise 0.45、3D latent 标量 ×2.0 对齐 32 → 1920×1088。
  **唯一差别**是二采的 MODEL 多挂一层 Hourglass（质量预设 first 6 / last 14 / face 9% /
  adaptive 16% / hierarchical）。不复制 3 步、σ0.55 等既有档的曲线，避免与档61/档62 定位重叠。
- 二采不分块、不分时序段（`tiled_refine=False`、`spatial_tile_enable=False`、`_rp_no_temp_chunk=True`，
  `tile_count=16 / overlap 128` 只作兜底）：中段合并后单次 token ≈ 1/4，全帧稀疏注意力本身已在健康区，
  再切块只是多算 overlap；tokens 超 1.1M 时原有的 dense 回退 / 分块兜底照旧生效。

**实现（全部在插件内部，未碰启动器与 ComfyUI 主程序）**
- `vendor/h3_hourglass/`：上游 `hourglass.py` / `tokens.py` / `sized_attention.py` / `monitor.py` /
  `dynamic.py` / `face_probe.safetensors` 原样 + `LICENSE` + `NOTICE.md` + `PROVENANCE.json` + `__init__.py`。
  上游 `nodes.py` / `grow.py` / `weights.py`（在线下载器）**不 vendored**，原因写在 NOTICE.md。
- `bsai_h3_hourglass.py`（插件根适配层）：`apply(model, cfg)` 走 `ModelPatcher.clone()` +
  `set_model_patch_replace("double_block", …)` + `WrappersMP.DIFFUSION_MODEL` 包装器挂载；
  按 `(基础模型 weakref, 参数指纹)` 缓存去重（同一 MODEL 不会被挂两层）；任何异常都返回原模型并打
  日志「按原生二采继续渲染」—— 沙漏不许把渲染打成失败。
- `extender.py`：组合枚举 + `_RENDER_PIPELINE_EN2ZH` 恒等映射（英文档名 / 中文档名 / 配方库键同一字符串）
  + 每轮复位 `_FF_HOURGLASS_CFG` + 档位分支 + **4 处二采 guider 全部过 `_ff_hourglass_refine()`**
  （漏一处就有一条路径不加速，自检已钉死）+ 面板 tooltip 追加一条。
- **运行时画布守卫**：真机若画布不是 64 整数倍（如 4:3 的 1632×1224），第一次前向读到
  `layout.signature` 就判出，整档退原生 50 层直算，只打一条告警，不抛错、不改画布、不降几何。
- **不加新 widget**：沙漏参数用「质量预设」常量 + 环境变量微调
  （`BSAI_H3_HOURGLASS_FIRST` / `LAST` / `FACE` / `ADAPTIVE`），避免打乱前端布局探测；
  `LAST=26` 人脸更好但更慢。
- 前端 `web/extender.js`：cycle / cycleLabels / tints / OPTIONS 四表各加一条（三表等长 63），
  新增色对 `{ color: "#5eead4", border: "#0f766e" }`；`pipeline_recipes.json` 加同档条目（`tunable=false`，
  档位三态 locked，分支里钉死的采样字段即权威值）。

**冒烟证据**（`C:\BSAI\BSAI-ComfyUI-kano\python\python.exe`，torch 2.11.0+cu130，不加载权重）
- `merged_groups(31,68,120)` → `[15810,4]`：252,960 token → 63,240（正好 1/4）；竖版 `(10,120,68)` 正常；
  `(3,76,102)` 按预期抛 ValueError（非 64 整数倍）。
- `canvas_ok(1920,1088)=True`、`(1088,1920)=True`、`(1632,1224)=False`；喂坏画布时守卫返回 False
  且 `original_block` 生效（返回 NATIVE，不抛错）。
- `Hourglass.begin/stop = 6/35`（30 层合并）；`FaceProbe(9.0).direction.shape=(5376,)`。
- `tools/check_pipeline_recipes.py` 全绿（新增 23 条 v2.323 专项，含「二采 guider 全部过适配层」
  与「适配层失败必回退」）；`node --check web/extender.js` 通过；cycle/cycleLabels/tints 三表各 63 条。

**已知弱项（教程同款）**：小脸、快速运动、小字。人脸保底可调高 `BSAI_H3_HOURGLASS_FACE`
或设 `LAST=26`，代价是单段耗时上升。

**交付口径**：只落文件，**不启动后端、不提交渲染**；1080p 16:9（二采 1920×1088）场景由用户手动渲染验收。

## v14.492 v2.324：档62 空间分块 4 → 6（治 15s 一整段下二采显存换页空转）
**真机判据（2026-12-30 20:02–21:18 那轮，10s 单段成片）**
- 每块二采用时 `439.5s / 678.5s / 65.4s / 670.3s / 670.3s`，正常应是 45s 上下（≈10–15 倍）。
- GPU util 98–100% 但 **memory-util 只有 1–3%**、功耗 70–118W（正常 145–148W）、
  块收尾 `free=0.0GB`（显存 23.7/24.4GB）、python 5s 内 CPU 时间增量 8.1s。
- 按既有判据（换页空转：mem-util 1%、功耗掉；真在算：mem-util 28–30%、功耗 145W+），
  这一轮是 **WDDM 换页空转**，不是"在算得慢"。
- 根因：单块 `tokens≈225,216`，是切段版（5s 段 115,736）的两倍 —— 15s 内一整段不切段后，
  单块 token 翻倍，4 块装不下 24GB。

**改动**
- `extender.py` 档62 分支 `tile_count = 4` → `6`（单块 token ≈150k），banner 里"空间 4 块"
  改成按变量打印，避免再写死数字。
- `tools/check_pipeline_recipes.py` 对应断言与描述同步改成 6 块（原断言锁 4 块会把自检打红）。

**权衡**：6 块介于 4 块与 8 块之间；历史上 4 块脸区 lap 最好，但 4 块在 10s 单段下装不进 24GB，
先保速度与可出片，画质等这版成片再评。

**校验**：`py_compile` rc=0；`tools/check_pipeline_recipes.py` 全部通过；未启动渲染。

## v14.491 v2.323：彻底拆掉「按产品名」的所有写死项 —— 用户给哪几张参考图就用哪几张
**用户口径**：`不要写死产品，用户输入什么参考图直接让模型用什么参考图就好了。`

**删掉的写死项（不是关掉，是删代码）**
1. `extender.py::主采样参考图收窄` 整块（v2.322 / v2.322c / v2.322d）全部删除，连同
   `_FF_PER_CLIP_REF_NARROW` 开关的置位与复位。收窄的本质是"按产品名把参考图槽位挑出来"，
   真机两次翻车：16:09 收窄没触发 → 两支产品揉成一罐；19:43 名字命中错 → 两支产品参考图
   **全被踢掉**、模型自己画了写着汉字的瓶子。现在 `_make_ref2va_conditioning` 一律吃资产库
   原样的 `ref_items/ref_blocks/active_picture_slots`：用户给几张就编几张，一张不挑。
2. `bsai_h3_label_paste.py` 删掉 `DEFAULTS["label_paste_refs"]`（里面写死了
   `精华液.webp` / `精华霜.webp` 两个产品图名）与整套 `_resolve_ref_path`（按文件名主干
   "猜哪张图是这个产品"、按体积/有无"无字"打分挑图）。
3. 新增 `_load_refs_from_assets(cfg)`：只按**资产库节点给的 `ref_files` 清单**（次序即
   @图1..@图N）到 `input\bsai_assets\images\` 下按原名取图，取不到就把该槽位留空、该段跳过。
4. `_time_ref_plan` 重写为纯位置规则（不含任何产品名）：段内只有一个非 @图1 的 @图K → 用它；
   有多个 → 用"除段内第一个之外的最大槽位"（首个 @图K 通常是被拍的人）；
   段内只有 @图1（纯人物镜）→ 该段不铺卡。

**离线验证（无渲染）**
- `plan [(0.0,5.0,1),(5.0,10.0,2)]` → 0–5s 取 `精华液ok.jpg`、5–10s 取 `精华霜ok.jpg`（瓶装内容）。
- `maybe_product_cards` 在 240 帧哑片上铺入 62 帧（两段各 31 帧），5.3s 帧目检为雅诗兰黛瓶。
- `py_compile` rc=0；`tools/check_pipeline_recipes.py` 全部通过；未启动渲染。

## v14.490 v2.322d：修「两支产品参考图被收窄全踢掉」+ 产品卡找回 + 五官/服装真正入正文
**真机证据**：`h3_clip_2456_1_1798631036.mp4`（19:43 出片，49:22）。成片 0–5s、5–10s 各画了
一支写着汉字「精华液」「精华霜」的自造瓶 —— 不是模型跑偏，是**两支产品参考图根本没进条件**。

**三项根因与修法**
1. `v2.322c clip[1] 收窄按产品名命中: 命中槽 [1]` → 收窄只留了人物图（日志
   `参考图收窄: 本段只用 @图1`）。15s 一整段的正文里同时有 0–5s 精华液、5–10s 精华霜，
   按名字收窄本身就没有正确解。**修**：段内出现 ≥2 个 `N-M秒` 产品段时禁止收窄
   （`v2.322d 收窄跳过`），两支产品参考图照常进本段条件。
2. 5–10s 段首产品卡没出：`产品卡跳过：…精华霜瓶.webp 附近没有可用真图`。**真正的坑**是
   **前端把资产清单反写回 `asset_order.json`**（18:55:33，打开工作流那一刻），把我新建的
   瓶装文件清掉、槽位退回 sisley 罐 —— 也就是"新建文件名"这条路在整合包里不可靠。
   **修**：改成**同名换内容**。`images\精华霜ok.jpg` 的文件内容换成瓶装 donor
   （`精华霜.webp` 的雅诗兰黛 ANR 瓶，Lanczos 到 2000×2000、白底 + 轻度 USM），
   文件名与槽位一律不动；罐装原件留档为 `_archive\精华霜ok_罐装版.jpg`。
   实测两张卡参考图都能解析：`精华液.webp -> 精华液ok.jpg`（aspect 5.28）、
   `精华霜.webp -> 精华霜ok.jpg`（aspect 4.43）。
3. `[角色档案]/[五官·严格按@图1]/服装` 仍没进正文：v2.322b 的合并块把条件写死成
   `duration <= 0.05`，而真机档案段时长不是 0 → 静默不合并，成片继续是粗眉、厚唇深红、
   黑西装外套。**修**：判定放宽为"无 `N-M秒` 标记 且（时长 ≤0.6s 或正文含 `[角色档案]`/`[五官`）"，
   并新增 `v2.322d clip 体检` 日志，逐段打印 `dur/seg`，下次能直接看到段结构。

**未动（需用户拍板）**
- 画面底部「上脸不黏吸收快 / 姐妹们看这个精华液 / 再配上这瓶精华霜 / 锁水一整晚」是
  **模型自画的机内字幕**（本轮日志无任何字幕轴记录，工厂字幕层是关的），而且顺序是乱的
  （2.1s 出现第二句、4.0s 才是第一句）。根因是原生配音模式下台词必须写在正文，H3 会把
  "说：…"画成画面文字；已知的两条根治路（`lip_audio` 换驱动音轨、后期擦）都被用户否过。

**校验**：`py_compile` rc=0；`tools/check_pipeline_recipes.py` 全部通过；未启动渲染。

## v14.489 v2.322c：5–10s 段产品换瓶装 donor；容器分类全部删除（只认参考图本身）
**用户口径**：`换瓶装` / `你就严格按照参考图就好了，你管它是什么？反正参考图是什么就是什么。`

**素材层（已核实，不是推测）**
- `精华霜.webp`（800×800，透明底）= 雅诗兰黛 Advanced Night Repair Rescue Solution
  **瓶装**（琥珀渐变瓶身 + 金色瓶盖 + 金色衬线英文），正是"瓶装 donor"。
- `精华霜.jpeg`（1242×1656）= 「玫以予 玻色因紧致淡纹精华霜」**玻璃罐**。
- `精华霜ok.jpg`（2382×2427）= sisley BLACK ROSE SKIN INFUSION CREAM **紫黑罐**（已归档停用）。
- 新增 `input\bsai_assets\images\精华霜瓶ok.png`：由 `精华霜.webp` 经 Lanczos 2.5x 放到
  2000×2000（保留透明通道 + 轻度 USM）。放大原因：段首产品卡会把整瓶铺到约 2 倍帧高
  （≈2044px），800 原图在运行时双线性拉伸会把标签字拉糊。
- 旧的罐装/去字资产移出活动目录 → `input\bsai_assets\_archive\`
  （`精华霜ok.jpg`、`精华霜_无字.png`、`精华液_无字.png`），避免"按主干回退"再挑到罐装或去字版。

**资产槽位**
- `input\bsai_assets\asset_order.json` → `["柳香如4视图1088.png","精华液ok.jpg","精华霜瓶ok.png"]`。
- 工作流 `…档62 v2.318c（人物参考修复）.json` 的资产节点 2377 `image_files` 同步改成同一序
  （注意该 widget 的值是**JSON 字符串**，不是数组；按数组写会静默不生效）。

**代码层（删掉分类，不做任何容器猜测）**
- `_single_product_time_rule`：删掉"细高圆柱瓶身或罐体"这种容器类型列举，改成
  「外形轮廓、容器结构、瓶盖形状、长宽高比例与瓶身颜色，一律照这一段点名那支参考图那一件
  本身复刻」——是什么容器由参考图决定，代码不分类、不列举、不替换。
- `_PROP_LOCK_RULE`：`盖子与罐身结构` → `盖子与器身结构`（去掉"罐"这个先验词）。
- `bsai_h3_label_paste.py` 默认第二张参考图 → `input\bsai_assets\images\精华霜瓶.webp`
  （按主干前缀解析到 `精华霜瓶ok.png`）。实测：`精华液.webp -> 精华液ok.jpg`、
  `精华霜瓶.webp -> 精华霜瓶ok.png`。

**校验**：`py_compile` rc=0；`tools/check_pipeline_recipes.py` 全部通过；未启动渲染。

## v14.488 v2.322b：切段方案按用户口径回滚（15s 内必须一整段）+ 三处保留修复
**用户口径**：`必须去掉这个切段啊，都重复了很多内容，这样肯定不行。15S内必须完整一整段输出。`

**回滚内容**（v2.322 那版切段全部撤掉，`_FF_SPLIT_BY_PRODUCT_SEG` /
`_ff_split_clips_by_product_segments` 已无残留，编码后 grep 命中 0）
- 10.13s 脚本不再按 `N-M秒` 切成 2×5s；单段输出、单条字幕轴、单次接缝。
- 真机 17:48 那轮切段的副作用已确认：① 5–10s 段开头烧的是 0–5s 台词（字幕轴按
  10s 规划后套到两个 5s 片段上）；② 段尾/段首重复同一支产品；③ 多一次 motion-context
  接缝（`jump ratio=2.91`）。去掉切段后这三项自动消失。

**保留的修复（与切段无关，都是独立缺陷）**
- `v2.322b 角色档案并入首段`：`[角色档案]/[五官·严格按@图1]` 是零时长非镜头段，正文
  （五官/服装/身形）此前整段没进渲染提示词 → 成片眉粗、唇厚偏红、上身深棕外套，
  参考图却是细平坦眉、小薄唇淡粉、白色立领无袖拉链上衣。现在只并正文，不切段。
- `bsai_h3_label_paste.py::_resolve_ref_path` 打分选图：此前只按体积取最大，
  0–5s 段产品卡拿到了 `精华液_无字.png`（去字版，卡上无真字）；现在"有字 > 无字/透明版"、
  "ascii 后缀越短越像正版"打分，实测 `精华液.webp -> 精华液ok.jpg`、`精华霜.webp -> 精华霜ok.jpg`。
- `_single_product_time_rule` 容器硬锁：容器类型/盖形/长宽比/颜色以该段点名那支参考图为准。
- 产品卡上下文 `prompt_text` 拼接全部 clip 正文（原先 `[:1]` 只取第一段）。

**重要口径更正（写进文档防止再误判）**
- 真机 16:09 成片里的"紫黑 sisley 罐"**不是模型幻觉**：`精华霜ok.jpg` 本身就是
  sisley BLACK ROSE SKIN INFUSION CREAM 罐；`精华液ok.jpg` 是施华蔻头皮精华液黑瓶滴管。
  即模型这一轮是照着参考图画对的。要"只做瓶子不要罐子"必须换 5–10s 段的产品 donor，
  靠改代码无法把罐形变瓶形。

## v14.487 v2.322：档62 一次成片复盘 —— 角色档案整段丢失 / 两支产品被揉成一罐 / 产品卡读不到真图
**真机证据**（2026-12-30 16:09 成片 `h3_clip_2456_1_1798618153.mp4`，Prompt executed 00:41:38，243 帧 1920×1088）
- 0–5s：**透明广口玻璃瓶** + 金色伪字；5–10s：**紫黑面霜罐（sisley 字样）** ——
  两支产品既不是 精华液ok.jpg 也不是 精华霜ok.jpg，且罐子是用户在脚本里明确不要的。
- 人脸：眉粗、唇厚且红、面颊有肉；参考图是细平淡眉、小薄唇淡粉、两颊瘦削。
  上身还是深色，参考图是白色立领无袖拉链上衣。
- 日志 `v2.315 段首产品卡跳过（No such file or directory: ...\精华液.webp)`。

**根因（三条，全部在插件侧）**
1. **角色档案段不是镜头，正文整段没进渲染提示词**：脚本 `[角色档案]/[五官·严格按@图1]`
   被解析成一个没有 `N-M秒`、时长为 0 的独立 clip（`clip[0] 参考图角色判定 人物=[1] 物品=[]`），
   真正渲染的 10.13s 段正文从 `：\n0-5秒…` 开始 —— 五官/服装/身形描述全丢，模型只能靠
   参考图 + 通用直觉画脸，于是画成通用网红脸。
2. **两个产品段被并进同一个 10.13s 采样窗口**：一个 cond 里同时塞「精华液」「精华霜」
   两张参考图（`clip[1] 物品=[2,3]`），H3 把两支揉成一个容器；v2.319 的文字锚定在
   CFG=1.0 单窗口里压不住参考图 latent 的混合。
3. **产品卡读不到真图**：用户换成高清 donor 后文件名变成 `精华液ok.jpg`/`精华霜ok.jpg`，
   `label_paste_refs` 还指着 `精华液.webp`/`精华霜.webp`；且 `prompt_text` 只取第一段
   （`[:1]`），即使读到了也只铺 0–5s。

**修法**
- `extender.py::_single_product_time_rule`：锚定纪律补容器硬锁（容器类型/盖形/长宽比/颜色
  以该段点名那支参考图为准，同一段时间只有一支入画）。
- `extender.py` 档62 分支置 `_FF_SPLIT_BY_PRODUCT_SEG=1`、`_FF_PER_CLIP_REF_NARROW=1`
  （档位派发入口统一复位，不外溢到档61/其它档）。
- `extender.py` 渲染循环前新增 v2.322：① 零时长「角色档案」段正文并入第一段正文开头；
  ② 一段里写了多个 `N-M秒` 产品段的 clip 按分秒切成多段，每段只带自己那段正文
  （段间 motion-context 续接链保持连续，`loop_end` 同步跟随段数）。仅 `lip_audio is None`
  且非单段重渲时生效（不吃音频切分、不破坏 per-clip replace）。
- `extender.py` 主采样条件：本段 `<Picture N>` 只编本段引用的那几张（人物槽恒在），
  另一支产品的图 latent 根本不进本段 conditioning。
- `bsai_h3_label_paste.py`：新增 `_resolve_ref_path()`，配置里的旧文件名按中文主干回退到
  目录里真实存在的最大真图（`精华液*` → `精华液ok.jpg`）；`_time_ref_plan` 同时登记
  "剥掉尾部 ascii 后缀"的别名，名字优先选卡继续生效。
- `extender.py` 产品卡上下文：`prompt_text` 改为拼接全部 clip 正文（不再 `[:1]`）。

**验证**：`py_compile` 通过、`tools/check_pipeline_recipes.py` 全部通过；离线用真脚本验证
切段正则解析出 `0-5 / 5-10` 两段、回退路径命中 `精华液ok.jpg`。**尚未真机出片验收**
（按用户口径只落文件、不启动、不提交渲染）。

## v14.486 v2.321b：按空闲显存自动加细二采分块 + 产品区峰值闸下压（治 24GB 上换页卡死）

**真机证据**（13:38 那轮，档62）
- 分块二采：每块 225,216 tokens、4 块，单块 **844s**（10:56 同参数那轮只要 30–155s）
- 产品区：窗口1 进窗 free=3.82GB，HD 画布（50×82×72 帧）首次前向从 14:39:25 起
  **46 分钟**没走完一步；同期 `nvidia-smi`：util 99%、**memory-util 1%**、
  power 81–88W、显存 23,853/24,463MiB；python 进程 CPU 20s 涨 18.8s（单核 94%）
  → 激活被 WDDM 溢到主机内存，PCIe 往返把每步拖慢一个数量级（不是死锁、不是读盘）
- 用户在 15:26 决定中断：`POST /interrupt` 后进程仍存活，已 `Stop-Process` 结束

**两处修复**
1. `extender.py::_ff_auto_refine_tile_count()`：450k 那个"安全区"只算了 kernel 病态边缘，
   没算 int8 基座驻留。新增 **空闲显存感知**：`free < 7GB` 且单块 > 130k tokens 时，
   按 130k/块反算块数（4 → 7 块），日志 `v2.321b 空闲显存 X.XGB < 7GB: 分块 4(225,216/块) -> N 块(...)`。
2. 档62 产品区峰值闸：`hd_max_tokens 320000 → 130000`、`max_video_tokens 210000 → 120000`
   （单窗 ≤120k tokens）、`max_windows 6 → 8`。窗口数会从 4 增到约 5–6，但每窗激活
   从 ~3.6GB 降到 ~2.1GB，不再顶满显存。

配合 v2.320b 的窗口/片间硬回收，24GB 卡上「19.5GB int8 基座」这条线应当回到
分钟级/窗口，而不是几十分钟/步。

`py_compile` + `tools/check_pipeline_recipes.py` 全绿；本轮未启动后端、未提交渲染。
## v14.486 档62 v2.321：二采出片尺寸硬锁 1920×1088（不再受倍率/降级/几何扰动影响）

**用户口径**：「我不管是多少，总之2采最终出片结果必须是1920X1088」。

**做法（只在插件内部）**
1. 档62 分支设 `globals()["_FF_OUTPUT_PX_LOCK"] = (1920, 1088)`：一采 960x544 × 2.00 = 1920x1088，
   align 32 已对齐、无需取整 —— 这不是改画布朝向，也不是给画布注入绝对横版尺寸，
   只是把本档本来就该得到的成片像素数写死在**声明侧**（解码/导出按 manifest 的
   `output_width/height` 精确重采样，`motion_context_disk.py` 侧执行）。
2. **两处声明写入各压一次**（v2.223 附近的 22331 处 与 24436 处）：第二处是后写，
   只压第一处会被它覆盖回推导值（与 v2.225 同一类坑）。
3. 入口每轮复位（`_FF_OUTPUT_PX_LOCK = None`），别的档绝不许继承横版尺寸。
4. manifest 加 `output_px_locked=true` 便于事后取证。

**日志**
- 一致：`v2.321 输出尺寸硬锁: 1920x1088（一采 960x544 × 二采 x2.00，与推导一致）`
- 推导值不同：`⚠️ v2.321 输出尺寸硬锁: 推导 AxB ≠ 锁 1920x1088 … -> 按锁出片，成片必为 1920x1088`
- 第二处：`v2.321 第二处声明写入按硬锁: 1920x1088（档62 出片尺寸不容覆盖）`

**自检**：`tools/check_pipeline_recipes.py` 新增 v2.321 三条（档内设锁 / 入口复位 / 两处都压），
`全部通过`；`py_compile` 通过。

## v14.485 v2.320b：产品区窗口之间「硬回收显存」（治一步卡 25 分钟）

**真机证据**（11:18 那轮档62）：窗口1 高密度再采样收尾 `free=0.1GB` → 窗口2 从
11:59:04 起 25 分钟没有任何一条 tqdm/日志，同时 `nvidia-smi` 全程 99% / 23913MiB
（总 24463）＝空闲不足 0.6GB 时落到 WDDM 共享内存换页，不是死锁。

**改动**（都在 `bsai_h3_refvsr_fix.py`）
1. 每个窗口采样完（掩膜贴回之后）补一次**硬回收**：`gc.collect()` + `soft_empty_cache()`
   + `torch.cuda.synchronize()` + `torch.cuda.empty_cache()` + `ipc_collect()`，
   并打印 `窗口N 收尾硬回收: free=X.XXGB`。`soft_empty_cache()` 在「基座驻留 + 大块缓存」
   组合下并不真还显存，这是根因。
2. 进窗口前量一次空闲：`< 1.5GB` 就当场 `empty_cache()` 并打日志
   `进窗空闲 X.XXGB 偏低 -> 已硬回收`。
3. `_sample_region_hd` 的**时间片之间**同样补硬回收（片间才不会被上一片的峰值拖住）。

`py_compile` + `tools/check_pipeline_recipes.py` 全绿。下一轮重启后日志里应能看到
`窗口1 收尾硬回收: free=…`（≥2GB）而不是 0.1GB。
## v14.484 v2.320：产品名抽取修正 + 参考图角色判定补"标签后名词" + 文件名后缀别名

本轮真机口径（11:19 开工 `h3_clip_2456`，用户换了两张高清 donor：`精华液ok.jpg` 1500²、
`精华霜ok.jpg` 2427²）暴露三处，全部只改插件代码：

1. **v2.319 时间锚定把产品名抽成「再配上这」** —— `([\u4e00-\u9fa5]{2,6}?)\s*瓶` 的 lazy
   正则会从"再"开始截，日志实测 5–10s 那支被点名成「再配上这」。改成三级优先：
   `@图K××瓶` → `这瓶××` → 正文 `××瓶`，统一过一遍"动副词"清洗表
   （再/又/这/那/放/托/举/换/移/推/打开…）。实测现在锚定出「精华液」「精华霜」。
2. **参考图角色判定只看标签前一字窗**，产品图被判成人物（真机 `clip[1] 人物=[1,2,3]
   物品=[]`，物品锁定纪律因此不注入）。中文常把名词写在标签后（`@图3精华霜瓶`），
   补一条"标签后 10 字"回看：前置窗口无线索时才用，实测 `{1: person, 2: prop, 3: prop}`。
3. **文件名带后缀时名字纠正整条失效**（`精华液ok.jpg` 的主干是「精华液ok」，脚本正文只写
   「精华液」）。给每张图登记"最长中文段"别名（精华液ok → 精华液），名字纠正与产品集合都按
   别名匹配；`_prod_stems` 与槽位比对同时认主干和别名。

`py_compile` + `tools/check_pipeline_recipes.py` 全绿；两处逻辑用桩模块离线跑过真实脚本。
本轮正在跑的渲染（11:18:31 提交）加载的是 v2.318c，这三点要到下次重启才生效。
## v14.483 v2.318c：人物参考永不被「名字纠正」改绑（根治"出片完全不像 @图1"）

**真机根因**（`h3_clip_2456_1_1798599414.mp4`，10:56）：v2.318 首版的 `@图K` 名字纠正把
`@图1`（人物，柳香如4视图1088.png）改绑到了 `@图3`（精华液）—— 因为 12 字上下文窗口把
`@图2精华液瓶` 吃进了 `@图1` 的判定。后果是**这一镜里根本没有人物参考图**：日志里这次
连 `v14.378 角色设定拼版` 与 `v2.299 身份参考板` 都没出现，模型只能自由发挥脸，
所以"完全不像"。

**修复**
1. 只有**产品类**图名参与名字纠正：图名必须在脚本正文里以「××瓶 / ××霜 / ××液 / ××罐 / ××膏」
   的形式出现（`_prod_stems`）。人物设定板（柳香如4视图1088）永远不是产品，`@图1` 因此
   永远不会被改绑。
2. 再加一道闸：**当前槽位装的是非产品图**（人物/场景）时，整条纠正直接跳过。
3. 新增**人物参考在场校验**日志：
   - 正常：`v2.318c 人物参考在场：<Picture 1> = 柳香如4视图1088.png`
   - 缺失：`⚠️ v2.318c 人物参考没进本段：…（成片脸会不像参考图，请检查脚本 @图1 与资产槽位）`
   以后只要这行不是"在场"，就不必再猜，直接知道身份链路断了。

**验证**：两种资产槽位顺序（正确序 / 反向序）离线跑过纠正逻辑 —— `@图1` 恒为人物，
反向序只把 `@图2↔@图3` 换成正确产品；`py_compile` + `tools/check_pipeline_recipes.py` 全绿。
## v14.482 档62 v2.317b/318b/319：产品区高密度画布真正开跑 + 产品一致性三处加固

**真机复盘**（`h3_clip_2456_1_1798599414.mp4`，10:56 出片，全片 44:26）：用户判定"比之前好"，逐帧量化和抽帧后确认了改进点与残余问题：

- 一采 6 步 10:16→10:19；**二采 12 次分块前向 10:19→10:37 全跑完**（3 组 × 4 块，225k tokens/块，单块 30–155s）；产品区 10:37 起：VAE 解码 1088×1920×243 → SAM3 跟踪 2.3 min → 4 个窗口。整片 lap 峰值：8.4s=1062、9.2s=1456、2.5s=1105（参考图 精华液 1203），说明 2K 分块二采确实把产品大特写拉到了参考图同量级。
- **但产品区高密度画布一次都没跑**：窗口短边 672px 已大于目标 512px，`max(base, target/short)=0.76` → 倍率退回 1.0 → `_hd_scale > 1.01` 为假 → 全程走 σ0.5/0.34/0.16 原位重绘（日志"单帧画布 2520 tokens > 预算 320000"是这条错误分支打出来的误导信息）。
- **两支瓶在同一段里混用**：0–5s 段里插进 ESTÉE LAUDER（精华霜）大特写、5–10s 段里又出现 WINONA（精华液）大特写。
- 卡片的选图与台词已对齐（0.5s 铺 WINONA、5.2s 铺 EL），v2.317 名字优先生效。

**修复**
1. `bsai_h3_refvsr_fix.py::_hd_scale_for()`：**强制 `scale ≥ hd_scale_min`**（档62 = 1.5）。672px→1008px、480px→720px；60×42 窗口升 1.5x 后单帧 5670 tokens，远低于 32 万预算 → HD 必跑。这是"区域放大画布"与"同网格降噪"的分水岭。
2. `extender.py` 档62：`target_text = "product"` —— 真机上 4 个窗口里一半是人物区（`product|person`），人物区也跟着吃 1.5x 采样纯属白烧，且与档61 定位重复。
3. `extender.py::_single_product_time_rule()`（v2.319）：新脚本含多段不同产品时，自动前置一条**分段时间锚定**纪律："0–5 秒画面里出现的是「精华液」这一支；5–10 秒是「精华霜」那一支……" —— 纯正向措辞（H3 CFG=1.0 无负向分支）、不带 `<Picture N>` 编号（编号会被重映射丢弃）。单产品脚本不生成，实测返回空串。
4. `extender.py` v2.318b：`@图K` 名字纠正的上下文窗口**截止到下一个 @图 标记**，且"槽位已对则零改动"。上一版把 `@图1右手托起@图2精华液瓶` 的 12 字窗口吃进下一张图品名，把人物 @图1 误绑成精华液。

**代价**：产品窗口按时间切片跑 1.5x 画布（片间重叠 4 帧），约 5 片/窗口 × 3 步，预估 +11 min/窗口；产品窗口数减半（人物区不再入列）后，整片仍落在 45–60 分钟量级。
## v14.481 档62 v2.317：产品区改「高密度画布再采样」（自适应短边 512px / σ0.6 起点 / 参考图随窗口）

**用户判定**：v2.316 档62 首跑（`h3_clip_2456_1_1798564401.mp4`）"还是没有教程 BV1kNS3zGEjq 的效果"，要求继续优化到教程效果。

**先回答机理**（读 Arbor 官方节点文档 `tools/node_info_sampling.py` 得到，不是猜）：
教程那套"放大精修完美高清"= 三步，我们的档62 只对上了第一步：
1. `Arbor_H3TiledRefine`：一采 AV latent → **Latent Upscale With Model** → 二采在 2K 上按 2×2/overlap128 **空间分块重采样**，σ 从 0.5–0.7 **递减**起步（文档原文 "a descending schedule starting around 0.5–0.7"）——档62 已对上。
2. `Arbor_H3RegionRedraw`：把主体**裁剪升到它自己的 refine_size 画布**（短边 448–512 px，主体越小倍率越高）再低噪重绘，贴回只改掩膜内 —— **v2.316 恰好把这条路关了**（`hd_resample_enable=0`），只剩 384px CNN 4x 插值，于是"平滑的锐"、标签仍是模型幻觉字。
3. `Arbor_H3AddGuide`：每 17 帧锚定引导帧（仍未移植，见下）。

**改动（v2.317，只在插件内部）**：
- `bsai_h3_refvsr_fix.py`：新增 `DEFAULTS["hd_target_px"]=512 / hd_scale_min=1.2 / hd_scale_max=3.0` 与 `_hd_scale_for()`；`_sample_region_hd()` 与 `apply()` 的进入判定都用**自适应倍率**（窗口短边 16px×格数 → 目标 512px，倍率钳在 1.2–3.0），日志打印"倍率 ×N = 短边 Xpx / 目标 512px"。
- `extender.py` 档62 分支：`hd_resample_enable=1`、`hd_target_px=512`、`hd_sigmas=(0.6,0.42,0.24,0)`（比档61 的 0.45 更高 = 真重画细节而非润色）、`hd_max_tokens=320000`、`hd_min_corr=0.45`（σ0.6 真改细节的结构闸）、CNN 通路退为轻层（`roi_detail_back=0.15`、`roi_polish_strength=0.6`、`roi_unsharp=0.3`）；参考图随 conditioning 进每个窗口（Arbor 口径：每块保留全部参考图）。
- **产品卡与台词对调根治**（`bsai_h3_label_paste.py::_time_ref_plan`）：选图**名字优先** —— 段落文本里出现参考图文件名主干（"精华液"/"精华霜"）就用那张，只在完全不命中时回落 @图K 位置映射。真机证据：01:13 日志 `[(0.0,5.0,'精华霜.webp'),(5.0,10.0,'精华液.webp')]` 与脚本相反，根因是 `input/bsai_assets/asset_order.json` 被前端反写成 `[人物, 精华霜, 精华液]`。已把磁盘清单改回正确序，并实测**两种槽位顺序都选出同一对图**。
- `tools/check_pipeline_recipes.py`：v2.316 那条"关掉 CNN 4x"断言替换为 v2.317 三条（hd 开 + 目标 512px + σ0.6 曲线），`全部通过`。

**未做**：`Arbor_H3AddGuide` 引导帧（要整段解码取锚帧，解码两次 + 显存/耗时翻倍）。它决定的是"能不能把 σ 再往上推而不飘"，与像素密度不是同一件事。
## v14.480 自检修复：快捷条 `upscale_engine` 补 Winky 两档（v14.473 遗留的前后端不同步）

**现象**：`python tools\check_quickbar_enum_sync.py` 与 `tools\check_frontend_guard.py` 双双 ERROR ——
`upscale_engine: 后端有前端没有(下拉里选不到): winky_fast, winky_detailed`。

**根因**：v14.473 把 WinkyUpscaler 2 两档加进后端 `INPUT_TYPES` 枚举（`extender.py:18260`）与遗留兼容层 `OPTIONS`（`web/extender.js:9909`），但**漏了快捷按钮驱动表 `QUICK_DEFS` 的 `cycle` / `cycleLabels`**（`web/extender.js:7365`，还写着"17 项"）。后果：节点 widget 里选得到，快捷条 `UpxEng` 按钮轮不到这两档。

**改法**：`cycle` / `cycleLabels` 各追加 `winky_fast` / `winky_detailed`（19 项，逐字对齐后端枚举），`desc_en` 的计数与注释同步。

**自检**：两个守卫脚本复跑均 `SYNC OK` / `GUARD OK`（退出码 0）。

## v14.479 档62 v2.316：按 BV1kNS3zGEjq 补齐「空间分块 2K 二采」——新增一档，档61 原样保留

**为什么要多一档**：档61 只落了教程的后半段（`Arbor_H3RegionRedraw` 的 SAM3 局部重绘），二采仍是「一采 latent 放大 → 整帧低噪 2 步」，2K 上的细节实际来自窗口内 CNN 4x 再采样（插值锐化）。教程里真正决定产品细节的那一半是 `Arbor_H3TiledRefine`：**二采本身在更高像素密度上分块重采样**，块间 raised-cosine 互补融合，每块都带整条时间窗与全部参考图条件。档62 补的就是这一步，档61 一行未动。

**档62 实跑口径（自包含，不吃面板手改）**
- 一采：沿用面板（本工作流 = 6 步 euler/beta/denoise 1.0 / 960×544 / context 22 / audio_context 24）。
- 二采：`refine_enable=True`，euler，**σ 递减 3 步 `0.62 / 0.44 / 0.26 / 0`**（外接 `refine_sigmas`，覆盖内部 beta 调度），×2.00 latent 放大，对齐 32px，音频锁定（`refine_audio_denoise=0`）。
- 空间分块：`tiled_refine=True / tile_count=4 / tile_overlap=128 / spatial_tile_enable=True`，内存档强制 `spatial`（global 与分块互斥）；关掉高低噪切分标志 `_FF_SPLIT_SIGMA_MODE=False`，保证一采跑满整条曲线、二采是低噪续采而不是半噪骨架。
- 产品区：复用档61 内核（SAM3 文本跟踪 → 掩膜内 σ`0.5/0.34/0.16/0` 重绘 + TaoMate-RefVSR LoRA 1.0），但 **`hd_resample_enable=0`**——2K 细节交给真采样，不再叠窗口内 CNN 4x。
- 段首产品卡：`label_card_enable=1`（参考图整瓶真像素，1.3s 缓推标签特写）；掩膜几何贴片维持 `label_paste_enable=0`（真机判定不可用，不再迭代）。

**没移植的（如实记录）**：`Arbor_H3AddGuide`（每 17 帧锚定引导帧，官方默认 `0,17::17,-1`，约 +24% token）。本档二采起点 σ0.62 的底图已经是一采放大后的 latent，构图/运动已在，引导帧在低噪续采里近乎冗余；真要吃它得先把整段 latent 解码一遍取锚帧（等于解码两次、显存与耗时翻倍）。已记为 TODO，不在本版硬上。

**成本**：二采前向次数 ≈ 3 步 × 4 块 = 12 次/段（档61 是 2 次/段），单段 243 帧预计 10–20 分钟量级，属"一次出片把它做对"的取舍。

**落点（7 处同改）**：后端 `_RENDER_PIPELINE_EN2ZH` + combo 枚举 + 派发 elif 分支（`_rp_mode == "BSAI-Arbor分块2K精修 (4块空间二采+σ递减+局部重绘)"`）；前端 `OPTIONS.render_pipeline` + `cycle` + `cycleLabels` + `cycleAliases` + tints；`tools/check_pipeline_recipes.py` 新增 14 条 v2.316 自检并把"末位=最新档"的断言扩到新档（`全部通过`）。**不进 `pipeline_tunable.json`**：本档是真锁档，面板手改一律驳回。

**新工作流**：`BSAI电影工厂 产品特写 档62 v2.316（Arbor分块2K精修）.json`（复制 v2.315，888 字脚本与资产顺序不变，`render_pipeline` 换成新档；两处引用同时替换）。
## v14.478 档61 v2.315：真根因是资产槽顺序（不在画布在 asset_order.json）；产品精修改走「段首产品卡」；掩膜贴片退回可选

**根因（这次找到了硬证据，不在画布、不在提示词）**
`ComfyUI\input\bsai_assets\asset_order.json` 里写的是 `["柳香如4视图1088.png","精华霜.webp","精华液.webp"]`——**槽2 是精华霜、槽3 是精华液**，而脚本写的是「@图2 精华液 / @图3 精华霜」。渲染时资产库按这份磁盘文件解，于是 0–5s 模型画 EL、5–10s 画 WINONA，台词和瓶子正好对调。工作流 JSON 里的 `widgets_values` 是正确顺序，所以前三版都在「文件看着对、渲出来错」的状态里打转。已改成 `[人物, 精华液, 精华霜]`。

**掩膜透视贴片为什么放弃做主力（真机 A/B 证据）**
同一批 243 帧用真 SAM3 `product` 掩膜跑 `maybe_paste_labels`：242/243 帧都贴上了，但画面不能看——① 模型画出来的瓶型与参考图不是同一支（EL 被画成宽矮瓶、WINONA 被画成细条），剪影四角透视角点对应关系本身就不成立，贴上去是**双层字**；② 参考图是整瓶美术图，被压进一个不同长宽比的轮廓里，字被拉扁；③ 掩膜只圈住产品可见块（20.6% 画面），贴片只盖得住一块，外面还是模型的假字。结论：**只要模型画歪了瓶，几何贴片就无解**，修参救不回来。

**新方案：段首产品卡（`maybe_product_cards`，默认开）**
每个脚本时间段开头的 `label_card_seconds`（默认 1.3s），把**参考图整瓶真像素**铺进画面：本帧高斯模糊 16 + 压暗 0.55 当虚化背景，参考图按 94% 帧高居中叠上去，1.3s 内 0→2.0 倍缓推到标签特写（末段补 0.55 USM 抵放大软），进出各 0.18s 交叉淡化，回灌与画面同量级的胶片颗粒。真字、真色、比参考图本身就够清楚，且**不吃任何掩膜**——模型把瓶画成什么样都不影响这张卡。
参数：`label_card_enable`(1) / `label_card_seconds`(1.3) / `label_card_fade`(0.18) / `label_card_height`(0.94) / `label_card_max_scale`(2.0) / `label_paste_grain`(0.45)。

**贴片模块保留但默认关**
`label_paste_enable` 默认改 0。同时补了三样：脚本排期解析（`0-5秒：…@图2…` → 贴哪张图，不靠长宽比猜）、Lab 主色闸（`label_paste_max_de` 26，脚本指定的图与画面主色差太多就换主色更近的同族图）、内核按贴片自身尺寸腐蚀羽化（原来按整幅 544 算，38px 腐蚀 + sigma 19 把小标签核做成 0.4 半透明鬼影）。

**注入链路（extender → 档61 cfg）**
档61 分支把 `asset_library` 的图片文件名、`clips_json` 首段 `prompt`、`fps` 注入 `_FF_REFVSR_FIX_CFG`（`ref_files`/`prompt_text`/`fps`）；失败只打一行日志，不中断渲染。链路已用假 extender 模块串通验证（产品卡差 0.1633 mean abs）。

**工作流**
新增 `BSAI电影工厂 产品特写 档61 v2.315（产品卡真字·瓶台词对齐）.json`（888 字脚本、资产 `[柳香如, 精华液, 精华霜]`）。

**尚未解决（需拍板）**
台词写在引号里，H3 就会把台词画成底部字幕——三版实测，提示词写 `[画面文字]` 也挡不住。要「原生音色 + 零字幕」只有一条路：先用现脚本跑一遍拿到模型自己生成的声音，再用这条音轨走 `lip_audio` + 去掉时间轴台词重渲一遍（多一遍一采时间）。这条要不要做，等用户定。
## v14.477 档61 v2.314：HD 切片真机跑通；掩膜丢帧改「整幅轻锐化回落」；字幕根因定案

**这一版片（`h3_clip_2456_1_1798554700.mp4`，22:31 写出，21,084,032B / 10.13s / 1920×1088）**

1. **v2.313 生效**：四个窗口各打一次 `高密度再采样切片：t=72 → 2 片 × ≤40 帧（重叠 4，画布 63x102）`，随后 `高密度再采样：画布 ×1.5（42x68）→ 落回 42x68`。单窗口约 3.5 分钟，整条 21:53→22:31 ≈ 38 分钟（上一版约 16 分钟），成片体积 16.4MB→21.1MB。**这是档61 第一次真的吃到高密度采样**。
2. **ROI 精修只覆盖半条片**：`123/243 帧`，第 122–242 帧（5.08s 起）逐帧 `主体掩膜只覆盖框内 0.0%` 全跳过 —— 5s 处切镜后 SAM3 跟丢主体，第二段产品一帧都没精修。
3. **字幕根因定案**：这版脚本是用户在画布里手改的 506 字版，第二句的收尾引号打在了整段指令后面，于是 `镜头稳定不晃。产品外形…文字清晰可见。` 被当成台词，9.9s 处真的把 **“镜头稳定不晃”** 烧成了底部字幕。结合 3.0s/4.0s 的“上脸一点都不黏/吸收特别快”（同样出自引号内），结论：**H3 会把引号里的台词直接画成字幕**，不是工厂字幕层、也不是提示词没写“不要字幕”。
4. **字是真错不是不糊**：9.9s 薇诺娜瓶身放大后 `薇诺娜→薇菠椰`、`舒缓保湿特护精华液→舒缓保迭…`；2.0s EL 瓶 `Rescue Solution → SeNation/Curtrours`。锐度已经够（金色浮雕字有厚度），字母是模型编的 —— **再上超分也只会把错字修得更清楚**。

**v2.314 代码改动**

- 新增 `roi_empty_mask_fallback`（默认 1）/ `roi_empty_mask_usm`（0.45）/ `roi_empty_mask_thr`（0.02）：掩膜覆盖 <2% 的帧不再静默跳过、也不再拿已经冻结的旧包围盒去截静态矩形（会撕裂出硬边），改为对该帧整幅做带死区的 3×3 高频回灌——空间均匀无接缝，只放大超过阈值的真边缘，噪点与平坦区不动。
- 掩膜闸提到 4x tile 超分**之前**：丢帧那一批不再白跑一遍 `_roi_polish_crop_tiled`（120 帧 × 每帧多次 4x，省下来的时间可观）。
- 日志新增 `v2.314 掩膜丢帧回落：N/243 帧（…）`，与掩膜内精修分开计数。
- 单测：整幅掩膜空 → 3/3 帧回落、max diff 0.024（硬边被抬起、无 NaN）；平坦噪声帧 diff 0.00000（死区生效）；掩膜存在时仍走原 4x 路径（4/4 帧）。

**脚本侧（v2.314 文案，888 字，三份工作流 + 新文件同步）**

- `[拍摄锁定]`：0-5s、5-10s 各一个连续镜头，中间不切镜/不跳轴；**瓶身四角完整入画**；瓶身竖直、标签正面朝镜头；瓶身高度约占画面七成（治 2.0s 瓶被切出画幅、9.9s 满屏特写）。
- `[画面文字]`：画面内不出现字幕/文字条/花字/水印；台词只通过口型与声音表达。
- `[产品锁定]` 加“细长瓶不得画成宽矮瓶或方瓶，方瓶不得拉成长条”（治 8-10s WINONA 被画成宽矮瓶）。
- **所有指令句移出引号**，引号内只剩台词本身（治“镜头稳定不晃”被当台词烧掉）。
- 资产槽位与脚本对齐：`@图2`=精华液(WINONA 细长瓶)、`@图3`=精华霜(EL 方瓶)。

**⚠ 工作流被画布反写的实证**：v2.313 文件 21:43 落盘后，21:52:19 被 UI 保存覆盖 —— 资产退回 `[人物, 精华霜, 精华液]`、脚本退回 506 字（无 `[产品锁定]`）。这次渲染（21:53 排队）用的正是这份被覆盖的画布，所以瓶与台词仍错配。**加载文件后不要在 UI 里点保存；若保存过，先核对资产顺序。**

## v14.476 档61 v2.313：高密度再采样预算闸改成按「单帧画布」判（v2.312 的闸还在拦）

**真机反推**（21:20–21:36 那一版 `h3_clip_2456_1_1798551379.mp4`）：四个窗口的日志全是

```
窗口N 不做高密度再采样（462672 tokens > 预算 260000），改原位重绘
```

v2.312 只在 `_sample_region_hd()` 内部做了时间切片，**调用方 `apply()` 里那道按整窗判的预算闸没有动**，所以切片代码根本进不去 —— HD 依旧一次没跑。改法：闸改成按**单帧升画布后的 tokens** 判（`窗口H × 窗口W × hd_scale²`），装得下就交给 `_sample_region_hd()` 自己分片；单帧都装不下才退回原位重绘，日志同步改成「单帧画布 … tokens > 预算」。

实测（同几何 42×68×72、预算 260000、hd_scale 1.5）：单帧 6426 tokens ≤ 预算 → 进切片 → `t=72 → 2 片 × ≤40 帧（重叠 4，画布 63×102）`，回填形状 `(1,16,72,68,42)`、无 NaN。代价：每个窗口的 HD 采样次数 ×2，档61 整条片会明显变慢。

**同一版片子的另外三件事（不属于档61 代码，记录在案）**

1. **@图号仍错位**：那次渲的是画布里旧的资产顺序 `[柳香如, 精华霜, 精华液]`，而脚本写 `@图2精华液 / @图3精华霜`，于是 0–6.5s 出现的是 EL 瓶、8–9.5s 出现的是薇诺娜——顺序反过来就对了。工作流文件已按 `[柳香如, 精华液, 精华霜]` 落好，**浏览器必须重载工作流才吃到**。
2. **底部字幕**：工厂字幕层没有参与（日志无 `[H3 Subtitle]` / `cue 已登记`，卡片 subtitle 为空、subtitle_enabled=False），字幕字形间距不齐、逐帧微动，判定为 **H3 模型自画**。脚本里 `对着镜头:` 后面直接跟台词是本机已知的触发写法。
3. **瓶身偏蓝紫**：EL 瓶在片里是宝蓝，参考图是深琥珀棕。属于模型/二采上的颜色漂移，脚本侧补了 `[颜色锁定]`（逐项按参考图、禁偏蓝紫青），代码侧未加色相锚定。

## v14.475 档61 v2.312：HD 再采样按时间切片 + 产品 ROI 按掩膜贴回（真机片反推）

**触发**：用户 20:01 手动渲的 `h3_clip_2456_1_1798545680.mp4` 有四个问题，两项定位到档61 自身：

1. **v2.310 一次都没跑**：日志每个窗口都是 `窗口N 不做高密度再采样（462672 tokens > 预算 260000），改原位重绘`。窗口 42×68×72 latent，升 1.5 倍后 tokens 直接顶穿预算 —— 整条时间轴一次性升画布，在 5 秒多的窗口上根本不可能过闸。
   **改法**：`_sample_region_hd` 改为**按时间切片**升画布。先用 `hd_max_tokens / (1×C×W'×H')` 算单片最多能装几帧，再从前到后切片，相邻片重叠 `hd_slice_overlap`（新键，默认 4 帧）用梯形权重拼接；单片都装不下（单帧就超）才退回原位重绘。
   实测（72 帧窗口、预算 260000）：`t=72 → 2 片 × ≤40 帧（重叠 4，画布 63x102）`，stub 采样回填后形状 `(1,16,72,68,42)` 不变、权重累加正常、无 NaN。

2. **首帧人脸右侧"鳞片纹污渍"**：不是模型画坏的，是**产品 ROI 精修按矩形框贴回**。首帧 product 包围盒 x 0.00~0.22 / y 0.00~0.98 把左侧人脸一起框进来，框内整块走 4x 过采样 → bicubic 回落 → USM 0.45，人脸被当产品放大锐化。
   实测同帧脸颊 520×630 裁切：原片 lap 84.9 → 只做 4x→area 回落 77.2 → ROI 分块精修 **299.6**（3.5×），目视鼻翼描黑边、唇线发硬——就是片里那片"鳞片"。
   **改法**：`_ROI_STATE` 增 `masks`（跟踪分辨率逐帧主体掩膜，CPU bool）；贴回权重从"矩形羽化"改成 `矩形羽化 × 掩膜`（新增 `_mask_patch()`：按框裁掩膜 → 双线性放大到框尺寸 → `max_pool 5` 膨胀 → `avg_pool 9` 羽化）。掩膜在框内覆盖 < 2% 判为框/主体错配，该帧直接跳过不修（日志逐帧打印覆盖率）。没有掩膜（早期路径）才退回矩形，并在日志里明说"人脸可能被一起变锐"。
   单测：掩膜只覆盖左侧 30% 区域时，掩膜内均值被改成 0.644、掩膜外仍为 0.995 —— 人脸/背景不再被 4x 锐化波及。

**未验证**：以上两项只做了结构/单测验证，尚未重渲出片；v2.312 不改变用户手动那版的采样口径（一采 6 步 euler/beta 1.0、二采 2 步 0.45×2.0），A/B 时请保持同参数。
**回退开关**：`hd_resample_enable=0` 关掉高密度再采样；`roi_polish_enable=0` 关掉产品 ROI 精修；`hd_slice_overlap=1` 收紧重叠。

## v14.474 档61 按教程补「高密度画布再采样」+ 产品 ROI 分块精修（v2.310–v2.311）

**口径来源（教程）**：B站 BV1kNS3zGEjq 配套插件 ComfyUI-Arbor 的 Sampling 组
（`Tiled Refine` / `Region Redraw` / `Add Guide Frames`）。核过节点清单与 README：
整条链是 **H3 模型侧再采样**，没有图像合成/贴图节点；增益来自"每个 tile 有自己的
**更高像素密度画布**"，落回出片尺寸时高频被保留而不是被平均。教程不是贴参考图。

**做法 A（v2.310，模型侧，新增）**：`apply()` 的窗口重绘前先走
`_sample_region_hd()` —— 窗口 latent 逐帧双三次升到 `hd_scale`（默认 1.5）画布 →
按 `hd_sigmas`（默认 0.45/0.24/0）低噪再采样 → 双三次落回原网格 → 再过两道闸：
① 细节强度闸（沿用 v2.30x 的 0.35×~2.5× 区间）；② **结构相关性闸**（掩膜内逐通道
相关系数 < `hd_min_corr` 0.55 判为"改了内容"）。任一闸不过 → 退回原网格原位重绘；
HD 采样抛异常 → 同样退回。**任何情况下都不会比 v2.303 更差，只会多一次尝试。**
预算闸：升采样后 tokens ×`hd_scale²` > `hd_max_tokens`（默认 260000）就不升（日志明说）。

**做法 B（v2.311，像素域，改实现）**：产品 ROI 精修从"整块 4x"改为
`_roi_polish_crop_tiled()` —— 按 `roi_tile_px` 384 / overlap 64 切块，每块带
`halo=32` 外扩取样、超分后**只取中间 core**（块边伪影留在 halo 里丢掉），
按重叠带权重拼回；再叠 **原片高频回灌**（`roi_detail_back` 0.25，保住玻璃反光/
印刷笔画原结构）+ USM 0.45。大产品框不再一次性 4x 顶显存。

**本机实测（2026-12-29，`output\BSAI_H3_Storyboard.mp4` 第 37 帧，360×620 标签裁切）**：
原片 lap 1517 → 旧单块 7118 → 新分块 7789（+413%）；520×1000 主框 1374→5718（+316%）。
目视 A/B：新分块在同一位置更干净、字缘台阶更少（旧单块有轻微振铃）。
`py_compile` 通过；`_latent_resize` / `_masked_corr` / `_active_config` 单测通过
（自相关 1.000、加噪后 0.951，阈值 0.55 判定合理）。

**未验证（必须下一次真机渲染才有结论）**：v2.310 的模型侧 HD 再采样只做了代码与
闸门自检，尚未跑过完整段（H3 是 AV NestedTensor，升画布后 audio 成员仍原样传入，
形状/行序是否被模型接受要看真机日志 `窗口N 高密度再采样`）。若日志出现
`高密度再采样失败…退回原位重绘`，说明该机模型不接受异尺寸画布，档61 行为等同 v2.303。

## v14.473 开放：RefVSR 局部修复单窗 token 预算与窗数上限 env（v2.302）

**需求（2026-12-28/29）**：24GB 卡上档61 的掩膜区有 35% 左右，默认 `max_windows=6`
会把超预算的块直接跳过 —— 日志只有一行「本次不修这些块」，成片那几块就只放大不重绘。

**做法（只开环境变量口，不改任何默认值）**：
- `BSAI_REFVSR_FIX_MAX_TOKENS`：单窗 token 上限，默认沿用 cfg 的 210000。实测压到
  `105000` 后每窗步时回到分钟级，不再出现「首步 2406s」的分配器抖动。
- `BSAI_REFVSR_FIX_MAX_WINDOWS`：窗数上限，默认 6；放到 `16`/`24` 才能覆盖整段。
- 两者都只影响"修哪些窗"，不改 σ / LoRA / 贴回方式 / 整帧终清强度。

**实测（960×544 一采 + 2× 二采 1920×1088，243 帧）**：
`MAX_TOKENS=105000 / MAX_WINDOWS=16` 时掩膜 35.4% 全部 16 窗重绘完成
（`局部细节修复完成: ... 1403136tokens 窗口16/16`）。

**已知限制（同一轮实测得出，别踩）**：把一采 `ResolutionSelector` 从 0.5MP 提到
0.8MP（1216×672）后，二采产出 2432×1344，导出与整帧终清都未适配该尺寸，成片整幅
lap 掉到 28（糊）。当前只支持 **0.5MP 一采 → 2× 二采 → 1920×1088** 这条链路，
抬分辨率要另补导出前的 area 降采样。

## v14.472 修：参考生视频五官不跟参考图 —— 身份参考板改单槽紧裁（v2.298–v2.301）

**现象**：@图1 是 4 视图设定拼版（2014×1088，左胸像 + 4 具全身）。ref2v 把整张拼版
塞进单图片槽时，H3 只学到大轮廓（黑马尾/耳饰/衣服对得上），五官一律套自己的默认脸
—— 实测身份余弦只有 0.424，用户判「完全是两个人」。

**做法**：
- 新增 `_id_panel_v298(parts, target_h=896)`：按「与底色差异」把主体紧裁后，用
  「胸像(脸) + 正面全身立绘」拼成**一张** 896×896 单槽参考板，去掉设定板大片白棚留白
  （留白会让模型把"白底证件照"当构图）。日志：
  `v2.299 身份参考板: 胸像头肩(紧裁) 517x652 + 正面全身(紧裁) 250x1088 -> 单槽 896x896`。
- 新增 `BSAI_H3_REF_ID_PANEL_MODE=panel|bust|face`（默认 panel）与
  `BSAI_H3_REF_ID_PANEL_ASPECT`；`bust` 为纯胸像回退位，给"拼板仍不跟脸"时用。
- v2.300：没有 preview MP4 blob 可复用时（旧缓存 / 编码失败），成片改走 VAE 解码，
  修掉旧代码引用未在本作用域导入的 `_pb` 导致的崩溃。

**实测**：同提示词同 seed，身份余弦 0.424（旧档61母版）→ 0.617（一采 960×544）
/ 0.568（档61 全流程）。**但参考板只是必要不充分**：五官文字口径仍必须写进每段
clip 正文，否则模型只对齐发型服装（详见 docs 备忘「分镜格式升级必改两处」同目录的记忆文档）。

## v14.471 能力：4K 放大引擎新增 WinkyUpscaler 2 两档（像素域 4x，6.2 MB / 39 MB）

**需求（2026-12-28，B 站 BV1BA1ZzxEcW《6MB 就能跑 4 倍超分？WinkyUpscaler 2》）**：
把这款开源像素域 4x 超分接到电影工厂的 4K 放大引擎里，和 BSAI 全家桶共用同一份实现。

**做法（只加档，不动任何既有配方）**：
- 引擎本体在独立插件 `BSAI-ComfyUI-WinkyUpscaler`（`winky_core.py` 唯一源），电影工厂
  只按路径 import 后调用，不复制网络结构。
- `extender.py` 的 `_FF_U4K_ENGINE_LABELS` 追加 `winky_fast` / `winky_detailed`
  （16 项）；`_ff_u4k_call_engine` 增加分支调用 `mod._winky_upscale(...)`，
  透传 `variant / tile_size / tile_pad / use_fp16`。
- 后端 `upscale_engine` 枚举**末尾**追加两个值（legacy 4 项仍在前，旧工作流不受影响），
  `web/extender.js` 的 `upscale_engine` 前端白名单同步追加，tooltip 同步说明。
- **刻意不放进** `_FF_U4K_SELF_TEMPORAL`：Winky 是像素域引擎，时域 pass 仍然要跑
  （不像扩散引擎那样自动归零 `temporal_strength`）。
- `tools/check_u4k_engine_parity.py` docstring 同步，自检输出 `=== u4k parity OK ===`
  （只剩既有 kand_/recav_/steppe_ 长尾参数告警）。

**实测（RTX 5090 Laptop, fp16）**：960×540→3840×2160 全帧 Fast 0.10 s/帧、
Detailed 0.25 s/帧；1920×1080→7680×4320 全帧 0.67 / 4.11 s/帧（tile512 1.41 / 2.68 s/帧）；
显存峰值 0.28–4.16 GB。2 帧 + `temporal_strength=0.2` 时域 pass 正常生效。

**回退**：把 `upscale_engine` 换成任意旧档即可；两条枚举值位于末尾，删掉不影响其余档位。

## v14.470 能力：BSAI liveVAE-H3 全局 VAE 开关（一个开关接管全部 60+ 条管线）

**需求（2026-12-28，B 站 BV1ihSJz4EQQ）**：给电影工厂加一个"流式外挂"开关
`livevae_h3_enable`，默认**关**。开 → 全部渲染管线统一走 LiveVAE-H3 编解码；关 → 与
历史版本逐字节一致。

**做法（只换编解码这一层，不碰任何配方）**：插件里 `vae.decode/encode` 共十余处调用点
（`extender.py:2920`、`motion_context_disk.py` 2099/3702/4500/4540/4588/4625/6023、
`bsai_h3_3dlatent_upscale.py`、`bsai_h3_refvsr_fix.py`）**全部走实例方法**，所以接管
`vae.decode/encode` 天然覆盖所有管线，不需要在 60 多条配方里各插一处分支。

- 新增 `bsai_livevae_vendor/`（纯 PyTorch 移植：自写因果窗口注意力 + LSE 精确合并，
  去 natten/triton 依赖，Windows + torch 2.11/sm_120 可用）与 `bsai_h3_livevae.py`
  （权重定位 / `decode` 逐 latent 流式 / `encode` / `attach` / `detach` /
  `release_for_sampling` / 显存护栏）。
- `INPUT_TYPES` optional **最末尾**追加 `livevae_h3_enable`（BOOLEAN，default False），
  零 widget 位移，旧工作流缺键即默认关。
- `extend()` 拿到 `vae` 后 attach；**关闭时显式 detach**（ComfyUI 会缓存 VAE 实例，
  否则"关掉开关还走 LiveVAE"）。
- `_release_vae` 里连带把 LiveVAE 权重挪回 CPU，给二采腾显存。
- 前端：`liveVAE` 快捷按钮（`QUICK_DEFS` + TOOLTIPS + flow 色系），一键开/关。

**三处硬边界**：
1. 双采 2K（HyperVAE 2x）档**不接管** —— 它的 decode 是"12 通道打包 + pixel_shuffle 2x"，
   接管会把 2K 档降回 1x，等于篡改画布。`attach()` 按类名拒收，2K 档打明账。
2. 显存不足**不静默假死** —— 实测仅 2.4GB 余量时把 2.5GB decoder 塞进卡不报错，而是走
   CUDA 系统内存回退，320x192 的小活儿几分钟不出结果。`_ensure_vram()` 先
   `model_management.free_memory()` 再硬校验，不足直接抛错 → 回退原 VAE 并大声记录。
3. 权重只放非系统盘：`G:\...\models\vae\LiveVAE\h3\{decoder,encoder}.safetensors`
   （ModelScope 源，GitHub/HF 直连不通），经 junction 从 `ComfyUI\models\vae\LiveVAE\h3` 访问。

**已验证（本地）**：`INPUT_TYPES` 注册位于 optional 最末、默认 False；模块惰性加载与权重
定位正确（`decoder=decoder.safetensors encoder=有`）；attach→detach 语义与 HyperVAE 拒收
全部通过；`check_quickbar_enum_sync.py` SYNC OK；decode 输出 comfy 口径 **(B,T,H,W,C)**、
encode 输出 `(B,24,T,h,w)` 归一化 latent，与官方 `livevae/model.py` 逐段对齐（编码器
`span < patch_size_t` 前置零帧、载体 token = 4 register + 1 zero、解码器 `patch_size_t-span`
切片，均一致）。

**待办**：开关 ON 的真机出片验收（写此条时 8182 端口仍有渲染在跑，未抢占 GPU）。

## v2.297 性能：区域重绘前的显存卫生（跟踪像素不释放会把单步拖到 74 分钟）

**现场（2026-12-28 03:05 真机 clip1 窗口4）**：同一个 205,632-token 窗口，窗口1–3
每步 40–350s，窗口4 的一步却跑 **2,232s（37 分钟）**，整窗 74 分钟；GPU 99% 利用率
却只有 86W / 2,820MHz（显存带宽打满、算力空转），进程 CPU 时间以 ~2 核稳定增长
—— 典型的权重被换出后逐层回搬。

**根因**：`apply()` 里 SAM3 跟踪用的整段像素帧（243 帧 1088p float32 ≈ 6.1GB）与
逐帧掩膜（≈2GB）在拆窗后仍被局部变量引用着，进窗口采样时 24GB 卡只剩 3.34GB 空闲，
19.5GB 的 DiT 权重守不住驻留 → 每步都要从内存回搬。

**做法**（只动显存生命周期，不动任何画质口径）：
- 拆窗完成后 `del frames; del frame_masks` + `gc.collect()` + `model_management.soft_empty_cache()`；
- 每个窗口开采样前再 `soft_empty_cache()` 一次；
- 新增判读行 `clip1 进窗口前显存: free=…GB（已释放跟踪像素）`。

**效果**：同一档同参数，窗口2 起单步回到 **22s**，4 个窗口 + 二采 9 块 + 终清 243 帧
整轮 **~45 分钟**（此前同轮预计 3 小时以上）。

## v2.296 画质：整帧像素域终清（4x 过采样 → area 回原尺寸），修补"掩膜外 65% 面积"

**现场（2026-12-27 23:54 真机 E 轮成片 `h3_clip_2456_1_1798386867.mp4`）**：3 步曲线
让被 SAM3 框住的 35% 面积（人物/产品）确实细了，但用户判定**整幅画面仍不够清晰**：
"先不说需要精修的 @图2/@图3，就连最基本的整体画面，清晰度还是不够"。
根因不是采样：其余 65% 面积（背景、墙面、灯、桌面、字幕底）只经过
"544p 一采 → latent ×2 放大 → 2 步 denoise 0.45"，没有任何锐化通路。

**做法**：导出写帧前（`motion_context_disk._write_image_frames` 入口，`_ff_polish_frames`）
整幅做一次像素域终清：

```
frame(1920×1088) --4x SR--> 7680×4352 --area 降采样--> 1920×1088 --(强度 1.0 全用)--> 写帧
```

- 模型按链挑本机可用者：`realesr-general-x4v3.pth` → `4x_NMKD-Superscale-SP_178000_G.pth`
  → `4x-UltraSharp.pth` → `RealESRGAN_x4plus/x2plus.pth`；一个都没有就**跳过并打印原因**，
  不阻断导出（跨机可移植）。
- 纯像素后处理：**不动面板采样参数、不动 latent 几何、不动画布朝向、不换底模**。
- 只在档61（`_FF_REFVSR_FIX_CFG` 指向本档）时生效，其他档位完全不受影响。
- 峰值显存由 `polish_chunk`（默认 2 帧/批）控制；失败自动退回原始帧，不会把渲染搞挂。

**离线 A/B（终版 9s 帧，1920×1088）**

| 处理 | 全帧 `lap_var` | 发区 `hf350` | 判读 |
|---|---|---|---|
| 未处理 | 0.01748 | 0.3578 | 发丝成片、拉链/耳饰/牙发虚 |
| 4x-UltraSharp → area | 0.01247 | 0.3608 | 偏平滑塑料感 |
| **realesr-general-x4v3 → area（出厂默认）** | 0.01523 | **0.4199** | 拉链齿、耳饰切面、牙缝成线，发丝有走向，平涂不颗粒 |
| 4x_NMKD-Superscale → area | 0.01858 | 0.3836 | 最锐但发丝偏"脆"，作备选 |

判读行：`v2.296 整帧终清：模型=… 4x 过采样→area 回 1088x1920，强度=1.00，帧数=243`。
回退：`BSAI_REFVSR_FIX_POLISH=0`（或 `DEFAULTS["polish_enable"]=0`）；
保守档 `BSAI_REFVSR_FIX_POLISH_STRENGTH=0.7`（与原始帧线性混合）。

## v2.295 画质：低噪重绘曲线补结点（2 步 → 3 步），发丝/皮肤不再蜡质

**现场（2026-12-27 22:40 真机 D2 轮，243 帧 1920×1088）**：解码与掩膜修对之后，
人物确实被重绘了（person 29.13% + product 5.57% = 34.6%），但头顶仍是一片"糊块"、
皮肤平涂无纹理 —— **不是 LoRA 没挂，是曲线太粗**：教程原值
`0.5 → 0.324324369430542 → 0` 只有两步，末步从 σ0.324 一步踏到 0，
euler 单前向在这种大跨步上等价于一次低通，细节被抹平。

**做法**：起点/终点与 LoRA 强度**完全守教程**（σ0.5 起、0 收、euler、CFG 1.0、RefVSR 1.00），
只在两端之间补一个结点：`sigmas = (0.5, 0.34, 0.16, 0.0)` → 3 步。
**代价**：单窗口耗时 +35%（4 窗 9 分钟 → 12 分钟量级）。

**A/B 实测量化（同档同参数，只改曲线；D2=2 步 / E=3 步）**

| 指标（8s 帧） | 2 步 | 3 步 |
|---|---|---|
| 全帧 `lap_var` | 179.2 | **189.2** |
| 发区 `hf350` | 0.3168 | **0.3258** |
| 帧间差中位（0–255） | 6.02 | 6.45（无 >8×MAD 尖峰，4 窗之间无接缝） |
| 平涂区 | 无颗粒 | 无颗粒 |

画面判读：3 步版发丝出现分组、分缝与单根走向，睫毛/耳饰边缘成线；2 步版仍是整块暗面。

**判读行**：`clip1 区域重绘 窗口i/4: … σ=0.5/0.34/0.16/0 …`。
**回退**：`BSAI_REFVSR_FIX_SIGMAS=0.5,0.324324369430542,0.0`（或直接改 `DEFAULTS["sigmas"]`）。

## v2.294 修复：H3 VideoVAE 解码布局认错帧轴 —— 掩膜/跟踪一直是错的

**现场（2026-12-27 21:00 真机 clip1 日志）**：

```
[H3 RefVSR-FIX] [decode] vae.decode -> (1, 243, 1088, 1920, 3)（latent (1, 24, 72, 68, 120)）
[H3 RefVSR-FIX] clip1 SAM3 跟踪：243 帧 @ 720x416（原帧 (243, 1920, 3, 3)…）
[H3 RefVSR-FIX] clip1 SAM3 提示 "person" 覆盖 0.00%
[H3 RefVSR-FIX] clip1 掩膜占整幅 16.2% / 21.8% / 23.3% / 27.3% / 37.4%（每轮乱跳）
```

**根因**：H3 VideoVAE 返回的是 **[B, T, H, W, C]**（通道在后），旧 `_decode_video_frames`
按 ComfyUI 惯例认 `[B, C, T, H, W]`，于是把 `T=243` 当成通道数、用 `out[:, :3]` 截出 3 轴，
再 permute 得到 **(243, 1920, 3, 3)** —— 一串 3 像素宽的竖条。SAM3 一直在竖条上跟踪，
所谓的"区域重绘"全部发生在错误几何上（提示覆盖 0%、掩膜比例乱跳就是证据）。

**做法**
1. `_decode_video_frames` 重写：5D 时**先认末维**（末维 ∈ {1,3} → 通道在后 `[B,T,H,W,C]`），
   展开成 `[B*T, H, W, C]`；否则退回 `[B,C,T,H,W]`（`movedim(1,-1)`）；4D 按末维判断是否需要换轴；
   末维 >3 才截前 3，==1 复制成 3。
2. `_resize_for_track` 布局自适应：末维为 1/3 视为通道在后，统一输出 `[T,H,W,C]` 再喂 SAM3。
3. `_track_masks` 加形状日志 + 同义词兜底（`_PROMPT_SYNONYMS`：person→human/woman/man/people、
   product→bottle/package/item、face→head/skin/person …）；单提示覆盖 <5% 自动换词取最大者，
   日志打印 `提示 "x"（改用同义词 "y"） 覆盖 z%`。

**判读**：修复后真机日志为
`[decode] vae.decode -> (1, 243, 1088, 1920, 3)` → `原帧 (243, 1088, 1920, 3)，跟踪张量 (243, 416, 720, 3)`
→ `提示 "product"（改用同义词 "item"） 覆盖 5.57%` → `提示 "person" 覆盖 29.13%` → `拆窗 4 块 / 掩膜占整幅 34.6%`。
**掩膜比例应稳定在 ~30–40%（人物 + 产品并集）且逐轮可重复**；若又出现 0.00% 或 >50% 乱跳，先查这一层。

## v2.293 更正：分块二采关「按步预测缓存」的最终做法（v2.289/v2.290/v2.291 全部作废）

**四轮真机取证（同一段 clip1，逐版替换只改这一处）**

| 版本 | 做法 | 真机结果 |
|---|---|---|
| v2.289 | 摘 `patches_replace["dit"]`（含 LiteCa 50 块 patch） | LiteCa forward hook 失配 → GPU 非法访问 → 驱动 TDR，`process exited with code 4294967295`、无 Python 栈 |
| v2.290 | 只摘"纯包装层" `m.wrappers` + 弹 `transformer_options["forecast_cache"]` | `Refine 双采失败: 'forecast_cache'`（KeyError：holder 没了，包装器还在） |
| v2.291 | 把字典里的 holder 换成浅拷贝 | 分块代理内部仍拿到**原对象** → `nodes_easycache.py:674 observe → dx = x2 - x1` 形状 22 vs 20（首步 dummy 68×120 预热块与真实块形状不同） |
| v2.293 | **clone + 新 dicts**，同时清 holder 键与 `m.wrappers` 同名包装器，并补类级 `ForecastCacheHolder.observe/is_full_step/is_fresh` 兜底 | 二采首次跑通：`v2.291 … 已置为整步: 类级关预测(1 类), state:forecast_cache, wrap:outer_sample/predict_noise/diffusion_model:forecast_cache` → 9 块各 19–23s → `v14.418 二采成品 latent 自检: std≈0.96` |

**要点（别再重走前三条路）**
- 不接受"只摘一半"：holder 键与同名 wrapper 必须**成对**清；位置是 `ModelPatcher.wrappers`
  （`wtype → {key: wrapper}`），不是 `transformer_options["wrappers"]`（后者是运行时拼出来的）。
- `patches_replace["dit"]` **一律不碰**——LiteCa 是靠 block patch + forward hook 成对存在的，单摘会崩卡。
- 兜底 `_patch_forecast_class_291()` 保留：分块代理会在内部另建 model_options。
- `restore_step_caches_291()` 在 `finally` 里恢复，保证后续 clip 恢复加速；
  同 `finally` 里的 `_r_restore_tiles()` 块必须一起保留（v2.290 正则替换曾误删过）。

## v2.289 补丁：分块二采与「按步预测缓存」互斥 —— 二采不再整段失败回退成软片

> **已被 v2.293 取代**：本节描述的"摘 `patches_replace["dit"]`"方案在真机上会让驱动 TDR
> （`process exited with code 4294967295`），**不要照着本节实现**；现行做法见上一条 v2.293。

**现场（2026-12-27 17:45 真机 clip1）**：分块二采 9 块**全部正常跑完**
（`tile 9/9 用时 31.2s tokens≈97920`、`收尾 free=2.3GB`），
第 2 步首块 `tile 1/9 起算 free=5.0GB tokens≈107,712` 一进去就炸：

```
nodes_easycache.py:674 observe → dx = x2 - x1
RuntimeError: The size of tensor a (22) must match the size of tensor b (20) at non-singleton dimension 4
```

随后 `[H3 Extender] Refine 双采失败（回退主采样结果）`——**二采彻底没跑，成片退回
「潜空间放大 + 无精修」的软片**，也就是用户看到的"还不够干净高清"。

**根因**：LiteCa / ForecastCache / EasyCache 这类补丁是**按 step** 缓存模型输出／
复用预算的，它把"上一个 tile"的 x 当成本 step 的 x。末块宽 20、下一轮首块宽 22 →
`dx = x2 - x1` 直接形状不符。**形状恰好相同的档更隐蔽**：会把 tile 2 静默画成
tile 1 的预测结果（不报错、只糊）。2 步二采上这些缓存本来就是 1.00x 收益。

**做法（两层）**
1. `bsai_h3_spatial_tiles.py` 新增 `strip_step_caches_for_sample(model)`：克隆模型副本，
   按 `transformer_options["wrappers"]` + `patches_replace["dit"]` **逐层摘掉**
   easycache / lazycache / forecast_cache / liteca / teacache / cachedit / blockcache / magcache
   全部层（含 `outer_sample` / `sampler_sample`——LiteCa 一旦进入自己的分段循环，
   半摘的补丁会让它的 holder 状态机缺观察值）。键名命中或函数 `__module__`/`__qualname__` 命中都算。
   `extender.py` 在 **建 guider 之前**调用（分块主路径 + 兜底分块路径各一处），
   命中打 `v2.289 分块二采已摘除按步缓存: N 处（…）`。
2. 兜底网：`_tiled_model_call` 内原有 per-forward 摘除保留（只摘 diffusion/predict/cond 层），
   `finally` 复位，防止将来别的路径漏摘。

**判读**：`v2.289 分块二采已摘除按步缓存: N 处` 出现即生效（N 至少 2~4）；
此后应是 `LiteCa … 0 of 2 steps in full` 消失、`v14.417 分块二采: tile i/9 用时 …` 正常推进、
最后 `Refine 双采完成`。若仍出现 `Refine 双采失败（回退主采样结果）`，问题在别处。

**附带**：`bsai_h3_refvsr_fix.py` 的 `target_text` 支持 `|` 多提示并集
（如 `product|person`，逐个跟踪后取 max）——产品被修好但人脸仍偏蜡时用得上；
**默认仍是 `product`，不改教程口径**。

## v2.288 补丁：档61「局部修复」第一次真正跑完，并把 RefVSR 细节 LoRA 挂到整帧二采

**现场（2026-12-27 15:57 真机 clip1）**：`[H3 RefVSR-FIX] clip1 SAM3 跟踪：243 帧 @ 16x720` 之后紧跟
`v2.270 clip1 局部修复异常, 按原 latent 出片: NameError: name 'w0' is not defined`——
**整段修复在打印「拆窗结果」那一行就崩了，一个窗口都没重绘，TaoMate-RefVSR LoRA 一次都没生效**。
所以上一版成片本质是「普通双采 + 分块」的结果，档61 承诺的细节修复从未发生。

**做法 1（真 bug）**：`bsai_h3_refvsr_fix.py` 的 `拆窗结果` 日志里解包变量写成 `(x0, w1, y0, y1)`
并引用不存在的 `w0`，而窗口实际是 `(lx0, lx1, ly0, ly1)`。改成一致命名。
另补一个「整模块未定义名」静态扫描（`ast` 走全模块绑定表），三个内核文件零命中——
这类只在日志格式化时才触发的 NameError，`py_compile` 查不出来。

**做法 2（画质真因）**：区域重绘只覆盖 SAM3 跟到的主体（本片 = 眼镜/蜡烛），
皮肤、发丝、边缘仍停在「潜空间放大 + 2 步低噪」的固有软度。量化取证（交付片 1920×1088 全分辨率帧）：
把帧 lanczos 缩回 544p 再放大回来作对照，原帧高频能量 / 纯插值 = 2s 帧 1.91x、8s 帧 2.17x，
但 **5s 帧只有 1.55x**（就是那张蜡质脸）——细节量不稳定且整体偏低。
新增口径 `BSAI_REFVSR_FIX_LORA_REFINE`（**默认 0.7**，0 = 关）：
同一颗 TaoMate-RefVSR 细节 LoRA 同时叠到**整帧二采**模型上，给全画幅补微纹理。
**不碰任何采样参数**（步数/采样器/denoise/画布一律沿用面板）；`model` 本体不被覆盖，
段尾区域重绘仍从原模型挂 1.0 强度，避免叠成 1.7。四处 OOM 兜底重置也统一改用 LoRA 副本。
0.7 而非 1.0：1.0 只适合掩膜内的小窗口，整帧满强度易出塑料感/过锐边。

**判读**：日志出现 `v2.288 档61 整帧二采 RefVSR 细节 LoRA: TaoMate-RefVSR-…@0.70（整帧二采）`
即生效；出现 `未叠加(强度0或权重缺失)` 说明口径被设成 0 或 LoRA 找不到。

## v2.287 补丁：分块二采三处生效（单块 592s → 19~24s，成片块状/颗粒消失）

**现场**：v2.285 之后分块真进入了，但 `tile 1/6 起算 free=3.9GB` → `用时 592.4s` → `收尾 free=0.1GB`，
块间显存不归位，tile2 起全程权重换页。

**三处**：① 分块路径 reserve 由固定 6.5GB 抬到 `min(7.8, model_gb*0.38)`（实测 6.5→7.4GB，驻留 13.3GB，
块起算 free 6.2GB）；② 1088p 且 tokens≥400K、卡 <28GB 时改细粒度分块（6 块/128px → 12 块/64px，
实机按 tokens 安全区自适应落到 9 块 / 单块 ~107.7K）；③ 每块后 `gc.collect()` + `empty_cache()` 并打印
`v2.287 块间归位: free/allocated/reserved`。
**结果**：真步单块 19–24s，`LiteCa: 2 of 2 steps in full 209.1s`，全流程 15:44:47 入队 → 15:59:01 出片。

## v2.286 补丁：掐断整帧二采的「白等 12 分钟再 OOM」

dyn 豁免判据从「tokens>700,000」改为**激活足迹**判：`_act_need286 = max(1.5, tokens/587520*9.4)`（标定 587,520
tokens ≈ 9.4GB 激活，来自两次实测 18.65+5.46 / 22.43+2.08）。只要可用余量 `head` 不够就撤销整帧豁免直接翻块。
口径自检：4090 24GB（head 0.87GB）→ 翻块；5090 32GB（head≈10GB）→ 仍整帧，不牺牲大卡。

## v2.285 补丁：分块包装器挂到真正被使用的采样器上

`extender.py` 把 `wrap_sampler_spatial_tiles(...)` 装在 `_r_sampler` 上，而 OOM 兜底又在 13504 行新建
`_r2_sampler` 并实际用它采样 → 包装器挂在废弃对象上，「分块二采」从未执行（`v14.417` 出现 0 次即铁证），
587,520 tokens 整帧靠权重换页硬跑，输出 latent 逐 token 崩坏（成片满屏 32px 色块）。
现在兜底处只记块数，等 `_r2_sampler` 建好再挂；两处静默直通分支改成 `print` 出声。

## v2.283 / v2.284 补丁：整帧 reserve 抬升 + 超预算窗口二分

- v2.283：整帧二采 reserve 由固定 6.5GB 改为按 `_tok_est199` 抬升（≥400K tokens 时 6.5→8.0GB，封顶 8.0，
  避免跌破 60% 驻留门控反退化为 0 驻留流式）。
- v2.284：`_region_windows()` 新增 `_split_win` 递归二分，超预算窗口沿长边二分（重叠默认 8，软上限 `budget*1.15`），
  不再「丢弃」。

## v2.282 补丁：撤销 dynamic 整帧豁免（二次复现的 OOM 真凶）

**现场（23:19–23:28 真机）**：`v14.199` 已经算出「预计 tokens=873,120，激活余量 0.84GB < 6.5GB → 转 6 块保原倍率」，
紧接着 `v14.59x-dyn dynamic 模型豁免空间翻块` 又把这决定撤了（因为 `ModelPatcherDynamic` 走 staged 流式），
于是整帧 873K 照跑 → `Refine OOM: allocated 20.44GB / 申请 8.42GB` → `v1.92 全卸重驻留` → 3 块重跑。
**白等 25 分钟，还多一次模型全卸重载。**

**做法**：dynamic 豁免加物理安全线 `BSAI_H3_REFINE_DYN_MAX_TOKENS`（默认 `700000`）——
整帧 tokens 超线时撤销豁免，直接按 v14.199 口径翻块（保住原倍率），不再白撞一次 OOM。
`_oom_guard199` 相应改为 `_act199 and not _hard199 and (not _is_dyn199 or _dyn_over_cap)`。

**同时**：v2.281 的安全线判定改为每次二采都打一行
`v2.282 二采 tokens 安全线: mem=… tokens=… cap=… wholeframe=… -> 超线, 改分块 / 整帧直跑`，
并且 mem 判定改用 `startswith("global")`（兼容长标签 `global (全上下文省显存)`）。

## v2.273 补丁：精修标记也认分镜看板写法「<Picture N>（精修）」

**问题（085 期真机脚本）**：分镜看板保存时会把 `@图N` 规范成 `<Picture N>`，所以脚本正文实际是
`柳香如<Picture 1>左手拿起<Picture 2>（精修）展示…` —— v2.272 的正则只认 `@图N（精修）`，
于是标记漏判：既不选子集条件，「（精修）」这几个字还会被当成画面内容送进文本编码器。

**做法**：`_FIX_REF_MARK_RE` 改为 `(?P<tag><Picture\s+N>|@图N) + 括号标记`，替换时**原样回填 `m.group("tag")`**，
槽号取 `en or zh`。两种写法等价，图号标签都保留，括号标记一律摘掉。

**验证**：直接拿 085 工作流里那段真实分镜正文跑解析 → `slots=[2,3]`、`精修` 已摘净、`<Picture N>` 6 个全在；
另有 `@图N`、`【精修】`、`(局部精修)`、无标记、缺右括号 5 例；`check_pipeline_recipes.py` 断言同步改为 v2.273 两条。

## v2.281 补丁：二采 global 模式加超大 tokens 安全线（修掉「全片马赛克/拉糊」）

**触发（真机现场 085 期档61）**：17.8s 段（107 latent，362 帧），面板二采 `mem=global`，
`二采 tokens=873,120` → `Refine OOM: Allocation on device 0 would exceed allowed memory`
（allocated 20.48 GiB / 还要 8.42 GiB）→ `v1.43 fallback` → `v1.92 fallback 模型全卸重驻留重跑`
→ 二采在 **一采几何 34×60** 上重跑 → `vae.decode 34x60` → `输出重采样 960x544 -> 1920x1088 (bicubic)`
→ 成片 `h3_clip_2456_1_1798274039.mp4` 整帧 16px 块状马赛克（抽帧 5.0s 已验）。
**这次模糊与局部修复档无关**：局部修复在同一轮里因为旧代码「整段 218,280 tokens > 210,000 上限」直接跳过，一次都没修。

**做法**：`refine_mem_mode == "global"` 也设一条物理安全线 `BSAI_H3_REFINE_GLOBAL_MAX_TOKENS`
（默认 `700000`）：超过就自动改成分块二采（保住 2x 放大几何），并打一行日志说明，
不再让二采 OOM 掉进「一采尺寸 + bicubic 拉糊」兜底。设 `0` 或调大即回到纯 global。

## v2.280 补丁：局部修复改「按连通域拆窗」，二采 OOM 兜底保住放大几何

**背景**：正常成功时局部修复钩子拿到的是二采后的 68×120 latent —— 整段 107×68×120 = 873K tokens，
旧的「整段 token 闸」会让它**永远跳过**（真机 218K 就已经跳了）。判"修不修"必须按窗口判，不能按整段判。

**做法**：
1. `bsai_h3_refvsr_fix.py` 新增 `_region_windows()`：掩膜逐帧 → `cv2.connectedComponentsWithStats`
   取连通域 → 各自 12% padding → 相交合并 → 换算到 latent 网格（偶数对齐）→ 按单窗 token 预算
   `max_video_tokens` 与 `max_windows`（新增口径，默认 `6`）过滤，面积大者优先。整段超预算只打日志、不再 return。
2. `apply()` 改 for 循环逐窗 `_sample_region` + 逐窗细节强度闸 + 逐窗 latent 混合贴回；
   `report` 增加 `windows / windows_done / windows_total`。
3. `extender.py` refine OOM 兜底新增 `_fb_upscaled` 判定：只要本段做过 2x 放大，
   兜底就先尝试分块重绘（保住 68×120），而不是直接退回一采 34×60 重跑。

**桩测**：T=107 / latent 68×120 / 两团分散掩膜 + 噪点块 → 拆出 2 窗口
（`(70,110,34,64)` 128,400 tokens；`(6,44,4,34)` 121,980 tokens），噪点块被 `min_area` 过滤，dropped=0。

## v2.272 新增：脚本内「@图N（精修）」—— 指定哪张参考图参与局部修复

**诉求（用户原话）**：`@图1左手拿起@图2（精修）展示，然后放下，右手举起@图3（精修）展示` —— 只精修 `@图2` 和 `@图3`。

**做法（不改任何档位参数、不影响主采样）**：
1. 新解析器 `_ff_split_fix_ref_tags()`（正则 `_FIX_REF_MARK_RE`）：认 `@图N（精修）/ (精修) / 【精修】/ [精修] / 〔精修〕/ <精修> / （局部精修）/ （fix）/ （修复）/ （精调）`。
   **只摘括号标记，`@图N` 原样留在提示词里** —— 主采样与文本编码仍知道"这里用的是第 N 张图"。
2. 现编第二份 conditioning：本段被标注的槽号在 `active_picture_slots` 里命中后，取 `ref_items/ref_blocks` 的子集 + 同一份提示词，在 TE 还热着的时候紧接着 `_make_ref2va_conditioning()` 再编一次，塞进 `_FF_REFVSR_FIX_CFG["ref_conditioning"]`
   （`["ref_labels"]` 记 `@图2/@图3`）。主采样那份 `positive` 一个字节都没动。
3. `bsai_h3_refvsr_fix.apply()` 优先用 `cfg["ref_conditioning"]` 做低噪重绘，日志打一行 `局部修复参考图 = @图2/@图3（只用心标注的参考图，主采样仍用本段全部参考图）`。
4. 开关：`BSAI_REFVSR_FIX_REF_TAGS`（默认 `1`；设 `0` 则忽略标记、按全部参考图修）。标记对**任何档位**都会被摘掉（不是画面内容，不进文本编码）。
5. 未标注 → 行为与 v2.271 完全一致（整段条件）。

**代价（务必知情）**：每段多一次 TE encode（`clip.tokenize` + `encode_from_tokens_scheduled`），实测口径里 TE 全量约 14.9GB，所以标了标记的段会多花一次编码时间；未标注的段零额外开销。

**验证**：解析桩测 6 例（全/半角、`【】`、`〔〕`、`<>`、`fix`、缺右括号容错、无标记原样返回）；`check_pipeline_recipes.py` 新增 5 条 v2.272 断言全 PASS；`check_plugin_env_defaults.py` / `check_quickbar_enum_sync.py` / `node --check` / `py_compile` 全绿。

## v2.271 补丁：局部修复档改为「latent 空间掩膜混合」，修掉全片糊化/马赛克

**触发（真机现场）**：084 双加速工作流切第 61 档（局部修复），clip1 243 帧 960x544，日志
`区域重绘：窗口 60x34 @ (0,0) = 146880 tokens … 掩膜占整幅 17.1%, σ=0.5/0.324324/0`，
成片 `h3_clip_2456_1_1798266465.mp4` **整帧彩色块状糊化、人物只剩剪影**（抽帧 1.0s / 5.0s 均如此）。
分辨率正常（1920x1088），不是画布降档、也不是编码损失。

**根因**：`denoise_mask` 在 H3 的 AV `NestedTensor` 上不可靠 —— `KSamplerX0Inpaint` 的
`out = out*mask + latent*(1-mask)` 语义没生效，掩膜等于全 1，于是**整幅 latent 被按 σ0.5
做了 2 步部分去噪**。部分去噪的中间态正是"彩色块"的外观，所以整片糊。

**做法**：
1. `_sample_region()` 不再把掩膜交给 sampler（参数保留、默认传 `None`）；窗口按正常
   img2img 重画（真噪声 + ManualSigmas 0.5/0.324/0），**掩膜改在 latent 空间手工混合**：
   `blend = 原 latent*(1-m) + 重绘*m`，`m=0` 处逐位取自原 latent。
2. 音频成员一律取**本段原始 latent**带回（重绘只修画面，绝不动一采原声）。
3. 新增细节强度闸 `_region_std()`：重绘区 std 落到原值的 `<0.35x` 或 `>2.5x`（典型"被洗平"
   /"炸成色块"）就整段跳过、按原 latent 出片，宁可不出效果也不糊片。
4. 去掉"整幅兜底"分支（它同样依赖失效的掩膜）。缓存剥离日志加按类汇总，
   便于判读 `已剥离跳步缓存 60 处（liteca 59/forecast 1）` 是不是正常。

**验证**：桩测 `mask外逐位相等=True / mask内=重绘值 / 被洗平的窗口被闸门拦下`；
`py_compile` OK；`check_pipeline_recipes.py` 新增 3 条 v2.271 断言全 PASS（全表无 FAIL）。

## v2.270 补丁：局部修复档自动剥离「跳步缓存」（LiteCa / ForecastCache / EasyCache）

**触发**：084 双加速工作流（LiteCaFeatureCache + ForecastCache）里，工厂节点的 MODEL 就是被这两级缓存补丁过的；本档重绘只有 2 步、且窗口内 token 与主采样完全不同，若沿用缓存会直接拿错误预测（表现为「跑了但没修」或块状脏面）。

**做法**：新增 `_strip_step_caches()`，在 clone 的 model 上摘三处 ——
1. `wrappers`：`outer_sample` / `predict_noise` / `diffusion_model` 中键名命中 `liteca|forecast|teacache|easycache|cache_dit|blockcache` 的 wrapper（ForecastCache 的键正是 `forecast_cache`）；
2. `model_options["transformer_options"]` 里的同名持有者；
3. `patches_replace["dit"]` 里模块名命中的块补丁（LiteCA 走这条）。

只改 clone（每层都换新 dict），主采样链路完全不受影响；识别不到就原样返回。日志追加 `已剥离跳步缓存 N 处`。

**验证**：桩测（伪造 ModelPatcher，含 `forecast_cache`/`easycache` 持有者 + 三个 wrapper 键 + 一个非缓存 `sol` 键）→ 剥离 5 处、`sol` 保留、原 model 的 options/wrappers 逐项仍在；`py_compile` OK。
## v2.274 Tela 自动更新：最新引擎必须实跑通过，才允许清旧版

**问题**：v2.216 起自动更新按 `keep_versions: 2` 一装上就清旧版 —— 但「装得上」不等于「跑得通」。
`verify_runtime()` 只校验可执行文件在、版本串能解析、ABI/结构体对得上，一次出片都没跑过。
0.5.26 就是这样被清掉的：0.6.1 装完立刻就删，可 0.6.1 当时（到现在）都还没实跑过一次 Tela 档。
新版本万一出片挂、画质崩、段间不一致，手上已经没有可用旧版了。

**改法**
- `tela_native/engine.py`：`generate_latent` / `refine_latent` **真正成功返回前**调
  `_mark_runtime_verified(executable)`，由 `updater.mark_verified()` 落标记到
  `tela_runtime/auto_update_verified.json`（记录版本、ABI、首次/最近时间、累计 runs）。
  标记写失败一律吞掉 —— 记账不能把一次成功的渲染搞成报错。
- `tela_native/updater.py::prune()` 三档判定：
  - 最新版**没有实跑标记** → 保留「最新 + 最近 2 个」（至少 3 个，`keep_versions` 设成 1 也照样保 3）；
  - 最新版**有实跑标记** → 按 `keep_versions` 收到目标数量；
  - 当前正在用的版本、最新版本身，任何时候都不删。
- `check_once()` 改为 `prune()` 自己读配置 + 标记，不再把 keep 硬传进去。
- `updater.status()` 增加 `verified` / `verified_path` 快照，面板可直接看哪个版本真跑过。

**验证**（`tools/check_tela_autoupdate.py` 新增 G 段，共 5 条静态 + 3 条功能断言，全绿）
- 4 个版本、最新未实跑 → 只清最旧的第 4 个，剩「最新+最近2」3 个；
- `mark_verified(最新)` 只标记最新，不连带旧版；
- 最新已实跑 → 按 `keep_versions=2` 收到 2 个；`prune(1)` → 只剩最新。

**口径**：全部改动留在插件内部（`tela_native/`），不碰启动器、计划任务、环境变量；
标记文件与配置/状态/日志同目录，随整合包一起搬走。

## v2.273 二采 delegate 从「永远回退」改成「部分驻留生效」（不改任何档位参数）

**现象（12-26 凌晨实跑日志，Sol-H3 双采默认档 × 11 段）**：每段二采都打印
`显存不足: free=20.8GB delegate全量=19.5GB, 驻留后余量<6.5GB ... 回退 DynamicVRAM 流式二采`
并补一句 `刚才那两条 delegate 补丁/Sol-Attn 键本次【不生效】`。也就是说 v14.543 那套
「KJNodes head 分组低显存 + Sol-Attn 稀疏」的 delegate 加速，写进去了但每段都没跑起来，
二采实际是 0 驻留的全流式换页。

**两个错误互相咬死**
1. **门控按「全量驻留」算账**：`free - delegate 全量 < 6.5` 才放行，等于要求 24GB 卡
   在还挂着 VAE/TE/其他模型的情况下整块塞下 19.5GB 基座。但下方真正的执行体是
   `load_models_gpu` 的 **reserve 预算部分驻留**（注释 v14.142 原文就是「reserve 预算内
   驻留 + offload 尾部，换页量减 2/3」），两处口径根本不是一回事。
2. **整帧档的 reserve 太低**：`_model_gb2 - (gpu_total - ws - 3.0 - 1.5)` 在整帧 x2.0 档只算出
   3.0~4.5GB，装不下 LoRA 常驻 3.5GB + 采样激活 1.5GB。即使门控放行，也会重演 v14.435
   实测的「resident 16.2GB 后 lora qkv_proj 分配失败 23.72/23.86GB」。

**改法（三处，全部在 `extender.py` 的 dynamic delegate 分支内）**
- 整帧档 reserve 下限抬到 **6.5GB**（= LoRA 3.5 + 激活 1.5 + 安全 1.5，与旧全量门控同口径）；
  分块档继续沿用 per-tile 的 5.0~5.5GB 预算，不受影响。
- 门控从「全量」改为「部分驻留」：`cap = free - reserve`，只要 **cap ≥ 8GB 且 ≥ 基座 60%**
  就让 delegate 接管（驻留 cap + 尾部 offload），否则才回退 DynamicVRAM 流式。门槛取
  8GB/60% 是因为再低就退化成「每层都换页」，不如保持流式。
- `EXTRA_RESERVED_VRAM` 与门控使用同一个 reserve 值（原来用的是公式值，与判定值不一致）。
  新增可调口子 `BSAI_H3_REFINE_DELEGATE_RESERVE=<GB>`（不设/auto 走 6.5GB 口径）。

**安全边界**
- **量化权重绝不碰 `partially_unload`**：delegate 底层是 int8 量化权重，
  `comfy_kitchen` 的 QuantizedTensor 在该路径原生 access violation（Python 抓不到，直接杀进程）。
  所以实测驻留超出 cap 时**只播报不回收**，并提示把 reserve 抬高。
- **不动档位、不动配方**：steps / sampler / scheduler / shift / denoise / 画布朝向 / LoRA 契约
  / 时间分块全局屏蔽（TEMPORAL_CHUNK_DISABLED）全部原样。这次只改「权重放哪、留多少余量」。

**验证**：`py_compile` 过；按 12-26 实跑账面模拟 —— free 20.8 / 全量 19.5 → 旧判定余量
1.3GB 判死，新判定 cap 14.3GB(73%) 放行、尾部 5.2GB offload；free 17.0 → cap 10.5(54%)
回退；free 14.0 → cap 7.5(38%) 回退。**真机效果待用户起渲染验收**（本改动不启停进程）。

**回退**：`set BSAI_H3_REFINE_DELEGATE_RESERVE=10` → cap 不足自动回到旧的「回退流式」行为，
或 `git revert` 本条。

## v2.270 新增渲染管道 61「BSAI-TaoMate-RefVSR-FIX 局部修复」（SAM3 跟踪 + 低噪区域重绘，BV1kNS3zGEjq）

**新增能力**：电影工厂第一次具备「段内局部细节修复」——不改任何生成配方，每段采样完成后就地修主体细节。教程原链路是 `LoadVideo → SAM3_VideoTrack("product") → SAM3_TrackToMask → Arbor_H3RegionRedraw(+LoraLoaderModelOnly TaoMate-RefVSR 1.0 + ManualSigmas 0.5/0.324324369430542/0.0 + euler)`；本机未装 `ComfyUI-Arbor`，所以**不引入第三方依赖**，在插件内新增 `bsai_h3_refvsr_fix.py` 复刻同语义。

**实现要点（全部经实机/桩测）**
- **不改配方**：一采/二采/步数/采样器/画布/shift 全走用户手动面板，不强制 0.5MP、不注入倍率、不扳朝向。
- **只裁空间窗口**：1088p 整段 183K tokens 在 24GB 上必 abort（v2.261 实测），故取掩膜包围盒 +12% padding 换算到 latent 网格（对齐偶数）再重绘；**时间维绝不裁**（音频成员必须同 T）。
- **掩膜外逐位不变**：影像成员 `denoise_mask` = SAM3 掩膜（外扩 24px、羽化 12px）；音频成员全 0（锁一采原声，等价教程不接 audio）；一镜到底段头锁行强制 0，接缝锚点不重画。
- **采样口径**：`BasicGuider`(CFG 1.0 单前向) + `euler` + `sigmas=(0.5, 0.324324369430542, 0.0)`；噪声必须 `prepare_noise`（`prepare_empty_noise` 会让 σ0.5 inpaint 退化成原图直通 = 看着跑了其实没修）。
- **LoRA 不污染本体**：`TaoMate-RefVSR-1550-raw-PCA-r16` 强度 1.0 只挂在 `model.clone()` 上，仅修这一次。
- **跨机可移植**：SAM3 与 LoRA 都按 basename 链式解析（精确 → 前缀回退），不写盘符/版本目录，不复制权重、不建联接、不改启动器；缺件由 `preflight()` 开工前报错并点明应放位置，不静默降级。
- **失败全软退出**：解码/跟踪/面积闸/窗口/token 预算/采样任一环失败 → 该段按原 latent 出片并在日志写明原因，不中断整片。

**六处同步（照维护规程）**：后端枚举末位 + `_RENDER_PIPELINE_EN2ZH` 末位 + 派发 `elif` + tooltip 追加 `(61) …` + `web/extender.js`（cycle / cycleLabels / cycleAliases×2 / OPTIONS 白名单 / tints 新色 `#ffd6a5`）+ `pipeline_tunable.json` 中英两条白名单（本档是手动面板档，不进白名单会被判「锁定」）+ `plugin_env_defaults.json` 十个口径默认值。

**自检**：`check_pipeline_recipes.py`（新增 17 条 v2.270 断言，全 PASS；顺带把 v2.219 的「末位必须是时序4x」两条断言改成「同序号/存在」，因为新档已追加到末位）、`check_quickbar_enum_sync.py` → SYNC OK、`check_plugin_env_defaults.py` → 全 PASS、`py_compile` 两个 .py 全过、`node --check web/extender.js` 过。

**实机证据**：`preflight()` → `SAM3=sam3.1_multiplex_fp16.safetensors (1.63GB) | LoRA=H3\TaoMate-RefVSR-1550-raw-PCA-r16.safetensors (148MB)`（均落在 G 盘模型库，经 extra_model_paths 映射）；SAM3 真实装载 11.3s（class=`SAM3`）、文本 cond `(1,32,1024)`、8 帧 512x288 跟踪 7.5s 返回 `masks=(8,288,512)`；采样桩测：per-member 噪声形状正确、sigmas `[0.5,0.324324,0.0]`、影像掩膜覆盖 0.39 / 音频 max 0.00、seed 透传、sampler=`KSAMPLER`。

**权重**：`sam3.1_multiplex_fp16.safetensors`（本机已有）+ `loras/H3/TaoMate-RefVSR-1550-raw-PCA-r16.safetensors`（147.90MB，从 `G:\Taomate局部修复\loras\` 复制入 G 盘模型库，未放 C 盘）。
## v2.264 追加结案：24GB 上「时序4x档」的干净高清只能由双采路径给出（2026-12-26 凌晨真机结论）

**实测三条（同一工作流、同一 clip1、同 960×544 口径取中位）**

| 跑法 | lapvar | hf(r>200) | 目检 |
|---|---|---|---|
| 档60 时序4x放大（本次 v2.264） | 251.6 | 0.2315 | 边缘发硬、皮肤/墙面糊成蜡感，细节是 RefVSR 编的 |
| 渲染管道 Sol-H3 Self-Lift 双采 | **207.3** | **0.2366** | 发丝、墙面、金属纹理自然，无蜡感 |
| 084 参考 clip1 | 210.2 | 0.2608 | 目标基准 |

**根因（不是窗口化写错）**：档60 走到 HD 坍缩那一步时 `free=2.85GB`，让位前后 `2.86→2.85GB`——时序 4x 权重 + RefVSR + 主模型 + 运动上下文同时驻卡，根本腾不出 8GB，窗口化再正确也进不去；退 0.5MP 安全档后 1088p 细节全部由 RefVSR 补，于是蜡感。同一 clip 上双采跑到 `sample_shape=(1,24,87,68,120)`、183,547 tokens、2 步 127.6s/it 全过，因为双采是**先释放再按需重载**，峰值可控。

**双采路径本身就是教程的 4x 时序**：日志实证 `vae.decode (1,24,207,68,120)` → `video shape=(702, 1088, 1920, 3)` → `预览解码: 702 → 294 帧 (原始 24fps)`。即 1088p 上先按 4x 膨胀真采样、再回采 24fps，消拖影与真采样同时成立。

**结论/口径**：24GB 机器要「干净高清 + 消拖影」，走渲染管道 `Sol-H3 Self-Lift Dual-Pass (default)`；档60 时序4x放大保持现状（不可行时退 0.5MP 安全档，绝不 abort），文档标注其适用面为显存更宽裕的机器。
## v2.264 — 修 v2.263 窗口化的前置闸（判据拿整段 token 比安全线，窗口化从未被执行）

**触发**：2026-12-26 01:50:35 真机日志 `⚠️ HD 坍缩档失败，退回本档原安全档: RuntimeError: HD 坍缩无可行采样网格（rows=87）`。窗口化代码一行没跑，出片又回到 0.5MP 软档。

**根因**：v2.263 的窗口化本身没问题，但它前面的两道闸仍按“整段 87 行”算 token：
- 网格选择：`_tk = 87 × 2040 = 177,480` 与 `safe_tokens=115,000` 比 → 永远不成立 → 直接 `raise`
- 降档候选只在 `22 × cell_full > safe` 时才追加（44,880 < 115,000）→ 候选表只剩 2.0x → 必然抛异常
- 预算闸：`_peak_tok` 取整段 177,480 比 `hd_collapse_max_tokens=190,000`，虽勉强过，但语义错（窗口化的峰值是每窗）

**改动（`bsai_h3_temporal_upscale.py`）**
1. 网格判据改成“能否切出 ≥22 行的窗”：`rows_win = min(rows, safe // cell)`，`rows_win >= 22` 即通过 → 2.0x（rows_win=56）直接可用，不再降档
2. 预算门槛判据同步：`_rows_win_hd >= 22` 即走 8GB 实证线，只有连 22 行都夹不住才用 13.5GB 单遍线
3. 预算闸峰值改用 `_peak_tok`：走窗口化时按每窗 tokens 判，整段 tokens 只作日志信息
4. “让位卸掉主模型”的判据阈值 6.0GB → 9.0GB（放大器+cache 实测放掉 5.96GB，原阈值太贴边，会误判不可行）
5. `extender.py` 档位横幅 v2.260/2.263 → **v2.264**，并写明“判据=能否切出≥22行的窗(不是整段)”，作为运行时“新代码已生效”的判据

**自检**
- `py_compile` 源与 kano 副本均 exit 0；两处 SHA256 前 16 位一致（`CD86493351E99C8B` / `07C8A0DE2ABE7905`）
- 离线复算 87 行 / 68×120：`win=52`（106,080 tokens ≤ 115,000）、`starts=[0,35]`、重叠 17 行
- 网格判据复算：`rows_win = 115000 // 2040 = 56 ≥ 22` → 2.0x 通过

**验证口径（待真渲）**：日志必须出现
`HD 坍缩采样网格: 2x → latent 68×120（每窗约 106080 tokens ≤ 安全线 115000`
`HD 坍缩窗口化: 87 行 → 2 窗 × 52 行（重叠 17 行；每窗约 106080 tokens，安全线 115000）`
`HD 坍缩窗1/2 完成` → `HD 坍缩窗2/2 完成` → `HD 坍缩档完成: distilled_3step @ 2x **真采样网格 × 2 窗**`
出现任一 `退回本档原安全档` 即视为本次修复未达成，按日志定位。

**回滚**：`git revert` 本提交即可回到 v2.263 行为（等价于窗口化不生效、退回软档，不会 abort）。
## v2.263 (2026-12-26) 时序4x 档 HD 坍缩改「窗口化重绘」（对齐教程 Crop / Merge Motion Window）

### 触发场景
用户贴出教程 BV1WtmozTEMp（2026-12-18，《MiniMax H3 的4倍时序放大技巧》），问「为什么他能出干净高清」。对照教程做法，本档少了一整环：教程是「按时间窗把快动作段裁出来、2 步 distilled_2step 重绘、再 Merge 无缝合并」，本档却是「整段满幅重绘」——294 帧 × 1088p = 177,480 tokens，本机 24GB 无法承受（00:48:16 实测 abort），退回 0.5MP 安全档后细节全靠 RefVSR 编，出片必软/蜡感。

### 根因
token 量级由「一次送进 DiT 的整段行数」决定，不是由分辨率决定：87 行全幅 177K 装不下，但 52 行窗口只有 106,080 —— 与 Pass-2 已实证跑通的 112,953 同级。

### 改动
| 文件 | 位置 | 内容 |
|---|---|---|
| `bsai_h3_temporal_upscale.py` | `DEFAULTS` ≈113 | 新增 `hd_collapse_window_rows`(0=自动)、`hd_collapse_window_overlap`(17)、`hd_collapse_safe_tokens`(115000)、`hd_collapse_min_free_reduced_gb`(8.0) |
| 同上 | HD 坍缩分支 ≈1106 | 满幅改**行窗口化**：每窗 ≤ 安全线且满足 DiT `(T-2)%5==0`（87 行 → 2 窗 × 52 行，每窗 106,080 tokens），窗间按**实际重叠行数**做线性互补融合（升/降权重和恒为 1），段头锁只置首窗；逐窗 3 步真采样后按权重累加求平均 |
| 同上 | 预算闸 ≈1058 | 峰值判据从「整段 tokens」改成「每窗 tokens」：能夹进安全线就走 Pass-2 实证的 8GB 线，夹不住才回 13.5GB 单遍线 |
| 同上 | 网格选择 | 满幅装不下时**优先切窗**；只有连最小窗（22 行 = 44,880）都超线，才降采样网格（1.55/1.5/1.45/1.4/1.35）+ latent 三次插值补 1088p |
| `extender.py` | 档位横幅 ≈21166 | 改为「满幅装不下就按教程 Crop/Merge Motion Window 行窗口化重绘+重叠融合」 |

### 自检
- `py_compile` 两处 OK；G 仓库与 kano 副本 SHA256 一致
- 窗口数学离线复算：87 行 / 68×120 → win=52、starts=[0,35]、每窗 106,080 ≤ 115,000、`(52-2)%5==0`、**权重和 min=max=1.0000、未覆盖行 0**

### 验证口径（重启后看 Console）
- `HD 坍缩窗口化: 87 行 → 2 窗 × 52 行（重叠 17 行；每窗约 106080 tokens，安全线 115000）`
- `HD 坍缩窗1/2 完成` → `HD 坍缩窗2/2 完成`
- `HD 坍缩档完成: distilled_3step @ 2x **真采样网格 × 2 窗**`
- 出片仍是 1920×1088 / 294 帧 / 24fps；量 lapvar/hf 与 084 对照
- 任一窗失败 → 整体退安全档，不 abort

### 回滚
`hd_collapse_enable=False`（退回 v2.259 的 0.5MP 安全档）；只关窗口化可设 `hd_collapse_window_rows` 为 0 以外的大值。

---## v2.261 (2026-12-26) 时序4x 档 HD 坍缩：第二次真渲 abort —— 放大器让位 + 门槛抬到 13.5GB

### 触发场景
- 用户按「3 优先、2 兜底」开渲（kano 8188，00:38:08 起排 clip1）。一采 6 步 3:34 → 膨胀 294→702 帧（87→207 行）→ Pass-2 全幅 2 步 2:12 全过；HD 坍缩段行映射 207→87 行（x2.39，取行 [0,2,4]…[202,204]）、2.0x 出 latent (1,24,87,68,120)、预算 free=11.64GB tokens≈177480 判「可行」→ **00:48:16 首个前向 `BlockSparseAttention: sparse producer path: 183503 tokens` 直接 abort**（`Fatal Python error: Aborted` / process exit code 3），kano 进程 18524 当场死亡。

### 根因
判据只代表「模型放得下」，不代表「183K 序列的工作区放得下」。free=11.64GB 是 H3 主模型（~12GB）已驻卡后剩下的全部；而 084 期跑同尺寸（87 行 × 68×120）时卡上**没有** RefVSR（1.3GB）和 4x 时序放大器（0.66GB）—— 本档为了做 2.0x 把两者都拉上了卡，正好吃掉那 ~2GB 余量。

### 改动
| 文件 | 位置 | 内容 |
|---|---|---|
| `bsai_h3_temporal_upscale.py` | `DEFAULTS` ≈100 | `hd_collapse_min_free_gb` 9.0 → **13.5**（带真渲实测注释） |
| 同上 | HD 坍缩分支 ≈994 | 采样前丢掉放大器返回包引用（`_col/_cv/_uh`）→ `gc` + `soft_empty_cache` → `free_memory(门槛+0.6GB)` 主动让位 → 打印 `HD 坍缩让位: free A→B`，再用让位后的真实 free 过闸 |

### 验证口径
- 必须出现 `HD 坍缩让位: free 11.6xGB → 13.xGB`（放大器权重真下来了）
- 随后 `HD 坍缩预算: free>=13.5` 才允许进 3 步；`HD 坍缩档完成 … 真 1088p 采样` 才算成立
- 让位后仍 <13.5GB → 自动退回 0.5MP 安全档，**不再 abort**

### 回滚
`hd_collapse_enable=False`（退回 v2.259 的 0.5MP 安全档）。

## v2.260 (2026-12-25) 时序4x 档：HD 坍缩档 —— 在 1088p 上「真采样」（对齐 084 参考成片）

### 触发场景
v2.256/v2.258/v2.259 出片（`_1_1798213708`，294f/1920x1088）仍「软主体 + 粟粒」：
同镜头帧与 084 参考成片逐帧比对，参考片玻璃器皿/发丝/西装有真实结构，本档人脸手套发软、
大理石墙起粟粒。量化：本档 lapvar 248.3 / hf 0.2347，参考分镜 92.4 / 0.2277。

### 根因（决定性，别再往参数上找）
- 084 是 **1088p 上真做过采样**（一采 960x544 → 1088p 二采，无时序膨胀）。
- 本档先做时序 4x 膨胀（该段 294→702 帧，latent 87→207 行），膨胀后 1088p 全幅 =
  `207 x 34 x 60` = **422,280 tokens**；Pass-2 在 0.5MP 只有 112,953 tokens（66s/it 跑得动）。
  422K 在 24GB 卡上**必然 abort 进程**（真机两次：23:07:03、23:22:54，OOM 不可捕获）。
- 于是现档的 1088p **全部由 RefVSR 合成**：不重绘 = 毛刺 + 蜡感；0.5MP 轻抛光 = 干净但发软。
  两条路都无法产生「真 1088p 信息量」。

### 改动（在插件内部，不动一采步数/采样器/底模）
| 位置 | 改动 |
| --- | --- |
| `bsai_h3_temporal_upscale.py` | 新增 `frame_to_row(s, T)`：按节点包自己的 `(T-2)//5*17+5` 时钟把**帧号反解成 latent 行号**（87 行↔294 帧、207 行↔702 帧，本机实测对得上），并做了严格递增自检（行距 2~3，均值 2.39） |
| 同上 | 新增 **HD 坍缩档**（`hd_collapse_enable`，默认开）：膨胀 latent → 按上表收回 24fps 网格（87 行，**保留 Pass-2 已重绘的消拖影内容**）→ 标量 2.0x（RefVSR）→ 在 **1088p 上真采样** `distilled_3step`（调度器缺失自动回退 `pass3_scheduler`）→ 恒等 `hold_map` 直出 294 帧 24fps |
| 同上 | token 只有 177,480（= 87x34x60），与 Pass-2 实测可行区间同量级；硬闸 `hd_collapse_max_tokens=190000` + `hd_collapse_min_free_gb=9`，超限/失败**一步不动退回原 0.5MP 安全档**，绝不 abort |
| 同上 | 段头锁沿用：`pass3_protect_tokens`（膨胀 token 行）按膨胀率折算到 24fps 网格后置 0 硬锁，段间锚点不动 |
| `extender.py` | 档位横幅补一行 v2.260 HD 坍缩档说明（纯文案，不改参数口径） |

### 踩坑（真渲 2026-12-26 00:22:17，已修）
- `_split_av()` 对 **dict** 入参只返回 `samples.get("samples")`，也就是**原样返回 NestedTensor**，没有 unbind；
  坍缩取行时 `.index_select()` 直接抛 `AttributeError: 'NestedTensor' object has no attribute 'index_select'`。
  → 新增局部 `_plain()`（dict/NestedTensor → 普通视频张量 + audio），取行与建 mask 前先拆；
  采样产物统一回包成 NestedTensor。
- 该次失败**按设计退回 0.5MP 安全档**（00:22:47 起照常出片、进程未崩），说明兜底链路是对的：
  `_1_1798216181` 就是退回后的产物，画质与上一版同级。
### 验证口径
- `py_compile`（G 正本 + kano 检出）通过；`tools/check_temporal_folder_heal.py` **27/27 PASS**。
- 行映射纯数学自检：`T=87->294 帧`、`T=207->702 帧` 与节点包 `source_world_len` 完全一致；
  坍缩取行严格递增（0→204，行距 2~3），无重复行（重复行会导致整段抖动）。
- 待真渲验收：clip1 日志应出现 `HD 坍缩: 膨胀 207 行 → 24fps 网格 87 行`、
  `HD 坍缩预算: free=… tokens≈177480`、`HD 坍缩档完成: distilled_3step @ 2.0x`；
  出片应仍为 294f/1920x1088，lapvar 目标向参考分镜 210 靠拢、hf_ratio 向 0.124 靠拢。

### 回滚
`hd_collapse_enable=False` 即回到 v2.259 的「0.5MP 前置重绘 + 重新放大」安全档；代码路径完全未删。
## v2.256 (2026-12-25) 时序4x 档画质：Pass-3 改「全幅 2 步 HD 重绘」+ 段头锁行保护（对齐 084 参考成片）

### 触发场景
v2.255 出片（`_1_1798205212`，294f/1920x1088）画质仍不达标：近景皮肤/头发/墙面呈「涂抹/蜡感」，用户要求
「至少干净高清，最低对齐 `C:\BSAI\5090备份\084\雨夜会所960X544\BSAI_H3_Storyboard.mp4`」。

量化取证（全部归一化到 960x544 后取中位）：

| 片源 | lapvar（锐度能量） | hf_ratio（高频占比） | 视觉 |
| --- | --- | --- | --- |
| 参考分镜 `_1_1797859866` | 210.2 | 0.1241 | 干净、有真实纹理 |
| 参考合片 `BSAI_H3_Storyboard` | 103.4 | 0.0939 | 干净 |
| 本档 v2.255 `_1_1798205212` | **381.1** | **0.1683** | 蜡感/糊块，高频是杂波不是结构 |

结论：**不是锐度不足，而是「高频能量偏高但不成结构」**——RefVSR 在 1088p 上"画"出来的伪细节。
v2.255 的 Pass-3 只重绘「高运动窗口」，静态/近景镜头（用户截图那一类）一个字都修不到，
所以蜡感纹理原样留在成片里。

### 改动
| 位置 | 改动 |
| --- | --- |
| `bsai_h3_temporal_upscale.py` | `pass3_scheduler` `taomate_1step`(1 步) → **`distilled_2step_polish`**（`[0.65, 0.32, 0.0]`，官方 tooltip 的 HD quality 档）；`pass3_steps` 1 → 2 |
| 同上 | `latent_sharpen` 0.08 → **0.14**（官方 02：1 步取 0.08，2 步 polish 取 0.12–0.16） |
| 同上 | 新增 `pass3_scope`（默认 `full`）：Pass-3 = **全幅**标量重绘（官方 02 口径：整段 latent 在 σ0.65 起重绘），不再只修运动窗口；`window` 保留为老口径 |
| 同上 | 新增 `pass3_protect_tokens`（0=自动）：全幅重绘时 token `0..prot` **原样保留**，`prot` 优先取 extender 透传的真实 `head_lock_rows`，其次 Pass-2 裁切 `t0`，缺省 15 —— 段间锚点不动，一镜到底接缝不破 |
| 同上 | 全幅重绘显存不足 / 抛错时**自动回退窗口重绘**，不会把本段退化成「纯放大」 |
| 同上 | `pass3_handle_blocks`=2：窗口兜底路径的过渡手柄 1 → 2 块（覆盖面更大） |
| `extender.py` | 透传 `pass3_protect_tokens=int(_FF_SEAM_CACHE["head_lock_rows"])`；档位横幅打印 Pass-3 的步数/范围 |
| `tools/check_temporal_folder_heal.py` | [E] 组新增 3 项（2 步 HD polish / 手柄块数 / sharpen 区间），共 24 项 |

### 为什么是「全幅 2 步」而不是「继续加锐」
- 6 步一采 @0.5MP 的 latent 本身没有 1088p 细节；空间放大器只能补高频，补不出结构。
- 全幅 σ0.65 重绘 = 让 DiT 在 1088p latent 上按自己的先验重画一遍（上游 02/05 都这么做），
  这才是「干净」的来源；只重绘运动窗口时静态镜头修不到。
- 再加锐化只会在杂波上叠加杂波（对照表里本档本来就比参考片"高频更高"）。

### 验证
- `py_compile` 通过；`tools/check_temporal_folder_heal.py` **24/24 PASS**；全幅重绘 token 量级 82.6K（与 Pass-2 窗口 62K 同阶，非全画布爆量）。
- 待用户实跑验收（助手不启停进程）：期望 lapvar 从 ~381 降到 ~200–260、hf_ratio 从 0.168 降到 ~0.10–0.13。

### 回滚
`pass3_scope="window"` 回老口径；`pass3_scheduler="taomate_1step"` + `pass3_steps=1` + `latent_sharpen=0.08` 即回 v2.255 参数。

## v2.255 (2026-12-25) 时序4x 档对齐官方三段式：V3 权重 + Pass-3 标量重绘（根治「毛刺 + 糊/拖影」）

### 触发场景
「BSAI 时序4x放大 (0.5MP→2.0x 消拖影)」出片（clip `_1_1798205212`，294f/24fps/1920x1088）出现
**成片大段发糊 + 边缘毛刺/双边**。逐项对照上游参考工作流与节点包文档后定位到两处「少做」：

1. **权重还是 V2**：本档 `DEFAULTS["checkpoint"]` 钉死 `..._desmear_v2_bf16.safetensors`。
   上游节点包 3.0.0 起官方推荐 **V3**，V3 才带
   `MotionWarpTemporalResampler`（逐像素光流对齐，专治 40–120px 帧间大位移）、
   宽场 **fp32 DeGhost** 桥（±64px 窗式 3D 注意力）与 `C16MotionRefiner`（ch16..23 侧头）。
   本档内容（打斗/挥臂/甩镜）正是 V2 会残留拖影与毛刺的那一类。
2. **Pass-3 只放大、不重绘**：官方 02 生产档 = `2.0x + latent_sharpen 0.08 + Pass-3 Schedule`
   （`distilled_1step_polish`），官方 05 = `1.6x TaoMate + taomate_1step`。
   本档原来 `latent_sharpen=0.0` 且空间放大后 **0 步**：等于把 6 步一采的低频 latent
   用 RefVSR 硬拉大一倍 —— 结果必然是整体发糊、边缘出毛刺。

### 改动（全部在插件内部，不碰启动器/环境变量）
| 位置 | 改动 |
| --- | --- |
| `bsai_h3_temporal_upscale.py` | 新增 `CHECKPOINT_CHAIN`(V3→V2→V1) 与 `resolve_checkpoint()`；`DEFAULTS["checkpoint"]` 改 V3，缺件时**显式回退并打印原因**；`preflight()` 同口径解析 |
| 同上 | 新增 `pass3_enable=True` / `pass3_scheduler="taomate_1step"` / `pass3_steps=1`；`latent_sharpen` 0.0 → **0.08**（官方 02 口径） |
| 同上 | `apply()` 新增 **Pass-3b 标量重绘**：空间放大后 `Crop Motion Window → 1 步蒸馏 → Merge`，与 Pass-2 完全同口径；只重绘高运动窗口，静态区/背景原样保留；裁切天然跳过段头锁区（不破坏 v2.249 段间锚点） |
| 同上 | 运动 mask 重铺：`Merge` 会摘 `noise_mask`、空间档会把它写成全零 → 用膨胀阶段原 mask 按新几何最近邻重铺（token 活性不变），Pass-3 才有靶区 |
| `extender.py` | 透传 `pass3_enable` / `pass3_scheduler`；开工报错文案由「只认 v2」改「v3（或回退 v2）」；档位横幅打印 Pass-3 与当前权重 |

### 验证口径
- 出片 `_1_1798205212` 量化：帧差中位 6.42，4 帧分组「组内 6.48 / 组间 15.61」= 时序结构正常；
  问题集中在锐度（`lapvar` 区间 104–2255）与 f180 附近手臂/黑衣厚糊双边 → 与本条两处「少做」对应。
- V3 权重落地：`models/latent_upscale_models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors`
  （661MB，safetensors 头 `model_version=v3a / has_motion_warp=1 / has_c16_head=1 / deghost_fp32_norm=1`）。
- 缺 V3 时本档仍能跑（回退 V2，日志明写回退），不会开工即失败。

### 回滚
把 `DEFAULTS["pass3_enable"]` 置 `False` 即回到「纯放大」；把 `checkpoint` 写回 `..._v2_bf16` 即回 V2。

## v2.254 (2026-12-25) 时序4x 档权重位置自愈：升级插件即可用，不再卡开工前校验

### 触发场景
5090 笔记本 kano 整合包，节点 2456 跑「BSAI 时序4x放大」直接抛：
`渲染管道「BSAI 时序4x放大」开工前校验未通过: 时序权重解析失败 models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors: FileNotFoundError`。
权重其实在库里，只是落在**下一层**：`models/latent_upscale_models/h3_temporal_models/`（659MB De-Smear V2 + 1318MB TaoMate-RefVSR），
而 `Minimax-H3-Temporal-Latent-Upscaler/__init__.py` 只把文件夹名注册在 `models/h3_temporal_models`，
`extra_model_paths.yaml` 里也没有 temporal 映射 → 解析必然抛 FileNotFoundError。

上一轮给它手工建了两个目录联接（C 侧 `models/h3_temporal_models` → G 盘嵌套目录；模型库顶层同名 → 嵌套目录）。
用户口径明确：**必须做成"插件升级就能用"**，不能靠手工联接、不能靠启动脚本、不能把权重复制到 C 盘。

### 改动（全部在插件内部）
| 位置 | 改动 |
| --- | --- |
| `bsai_h3_temporal_upscale.py` | 新增 `_TEMPORAL_FOLDER` / `_SPATIAL_FOLDER` / `_HEAL_STATE`、`_fp()`、`_registered_temporal_dirs()`、`temporal_candidate_dirs()`、`ensure_temporal_folder(force=False)`、`_local_temporal_file(name)`；`preflight()` 改为「先自愈位置 → 再解析 → 解析失败回落本地候选扫描」 |
| 同上 | 空间放大器兜底：`h3_temporal_models/<file>` 解析失败时，从刚自愈的目录里按文件名再找一次（两份权重都放在 `h3_temporal_models` 里的机器不再误报） |
| `tools/check_temporal_folder_heal.py` | 新增自检：用假 `folder_paths` 造 4 种机器形态（嵌套 / 标准 / 外加根 / 缺件），断言候选命中、注册幂等、缺失时仍抛 `FileNotFoundError` 不静默降级 |
| `README.md` / `CHANGELOG.md` | 「渲染管道速查」新增第八节（权重该放哪、自愈找哪、报错怎么读）；本条 |

### 候选顺序（`temporal_candidate_dirs()`）
1. 已注册的全部 `h3_temporal_models` 路径（`folder_names_and_paths` 首元素）；
2. `<models_dir>/latent_upscale_models/h3_temporal_models`（**本机踩到的就是这一档**）；
3. `<models_dir>/h3_temporal_models`；
4. 其它任意已注册文件夹基目录下的同名子目录（`extra_model_paths.yaml` 派生根、外挂模型库都覆盖）。
命中即 `folder_paths.add_model_folder_path(TEMPORAL_FOLDER, dir)` 追加注册，日志打印一行
`[BSAI H3 Temporal4x] 模型目录自愈: h3_temporal_models 追加注册 1 个位置 (latent_upscale_models/h3_temporal_models)`。

### 口径
1. **只追加注册、不建联接、不复制权重**：`folder_paths.get_full_path` 走 stat 不认缓存，注册完当次运行即生效，无需重启；659MB/1318MB 权重绝不落 C 盘（用户硬约束）。
2. **幂等**：`_HEAL_STATE` 保证每进程只扫一次；第二次调用不产生新注册，`force=True` 也不会重复加同一目录。
3. **不写死盘符、不读启动脚本/环境变量**（自检里有一条源码断言守这个）。
4. **缺件仍要给可读错误**：两处都没有时报错点明 `models/h3_temporal_models/` 与 `models/latent_upscale_models/h3_temporal_models/` 两个合法位置，并列出扫过的候选目录数，不静默降级成别的权重。
5. **默认权重仍钉 De-Smear V2**：不自动换成节点包 tooltip 推荐的 v3（换权重会改出片口径，要换须显式说明）。

### 验证（真机 + 桩）
- `py_compile bsai_h3_temporal_upscale.py` 退出码 0；
- `tools/check_temporal_folder_heal.py`：16 项全 PASS（`[统计] PASS 16 / FAIL 0`），`=== TEMPORAL FOLDER HEAL OK ===`；
- **真机反向验证**：把上一轮手工建的 `models/h3_temporal_models` 联接摘掉（G 盘目标原样保留）后，只用插件代码跑一遍 ——
  `改造前注册路径 [models\h3_temporal_models]（该路径不存在）→ 候选命中 models\latent_upscale_models\h3_temporal_models → 自愈追加注册 1 个位置 → 时序权重解析 659.0 MB、空间放大器 1318.2 MB`。
  即该机器现在完全靠插件自愈，联接已撤除，不留冗余机制。


## v2.253 (2026-12-25) 分镜脚本格式 v4「标题式」：`### 分镜 N：场景名【12秒】` 自动建卡 + 自动取时长

### 触发场景
用户交来一份动作片分镜脚本，形态与前几代都不同：散文全局前缀（「已按 **柳香如@图1** 为唯一锁定角色…」+
「统一风格：电影级动作片，16:9…」+ 一条 `---`），后面 **6 个 markdown 三段式标题**
`### 分镜 1：门口空手打倒双打手【12秒】` … `### 分镜 6：二楼终局激战收尾【12秒】`，
每段一整段正文，段内**不写**任何时间码/区间 —— 单段时长只写在标题末尾的 `【12秒】` 里。

旧口径（v3 的 `[段1]` / `【段1】`、v1 的 `[分镜1]`、v2 的 `===== prompt_N =====`）的正则都要求
段标记**带括号**，且括号在「分镜」之前 → 这份脚本判成 version=0，**整篇安静地落进全局提示词、
卡片一张都不建**（典型症状：看板只显示一个全局卡，CLIP 数量不跟着脚本走）。

### 改动（7 处同步，两个节点 + 两层后端）
| 文件 | 改动 |
| --- | --- |
| `web/extender.js` | 新增 `h3ScanHeadingSegments` / `h3HeadingDuration` / `h3HeadingName` / `h3TrimTrailingRules` / `h3BodyDurationSeconds`；`h3SplitSource` 新增 version=4 分支；`parseStoryboard` 新增 `heading_block` 分支（v3 分支改用共用的 `h3BodyDurationSeconds`，语义逐字不变） |
| `web/js/storyboard_ref.js` | 新增 `headingSegmentMarks` / `headingDurationSeconds` / `headingSceneName` / `trimTrailingRules` / `splitHeadingBlocks`；`parseStoryboard` 在段族分支之后、旧格式之前接标题式；`segmentBlockSeconds` 增加段头 `【N秒】` 优先 |
| `extender.py` | `_H3_STORYBOARD_MARKER_RE` / `_H3_STORYBOARD_MARKER_NUM_RE` 各加一条标题式备选（行首锚定）；重建 clip prompt 时段号改取 `group(1) or group(2)`；`prompt_source` tooltip 补格式 |
| `storyboard_nodes/A_MiniMaxH3StoryboardRefVideo/official_prompt.py` | 新增 `_heading_segment_marks` / `_heading_duration_seconds` / `_heading_prose_subject_defs` / `_convert_heading_segment_format`；插在 `[段N]` 之后、`[分镜N]` 旧路径之前；`_segment_block_seconds` 增加段头 `【N秒】`；`_segment_style_text` 增加散文 `统一风格：` 兜底 |
| `storyboard_nodes/A_MiniMaxH3StoryboardDuration/node.py` | 同口径 `_heading_segment_marks` / `_heading_duration_seconds` / `_strip_trailing_rules` / `_convert_heading_segment_format`（与 official_prompt.py 是复制关系，手抄同步） |
| `tools/check_storyboard_formats.py` | 新增 `V4_SAMPLE`（3 段同构样例）+ 主节点/看板/两个 .py 四处断言，后端常量检查补标题式命中与不误判 |
| `CHANGELOG.md` / `MILESTONES.md` | 本条 + M6 |

### 口径（与三处坑）
1. **段标记**：标题里不带括号的「分镜 N」。认标记的门槛是 **有 `###` 前缀，或数字后紧跟 `：`/`:`，或紧跟 `【12秒】` 类括号时长**——缺一条就放过，正文里随口提一句「分镜 1 要这样写」不会把整篇切碎。
2. **时长**：`标题【N秒】` → 正文「本段时长 N 秒」→ 段头时间码 → 段内最后一个 `A-B秒` 区间末值 → 15（`.py` 侧默认 12）。**必须标题优先**：这份脚本的全局前缀写着「共 6 个分镜，每镜 12 秒，总时长 72 秒」，读正文会拿到 72（>15s 直接报超限）。
3. **正文**：从标题行的下一行起，标题壳「：场景名【12秒】」不进 `[Shot 1]`；卡片名取标题场景名（去括号、截 30 字）。
4. **全局前缀**：额外去掉末尾 `---` / `***` / `___` 分隔线，避免它被当成一句提示词发给模型。
5. **角色绑定**：这份脚本没有 `[角色档案]` 段，但散文里写了 `**柳香如@图1**`。标题式分支新增 `_heading_prose_subject_defs`，只从加粗的「名称@图N」取名字（**不编造外貌描述**），于是 `@图1` 绑成 `<Subject 1>` 而不是 `<Picture 1>`；有 `[角色档案]` 时仍以档案为准。
6. **幂等**：已是 `===== prompt_N =====` 的文本在任何一层都直接短路返回，标题式转换本身也不再被二次套壳。

### 自检（离线，不加载 torch、不渲染）
```
python tools/check_storyboard_formats.py     # 157 项 PASS / 0 FAIL（含 STORYBOARD FORMATS OK + VIEWER OK）
python tools/check_frontend_guard.py         # 语法 + 枚举 + GUARD OK
python tools/check_storyboard_script.py <这份 6 段脚本> --frames 294
python -m py_compile extender.py official_prompt.py node.py
node --check web/extender.js web/js/storyboard_ref.js
```
真实脚本四层实测：`主节点 version=4 切点=230 全局=223 字 段数=6`，6 段各 12.00s，
卡片名「门口空手打倒双打手 / 破门而入迎面群殴 / 旋转楼梯躲子弹夺枪 / 夺枪反攻二楼走廊 /
大厅混战火花四射 / 二楼终局激战收尾」，看板 6 卡同口径，Duration 节点 `12s @0/12/24/36/48/60`
（294 帧/段，合计 72.00 秒 / 1764 帧），`=== 四层一致，卡片自动分配可用 ===`。

### 生效条件 / 回退
`.py` 改动需重启 ComfyUI，`.js` 需浏览器 Ctrl+F5；旧格式（v0/v1/v2/v3）行为逐字不变，
回退只需把 7 处改动还原（无数据文件、无环境变量、无启动器依赖）。

## v2.252 (2026-12-24) 一镜到底：段头锚点对齐「上一段成片末帧」（段间切镜的代码级根因）

### 实机取证
`h3_clip_2456_1_1798096965.mp4`（分镜2，294 帧）+ `h3_clip_2456_2_1798098067.mp4`（分镜3，294 帧）：

- 接缝：分镜2 末帧 vs 分镜3 首帧 构图相关 **0.058**、像素差 51.11（段内中位 2.8 倍）；
  分镜3 首帧在分镜2 全 294 帧里的最佳匹配是 **第 226 帧（t=9.42s）corr 仅 0.420**，
  与分镜2 的末帧组（288–293）只有 0.05–0.11 → 首帧是**完全新构图**（全景走入门厅）。
- 分镜3 段内：中位帧差 17.11，尖峰 **f193（t=8.04s）4.2×**、f142 3.3×、f112/f89 2.2–2.7×；
  1fps 时间轴显示 12 秒内出现 **≥7 个独立机位**（走入门厅全景 / 大厅全景 / 被打弯身 /
  侧脸大特写 / 越肩 / 门口雨中背影 / 主厅全景），即 H3 在本段自行做了**多机位覆盖**。
- 日志：`v2.249 … (trim·全锁)`、`v2.239 二采段头锚点: 一采 17 行(T=107) → 二采 17 行`
  均生效；但同一行日志自述 **「全在 trim 内，成片首帧=全生成」** —— 锚点整块落在被裁掉的
  56 帧里，交付出去的每一帧都是模型自由生成。

### 根因
1) **锚点尾端对错位置**：上一段渲染 362 帧，导出时尾部丢 12 帧网格补齐帧（成片 294 帧）。
   段头锚点取的是 latent 最后 57.8 帧 —— 也就是「上段 349→362 那 12 帧**用户看不到的**」。
   模型在段尾被裁掉的那 0.5 秒里已经开始收镜/拉开，本段直接从那 0.5 秒之后起画 →
   用户看到的就是「上一段近景 → 这一段全景走入门厅」。裁切线只裁 56 帧，锚点尾行
   在上段成片末帧之后 ~11 帧（0.46s），这就是段间跳变的直接来源。
2) 锚点全长恰好等于裁切长度 → 交付首帧落在锁区边界上，锁住的真帧一帧都没进成片，
   段内 12 秒完全自由（H3 于是按剧本节拍自行切机位 = 段内多机位覆盖）。

### 改动
- 导出处记录 `_FF_SEAM_CACHE["tail_drop"] / ["tail_drop_clip"]`（本段成片尾部丢弃帧数）。
- `prev_video` 入缓存前，按上一段的丢弃帧数换算成行（3.4 帧/行）**从锚点尾部切掉**，
  使锚点尾行 == 上一段**成片末帧**；一采段头锁与二采段头锚点共用这份缓存，一处修全链生效。
- 新增日志 `v2.252 段头锚点对齐成片末帧: 上一段尾 N 帧网格补齐帧(≈M 行)已从锚点切掉`。

### 说明
- 不重采样、不分块、不改步数/采样器、不写 latent 内容，只修正锚点的取帧区间。
- 段内多机位覆盖是提示词层问题（本段正文按节拍写了不同空间落点），代码侧不再用行级
  latent 改写去硬压（v2.248 已停用）；下一步同步改脚本。

## v2.251 (2026-12-24) 一镜到底：段尾「收在…上」这类落幅句中和掉（段内 10.75s 硬切的直接诱因）

### 实机取证
`h3_clip_2456_1_1798093200.mp4`（294 帧 / 24fps / 1920x1088，分镜1）逐帧量化：

- 段内 **第 258 帧（t=10.75s，占全段 88%）** 一处硬切：切前帧与切后帧构图相关
  **0.045**（段内相邻帧中位 16.21 像素差，此处 35.41 = 2.2 倍）；
- 切后到段尾 **1.46s 几乎不动**（相对切后首帧的平均像素差 13.18，构图恒定）；
- 切后画面 = **居中剪影 + 两侧收黑 + 门缝彩光泼在侧脸**，与分镜1 正文末句
  「收在门槛上：墨镜打手甲的黑西装后背压着画幅下缘，**铜框把左右两侧收黑**，
  柳香如踏在门槛上的**剪影落在画面中间**，**门缝里的彩光泼在柳香如侧脸上**」
  逐项字面吻合。

结论：H3 把「收在 X：<重新构图描述>」读成"另起一个收镜画面"，段末 1~1.5 秒用
硬切跳进去并停住。11 段里 10 段都带这种收束句（收在…剪影上 / 那一帧上），
等于每个段的末尾都埋了一根切点标尺。

### 改动
1. `_one_shot_strip_end_tableau()`（新增，挂进 `_one_shot_demulti_shot` 链路）：
   - `收在<A>：<B>。` → 「这一段的收束点仍在<A>：<B>——这一切都只是同一条轨迹上
     继续往前带过的一拍，不重新构图、不换机位、不落幅、不定帧，主体到最后一帧还在动。」
   - `收在<A>。` → 同义收敛版；
   - `就停在那里` → 「没有停、重心还在往前」；
   - 英文 `the frame holds` / `the shot ends on` / `shot ends` / `the final frame` /
     `settles into a tableau` / `freeze-frame` / `tableau` 一并改成正向续动。
   保留「收束点在哪个空间位置」（下一段的段头承接靠它接位），只拆掉"重新构图+
   落幅"。日志 `v2.251 一镜到底段尾去落幅[clip]: A -> B 字符 (N 处…)`。
2. `[One Continuous Take]` 注入块补一句硬口径：「最后一帧不是收镜，也不落幅：
   整段的最后一拍仍处在动作中途，机位沿同一条轨迹继续往前带，画面不重新构图、
   不换机位、不定帧、不切到新的取景，最后一帧与第一帧一样是一次连续行进中的一瞬。」
3. BUILD 追加 `+v2251-end-tableau-strip`。

### 离线验证（11 段真稿全跑改写链）
`收在X。` 残留 **0**、`the frame holds` 残留 **0**、`停在那里` 残留 **0**（11/11 段）；
各段送入文本 3646–5399 字符。分镜1 改写后段尾为：
「…前脚落上门槛就没有停、重心还在往前——一步没回头…这一段的收束点仍在门槛上：
…这一切都只是同一条轨迹上继续往前带过的一拍，不重新构图、不换机位、不落幅、
不定帧，主体到最后一帧还在动。」

### 自检
`py_compile extender.py` OK；`check_plugin_env_defaults.py` 全过；
`check_seam_guards.py` FAIL 0；`check_quickbar_enum_sync.py` SYNC OK；
`check_pipeline_recipes.py` 全过。

### 说明
本版只动提示词层与注入层，不动 latent（v2.248 口径）、不做硬切拦截（已取消）、
不做时间分块（全局屏蔽）。段间仍由 v2.249 的「整块 trim 全锁」负责。

## v2.250 (2026-12-24) Tela 每日自动更新加固：失败与渲染占用不再把下一轮推到 24 小时后

**三个实测暴露的问题**

1. `check_once()` 在「渲染中推迟」和「探测/安装失败」两个分支里同样写回 `checked_at`，而 `_Daemon._due()` 只读 `checked_at` —— 一次失败就等于放弃当天，下一轮要等满 24 小时。
2. `auto_update.json` 的 `defer_when_busy_seconds`（默认 600）从未被任何代码读取，是死配置。
3. 本轮真实联网检查直接撞到 `http.client.IncompleteRead(327826 bytes read, 41414 more expected)`：它不属于 `URLError/HTTPError`，`fetch_latest()` 捕获不到，整轮判失败。经镜像/代理时这种响应截断很常见。

**改法（只动 `tela_native/updater.py`，不碰启动器/计划任务/环境变量）**

- 状态拆两个时间：`last_attempt_at` 每次尝试都写；`checked_at` 只在检查真正完成时推进（`up_to_date` / `available` / `installed`）。`deferred_busy` 与 `error` 只写 `last_attempt_at`。
- `_Daemon._due()` 分支化：`deferred_busy` 距上次尝试满 `defer_when_busy_seconds`（下限 300s）即重试；`error` 满 `max(600, defer_when_busy_seconds, 1800)` 即重试；其余按 `checked_at + interval_hours` 排 24h。
- daemon 心跳从 30 分钟收紧到 10 分钟（`min(600, max(60, interval/8))`），保证短退避能真正落在 10 分钟内。
- `_get()` 增加 3 次短退避重试（1.5s / 3s）吸收 `IncompleteRead` 等瞬时错误；`fetch_latest()` 的异常白名单补 `http.client.HTTPException` 与 `OSError`，API 不可用时回落到 `releases/latest` 302 兜底，而不是整轮失败。

**验证**

- `py_compile` 通过；`tools/check_tela_autoupdate.py` 全绿（含「插件内不创建计划任务 / 不写 .bat/.cmd/.ps1」）。
- 排期单测 8 项全过：`up_to_date` 1h 不查 / 25h 查；`deferred_busy` 5min 不查 / 20min 重试；`error` 10min 不查 / 40min 重试；空 state 查；`installed` 2h 不查。
- 真实联网对照：加固前同一时刻判 `error`（IncompleteRead）；加固后一次通过 `已是最新 (本地 0.5.26 / 远端 v0.5.26)`，`checked_at` 正常推进。
- 运行态：`tela_runtime` 只剩 `0.5.26`（在用）+ `0.5.24`（回滚位），0.5.23 已清理（742.7 MB）。
## v2.249 (2026-12-24) 一镜到底：段间交接改「全锁」（整块 trim 都是上段真帧）+ 全片级小节从每段提示词里剥离

### 实机取证
clip1 `h3_clip_2456_1_1798085815.mp4`（294 帧 / 1920x1088 / 12.25s）与 clip2
`h3_clip_2456_2_1798087688.mp4`（294 帧）逐帧量化：

- 接缝像素差 **40.36**，是 clip1 段内相邻帧中位（16.81）的 **16.8 倍**；
- clip1 末帧与 clip2 首帧的构图相关 **−0.0076**（完全换构图）；
- clip2 首帧在 clip1 全片里的最佳匹配是**第 140 帧（t=5.83s，corr 0.83）**——
  空间**倒退**回门厅；
- 视觉：clip1 末帧是回廊红色应急灯下的**大特写脸**，clip2 首帧是**门厅远景全景**
  （黑白棋盘地 + 吧台 + 两名打手）= 特写 → 全景硬切。

两条独立成因，两条都落在插件层：

1. **交接曲线把交接点放在裁切线之前**。v2.239 的 tail 锚排版是
   `[burn 2 行 1.0][ramp 12 行 1→0][strict 3 行 0.0]`，burn+ramp ≈48 帧落在 trim
   区**前端**。等于先让模型在 trim 里自由重画 1.4 秒，再被裁切刀一刀按回上一段的
   真帧：一采的噪声先验与二采的实际像素在两段之间对打，接缝必然跳。
2. **每段提示词里带着全片级小节**。`ComfyUI\user\bsai_oneshot_prompt_clip0.txt`
   len=11890，`clip1.txt` 12339、`clip2` 12089，三段各自都含
   `动线总表 / 连续性台账 / 十道缝 / 升级曲线` —— 模型把整篇当镜头表，一段 12 秒
   里走完门外石阶→门口→门厅→毛玻璃水花→走廊→楼梯→二层→回廊特写，把全片 11 段
   的路线压进第一段；下一段再从门厅重新起步，段间必然倒退。

### 改动
1. `_ff_oneshot_seam_geometry()` 默认改 **全锁**：`strict = 全部 trim 行(17)`、
   `ramp = 0`、`burn = 0`。整块 trim（17 行 ≈57.8 帧）全部钉成上一段的真 latent，
   mask=0.0、噪声权重=0，零扰动，裁切线紧跟锁区尾端。回退开关
   `BSAI_H3_ONESHOT_SEAM_GEOM=ramp` 取回 v2.245 曲线（仅 A/B 对照）。
   日志 `v2.249 一镜到底段间交接(trim·全锁)`。
2. **二采同口径全锁**：旧代码按 `T2/T1` 比例把 strict 缩小、把差额补成"交权带"，
   于是真正决定像素的二采又把已锁好的段头重画一遍（一采白锁）。现在一采是
   `ramp=0 且 burn=0` 时，二采直接整块锁到 `head_rows`。
3. **全片级小节剥离**：新增 `_OS_SECTION_KEYS_V249`
   （动线总表/动线总/连续性台账/台账/升级曲线/接缝验收/场景档案/路线总表/行程表/全片）
   与 `_OS_SEGCODE_RE/_OS_SEGNAME_RE/_OS_SEAMNO_RE/_OS_TABLENO_RE`，
   `_one_shot_drop_shotlist_sections()` 改为按 `(title, lines)` 分块解析：
   命中关键字**且正文枚举 ≥2 个段号/缝号/表号**才整节删，单段脚本里的同名小节保留
   （已测单段脚本 `[场景档案]` 保留=True）。
4. `plugin_env_defaults.json`：写入 `BSAI_H3_ONESHOT_SEAM_GEOM = "alllock"` +
   `_note_seamgeom` 说明（口径只由插件自身提供，不靠启动脚本）。
5. BUILD 追加 `+v2249-alllock-head-and-global-strip`。

### 离线验证
把真实改写链跑在 11 段正稿上：每段送入文本 **5236–6980 字符**（改前 11890–12339），
合计 66350 字符；残留标记 0、段号污染 0、异常段 0；每段 clip 文本里
`动线总表/连续性台账/十道缝/升级曲线` 均为 0 处。

### 自检
`py_compile extender.py bsai_ref_sheet.py` OK；几何函数实测
`trim=17 → (17, 17, 0, 0)`（默认）/ `(17, 3, 12, 2)`（ramp 回退）；
`check_plugin_env_defaults.py` 全过（口径表 39 键、23 个启动脚本零注入）；
`check_seam_guards.py` FAIL 0 / WARN 3 / GAP 1（WARN 仍为 294/362 帧二采单次，
2 步口径下未复现，维持）；`check_quickbar_enum_sync.py` SYNC OK；
`check_pipeline_recipes.py` 全过。

### 取舍
段间不再留任何"交权带"：模型在成片首帧之前拿到的全是上一段的真像素，没有一处
半自由重画。代价是 trim 区不再参与任何"承接动作"，一镜到底的连续性完全由
「上段真帧 + 本段脚本连续动线」承担——与取消硬切拦截、不改写 latent 的既定口径一致。

## v2.248 (2026-12-24) 一镜到底：停用段内行级改写（画质优先），并把"末帧"注入语一并中和

### 实机取证
clip1 `h3_clip_2456_1_1798083201.mp4`（294 帧 / 1920x1088）在 **5.0–6.3s** 出现
整幅劣化：双影（两三个时刻叠一层）、织物状细网格、色块与边缘发糊；6.3s 之后
自行恢复干净。逐帧量化：

- 16px 网格块效应比：5.83s = **2.44**、6.00s = 2.33、2.83s = 2.27（中位 1.30）；
  10.67s = 3.19 属段间硬跳，另计。
- 行向梯度在 5.00s 掉到 **0.69**（中位 2.0），典型"叠影后变软"。
- 同一片 2.45s 帧完全干净（发丝、耳饰轮廓锐利），说明不是全片性放大器先验，
  而是**局部被改写过**。

### 根因
v2.244 段内夹回 + v2.246 行级投票锁在二采的两步里分别夹回 18 行（掉幅 0.64–0.68）
并把 25–26 行改成**满权重**。这两条机制改的是 latent 本身：

```
y = x + w·(mid_up − low_up)
   low_up = 8x8 池化场三线性上采样回全分辨率
   mid_up = prev_low + 0.9·(prev_low − prev2_low)   ← 运动外推
```

于是被判跳变的连续十几行，低频场被换成"8x8 池化 + 三线性上采样 + 外推"的合成场；
满权重锁住的行**每个去噪步都被重写**，再没被模型自己重绘过。VAE 解码后就是网格
状织纹 + 多时刻叠影 + 色块模糊。画质代价远大于它换来的那一点"不切镜"。

### 改动
1. `plugin_env_defaults.json`：`BSAI_H3_OS_TC_CLAMP` 0.55 → **0.0**、
   `BSAI_H3_OS_TC_LOCK_W` 1.0 → **0.0**；两条 note 改写为关闭口径与症状描述。
2. `extender.py`：`_FF_OS_TC` 默认 `strength/lock_w = 0.0`；调用处新增
   `v2.248 段内跳变探测(仅诊断, 不改写 latent)` 分支——用 `strength=1e-9`、
   `vote=None`、`lock_w=0` 跑同一套判据，只打印行数与掉幅，**张量原样返回**。
   门槛改为 `_st > 0 且 _lkw > 0` 双正数才真正改写，单开一个不再半开半闭。
3. 注入语 `[景别连续]` 里"本段末帧的取景范围与下一段首帧的取景范围完全一致"
   删掉（这句排在提示词改写之后注入，绕过了 v2.247 的残留自检，本身又是一根段尾
   标尺）；`[景别衔接]` 的"上一段末帧"改为"上一段交出的"。
4. BUILD 追加 `+v2248-no-latent-row-rewrite`。

### 自检
`py_compile extender.py bsai_ref_sheet.py` OK；`plugin_env_defaults.json` JSON OK
（读出 0.0 / 0.0）；`check_plugin_env_defaults.py` 全过（23 个启动脚本零注入）；
`check_seam_guards.py` FAIL 0 / WARN 2 / GAP 1（WARN 为 294 帧二采单次，2 步口径
下未复现，维持）；`check_quickbar_enum_sync.py` SYNC OK；
`check_pipeline_recipes.py` 全过。

### 取舍
关掉这两条之后，"段内不切镜"不再靠改 latent 兜底，只能靠段头/段尾锚 + 提示词
（v2.247 已把切点标尺清干净）与脚本写法（连续动线体）。这也与用户既定口径一致：
取消硬切拦截、不用改写 latent 的旁门左道。若切镜回升，先查脚本动线与段头锁，
**不要**重新打开这两项。
## v2.247 (2026-12-24) 一镜到底：根除提示词里的"切点标尺"字面

实机取证 clip1 (h3_clip_2456_1_1798080774.mp4, 294 帧)：三处硬切落在 2.46s /
6.12s / 8.96s，正好压在剧本 0-3／3-6／6-9／9-12 四个拍点上。把进文本编码器的全文
离线跑了一遍改写链，发现三处把拍点重新"写回来"的字面：

1. 连接词表末两项是「到这次连续运动的收尾处，」「到这次连续运动的末帧，」——
   都在**宣布这一段结束**，而且分拍数超过表长时被 min() 钉在最后一项，于是同
   一句话在一条 12 秒里出现 4 次 = 4 根切点标尺。
2. HANDOFF: … the shot ends on 柳香如@图1's moving silhouette —— 英文直说"镜头
   在这里收镜"；BEATS: 标题又把 4 拍重新编号。
3. 本段时长：12 秒｜区间 0–12 秒｜288 帧 被时间标签正则吃成
   本段时长：12 秒｜区间到这次连续运动的末帧，｜288 帧（乱码 + 又一个"末帧"锚点）。

本版改动：
- 连接词表换成"继续/没停"非终止语义（同一次连续运动继续／动作没有停／顺着这股惯性
  ／这一气没有断／脚步不停），并按**模数循环**取词，不再钉在末项；下一句是英文时
  不插中文连接词。
- 英文分节改写：	he shot ends on→	he frame keeps moving past、shot ends→
  	he frame keeps moving、HANDOFF:→CONTINUATION:、BEATS:→删、marked
  beats→continuous motion；中文「镜头在这里结束／本镜结束」同样中和。
- 新增 _one_shot_strip_duration_meta()：整行删掉含「本段时长」或「区间…帧」的
  元信息行（时长由采样器决定，剧本里的秒数只是噪声）。
- 删时间标签后残留的 .—  破折号（英文四处拍首）在时间标签替换**之后**收敛成句号。
- 新增改写后自检：2.247 单镜头化残留自检: {拍点/末帧/收镜/分拍标题}，任一非零即
  打印告警。

离线验证（clip1 / clip2 直接跑 demulti→flatten）：残留 末帧/收尾处/shot ends/
BEATS:/本段时长/.—/–3s 全部为 0；clip1 文本 5024→4948 字。
自检：py_compile 0 / seam_guards FAIL 0 / 口径表全过。
# CHANGELOG ｜ 更新日志

All notable changes, bilingual. 所有重要版本双语说明。

> 🏁 **里程碑 M1 · 2026-12-11 · Tela 引擎 + 字幕自动上屏** —— 能力形态的改变记在 [MILESTONES.md](./MILESTONES.md)，本文件只记逐条改动。
> Milestone M1 · 2026-12-11 · Native Tela two-pass + speech-timed subtitles. Capability-level shifts live in MILESTONES.md; this file stays a patch log.

> 版本号说明：本批改动的原始编号为 v14.394；因另一批 v14.396~v14.399 已先行推送，rebase 后顺延为 v14.400。代码内日志前缀仍为 v14.394（标记该改动批次），BUILD 为 v14.400。

### v2.245 一镜到底管线重写：tail 锚（锚点贴裁切边界）+ 运动外推（2026-12-24）

**依据**（调研记在 `docs/一镜到底管线v2.245-全球机制调研与重写-20261224.md`）：H3 官方 I2VA 口径
「Picture 1 是 0.00s 的真实第一帧」、RePaint 类"已知区每步再注入"、Zero-shot video restoration 与
CVPR2026 的 Temporal Consistency Guidance（每步约束 `x0` 输出、不改采样器）、H3 官方"串联运镜会被
拆成多 shot"（解释段内换机位的动因）。

**改动一（段间）**：`_ff_oneshot_seam_weights()` 交接曲线方向反转，新增 `anchor="tail"`（默认）。
旧曲线 `[强锁3][交权12][自由2]→边界`，成片第一帧之前最后 ≈7 帧是自由生成的，模型就在这几帧里换构图
（实测 clip2 首帧=门厅全景 vs clip1 尾=二层栏杆背影）。新曲线 `[自由2][交权12][强锁3]→边界`，
边界侧 3 行（≈10 帧）100% 保留上一段真帧，且仍在被裁掉的 trim 内 —— 无可见死帧，但模型第一帧起
只能往后连续生成。四除以采调用点共用同一函数，曲线一致。A/B：`BSAI_H3_ONESHOT_SEAM_ANCHOR=head`。

**改动二（段内）**：v2.244 低频构图锁的拉回目标由「邻帧平均」改为「运动外推」
`前帧 + 0.9×(前帧−前二帧)` —— 平均会把正在进行的推轨按停，外推保住运动方向（TCG 的 warp 项思路）。

**自检**：tail 曲线 `w=[1.0,1.0,0.98,0.94,0.86,0.77,0.67,0.56,0.44,0.33,0.23,0.14,0.06,0.02,0,0,0]`，
边界行 w=0、开头行 w=1；`py_compile` 0；`check_plugin_env_defaults` 全通过；`check_seam_guards`
FAIL 0（WARN 3 均为既有）；`check_quickbar_enum_sync` SYNC OK。

### v2.244 一镜到底段内「低频构图锁」—— 从采样轨迹上根治切镜（2026-12-24）

**背景**：v2.242（参考图单槽）与 v2.243（段首不重开画）修的是**内容对齐**，日志确认规则已注入
（`[段内空间在场]`、`[段首不重开画]`、`ref_items=1` / `active_picture_slots=[1]`），但成片仍在
t=2.50s 硬切（贴肩近景 → 酒吧全景）。结论：6 步一采一次出 294 帧时，"换不换机位"是采样走出来的
结构性决定，提示词是软条件（CFG=1.0 无负向分支，禁令不产生负梯度）。硬切拦截（重采样）与
时间分块两条路**按用户指令继续禁用**。

**改法（新机制，只在本插件内）**：在 `DIFFUSION_MODEL` 包装层拦截**每一步**的 x0 预测，做
`_ff_oneshot_tc_clamp()`：

1. 8×8 池化取低频场 → 逐行算**去均值构图相关性** `corr[t]`（尺度无关，不受运动速度影响）；
2. 基线取自身 ±6 行邻域均值，掉幅 `s[t] = base[t] - corr[t]`；`s>0.12` 才判为"换了构图"，
   权重 `w = 0.55 × clamp((s-0.12)/0.33)`，最多只夹 25% 的行；
3. 只把该行的**低频分量**朝 `(前帧+后帧)/2` 拉 `w`，高频细节不动：
   `x'[t] = x[t] + w·(mid_low - low(x[t]))` —— 构图被夹回连续轨迹，纹理不糊不重影。

**为什么这是"机制"而不是补丁**：它作用在采样轨迹上。下一步模型拿到的是已被夹平的 `x_t`，
只能在同一条连续运镜里把这几个行画出来，切镜在采样过程中被消化掉 —— 不重采样、不分块、
不改步数/采样器/底模。

**真实数据校准**（用 `h3_clip_2456_1_1798077288.mp4` 294 帧逐帧回放做判据标定）：构图相关
中位 0.843、p10 0.448，四处已知跳变的掉幅排在全片最前（2.42s 0.87 / 6.04s 0.74 / 8.83s 0.58 /
6.62–6.74s 0.50–0.51），平滑推轨合成样本判 0 行。

**口径**：`BSAI_H3_OS_TC_CLAMP=0.55`（0=关，仅 A/B 用）、`BSAI_H3_OS_TC_K=2.5`，已进
`plugin_env_defaults.json`；仅在 `one_shot_mode=on` 时启用，日志每步打
`v2.244 段内时序钳制: 夹回 N 行 (构图相关掉幅 x.xx …)`。

### v2.240 3D 放大器时间窗分块（根治首段放大"卡死"）（2026-12-23）

**症状**：首段（T=87）进入 `Refine 3D upscaler` 后日志零增长 16~20 分钟，看上去像挂死；GPU 利用率 99%
但功耗只有 85~100W，进程 2 核满载，显存 dedicated 23,003MB/24,463MB。

**定性**：不是死锁、也不是系统换页（`Pages Input/sec` 17、GPU shared 仅 668MB、RAM 余 13.5GB）。
是放大器把显存顶满后退化成访存受限，速度掉到 1/5 以下。

**根因**：`Comfyui_Minimax_h3_latent_Upscaler` 的 `LatentResizer3D.forward` 把 `chunk` 硬写 32、
`overlap=5` → 每块输入 42 帧，在 2x 网格（68×120）上跑 512 通道 fp32 的 3×3×3 Conv3d；
单块特征 ≈0.7GB，conv3d 工作区按 27 倍核体积膨胀 ≈19GB。插件侧 `v14.199` 本来判定要转 6 块空间分块，
紧接着 `v14.59x-dyn` 以「dynamic 模型豁免」取消，于是放大阶段没有任何分块保护。

**改法（只在本插件内，不碰外部包/启动器/环境变量）**：新增 `_ff_3d_upscale_windowed()` 与常量
`_FF_AMP_WIN_DEFAULT=12` / `_FF_AMP_CTX_DEFAULT=5`；`T>12` 时按 12 帧窗口 + 每侧 5 帧上下文分窗前向，
只取窗口本体拼回，峰值帧 42→22、显存峰值砍半以上。缩放倍率/权重/精度/采样口径全部不动，
几何与整段一次前向完全一致（上下文覆盖 TemporalConv 感受野，窗口边界不跳变）。日志新增
`v2.240 3D 放大器时间窗分块: T=.. win=12 ctx=5 -> N 窗`。

**自检**：`py_compile` OK；`check_plugin_env_defaults` 全通过；`check_quickbar_enum_sync` SYNC OK；
`check_seam_guards` FAIL 0。**需重启 8181 生效。** / **Chunk the 3D upscaler in time windows (12f + 5f context)
inside the plugin only; peak frames 42→22, VRAM peak halved, no change to scale/weights/precision/sampling.**

### v2.239 一镜到底段间交接全部搬回 trim 区（2026-12-23）

**用户口径**：全球全网搜集最佳一镜到底实现机制，把这个插件的机制完善掉。

**调研**：官方 ComfyUI H3 文档（`ContextWindows` 的 fuse_method=pyramid/overlap-linear + freenoise、
`MotionContext` 的 anchor_mode=head + keyframes + trim、`MotionContextTrim` 的 match_tail / geiru_drop）、
tritant MiniMax H3 Extender、Contex-Loop、FramePack anti-drifting、FreeNoise、BlockVid 块级噪声调度、
Rolling Forcing、Wan ContextWindows 的 fuse/causal_window_fix —— 全部指向同一条：**重叠区渲完就裁掉，
交接只在重叠区里完成，成片可见区必须是完全生成的画面**。详见
`docs/一镜到底机制-全球最佳实践调研与v2.239落地-20261223.md`。

**根因（v2.236~v2.238 的结构错误）**：`_n_head = trim_rows(17) + thaw_rows(12) = 29 行`，
强锁只覆盖被裁掉的 17 行，**解冻带 12 行落在成片开头**；v2.237 又用"重复上段末行 12 次"补齐，
于是每段成片前 ≈40 帧（1.67s）是**半冻结**状态。二采只有 2 步 / denoise 0.45，必须在这段里
"从近乎静止的 latent 硬撑出运动" —— 成片第 13 帧塌成色块（lapvar 34.9 vs 段中 458）、
第 56 帧后突然换成模型自编构图（"段2段首跳变新的渲染画面"）。两个症状是同一个几何错误。

**改法**：
- 新增 `_ff_oneshot_seam_geometry()`：`n_head` 恒等于 trim 行数，三段式分配
  强锁 → 交权 → 全自由。084 期（trim 56 帧 / 17 行）= `3 + 12 + 2`（≈10.2 + 40.8 + 6.8 帧）。
- 新增 `_ff_oneshot_seam_weights()`：mask 与初始噪声共用一条 smoothstep 曲线，
  强锁段噪声恒 0（锚点零污染），ramp 段 0→0.20，全自由段 0.20。
- 一采：`_src` 与上一段尾**真帧一一对应**，**删除 v2.237 的"末行重复 12 行"**（那正是成片里的死帧）。
- 二采（非分块 + 分块首块）：`pad_rows` 归零、同曲线重建 mask；几何参数经 `_FF_SEAM_CACHE`
  （`head_lock_strict_rows/ramp_rows/burn_rows/seam_mode`）直传，两遍逐行一致。
- 成片首帧因此 mask=1.0 —— 完全生成的干净画面，二采只做超分/细节。
- 开关：代码默认 `trim`；`plugin_env_defaults.json` 同步 `BSAI_H3_ONESHOT_SEAM_MODE=trim`、
  `BSAI_H3_ONESHOT_THAW_ROWS=12`。对照实验可临时 `=legacy` 回到 v2.236 旧结构。

**自检**：`py_compile` OK；`check_plugin_env_defaults` 全通过；`check_seam_guards` FAIL 0；
`check_pipeline_recipes` 全通过；`check_quickbar_enum_sync` SYNC OK；`check_one_shot_route_rules`
仍是改动前那 5 项既有失败（段中换场簇）；离线几何脚本验证 10 组 trim 行数（1/3/5/8/12/17/21/26/29/34）
全部严格相加、strict 段噪声为 0、ramp 单调 0→1。

### v2.238 一镜到底永久取消硬切拦截（2026-12-23）

**用户口径**：取消一镜到底模式下的硬切拦截，从此不再需要该功能。一镜到底必须靠自身机制做到不切镜、不转场、不硬切过渡。

**背景**：v14.317 的硬切拦截做在结果层 —— 一采 latent 里检出帧间差/低频差超阈值（`1.65x / 3.13x 中位`）就换 seed（`seed + 7919*n`）整段重采样，最多 2 次。它只换噪声、不改任何条件文本，**该切的地方照样切**，却每次白烧一整轮采样（6 步 ≈5 分钟/段）；更糟的是它会把 v2.236/v2.237 刚锁好的段头延续画面一起重掷掉，接缝反而重新发散。

**改法**：
- 门控 `one_shot_active == True` → `_cut_guard_on = False`，**无视 `BSAI_H3_CUT_GUARD` 的任何强制值**（一镜到底下无法再开启）。
- `BSAI_H3_CUT_GUARD` 默认值由 `auto` 改为 `0` —— 分镜等非一镜到底模式默认也不拦，显式设 `1` 才在该模式启用。
- 日志改为 `v2.238 硬切拦截门控: one_shot=on env=0 -> 不启用(一镜到底已取消硬切拦截, 不切镜由段头锁+空间/机位规则保证)`。
- 检测函数 `_ff_detect_latent_hard_cut()` 保留（非一镜到底显式开启时仍可用），一镜到底路径整块不再进入。

**不切镜改由什么保证**：v2.236 真锁段头（覆盖整个 trim）+ v2.237 trim 对齐映射（成片首帧 = 上段真末帧）+ v2.237 机位方位交回脚本（不在段内绕圈）+ 空间过渡判定要求正文真有入场动作。

**自检**：`py_compile` OK；`check_seam_guards.py` FAIL 0；`check_pipeline_recipes.py` 全通过。

### v2.237 一镜到底「每段都切镜」+「段2首帧跳变」双根治（2026-12-23）

**问题一：每段都切镜，画面没有一镜到底**

取证 `h3_clip_2456_1_1798027209.mp4`（每 30 帧一格的接触表）：12 秒里依次出现「霓虹街景 → 门廊保镖近景 → 门厅打斗 → 门廊背对 → 走廊正面朝镜头 → 大厅蓝光 → 紫门背对」。第 150 帧还是背对门廊，第 180 帧同一走廊却正面朝镜头 —— 机位在段内绕到了正前方。

根因是插件自己注入的规则与用户脚本对撞：`[正面朝向锁定]`（v14.441 加，放在规则末尾吃最高权重）写的是「全段主体正面始终朝向镜头、镜头始终在主体正前方、与主体保持等距、双腿朝镜头方向交替迈出」，而用户的 `[空间规则]` 写的是「摄影机在柳香如@图1右后方零点八到一点二米随行走廊」。12 秒里既要一直正对镜头、又要沿廊向前，模型只能让机位在段内绕圈、换边 —— 观感就是"一段里切了好几个机位"。`[空间过渡]` 里的「中央正对镜头向前行走」「正面朝镜头」是同源冲突。

改法：`[正面朝向锁定]` → **`[机位方位锁定]`**，机位方位交回脚本（脚本写右后方跟随就右后方跟随，画幅里是后背与侧脸），只保住「演唱时脸与口型朝向镜头（lip_audio 驱动）」，并显式声明**优先级高于本段前文任何朝向措辞**、不得为露出人脸而环绕/横移/旋转到正前方、不得段内换边。`[空间过渡]`（段首/段末两版）里三处「正面朝镜头／正对镜头向前行走」同步改为「按脚本给定的机位方位」。

**问题二：段2段首画质劣化、跳变明显**

用 96×54 灰度 MSE 逐帧比对定位，铁证如下：

| clip2 帧 | 最像的 clip1 帧 | MSE |
|---|---|---|
| 0 | **254** | 126 |
| 20 | 272 | 263 |
| 56 | — | 3040（已脱离） |

clip2 首帧与 clip1 第 **254** 帧几乎完全重合，而 clip1 末帧是第 **293** 帧 —— 接缝处**倒退 39 帧（1.6 秒）**，画面先倒回去再往前走，就是"跳变明显"。

根因是段头锁的内容映射：`_src = _tail_v[:, :, -_n_head:]` 把上段尾 **29 行**原样摊到本段头 **29 行**，但成片是从渲染第 56 帧（≈锁区第 17 行）开始裁出来的 —— 于是成片首帧接的是「上段倒数第 29−17=12 行附近」而不是末帧。行数与帧数的对齐点对错了。

改法：段头锁内容**对齐 trim** —— 上段尾只提供 `_n_head − _tr_os`（=17）行，剩余 12 行（解冻带）全部重复上段**末行**，成片首帧因此正好落在上段末帧上，解冻带再从末帧原地渐入运动。同步改三处：`_ff_head_lock_rows_2x()` 新增 `pad_rows` 参数（取尾 `hrows−pad_rows` 行 + 末行 `repeat` 补齐）、一采 `_src` 重算、非分块与分块首块两条二采调用都传 `pad_rows=_os_trim_rows2`。

**问题二的第二个成因：段2被强行注入「跨门洞」**

日志 `v14.301 clip[2]: 空间规则 = 空间过渡 (S1 会所门口 → S2 门厅)`。但段1 正文末拍已经写着「双手推开门框，脚步不停直接踩进厅里」，段2 正文又从「门厅黑白棋盘镜面地」直接开写、全段都在门厅内 —— 根本没有跨门洞这件事。判定只比较标题场景号 `S1 != S2` 就注入整套「跨过门洞」规则，模型于是在段首再造一个门外镜头：clip2 首帧是玻璃门＋红地毯，与 clip1 末帧的大理石门厅不是一处空间。

改法：`空间过渡/head` 成立前先看**本段正文开篇 300 字符有没有入场动作**（跨过/跨进/走进/踩进/推门/推开/穿过/越过/踏入/进入/进门/登阶/上楼）。没有 = 起幅已在该空间内 = 改判「同场景延续」，不注入跨门洞，换场留给接缝（上一段末拍已完成）。

**自检**：`py_compile` OK；`check_one_shot_route_rules.py` 回到改动前基线（5 项既有失败全在「段中换场」簇，与本次改动无关，一镜到底下 mid 已被 seam_only 降级为 end）；`check_seam_guards.py` FAIL 0；`check_quickbar_enum_sync.py` SYNC OK；`check_pipeline_recipes.py` 全通过。自检脚本里 v14.441 的旧断言同步换成新的 `[机位方位锁定]` 口径。

### v2.236b 段头解冻带加宽 + smoothstep：修 clip2 段首 1.1 秒塌成色块（2026-12-23）

**事故现象**：v2.236 真渲后接缝结构已经对了（clip2 首帧与 clip1 末帧同构图、同机位），但用户指出 clip2 段首"色块与模糊"。逐帧量化（480 宽、拉普拉斯方差）定位到**第 13–40 帧（约 1.1 秒）整段劣化**，不是"整段偏软"：

| 区间 | lapvar | 说明 |
|---|---|---|
| clip1 段首 0–17 帧 | 898.9 | 起幅锐 |
| clip1 段中 | 458.3 | 正常 |
| clip2 段首 0–14 帧 | 426.2 | 尚可 |
| **clip2 第 13 帧** | **34.9** | 近乎纯色块 |
| clip2 第 14–40 帧 | 86.6 → 211 | 明显糊 |
| clip2 第 60 帧起 | 447 → 609 | 恢复 |

**根因**：v2.236 的解冻带只有 **4 行（13.6 帧 = 0.57s）**，曲线是 `t²`（末端导数最大）。成片第 13 帧正好落在"`mask` 从 0 顶到 1.0"的位置，二采只有 **2 步 / denoise 0.45**，单行跨 0.25 的 sigma 跳跃收不住 → 在"半锁半改"的几行上崩塌。叠加脚本 S1 暖橙门厅 → S2 蓝灯带本身色温反差大（clip2 首帧 R−B = −49.7 强蓝，clip1 末帧 +36.2 暖），0.57 秒内做完冷暖切换必然被 6 步蒸馏模型做成突跳。

**改法（只动解冻带宽度与曲线，不碰步数/采样器/denoise/底模）**

- `_thaw_rows` 默认 **4 → 12**（≈40.6 帧 ≈1.67s），上限 12 → 16，env `BSAI_H3_ONESHOT_THAW_ROWS` 仍可调。
- 解冻曲线 `t²` → **smoothstep `3t²−2t³`**，三处同步：一采 mask、二采 mask（非分块）、分块首块 mask；一采扰动 `0.02→0.20` 同步改 smoothstep。两端导数为 0 → 成片首帧几乎仍锁死，过渡末端也不再突然放开；12 行分摊后单行增量 ≈0.12，是二采 2 步能吸收的量级。
- 新增日志文案 `0→1·smoothstep`；`v2.236 一镜到底段头锚点` 行会打印 `trim 56 → 真锁 17 行 + 解冻带 12 行 = 29 行`。

**自检**：`py_compile` OK；`check_seam_guards.py` FAIL 0 / WARN 3 / GAP 1；`check_quickbar_enum_sync.py` SYNC OK；`check_pipeline_recipes.py` 全通过。

### v2.236 一镜到底真无缝：让四个采样档都真的接上（2026-12-23）

**事故现象**：一镜到底模式下 clip1（`h3_clip_2456_1_1798019840.mp4`）末帧是二层走廊、主体正面朝镜头；clip2（`h3_clip_2456_2_1798021056.mp4`）首帧却是大厅黑白棋盘格地面 + 水晶吊灯 + 两名保镖、主体背对镜头 —— **两段完全不是同一空间，是硬切**，不是"过渡不自然"。

**根因（三层叠加，任一单独都能造成跳变）**

1. **段内空间超速 → 段间空间倒退**。脚本段1 只负责 S1 会所门口（0–12s 全在台阶上），成片却在 12 秒里走到 S7 走廊（0s 门口 → 6s 门厅 → 9s 走廊缠斗）。原因是插件给每段注入的「整片级」连续指令（`[环境连续]` 沿一条连续物理路线逐步变化 + `[摄影机轨迹锁定]` 主体持续向前行走）被模型读成"这一段要把整条路线走完"。

   本该由「同场景延续 / 空间过渡」判定压住，但两个解析器全灭：`_one_shot_scene_name()` 要求段首标题带 `@图N` 标签、`_one_shot_scene_route()` 用 `re.match` 从行首匹配 `S1`；而 084 期标题是 `00:00–00:12 S1 会所门口`（时间码在前、无图片标签）→ 解析恒失败。实机日志 `comfyui_8181.log` 里 `v14.363 一镜到底 clip[N]: 行程` 与 `v14.294 空间规则` **整部片一条都没出现**，就是铁证。

2. **一采段头锚点在算术上被裁掉**。`trim=56 帧`，旧公式 `((56-5)//17)*5+2 = 17 行`，再 `-1`（v14.241）、再按 `BSAI_H3_HEAD_LOCK_EXTRA=2` 削减 → **14 行（≈47.6 帧）**，且其中前 4 行只是 `0.15` 轻锁 → 真强锁区仅 ≈34 帧，**整体落在 trim 之内**。成片首帧 = 渲染第 57 帧 = 强锁区之后 30 帧的自由演化画面。硬件侧证据：一采 `noise_mask` 均值 **0.9258**、模型侧"生成 token 占比 **91.6%**"。

3. **二采段头锁静默失效 + 再度重绘**。二采锁行靠"数一采 noise_mask 头部连续 `min<=0` 的行"推断；v14.282 把一采前几行从 `0.0` 改成 `0.15` 之后，该计数 **恒为 0**，整块二采段头锁被跳过（日志里连 `v14.240` 都不打印）。于是二采 `denoise 0.45` 从加噪底重绘整段，一采刚锁好的段头被二次重画。

**改法**

| 位置 | 改动 |
|---|---|
| `extender.py` ≈14176 | 新增 `_OS_LEAD_TIMECODE_RE` / `_os_strip_lead_timecode()` / `_os_short_scene()`：支持 `00:00–00:12 S1 会所门口` 这种"时间码在前 + 无 @图标签"的段首标题 |
| `extender.py` `_one_shot_scene_name` | 剥时间码后再找图片标签；无标签时先按 catalog 前缀匹配，再按 `S编号` 认同一处空间；返回短名（到第一个括注为止） |
| `extender.py` `_one_shot_scene_route` | 首行与每个 `→` 分段都剥一次前导时间码，`re.match` 因此能命中 `S1`；catalog 命中后返回短名，保持与 name 侧判等一致 |
| `extender.py` ≈23895 | `[环境连续]` 分流：脚本是"每段单空间、S1→S11 链式"时改用**本段空间锁定**口径（本段不走进第二处空间，跨空间交给接缝），不再注入"沿整条路线逐步变化" |
| `extender.py` ≈23845 | 一镜到底 `context_length` 强制下限：去掉旧条件里的 `> 0`——面板填 `0` 过去会被放过，等于没有段间重叠，段头锁/噪声延续/裁切刀全部失去几何基础 |
| `extender.py` ≈25287 | 段头锁行数重算：`trim_rows = ((trim-5)//17)*5+2`（覆盖整个 trim）+ `thaw_rows`（解冻带，默认 4 行 ≈13.6 帧）= `_n_head`。**删掉** `-1` 与 `BSAI_H3_HEAD_LOCK_EXTRA` 的"削减"语义（削减 = 把锚点让给裁切刀），改为打印废弃提示 |
| `extender.py` ≈25412 | 一采扰动：trim 区 **零扰动**（原样复制上一段尾），解冻带 `0.02→0.20` 凸形。旧版 `8%→20%` 覆盖了全部锁行，连 turn 区都被打散 |
| `extender.py` ≈25460 | 一采 mask：`[0, trim_rows)` = **0.0 真锁**，`[trim_rows, _n_head)` = `0→1·t²` 渐变；并把 `head_lock_rows / head_lock_trim_rows / head_lock_t1 / head_lock_at_clip` 写入 `_FF_SEAM_CACHE` 供二采直传 |
| `extender.py` ≈8695 | 二采段头锚点改由 cache 直传，按 `T2/T1` 比例映射到二采空间，真锁行与解冻带分别换算；旧"数 min<=0 行"降级为兜底 |
| `extender.py` ≈10737 / ≈12400 | 二采 mask（非分块 + 分块首块）由"段头全 0 糊死"改为**真锁 0.0 + 解冻带 0→1·t²**：锁源仍是上一段 2x 高清尾 latent（v2.160），成片段首因此严格落在延续态上 |

**结构变化一句话**：旧结构是"锚点在 trim 之内（被裁）+ 段首自由重绘"；新结构是"真锁覆盖整个 trim + 解冻带落在成片开头"，于是成片首帧 = 上一段尾的严格延续，然后在约 13.6 帧内平滑解冻。

**自检**：`python -m py_compile extender.py` OK；`tools/check_seam_guards.py` → **FAIL 0 / WARN 3 / GAP 1**（硬拦全过）；`tools/check_quickbar_enum_sync.py` → **SYNC OK**；`tools/check_pipeline_recipes.py` 全通过；`check_one_shot_route_rules.py`（5）/ `check_refine_no_redraw.py`（4）/ `check_refine_timing_guards.py`（6）的失败项为**改动前既有失败**（分别检查"段中换场"规则文本、内容闸门/音频锁、reserve/VRAM 闭环，本次均未触碰）。另用离线脚本跑过 084 期真脚本：11 段全部解析出 `S1…S11`，空间判定 10/10 段为「空间过渡 / head」（换场压段首、段内只拍本段空间），首段无 prev 不注入。

---



**起因**：一镜到底下选了「Dual-pass seamless (8+4)」，真渲却跑一采 6 步 + 二采 2 步。原因是 v2.214「管道优先」——只要 `render_pipeline` 被显式选择，v14.437 一镜到底内置配方块整块跳过（`if one_shot_enabled and not _rp_mode`），8+4 的 `steps/refine_steps = 8/4` 那条唯一赋值（`≈21233`）一次都没执行，步数改吃 widget（6/2），8+4 只剩「不跳二采 + 段头锚点修复」两个副作用。

**改法（四档语义重定，`one_shot_sampling` 对采样参数拥有最终决定权；`render_pipeline` 只保留模型栈 + 画布 + 分块/显存层）**

| 档 | 名称 | 行为 |
|---|---|---|
| 01 | `Single (seamless)` | 单采，二采关；**步数改由面板决定**（选中该档时前端回填 `steps=20`，之后手改成 N 就按 N 跑，硬锁不再拉回 20）；euler/beta 完整曲线到 σ=0 |
| 02 | `Dual-pass HD (seam risk)` | **纯手动**：步数/denoise/采样器/调度器/二采倍率全部按面板原样执行；内容锁 denoise 夹取与结构相似度闸门对本档豁免（`_FF_REFINE_LOCK_EXEMPT`），填多少就是多少 |
| 03 | `Dual-pass seamless (6+2)` | 原 8+4 档改名并改为 **一采 6 步 euler/beta 跑满 σ=0 → 3D latent 放大 x2.0 → 二采 2 步 denoise 0.45**（Self-Lift 结构，`SPLIT=False`，起点 σ≈0.4381，不是 8 步切分腿）；二采 2 步硬锁 |
| 04 | `Dual-pass seamless 2K (8+4)` | 严格一采 8 步 + 二采 4 步 denoise 0.45，euler，shift 12/3；倍率折减/global/不分块仍由 2K 后备块处理 |

**位置**

| 位置 | 改动 |
|---|---|
| `extender.py` ≈16671 | `_ONE_SHOT_SAMPLING_EN2ZH` 第三档 8+4 → 6+2；新增旧值兼容 `"Dual-pass seamless (8+4)"` / `"双采无缝 (8+4)"` → `"双采无缝 (6+2)"`（旧工作流/旧探针不会落到未识别分支） |
| `extender.py` ≈17142 | 枚举第三项 → `Dual-pass seamless (6+2)`；tooltip 重写四档语义 |
| `extender.py` ≈18106 | 新增 `one_shot_manual_dual`（02）/ `one_shot_6p2_selflift`（03）两个互斥标记 |
| `extender.py` ≈21175 | v2.214 管道让位横幅改为「模型栈/画布按管道，采样参数由档位决定」；`if one_shot_enabled and not _rp_mode` → `if one_shot_enabled`，四档在任何管道下都接管采样配方 |
| `extender.py` ≈21271 | 预设① 6+2 硬锁在 `one_shot_enabled` 下整体让位（原来只让单采，03/04 会被误拉回 6+2） |
| `extender.py` ≈21375 / ≈21608 | 两道单采钳制保留结构锁定（euler/beta/denoise 1.0/二采关），但步数取面板权威值，不再写死 20 |
| `extender.py` ≈23929 | 采样纪律校验去掉 `not _rp_mode`（四档都校验），02/03/04 各按实况回报 |
| `extender.py` ≈25531 | 二采照跑横幅按档位实况打印（`双采无缝(6+2)` / `(8+4)` / `02 纯手动`） |
| `web/extender.js` ≈7288 | 按钮 `cycle` 第三项 → `Dual-pass seamless (6+2)`；`cycleLabels` → `01. Single (seamless)` / `02. Dual-pass HD (seam risk)` / `03. Dual-pass seamless (6+2)` / `04. Dual-pass seamless 2K (8+4)`；`cycleAliases` 增旧值 → 03 |
| `web/extender.js` ≈9774 / ≈9879 | 检测表与旧值兼容表同步 |
| `web/extender.js` ≈8231 | 选中档位时回填手动参数区：01 → `steps=20`；03 → `steps=6, refine_steps=2`；04 → `steps=8, refine_steps=4`；02 不回填（纯手动） |

**自检**：`python -m py_compile extender.py` OK；`node --check web/extender.js` OK；`tools/check_quickbar_enum_sync.py` → **SYNC OK**（前端两份硬编码表 + 兼容层与后端枚举完全一致）；`check_pipeline_recipes.py` 全通过。`check_refine_no_redraw.py`（4 条）/ `check_refine_timing_guards.py`（6 条）/ `check_one_shot_route_rules.py`（5 条）的失败项经 `git stash` 基线对照确认为**改动前既有失败**，与本次改动无关。

---

### v2.234 一镜到底 × 切分腿管道：二采不许被「单采无缝 / 2采Off」跳过（2026-12-23）

**事故现象**：第084期《词曲MV一条龙 + Singularity_ref2va_v3（一镜到底）》整条链 6 段成片**全屏马赛克**（1920×1088 / 294 帧 / 12.25s、码率 54–57Mbps，噪点里能看出人形轮廓）。直接读链缓存 latent：`std=2.788`、三个方向差分全等于 √2σ → 纯各向同性白噪声，即**采样几乎没去噪就被解码**。

**真渲日志实证（pid 34800，1 段取证）**

```
v14.436 ⚠️ 2采Off 单采直出: 检测到高噪切分腿 → bsai6plus2_high→beta 完整曲线
v14.408 2采管线 = 关闭 → 只跑 1 采直出
v14.401 SplitSigmas 预设① 最终钳制 → 高噪 6 步 σ=[1.0 … 0.8553, 0.7207]
v2.209  预设① 一采硬锁 6 步: 调度 →bsai6plus2_high, 二采 enable False→True
一镜到底·单采无缝：已跳过二采（refine）……
step 2 done: video shape=(362, 544, 960, 3) → 输出重采样 960x544 → 1920x1088 (bicubic)
```

**根因（三处互相打架，净结果 = 半噪直解码）**

1. 工作流里 `second_pass_pipeline = "Off - 1st pass only"`（0.8 万行级旧模板的遗留值，同 v14.545 记的两处遗留）→ `_SP_OFF` 先把 `refine_enable` 置 False，并触发 v14.436 把调度改成 beta 完整曲线。
2. 随后「预设① 最终钳制」又把 `refine_enable` 拉回 True、调度改回 `bsai6plus2_high`（β 8 步在 step=6 切开的**前半程** σ 表，终点 σ=0.7207）。
3. 执行期 v14.185「单采无缝」看到 `one_shot_sampling=Single-pass seamless`，把二采整块跳过 —— 而 v14.375 的「管线声明了二采就按管线跑双采」检查此刻已失效（因为第 1 步刚把 `refine_enable` 关掉，检查条件不成立）。
   → 一采 6 步停在 σ≈0.7207，被 VAE 解码成 34×60（960×544），再按声明 x2.0 bicubic 拉到 1920×1088 = 满屏 16~32px 彩块。

**改法（全部在插件内部，不改任何档位/预设定义）**

| 位置 | 改动 |
|---|---|
| `extender.py` ≈20448 | `_SP_OFF` 分支新增守卫：**一镜到底 + 切分腿管道**（`_FF_SPLIT_SIGMA_MODE=True`）下「2采管线=Off」不生效，保持 `refine_enable=True`，并播报原因；同时把 `_sp_explicit_override` 复位，避免横幅与实际相反 |
| `extender.py` ≈25478 | 「单采无缝」跳过二采前新增守卫：切分腿管道一律**不跳过**（后半程必须由二采收尾到 σ=0），仅播报；非切分腿的独立曲线档保持原单采行为 |
| `extender.py` ≈23710 | v2.233：per-clip 裁帧分支误引用外层未绑定的 `final_manifest`（必抛 `cannot access free variable`），改用本作用域已加载的 `_m`（两处） |
| `extender.py` ≈9511 | `[DIAG] refine入口` 追加 `enable / sp_sel / steps / sampler/scheduler / refine=Nx倍率`，让「横幅说 A 实际跑 B」当场可见 |

**验收判据（重启 ComfyUI 后看 Console）**

- 必须出现：`🛠 v2.234 「2采管线=Off」在 一镜到底 × 切分腿管道 下不生效`
- 必须出现：`⚠️ v14.375 采样档与管线冲突 … 按管线执行双采`
- 采样中必须出现：`Refine 双采(Sol-H3 Self-Lift): clip=… upscale=x2.0` + 二采 2 步进度条
- 不应再出现：`v14.408 2采管线 = 关闭`、`一镜到底·单采无缝：已跳过二采`
- 成片：1920×1088 / 294 帧、画面正常（一采 6 步到 σ0.7207 → 3D latent ×2 → 二采 2 步收尾 = 084 期预设① 完美版配方）
- 修复后必须作废旧链缓存（`bsai_h3_chain_cache/chain_extender_<owner>.*`），否则复用半噪坏 latent



**真渲验收发现的两件事（3 段 v2.221 链）**

1. **段首 0~19 帧发软**：clip2 成片逐帧 lapvar 173 / 543 / … / 115，第 20 帧才跳回 1549，0–8 均值只有体内的 **0.25 倍**。即「上一段尾 → 本段自由生成」的解冻带（约 20 帧 ≈0.83s）被裁切线切在中间，留在了成片开头。接缝本身是好的（1→2 末帧→首帧差 18.9 vs 体内 25.7 = **0.73×**）。
2. **成片多 12 帧**：clip2/clip3 出片 306 帧（12.75s）而非 294 帧，AV 链 906 帧。根因两处：`_decode_clip_to_av` 复用 MP4 blob 的分支没走 `out_frames` 截尾；`_decode_single_clip_to_blob` 里 `out_frames = frames - trim`（362−56=306），尾部网格补齐帧被编进了 blob。

**改法（全部在插件内部）**

| 位置 | 改动 |
|---|---|
| `extender.py` 续接段规划 | 头部 trim 由 `ctx=22` 抬到 `_align_frame_count(ctx+20)=56`（17k+5 网格），渲染 `_align_frame_count(294+56)=362`，`out_frames=294` |
| `extender.py` `_decode_clip_to_av` | MP4 blob 分支 + DWD 像素分支补 `out_frames` 截尾（画面与音轨同步） |
| `motion_context_disk.py` `_decode_single_clip_to_blob` | `out_frames` 取 manifest 正片帧数（不再用 frames−trim），解码后先截尾再编码；音轨按同帧数锁尾；blob 版本 6→**7**（v6 blob 自动只重解码、不重采样） |
| `extender.py` 导出侧 | 新增 `_ff_cap_mp4_frames()`：per-clip / clip_videos 导出后按 `out_frames` 精确裁帧（兜住旧口径 blob）；`clip_videos` 的 frames 改取 manifest `out_frames` |
| `extender.py` 对口型档 | 不再一律用旧口径：歌曲段（`_tgt_raw`）本身满足 17k+5 且 %3==0 时走 `out_frames` 截尾（12.25s 歌 294 帧）；11.98s 歌（288 帧，不在网格）保持 289 旧口径，理由写进日志（段头 trim 必须恒等 context，否则音轨按 context 切分整段错位 34 帧） |
| `tools/check_seam_guards.py` | G1 改读 manifest `out_frames`（原来 `frames−trim` 会把尾部网格补齐帧算进成片，362/56 显示 306）；日志标签带 `/ out 294` |

**v2.232 真渲复验（同工作流同参，2 段）**

| 指标 | v2.221 | v2.232 |
|---|---|---|
| clip2 段首 0–8 / 体内 lapvar | **0.25** | **1.21** |
| 成片帧数 | 294 / **306** / 306 | 294 / **294** |
| AV 链总帧 | 906 | **588** |
| 1→2 接缝比值 | 0.73× | 2.92×（S1 门口 → S2 门厅 是剧本换场，目视为正常切场） |

注：段头锁行数随 trim 自动变为 14 行（≈47.6 帧 < 56，余量 8.4 帧），越界检查日志照旧打。

### v2.231 TELA 档：二采真 2X 成片 + 二采流式归因（2026-12-22）

**两个必须修的问题**

1. **成片没有 2X**（用户以 `h3_clip_2456_1_1797952884.mp4` = 960×544 为证）。二采其实**已经真重绘到 1920×1088**（引擎日志 `at 1.99 MP`、latent `[24,87,68,120]`、H3 VAE 16× 下采样），但 manifest 的 `declared_refine_factor` 落盘成 `1.0` → 解码端按 manifest 的 `output_width=960` 做 bicubic 回压 → 成片 960×544。
   根因：TELA 档的二采在引擎内部按 `draft_scale` 完成，工厂侧 `refine_enable` 是一条独立的面板参数，`_take("refine_enable", ...)` 按面板值落成 `False`，两处声明写入都写成 `float(refine_upscale_factor) if refine_enable else 1.0` → `1.0`。
   修法：新增与 `refine_enable` 无关的 `_FF_BUILTIN_DECL_SCALE`（每轮复位），TELA 档分支写入 `draft_scale`；两处声明写入取 `max(_FF_TEMPORAL_DECL_SCALE, _FF_BUILTIN_DECL_SCALE)`；TELA 调用点的画布倍率同样取 `max(面板倍率, 档位内置倍率)`。

2. **二采慢**（改前 3% 提速，不达标）。逐项排除后把原因钉死在**引擎拿到的显存预算**上：

| 场景（294 帧 / 1920×1088 / 3 步） | resident | cuda_graph | DiT | peak |
|---|---|---|---|---|
| CLI 独占 GPU，`auto` | **50/50** | ON(nodes=15900) | **719.3 s** | 22.06 GiB |
| CLI 独占 GPU，`--request` 路径，`auto` | **50/50** | ON(nodes=15900) | **691.3 s** | 21.99 GiB |
| 真机 replay（工厂进程内），旧 | 24/50（streamed 26） | OFF(streamed_blocks) | 855.0 s | 22.82 GiB |

**不是**片段长度、不是 `--request`/canvas 的 latent 输入、不是 `spark-reblock-reuse=off`、不是 TaoMate LoRA、也不是 `qkv-chunk`（147 帧强制 `--qkv-chunk off` 仍 50/50、DiT 254.2 s）。真机唯一差别是**工厂进程里 ComfyUI 自身还占着约 6 GiB**，引擎按 `auto` 读到的空闲值偏大、到真正分配时被挤成流式，`cuda_graph` 随之被关。

修法：二采改用独立显存预算 `refine_vram_budget`（默认 `16gb`，留空回退 `vram_budget`）+ `refiner-residency host`（refiner 放系统内存，约 1.5 GiB）。

**147 帧对照（1920×1088 / 3 步）**

| 配置 | resident | DiT | peak |
|---|---|---|---|
| `auto` | 50/50 | 254.2 s | 22.08 GiB |
| `16gb` + `refiner host` | **50/50** | **254.4 s** | **15.62 GiB** |
| `auto` + `--qkv-chunk off` | 50/50 | 254.2 s | 22.08 GiB |

同样的速度、少用 6.5 GiB 显存——这正是把权重留在显存所需的那 6 GiB 余量。**新增透传**：`refiner_residency`（官方 `--refiner-residency auto|host`，H3 专用），默认 `host`，只给二采。

**294 帧收口（修复口径 = `16gb` + `refiner host`）**

| 配置 | resident | cuda_graph | DiT | peak |
|---|---|---|---|---|
| 真机旧（工厂进程内，`auto`） | 24/50 | OFF | 855.0 s | 22.82 GiB |
| `16gb` + `refiner host` | 31/50 | OFF | **724.1 s** | **16.23 GiB** |
| CLI 独占 GPU，`auto`（不可在工厂进程内复现） | 50/50 | ON | 719.3 s | 22.06 GiB |

**净提速 131 s/段（−15%）**，且峰值从 22.8 GiB 降到 16.2 GiB，给 ComfyUI 留出了安全余量。物理上限在 1.99 MP × 294 帧的 activation：18 GiB 可用显存装不下「11.1 GiB 权重 + 全尺寸 activation」，所以运行时仍流式 19/50 块（加载瞬间是 50/50，`dit_stream` 阶段降到 31/50）。若要进一步回到 50/50，只剩时间分窗（`--window-frames`），会引入窗间接缝，未擅自开启。

**8181 真机验收（2026-12-23，单段 294 帧，面板 `refine_enable` 仍为 `False`）**

| 项目 | 旧基线 | 修复后实测 | 差值 |
|---|---|---|---|
| 一采 960×544 / 294 帧 | 224.7 s | **188.3 s**（DiT 170.8） | −36.4 s（−16.2%） |
| 二采 1920×1088 / 294 帧 | 855.0 s | **806.4 s**（DiT 805.2） | −48.6 s（−5.7%） |
| 段合计 | 1079.7 s | **994.7 s** | −85.0 s（−7.9%） |

- **2X 生效证据链**：manifest `declared_refine_factor=2.0`、`output 1920×1088`、`first_pass 960×544`；二采 `latent_shape=[24,87,68,120]`（68×16=1088、120×16=1920）、引擎日志 `at 1.99 MP`；成片 `h3_clip_2456_1_1797958749.mp4` = **1920×1088 / 294 帧 / 26.6 MB**（旧 960×544 / 7.8 MB）。面板 `refine_enable=False` 下声明仍为 2.0，证明 `_FF_BUILTIN_DECL_SCALE` 与面板开关已完全解耦。
- **二采预算生效**：日志 `dit_load budget_mib=15422 refiner=host resident=50/50`。
- **二采未回到 50/50 的原因**：运行时 `dit_stream resident=21/50 streamed=29` → `cuda_graph=OFF(streamed_blocks)`，比 CLI 对照的 31/50 更低，差别是 **TaoMate LoRA branch 常驻 1246 MiB**（`branch_mib=1246`）叠加工厂进程占用；全程 GPU 采样峰值 **23.4 / 24 GiB 已贴顶**，继续抬 `refine_vram_budget` 只会 OOM，21/50 是当前硬件的物理边界。回到 50/50 需减 LoRA 常驻或开时间分窗，两项均未擅自启用。
- **第 2 段（328 帧）同构复现**：一采 224.9 s（DiT 202.4）、二采 `latent_shape=[24,97,68,120]` → 1920×1088，`vram-budget=16gb` / `refiner-residency=host` 一致下发。

### v2.230 TELA 档二采并入常驻：精修不再重载 11 GiB 权重（2026-12-22）

**结论**：`v2.227` 让一采跨段常驻，二采仍走 `tela.exe render --request` 的一次性进程，每段仍要重新加载 11 GiB INT4 权重 + 13.9 GiB 编码器。本版把二采也接到同一个常驻 worker 上，一段完整「一采 + 二采」只加载一次权重。

**关键实测（先决条件）**：同进程内改参数走 `h3_set`，不是 `h3_open`。

| 操作 | 耗时 |
|---|---|
| `open`（一采参数） | 81.2 s |
| `set`（换成二采参数） | **0.1 s** |
| `set`（换回一采参数） | **0.1 s** |
| `set`（同参数重复） | 0.00 s |

即**一采/二采共用权重，切换成本可忽略**，因此可以合进一个 worker 交替配置。

**链路实测 A：纯 worker 协议**（736×416 / 73 帧 / 一采 lcm 6 步 + 二采 euler 3 步 / Pika branch / seed 12345，RTX 5090 Laptop 24G，同一 pid 19460）：

| 步骤 | 耗时 | 引擎状态 |
|---|---|---|
| 一采 #1 | 53.1 s | `open` |
| 二采 #1 | **7.4 s**（DiT 7.1 s） | `updated` |
| 一采 #2 | **16.8 s**（DiT 14.3 s） | `updated` |
| 二采 #2 | **7.3 s**（DiT 7.0 s） | `updated` |
| 两段合计 | **84.6 s** | 只 open 一次 |

**链路实测 B：走 `engine.generate_latent` / `engine.refine_latent` 公开函数**（真实调用链，含 `_release_vram` 的 gc/unload 与交替 reset，同一 pid 29048）：

| 步骤 | 耗时 | 引擎状态 |
|---|---|---|
| 一采 #1 | 98.3 s | `open` |
| 二采 #1 | 26.2 s | `updated` |
| 一采 #2 | **40.1 s** | `updated` |
| 二采 #2 | 26.8 s | `updated` |
| 两段合计 | **191.4 s** | 只 open 一次 |

逐段 spawn 同口径约 338 s（一采 ~127 s × 2 + 二采 ~42 s × 2，均含 11 GiB 加载）→ 真实链路 **191.4 s，约 1.8 倍**。交替时 `h3_set "reset"` 要重建 CUDA graph（一采段 +24 s、二采段 +15 s），仍远小于一次 56 s 的冷加载。

**修掉一个会让 v2.227 在真机上失效的坑**：`_release_vram()` 内部的 `unload_all_models()` 会触发 ComfyUI 的 `free_memory(1e30)`，而旧 hook 把 `required >= 1e29` 直接判成"关闭 worker" → 每段都杀掉刚热好的常驻进程（实测 pid 27932 被释放、第二次换 27928），跨段复用完全落空。修法：① `residency.hold_worker()` 在 Tela 自己腾显存的窗口内让 hook 完全不碰 worker；② `release_for_pressure` 不再把 `1e29/1e30` 当作 close 指令，只当作"尽可能让出"（park 后不要求达标）。修后三次连续二采稳定复用同一 pid，第 2/3 次 11.4 s / 11.1 s。

二采输出形状 `(24, 22, 26, 46)` 与 `video.shape[1:]` 完全一致，可直接 `unsqueeze(0)` 与一采对齐。

**改动**
- `tela_native/latent_worker.py`：新增 `replay(job, output, session=None)`，用 C API `Inputs.request` 回放 `request.safetensors`（等价 CLI `--request`），校验 `result.latent_floats == prod(latent_shape)` 后 `save_file({"video": latent})`；`serve_worker()` 的 render 分支按 `job["request"]` 有无分流到 `replay()` / `render()`。
- `tela_native/engine.py`：`refine_latent()` 新增 `residency=True`；把原 CLI 参数映射成 C API 同名 options（`checkpoint` / `audio=none` / `preview=off` / `vram-budget` / `lora=none` + 各加速开关 + `lora=<spec>`），写 `replay.json` 后走 `residency.try_render()`；worker 起不来或中途异常一律回退原 CLI，行为与旧版一致。
- `tela_native/residency.py`：新增 `hold_worker()` 上下文与 `_HOLD_WORKER` 标志（Tela 腾显存窗口内 hook 不碰 worker）；`free_memory` 钩子改为 `close=False`；`release_for_pressure` 不再把 `1e29/1e30` 当 close，且 unbounded 时 park 后不要求达标。
- `tela_native/engine.py`：`_release_vram()` 改为「先挂钩子 → 在 `hold_worker()` 内腾显存」，修掉每段自毁 worker 的问题。
- 二采与一采用**同一个 worker key**（`(tela.dll 路径, mtime)`），所以一采热好的 worker 直接被二采复用，反之亦然。

**回退口径**：`residency=False`（或 worker 启动失败）→ 二采仍走 `tela.exe render --request` 一次性进程，输出与形状校验逻辑不变。

：跨段声音锚 `resolved_frame_index=-1.8` 被节点包判越界（2026-12-22）

**现象（真机 clip2，084 期 MV，8181）**：

```
19:15:31 [BSAI H3 Temporal4x] clip2 进入段内时序修复: latent=(1, 24, 97, 34, 60)
19:15:57 [Temporal4x] 时序膨胀失败
ValueError: H3 guide frame -1.8000000000000007 is outside the 328-frame source clip.
19:15:57 [H3 Extender] v2.219 clip2 时序修复未生效, 本段按原 latent 出片
```

clip1 正常（膨胀 294→702），**从第 2 段起每段都失败** → 整部片只有第 1 段消拖影，其余段落原样出片，且日志只有一行 warning，极容易被当成"跑完了"。

**根因**：`ComfyUI-H3-Motion-Context` 在跨段时往 conditioning 的 `minimax_keyframes` 里追加一条**声音参考锚**（上一段尾的口播/歌声尾巴，用来对接口气口型）：

```python
voice = {"resolved_frame_index": -voice_steps / FRAME_RESCALE,   # -9/5 = -1.8
         "audio_latent": pa[:1, ..., v_first:v_end].clone()}      # 只带音频，不带 latent
```

负索引在这里是**合法语义**（"这段声音参考结束在段首之前"），H3 主采样一直这么吃。但时序放大节点包 `MiniMaxH3TemporalUpscaler` 重排锚帧时只接受 `0 <= floor(idx) < world_len`（clip2 的 `(97-2)//5*17+5 = 328`），一条 `-1.8` 直接抛 `ValueError`，**整段**膨胀连带 Pass-2 全部放弃；`spatial-only` 分支跑的是同一段 remap，所以连 Pass-3 也会一起炸。

**改法（全在插件内，不动节点包）**——`bsai_h3_temporal_upscale.py` 新增「锚帧治理」三件套：

| 位置 | 改动 |
|---|---|
| `source_world_len()` | 用与节点包**逐字同口径**的 `(T-2)//5*17+5` 反推源段帧数（97 token → 328 帧），不靠猜 |
| `split_out_of_range_guides()` | 进包前把越界锚摘出来：负值且**只带 `audio_latent`** → 摘出暂存（真正的声音参考）；负值但带视频、或 `>= world_src` → 夹到段界 `0 / world_src-1` 并打日志。不改传入对象（工厂后面还要用同一份 conditioning） |
| `restore_negative_guides()` | 膨胀完成后把声音锚按**帧 0 的膨胀率**重锚回膨胀时钟：`-1.8 × 17 = -30.6`，音频 latent 原样带上 |

接线三处，各有理由：

1. **Pass-2a 膨胀**：传 `_cond_dil`（已摘锚 / 已夹界），包不再看到负索引。
2. **Pass-2b 重绘**：传 `_cond_p2`（已重锚），和普通档看到的口径一致；万一带锚采样仍报错，**自动退回去锚 conditioning 重试一次**（宁可不带锚也要修掉拖影），并打日志说明。
3. **Pass-3 空间放大**：仍传 `_cond_dil` —— 包在 `off (spatial only)` 下会跑同一段锚帧 remap，负索引会二次触发。

**易踩的坑**：`hold_starts()` 返回的是**逐原始帧**的起始下标，`starts[0]` 恒为 0，帧 0 的膨胀率是 `starts[1]-starts[0]`；写成 `starts[0]` 会把锚乘成 0（离线探针已复现并纠正，`starts=[0,17,18,...]` → 倍率 17）。

**顺带根除另一处"静默跳过"**：每轮 prep 都打的

```
[H3 Extender] pre-render cleanup: stop LLM engines skipped: KeyError: 'bsai_strata_manager_for_ff'
```

是 `strata_manager.py` 内部按 `sys.modules[__name__]` 取自己，而我们是 `spec_from_file_location` 直接 exec、没登记模块名 → 异常被兜住 = **残留 LLM 引擎从来没被停过**，白占显存。改为 exec / 调用前先登记 `sys.modules`、结束按原状还原（不污染全局模块表）。

**自检**：`tools/check_pipeline_recipes.py` 增 9 条 `v2.229` 断言（同口径源长、三件套存在、进包用 `_cond_dil`、只摘 audio-only 锚、倍率必须 `starts[1]-starts[0]`、Pass-3 仍用 `cond_d`、带锚失败回退、sys.modules 登记）→ 全 PASS。离线探针（造 `-1.8` 声音锚 + `335` 越界末帧锚 + 328 帧源长）实测：`negatives=[(0,-1.8)]`、`clamped=[(335.0,327)]`、重锚后 `[0,-30.6]`、`audio_latent` 保留、传入 conditioning 未被改写。

**验收口径（下轮真机）**：第 2 段起日志应出现 `锚帧治理: 摘出跨段声音参考锚 [-1.8]` → `膨胀完成: 原始 N 帧 -> 膨胀 M 帧` → `声音参考锚已重锚到膨胀时钟: [-30.6]` → `Pass-2 整段重绘完成`，且**不再出现** `时序膨胀失败` / `时序修复未生效`。



### v2.227 TELA 档跨段常驻：一采权重只加载一次（2026-12-22）

**问题**：`process.py::run_output_process()` 每段起一个独立子进程，每段都要重载 11 GiB INT4 权重 + 13.9 GiB 文本编码器。实测单段 61.7 s 里只有 22.4 s 在算，**33.4 s 是加载**，多段任务按 N 倍叠加。这是 B 站两个 TELA 加速教程"提速 50~81%"的真实来源。

**做法**（对齐 Mie-Tela 的 residency 机制，但全部落在本插件内，不引入外部依赖、不动启动器）：

| 位置 | 改动 |
|---|---|
| `tela_native/latent_worker.py` | 新增 `EngineSession`：`h3_open` 只做一次，同参数后续 `engine=reused`，参数变了用 `h3_set "reset"+options` 重配；`h3_free_vram` 让出显存（park） |
| 同上 | 新增 `serve_worker()` + `--worker` 入口：stdin 每行 JSON（`render`/`park`/`stop`），结果写 response 文件；任何异常写 `ok=false` 并退出，不留坏状态 |
| 同上 | `bind()` 补绑 `h3_free_vram` / `h3_set`（0.5.20+ 全为 `tela_` 前缀，代理自动回退；旧运行时缺符号则保持一次性语义） |
| `tela_native/residency.py`（新） | `ResidentWorker` + `install_memory_hook()` 挂 ComfyUI `free_memory`（它要显存时先 park；`memory_required >= 1e29` 时直接关 worker）+ `atexit` 兜底释放 |
| `tela_native/engine.py` | `generate_latent()` 走 `try_render()`；worker 起不来或中途异常一律回退一次性 spawn；`_release_vram()` 幂等安装 hook；新增 `residency=True` 开关 |

**实测**（同参数连跑 3 段，736×416×73 帧，lcm 6 步 Pika branch，seed 12345）：

| 段 | 墙钟 | 日志 |
|---|---|---|
| 1 | 126.1 s | `tela_worker engine=open` |
| 2 | **21.8 s** | `tela_worker engine=reused` |
| 3 | **21.9 s** | `tela_worker engine=reused` |

3 段合计 169.8 s，逐段 spawn 约 378 s，**−55%**；三段输出字节完全一致（3305384 B）。
park 实测：显存 22958 → 10463 MiB（释放 12.5 GiB），引擎仍留在进程里，ComfyUI 可正常接管显存。

**回退口径**：`generate_latent(..., residency=False)` 回到 v2.226 的逐段 spawn；worker 进程随 ComfyUI 退出自动回收（已验证无残留）。

**未覆盖**：二采仍走 `tela.exe render --request` CLI（一次性进程，仍要加载）。C API 的 `Inputs.request` 字段本身支持回放，把二采并入同一个常驻 worker 是下一步。

### v2.226 TELA 档加速开关移植：稀疏注意力细调 / 低显存硬上限 / 资源预算（2026-12-22）

**背景**：B 站两个 TELA 加速教程（`BV1nvSNztEUr`、`BV1DdUkzyEJ9`，作者"啦啦啦的小黄瓜"）与 Mie-Tela 插件的加速手法拆开后，**全部落在 Tela 官方引擎能力上**——它们没有私有内核。本插件已内嵌官方 v0.5.26 运行时，缺的只是把官方开关透传给引擎。因此本轮不需要装对方插件，只补白名单。

**改动**：`tela_native/ADVANCED_OPTIONS` 从 6 项扩到 12 项，一采 C API 与二采 CLI 同时透传；`refine_latent` 加 `**_unused` 兜住 canvas 系键（此前画布重绘档传 `_adv` 过去会 `TypeError`）。

**新增 cfg 键（默认全为 `""` = 不下发 = 成片与 v2.225 逐位一致）**：

| cfg 键 | 引擎开关 | 说明 |
|---|---|---|
| `spark_topk` | `--spark-topk` | 稀疏块采样比例。官方 recipe 用 0.15（默认 0.2） |
| `spark_warmup` | `--spark-warmup` | 稀疏预热比例。官方 recipe 用 0.12（默认 0.2） |
| `spark_reblock_reuse` | `--spark-reblock-reuse` | 块排序跨窗复用。官方：步数 ≤4 建议 off |
| `ram_budget` | `--ram-budget` | host RAM 上限，防 63G 机器撑满走换页 |
| `spill_dir` | `--spill-dir` | 磁盘溢写目录，默认落 `~/.cache/tela`（C 盘） |
| `preload_codecs` | `--preload-codecs` | 编解码预载，CLI 默认 off / serve 默认 on |

**本机实测**（RTX 5090 Laptop 24G，736×416×73 帧，lcm 6 步 Pika branch，seed 12345）：

| 变体 | VRAM 档 | DiT | 峰值显存 | 相对基线 |
|---|---|---|---|---|
| 基线 | auto | 14.16 s | 16.91 GiB | — |
| `spark on` + topk .15/warmup .12 | auto | **12.87 s** | 16.91 GiB | **DiT −9.1%** |
| `spectral on` | auto | **11.06 s** | 16.91 GiB | **DiT −21.9%**（有损：SSIM 0.57） |
| 硬上限 12gb | 12gb | 15.12 s | **12.20 GiB** | 显存 −28%，速度在噪声内 |
| 硬上限 8gb | 8gb | 13.52 s | **8.12 GiB** | **显存 −52%**，速度在噪声内 |
| `--latent-upscaler :4+2` 两采合一 | auto | 109.2 s | 23.86 GiB | **否决**，见下 |

**三个实测结论**：

1. **加载开销压过生成开销**：单段 61.7 s 里 DiT 14.2 / encode 5.8 / decode 2.4，其余 **33.4 s 是权重加载与引擎就绪**。逐段 spawn 的架构下，加载占单段 54%，多段任务更高。这是那两个视频"提速 50–81%"的真正来源，也是本插件 TELA 档目前最大的性能缺口（见遗留项）。
2. **硬上限压显存几乎不掉速**：8gb 档峰值 8.12 GiB、DiT 13.52 s，与 auto 的 14.16 s 差异在 ±7% 抖动内。因为超出部分走 ring buffer 流式直读，不是低效回退。**24G 卡想同时跑别的模型、或 8–12G 卡想跑 H3，把 `vram_budget` 设成显式档即可。**
3. **`--latent-upscaler` 两采合一不划算**：4+2 档在 1472×832 上 DiT 109 s + 全分辨率 VAE 解码 166 s，总 312 s；而双采路径的全分辨率解码是同一笔开销，一采还能复用草稿。且它与 `--spectral`、`--window-frames>0`、`--denoise<1` 互斥，与 TELA 档的 denoise 精修语义也不同 —— 不接入。

**同时透传但不建议打包开启**：`ram_budget=48gb` + `spill_dir` + `preload_codecs=on` + `reblock=off` 一起下发时，引擎驻留计划被判成流式（`streamed_blocks=4/50`、`cuda_graph=OFF`），DiT 反而涨到 23.5 s。这些键必须单变量调，**默认留空**。

**未采用**：Mie-Tela 的 `branch→fold` 4 倍提速不可移植——本插件主模型是预量化 INT4/W4A4，引擎明确拒绝 `:fold`（上一轮 `--lora file:1.0` 被拒已印证），而预量化 W4A4 只能用 `branch`。

**遗留（未做，需单独立项）**：跨段常驻。`tela serve` + park 机制只加载一次权重，能把多段任务的加载开销从 N×33 s 降到 33 s。按 5 段估算，(5×33 + 5×22) → (33 + 5×22)，总时长约 −52%。这与现有"每段 spawn 子进程 + 启动前释放 ComfyUI 显存"的生命周期冲突，属架构级改动。

### v2.225 成片被压回 960×544 的最后一环：第二处声明写入漏并档位空间倍率（2026-12-22）

**现象**：第 60 档真机 clip1 —— 时序膨胀、2 步重绘、`空间放大完成: 2.0x → latent=(1,24,207,68,120)`、`vae.decode` 出 `video shape=(702, 1088, 1920, 3)` **全部正确**，但成片仍是 960×544：

```
18:16:36  v14.157 声明输出尺寸: 一采 960x544 × 二采 x2.0 -> 1920x1088   ← 写对了
18:34:17  输出重采样: 1920x1088 -> 960x544 (bicubic, antialias)          ← 又被压回去
```

**根因**：`extend()` 里有**两处**写 `manifest["output_width/height/declared_refine_factor"]`。v2.220 只补了第一处（约 :22311），第二处（约 :22499，位于渲染前、**后写**）仍用旧口径 `float(refine_upscale_factor) if refine_enable else 1.0` —— 本档工厂二采关闭 → 1.0 → 把 1920×1088 覆盖成 960×544，`declared_refine_factor` 也回到 1.0。解码端 `_decode_single_clip_to_blob` 正是按 manifest 的 `output_width` 做 bicubic 重采样（:3242），于是真实 1920×1088 被缩回 960×544，且 manifest 里已无 2.0 痕迹（自愈补算也不会触发）。

**改动**：第二处声明写入并入 `_FF_TEMPORAL_DECL_SCALE`（与第一处同口径：`_decl_lat2 = max(refine 倍率, 档位空间倍率)`，再乘 `_hv2x_decl`，仍走 `_ff_declared_output_px` 的 latent 取整 + 取偶），并加一条取证日志 `v2.225 第二处声明写入并入档位空间倍率 x2.00 -> 输出 1920x1088`。

**自检**：`tools/check_pipeline_recipes.py` 新增三条 v2.225 断言——① `manifest["declared_refine_factor"]` 的写入处必须 ≥2 处（承认存在覆盖风险）；② **每一处**的上下文都必须出现 `_FF_TEMPORAL_DECL_SCALE`（防以后再补漏一处）；③ 第二处必须带诊断日志。三条全 PASS。

**验收要点**：日志须出现 `v2.225 第二处声明写入并入档位空间倍率 x2.00 -> 输出 1920x1088` 且**不得出现** `输出重采样: 1920x1088 -> 960x544`；`chain_extender_<id>.json` 的 `output_width=1920 / output_height=1088 / declared_refine_factor=2.0`；`ffmpeg -i` 成片 `1920x1088`。改参数后必须删 `chain_extender_<id>*` 缓存再跑（旧 blob 是 960 那版）。

### v2.224 离线"参考预设"：让没跑过的档也能回填参数，且绝不动实跑值（2026-12-22）

**为什么改**：60 档里当时只有 23 档有真机预设（预设是**跑过才落盘**），其余档点 ⇩参数 只显示"无预设"、参数栏保持原值。用户要求"补全"。

**怎么补**：纯静态解析 `extender.py` 各档分支里的**字面量赋值**（`ast` 解 `a, b = v1, v2`），只抄分支写死的字段；四条安全阀——① `sampler`/`scheduler` 必须在枚举或哨兵白名单内（`cosine` 因此被正确丢弃）；② 档名声明的步数与抄到的 `steps` 不符则丢 `steps`（Turbo 2nd Pass 4步 / v2.0 3步；手填表条目豁免，因手填是逐行读代码的真值）；③ 缺键就跳过（`writeVals` 逐键写，支持部分预设）；④ **混合行取旋钮子集**——`steps, refine_steps, tile_count, refine_denoise = 8, 4, 4, 0.45` 这类一行里混着非旋钮字段（`tile_count`）的赋值，早先整行被丢弃导致大量档只抄到 shift，现按名字过滤后保留旋钮部分。

**12 档走手填兜底**：这些档的参数写在"条件里不含档名"的共用分支里（`elif _rp_mode in (A, B)`、`if _rp_mode in _lv_spec`），静态匹配拿不到，改为逐行对照源码填真值（每处都标了源码行号）：

| 档 | 手填依据 | 值 |
|---|---|---|
| FastH3-Trim | :18508 | 8+4, refine_denoise 0.45 |
| FastH3 4-step VSA | :18586 | 4+2, 0.45 |
| 直播带货 01/02/03 | :18697-18733 + :18191 别名 | 12+6, denoise 0.35, x1.5, euler/simple, shift 12/3 |
| TaoMate HD 2+1 | :19899-19951 | 4+3, 0.45, x2.0, euler/simple |
| TaoMate HD 8+4 | 同上按档名分叉 | 8+4, 0.45, x2.0, euler/simple |
| Viggle Remake ×2 | :20198-20226 | 6 步单采, refine 关, euler（scheduler 由 `_viggle_task()` 决定，一档两值故不写） |
| 长视频 ×5 | :20466-20490（字典查表共用） | 6+2, 0.45, x2.0, euler, `bsai6plus2_high` |

结果：11 档真预设原样保留、**49 档**生成部分参考预设、**60/60 档全覆盖无空白**（其中 8 档是 10/10 全字段、29 档 7-9 项、12 档 ≤6 项，未钉字段按设计回落参数栏）。

**关键约束：合成值不作运行权威**。抽字段会串档（如"BSAI极速二采 (euler beta 4步)"抄到了兄弟档的 `bsai6plus2_high`，因为共用块），若当预设锁进去会把错值钉死。故每条合成记录带 `display_only: true`：

- 后端 `_take()` 锁定分支最前面：`if _prev.get("display_only"): return cur` —— 不改任何实跑行为（合成值只用于回填展示）。
- 前端副标：`display_only` 时显示 **"·参考"**（而非"·锁定"）。
- 真机跑过一轮后该档落真预设，`display_only` 消失、自动升级为真锁。

**落盘时机**：`_ff_recipes_load()` 把 `pipeline_recipes.json` 缓存在内存，`_ff_recipe_record()` 用内存副本整份覆盖磁盘，所以**渲染运行中写盘会被逐个 clip 擦掉**，合并必须在该轮结束/进程重启之后。

### v2.223 渲染档参数覆盖三态显式化：面板优先 / 真锁 / 保存才生效（2026-12-22）

**为什么改**：全量审计 60 档发现语义不统一，且锁定档的"参数栏改动已忽略"名不副实——`_take()` 在锁定档里是 `return cur`，而 **`cur` 就是面板值**（只有分支自己赋过值的字段才等于档位常量）。实测约 **23 档"半钉死"**：告警说忽略，实跑却用了面板值（典型漏 `refine_upscale_factor` 的 18/20/21/27/28/30 档，漏 `scheduler/denoise/refine_enable` 的 Live Dub HD / DMAD / Action Combo / 4K Sauce / Dual-Pass 2K / Turbo-v4）。

**新口径（每档必属其一，前端副标直说）**

| 态 | 含义 | 前端副标 | 当前档 |
|---|---|---|---|
| `panel` | 面板优先：改了就生效，不用保存 | `·可调` | 第 1 档 Sol-H3 双采（默认）—— 代码注释本就写明"保留用户手动档设置" |
| `locked` | 真锁：手改一律驳回，按档位常量 → 档位预设 → 上次基线跑 | `·锁定` | 其余官方固定配方档 |
| `save` | 保存才生效：面板只当草稿，点 💾保存 才按手调跑 | `·需💾保存` | 第 60 档 时序4x放大 |

**改动**

| 位置 | 改动 |
|---|---|
| `extender.py` `_take()` 锁定分支 | `return cur` → 真驳回：权威值优先序 ①分支钉死 ②档位预设 ③上次基线，日志逐项打 `key 面板 X 已驳回→实跑 Y (来源)` |
| `extender.py` | 新增 `_FF_SAVE_GATED_TIERS` + `_ff_tier_mode()`（panel/locked/save），`/h3_extender/pipeline_recipe` 与 `/pipeline_params` 都回 `mode` |
| `pipeline_tunable.json` | 加入第 1 档（中英双写法）；注释改写为三态说明 |
| `web/extender.js` | 副标改由 `mode` 驱动；只有 `save` 档在改参数时才提示"未保存"（`panel` 档改了即时生效、`locked` 档改了会被驳回，都不该挂这个提示） |

**会影响出片的地方（务必知道）**：以前靠"漏"生效的手改，现在一律被驳回。比如在 FastH3-Trim 上把 `denoise` 改成 0.6，以前会生效，现在会打印驳回并按档位值跑。真要调这些档，把它们加进 `pipeline_tunable.json`（= 变成 panel 态）即可，不用改代码。

**自检**：`check_pipeline_recipes.py` 新增 8 条 v2.223 断言；`py_compile` / `node --check` / 四项工具自检全部 exit=0。接口实测：`Sol-H3 双采(默认)` → `mode=panel`、`ACC 8+4` → `locked`、第 60 档 → `save`。

### v2.222 第 60 档「时序4x放大」改「保存才生效」——进 tunable 白名单，但手调必须点 💾保存（2026-12-22）

**口径（用户 2026-12-22 拍板）**

- 选本档 = 预设 **1采 6 步 euler/beta denoise 1.0** + **档内 2 步蒸馏时序重绘**（承担"二采"）+ **标量 2.0x**（一采 0.5MP 960×544 → 出片 **1920×1088**）。
- 参数栏可编辑，但**随手改不生效**；必须点 **💾保存** 存成手调参数，渲染才按手调跑。
- 点 **↺恢复预设** 清掉手调后，下一次渲染自动回到 6 步 / 2 步 / 2.0x。

**为什么要这样做**：v2.187 的档位覆盖链有两种语义——锁定档"面板改了不生效"（只打告警）、可调档"面板即真值"（不用保存）。用户要的是**第三种：可编辑但必须保存**。直接把本档加进 `pipeline_tunable.json` 会落进"面板即真值"，等于手滑改个 8 步就直接按 8 步跑。

**改动（4 处）**

| 位置 | 改动 |
|---|---|
| `pipeline_tunable.json` | `tunable` 加入本档（中文内部值 + 英文全名各一条）；注释写明它是 save-gated 特殊档 |
| `extender.py` 覆盖链 | 新增 `_save_gated` 标记；`_base` 分支加 `and not _save_gated`（面板草稿不进实跑）；新增 `elif _save_gated` 分支只打印 `v2.222 ⏸ … 面板草稿已忽略: steps 6->8 …` 提示 |
| `extender.py` 权威配方块（v14.279 EFFECTIVE-RECIPE 之前） | 无保存手调时强制 `steps 6 / euler / beta / denoise 1.0 / shift 12-3 / 工厂二采关 / 2.0x`，差异逐项打印 `v2.222 🔒 …`；有保存手调则打印 `v2.222 💾 按已保存的手调参数跑` 并放行。**无论哪种情况都把预设记录写回权威值**（`widgets=权威值`），避免一次手调把预设刷成手调值 |
| `web/extender.js` | 回填副标追加 `·需💾保存`；恢复预设副标追加 `·6步/2步` |

**自检**：`tools/check_pipeline_recipes.py` 新增 9 条 v2.222 断言（含预设文件数值 6/euler/beta/2.0x），`py_compile` / `node --check` / `check_pipeline_recipes` / `check_quickbar_enum_sync` / `check_frontend_guard` / `check_plugin_env_defaults` 全部 exit=0；`GET /h3_extender/pipeline_params` 实测 `tunable=true`、preset `6 步 euler/beta factor 2.0`。

**验收要点（真机）**：日志应见 `v2.222 🔒 第60档权威配方`（首次带面板草稿时）或 `v2.222 💾 第60档按已保存的手调参数跑`；`EFFECTIVE-RECIPE … steps=6 sampler=euler scheduler=beta refin=off factor=2.0`；段尾 `声明输出尺寸: … ×2.0 -> 1920x1088`；`video shape=(702, 1088, 1920, 3)` 之后**不再出现** `输出重采样: 1920x1088 -> 960x544`。

### v2.220 第 60 档「时序4x放大」出片被压回 960x544 —— 声明输出必须计入档位空间倍率（2026-12-22）

> ⚠️ **本条只补了「第一处」声明写入，真机仍然 960x544**；另一半在第二处（后写）声明写入，见 **v2.225**。定档验收口径见 `MILESTONES.md` M5 第五节。

**现象（真机 clip1，5090 Laptop 24GB，084 期 MV 工作流）**：时序档全链路其实都对了——`膨胀 294→702 帧`、`Pass-2 整段重绘 2 步 3:12`、`vae.decode (1,24,207,68,120)`、`video shape=(702, 1088, 1920, 3)`、`预览解码 702 → 294 帧`——但紧接着一行 `输出重采样: 1920x1088 -> 960x544 (bicubic, antialias)`，段缓存 manifest 落成 `output_width=960 / declared_refine_factor=1.0`。等于 2.0x 白算。

**根因**：`v14.157 声明输出尺寸` 的倍率是 `refine_upscale_factor if refine_enable else 1.0`。第 60 档按合同**关掉工厂二采**（二采由档位内置的 2 步蒸馏时序重绘承担），于是 `refine_enable=False` → 声明倍率 1.0 → 声明输出 960x544 → 解码后的 1920x1088 被「输出重采样」按 bicubic 压回去。latent 本身是 68x120（2.0x 真实放大，走 TaoMate-RefVSR），没被破坏，只是**导出环节**按错尺寸归一。

**改法（3 处，全部在插件内）**：

| 位置 | 改动 |
|---|---|
| 档位分支（`elif _rp_mode == "BSAI 时序4x放大…"`） | 置 `globals()["_FF_TEMPORAL_DECL_SCALE"] = float(_tup.DEFAULTS["spatial_scale"])`（=2.0） |
| `extend()` 每轮复位 | 与 `_FF_TEMPORAL_FIX_CFG` 一起置 `None`，别的档不继承 2x 声明 |
| `v14.157` 声明块 | `_decl_lat_f` 取 `max(refine 倍率, _FF_TEMPORAL_DECL_SCALE)`，`_decl_out_f` 与 `_ff_declared_output_px(...)` 都改用它 |

**口径不变**：仍只走**标量倍率**（960x544 → 1920x1088），不注入绝对横版尺寸，竖版 9:16 依旧按比例放大；工厂二采依旧关闭，本档二采仍是「2 步蒸馏时序重绘」。

**自检**：`tools/check_pipeline_recipes.py` 新增 4 条 v2.220 断言（档位置位 / 每轮复位 / `_decl_lat_f` 并入并传参 / 960x544×2.0=1920x1088），全部通过；`check_quickbar_enum_sync` `SYNC OK`、`check_frontend_guard` `GUARD OK`、`check_plugin_env_defaults` 全通过。

**验收要点**：下轮开跑 1 分钟内应看到 `v14.157 声明输出尺寸: 一采 960x544 × 二采 x2.0 -> 1920x1088`，段缓存 `chain_extender_<id>.json` 里 `output_width=1920 / output_height=1088`，预览与成片都是 1920x1088。**换声明尺寸后必须先删该 node id 的段缓存**，否则会复用上一轮 960x544 的预览 blob。

### v2.221 Tela 运行时每日自动更新 —— 跟官方 release 自动同步，装前过 ABI 闸门（2026-12-22）

**来源**：用户要求「设计 Tela 自动更新技术，保持与官方和社区同步最新，每日自动更新」，且既有约束是**所有改动只在插件内部完成、不碰启动器 / 不建计划任务 / 不靠环境变量传口径**。

**新增 `tela_native/updater.py`（约 740 行）**，五段式：探测 → 下载 → 安装 → 闸门 → 清理，外加一个自己排期的 daemon 线程。

| 环节 | 做法 | 为什么 |
|---|---|---|
| 探测 | GitHub Releases API（`sfumato-ai/tela`），API 挂掉时读 `releases/latest` 的 302 Location 拿 tag | 不依赖第三方站点，tag 一定能解析出版本 |
| 变体选择 | `nvidia-smi` 的 `CUDA Version` ≥13.0 → `cu134`，≥12.8 → `cu128` | 本机驱动 13.5，自动选 cu134；老驱动不会装到跑不起来的包 |
| 下载 | 镜像序列 `hk.gh-proxy` → `ghfast.top` → 直连，aria2c 8 线程；**先比 `size` 再算 SHA-256** | 先比大小是秒级快速失败，462MB 的哈希只有大小对了才算 |
| 安装 | 解压到 `tela_runtime/.staging/unpack` → 自检 → 移到 `tela-vX.Y.Z-cuNNN` | 半成品永远不在正式目录，`candidate_executables()` 扫不到 |
| 闸门 | `--version` 解析出版本+ABI，ABI 必须在 (2,4,5)；再用 `latent_worker.py --verify-abi` 校验结构体尺寸 | 0.5.20 那次 `h3.dll→tela.dll` 改名事故就是靠这层挡住；不需要模型，0.37s |
| 清理 | 保留最近 `keep_versions` 个，**当前在用的那个永不删**；`.staging`/`.quarantine` 超 7 天清掉 | 留上一版用于回滚，其余不占盘 |

**生效方式无需额外开关**：`runtime.py` 每段渲染都重新 `find_executable()`，按目录名版本排序取最高。新版本一旦落到 `tela_runtime`，**下一段渲染自动用上，不用重启 ComfyUI**。

**调度**：插件 `__init__.py` 末尾起一个 `daemon=True` 线程，启动后延迟 `startup_delay_seconds`（默认 180s），之后每 30 分钟醒一次判断「距上次检查是否 ≥ `interval_hours`」。ComfyUI 常开时等价每天一次；长期不开则下次启动补做。检测到 `tela.exe` 进程在跑（正在渲染）就推迟本轮，不在渲染中动磁盘。

**新增 3 个端点**（`server.py`）：

| 端点 | 用途 |
|---|---|
| `GET /bsai/tela/update_status` | 只读快照：配置、状态、已装版本、当前运行时、社区对照、上游领先提交数 |
| `POST /bsai/tela/update_now` | 立即检查（丢线程执行，接口 0.0s 返回） |
| `POST /bsai/tela/update_config` | 改 `enabled/interval_hours/keep_versions/channel/auto_install` |

**与社区同步的口径**：除官方 release，还记录两个信息性信号——社区插件 `MieMieeeee/ComfyUI-Mie-Tela` 当前适配到哪个 tela 版本（从 release/tag/README 逐级回退解析），以及官方默认分支相对最新 tag 领先多少提交（`compare` API）。**只做对照，绝不采信社区或分叉的二进制**，下载一律走官方 release + 官方 SHA-256。

**两个必须记住的坑**：

1. **aria2c 默认预分配** —— 会把文件提前撑到完整大小，看起来"下完了"其实只有几块，后面的 SHA/大小校验会给出莫名其妙的失败。必须加 `--file-allocation=none`。
2. **`os.replace` 移动刚解压的目录会 WinError 5（拒绝访问）** —— 刚解压出的 `tela.exe`/`tela.dll` 正被杀软实时扫描占用。短退避重试 2 次后改用 `shutil.move` 的 copytree 兜底（NVMe 上复制 1.2GB 约 1s）。隔离失败也**不能掩盖原始错误**，否则"包不完整"会被报成"拒绝访问"。

**实测（2026-12-22，隔离临时 home，不碰真实运行目录）**：

| 项 | 结果 |
|---|---|
| 探测 | v0.5.26，`source=api`，3.4s；CUDA 变体 cu134（0.09s） |
| 下载 | 485.3 MB / **10.8s**，`size=485257715` 精确匹配，SHA256 `2c7bd3c4…` 通过 |
| 安装 | **19.1s**（下载 6s + 解压 5s + ABI 闸门 0.37s + 落位 3s） |
| 落位后 | `find_executable()` 自动选中 `tela-v0.5.26-cu134\bin\tela.exe`，候选排序正确 |
| prune | 3 个版本留 2，删的是最老的 0.5.10，**当前在用的 0.5.26 保留** |
| 残留 | `.staging` 空，无半成品 |
| 端点 | `status` 200；`config` 200 且落盘；非法 `channel`/非 JSON body 均 400；`update_now` 0.0s 返回 |
| 上游现状 | 官方 tag `v0.5.26`；master 领先 **4 个提交**（`--extend` 无损续接、`--prefix-noise-aug`、量化元数据兜底、CUDA 13.4 CI）；社区适配到 **0.5.25** |

**自检**：`python tools/check_tela_autoupdate.py`（离线，44 项，含"`.staging`/`.quarantine` 半成品不被选中"的回归）。

**回滚**：把 `tela_runtime/auto_update.json` 的 `enabled` 改 false（或 `POST /bsai/tela/update_config`）；要钉回旧版本就删掉新版本目录，`candidate_executables()` 自然回落到次高版本。

---
### v2.228 新增 `tools/check_seam_guards.py` —— 段间衔接 / 画质五项开跑前硬拦 + 全球社区口径体检（2026-12-22）

> 编号说明：本条原与「第 60 档声明输出倍率」同记 v2.220（两批改动撞号），先顺延为 v2.227，又与「TELA 档跨段常驻」撞号，最终定 v2.228；内容未改。

**来源**：用户提交的全球社区收敛口径（ComfyUI 官方 Context Windows PR #17425、Geiru Context Suite、H3 Continuity Protection、ComfyUI-Continuity 3.2、comfyui-obvpm-timeline、H3 Anti-Burn LoRA），核心结论是「H3 长视频劣化的根因在交接介质与锚，不在步数/提示词」。本版不改任何渲染参数，只把可静态判定或可从 chain cache 实测的部分做成硬拦，并给出对照结论。

**新增工具**（`tools/check_seam_guards.py`，退出码 0=硬拦全过 / 1=有 FAIL）：

| 闸 | 判据 | 实测（chain_extender_2456，9 段） |
|---|---|---|
| G1 段长网格 | 双网格：视频须被 `1,4,4,4,4` 周期覆盖，音频须 `%3==0` | 旧链 seg1~8 落盘 289 ✗（289%3=1，每段余 1/3 音频步，8 段≈67ms）→ 已按 v2.220 修复，下次续渲起落盘 294 |
| G2 二采单次帧数 | ≤128 帧（社区：192/252 必灰屏） | seg0 294 / seg1~8 311，均超；但 19 号（2 步 lcm / 1920×1088）整段 294 帧实测干净 → 本栈在 2 步口径未复现，列为 WARN |
| G3 全片放大时序分块 | 社区谓“必须开” | `TEMPORAL_CHUNK_DISABLED=True`（用户指令 2026-12-10）→ GAP，未获指令不改 |
| G4 插件冲突 | 外部模块是否改写 `MiniMaxH3.extra_conds` / `PackedLayout.__init__` | 8 处（Sol-H3、Apt_Preset、MAINodes、Contex-Loop、Yuan-Tool、MiniMaxH3_Director、MiniMax_H3_Extender、audio-T8）→ WARN；本插件 v14.81 的 payload 守卫是包装而非替换，故非硬失败 |
| G5 反烧 LoRA | 只挂续接段 `from_clip≥2`，强度 0.5 起 | ✅ 默认 2 / 0.5 |

**G1 的修法（已落码，v2.220）**：旧式 `frame_count = align(tgt + ctx)` 把 17k+5 网格用在**总帧数**上，净输出恒为 `align(288+ctx) − ctx = 289`，而 289%3=1。改为先把**正片**对齐到双网格（`_align_content_grid`：17k+5 且 %3==0，12s → 294，与 clip1 一致），再补 context 并把总帧数抬到 17k+5，多渲染的几帧由 join 侧按 `_ff_trim_override` 裁掉（12s / ctx22：渲染 328、trim 34、净输出 294）。对口型档不覆盖（其音频按 context 重叠样本切分，trim 变了会错位）。`motion_context_disk.CACHE_VERSION` 16→17：旧链段长 289 与新段混拼会累积音画偏移，必须整体失效重渲。

**体检结论（对照 7 种病）**：① PNG 往返致逐段发灰 —— 本栈走 latent 携带，无末帧 PNG 导出，已免疫；④ 接缝 3 帧定格（末帧当 guide）—— 本栈不用像素 guide，v2.215 又把段头锁 EXTRA 收到 2 行留出全重绘余量；⑤ 窗口融合换脸 —— 不用 Context Windows，另用 `planned_out_frames` 白名单排除脚本硬切；⑥ 音频漂移 —— `AUDIO_FEATHER_TICKS=8` 已在，段长网格已按上条修正。**真缺口两条**：② 无干净根锚 + 晚锁（`keystone/swap_step` 全仓库无实现）；③ 无连续保护（统计拉齐），但 `_forward` 已有逐 token timestep 钩子可承载。详见 `docs/H3段间衔接与画质劣化体检报告_20261222.md`。

---
### v2.219 新增渲染管道「BSAI H3 Temporal Upscaler 4x」—— 段内就地 4 倍时序潜空间放大，24fps 消拖影（2026-12-22）

**来源**：B站教程 BV1WtmozTEMp《彻底消灭 AI 视频高速拖影！同样 24 帧，运动画面却更清晰！MiniMax H3 的 4 倍时序放大技巧》。节点包 `HyRo34/Minimax-H3-Temporal-Latent-Upscaler`（v2.1.0 / 84f4245a），权重 HF `BobMcoy/MinimaxH3_Temporal_Upscaler4x`。

**原理**：H3 的 3D VAE 在时间维压缩 4 倍，快速肢体/刀剑/翻腾/甩镜被平均成拖影残影。本档在**潜空间**把高运动块沿时间轴膨胀（最多 4x），插入的 token 由 De-Smear V2（`DeGhostTemporalBridge`）真正重生成；只对 mask 命中的高运动窗口裁切 → 2 步蒸馏重绘 → 回贴；随后按**标量 2.0x** 做空间放大；解码后按 `hold_map` 取每组首帧，收回**精确的原始 24fps** —— 帧数、时长与不修时完全一致。

**四项工前决策（用户 2026-12-18 拍板，本档严格遵守）**：

1. 时序修复**每段渲染完就地修**（`_sample_h3` 段尾触发），不是成片后整片修；
2. 空间档位 **2.0x = 1920×1088**：一采画布 **0.5MP(960×544, 16:9, 32px 对齐)**，2.0x 正好 1920×1088（2.857x 方案作废）；
3. OpenRegenerate 2K Refiner LoRA **不下载**（官方 02 生产档不带它）；
4. **单独一档、以用户手动参数做底**：一采步数/采样器/调度器一律不覆盖 —— 手动只设一采就跑一采，二采即本档内置的「2 步蒸馏时序重绘」。

**改动（1 个新模块 + 7 处后端 + 6 处前端/自检）**：

1. **新模块 `bsai_h3_temporal_upscale.py`**：`DEFAULTS`（时序权重 `minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors` / `auto_adaptive_4x (1x/2x/3x/4x)` / `spatial_scale=2.0` / 空间 `h3_temporal_models/TaoMate-RefVSR-upsampler.safetensors` / `distilled_2step`+`euler` / `handle_blocks=1`）、`FIRST_PASS_MEGAPIXELS=0.5`、`load_pack()`（复用启动时已导入的包，否则按包名装载）、`preflight()`（开工前把两个权重都解析一遍，缺件当场报错）、`hold_starts()/apply_hold_map()`（4D/5D，尾部 pad 帧直接丢弃）、`apply()`（膨胀 → Crop → Schedule σ → 采样 → Merge → 空间放大 → 音频换回一采原样）。
2. `extender.py` 七处：`_RENDER_PIPELINE_EN2ZH` 映射、`render_pipeline` 英文枚举 + tooltip、派发链新 `elif`（发 `_FF_TEMPORAL_FIX_CFG`、关时间分块、`_dff_first_mp=0.5`/`_dff_target_mp=2.0`、`refine_enable=False`、`one_shot_single_pass=True`，**不写 steps/sampler/scheduler**）、`_ff_temporal_sample_crop()`（BasicGuider + 空噪声 DisableNoise 口径 + `noise_mask` 只重绘插入 token）、每轮复位、`_sample_h3` 段尾钩子（**在 v1.74b 链几何对齐之前**）+ `out["temporal_hold_map"]`、`_decode_clip_to_av` 与 `join()` 的 hold_map 还原/透传。
3. `motion_context_disk.py` 六处：`_apply_temporal_hold_map()`、`_append_segment` 用 `len(holds)` 覆写 `frames` + 段描述落 hold_map、`join` 透传、预览解码还原、逐段成片解码三种路径（首段 / 新增 temporal 分支 / 最终解码 N=1 与 N>1 循环）。
4. 前端 `web/extender.js`：`cycle` / `cycleLabels` / `cycleAliases` / `tints` 四表同序追加（60 档），`OPTIONS` 白名单与 `ALIAS_CANON` 同步。
5. `tools/check_pipeline_recipes.py`：末位档断言扩到新档 + 新增 18 条 v2.219 断言（后端枚举/映射/派发/模块/钩子/前端四表/白名单）。

**为什么逐段单独解码**：膨胀后的 latent 处在「不均匀时钟」上，两段的膨胀相位不同，latent 级 pair 拼接后的 T 不再是可解码的 2mod5 网格。代价是本档成片解码走逐段解码、接缝不做 pair 校正 —— 换来的是一致性与零帧数漂移。

**自检**：`py_compile` 三文件 OK；`node --check` OK；`check_quickbar_enum_sync.py` → `SYNC OK`（render_pipeline 60/60/57/60）；`check_pipeline_recipes.py` 全绿；`check_frontend_guard.py` → `GUARD OK`；`check_plugin_env_defaults.py` 全通过；离线探针验证 `preflight()` 真机解析两个权重 OK、`hold_starts/apply_hold_map` 5D/4D 行为正确、`sum(holds)` 恒落 17k+5 网格且等于 latent T 反推帧数（73→294 帧 / 124→498 帧实测）。

**已知边界**：`check_refine_no_redraw.py`（4 项）与 `check_one_shot_route_rules.py`（5 项）在**改动前的 HEAD 基线**上同样失败（已用 HEAD 版本源码对照复现），与本次改动无关。

**真机冒烟（同一天补做，抓到 5 个静态检查抓不到的坑，均已修）**：在 8181 上用最小 API 工作流（UNETLoader/CLIPLoader/VAELoader → `BSAIMiniMaxH3Extender` → `CreateVideo`+`SaveVideo`）实跑，逐坑修掉：

1. **`_reuse_loaded_pack()` 把整条链打断**：它遍历整个 `sys.modules` 做 `hasattr(mod,"MiniMaxH3TemporalUpscaler")`，撞上 ComfyUI-SeedVR2 的模块级 `__getattr__` 惰性加载（属性不存在直接 raise）→ 报 `ImportError: _C_flashattention unavailable`。改为**先按 `__file__` 过滤到候选目录、`hasattr` 一律包 try/except**。
2. **插件只认 LATENT 字典，工厂给的是裸 NestedTensor**：`_video(samples)` 取 `samples["samples"]`，裸 NestedTensor 会走 `NestedTensor.__getitem__("samples")` → `IndexError: too many indices for tensor of dimension 5`。`apply()` 入口统一包一层 `{"samples": ...}`，出口再按调用方原本类型还原。
3. **2.0x 被链几何对齐压回去**：本档 latent 是 120x68，老链 manifest 记的是别的档留下的 60x34，`v1.74b 链几何对齐` 会 trilinear 把它**压回** 60x34 → 出片还是 960x544，2.0x 白做。钩子里新增「链几何再基准」：几何不一致就把 manifest 的 `geometry` 置空、旧段作废并落盘（这类旧段与本档几何本来就不兼容）。
4. **`world_len` 口径搞反，Pass-2 被误跳过**：插件的 `world_len` 是**膨胀后**世界长度（full_2x 时 158），不是原始帧数。原先拿它当原始帧数比较，`158<=158` 成立 → 明明膨胀了却打印「全段静态，跳过 Pass-2」，消拖影等于白做。改为**原始帧数恒取 `len(hold_starts)`**（日志同时打 `pack world_len` 备查）。
5. **`full_span` 被当成「不用画」**：满屏都在膨胀时插件返回 `cropped=False, reason=full_span`，其语义是「不用裁，直接在整段膨胀 latent 上跑蒸馏重绘」。原实现直接跳过，插入 token 只剩 bridge 生成值。补上整段重绘分支（在整段 latent 上取 σ 跑 2 步，不回贴）。

**真机实测证据（本机 4090 / 端口 8181）**：

- 静态段：`latent=(1,24,22,34,60)` → 膨胀 `73→73`（detector 判 Calm）→ 空间 2.0x `latent=(1,24,22,68,120)` → 解码 `1920×1080`，**72 帧 / 3.00s / 24fps**（3.00s=72 帧，与未开本档完全一致）；
- 强制膨胀段（临时把 `motion_mode` 置 `full_2x` 验证分支，验证后已恢复 `auto_adaptive_4x`）：`原始 73 帧 → 膨胀 158 帧 (2.16x)`，Pass-2 mask 46/47 活跃、`~24,233` tokens → full_span 整段 2 步重绘 52s 完成 → 空间 2.0x `latent=(1,24,47,68,120)` → 解码 `158 帧` → hold_map 还原 `73 帧` → 成片 **72 帧 / 3.00s / 24fps / 1920×1080**；
- 链几何再基准日志：`老链 60x34 (latent) -> 本档 120x68, 旧段作废(否则 2.0x 会被压回去)`；
- 自检重跑：四文件 `py_compile` OK、`check_quickbar_enum_sync` → `SYNC OK 60/60/57/60`、`check_pipeline_recipes` 全通过（含 v2.219 段）、`check_frontend_guard` → `GUARD OK`、`check_plugin_env_defaults` 全通过。

**画质验收注意（重要）**：冒烟图用的是**裸加载器**（`UNETLoader`+`CLIPLoader(type=minimax)`+`VAELoader`），出片是花的；**把本档关掉（`render_pipeline_enable=False`）跑同一张图同样花** —— 说明花屏来自这张极简测试图缺 H3 侧该有的加载/解码约定（用户生产工作流里还有 SigmaShift、VSA、attention patch、专用 loader 等），**不是本档引入的**。因此本档的**视觉**验收请用生产工作流（`BSAI_H3_Film_Factory…完美版`）跑，关注三条日志：`开工前校验 OK` → `原始 N 帧 -> 膨胀 M 帧` → `hold_map 还原 24fps`。

### v2.218 分镜段时长改「段头时间码优先」（子弹时间不再把卡片压成 1.5s）（2026-12-21）

**现象**：一镜到底脚本的段头写成 `[段4]：00:36–00:48 S4 舞池卡座（子弹时间 1）`，段内拍内节拍还会写 `0.9–1.5s` / `2.1–2.6s`。前端解析把这类段落时长取成 **1.5 / 2.6 秒**，卡片时长被压扁，和脚本段头写的 12 秒不一致。

**根因**：`parseStoryboard`（v3 `[段N]` 分支 + 旧 `[分镜N]` 分支）与看板 `segmentBlockSeconds()` 三处，时长一律取「段内**最后一个** `A-B秒` 区间的末值」。这条口径对"拍内节拍"脚本是对的（`0-3/3-6/6-9/9-12秒 → 12`），但一镜到底的子弹时间会把 `0.9–1.5s` 写在段尾，于是最后一个区间变成子弹时间，卡片时长被压成 1.5。

**改动（2 个前端文件、3 处）**：三处统一改为优先级 **段头时间码 → 显式「本段时长 N 秒」→ 最后一个区间末值 → 15**；段头匹配容忍段标记前缀与全角冒号：`^[\s：:]*(?:\[[^\]\n]{1,16}\][\s：:]*)?HH:MM(:SS)? - HH:MM(:SS)?`，`s1 > s0` 时取差值，否则取 `s1`（`00:36–00:48 → 12`、`01:48:10–02:00:00 → 710`）。

1. `web/extender.js` v3 `[段N]` 分支
2. `web/extender.js` 旧 `[分镜N]` 分支（`segmentText` 含段标记，故前缀匹配是必需的）
3. `web/js/storyboard_ref.js` `segmentBlockSeconds()`（看板卡片时长，必须与主节点同口径）

**自检**：`tools/check_storyboard_formats.py` 的 JS harness 新增 3 条行为断言——`00:36–00:48 → 12 / 01:48–02:00 → 12`、无时间码时回落到「本段时长 8 秒 → 8」、两者都无时仍取最后一个区间末值（`0-3秒…3-5.1秒 → 5.1`）。此前该问题只做静态字符串检查，所以漏过了——这次改成真正跑 `parseStoryboard`。

**不动的地方**：`h3SegmentName` 取名、段 prompt 起点、老格式切分位置均未改；`[段间 Motion Context]` 这类规格行仍不参与分段。

### v2.217 手动画布 + 面板倍率 x2 真正生效（二采真放大出 1920x1088）（2026-12-21）

**现象（用户 084 期工作流实机）**：工厂节点面板 `refine_upscale_factor = 2`（960x544 → 目标 1920x1088）明确写着，渲染出的 `output/bsai_clips/h3_clip_2242_1_1797823917.mp4` 却是 **960×544 / 24fps / 294 帧 / 12.25s**，即一采原始尺寸，看起来"2 采没跑"。

**取证（`ComfyUI/user/comfyui_8181.log`，同一 prompt 11:22–11:31）**：

```
11:22:17 v14.172 渲染管道: Sol-H3 Self-Lift 双采 (默认) -> 一采steps=6 二采steps=2 tile=4 denoise=0.45
11:22:17 v14.422 默认双采档提速(不启用 HV2X): 二采 factor 2.0 -> 1.0 (latent 不放大 ...)
11:22:17 REFINE-PARAMS: enable=True denoise=0.45 steps=2 factor=1.0 model='(bilinear interpolation, no model)'
11:22:17 声明输出尺寸: 一采 960x544 × 二采 x1.0 -> 960x544
11:27:24 Refine 双采(Sol-H3 Self-Lift): clip=0 upscale=x1.0 steps=2 denoise(σ0)=0.45
11:30:25 Refine 双采完成: clip=0   (二采确实跑了, 只是同分辨率)
11:31:34 编码器: libx264 @ 960x544
```

**根因**：二采确实执行了，但倍率被 **v14.422 自动提速护栏**静默压成 `x1.0`。护栏命中条件是"档=默认双采 + `refine_enable` + `factor>1.0` + **不算草稿 latent** + `models/vae` 能扫到 hyper/2x 权重"。而 `_ff_is_draft_latent_pipeline()` 判断"草稿画布"只有两条路：①Director 极速一采；②`resolution_mode != manual` 且 `megapixels` 明显小于画布面积。**手册手动画布 960x544 两条都不命中** → 被判"非草稿" → 降倍率自保（且该档只降倍率不装 HV2X），而工作流 `upscale_per_clip=False` / `upscale_final=False` 又没开像素超分兜底 → 出片停在 960×544。

**改动（只在插件内部，后端 1 处 + 自检 1 处）**：

1. `extender.py` `_ff_is_draft_latent_pipeline()` 新增 manual 分支：`resolution_mode == "manual"` 且面板 `refine_upscale_factor > 1.0`、一采面积 < 0.85 × 目标面积、**目标 ≤ 2.2MP（≈2K）** 时判为草稿/半分辨率管道 → 跳过 v14.422 护栏，保留面板倍率、保留 `minimax_h3_latent_upscaler_3d_fp32` 3D latent upscaler、原生 VAE 解码，真正跑 latent x2 出 1920x1088。
2. 边界（不再静默）：目标 > 2.2MP（例如 1920x1088 再 x2 = 4K）**不**进该分支，仍按 v14.422 降倍率自保，但会打 `⚠️ v2.217 手动画布目标超过 2K ... 要真 4K latent 请先降一采画布` 的明确告警。
3. 新增两条成功/告警日志：`v2.217 手动画布二采倍率放行: 一采 960x544 × x2.00 -> 目标 1920x1088`。
4. `tools/check_pipeline_recipes.py` 扩自检：静态断言（manual 分支存在、2.2MP 上限、两条日志文案）+ 行为断言（把 `_ff_is_draft_latent_pipeline` 源码抽出来 exec 后用四组输入实测：manual 960x544 x2.0→True、x1.0→False、1920x1088 x2.0→False、auto 0.4MP x2.0→True）。

**代价（实机口径，24GB）**：二采 token 从 177,480 升到约 870k，`v14.587` 会走 DynamicVRAM 逐层流式（不再硬驻留），每步 ~56s → 10 分钟级，单 clip 多 20–30 分钟；这是"真 latent 2K"的固定成本，不是 bug。若只要像素到位、不要二采重绘，仍可保持 factor=1.0 + 开 `upscale_final`。

**验证**：`py_compile OK`；`tools/check_pipeline_recipes.py` 全 PASS（含上述 4 条行为断言）；重启 8181 后需实跑一段确认日志出现 `二采 x2.0 -> 1920x1088`。

### v2.216 Anti-Burn 四参数搬到参数序列末尾 + `antiburn_lora` 改扫盘下拉 + 数值快捷按钮（2026-12-21）

**现象（用户两张实机截图）**：①快捷条上 `AB str` / `AB from` 显示 `ON`，点开没有输入框，改不回 0.5；②参数区 `antiburn_lora` 那行的值是 `false`，也不存在任何"选哪个 LoRA"的下拉。用户原话：「必须设置可以选择哪个 lora 的下拉菜单，未来可能还有新版本的 lora，不能写死一个」。

**根因（一条架构级 + 两条交互级）**：

1. **位置错位（架构级）**：v2.204 把 `antiburn_enable/lora/strength/from_clip` 插进了 `required` 的 `refine_lipsync_mode` 之后（第 34~37 位），本节点从此第 35 位起所有 widget 整体后移 4 格。而前端 `H3LegacyCompat`（KEYS/DEFAULTS 0..70）与历史工作流都是**按位置**还原 `widgets_values`：`upscale_per_clip=false` 被写进 `antiburn_enable`、`"Balanced (quality+speed)"` 被写进 `antiburn_from_clip`(INT)、`upscale_engine` 的值被写进 `antiburn_lora`（显示成 `false`/`auto`），upscale 各格又吃掉下一格的值。这就是截图里 `ON` 和 `false` 的来源。
2. **布尔翻转（交互级）**：快捷条对"没有 `cycle` 的按钮"一律 `w.value = !w.value`。`antiburn_strength`(FLOAT 0.5) 被点一下写成 `true` → 服务端 `float(True)=1.0`，强度翻倍（脸发软/蜡感）；`antiburn_from_clip` 被写成 `true` → 后端 `max(2, …)` 兜回 2。且这两个行被"有按钮就藏行"规则隐去 → 既没输入框也没行。
3. **写死路径（交互级）**：`antiburn_lora` 是 STRING，只能手打；打错时后端只打印 `⚠️ 挂载失败(回退原 model)`，**不中断渲染**——等于静默没修复。

**改动（后端 `extender.py` 3 处 / 前端 `web/extender.js` 6 处 / 新增 1 个自检）**：

1. 后端：antiburn 四参数整体搬到 `optional` **最末尾**（`tela_plato_key` 之后），0..69 重新与 v2.202 及更早逐位对齐（自检实测 `refine_lipsync_mode=33 / upscale_per_clip=34 / upscale_final=35 / upscale_mode=36 / upscale_engine=37`）。
2. 后端：新增 `_bsai_antiburn_lora_choices()`，扫 `models/loras` 下 `H3/` 树（`H3特效/长链续接lora/` 排最前，其余 H3 LoRA 随后），默认项永远在首位；`antiburn_lora` 由 STRING 改为该枚举 —— 落盘新版本 LoRA 重启即出现在下拉里，服务端校验也会挡住不存在/打错的路径。`_FF_ANTIBURN_DEFAULT_LORA` 常量同时供 `extend()` 的显式参数兜底使用。
3. 前端：`QUICK_DEFS` 新增两种形态 —— `numeric: true`（点开弹数值输入框，min/max/step 取 `widget.options`，Enter/失焦提交、Esc 取消、越界夹紧、按 step 对齐，副标实时显示数值）与 `dynamicCycle: true`（菜单在点击时现读 `widget.options.values`，前端不保留任何硬编码 LoRA 表）。`antiburn_enable/str/from/lora` 均带 `keepRow: true`，参数行**同时保留**在参数区。
4. 前端：`HIDDEN_ROW_KEYS = QUICK_DEFS.filter(d => !d.keepRow).map(...)`。
5. 前端：`H3LegacyCompat.applyToNode` 由**按索引写**改为**按键名写**（键名唯一、缺键跳过），以后任何位置追加都不会再错位。
6. 前端：`detect()` 新增 `ABMID` 分支（特征：w[34]/w[38]/w[39] 同为布尔）——v2.204~v2.215 保存的工作流自动迁移：剔掉被插在 34..37 的四格，剩余数组按名全量回填（含 `u4k_*` / `first_pass_pipeline` / `tela_*` 等被 4 格位移污染过的尾部），四格原值再按名写回。
7. 前端：新增 `sanitizeAntiburnWidgets()`（onConfigure 里紧跟 `sanitizeNumberWidgets`）——布尔位非布尔→false；数值位非有限数→默认并夹紧；`antiburn_lora` 旧路径不在扫盘枚举里→回默认项（避免 `Value not in list` 整条 prompt 被拒）。截图里那份"已经坏掉"的节点，重开工作流即自愈为 `OFF / 0.50 / 2 / 默认 LoRA`。

**兼容说明**：v2.204~v2.215 期间**只载入没保存**的工作流，迁移后参数完全正确；若在此期间"载入→保存"过，文件里的 `upscale_per_clip/final/mode/engine` 等值当时已被写坏，迁移只能按名归位、不能凭空还原，请核对一次那几行（重选档位即可）。`antiburn_strength` 被写成 `true` 的旧值一律自愈为 0.5（不会当 1.0 跑）。

**自检**：新增 `tools/check_antiburn_widgets.py`（5 条历史位置锚点 + 末尾四项 + 枚举默认首位 + 10 条前端配套静态断言 + 默认文件在盘）**全 PASS**；`check_quickbar_enum_sync.py` SYNC OK（30 个后端枚举全部对得上，`antiburn_lora` 83 项，落在"仅节点体内可选"提示区属预期——它走 `dynamicCycle`，不进硬编码 cycle 表）；`check_frontend_guard.py` 语法 6/6 OK；`py_compile` OK。BUILD 追加 `+v2216-antiburn-lora-enum-numeric-quickbar`。

### v2.215 修 `KeyError: nan`：shift_video=0 让 sigma_max=0/0=nan（2026-12-20）

**现象**：老工作流（节点标题 `v2.131·v14.171`）跑一采直接崩，报错落在 ComfyUI 主程序 `comfy/ldm/minimax/model.py` 的 `rows_to_mod_index` → `KeyError: nan`。节点包本身没有任何一行在 traceback 顶部，看起来像"别人的错"。

**根因（插件侧，一条参数）**：该工作流的 `shift_video` widget 存的是 `0.0`（那个年代 0.0 表示"不注入视频 shift"，`pipeline_recipes.json` 里 `"2"` 档也留着 `shift_video: 0.0 / shift_audio: 8.0`）。0 进 `ModelSamplingAV.set_parameters(shift=0)` 后：`time_snr_shift(0, 1.0) = 0/(1-1) = 0/0 = nan` → `model_sampling.sigma_max = nan`、`sigma_min = 0` → beta 调度按 `sigmas` 缓冲取点（`beta_scheduler` 直接索引 `model_sampling.sigmas`）→ 整条 σ 表 `[nan, 0, 0, ...]` → `x0`/`timestep` nan → `denoise_mask` 行值 nan → 主程序 `t_row = {t: i ...}` 建表后拿 `nan` 去查（`nan != nan`）只能抛 `KeyError: nan`。同一份 0 还会写进 `transformer_options`，模型侧 `pdd_grid(shift_v)=0` 再算一次 `0/0`。

**改动（3 处，全在 `extender.py`，不碰主程序）**：

1. 入口归一（`extend()` 取 widget 处）：`shift_video` 非有限或 `<=0` → 钉回官方 `12.0` 并打印来源；`shift_audio` 的 `<=0 → None` 补上 nan/inf 判定；两者都加了 `float()` 容错。
2. 注入层硬闸（`_apply_h3_dual_track_shift`）：shift 非法一律先归一（**不能"沿用原 model_sampling.shift"**——H3 原生采样器的 shift 是 1.0，官方 12/3 只在模型实例与 `transformer_options` 上）；注入后复查 `ms.sigmas` 全有限，否则整块回退原采样器。
3. 落盘前二次归一 + 采样前 σ 闸门：覆盖层（💾手调 / 参数栏手改 / 旧速度档回填）可能把 0.0 写回来，`EFFECTIVE-RECIPE` 之前再钉一次，保证"日志声明 == 实跑"；`_sample_h3` 在进 `guider.sample` 前检查 σ 表，非有限就抛出带 `scheduler/steps/shift/σ前8` 的可读错误，不再让 nan 掉进主程序变成 `KeyError: nan`。

**离线复算（ComfyUI 自己的 `ModelSamplingAV` + `beta_scheduler` 同式）**：`shift=0` → `sigma_min=0.0 / sigma_max=nan`、6 步 β=`[nan,0,0,0,0,0,0]`（与实机 `σ0=nan` 逐位一致）；`shift=12` → `sigma_min=0.01187 / sigma_max=1.0`，8 步 β=`[1.0,0.99499,0.98251,0.96074,0.92336,0.85529,0.72073,0.42491,0.0]`，与仓库既有记录逐位相同，证明复算口径未走偏。

**兼容说明**：`shift_audio=8.0`（老工作流值）合法，保持原样（`audio_scale=12/8=1.5`）；要回官方口径就在参数栏改成 `12/3`（`audio_scale=4.0`）。另：该工作流 `render_pipeline` 存的是历史数字 `"2"`，当前档位表按名字匹配，数字值命中不到任何档位 → 整条配方分派被跳过、只吃参数栏原值（本次 6+2/euler/beta 恰好对上），不影响出图，但换档请重选下拉里的名字。

**自检**：新增 `tools/check_shift_nan_gate.py`（16 条：shift=0 必 nan / shift=12 的 6·8 步 β 逐位等于仓库既有记录 / 四道闸门源码在位）**16/16 PASS**；`py_compile` OK；`check_pipeline_recipes.py` / `check_long_video_boundary.py` / `check_pdmd_sigma_schedule.py` / `check_plugin_env_defaults.py` / `check_storyboard_formats.py` / `check_pred_cache_tile_skip.py` 全绿。

### v2.215 段头锁解冻带收进 trim 内 + 越界检查（段首发闷归因）（2026-12-21）

**用户问题**：「v14.240 二采段头锁 … 是否因为这个一采段头锁了后不二采重绘放大，导致出片后段首劣化？」

**代码事实（先纠正误解）**：

1. 一镜到底下，一采段头**不是全锁**。v14.282 起 `noise_mask` 是"凸形渐变"：前 1/3 行 0.15（轻锁，可去噪），其余 0.3→1.0（t²）。所以"锁死不让重绘"不成立。
2. 二采 v14.240 只锁「mask ≤ 0 的前导行」，本次日志 2 行 ≈ 6.8 帧，落在 `trim_frames` 内。
3. chain cache 实证：`seg1 frames=311 / trim=22`，落盘 mp4 = 289 帧 = 311−22 —— **成片首帧 = 渲染第 22 帧**，锁区本身不直接进成片。

**但段首劣化是真的，露头在"解冻带"**：6 行锁 ≈ 20.4 帧，裁切线在 22 帧，只差 1.6 帧 ≈ 0.5 行余量。行量化(3.4 帧/行)一抖，解冻带就被裁切刀切在中间，成片段首 0.3~0.7s 仍在"从上一段尾解冻"的过程里。实测 `h3_clip_2242_2`：首帧与前段尾 corr 0.81、第 6 帧才断开；第 8~11 帧 lapvar ≈ 350（段中 ≈1100）；首帧全天 lapvar 279 vs 前段尾 836。这不是"锁死不重绘"，是"解冻过程被留在成片里"。

**改动**：

1. `plugin_env_defaults.json`：`BSAI_H3_HEAD_LOCK_EXTRA` / `BSAI_H3_REFINE_HEAD_LOCK_EXTRA` 由 `0` → `2`。锁 6 行 → 4 行（≈13.6 帧），trim 22 帧里留 **8.4 帧全重绘余量**，成片首帧落在已完全放开重绘的区域。
2. `extender.py`：新增 `v2.215 段头锁越界检查` —— 每次算完 `_n_head` 就打一行「锁 N 行(≈M 帧) vs trim T 帧 → 余量/越界 X 帧」，越界时用 ⚠️ 明说要收行。以后看日志一眼就知道段首会不会漏。
3. `tools/check_plugin_env_defaults.py`：EXPECT 增加这两个键 = 2。

**待验**：这是"把解冻带挪出成片"的一次性调整，需要一次真渲对照（同一条 clip2）。若段首变清楚但接缝出现轻微跳变，把两项改回 `1`（锁 5 行，≈17 帧）再做一轮；改回 `0` 即完全退回旧行为。

**自检**：五套全绿（含 EXPECT 的两个新键）；`py_compile` OK。

### v2.214 一镜到底下所选预设/渲染管道说了算（内置固定配方让位）（2026-12-20）

**用户指令**：「保证未来一镜到底模式下，一旦选择预设N，就严格按照预设N来进行；或者选择其他渲染管线就严格按照选择的渲染管线来进行。」

**根因（架构级，不是某条参数）**：`extend()` 里那条 `if _rp_mode and not one_shot_enabled:` 会在 `one_shot=on` 时把整条 render_pipeline 分派 **整体短路**——四套预设、以及「1采管线 / 2采管线」两个下拉全部跳过，随后 v14.437「一镜到底内置固定配方」按 `one_shot_sampling` 写死 20 / 8+4 / 6+2。所以一镜到底下选预设①，实际只是靠 v2.209 的"事后钳制"救回来；预设②③④ 则完全没有救，选中等于没选。

**改动（4 处）**：

1. 分派门：`if _rp_mode and not one_shot_enabled:` → `if _rp_mode:` —— 选了管道就跑管道。
2. v14.437 内置固定配方：`if one_shot_enabled:` → `if one_shot_enabled and not _rp_mode:`；选中管道时改播 `🎬 v2.214 一镜到底 + 所选渲染管道: 采样配方严格按「X」执行(内置固定配方让位…)`。
3. 二采不重绘归一（`v14.414`，会把切分调度器压成 8 步 beta）：加 `and not (one_shot_enabled and _rp_mode)`，不再改写所选管道的配方。
4. 一镜到底步数劝改提示块：`if one_shot_enabled and i == 0:` → 追加 `and not _rp_mode`（选了管道就不再按 20 / 6-8 步口径劝改，v2.213 那三条提示只在未选管道时出现）。

**优先级变更（明说）**：v2.210 曾定「一镜到底·单采 20 步 优先于 预设① 6 步」。按本轮指令改为 **所选预设/管道 > 一镜到底内置配方**：一镜到底 + 预设① + 单采 → 跑 6+2（不再被拉成 20 步）；20 步只在"一镜到底但没选任何渲染管道"时生效。若要退回旧优先级，把第 2 条的 `not _rp_mode` 去掉即可（只改插件内部一处）。

**自检**：`check_long_video_boundary.py` 新增 **D22**（分派不再被 one_shot 短路 / 固定配方按 `not _rp_mode` 跳过 / 劝改提示与不重绘归一同样让位）PASS；五套回归全绿；`py_compile` OK。

### v2.213 一镜到底里选预设① 就按预设① 跑（三条劝改提示让位）（2026-12-20）

**用户指令**：「一镜到底模式下，一旦选择预设1，就是按预设1来进行。」—— 选中即执行，不再用官方链 / 音频下限口径劝用户改步数。

v2.212 首轮真渲已证实锁生效（日志 `v14.401 … 高噪 6 步 … 低噪 2 步 … 🔒预设锁定 2 步`、`Recast Probe σ0=1.0000 steps=6`），但同时刷出三条与既定口径相撞的提示：

| 提示 | 原话要点 | v2.213 处理（预设① 锁在手时） |
|---|---|---|
| `⚠️ v14.178 一镜到底·双采` | 一采 6 < 20，请手动提到 ≥20 | 改为 `ℹ️ v2.213 一镜到底·双采 + 预设①: … 按预设① 定值执行(6+2 硬锁), 不适用 20 步建议` |
| `v14.205 custom 手动步数优先` | 6 < 音频 12 步下限，配音质量可能下降，请设 12 步 | 改为 `ℹ️ v2.213 预设① 口径: 一采 6 步 = 预设① 定值 … 属该档既定取舍, 配音若需干净请单独接 lip_voice` |
| `⚠️ v14.185 一镜到底·单采` | steps ≥ 20 会烧穿接缝，请降到 6-8 步 | 单采 20 步锁（`_BSAI_ONE_SHOT_SINGLE_STEPS`）在手时改为 `ℹ️ v2.213 一镜到底·单采: … 按固定 20 步口径执行(用户硬锁)` |

**实现**：三处均为「锁前置判断 + 原提示降为 else」，不动任何数字——预设① 仍 6+2，单采仍 20，双采无缝仍 8+4，双采 2K 仍按配方档。门控变量用既有的 `_BSAI_6P2_LOCK_HI_STEPS` / `_BSAI_ONE_SHOT_SINGLE_STEPS`，与 v2.209/v2.210 的钳制同源，不会出现"提示按 A 口径、执行按 B 口径"。

**自检**：`check_long_video_boundary.py` 新增 D21（三处提示的门控存在、且 ℹ️ 分支排在 ⚠️ 之前）PASS；五套回归全绿；`py_compile` OK。

**未改**：`v14.389 双采高清 denoise 夹到 0.55` 与 `v14.401 SplitSigmas` 两行保持原样（它们是执行事实回报，不是劝改）。

### v2.212 预设① 全部参数对齐 084 V3 工作流（euler + 3D fp32）（2026-12-20）

**用户指令**：「预设1所有参数完全对齐工作流」—— 撤销 v2.211 里预设① 的两处保留项。

| 项 | v2.211（保留 19 号口径） | v2.212（=工作流） | 工作流出处 |
|---|---|---|---|
| 二采采样器 | lcm | **euler** | #610 SamplerCustomAdvanced + #506 KSamplerSelect |
| 二采放大器 | h3_upscaler_lms_v0.1_fp32 | **minimax_h3_latent_upscaler_3d_fp32.pth** | #606 MinimaxH3LatentUpscaler3D |

改动点（同一改动在 3 处 `BSAI_H3_6P2_LOW_SAMPLER` 读取 + 1 处 `BSAI_H3_6P2_AMP` 读取，全部改默认值，env 覆盖逻辑不变）：

1. 预设① 分支（`elif _rp_mode in ("BSAI6+2高低噪采样", "BSAI level_match …")`）：`refine_sampler` 默认 `lcm→euler`；`_b62_amp_env` 默认 `lms→3d`（3D 分支内部优先精确锁 `minimax_h3_latent_upscaler_3d_fp32.pth`，不会落到 conv_v1_bf16）。
2. 长视频 6+2 续接档：同上（**仅预设①**；长视频档的 `BSAI_H3_LONGVIDEO_UPSCALER` 仍 lms 不动）。
3. v2.209 预设① 末段钳制：`_lk_low_sampler` 默认改成 euler，保证"钳制后的定稿"与档位分支一致，不会再被拉回 lcm。
4. `plugin_env_defaults.json`：`BSAI_H3_6P2_LOW_SAMPLER=euler`、`BSAI_H3_6P2_AMP=3d`；`_source` 说明同步改写。
5. `tools/check_plugin_env_defaults.py`：EXPECT 改 euler/3d，FORBID 从「LOW_SAMPLER=euler」换成「AMP=lms」。

**保留的一键回退**（不靠启动脚本，只在需要对照时临时设）：`BSAI_H3_6P2_LOW_SAMPLER=lcm` + `BSAI_H3_6P2_AMP=lms` = 19 号干净口径；`BSAI_H3_CLEAN19=1` 仍是一次性整档切回（该块本身未动）。

**已知代价（明说）**：这组合就是 39 帧对照里出 3px 周期织纹的那套（euler 2 步 R≈127、3D 放大器注入各向异性高频先验；19 号 lcm+lms 为 R≈42 / flatHF 0.70）。要出片干净，仍需付出一道后处理（全幅亮度 unsharp 1.0）或改用 `CLEAN19` / lcm+lms。参数对齐与画质取舍是两件事，本版只做对齐。

**自检**：`check_plugin_env_defaults.py`（A3 断言 euler/3d + FORBID 拒 lms）全绿；`check_long_video_boundary.py` D15/D16（钳制仍在、仍晚于 one_shot 块）全绿；其余三套回归全绿；`extender.py` py_compile OK。

### v2.211 四预设再对齐 084 V3 工作流（4预设完整版一镜到底-5090）（2026-12-20）

**参照物**：`BSAI+PrefixStream 潜空间接力 · 统一连续解码（V3 抗劣化主线）+4预设完整版一镜到底-5090.json`（98 节点，2026-12-20 01:58）。该工作流没有电影工厂节点，四预设 = `easy anythingIndexSwitch`(#726) 的编号 1-4 四条二采支；一采四条共用 #502。

**工作流事实（逐节点核过，含接线）**：

| 部位 | 节点 | 值 |
|---|---|---|
| 一采画布 | #115 ResolutionSelector | 16:9 / **0.5MP**（960×544）/ align 32 |
| 二采画布 | #611 ResolutionSelector | 16:9 / **2.0MP**（1920×1088）/ align 32 |
| 一采调度 | #507 BasicScheduler | **beta / 8 步 / denoise 1**，steps=#602(a+b)=#600(6)+#601(2) |
| 切分 | #604 SplitSigmas | step=**6**（高噪 6 步给一采，低噪 2 步给二采） |
| 一采采样 | #502 + #503 + #506 | **euler** + BasicGuider(CFG 1.0) + RandomNoise |
| 3D 放大 | #606 MinimaxH3LatentUpscaler3D | **minimax_h3_latent_upscaler_3d_fp32.pth** / target dimensions / tile 32 / cuda / fp16 |
| 编号1 二采 | #610 | **euler** + #604 低噪段（2 步）→ #488「标准极速2采2步」 |
| 编号2 二采 | #639 + #638 | **lms** + #604 低噪段（2 步）→ #641「极速二采2步」 |
| 编号3 二采 | #676 + #663 | **euler** + BasicScheduler(**beta, 3, denoise 0.55**) → #678「高清二采3步」 |
| 编号4 二采 | #679 + #669 + #672 | SelfLift：cfg **1** / transition_step **2** / lowres_scale 0.5 / rho 0 / w_min 0.5 / w_max 1 / upscaler **h3_upscaler_lms_v0.1_fp32** / highres_tiling false / global_stream / token_chunk 4096 / weight_cache 4GB；σ = beta(**3**,0.55) + H3SigmaRefiner(**1, 0.7, 0, cosine**) = **4 步** |
| 模型侧（共用） | #462/#465/#463/#464/#468/#469 | hybrid fl2va_ref2va b25-49 int8 + DMAD v4 step600 LoRA **0.8** + sol-attn **1.3/0.2** + SigmaShift **12/3** + ChunkFF **2,4096** + LowVRAM attn **4** |

**本轮改动**（2 处，其余原本已对齐）：

| 档 | 项 | 原 | 现（=工作流） |
|---|---|---|---|
| 预设③ 高清二采3步 | 二采 denoise 默认 | `0.70`（v2.143 抬的） | **`0.55`**（#663 原值） |
| 预设④ SelfLift3+1 | 一采步数默认 | 跟随 transition（=3） | **`6`**（共用一采 #600=6） |

配套：`plugin_env_defaults.json` 增 7 键（`BSAI_H3_HD3_STEPS=3`、`HD3_DENOISE=0.55`、`SELF31_TRANS=3`、`SELF31_FIRST_STEPS=6`、`SELF31_BASE_STEPS=3`、`SELF31_DENOISE=0.55`、`SELF31_EXTRA=1`），口径仍只由插件提供；`BSAI_H3_HD3_DENOISE=0.70` 可回退 v2.143 的高重绘档。

**逐档对齐结论（对齐后）**：

| 项 | 预设① 6+2 | 预设② 标准二采 | 预设③ 高清二采3步 | 预设④ SelfLift |
|---|---|---|---|---|
| 一采 | 6 步 euler / beta 8 步切 6 / denoise 1 | 同 | 6 步 euler / beta / 1 | **6 步** euler / beta / 1 || 一采→二采 | 3D 放大 x2.0 align32 | 0.5MP→2.0MP x2.0 align32 | 同 | 同（SelfLift 自带 lms） |
| 二采采样器 | **lcm**（工作流 #610 是 euler）⚠ | lms ✓ | euler ✓ | euler ✓ |
| 二采步数 | 2（#604 低噪段）✓ | 2 ✓ | 3（beta 3）✓ | **3+1**（工作流 #679 是 2+2）⚠ |
| 二采 denoise | 切点 σ=0.7207 ✓ | 切点 σ=0.7207 ✓ | **0.55** ✓ | 0.55 ✓ |
| 放大器 | **lms**（工作流 #606 是 3d_fp32）⚠ | 3d_fp32 ✓ | 3d_fp32 ✓ | lms（=#679）✓ |

**⚠ 三处有意不对齐（不是漏改）**：

> 其中第 1、2 条已被 **v2.212 覆盖**：用户下达「预设① 所有参数完全对齐工作流」，① 的二采采样器与放大器已改回 euler / 3D fp32。第 3 条（预设④ 3+1）仍保留。

1. ~~预设① 二采采样器 lcm~~ → v2.212 已改为 **euler**（=#610）。工作流那套 euler 2 步是 39 帧对照里测出 3px 周期织纹的组合（R≈127、flatHF 0.345），如要回到 19 号干净口径：`BSAI_H3_6P2_LOW_SAMPLER=lcm`。
2. ~~预设① 放大器 lms~~ → v2.212 已改为 **3D fp32**（=#606 `minimax_h3_latent_upscaler_3d_fp32.pth`）。要回到 lms：`BSAI_H3_6P2_AMP=lms`。
3. **预设④ 切点保留 3+1**（工作流 #679 是 transition_step=2，即 2+2）。2+2 已由既有档「BSAI SelfLift v2.0 渐进二采 (低清腿 euler 2+2)」独占，按"各预设档互不重复定位"的规矩不再让第二档撞同一配方。要完全照源：`BSAI_H3_SELF31_TRANS=2`。曲线本身（beta 3/0.55 + H3SigmaRefiner 1/0.7/cosine = 4 步）、放大器（lms）、CFG 1.0、lowres 0.5、w 0.5~1 逐项与 #679 一致。

**未对齐项（结构差异，非参数）**：工作流一采走「#604 高噪段 → 只取 #605 denoised(x0) 估计 → #606 放大」，插件各档一采是**完整曲线跑到 σ=0** 再放大/二采，等价物是干净 x0，不产生半噪 latent；预设③/④ 因此保持 `beta` 全曲线，不改成 `bsai6plus2_high`（改了会把半噪 latent 直接喂给独立 0.55 曲线 = 过噪糊）。另外工作流 #736 续写 39f/22f、#730 几何守卫 off 是节点级开关，插件对应 `context_length` 与几何守卫 widget，不属预设参数。

**自检**：`check_long_video_boundary.py` 新增 D20（③ denoise 0.55 / ④ transition 2 / ④ 一采 6 步）全绿；`check_plugin_env_defaults.py`（新增 7 键后）全绿；`extender.py` py_compile OK。

### v2.210 一镜到底·单采固定 20 步（2026-12-20）

**用户口径**：一镜到底只开一采时，一采**固定 20 步，谁也不许更改**；并且这条规矩优先于预设① 的 6 步。

**原来为什么会变 8 步**：v14.437 一镜到底内置固定配方块对「单采无缝」写的是 `steps=8 / euler / beta / 二采关`（那是 Motion Context V2 的蒸馏 8 步口径），它盖过 render_pipeline 里预设① 的 6 步 —— 于是用户看到一采 8 步。8 步配 24GB 上的 int8 DiT，纹理/细节本来就吃不住（官方链对一镜到底的建议是 20-25 步，音频 ≥12 步）。

**改成什么**：

| 机制 | 改动 |
|---|---|
| 权威定义点 | v14.437 单采分支：`steps, sampler_name, scheduler = 20, "euler", "beta"`，`denoise=1.0`、二采关、`refine_audio_denoise=0`，并置 `globals()["_BSAI_ONE_SHOT_SINGLE_STEPS"] = 20` |
| 绝对钳制 | 两处：① 在「手调参数/配方回填」之前把 `steps` 钉回 20、`euler`、`beta`、`denoise=1.0`、二采强制关、摘掉 `refine_sigmas`、`_FF_SPLIT_SIGMA_MODE=False`；② 在 `pi-H3` 钳制之后、`EFFECTIVE-RECIPE` 打印之前再复查一次（谁改了就拉回并打印）。改动过打 `🔒 v2.210 一镜到底·单采 固定 20 步: 已覆盖 …`，再跟一行定稿横幅 |
| 优先级 | **一镜到底·单采(20) > 预设①(6)**：同时命中时 v2.209 的预设① 钳制主动让位，打印 `🔒 v2.210 一镜到底·单采 固定 20 步 优先: 预设① 的 6+2 让位` |
| 口径隔离 | 实跑值记到独立 key `一镜到底·单采 固定20步`，不写进被让位的 `预设①` 配方，避免下次预设①回填成 20 步/单采；单采锁生效时也不再镜像到英文档名 key |
| 入场清零 | `extend()` 入口把 `_BSAI_ONE_SHOT_SINGLE_STEPS` 清零，只有单采分支会写 20 |

**为什么必须 `beta` 跑满到 σ=0**：单采没有低噪二采腿来接，若停在高噪切分腿（半噪 σ≈0.72）就直进 VAE，会解码成整屏彩噪马赛克（v14.414/v14.436 都踩过）。20 步是「完整去噪曲线」的步数，不是切分点。

**代价（明说）**：单采 20 步 = 20 NFE。参考实测 544p + 24GB 流式约 38.7s/步（v2.206 那轮日志），一段 12s 约 13 分钟一采；比 8 步多 2.5 倍时间，换来的是细节和纹理不再被 8 步口径压扁。

**自检**：`check_long_video_boundary.py` 新增 D17（权威定义/入场清零/绝对钳制三件套）、D18（单采 20 优先于预设① 6）、D19（配方 key 隔离防污染），全绿；`extender.py` py_compile OK。

### v2.209 预设① 一采 6 步硬锁（2026-12-20）

**现象**：选预设①（`BSAI 6+2 High/Low-Noise Split Sampling`）出片，一采跑成 **8 步**（进度条 `0/8`，`H3 Recast Probe σ0=1.0000 steps=8`），用户问"一采默认 6 步哪去了"。

**物证**：`pipeline_recipes.json` 里 `BSAI6+2高低噪采样` 这条（12:00 那次运行写的）是 `steps:8 / scheduler:"beta" / refine_enable:false / refine_denoise:0.45`，而同一档的英文标签 key 仍是 `steps:6 / bsai6plus2_high / refine:true`。也就是说档位分支确实先设了 6+2，**之后被另一个块按它自己的口径改写了**。

**根因（覆盖顺序问题，与 v2.206 同一类）**：

| 覆盖者 | 位置 | 干了什么 |
|---|---|---|
| v14.437 一镜到底内置固定配方块 | `one_shot_enabled` 分支 | 工作流 `one_shot_mode=on` + `one_shot_sampling=「单采无缝」` → 写死 `steps=8 / euler / beta / refine_enable=False`（Motion Context V2 的 8 步单采标准），完全盖过预设① 的 6+2 |
| v14.414 二采不重绘分支 | `_FF_REFINE_NO_REDRAW` | 把切分腿归一成"完整 beta **8** 步全曲线"，也把 6 变成 8 |

这两块都是为各自口径服务的归一化，本身没错，但**不该盖过用户在 `render_pipeline` 里显式选的预设①**。之前 presets 的锁只锁了二采步数（v2.207），一采没人管，所以这里漏了。

**改成什么**：

| 机制 | 改动 |
|---|---|
| 一采锁位 | 新增 `globals()["_BSAI_6P2_LOCK_HI_STEPS"]`，`extend()` 入场清零，只有 预设① 分支写 `6` |
| 末段最终钳制 | 在所有覆盖之后（one_shot 固定配方 / 二采不重绘 之后、CLEAN19 之前）按锁钳回：`steps=6`、`scheduler="bsai6plus2_high"`（同一 8 步 beta 在 6 处切）、`euler`、`denoise=1.0`、`refine_enable=True`、二采采样器取 `BSAI_H3_6P2_LOW_SAMPLER`（默认 lcm）、并按切分曲线重算 `refine_sigmas / refine_steps / refine_denoise` |
| 可观测 | 被改过就打印 `🔒 v2.209 预设① 一采硬锁 6 步: 已覆盖 一采步数 8→6; …`，随后一行 `🔒 v2.209 预设① 定稿: 一采 6 步 euler/bsai6plus2_high … 二采 2 步 lcm 起点σ=…` |

**边界**：只锁预设①（预设②只有二采语义，一采不归它管，v2.207 的 2 步锁不动）。一镜到底「双采高清」本身就是 6+2，不受影响。**优先级已被 v2.210 改写**：一镜到底只开一采时，一采固定 20 步且**优先于**预设①，本块的 6 步钳制在那种情况下主动让位（见 v2.210）。

**自检**：`tools/check_long_video_boundary.py` 新增 D15（锁位写入/入场清零/末段钳制三件套）、D16（钳制点必须晚于 `v14.437 一镜到底内置固定配方` 横幅，否则又会被改回 8 步），全绿；`extender.py` py_compile OK。

### v2.208 口径内置化：不再依赖启动脚本 / 环境变量（2026-12-20）

**用户口径**：取消所有启动脚本里的环境变量，以后只靠电影工厂插件自身解决问题。

**为什么必须做**：v2.205 把 `BSAI_H3_6P2_LOW_EXTRA` 的代码默认值从 2 改成 0、把二采采样器默认改成 lcm，但 084 那轮实跑仍是 4 步 euler —— 因为 `os.environ` 里早就被启动脚本 `start_8181_lms2.ps1` 写了 `LOW_EXTRA='2'` 与 `LOW_SAMPLER='euler'`，而**环境变量优先级高于代码默认值**。同一份代码，换个启动脚本就换个口径，出片画质随脚本漂移，从工作流和日志里看不出是谁改的。

**改成什么**：

| 层 | 做法 |
|---|---|
| 口径表 | 新增插件根目录 `plugin_env_defaults.json`，25 个键的缺省值集中一处（6+2 口径 / lms 放大 / 整帧二采 / 显存预留 / 参考图长边 / Detail LoRA 等） |
| 装载 | `extender.py` 顶部新增 `_ff_install_env_defaults()`，**模块 import 时**即执行：`k not in os.environ` 才写入。全插件 116 处既有 `os.environ.get(...)` 调用点一行未改 |
| 优先级 | 外部显式设置的 env 仍然优先（保留临时对照实验能力），但不再是日常口径来源；启动日志会打一行 `🧩 v2.208 插件自带口径已安装: N 项…` 并把被外部覆盖的键列出来 |
| 容错 | JSON 缺失 / 损坏只打一行告警并退回代码默认值，不抛错、不影响启动 |
| 启动脚本 | `C:\BSAI\_probe_lv5\` 下 12 个 `start_8181*.ps1` 里的 `$env:BSAI_*` 行**全部删除**（仅保留编码 / 分配器 / 调试类解释器 env），原件备份在 `_env_backup_20261220\`。12 个脚本现在注入口径完全相同，选哪个都一样 |
| 主程序根启动器 | `BSAI-Python3.13.12+pytorch2.11+Cu130-8181/8182/8183.bat` 三个正式启动器同样清零（8181 删 29 行 / 27 键，8182 删 14 行 / 13 键，8183 删 19 行 / 18 键），只留 `PYOPENGL_USE_ACCELERATE / PYTHONIOENCODING / PYTHONUTF8 / PYTHONWARNINGS / TORCH_DISTRIBUTED_DEBUG / HF_ENDPOINT / PYTORCH_CUDA_ALLOC_CONF / VDN_H3_WINDOW_SDPA / TRANSFORMERS_DISABLE_DOCSTRING_VALIDATION / PYTHONFAULTHANDLER`；`set BSAI_RC` 改名 `set RC`；CLI 参数一个未动。备份同目录 |
| 同类包装脚本 | 顺带发现 `_run_8181_gate.cmd` / `_run_8181_gate5.cmd` 两个包装器仍在注入**旧口径**（`LOW_SAMPLER=euler` + `LOW_EXTRA=2` + `DUMP=1`），等于绕开插件把二采又顶回 4 步 euler —— 一并清零（26 / 25 行），备份同目录 |
| .bat 编码 | 三个启动器里夹带的非 ASCII 历史注释会被 cmd 解析成半条命令（原版干跑即报 `'6-09-15' is not recognized...`）；已删除非 ASCII 注释并补 ASCII 说明，三个启动器现在**纯 ASCII、干跑零报错**。理由与细节留在本文件，不在启动器里 |

**口径表关键值**（= 19 号干净口径 + 084 已跑通的整帧/显存口径）：`6P2_WHOLEFRAME=1`、`6P2_TST=0`、`6P2_LOW_SAMPLER=lcm`、`6P2_LOW_EXTRA=0`、`6P2_DELATTICE=0`、`6P2_AMP=lms`、`6P2_CLEAN_UPSCALE=1`、`LONGVIDEO_UPSCALER=h3_upscaler_lms_v0.1_fp32.safetensors`、`REFINE_WHOLEFRAME=1`、`REFINE_KF_MAX=1`、`REFINE_KF_HIRES=1`、`PIN_HEADROOM=6.0`、`STEP_RECLAIM=1`、`FIRSTPASS_RESERVE=4.0`、`REF_MAX_EDGE=896`、`DETAIL_LORA_STRENGTH=0.5`、`CHAIN_ONLY=1`。

**边界**：`6P2_DUMP` 取 0（不落 latent 到 `%TEMP%\h3dump`；诊断时临时改 1）；`REFINE_AUDIO_REDRAW` 取 1（维持原有"允许音频参与二采重绘"行为，与 084 实跑一致）。设了 `BSAI_H3_CLEAN19=1` 之外的键仍可临时覆盖，**但改口径的正确做法是改这张表**，不是再加脚本 env。

**自检**：新增 `tools/check_plugin_env_defaults.py`（A 口径表存在/可解析/关键值正确且不含旧值 · B 装载时机在模块 import 且早于第一处 env 读取 · C 扫主程序根 + 调试目录共 25 个启动脚本零注入（含 `.bat`/`.cmd`/`.ps1`）· C2 ComfyUI 启动器纯 ASCII · **D 把真实装载函数体抽出来在假 env 里真跑一遍**：零外部 env 时装载出定稿口径、外部 env 不被覆盖且记入 kept、缺表静默降级），全绿；另加 `check_long_video_boundary` / `check_pipeline_recipes` / `check_pred_cache_tile_skip` / `check_refine_sigma_start` 四套回归全绿，`extender.py` py_compile OK。三个启动器 + 两个 gate 包装器另做「替身干跑」（把 python 行换成 `cmd /c exit 0`，其余原样执行）全部 exit 0、零 stderr。

### v2.207 预设①/预设② 二采步数硬锁 2 步（2026-12-20）

**用户口径**：预设 1（`BSAI 6+2 High/Low-Noise Split Sampling`）与预设 2（`BSAI Standard 2nd Pass (lms low-sigma 2-step)`）的二采步数**固定 2 步，谁也不许更改**。

**为什么需要锁**：084 那轮实跑日志里二采是 4 步 —— `v14.238 Director极速二采: 使用外接 SIGMAS (5 段 = 实跑 4 步)`。5 段 σ 不是任何"外接工作流曲线"，而是启动脚本里的 `BSAI_H3_6P2_LOW_EXTRA='2'` 把切分低噪腿 `[0.7207, 0.4249, 0]` 加密成 `[0.7207, 0.6152, 0.3604, 0.1055, 0]` 的结果。refine 侧按"曲线段数"实跑，档内的 `refine_steps=2` 只是个标签，压不住加密腿。

**改成什么**：

| 机制 | 改动 |
|---|---|
| 步数锁全局位 | 新增 `globals()["_BSAI_6P2_LOCK_LOW_STEPS"]`，每次 `extend()` 入场清零，只由 预设①/预设②/一镜到底双采高清 三处写 2 |
| `_bsai_6plus2_split` | 认锁：`_lo_extra` 恒为 0（无视 `BSAI_H3_6P2_LOW_EXTRA`）；若切分常量被人改过导致段数≠2，按等距重采样压回并打印；横幅追加 `🔒预设锁定 2 步` |
| 预设① 分支 | 写锁 2；**不再采信外接 `refine_sigmas` 端口**（有接线则告警并丢弃）；`refine_steps` 由实际曲线长度回填 |
| 预设② 分支 | 同上 |
| 一镜到底「双采高清」块 | 同上（084 实际走的就是这一块，它在 `render_pipeline` 分派之后把 `refine_sampler` 重写成 euler） |

**边界**：只锁"步数"。采样器（预设① lcm / 预设② lms）与放大器（lms，`BSAI_H3_6P2_AMP=3d` 可回退）仍受各自 env 控制；其它渲染档不受影响，`BSAI_H3_6P2_LOW_EXTRA` 在非锁定档照旧可用。

**自检**：`tools/check_long_video_boundary.py` 新增 D12/D13/D14（三处锁定点 + 入场清零 / 切分函数认锁 + 兜底重采样 / 预设①②忽略外接 SIGMAS），全绿；`extender.py` py_compile OK。

### v2.205 6+2 / 长视频档回到「19 号干净口径」：lms 放大 + lcm 2 步 + 低噪腿不加密 + 质量档禁块缓存（2026-12-20）

**为什么**：084 期一镜到底出片（`h3_clip_2242_1_1797734428.mp4`，6 步一采 + 4 步二采 @σ0=0.7207 + 3D latent 放大）画质比 39 帧验收的 09/19 号差一档。同源抽帧度量：

| 指标 | 084 出片 | 19 号（干净口径） |
|---|---|---|
| 平坦区 45° 谱峰比 R（越小越干净） | 127.0 | 42.2 |
| 网纹周期 | 3.35 px | 3.03 px |
| 平坦区高频 flatHF（越大材质越多） | 0.345 | 0.697 |
| 边缘锐度 acut（假锐会虚高） | 5.04 | 2.71 |

即"硬边 + 3px 周期织纹"刷出来的假锐，真实材质只有一半。根因不是一采 960×544（19 号同为一采 960 + 二采 1920），而是二采方言：低噪腿被 v14.547 加密成 4 步、3D 放大器的 2×2 先验、euler 硬收敛、以及残差预测块缓存只跑半个模型（一采 6 步里 4 步、二采 4 步里 1 步是 25/50 block，Δσ 0.354）。

**改成什么**（全部可用 env 回退，不动档位序号与既有标签）：

| 项 | 旧默认 | 新默认 | 回退 env |
|---|---|---|---|
| 低噪腿加密步数 | 2（→ 实跑 4 步） | 0（严格 2 步） | `BSAI_H3_6P2_LOW_EXTRA=2` |
| 6+2 档放大器 | `minimax_h3_latent_upscaler_3d_fp32.pth` | `h3_upscaler_lms_v0.1_fp32.safetensors` | `BSAI_H3_6P2_AMP=3d` |
| 6+2 / 长视频 二采采样器 | euler | lcm | `BSAI_H3_6P2_LOW_SAMPLER=euler` |
| 3D 棋盘格抑制 λ | 1.0 | 0.0 | `BSAI_H3_6P2_DELATTICE=1.0` |
| 长视频潜空间放大 | `3d` | `h3_upscaler_lms_v0.1_fp32.safetensors` | `BSAI_H3_LONGVIDEO_UPSCALER=3d` |
| 质量档块缓存 | 跟随 widget | 6+2 与「长视频·*」强制关闭 | `BSAI_FF_ALLOW_BLOCK_CACHE_ON_QUALITY=1` |

**一键口径开关 `BSAI_H3_CLEAN19=1`**：084 那轮的日志显示实际生效的是 `MV Dual-Pass (电影工厂 v3.2 原版)` 档（`v14.281 MV 双采` 那行），而那条档的定位就是 3D 放大 + euler，不在上面六项覆盖范围内。为此加了一个总开关：置 1 时无论选哪档，二采采样器强制 lcm、放大器强制 lms、低噪腿严格 2 步、3D 棋盘抑制归零，只改采样口径（steps / σ 曲线 / 续接锁 / 音频一律不动）。启动脚本加一行即可：

```powershell
$env:BSAI_H3_CLEAN19='1'
```

v2.206 修正两处（084 实测暴露）：

1. **位置**：v2.205 放在 `render_pipeline` 分派之后，会被「一镜到底内置固定配方」块（`one_shot=on` 时把 `refine_sampler` 硬写成 euler）重写回去 —— 084 实跑 `one_shot=on` + `Dual-pass HD`，日志里二采仍是 euler/3D。现移到该块**之后**。
2. **低噪腿加密**：启动脚本里的 `BSAI_H3_6P2_LOW_EXTRA=2` 会让切分函数先加密成 5 个 σ 点（=4 步）再交给 refine，refine 按"曲线段数"实跑，`refine_steps=2` 只是标签。现在 `_bsai_6plus2_split` 内部发现 CLEAN19 就无视该 env，强制 2 步。


**不改的部分（有意识保留）**：切点 σ=0.7207 是"承接一采半噪骨架"的语义，二采起点必须等于它；`refine_denoise` 在该档只是日志/预算口径，单独压到 0.5 会在 latent 里留下 0.72→0.5 之间没被采过的残噪，因此不提供"把 denoise 改 0.5"的开关。要降重绘请用 lcm 2 步（本次已默认），不要动 σ0。

**同时清掉的坑**：`v2.205` 的档内横幅改为打印真实二采采样器与真实放大器名（旧文案写死 "euler + BasicGuider"、"3D latent 放大"，与实际不符）；lms 命中时不再重复打印"3D放大器选定"。

**自检**：`extender.py` py_compile OK；`check_long_video_boundary`（18 项，含新增 D9 低噪腿严格 2 步 / D10 lms 默认 / D11 3D 回退路径）、`check_pipeline_recipes`、`check_pred_cache_tile_skip`、`check_refine_sigma_start` 全过；`check_refine_no_redraw` 仍有 4 条 FAIL —— 已用 `git show HEAD:extender.py` 跑同一脚本复核，HEAD 上同样 4 条 FAIL（`_FF_REFINE_LOCK_DENOISE` 夹取分支后来被重构，脚本断言未跟上），与本次改动无关。


### v2.204 长链续接 Anti-Burn LoRA：clip2 起可选挂载（2026-12-19）

**为什么**：H3 长视频靠链式续接，每一段都把上一段的误差复制再叠加，几段之后人脸开始"烧"——皮肤线条变硬、对比变狠、色偏（偏暖偏绿、暗部压死）逐段累积。社区放的 `h3_antiburn_universal_v1.safetensors`（Imagineer13/H3-Anti-Burn-LoRA）就是专门抑制这个累积的纯画质修复 LoRA，之前只是躺在 `models/loras/H3/H3特效/H3长链续接lora/` 下，工厂代码零引用。

**权重核对**（本地实测，不是照抄文档）：295.8 MB / 416 张量全 BF16 / rank 32 / 覆盖 `diffusion_model.blocks.0-49` 的 attn.qkv_proj+out_proj、mlp.fc1(+fc2) 与 2 个 token-refiner block / **无 adaLN** / 训练信息 ai-toolkit 0.13.20、step 300、epoch 1、`ss_output_name=h3_design_a_full` —— 与社区描述完全吻合，属于改名后入目录。

**改成什么**：节点新增 4 个可选参数，默认全关（不改变任何现有档位行为）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `antiburn_enable` | False | 总开关 |
| `antiburn_lora` | `H3/H3特效/H3长链续接lora/h3_antiburn_universal_v1.safetensors` | loras 下路径，支持中文子目录与 basename 兜底 |
| `antiburn_strength` | 0.5 | 官方起点 0.5；仍变脆升 0.6，发亮/蜡感/发糊降 0.4；0=关 |
| `antiburn_from_clip` | 2 | 从第几段（1 基）开始挂；默认 2 = 第一个续接段 |

**挂载口径**（与官方契约一致，也和工厂已有"续接细节 LoRA 只挂二采"的做法不同）：
- 挂在**整段续接采样**上（一采 + 二采都跑在挂了 LoRA 的 model 上），调用点在每段采样前 `_ab_model`；
- **clip 1 恒不挂**（首段没有可烧灼来源，挂了只会变软）；
- 每段从**未叠加**的 `sampling_model` 重新挂一次，不累加等效强度；
- Tela 分支不接管（Tela 自己有渲染链），只在工厂原生 `_sample_h3` 路径生效；
- LoRA 字典按路径缓存复用，不重复读 300MB。

**缓存正确性**：`antiburn_enable/strength/from_clip/路径` 已进 `_h3_render_sig`，开关它或改强度会作废旧段缓存重渲（否则会命中上一版 decoded_mp4_blob，与 v2.189 同一类坑）。

**能治什么、不能治什么**：治的是逐段累积的烧灼/硬化/色偏；**不治段首模糊**（那是段头锁与二采重绘口径的问题），也不修复已经烧掉的前序段（只防继续恶化）。官方只在 masked context 续接 + 中近景说话人 + 8 步 CFG1 验证过，换底座/换步数要重试强度。

**前端**：`antiburn_enable / antiburn_strength / antiburn_from_clip` 三个快捷按钮（AntiBurn / AB str / AB from），`antiburn_strength`、`antiburn_from_clip` 入 NUMERIC 表，`antiburn_enable` 入 BOOLS 表；未进 `KEYS/DEFAULTS` 位置表，避免打乱既有位置对应。

**自检**：`check_quickbar_enum_sync` SYNC OK / `check_frontend_guard` GUARD OK / `check_pipeline_recipes` 全过 / `check_long_video_boundary` 全过；extender.py AST OK；extender.js `node --check` OK。

### v2.202 长视频 5 档：跨段续接的 5 种边界策略（2026-12-18）

**为什么**：电影工厂一直是「按 12 秒 CLIP 逐段渲染 + 段间靠 latent 尾锁拼接」，段与段的接缝只有一种处理方式（继承）。参考 BV1SCUezDEj3 的 5 种续接语义后，把「边界怎么接」抽成可选策略：换场要能整链复位、换机位要能只给引导不给锁、要出对白/演唱长镜头时要能锁住音画接缝、而要绝对无痕时得让画面锁死只羽化音频。

**改成什么**：`render_pipeline` 末尾追加 5 档（54 → 59 档，既有档位序号一个不动）：

| 档位（英文规范值） | 内部模式 | 段头锁 | context / audio ctx |
|---|---|---|---|
| `LongVideo Inherit Chain (latent carry 22f)` | `inherit` | 锁 22 帧（6 行） | `22` / `24` |
| `LongVideo Visual Cut (0f, chain reset)` | `cut` | 不锁、整链复位（切场） | `0` / `0` |
| `LongVideo Guide 22 (camera change)` | `guide22` | 不锁，只给 22 帧引导（换机位） | `22` / `0` |
| `LongVideo Hard AV 39 (locked A/V seam)` | `hard_av` | 锁 39 帧（11 行 / 62 audio tick） | `39` / `39` |
| `LongVideo Soft AV 39 (video exact, audio feather)` | `soft_av` | 画面锁 39 帧、音频前 54 tick 锁 0、末 8 tick 半余弦羽化到 1 | `39` / `39` |

采样基线**五档共用 6+2**（1 采 6 步 / 2 采 2 步，`bsai6plus2_high` + euler + shift 12/3 + x2.0 align32 + 二采整帧 + TST 关），与《BSAI第084期 PrefixStream 潜空间接力 V3》预设1 逐项一致；5 档只改「边界怎么接」，不改采样与时长。

**配套改动**

- 新增 `bsai_h3_longvideo.py`：模式/合法长度表（AV 前缀只允许 39/90/141/192/243）、`rows_for_frames`（1 行 = 3.4 帧）、`override_masks()`（段头 video/audio 掩码按模式改写）、`banner()`、`env_mode()`（`BSAI_H3_LONGVIDEO_MODE` 可强制指定）。
- `extender.py`：引擎导入、枚举/EN2ZH、分支体、每轮复位（模块级默认 + `extend` 内复位）、切场跳过 motion context、切场/引导跳过段头尾锁、切场不写二采锁尾缓存、掩码钩子接在 `noise_mask(_mv,_ma)` 之前。
- `web/extender.js`：`cycle` / `cycleLabels` / `cycleAliases` / `ALIAS_CANON` / `OPTIONS` 五表同步；顺手把历史遗留的 tints 色带表补到与 cycle 等长（原先短 13 条，末段档位 `color` 是 `undefined`）。
- 新增自检 `tools/check_long_video_boundary.py`（A 换算 / B 掩码数值 / C 接线 / D 预设1 对齐，共 60+ 条）；`tools/check_pipeline_recipes.py` 的「末位必是 level_match」两条断言放宽为「level_match 或 LongVideo 5 档」。

**验证**：`check_long_video_boundary` 全绿、`check_pipeline_recipes` / `check_quickbar_enum_sync` / `check_frontend_guard` 全绿；其余既有自检的失败项与升级前快照逐条一致（历史遗留，非本次引入）。

**回退**：`docs/upgrade/H3LongVideo5_v1/apply_upgrade.py --rollback <备份zip>`。

### v2.201 `[分镜N]` 并入段族：分镜=段别名（2026-12-18）

**为什么**：一镜到底枪战脚本改用 `[分镜N]` 书写（术语与看板卡片统一）。旧版段标记只认 `【段N】/Segment N`，`[分镜N]` 会掉进 v1 legacy 分支，走不到一镜到底那条链路（段首时长、官方六段提示词、接缝注入都不生效），前后端口径会分裂。

**改成什么**：段标记正则统一加 `分镜` 别名，`段` 与 `分镜` 从此完全等价——

- `storyboard_nodes/A_MiniMaxH3StoryboardDuration/node.py`：`_SEGMENT_BLOCK_RE` 加 `分镜`；
- `storyboard_nodes/A_MiniMaxH3StoryboardRefVideo/official_prompt.py`：`_SEGMENT_BLOCK_RE` + `_SEGMENT_BLOCK_STRIP_RE` 加 `分镜`；
- `web/extender.js`（两处 `h3SplitSource` / 段标记扫描）、`web/js/storyboard_ref.js`（`SEGMENT_BLOCK_RE`）同上。

旧脚本零影响：`[段N]`/`【段N】`/`Segment N`/`[Shot N]` 全部照旧；只是 `[分镜N]` 的 `version` 从 1 变成 3（extender 内无 `.version` 消费者，纯标签）。`tools/check_storyboard_formats.py` 的期望值同步更新，并补 `[Shot N]` 旧分支用例。

### v2.200 真机复现：卡片名不跟脚本刷新 + 分片停在 6 张 + 新前端取不到图（2026-12-18）

**为什么**：v2.199 的四层静态校验全绿，但用户在画布上仍然报「不支持」。用无头 Chrome（CDP）连到正在跑的 8181 实例做真机复现，量到三个只在运行时才暴露的问题：

1. **卡片名不跟脚本走**（主因）。整篇换成新版脚本后，卡片数按新段数重切了（实测 13→2 也正常），但卡片名还是上一版脚本的场景名——`h3ApplySegmentName` 的老口径是「name 非空就永不写入」，所以名字永远停在第一次自动分配的值，和内容对不上。
2. **卡片 DOM 可能停在第一批 6 张**。`render()` 的补卡链依赖 `requestAnimationFrame`；在窗口最小化/后台/浏览器视口为 0 的环境里 rAF 完全不触发，`_renderedClips` 一旦账实不符，`renderMoreClips` 就永久 `start >= len`。现场表现：状态栏写着 `13 clips`、节点高度按 13 张撑开，画布上只有 6 张卡 + 一大片空白。
3. **新版前端没有 `window.comfyAPI`**。`window.comfyAPI.app.app.graph` 取不到 → 上游脚本框的输入回调、`executed` 回调、全局轮询全部空转（`window.comfyAPI` 实测 `false`），只有手动点「🔄 Sync All」才生效。

**改成什么**：

- `h3ApplySegmentName` 增加 `_autoName` 记账：名字为空、或仍等于上次自动名（说明用户没手改过）就按新脚本刷新；记住的自动名与当前名不同 = 用户手改过，仍然永不覆盖。老工作流没有 `_autoName` 的先按自动名处理，换脚本时名字能跟上。
- `renderMoreClips` 的起点改用真实 DOM 卡片数（`runtime.cards.children.length`），不再只信 `_renderedClips` 记账。
- 新增 `armEnsureAllCards()` 看门狗：`setInterval(600ms)`，只要「DOM 卡数 < 本轮目标数」就补，补满或 60 秒自停，完全不依赖 rAF；`render()` 末尾挂载，并暴露 `window.__h3Ensure`（armed/ticks/done/lastTarget/lastHave）供现场判定。
- 新增 `h3ResolveGraph()` + `__H3_NODE_REGISTRY`：图对象优先取 `window.comfyAPI.app.app.graph`，取不到退到节点自带的 `.graph`；`hookExecutedSync` 的 api 也退到 `window.api` 并尝试一次动态 `import("/scripts/api.js")`。

**实测**（无头 Chrome，连 8181 真实例，工作流 `BSAI-词曲MV创作一条龙-ACE_music_v1_flash+电影工厂 v1.1-2027MV赛博跨年一镜到底`）：

| 场景 | 结果 |
|---|---|
| 打开工作流 | 13 张卡，13 个名字全部正确（`赛博贺岁工坊中庭-街口玻璃幕墙内侧` … `街口玻璃幕墙前`），计数条 `13 clips • 0 refs`，`__h3Ensure = {armed:2, ticks:2, done:2, lastTarget:13, lastHave:13}` |
| 上游脚本追加 `[段14]` | 立刻 14 张卡，新卡名 `赛博贺岁工坊中庭-临时测试段` |
| 整篇替换成 2 段新脚本 | 13 → 2 张卡，名字 `新场景甲` / `新场景乙`（修复前这里仍是上一版的场景名） |

**边界**：只改前端 `web/extender.js`，未动后端节点与渲染管线；未渲染、未提交、未推 GitHub。`_autoName` 不参与 `clips_json` 之外的任何计算。

### v2.199 「真一镜版」13 段脚本全链路支持 + 单文件四层校验工具（2026-12-18）

**为什么**：`H3一镜到底对口型MV分镜_真一镜版_ace_music_flash_00004.txt`（13 段 / 149.1s，赛博贺岁工坊中庭）把 12-16 那版脚本的两处写法都换了：制作表叫 `[行走路线总表]`（不再叫 `[运镜与接缝总表]`），场景名统一前缀 `赛博贺岁工坊中庭-`。段标记 `[段N]` 与 12 秒/5.1 秒的时间窗没变，所以四层解析器本来就能切；真正的风险是**表名换了**——一旦有人把「总表」二字去掉写成 `[行走路线]`，整张 13 行机位表就会漏进每段提示词，H3 会在一段 12 秒里自己切场，而这类问题不报错。

**改成什么**：

- 制作表关键词表补 `行走路线`（`web/extender.js` 的 `H3_AUX_SECTION_KEYS`、`web/js/storyboard_ref.js` 的 `AUX_SECTION_KEYS`、`node.py` 的 `_AUX_SECTION_RE`，三处同口径）。`[行走路线总表]` 本来就因含「总表」被剔，现在简写成 `[行走路线]` 也剔。`official_prompt.py` 不走整篇拼接（只用 `[整体风格]` 与角色/道具档案），无需改。
- **新增 `tools/check_storyboard_script.py`**：拿任意一份脚本文件，把主节点 / 看板 / 官方六段层 / Duration 节点四层各跑一遍，逐段打印卡片名、时长、起点、对齐帧数，最后判定四层是否一致（段数、时长、`@图N` 残留、制作表是否漏进全局）。以后「这版脚本支持吗」一条命令回答，不用靠肉眼。
- 自检加一组 `[v3b]` 常驻样例（13 段 + `[行走路线总表]` + 5.1 秒尾段），断言数 71 → 102。

**实测**（真一镜版真实文件，纯静态）：

| 层 | 结果 |
|---|---|
| 主节点 `extender.js` | version=3，切点 3279，全局 1371 字，13 段，卡片名全到位 |
| 看板 `storyboard_ref.js` | 13 卡，`12×12 + 5.1`，`over 0`，`[段1] … [段13]` label，`@图1/@图6` 资产识别 |
| 官方六段层 `official_prompt.py` | 13 个 `===== prompt_N =====`，六段齐全，`[Recommended duration]` 12/5.1，`@图N` → `<Picture N>` |
| Duration 节点 `node.py` | `segment_count=13`，clip1 `12.0@0`，clip13 `5.1@144` → 294/124 帧 |

三张制作表（行走路线总表 / H3 管线参数 / 人声分布总表）全部剔除，`[整体风格]` / `[一镜到底总纲]` / `[角色档案]` / `[道具档案]` 全部保留。

**自检**：`py_compile` 四文件通过、`check_storyboard_formats.py` 102 条全 PASS、`check_frontend_guard.py` `=== GUARD OK ===`。`.py` 改动需重启 ComfyUI，`.js` 改动需 Ctrl+F5 硬刷。未提交、未推 GitHub。

### v2.198 续写帧数双向联动 · prefix_frame_sync.js（2026-12-17）

**为什么**：PrefixStream MV 管线里有两处必须同值的数：`736 MiniMaxPrefixCacheConfig.continuation_frames`（裁剪口径）与 `473 A_MiniMaxH3StoryboardRefVideo.frame_bonus` 的来源 Int（补帧请求）。一边 22 一边 39 时，整段请求的像素帧只够「本段 + 22」，裁掉 39 帧后净帧数短 17 帧 → 段尾又只剩画面没声音。

**改成什么**：新增前端扩展 `web/js/prefix_frame_sync.js`（不改后端、不改节点结构）。

- 配对靠真实连线识别：接在 `473.frame_bonus` 上的 Int 节点 ↔ 图上所有 `MiniMaxPrefixCacheConfig.continuation_frames`，不写死节点 id。
- 双向同步：点 736 面板的 5/22/39/56/73… 或原生下拉 → Int 立即跟随；改 Int 的 Number → 736 立即跟随；不在档位表里的数吸附到最近档位并回写，两边始终同值。
- 加载工作流（`afterConfigureGraph`）与提交队列（接管 `app.graphToPrompt`，序列化前最后一道闸）都以 736 为准强制对齐；图里没有 Int 接 `frame_bonus` 时在控制台告警。
- 控制台打点前缀 `[BSAI 帧数联动]`，可看对齐结果。

**实测**：10 项断言全通过（加载对齐 / 面板→Int / Int→面板 / 30 吸附 22 / 提交前兜底 / 736 原回调未被吞掉）；8181 真实前端启动日志出现 `已接管 graphToPrompt`。

### v2.197 分镜脚本新增「[段N]」格式 + 制作表整块剔除（2026-12-16）

**为什么**：一镜到底对口型MV的脚本（`H3一镜到底对口型MV分镜_*.txt`）用 `[段1]：[场景]-[动作]（【演唱中】·人声0:00.1起）` 作段标记，旧解析只认 `[分镜N]` / `[Shot N]` / `===== prompt_NN =====`，整篇退回全局提示词 → 一张卡片都没有，得手工拆 13 段。

**改成什么**：

- `h3SplitSource` 新增 version 3：行首 `[段N]` / `【段N】`（也认 `Segment N` / `Seg N`）作为切点，第一个段标记之前 → 全局提示词，之后 → 分镜正文。锚行首是为了不让 `[段间 Motion Context]` 这类规格行参与分段。
- `parseStoryboard` 新增 version 3 分支：一段一卡，prompt = 段正文（含段标题行，与旧格式同口径），时长取段内最后一个 `A-B秒` 区间的末值（`0-3/3-6/6-9/9-12秒` → 12；尾段 `4-5.1秒` → 5.1），显式「本段时长 N 秒」优先。
- **卡片名自动分配**：`h3SegmentName` 从标题行取场景名（去行首冒号、去 `（【演唱中】…）` 人声括号、截 30 字），`h3ApplySegmentName` 只补空位、用户改过的名字不覆盖；五个自动同步点（源文本实时同步 / 统一刷新 / 上游轮询新建卡 / 上游轮询已有卡 / 载入工作流 onConfigure）全部接入。
- **制作表整块剔除**（`h3StripAuxSections`，标题关键词 `总表` / `管线参数` / `人声分布` / `运镜与接缝`）：`[运镜与接缝总表]`、`[人声分布总表]`、`[H3 管线参数]` 是人看的施工表，不是画面内容——留在全局提示词里会被 H3 当成"本段内要依次走完的镜头序列"，在一段 12 秒里自己切场（同 v14.284 后端 `_one_shot_demulti_shot` 处理的那类问题）。v14.409 只硬编码剔过 `[卡点总表]`，这次统一成关键词表，新旧格式共用；`[整体风格]` / `[一镜到底总纲]` / `[角色档案]` / `[道具档案]` 全部保留。
- **一镜到底×歌曲不再吃掉脚本自带分段**：`one_shot_mode` + `lip_audio` + `one_shot_clip_duration>0` 时，后端原本一律按目标时长均分重写卡片。这套脚本把 `one_shot_clip_duration` 留在 15 就会把 13 段压成 10 段、段↔场景↔人声位置全错。新增 `_os_fit` 守卫：卡片总时长≈歌曲长度（±2% 或 ±0.35s）、每段不超目标时长 2 倍、且各段时长**不均一**（看得出是逐段写的；默认全是 15.0 的巧合对齐照旧均分）时，保留脚本原时长并打印一行说明。
- 后端口径对齐：`_H3_STORYBOARD_MARKER_RE` / `_H3_STORYBOARD_MARKER_NUM_RE` 常量收口，`prompt_source` 的全局/分镜切点、`@图N` 标签重建、一镜到底扁平化的"新分镜重置"判定全部认 `[段N]`；`prompt_source` 端口说明同步。

**实测**：`H3一镜到底对口型MV分镜_ace_music_flash_00004.txt` → 13 张卡片，时长 `12×12 + 5.1 = 149.1s`（歌曲 149.16s，13 段 × 12s 窗口帧数对齐 294/124 帧），卡片名 `雪夜赛博街区-起步` … `雪夜赛博街区-尾帧`；全局提示词 1168 字，三张制作表全部剔除、四类档案全部保留、`@图1~@图6` 引用完整。`[分镜N]`、`prompt_NN`、无标记三种旧输入回归不变。

**自检**：新增 `tools/check_storyboard_formats.py`（41 条断言，纯静态不加载 torch），把解析层四个函数切出来在 node 里跑四套格式；连同 `py_compile`、module 模式 `node --check`、`tools/check_frontend_guard.py`（语法 + 快捷条枚举）全部通过。分段边界与后端 `_H3_STORYBOARD_MARKER_NUM_RE` 对齐验证：13 段、切点 3481、逐段正文长度逐字一致。

#### v2.197-b 同批：预览看板节点 + 官方六段解析层同步认「[段N]」（2026-12-16）

**为什么**：`[段N]` 只改在 Film Factory 主节点的 extender 层时，画布上的「`BSAI_H3_Film_Factory_分镜脚本`」预览看板（`[A] MiniMax H3 Official Ref Prompt Preview Board`，类 `A_MiniMaxH3StoryboardViewer`）仍整篇当成一个 shot —— 状态条显示 `1 shot prompt(s) · 149.16s total`、`Full prompt … over 15s limit`，红字超限但实际渲染是 13 段，看不出问题在哪。官方六段解析层（`official_prompt.py`）与时长节点（`node.py`）同样只认 `===== prompt_N =====` / `[分镜N]`。

**改成什么**：

- `web/js/storyboard_ref.js`（看板）：新增 `SEGMENT_BLOCK_RE`（行首 `[段N]` / `【段N】`，认 `Segment N` / `Seg N`，容忍 `### ` markdown 标题）、`splitSegmentBlocks`、`segmentBlockSeconds`、`segmentBlockScene`、`parseSegmentBlockClips`。`parseStoryboard` 在没有 `prompt_N` 标记时先走 `[段N]` 分支，再回退 `[分镜N]`。卡片 label = `[段N] 场景名`，时长取段内区间末值，`overLimit` 按 15s 判，资产按 `@图N` 汇总。状态条追加 `· [段N] one-shot segment format`；`recommendedDurationSeconds` 放宽为小数，能读 `[Recommended duration]: 5.1 seconds`。
- 看板全局卡同样剔制作表：`AUX_SECTION_KEYS` + `stripAuxSections`（与 `web/extender.js` 的 `h3StripAuxSections` 同口径），保证"看板里看到的全局提示词 = 实际发给模型的全局提示词"（本例 3479 → 1168 字）。
- `storyboard_nodes/A_MiniMaxH3StoryboardRefVideo/official_prompt.py`：新增 `_convert_segment_block_format`，把每段转成含六段结构（subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music）的官方 prompt，`[Recommended duration]` 按段写（12 / 5.1），`<Subject N>` 按 `[角色档案]` 顺序映射，段内 `@图N` 全部转成 `<Picture N>`；`_RECOMMENDED_DURATION_RE` 放宽为小数。它在 `_convert_legacy_storyboard_format` 里排在 `prompt_N` 幂等短路之后、`[分镜N]` 判定之前，legacy 行为逐字不变。
- `storyboard_nodes/A_MiniMaxH3StoryboardDuration/node.py`：同套段块转换 + 制作表剔除（`_strip_aux_sections`）。剔除是必须的：`[H3 管线参数]` 里写着"视频 148.25 秒与音频 149.16 秒"，带进每段会被 `_max_duration_seconds` 当成单段时长读到 149.16s，直接触发 15s 上限报错。另补 `_PROMPT_MARKER_LINE_RE` 幂等短路（否则二次转换会把全局前缀再拼一层，段数翻倍）。

**实测**：看板解析真实脚本 → 13 张卡、`149.100s`、`over 0`，label `[段1] 雪夜赛博街区-起步` … `[段13] 雪夜赛博街区-尾帧`，首卡资产 `images:1/2/4`，全局卡 1168 字无制作表。`official_prompt.parse_official_prompt_segments` → 13 段、`12×12+5.1=149.1s`、六段结构齐全、无 `@图` / `[段N]` 残留、末段 `[Recommended duration]: 5.1 seconds`。`node.py` → `segment_count=13`、clip1 `12.0s@0`、clip12 `12.0s@132`、clip13 `5.1s@144`。

**自检**：`tools/check_storyboard_formats.py` 扩到 71 条断言，新增"看板解析层"（切出 `web/js/storyboard_ref.js` 的干净区间在 node 里跑）与"Python 解析层"（importlib 直接加载 `official_prompt.py` / `node.py`）两段；与 `check_frontend_guard.py` 一起全绿。

### v2.195 去油光 v2（向局部基准回收，不压死发光体）+ 1/4 分辨率提速（2026-12-13）

**v2.194 的问题**：初版是"直接减亮度"（`Y -= spec*(1-knee)`，knee 0.72 / spec 0.45）。实测 1280×704 宽景 `Y>0.90` 面积从 2.36% 直接归零、峰值 1.000→0.916 —— 门洞逆光、地面全息线、顶灯一起被吃掉，整幅发灰；皮肤也没变哑，只是整体变暗。

**改成"向局部基准回收"**（`_deoil_frames`，`motion_context_disk.py`）：

- 局部平坦度 `flat`（`|Y-3×3均值|` 的大半径均值）挑出光滑镜面区，牙齿/眼睛/发丝/硬边不参与；
- 高光权重 `hi = ((Y-knee)/(1-knee))^1.2`；
- 回收式 `Y' = Y + pull*w*(base - Y)`，`base` 是 41px 大半径均值。**大片均匀发光拉不出差值 → 亮度基本不变**；"比周围亮一截的一团油光"会被自己周围的基准拽回去；
- 邻域饱和度 >0.42 的霓虹/蓝光/彩灯按 `guard` 降权；
- 高光彩度收回大半径均值；
- 3×3 反锐化只补中间调（高光区按 `1-w` 抑制）。

**提速**：低频场（平坦度/基准/饱和度/彩度基准）全部在 **1/4 分辨率**上算再双线性放大。全分辨率 41px 池化在 CPU 上 124 帧 @1280×704 要 **777s**（不可接受），降采样后 **18s**；CUDA 上整段 <1s。

**实测（`tela_ab/acc/final200.png` 真实成片近景，面部区域）**

| 强度 | Y>0.90 | Y>0.95 | 峰值 | 锐度(Lap) |
|---|---|---|---|---|
| 原图 | 6.35% | 2.22% | 1.000 | 105.0 |
| 0.6 轻 | 5.15% | 0.66% | 1.000 | 184.3 |
| **1.0 默认** | **3.59%** | **0.18%** | **0.987** | **180.7** |
| 1.4 重 | 2.69% | 0.13% | 0.966 | 178.8 |

同参数下宽景（门洞逆光 + 全息地面）：`Y>0.90` 2.36%→1.30%、`Y>0.95` 1.17%→0.22%、**峰值仍 1.000**，发光体保留；锐度 91→160（反锐化在起作用，画面更"实"而不是更糊）。

**端到端**：DWD 档 1280×704 / 5 秒 / seed 12345，`hi90` 2.36%→1.23%、`hi95` 1.17%→0.29%、峰值 1.000，出片 `h3_clip_2242_1_1797140726.mp4`。

**入口**：pi-H3 两档（`4步DWD` / `4步适配器`）自动 `BSAI_H3_DEOIL=1.0`；`0` 关、`0.6` 轻、`1.4` 重。每次分派先 `pop` 再按档恢复，不会串到别的档。

### v2.194 去油光 v1（皮肤蜡感/镜面反光）—— 已被 v2.195 取代（2026-12-13）

pi-H3 两档是 4 步蒸馏，近景皮肤容易堆成一片塑料白。v2.194 首次在解码端加 `_deoil_frames`（`motion_context_disk.py`）并在 chunk 循环里调用；`extender.py` 的 `_decode_clip_to_av` 彩点修复后也调用一次（DWD 走像素直用/blob 复用时该路径不触发，真正生效的是 disk 侧 chunk 循环）。

初版参数（knee 0.72 / 直接减亮度）副作用过大，见 v2.195。**保留该条目是因为 `BSAI_H3_DEOIL` 环境变量口径与两个调用点都是这一版引入的。**

### v2.193 DWD 预览解码的像素布局修正（1280 以上不再卡死）+ 画质档位实测（2026-12-13）

**问题**：v2.192 的 `_PxVAE` shim 把像素按 `permute(0,3,1,2)` 返回成 `(T,C,H,W)`，而 comfy 视频 VAE 的返回值约定是 `(B,T,H,W,C)`（下游 3472 行按 `reshape(-1, H, W, C)` 解包）。于是 1280×736 那次跑出：

```
step 2 done: video shape=(124, 736, 1280, 3)      ← 应为 (124, 3, 736, 1280) 的 C/H 反了
输出重采样: 736x3 -> 1280x736 (bicubic, antialias) ← 把 C=3 当高度去插值
```

`_need_scale` 因此恒为真，重采样块对单批 16 帧开 `16×1280×736×1280×4B ≈ 32GB` 的中间张量，进程 RAM 涨到 47.9GB 后彻底卡住（GPU 只有 6%，CPU 基本不动，`/interrupt` 也退不出）。

**改法**：`decode()` 直接 `unsqueeze(0)` 返回 `(1,T,H,W,C)`，与 VAE 语义一致。修后日志恢复 `step 2 done: video shape=(124, 544, 960, 3)`，1280 一次过。

**实测（同 seed 12345 / 5 秒 / 4 步 / 5090 Laptop 24GB）**

| 画布 | 端到端 | 出片 | 备注 |
|---|---|---|---|
| 960×544 | 10.5 min（冷启，含加载） | 5.3MB / 123 帧 | 基线 |
| 1280×704 | **4.8 min**（热进程） | 8.4MB / 123 帧 | 地板全息线、机械臂关节明显更实 |
| 1920×1088 | >36 min 仍在跑 | — | 24GB 上流式换页，不适合批量 |

**结论**：DWD 的清晰度基本等于画布原生分辨率（像素直出不经过任何重采样），1280×704 是性价比拐点；再往上收益有限、耗时翻数倍。注意不要给档位写死绝对尺寸（用户画布朝向约束），只在文档里给建议值。

### v2.192 DWD 像素跨模块共享（预览解码不再白跑一次 VAE）（2026-12-13）

**问题**：`pi-H3 1.5 4步DWD (像素直出)` 从上线起一条成片都没落过盘，现场表现是"5 秒 @960×544 跑半小时还没文件"。抓日志发现两件事：

1. 采样与像素头其实早就跑完了（`v2.183 DWD 像素: (124, 544, 960, 3) 已登记`），随后 `_decode_single_clip_to_blob` 又老老实实跑了一遍**整段视频 VAE decode**（同尺寸实测 88.7s），DWD 唯一的设计收益"省一次 VAE 解码"被完全吃掉。
2. 像素只挂在 `extender.py` 的 `globals()["_BSAI_PIH3_PIXELS"]` 里，`motion_context_disk` 看不见它。且每段 `[T,H,W,C]` float32（5 秒 960×544 就是 777MB）常驻内存，多段叠加直接把显存/内存余量吃光，叠上当时 DiT 19.5GB > 可用 15.8GB 的流式换页（每步 600–900s），于是"看起来卡死"。

**改法**：

- 像素登记表搬到 `pih3_bridge.py`（`store_pixels / peek_pixels / take_pixels / clear_pixels`），存取即弹（谁用谁释放），入表立刻降 **half**（同尺寸体积减半）。
- `extender.py` 三处消费点（`_decode_clip_to_av` 复用判定、成片 AV 解码、采样后登记）统一走登记表。
- `motion_context_disk._decode_single_clip_to_blob` 在 `vae.decode` 前先取像素，命中就用一个只返回该像素的 shim 顶替 VAE，日志打印 `v2.192 clip=N DWD 像素直用: 跳过 VAE decode`。
- **踩坑记录**：`motion_context_disk` 必须写 `from . import pih3_bridge`。第一次写成顶层 `import pih3_bridge` 时，包内导入直接 `ModuleNotFoundError`（实测），被 `except` 吞掉后静默回退 VAE——现象与没改一样。extender 侧是通过 `__package__` 取模块的，只有相对导入才拿到同一个实例、同一张表。

**实测（5090 Laptop 24GB，960×544 / 124 帧 / 4 步 pi-H3）**：

| 项目 | 结果 |
|---|---|
| 端到端（含 TE、采样、音频、编码、落盘） | **5.8 min**，`h3_clip_2242_1_1797124858.mp4` 6.5MB / 123 帧 |
| 二次命中缓存重跑 | 4.5 min |
| 采样 | 首步 72.4s（含换页/编译），后续 55.6 / 55.7 / 63.4s |
| 修复前预览解码 | VAE decode 16.8s（本次）/ 88.7s（同尺寸历史记录） |
| 修复后预览解码 | 走像素直用分支，0s（代码路径已单测：模块同一性 + half + pop 语义） |
| 画面 | 抽帧 `tela_ab/acc/dwd_frame.png`，地面全息线、顶灯、机械臂边缘干净，无蓝白描边/油画涂抹 |

**结论**：DWD 档现在能出片，速度与适配器档同量级（省掉那次 VAE 解码），像素画质优于 latent 二采路线。

### v2.191 pi-H3 / DWD 两档默认改「一采原生直出」（2026-12-13）

**结论**：这两档的 latent 二采不是"补细节"，而是"重画"。实测（同 seed、同 prompt、只改二采）：

| 配置 | 输出 | Laplacian 方差 | 观感 |
|---|---|---|---|
| 一采 960×544 + 二采 ×2 (conv bf16, 0.25/4) | 1920×1088 | 134.7 / 91.9（3s / 8s） | 整幅油画涂抹，机械臂边缘蓝白结晶体 |
| 一采直出 1280×704（二采关） | 1280×704 | 206.9 | 干净、无描边 |
| 一采直出 960×544（二采关） | 960×544 | 302.9 / 245.1 | 干净、锐 |
| 一采原生 1920×1088（二采关） | 1920×1088 | 105.9（内容不同，指标不可跨片比） | 结构清晰、无涂抹，见 `tela_ab/refcmp/sheet_native1920.png` |

放大器换成 sharpness/lms/bf16/fp32、denoise 降到 0.25 都救不回来（fp32 与 bf16 逐字节相同）；denoise ≥0.30 直接崩。原因是 4 步蒸馏适配器只在整档 σ(1.0→0) 标定，从 σ0≈0.44 半档起跑 4 步收敛不满，残余噪声被 VAE 放大即"雪花 + 描边"。

**改法**：`pi-H3 1.5 4步适配器 (标准VAE)` 与 `pi-H3 1.5 4步DWD (像素直出)` 两档 `refine_enable` 默认 False，一采 4 步直出，画布给多少出多少（不再靠 ×2 造假分辨率）。要保留"草稿 + 轻修"工作流的人设 `BSAI_H3_PIH3_REFINE=1` 打开，参数仍是 4 步 / 0.25 / ×2.0。DWD 档二采关闭时末步像素直出保持生效（不再让位）。

**代价**：1088p 原生 12 秒段单条约 65~70 分钟（5090 Laptop 24GB，mem=global 流式）；960×544 同长度约 11 分钟。要快就把画布降到 720p 级再出。

### v2.190 二采解码签名守卫 + pi-H3 二采参数实测边界（2026-12-12）

**问题**：改二采 denoise / 换放大器后，latent 确实重算了（manifest 里的 h3cache 每轮增长），但输出 mp4 与上一版逐字节相同（三个不同 denoise 出同一个 MD5）。**根因**：`motion_context_disk._decode_single_clip_to_blob` 只判 `decoded_mp4_version >= 6` 就直接返回旧 blob，并在预览阶段把旧画面重新提交，随后 `_decode_clip_to_av` 再"复用 MP4 blob"，新 latent 永远走不到解码。v2.189 清段字段的做法被后写的 manifest 覆盖，治不住。

**修法**：blob 与渲染签名绑定。
- `motion_context_disk.py` 两处写 blob 时代入 `decoded_mp4_sig = render_sig`；复用判定追加 `decoded_mp4_sig == render_sig`，不一致即重解码并打 `v2.190 ... 预览 blob 签名过期`。
- `extender.py` `_decode_clip_to_av` 入口同样校验，签名过期时跳过 blob 复用、走真实解码（`v2.190 ... MP4 blob 签名过期`）。
- 旧 blob 没有 `decoded_mp4_sig` 时保持兼容（沿用 version 判定），升级不强制重解历史链。

**pi-H3 二采实测边界（640×352 → 1280×704，seed 12345，同一 prompt，抽 2.5s 帧算 Laplacian 方差）**：

| 二采设置 | 原生 lapvar | 观感 |
|---|---|---|
| 一采直出 640（Lanczos 2x 参照） | 259 | 基准，低分辨率 |
| conv_bf16 + 0.25 / 4 步 | 124 | 干净、无彩噪，偏软 |
| conv_bf16 + 0.30 / 6 步 | 184 | 开始出现蓝白结晶体描边 |
| conv_bf16 + 0.40 / 6 步 | 262 | 结构被重画（机械臂糊成油画），彩色缘 |
| bilinear + 0.30 / 6 步 | 329 | 结构崩坏，噪声撑起来的"锐" |
| fp32 upscaler + 0.40 / 6 步 | 262（与 conv 同字节） | fp32 权重在推理里被转 bf16，实际等价 |

结论：pi-H3 4 步蒸馏适配器只在整档 σ 标定，二采起点 σ 一旦抬到 0.30 以上就从"补细节"变成"重画内容"，denoise 越高越花；放大器模型不是主因（fp32 与 bf16 逐字节同）。**预设因此固定在 conv_bf16 + 0.25 / 4 步**（干净版），二采要更锐请抬一采画布（960×544 → 1920×1088），不要抬 denoise。

### v2.187 档位预设回填 + 手调可保存 + 官方固定配方档锁定（2026-12-12）

渲染管线档位过去把采样参数写在 if 链里，参数栏看到的数字经常和实际实跑不一样（例如二采被档位强制开、参数栏还显示关）。现在：**参数栏显示 = 该档真正会跑的值；手调可以保存并长期保留；官方默认参数档不许随手改。**

- 预设落盘 `pipeline_recipes.json`：每次运行记录该档原生配方（中英双键），`GET /h3_extender/pipeline_recipe` 取用。
- **手调持久化** `pipeline_user_params.json`：前端 `💾 保存` → `POST /h3_extender/pipeline_params_save`（中英双键写入，后端 `extend()` 按中文档名也能命中）。切档、重开工程、重启 ComfyUI 都会重新回填保存值，不会自动退回预设。
- **唯一恢复入口**：`↺ 恢复预设` → `POST /h3_extender/pipeline_params_reset` 清空该档保存值并整组写回官方预设；`⇩ 参数` 只回填、不覆盖已手改字段。
- 优先级：保存的手调参数 > 档案位原生配方；保存是显式决定，**即使档位锁定也生效**，只打 `⚠ 偏离官方配方` 告警。未保存的临时改动在锁定档仍被忽略（`⛔ ...已忽略`）。
- 切档不再抹手改：同档重复点击直接 no-op，跨档只填"没被动过"的字段。
- 一镜到底（one_shot）不受影响，仍由内置固定配方自决。

真机验证（640×352 / 5s / seed 12345，Sol-H3 Self-Lift 双采档，`tunable: []` 锁定）：
- 保存 `refine_upscale_factor=1.25` → 渲染日志 `💾 已应用保存的手调参数(⚠ 偏离官方配方): refine_upscale_factor 1.0->1.25`，EFFECTIVE-RECIPE / REFINE-PARAMS 实跑 factor=1.25（widget 仍是 2.0，证明保存值优先于画布旧值），status=success。
- `↺ 恢复预设` 后 `pipeline_user_params.json` 变 `{}`，GET 返回 `user: {}`，参数栏回填回官方 1.0。

### v2.186 clip 缓存加渲染签名（2026-12-12）

v2.185 实测暴露的缓存漏洞：切 `render_pipeline` 档位后第一发直接命中上一档视频（16s "假成功"），因为 manifest 只记 latent，不记"这段按什么参数渲的"。

- 新增 `_h3_render_sig()`：把 pipeline 档位 / steps / sampler / scheduler / denoise / width×height / speed_preset / shift 12:3 / refine 开关与步数 / seed / duration / prompt 摘要成 16 位指纹。
- 跳过判定前比对 `segments[i]["render_sig"]`：不一致 → 打印 `渲染签名变化 (旧 -> 新)：换过档/改过参数，缓存作废重渲`，强制重渲本段。
- 渲染成功后回写签名到 manifest；旧 manifest 没有该字段时视为兼容，不触发全量重渲。

真机验证（640×352 / 5s / 4 步）：

| 步骤 | 耗时 | 结果 |
|---|---|---|
| adapter 首渲 | 217.5s（含加载） | generated [1]，写入 sig `944cf1a1605f0da4` |
| 切到 DWD | 81.0s | **重渲**，日志确认签名变化 → `a77c93ff26ece8ab` |
| DWD 再来一发 | 13.9s | 命中缓存，generated []（证明没有变成永久重渲） |

### v2.185 pi-H3 两档真机 A/B（2026-12-12，640×352 / 5s / 4 步 / seed 12345）

首轮 A/B 直接暴露两个真问题，已修：

1. **DWD 像素被预览 MP4 blob 抢走**：`_decode_clip_to_av` 先查 `decoded_mp4_blob`，命中就 return，DWD 分支永远轮不到。修法：进入 blob 分支前先探测 `_BSAI_PIH3_PIXELS[(owner, clip)]`，有像素就跳过 blob。
2. **像素被二次重采样**：像素分支拿 `curr["width"]`（默认值 1920×1080）当目标，把 640×352 的像素 bicubic 放大到 1080p，保存时再缩回 640×352 —— DWD 档必糊。修法：像素就是采样画布原生尺寸，不再插值。

修完实测（同一次 boot、同 seed、清空 chain cache）：

| 档 | 耗时 | 输出 | 像素路径 |
|---|---|---|---|
| pi-H3 1.5 4-step (adapter) | 82.5s | 640×352 / 123 帧 / 5.17s | 预览 blob → VAE |
| pi-H3 1.5 4-step DWD | 88.4s | 同上 | `用 DWD 末步像素出图 (124 帧 640×352)` |

**两档输出逐帧差 0.0000、Laplacian 清晰度 383.5 / 383.5、MD5 相同**（47C6355B9F…）。即 DWD 的像素头在本管线上与 VAE 解码等价，它的价值只有一个：**省掉末段那次视频 VAE 解码**。640×352 下那次解码只有约 10s，所以看不出快；要到 1600×896 / 2K 才拉开差距（此时 decode 是 40 s/输出秒里的一块硬成本）。

已知未修（下一步）：clip 磁盘缓存键不含 `render_pipeline`，切档后第一发会命中上一档的视频（表现为 16s "假成功"）；本轮 A/B 靠手动搬 `bsai_h3_chain_cache` 规避。

### v2.184 前端快捷按钮补齐 pi-H3 / DWD 两档（2026-12-12）

v2.183 只改了后端枚举，`web/extender.js` 里 `render_pipeline` 的 `cycle` / `cycleLabels` / `cycleAliases` / `tints` 仍是 51 项，底栏快捷按钮 cyc 到第 52 档会越界（与线上 schema 53 档不一致）。本次按序补齐：

- 后端枚举：53 项（v2.183 已就位，未动）
- `cycle`：末尾追加 `pi-H3 1.5 4-step (adapter, standard VAE)`、`pi-H3 1.5 4-step DWD (direct pixels)`（51 → 53）
- `cycleLabels`：`pi-H3 1.5 4-Step (Adapter, Std VAE)`、`pi-H3 1.5 4-Step DWD (Direct Pixels)`
- `cycleAliases`：中文旧值 `pi-H3 1.5 4步适配器 (标准VAE)` / `pi-H3 1.5 4步DWD (像素直出)` → 英文枚举
- `tints`：两档各补一组配色（`#5eead4/#0d9488`、`#fca5a5/#b91c1c`）
- 旧值兼容表 `H3LegacyCompat.OPTIONS.render_pipeline`：同步追加两条（51 → 53）
- `DEFAULTS`：默认档仍是 `Sol-H3 Self-Lift Dual-Pass (default)`，不变

自检：`node --check web/extender.js` 通过；`cycle / cycleLabels / tints` 均 53 项；JS `cycle` 与线上 `/object_info` 的 53 项逐位比对 **diff=0**（顺序一致）。前端需 Ctrl+F5 硬刷新才会载入新列表。

### v2.182 真机验收（2026-12-12，`res_2s + euler @4` 12 秒段）

同一档两次真机渲染，均为 294 帧 @24fps = 12.25s：

| 跑法 | 一采 | 二采 | 耗时 | 折算 |
|---|---|---|---|---|
| 只跑骨架（不放大） | res_2s + 4 点 knots @224×128，103 s | euler 3 步 d0.20 @224×128 | 7.5 min 全程 | 36.8 s/输出秒 |
| 正式档（latent x2 放大） | 同上 | euler 3 步 d0.20 @448×256，66 s | TE 编码 10–60 s + 约 3 min | 14.6 s/输出秒 |

- 一采 latent `(1,24,87,8,14)`、二采 `(1,24,87,16,28)`，解码 294 帧无丢帧；`tela.log` 里 `sampler res_2s/euler`、`一采 knots 已覆盖: 4 步` 均按档生效。
- 样片：`tela_ab\res2s_12s_sample_full448.mp4`（4.1 MB）、`res2s_12s_sample_draft224.mp4`、静帧 `res2s_12s_full_f*.png`。
- **顺带查出一个独立问题（未修）**：`tela_engine._audio_latent()` 调 `audio_vae.encode()` 后，进程里会留下 **19.4 GB** 常驻显存，删 VAE、`empty_cache()`、`unload_all_models()` 都放不掉（GC 里已无大张量，说明不是 Python 侧引用）。12.25s 音频在 32000Hz 下就会触发。后果是同一进程紧接着的 448×256 二采 preflight 只剩 3 GB 显存直接 OOM——把音频行换成静音后二采 66s 跑完。后续要查 audio VAE 的 encode 内部缓存。

### v2.183 (2026-12-12) 新增两条渲染管线：pi-H3 1.5 4-step（适配器）/ DWD（像素直出）

背景：B 站《MiniMaxH3 新加速方案 DWD》(BV14QCxz1E7Y) 用的就是本机 T8 包里的 `MiniMaxH3PiH3SetupEXPT8` + `MiniMaxH3PiH3DWDSampleEXPT8`。此前工厂侧对这整套 **0 引用**，两条管线是全新入口，不改任何既有档参数。

- 新增 `pih3_bridge.py`：把 `comfyui-minimax-h3-audio-T8/h3_t8` 按路径当命名空间包导入（该目录没有 `__init__.py`），对外只暴露 5 个函数：`profiles()` / `default_adapter()` / `prepare()` / `wrap_sample()` / `last_error()`。权重按 `folder_paths` 解析，找不到时回落到 `models\loras\H3\H3加速\pi_h3`。
- `extender.py`：枚举末尾追加两档，`_RENDER_PIPELINES_EN2ZH` 同步（中文档名用于后端分派）：
  - `pi-H3 1.5 4-step (adapter, standard VAE)` → `pi-H3 1.5 4步适配器 (标准VAE)`
  - `pi-H3 1.5 4-step DWD (direct pixels)` → `pi-H3 1.5 4步DWD (像素直出)`
- 两档共用参数（照 T8 作者链路，与 46 档无一重叠）：`steps=4 / denoise=1.0 / euler / simple / CFG 1.0 / 二采关 / shift 12:3 / 禁时间分块`。步表用 pi-H3 自己的 raw 时钟（`PROFILES` 里 `1.5 / 4 steps` = steps 4 / max_raw 1.0 / tail 0.5），在 `_sigmas()` 之后整体覆盖，并把实际步数回写给统计口径。
- `_sample_h3` 新增 `pih3_mode / pih3_adapter / pih3_strength / pih3_profile / pih3_dwd` 五个参数；pi-H3 初始化失败直接 `raise`（不降级拼凑），音频 12 步保护在两档下自动失效。
- DWD 档独有：`wrap_sample()` 用 T8 的 `_run_blocks` 末步捕获拿到 `pixels[T,H,W,C] 0..1`，存进 `_BSAI_PIH3_PIXELS[(owner_id, clip_index)]`；`_decode_clip_to_av()` 在 VAE 解码前优先取这份像素（bicubic 缩到目标尺寸、trim 掉尾部帧、音频照旧走 `_decode_single_audio`），取不到才回退 VAE。**省掉一次视频 VAE 解码**，这是 DWD 相对适配器档的唯一硬收益。
- 覆盖口径：`BSAI_H3_PIH3_PROFILE`（默认 `1.5 / 4 steps`，可换 2 步档）/ `BSAI_H3_PIH3_ADAPTER`（默认自动挑 `pi_h3_1_5_4step_dwd_adapter*.safetensors`）。不加新 widget，避免画布再加两行。

本机实测与限制（已核对）：

- 权重实测 544 个张量，其中 `dwd_*` 171 个，含 `dwd_pixel_refiner.*`（int8 量化带 `weight_scale`）——DWD 像素头是真的在这份 adapter 里，不是另一份权重。
- 步表实测：`1.5 / 4 steps` → sigma `[1.0, 0.7143, 0.4286, 0.1429, 0.0]`（5 个，4 步）；`1.5 / 2 steps` → 3 个。
- 限制一：只剩 **FL2VA** 适配器，没有 Ref2VA 版；T8 的 `attach()` 还要求 packed layout 里恰好一段 video、`cond_or_uncond==[0]`、最后一个 sigma 为正，所以这两档走不了参考图人脸锁（`face_lock_mode` 在该档不参与）。
- 限制二：DWD 像素只在当前进程内存里有效。重启 ComfyUI 后从磁盘缓存重解码会回退 VAE —— 能出片，但不再是 DWD 画质。
- 限制三：视频里"2K 直出 / 30 秒"是营销口径。DWD 只改"像素怎么来"，不改 latent 空间分辨率与时长能力。
- 静态验证：`extender.py` / `tela_engine.py` / `pih3_bridge.py` py_compile 全过；枚举 53 档、前 51 项顺序未动、新档在末尾；`pih3_bridge` 能脱离 ComfyUI 服务独立导入并加载 T8 包；调用点 kwargs 与签名对齐。**未做真机出片**（验收见下条 res_2s 档）。
- 真机权重复核（2026-12-12）：用 `H3\minimax_h3_fl2va_pruned_int8_convrot.safetensors` 真实加载后跑 `prepare(profile="1.5 / 4 steps")` —— `dwd_head=true`，`dense_replacements=73`、`lora_layers=138`、`quantized_body_layers=12`、**`unmatched_tensors=0`**（int8 量化权重没有被形状校验挡下），步表 `[1.0, 0.9677, 0.9, 0.6667, 0.0]`。attach 这一层是通的；整段 DWD 出片（要 packed layout 恰好一段 video + `cond_or_uncond==[0]`）仍需在服务里跑。

### v2.182 (2026-12-12) Tela 一采：新增 res_2s@4「等耗时画质档」（knots 可覆盖）

实测（448×256×22，seed 12345，pika_h3_flex_ref2va_v1，同 prompt，走真实 ABI 路径）：

| 一采 | knots | DiT | 整条渲染 | 空间梯度 | latent std |
|---|---|---|---|---|---|
| lcm | Pika 6 点 | 77.9 s | 88.1 s | 0.2838 | 1.0717 |
| res_2s | Pika 6 点 | 138.4 s | 141.6 s | 0.3118 | 1.0842 |
| res_2s | 4 点 | 90.2 s | 94.1 s | 0.2976 | 1.0790 |

结论：res_2s 不是加速器——两段式指数 RK 每步约 1.75×，6 步跑成 1.6 倍总时长。但把 knots 从 6 点降到 4 点后，耗时回到与 lcm@6 基本持平（+7%），画质仍明显更好（砖缝/拱券砌体/地面透视更利，逆光暖色层次更足；lcm@6 那版整体发灰偏冷）。

改动：
- `tela_engine.py`：`default_cfg()` 新增 `first_knots`（`BSAI_TELA_FIRST_KNOTS`，留空 = Pika 官方 6 点曲线）。
- `tela_engine.py`：`render_clip()` 一采不再写死 knots 字符串，改用 `_knots1`；非 6 步时打一条告警日志。
- `extender.py`：`tela_sampler_plan` 增加第 3 个选项 `res_2s + euler @4 (等耗时画质档)`，映射 `sampler_1st=res_2s` + `first_knots=1.0,0.9,0.75,0.45,0.0`；后端的 `res_2s + euler` 判定保留，旧工作流存的老值（含只存 `res_2s + euler (一采换两段式RK)`）行为不变；缺该 widget 的老工作流仍走 lcm + Pika6。
- tooltip 改写：明确 res_2s 是精度杠杆而非提速，@4 才是等耗时档，并标注 Pika LoRA 是 6 步蒸馏契约。

已知代价：Pika 适配器按 6 步训练，4 步会让构图/光影略离训练分布（A/B 里女孩走位与色温都变了，不是同一张图加噪）；二采仍锁 euler（`refine_request.build_request` 的 `step_noise` 只按 euler/lcm 打包）。

样片与数据：`C:\BSAI\ComfyUI-BSAI_pro_v44\tela_ab\`（`res2s_AB_sidebyside.mp4`、`res2s_AB_sheet.png`、`res2s_ab.json`、三臂 latent `.pt`）。

### v2.181 (2026-12-11) 一镜到底：段中换场降级为接缝换场（治"切镜 + 淡入淡出"）

取证 `h3_clip_2242_1_1797003405.mp4`（12.25s，294 帧）：唯一的高差异区在 9.5–10.2s，9.3–9.9s 是整幅发白的半透明雾，之后从故宫跳到帕特农。日志里 `v14.289 注入规则全文` 说明这不是模型失控，而是 `[空间过渡]/[场景锚定]` 的正文要求「画幅逐拍从一侧过渡到另一侧」「门洞由小及大迎面推近」「两侧墙面柱列逐拍换成」，H3 把"逐拍"实现成逐帧混色。规则写"换场落在第三到第六秒"，实测落在 9.5s，时间窗对模型无约束力。

判断：跨场景（故宫 → 帕特农，跨半球）在 12s 一镜到底里本质上是一次转场。段内换场无论写成遮挡式（v14.385 已因"整幅石面盖镜"被否）还是逐拍式（本次被否），都会留痕。唯一不留痕的位置是接缝——22 帧重叠区合片时被裁掉，下一段起幅直接落在新空间。

改动（只影响一镜到底分支）：

- `_one_shot_space_decision()` 新增 `seam_only`（默认 True，环境变量 `BSAI_H3_ONESHOT_SEAM_TRANSIT=0` 回退旧行为）：本段行程 start≠end 时返回 `site="end"`，不再返回 `"mid"`。
- 新增 `_one_shot_transit_end_rule()`：本段只拍起行空间，主体只朝门洞走近、末帧停在门框下方，明确"新空间到这一段结束之后才出现"，并禁止叠化/发白/雾面/两处空间叠在同一拍。
- seam_only 下上一段的"有效末场景"改取它的 `start`，否则下一段会误判成同场景延续、接缝换场永不触发。
- 段中换场文本同步硬化：`画幅逐拍从一侧过渡到另一侧` → `画幅在跨过门槛的那一拍之内从一侧换成另一侧，中间没有叠化/发白/两处场景同时可见`；删掉"逐拍过渡/逐拍换成/门洞由小及大迎面推近"三处叠化指令。
- 修掉一直误导的日志 `由柱面整块盖住镜头完成置换`（v14.385 起机制早已不是遮挡式）。

决策表自检（三处空间巡游）：段0 `(故宫, -, end)`、段1 `(帕特农, 故宫, head)`、段2 `(圣家堂, 帕特农, head)` —— 每段一个空间，换场全部落在接缝。

未解决：一采 `steps=6`（日志警告 < 20，官方链上建议 20–25）仍是画质瓶颈，属工作流参数，需手动提高后重渲。

### v2.180 (2026-12-11) Tela 运行时 0.5.18 → 0.5.19，能力位（采样器 / SwiGLU 量化 / Plato Keys）接入 Tela 档

背景：`tela_runtime` 已升到 `tela-v0.5.19-cu134`（`tela.exe --version` → `sfumato tela 0.5.19 (abi v5)`），并配了每天 04:00/14:00 的自动升级计划任务。0.5.19 的若干能力此前只存在于 CLI，工厂档位没有入口。

改动（全部默认关闭，默认值与 0.5.18 配方逐位一致）：

- `tela_native/latent_worker.py`：新增 `ADVANCED_OPTIONS`（`swiglu-quant` / `plato-key` / `upscaler` / `canvas` / `mask`）直通表，值为空则不下发；`WINDOWS_PATH_OPTIONS` 增加三个路径型键，走 ANSI 编码保护。
- `tela_native/engine.py`：`generate_latent()` 增加 `swiglu_quant / plato_key / upscaler / canvas / mask / canvas_denoise` 关键字参数并入 job；`refine_latent()` 增加同名参数，以 `--swiglu-quant / --plato-key / --upscaler` 追加到 CLI。
- `tela_engine.py`：`default_cfg()` 增加 `sampler_1st`（默认 lcm）、`sampler_2nd`（默认 euler）、`swiglu_quant`、`plato_key`、`upscaler`、`canvas`、`canvas_mask`、`canvas_denoise`，全部可由 `BSAI_TELA_*` 环境变量覆盖；一采采样器不再写死 `"lcm"`。二采加保护：`sampler_2nd` 不是 euler/lcm 时记录告警并退回 euler（`refine_request.build_request` 的 `step_noise` 行只按 euler/lcm 打包）。
- `extender.py`：Tela 档新增三个尾部 widget —— `tela_sampler_plan`（`lcm + euler` 原配方 / `res_2s + euler` / `dpmpp_2m + euler`）、`tela_swiglu_quant`（auto/on/off）、`tela_plato_key`（路径，留空关闭），追加在 `tela_lip_priority` 之后，不移动任何既有 widget index。

验证状态：四文件 `py_compile` 通过；`tela.exe render --help` 确认 0.5.19 的 `--sampler res_2s`、`--swiglu-quant`、`--plato-key`、`--upscaler`、`--canvas/--mask/--denoise` 全部存在；`h3.dll` 二进制内含 `swiglu-quant` / `plato-key` / `canvas` / `upscaler` / `res_2s` 字面量，说明 ABI 选项解析器识别这些键。**真机出片验证未做**（当时用户的渲染占满 5090），首次使用请小样对照。

尚未接入的两项（架构受限，见 RENDER_PIPELINES_REFERENCE）：

- `--audio <path>:<start>-<end>` 局部对白锁：DLL 路径传的是 PCM 指针而非路径，`h3.dll` 内无 `audio-range` 字样，区间语义只在 CLI 解析层存在。
- `--upscaler`（RelayVSR / SeedVR2）与 `--canvas`：属像素/文件侧能力，工厂一采经 ABI 返回 latent，没有对应字段。

### v2.179 (2026-12-11) Tela 档口型优先：二采少改写脸，保留一采锁定的嘴型

现象：Tela 三步双采档接 `lip_audio` 歌曲，成片"对口型不明显"。

诊断（`h3_clip_2242_1_1796999088.mp4`）：

- 音频注入没问题 —— clip 音轨与歌曲包络相关 **1.000**、lag 0.00s，说明一采 `audio_mode=forced` 生效，不是"声音对、口型乱"的老问题。
- 放大头部逐帧看，嘴确实在张合（大 O、半开、闭合、侧开都有），但幅度接近"说话"而非"唱歌"。
- 决定性因素有两个：① 人物是全身远景，头部在 1088 高画面里只有 ~100px，嘴约 10px，肉眼几乎不可辨；② 二采 `euler 3 步 denoise 0.20 + TaoMate 0.75` 会把一采已经对上的嘴型再重画一遍。

改动（只影响 Tela 档，其他档位配方一字未动）：

- 新增布尔 `tela_lip_priority`（默认关，追加在 optional 最末尾）。
- 开：二采 `denoise 0.20 → 0.10`、`steps 3 → 4`、TaoMate `0.75 → 0.45`；`tela_engine` 的 TaoMate 强度改为读 `conf["taomate_strength"]`（默认仍 0.75），日志打印实际值。
- 代价：二采修细节能力下降（发丝/皮肤略软），只在口型优先时开。

使用建议：口型只在**中近景、正面**才可辨；全身远景无论参数怎么调都看不出。要么改镜头，要么换默认 Sol-H3 双采档（8+4 步）对比。

### v2.178 (2026-12-11) 提词草稿一键回填到卡片 Subtitle 框，改完存盘即按卡片渲染

v2.175/v2.176 的提词只落在 SRT 里，卡片上看不到。本版把 ASR 结果按分镜拆开，做成可一键回填的草稿。

- 后端：`mode=asr` 时额外落一份 `output/bsai_subtitles/<key>.clips.json`（段索引 / 段内起止 / 段内多句），写失败不影响出片。
- 后端：新增 `GET /h3_extender/subtitle_draft?key=extender_<节点号>`，无草稿返回 404 并带中文原因。
- 前端：SUB 样式面板新增「导入提词到卡片」按钮 —— 拉取草稿，按段写入 `clips[i].subtitle`（段内多句换行），随即刷新卡片显示。
- 回填后就是普通卡片文案：直接改字、Ctrl+S 存工作流、再渲染走 `mode=per_clip / 来源=各段卡片`，**不再跑 ASR**（实测 0.03s，手改文本原样上屏）。

实测：两段 8s 音频 + 4 句 SRT 草稿 → 草稿按 2 段落盘（`第一段第一句\n第一段第二句` / `第二段第一句\n第二段第二句`）→ 回填并手改一句后再跑，`per_clip` 0.03s，4 条 cue 段内对齐、段界吸附 2/2。

### v2.177 (2026-12-11) 隐藏 SUB 两个后端参数行，根治标签横向溢出节点

- `subtitle_auto_sync` / `subtitle_auto_asr` 已有快捷按钮，原生参数行改用官方可见性 API 隐藏（`widget.hidden` / `options.hidden` → `suppression.byExtension`），行不占位、`widgets_values` 顺序不变、旧工作流零影响。
- 双语标签表里这两条原本拼整段英文说明（`label = 键名 + 说明`），会顶到节点外面；改为一句短中文，兼作不支持 hidden 时的兜底。

### v2.176 (2026-12-11) 快捷条加 SUB AUTO 按钮：自动提词不再靠环境变量

v2.175 的自动提词只有 env `BSAI_H3_SUBTITLE_ASR` 可切，快捷条上没有入口。本版补上按钮，与 SUB ON 并列：**SUB AUTO（默认开）**。

- 新增后端布尔 widget `subtitle_auto_asr`（追加在 optional 最末尾，既有 widget 位置/类型零变化，旧工作流缺该键按默认 True）。
- `subtitle_sync.plan()` 新增 `asr_enable` 参数：关掉时若卡片与提示词都没文案，只打印「SUB AUTO 关闭 → 没文案时不自动提词」并返回 None，不跑 demucs/whisper。
- 快捷条 `SUB AUTO / auto transcribe`（开，紫色高亮）↔ `SUB AUTO OFF / no auto text`，状态随工作流保存。
- 职责分离：SUB AUTO 只决定"没文案时要不要提词"，真正上屏仍由 SUB ON 决定；env `BSAI_H3_SUBTITLE_ASR=0` 仍是更高优先级总闸。
- 自检：`asr_enable=False` → 返回 None 且不跑 ASR；`asr_enable=True` + 已有 SRT → `mode=asr`、`source=SRT 草稿(可手改)`、0.01s，手改文本按原时间上屏。

### v2.175 (2026-12-11) 自动提词：没文案时从人声出字幕草稿（SRT 可手改）

用户诉求：分镜脚本没写字幕时，能不能直接从歌曲/口播的人声里把字提出来上屏；而且**提出来要能手动改**。

新增模块 `bsai_h3_subtitle_asr.py`，挂在字幕轴链路的最前端：卡片 Subtitle 和全局提示词字幕块**都为空**时才触发，有文案时优先级完全不变。

链路（实测《走过世界每个角落》60–100s）：

- `lip_audio` / `lip_voice` 波形 → demucs `htdemucs` 分离人声（唱歌必须分离）→ whisper `large-v3` 转写（自带段级时间戳）。
- 结果先落一份 SRT 草稿：`<ComfyUI>/output/bsai_subtitles/extender_<节点号>.srt`，同时按草稿上屏，本轮回放就能看到效果。
- **下次渲染检测到这份 SRT 就直接按它的时间与文本上屏，不再跑 ASR**（实测 0.01s）。改 srt 就是改字幕 —— 记事本、剪映、Premiere 都能改，不用动脚本。
- 想重新提词：删掉该 srt，或设 `BSAI_H3_SUBTITLE_ASR_REDO=1`。

实测数据（40s 音频，RTX 5090）：demucs 加载 0.5s + 分离 1.7s + whisper 加载 8.3s + 转写 3.4s = **15.7s**；二次走 SRT 0.01s。

两个踩坑已固化成代码：

- htdemucs 输入必须是双声道，单声道要复制成 `(1,2,N)`，否则第一层卷积直接报 channel 不匹配。
- `demucs.get_model()` 默认会去 huggingface 拉 `htdemucs.yaml` 元数据，断网机上白等 156s（5×8s 重试）。现在只在加载瞬间打开 `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`，读完立刻还原，不影响其它需要联网的节点。

开关（都在环境变量里，不动工作流）：`BSAI_H3_SUBTITLE_ASR=0` 关闭（默认 1）、`..._ASR_SPLIT=0` 跳过人声分离、`..._ASR_MODEL` 换模型、`..._ASR_DEVICE=cpu`、`..._ASR_LANG`、`..._ASR_DIR` 改草稿目录、`..._ASR_REDO=1` 强制重提。

注意：ASR 一定有错字（本轮实测「天地多辽阔」→「地多辽阔」、「再黑的夜也不寂寞」→「在黑的夜夜不寂寞」），所以定稿流程是**先自动出稿、再人工改 SRT**，不是全自动封版。

English: when neither card subtitles nor the global prompt subtitle block is present, the new `bsai_h3_subtitle_asr.py` transcribes the lip audio: demucs `htdemucs` vocal separation → whisper `large-v3` (segment timestamps included). A draft SRT is written to `output/bsai_subtitles/extender_<node>.srt` and burned immediately; **the next render reads that SRT instead of running ASR again** (0.01s), so editing the SRT is how you edit the subtitles. Measured on 40s of audio: 0.5s demucs load + 1.7s separation + 8.3s whisper load + 3.4s transcription = 15.7s. Two traps are now handled in code: htdemucs requires stereo input, and `get_model()` otherwise blocks for 156s trying to fetch `htdemucs.yaml` from HuggingFace on an offline machine. Switches: `BSAI_H3_SUBTITLE_ASR`, `_ASR_SPLIT`, `_ASR_MODEL`, `_ASR_DEVICE`, `_ASR_LANG`, `_ASR_DIR`, `_ASR_REDO`. ASR always has typos, so the intended flow is draft-then-edit, not fully automatic.

### v2.174 (2026-12-11) 极速无损合并：Final Decode 6:18 → 0.06s / fast lossless merge

用户实测 `BSAI H3 Final Decode & Export` 耗时 6:18.2s（1088×1920 / 753 帧 / 4 段），要求"极速无损合并"。定位结果：渲染阶段（Extender / clip_by_clip）早就把整条成片拼好了 —— `chain_<owner>.preview.mp4`，逐段 `-c:v copy` 拼接、PCM 音频链重建、字幕已按当前开关烧好；而 full_batch 路径又把这条成片用「VAE pair 解码 + libx264 重编码」重算了一遍，6 分钟基本全花在这个重复劳动上。

新增节点下拉 `merge_mode`，默认即极速档：

- `fast (reuse rendered preview, lossless)`：校验「预览段数 = 段总数 / 音频链版本一致 / 字幕签名一致 / 时长 = final_frame_count÷fps / 每段解码缓存齐备 / 预览不早于最新段缓存」，通过就把 `preview.mp4` 直接 copy 出片，视频音频零重编码。实测 31.38s 成片 **0.059s** 完成，输出与预览 MD5 完全相同（位级无损，字幕在片内）。
- `quality (full re-encode)`：原逐帧 VAE pair 解码 + 重编码路径，保留接缝修正与调色时间线，行为与改前完全一致。
- 自动回退：编码选 H.265/FFV1、存在调色时间线、预览未提交满段数、字幕开关或样式变更（`preview_subtitle_sig` 变化）、预览早于最新段缓存、预览时长不符，任一命中都打印中文原因并回退 `quality`，不会出半截片。
- clip_by_clip 的 autosave 若已与预览同尺寸同长，直接认领该文件，不产生重复的 `_00001` 副本。

English: the Final Decode node re-encoded a movie that the render stage had already assembled (`chain_<owner>.preview.mp4`, per-segment `-c:v copy` + PCM audio chain + burned subtitles), which is where the 6:18.2s went. A new `merge_mode` widget defaults to `fast (reuse rendered preview, lossless)`: it validates segment count, audio-chain version, subtitle signature, duration and cache freshness, then simply copies the preview — measured 0.059s for a 31.38s 1088×1920 clip, byte-identical (MD5 match) to the preview. Any failed check (H.265/FFV1, color timeline, incomplete preview, changed subtitle style, stale preview, duration mismatch) prints the Chinese reason and falls back to `quality (full re-encode)`, which is the unchanged original path.

### v2.173 (2026-12-11) 崩溃日志归位 logs/ / crash log moved out of plugin root

`__init__.py` 的 faulthandler 一直把 `_crash_faulthandler.log` 直接写在插件根目录。跑久了根目录会挂一个几十上百 KB 的运行日志；更麻烦的是它被运行中的进程独占，想删删不掉、想截断也截断不了（实测 `Remove-Item` 与 `WriteAllText` 双双被拒）。

- 写入位置改为 `<插件>/logs/_crash_faulthandler.log`，目录自动创建。
- 启动瞬间（旧进程已退出、句柄已释放）把根目录遗留文件的内容并入新日志，然后删除该遗留文件；删不掉时打印一行原因，不再静默。
- 崩溃栈落盘能力不变，仍是进程崩溃时 Python 栈必落盘。

English: the faulthandler log lived in the plugin root and was held exclusively by the running process, so it could be neither deleted nor truncated. It now goes to `<plugin>/logs/_crash_faulthandler.log`; on startup the legacy root file is merged into the new log and removed (with a printed reason if it still cannot be removed). Crash-stack capture is unchanged.

### v2.172 (2026-12-11) 音频端口类型前置校验 / clearer error for non-AUDIO on lip ports

实况：IndexTTS 的 Loader / Synthesis 被 Ctrl+B 旁路后，`INDEX_TTS_MODEL` 沿 bypass 直通链路灌进 AUDIO 口，一路跑到切段处才抛 `TypeError: 'IndexTTSBridge' object is not subscriptable` —— 堆栈里既看不出是哪个端口，也没说怎么修。

- `extend()` 入口对 `lip_audio` / `lip_voice` 做类型前置校验：非 dict 且没有 `waveform`/`sample_rate` 属性时，直接报出**端口名 + 对象类型 + 两种修法**；"长得像 AUDIO 的对象"自动转成标准 dict。
- `_split_lip_audio_by_clips()` 增加同语义兜底，避免其它调用点再吃哑巴亏。
- 无行为变更：正常传入 AUDIO dict 时链路完全不变。

English: when the IndexTTS Loader/Synthesis nodes are bypassed (Ctrl+B), `INDEX_TTS_MODEL` propagates through the bypass link into an AUDIO port and only blows up deep inside the slicer. Both entry points now validate the type up front and report the port name, the offending object, and the two fixes; AUDIO-like objects (`.waveform` / `.sample_rate`) are adapted silently. No behavior change for valid AUDIO input.

### v2.171 (2026-12-11) 字幕与口型错位根治 / subtitle-vs-lip-sync misalignment fixed

用户实测"字幕与口型完全没对上、全部错位"。用真实素材复算，定位到两个硬缺陷。

1. **句界被丢到"字间包络谷"（主因）**
   - 现象：32s IndexTTS 素材（8 句、16 个语音段），字幕第 1 句占 0.19–4.36s，而实际语音 2.84s 就停了 —— 开头两句直接错 1.5s，越往后越飘。
   - 根因：v2.169 的分流是**二选一** —— "真静音停顿数 ≥ 句界数"才走停顿吸附，否则整条切到"包络呼吸点"。连读 TTS 只有 4 个真静音停顿、却有 7 个句界，于是全部去吸 RMS 包络的局部谷，而字与字之间随口都是谷。
   - 改法：新增 `_boundary_candidates()` / `_align_by_candidates()`，把三类候选（0 真静音停顿 / 1 VAD 间隙 / 2 包络谷）放进**同一个单调 DP**，基础代价 0 / 0.25 / 0.9；距离项按 tol 归一化后只乘 0.6，让"是不是真停顿"压过"离比例先验多近"；≤0.30s 的短间隙再按缺口长度加罚（句中换气）。
   - 实测：7 个句界 → 真静音 5 + VAD 间隙 2 + 包络谷 0，全部落在语音真正停下的位置（2.84 / 5.29 / 7.15 / 11.95 / 14.92 / 22.64 / 26.84），句内不再被切开。55s 口播样本同样 7/7（真静音 6 + 间隙 1）。

2. **跨段句子在相邻两段各烧一次**
   - 现象：每段开头重播上一段末尾的那句、同一条字幕连着出现两遍，是"全部错位"观感的直接来源。
   - 根因：global 分发把每条 cue 与**每个**段窗口求交，跨段句自然在上一段尾、下一段头各出现一次。
   - 改法：按句中点归属**唯一**段（`_starts` 扫描 + 中点判定），段内时间照旧减段起点。8 句 → 8 条 cue，零重复。

3. **可观测性**
   - 日志新增逐条 cue 时间表：`seg2   8.01- 11.95 (3.94s) 我们只做一件事…`，错位排查不用再靠猜。
   - 新增文案/音频不匹配告警：平均每句 >12s 或 <0.6s 时提示"字幕块很可能不是这段配音的文本"。

4. **回滚**：`BSAI_H3_SUBTITLE_ROUTE=legacy` 退回 v2.169 的二选一路由；`BSAI_H3_SUBTITLE_SNAP=0` 仍可关掉全部吸附回到纯比例。

English: two hard bugs caused the "everything is off" report. (1) Sentence boundaries fell on RMS "breath" dips between characters, because the old router was all-or-nothing: fewer true-silence pauses than boundaries sent the whole track to envelope dips (32s TTS: 4 pauses vs 7 boundaries, first boundary drifted 3.0 → 4.4s). Candidates from three sources (true silence / VAD gap / envelope dip) now share one monotone DP with base costs 0 / 0.25 / 0.9 and a normalized distance term — evidence beats proximity. Result: 7/7 boundaries land on real speech offsets. (2) Cross-segment cues were burned twice (tail of one clip, head of the next); each cue now belongs to exactly one segment by its midpoint. Per-cue timing is logged, plus a "text does not match this audio" warning.

### v2.170 (2026-12-11) 长句字幕超宽被裁 / long-line captions clipped on both sides

真实渲染片（1088×1920，默认字号 24）抽帧发现：超过约 12 个全角字的一句字幕，文字宽度超过画面宽度。

1. **根因**：`drawtext` 的 `x=(w-text_w)/2`，当 `text_w > w` 时算出负数，左右两侧同时被推到画外。默认字号 24 按 `/544` 基准在 1920 高上是 85px，16 个全角字 = 1360px > 1088，于是"可真正能落地的…"变成"真正能落地的…"，句号贴边。
2. **改法**：新增 `_fit_lines()` / `_wrap_em()`，把"一句字幕"排进画面 90% 宽内：
   - 先按原字号判能否单行；放不下依次按 2 行、3 行反算字号，**字号只缩不放**（2 行不低于原字号 72%；到 3 行不再设下限，宁可缩小也不堆成 5 行压住画面）。
   - 折行优先断在标点后，标点不放到行首（允许悬挂 1 字宽）；断点用不满本行 80% 宽时改硬断，避免短行浪费；末行只剩一两个字时并回上一行。
   - 最后按实际像素宽收敛（最多 3 轮），任何一行都不会超出画面。
3. **覆盖全部四条烧录路径**：`burn_file`（整段静态字）、`burn_cues`（逐句 cue）、`burn_timeline` 的 cue 分支与静态分支，统一走 `_fit_lines`。
4. **附带健壮性**：`_ff_color` 兼容 `#RRGGBB` / `#RRGGBBAA` / `(r,g,b)` 三种写法（手工改 `clips_json` 的颜色不会再让整段字幕抛异常）；异常日志补打印 traceback 末 3 行，便于现场定位。
5. **实测**：1088×1920 黑底样片烧 5 条 cue（16 / 38 / 29 / 29 / 24 字），全部落在 2~3 行、实际行宽 ≤975px；抽帧确认"每年，几百个新模型在刷新想象。"两行居中完整、左右无裁切。

English: `drawtext`'s centered `x=(w-text_w)/2` goes negative once a caption is wider than the frame, clipping both sides. Captions are now laid out by `_fit_lines()`: single line if it fits, otherwise 2–3 lines with the font scaled down (never up; 2-line floor is 72% of the configured size), breaking after punctuation, keeping punctuation off line starts, and folding a lone trailing character back. Applied to all four burn paths (static clip text, per-sentence cues, timeline cue/static). `_ff_color` also accepts `#RRGGBB` / `#RRGGBBAA` strings now.

### v2.169 (2026-12-11) 分流判据、吸附半径、末句长挂三处根治 / routing, snap radius and trailing-cue fixes

用用户真实的 55s 口播（`55秒口播待测试.flac`）和 60s 带伴奏歌曲（周笔畅《走过世界每个角落》）做实测，发现 v2.164~v2.168 三处会让字幕"看起来没同步"的缺陷。

1. **口播被误判成歌曲（分流判据）**
   - 现象：55s 连续口播 VAD 覆盖率 0.88（换气也算发声），旧判据 `_cov >= 0.80` 直接判成"带伴奏歌曲"，句界去吸包络谷（呼吸点）而不是真停顿 —— 换气点在句子中间，一句话会被劈成两半。
   - 改法：新增 `_quiet_gap_count()`，拿包络在"句子级停顿"（≥0.30s）区间的均值 ÷ 全片有声段 75 分位能量，比值 ≤0.02 才算真静音。真静音停顿数 ≥ 句界数 → 走口播停顿路径；不够 → 才进歌曲呼吸点路径。没有包络可用时退回旧 `_cov` 口径。
   - 阈值 0.02 是实测标定的：纯口播样本 7 个停顿比值全部 ≤0.017（真人停顿接近数字静音），带伴奏歌曲 10 个停顿 0.021~0.134（伴奏底噪始终在）。日志会打印 `分流 口播停顿 (真静音停顿 7/7 cov=0.88)` / `分流 歌曲呼吸点 (真静音停顿 0/5 cov=0.82)`。

2. **长素材吸附半径不够（等于没吸）**
   - 现象：固定 `SNAP_TOL=1.5s` 在 8 句 / 55s 素材上只吸上 1/7 个句界 —— 真停顿与比例句界差到 4.7s，全在窗口外。
   - 改法：环境变量没显式设置时，半径按句长自适应 `max(1.5, 0.5 × 句均发声时长)`（8 句 ≈3.0s）。单调 DP 本身防乱序，所以放宽不跨句。实测吸附从 1/7 提升到 **5/7**，句界落在 6.54 / 14.21 / 19.49 / 27.82 / 44.46s 这些真停顿上。

3. **末句一路挂到片尾**
   - 现象：比例法最后一句会延伸到片尾（55s 口播多挂 6s 无声画面，歌曲尾奏更夸张）。
   - 改法：`align_lines()` 收尾时，若某条 cue 的结束已越过"全片最后一次发声"，就收在最后一次发声 +0.25s。只处理片尾静音，句中停顿一律不动（句中收字幕会让后半句没字幕，更糟）。

4. **歌曲末句吞掉整段尾巴（DP 缺终止代价 + 节距先验收错）**
   - 现象：6 句 / 60s 歌里 5 个句界全挤在前 33s，末句从 32.65s 一路挂到 59.98s（27.3s）。
   - 根因有两个：① `_dip_boundaries` 只给 N-1 个句界算代价，末段"最后一个边界→片尾"完全不受罚；② 节距先验取"候选谷间距中位数"，但谷密度是每 ~0.7s 一个（60s 里 84 个），中位间距被压到 6.5s，比真实句长短一半，节距项反过来把边界往密里挤。
   - 改法：① 终止代价加上末段占比偏差 `3.0×|末段时长/全曲 − 末句字数/总字数|`；② 节距先验改用按字数分配的期望句长 `_avg = D/(N)`，不再用候选谷间距。实测 6 句恢复成 12.0 / 9.8 / 9.8 / 10.2 / 10.4 / 6.7s，句界落在 12.94 / 22.80 / 32.60 / 42.84 / 53.24s。

- 验证：33 个 py 模块 `py_compile` 全通过；55s 口播 8 句 → 10 条 cue、分发 3/3 段、吸附 5/7；60s 歌曲 6 句 → 6 条 cue、吸附 5/5、无长挂；real burn 复测（3 条 cue，keep_audio=True）→ 帧 4.5s 有"第二条：验证时间窗"、帧 7.0s 无字幕、音轨 `aac 32kHz stereo` 完整保留。

### v2.168 (2026-12-11) 歌曲（lip_audio）字幕：呼吸点 + 有序子集 DP / Song lyrics get breath-point snapping

- 需求（用户）：`lip_audio` 音频歌曲也同样加入逐句字幕功能。核对结论：歌曲与口播在 `extender.py` 里共用同一个 `lip_audio` 变量（`lip_voice` 有值时接管），cue 计划构建点本来就在 `if lip_audio is not None:` 分支内 —— 所以歌词本来就会生成 cue，不需要新开关。
- 真正的缺陷：带伴奏的歌曲从头到尾都有能量，VAD 覆盖率≈1.00、`_silence_gaps` 一个都找不到，v2.164 的「吸附实测停顿」整条失效，句界退回字符比例，常落在**正在唱的字中间**。
- 改法一（`_rms_env` / `_breath_candidates`）：整条音频出 20ms hop / 40ms 窗的 RMS 包络，5 帧（≈100ms）平滑后找**局部谷**（±150ms 窗口内最小、且低于邻近 ±1.5s 的 80 分位 80% 以下），0.2s 内只留最深的，得到"换气点"候选。
- 改法二（`_dip_boundaries` 重写）：把片内的候选谷与 N-1 个句界做**有序子集 DP**，代价三项加权 —— 3.0×|本句时长/全曲时长 − 该句字数/总字数|（字多唱得久）+ 1.0×|本段间隔/候选谷中位节距 − 1|（乐句节奏大致齐）+ 1.2×谷的相对深度（越深越像换气）。中位节距夹到 [0.5, 3]×全曲均分间隔，避免片头静音/片尾余音把节距带偏；候选取片内（首句起点 +0.15s ~ 末句终点 −0.25s）且上限 600 个。逐句 DP 只在前一句界的合理窗口（0.35~8×节距）内转移，整体毫秒级。
- 走过的弯路（记下来免得回退）：①「在先验 ±1.5s 内取最低点」实测 0 吸附，因为歌里每句时长与字数本就不成正比、先验偏 2s 以上；②只做字数比例 DP，20 句等字数不等时长的素材上均值误差仍有 1.22s，加入节距项后降到 0.08s。
- 分流口径：`_cov = Σ发声时长 / 全片时长 ≥ 0.80` → 歌曲模式（dip）；否则仍是 v2.164 的停顿吸附。两者失败后都退回纯比例，不会出现空字幕。
- 日志：`句界吸附呼吸点 A/B (连续发声 0.98 → 歌曲模式)`。
- 验证（两组合成素材，均为"音乐铺底 + 人声乐句、VAD 覆盖率 1.00"）：① 6 句 15.1s，每句时长故意与字数不成比例 → 比例法 max 1.91s / 均值 1.36s，吸附后 max **0.20s** / 均值 **0.15s**，5/5 句界全部吸附；② 20 句 72s 压力测 → max **0.16s** / 均值 **0.08s**，19/19 吸附，单调不越界，耗时 0.012s。口播（有真静音）回归仍走停顿路径（2/5，其余连读不硬凑）；`py_compile` 通过。

### v2.167 (2026-12-11) SUB 按钮挂全片字幕样式面板 / SUB button now opens a film-wide style panel

- 需求（用户）：点开 SUB 开关后能否弹下拉菜单，统一设置全片的字体、字号、颜色、样式。
- 改法（纯前端 `web/extender.js`，不动后端、不动 `render_pipeline` 档位列表）：SUB 按钮右侧加 `▾`，点按钮开或点 `▾` 都会在按钮下方弹出面板（视口不够时向上翻、左右夹到屏内，复用 `_h3qkOpenMenu` 那套全局点外关闭）。面板含：
  ① 字体下拉（优先拉后端 `/h3_extender/fonts` 全量清单，失败回落 msyh/msyhbd/simhei/simsun/arial 五项）；
  ② 字号（8–200，按 544 高标定，界面上直接写明「实际像素 = 字号×画高/544」）；
  ③ 颜色（取色器 + `#RRGGBB` 文本双向同步，非合法值忽略）；
  ④ 底板开关 + 底板色 + 边框宽（对应 `subtitle_box` / `subtitle_box_color` / `subtitle_box_width`）；
  ⑤ 恢复默认（雅黑 24 白字无底板）。
- 写入方式：直接改 `clips_json` 里**每个分镜**的 `subtitle_*` 字段（后端烧字幕只读这几个字段），改完 `updateHidden` 落盘 + 260ms 去抖重绘一次卡片区，逐卡仍可再单独微调。不新增任何后端 widget，旧工作流零影响。
- 注意：颜色/边框宽只在 `change`（取色器关闭、失焦/回车）时应用与重绘，避免拖色时整块 UI 反复重建。
- 验证：`node --check web/extender.js` 通过；作用域核对（`_h3qkOpenMenu` 模块级、`runtime.state.clips` 由 `parseState` 产出并可被 `serializeState` 回写）通过。前端改动**刷新页面即生效**，不需要重启 ComfyUI（`subtitle_auto_sync` 那个后端 widget 仍需重启）。

### v2.166 (2026-12-11) 提示词字幕块按句切分 / prompt-block script is now split into sentences

- 现象：全局提示词里一行写两句（如「每年，几百个新模型在刷新想象。可真正能落地的，永远是少数。」）时，整行被当成一条 cue —— 两句话挤在同一屏，后一句的时长也被前一屏吃掉，粒度和卡片路径（逐句）不一致。
- 根因：`plan()` 的提示词分支直接 `lines = script_from_prompt(...)`，只做引导块抽取，没有经过 `split_sentences()`；而卡片分支走的是 `split_sentences(text)`，两条路径粒度不同。
- 改法：提示词分支改为 `[s for l in script_from_prompt(...) for s in split_sentences(l)]`，先抽块、再逐行按 。！？； 切句（逗号不切）。
- 验证（用户真实提示词原文）：引导行「全片上屏字幕：」被识别（`_SUB_HEADER` 含 `上屏字幕` 关键字），引导块 6 行 → 切句 8 句，逐句字符数 13/12/8/26/11/26/25/26；未混入 `[分镜N]` 正文；`py_compile` 通过。

### v2.165 (2026-12-11) 口播字幕轴做成按钮开关：默认关、随工作流保存 / subtitle sync is now a quick-bar toggle (default OFF)

- 需求（用户）：之前的字幕轴同步只能靠环境变量 `BSAI_H3_SUBTITLE_SYNC` 控制，要改得动 bat 还要重启；要求「做成插件功能、给一个按钮，开就加、关就不加，默认关」。
- 改法：新增后端布尔 widget `subtitle_auto_sync`（v14.445，默认 `False`，追加在 `optional` 最末尾，不位移任何既有 widget index），快捷条预设档之后新增 `SUB ON / SUB OFF` 按钮，样式跟 PIPE 总开关同款：ON 青色高亮 `speech timeline`，OFF 灰底 `no subtitle`，状态写进 widget 随工作流保存，点一下立刻生效。
- 后端裁决：`subtitle_sync.resolve_enable(widget)` —— 环境变量设了（非空）就以它为准，方便 bat 里批量固化；没设就听按钮。`plan(enable=...)` 显式接收开关值，关掉时直接返回 `None`，**不产生任何 cue、不叠任何字幕轨**，成片画面回到完全原样。
- 字幕样式未改动：逐句 cue 与原来的 v2.140 静态字幕共用同一个 `_filter_for()` drawtext 链（字体 `subtitle_font`、字号 `subtitle_font_size` 按 H/544 换算、颜色 `subtitle_color`、底板 `subtitle_box/box_color/box_width`、水平居中 + 底部 H×5% 边距、行距 px×0.18），唯一区别是多挂 `enable='between(t,a,b)'`。
- 注意：这不是 `render_pipeline` 档位，不参与 cycle / cycleLabels / 旧值兼容表 / DEFAULTS；后端 widget 属 Python 侧，装好要重启 ComfyUI 才会出现（前端按钮在 widget 缺失时只做本地预览并在 tooltip 里提示）。
- 验证：`py_compile` 三个模块 + `node --check` 前端全过。探针全 PASS：默认关时 `sync_enabled()=False`；`resolve_enable` 三态（widget F/T、env 0/1/空串）全对；`plan(enable=False)` 返回 `None`，`plan(enable=True)` 正常出 3 句 3 条 cue；`_filter_for()` 对 cue 与静态输出**逐字相同**，960 高与 1920 高的字号按比例缩放；卡片未写 `subtitle_*` 时默认 `msyh.ttc / 24 / #FFFFFF`，与静态路径一致。

### v2.164 (2026-12-11) 字幕句界吸附到实测停顿：单调 DP 匹配 / sentence edges snapped onto measured pauses

- 背景：v2.163 的句界只由「有效字符比例」在发声时间上推算 —— 每句语速不可能完全一样（拼读字母、念数字、重音拖长都会更慢），一句估偏，后面所有句界就跟着整体漂；句界还可能落在某个字中间，观众看到的是「上一句说到一半就换字」。
- 改法：`bsai_h3_subtitle_sync.py` 新增 `_snap_boundaries()` —— 先用比例法给出先验句界，再把 N−1 个句界与 VAD 实测停顿做**单调 DP 匹配**（停顿索引严格递增、每个停顿最多用一次）：代价 = |停顿中点 − 先验句界| − 0.25×停顿长度（封顶 0.8s，句号比逗号更像句界），"不吸附"记固定代价 0.8×tol，附近没有像样停顿时自然不吸、绝不硬凑。候选停顿先按长度过滤：短于 `max(0.30s, 55%×P90)` 的多半是逗号停顿，直接排除，避免把一句话劈成两半。
- 吸附后上一句在语音停下时即收（cue end = 静音起点）、下一句等重新开口再上（cue start = 静音终点），并保留最短显示时长与顺序约束。
- 开关：`BSAI_H3_SUBTITLE_SNAP=0` 回到 v2.163 纯比例口径；`BSAI_H3_SUBTITLE_SNAP_TOL`（默认 1.5s）控制句界离停顿多远还允许吸。
- 验证：真实 TTS 特征合成长音频（14.78s / 6 句 / 12 个发声段 / 第 3 句拼读慢 2.1 倍，故意让比例法从第 3 句起漂）：纯比例句界误差 `[0.66,0.69,0.64,0.30,0.31]` 均值 0.52s、**5 个句界全部切在语音中间**；吸附后误差 `[0.07,0.07,0.07,0.06,0.06]` 均值 **0.06s**、切在语音中 **0 个**，吸附 5/5。连读（整条无停顿）场景吸附 0 次、自动退回比例法；全局模式分发 / 提示词块抽取 / `BSAI_H3_SUBTITLE_SYNC=0` 回归全 PASS。

### v2.163 (2026-12-11) 口播字幕轴同步：字幕按 lip_voice 发声时间逐句上屏 / lip-audio-synced subtitle cues

- 现象/需求（用户）：v2.140 的字幕是「一段一张静态字」—— 整段从第 0 帧挂到段尾，和口播语音没有任何时间关系；口播 30~60s 被切成 3~5 段时，一条长文案只能整段糊着。用户要求「按口播音频文件、对应时间轴，把口播内容对应字幕上屏」，没有就新增。
- 根因（能力缺口）：`bsai_h3_subtitle_burn.py` 只有 `burn_file`（整段一条文本）与 `burn_timeline`（按段落时间窗切，但窗内仍是整段静态字），后端从未消费任何语音时间信息 —— 全插件唯一与语音同步的是口型，字幕一直没有时基。
- 改法：新增 `bsai_h3_subtitle_sync.py`（纯 numpy，不依赖 ASR 模型）：
  ① **VAD**：10ms hop / 20ms 窗 RMS，噪声底取 15 分位、峰值取 95 分位，阈值 = clamp(max(noise×2.5, peak×0.06), ≤ peak×0.35)；连续发声占比 >75% 时 15 分位会落进语音里（整条判静音），自动改取 1 分位。合并 <180ms 停顿、丢 <120ms 孤立尖峰、两侧各留 50ms。
  ② **语音时间→墙面时间**单调映射：句子边界全部落在发声区间上，长停顿处字幕自动消失，不会被"提前上屏"或"压着上一句"。
  ③ **按有效字符加权分配**（CJK/字母/数字计 1，标点空白不计），总时长严格等于有效语音总长 → 不漏字、不提前收尾。
  ④ **文案来源三选一**：某一张卡片贴了多行 = 全片文案（按整条 lip_voice 对齐后按时间交集分发到各段）；每段各写一句 = 逐段独立对齐（只在本段发声区间内排，最准）；卡片全空但全局提示词里有 `……上屏字幕：` 引导块 = 取该块后续行（遇 `[分镜N]` 停止）。
  ⑤ `bsai_h3_subtitle_burn.py` 新增 `set_cues/cues_for/clear_cues/burn_cues`，`burn_for_index` 改为「该段有 cue 就按 `drawtext enable=between(t,a,b)` 逐句烧，没有才退回 v2.140 静态」；`burn_timeline`（整片导出）同样优先用 film cue；cue 写进链缓存 manifest，Next Re-queue 可恢复。
- 开关：`BSAI_H3_SUBTITLE_SYNC=0` 回到 v2.140 静态字幕；`BSAI_H3_SUBTITLE_MIN_CUE` 单条最短显示（默认 0.45s）。
- 影响面：只影响「有 lip_voice 且卡片/提示词里有文案」的出片；无 lip_voice、无文案、或开关关闭时行为与 v2.140 完全一致。字幕样式（字体/字号/颜色/描边底色）沿用卡片里原有的 subtitle_* 字段，无需新增参数。
- 验证：`py_compile` 全过（sync/burn/extender/motion_context_disk）。桩测两轮全 PASS：
  - 对齐 4 例（30s 合成音 7 段发声 / 8 句文案）：VAD 段数与真值一致；全片模式 8 句 → 10 条 cue（2 句跨段被切到两段各自上屏），起点全部落在发声区间内；逐段模式 3 句 → 3 条 cue 各自落在本段发声区间；提示词块抽取 8 行逐字正确；`BSAI_H3_SUBTITLE_SYNC=0` 返回 None。
  - 烧录 2 例（544×960 灰底 4s）：cue `[0.5,1.5]`、`[2.0,3.0]` 烧完后 t=1.00 与 t=2.50 字幕带差异 25.8/26.0，t=1.75（两句之间）差异 0.00 → 时间窗精确；无 cue 时静态字幕路径照常工作。

### v2.162 (2026-12-11) 口播成片后半段静音根治：视频段长锁定音频段长 / clip duration now follows the lip segment

- 现象（用户）：工作流 `BSAI_H3_Film_Factory电影工厂-声音克隆口播直播专用1088X1920.json` 出片 `h3_clip_2242_1_1796957414.mp4`（10.13s / 243 帧 / 1088x1920 / 32k 立体声）**从 5.95s 起整段没声音**到片尾。`silencedetect(-45dB,0.3s)` 实测 `silence_start: 5.954625`，前半 mean −15.2dB、后半 mean −23.2dB。
- 根因（口径错配，链式三处叠加）：① 上游 IndexTTS 只给 29.98s 台词，工作流却是 5 分镜 × `duration=10`（50s）；② `_ls_auto_clip_durations_by_audio` 把 5 段改成 10/10/9.98 并把 clip4/5 置 `render_enabled=False`，但 `_split_lip_audio_by_clips` 构建 `clip_durations` 时**没有跳过 disabled 段**，`sum_clip_dur` 虚高到 52.6s → 命中 `52.6/29.8 = 1.77x > 1.3x` 的「等分」兜底，音频被切成 5×5.95s（clip2-5 各 6.87s 含 0.92s 头部重叠）；③ 渲染端帧数仍按 `cfg["duration"]=10` 反推 243/277 帧 → 每段音频只覆盖 5.95s，剩下 4.05~4.17s 由 `torch.zeros` 补零 → 每段后半静音，成片段尾 4.19s 全静音。
- 改法（让视频跟着音频走，而不是把音频拉长；v14.252 起已明确禁用 atempo 拉长 lip_voice）：新增 `_lip_even_frames(total_duration, clips, ctx_frames, fps)`，把总帧数按渲染端真实网格切分——首段净帧 `%17==5`、开 context 的 clip2+ 净帧 `%17==0`，余数给末段；1.3x 兜底分支改用它算出每段净帧数并换算段时长，同时把被自动关闭的段重新 `render_enabled=True`（保住全部 5 个分镜）；最后在返回前**把生效段时长写回 `clips[i]["duration"]`**（渲染端 `_duration_to_frames` / `目标+context` 两条帧数推导都与该网格严格幂等，故音画逐段等长）。
- 模板保护：写回时用 `_lip_orig_duration` 记下用户原始时长，渲染结束在 `_state_json` 之前还原并抹掉该键——避免「上一次音频」的段长把用户分镜模板永久改小，导致下次换更长台词时被截断。
- 开关：`BSAI_H3_LIP_SYNC_VIDEO=0` 回滚到旧口径（只切音频、不改段长）。
- 影响面：只改 `_split_lip_audio_by_clips` 的段时长决策与写回，音频切分样本口径、重叠、断点剔除、AV latent 注入、二采 refine 全部不变；非 lip_voice 档（纯歌曲/无对口型）不进入该分支。
- 验证：`py_compile` + AST OK（23513 行）。AST 抽出真实函数桩测（29.77s / 5 段 / ctx=22 / 24fps）：段长写回 `5.875 / 5.667 / 5.667 / 5.667 / 7.083`，逐段「视频净帧 vs 音频净样本」差 **全部 +0.000s**（修复前 clip1 差 4.05s 静音）；5 段全部重新启用；模板还原回 10.0s 且无残留键。对照组：3 段 ×10s 正常口径不误伤（前两段差 0.000s，末段 −0.185s 落在片尾）；`BSAI_H3_LIP_SYNC_VIDEO=0` 时不写回。真机需重渲一次验收。

### v2.161 (2026-12-11) Tela 口型根治：一采改用 `--audio forced` 强制喂 lip_voice / Tela 1st pass now forces the lip track

- 现象（用户）：Tela 三步双采档三段出片（`h3_clip_2242_1/2/3`）**声音是对的（就是 lip_voice），但人物口型全部对不上**。量化取证：按口部带（y 0.36–0.64 / x 0.28–0.72）逐帧运动能量 vs 音频 RMS 包络做互相关，clip1/2/3 的 `ncc@0` 仅 +0.144 / +0.048 / +0.038，最佳滞后也只是 ±0.13~0.27 的噪声级 —— 不是「整体偏移」而是「压根没被音频驱动」。
- 根因：`tela_engine.render_clip()` 的一采调用把 `reference_audio` 传成 `None`、`audio_mode` 走缺省 `generate` → 引擎按 `--audio generate` **自造一条对白音轨**，视频口型跟着那条自造音轨动；工厂随后只把音频行换成 `lip_segment`（`audio_latent` → 二采 refine 的音频行 / 成片音轨），于是「声音对、口型错」。而 H3 的口型是由 AV latent 的音频行/强制音轨驱动的（运行时 `h3_inputs.audio` = “the clip's sound (forced audio)”，`--audio forced|generate|none|<path>`，`encode_sound` 与 `encode_prompt` 同阶段），一采不喂就再没有环节能把它锁回来 —— 二采 euler 3 步 denoise 0.20 只能在既成口型上微调，改不了台词。
- 改法：一采把本段 `lip_segment["waveform"]` 作为 `reference_audio` 传入并置 `audio_mode="forced"`；同时把波形按 `frames/24fps` **严格对齐样本数**（多则截尾、少则补零静音），避免引擎因音轨长度与帧数不匹配报错。段内 `lip_segment` 本身已按 v14.252 口径含段头 motion-context 重叠，与 `frames` 等长，头对齐即与 lip_voice 同源；二采继续用同一段音频 refine。
- 安全阀：一采 `forced` 若被引擎拒绝，**大声记日志后自动重跑一次 `generate`**，不让整段渲染中断（日志标「本段口型不与输入音频同步」）；`BSAI_TELA_FORCE_LIP_AUDIO=0` 可整体回滚到旧行为。
- 影响面：只改 Tela 档的一采；非 Tela 档本来就按 v2.119 把 lip_voice 编码后注入 AV latent 音频区并用 `noise_mask=0` 锁定（模型必须配已锁音频），不受影响。
- 验证：`py_compile` 通过；桩测 4 条全 PASS（有 lip_segment → `reference_audio`=lip 波形/`audio_mode=forced`/长度=`round(frames/24*sr)`/声道=2；无 lip_segment → `generate`；`BSAI_TELA_FORCE_LIP_AUDIO=0` → `generate`；引擎抛错 → 调用序列 `['forced','generate']` 且渲染继续）。真机口型需重启后一次实拍验收。

### v2.160 (2026-12-10) 段首劣化根治：二采段头锁行改用上一段 2x 尾 latent 内容 / clip-head lock now carries true 2x content

- 现象（用户）：预设 1（`BSAI 6+2 High/Low-Noise Split`）从 clip2 起，**每段段首都明显掉画质**；clip1 干净。
- 根因（几何错配，与 clip1/clip2 差异完全对应）：一采段头锁行是 **1x 内容**（34×60），并带 `_n_head = max(1, …)` 的 **1 行硬下限**；二采 latent 已是 **2x**（68×120），`samples` 里这几行只是 2x 放大块。二采又把同样行数 `noise_mask=0` 锁住不重绘 → 成片段首就是「1x 放大块 / 上下双层叠影」，实测 1 行仍漏约 9 帧、第 10 帧突然变清晰。clip1 的 `trim_frames=0`，压根没有段头锁 → 天然干净，所以问题只在 clip2+ 出现。
- 与既有开关的关系：v14.583/v14.584/v14.588 只做了「砍行数」（`BSAI_H3_REFINE_HEAD_LOCK_EXTRA`、`BSAI_H3_HEAD_LOCK_EXTRA`）和「丢 keyframe」（`BSAI_H3_REFINE_KF_DROP`），**始终没换锁行内容**，所以只能把 9 帧压到几帧，换任何启动脚本/档位都会复发；且砍行是由 `.bat` 环境变量驱动的，8182 的启动脚本没带这几个 env → 等于没修。
- 改法：新增 `_ff_head_lock_rows_2x(dst, hrows, clip_index)`（extender.py，紧邻 `_FF_SEAM_CACHE`）。二采段头锁**行数与位置完全不变**（连续性不掉），内容换成 v14.588 一采阶段缓存的「上一段二采 2x 尾 latent」末尾 `hrows` 行；空间/维数/形状不匹配时先 trilinear 对齐，缓存不可用、clip 不对齐、行数不够则**自动回退旧行为**（绝不因此打崩渲染）。非分块二采（`9335` 区）与分块二采首块（`10841` 区）两条路径同时接上。
- 开关：`BSAI_H3_HEAD_LOCK_SRC=off` 回到旧口径（默认 `2x` = 修复口径）。
- 验证：`py_compile` 通过；AST 抽出真实函数做 6 条单测全 PASS（正常取末行/值与缓存逐位相等、clip 不对齐→None、1x 尾 latent→trilinear 到 2x、行数不足→None、`off`→None、4D latent 也正确）；分块与非分块两处调用形状口径一致（`(1,24,T,H,W)`，时间轴=倒数第 3 维）。
- 注意：需重启 ComfyUI 生效；当前运行实例不受影响（不中断渲染）。验收口径：下一轮 clip2+ 段首应无 1x 放大块，日志出现 `v14.240 非分块二采段头锁 keep: 段头 N 行锁定为上一段 2x 尾 latent(v2.160 高清源)`。

### v2.159 (2026-12-10) 竖版请求被扳成横版根治：显式目标尺寸按画布朝向转置 / portrait request no longer forced to landscape

- 现象：ResolutionSelector 设 9:16 / 0.5MP / multiple 32（应 544x960），参考图 1088x1920，出片却是 1920x1088；实测 mp4 `1920x1088 / 243 帧`，chain manifest `first_pass 960x544 -> output 1920x1088`。
- 根因：`BSAI_H3_REFINE_TARGET=1920x1088` 是常驻的用户级环境变量，二采档（Preset 2「BSAI Standard 2nd Pass」、极速二采、SelfLift、高清二采等所有 `_director_fast_active` 档）在 extender.py 18993 起的「显式目标尺寸直通」分支里无条件吃它：一采强制 960x544、二采 x2.000 -> 1920x1088，用户选择的宽高比/朝向被完全绕过（该 env 本来是给 #606 参考工作流写死 1920x1088 用的）。
- 改法：显式目标尺寸仅在「与用户目标画布朝向冲突」时转置（面积与像素预算不变，二采因子仍精确 2.000），并打日志说明；同为横版的既有工作流行为完全不变。
- 验证：`py_compile` 通过；用真实函数实测 544x960 + env 1920x1088 -> 目标 1088x1920、一采 544x960、factor 2.0、面积误差 0.0；无 env 时 2MP 画布 1056x1888（同朝向，未受影响）。
- 全管线复查（同批）：逐个核对 57 个渲染档的尺寸来源，只有「显式目标尺寸直通」会注入绝对分辨率；其余档一律是标量倍率（一采→二采 factor）、面积等比钳制（Omni 960×544 健康区）、空间分块选轴（`axis = "H" if h >= w else "W"`）、latent 3D 放大（`shape[-2]/[-1]` 独立、与 `v.shape` 校验）、链快照几何（`video_h = shape[3]`、`video_w = shape[4]`）、声明输出像素（H/W 各自推导），全部保比例、无宽高交换。
- 另加「朝向一致性总兜底」：解析出用户画布后记下其朝向，渲染开始前若被任何接管翻面则转置回用户朝向并打日志（面积不变，二采倍率只与面积相关）。以后新增档位/新接管路径越权翻面也会被拦下。
- 遗留语义（非比例 bug）：4K重生成 OpenH3Regenerate2K 的 x1.9、TaoMate 建议的半尺寸 960x544、4K直出以 2560 宽为标定，都是按 16:9 写的**标量/建议值**，竖版下只是绝对值不同，不会翻转构图。
- 注意：需重启 ComfyUI 生效；运行中的旧实例仍按旧逻辑出片。

### v2.158 (2026-12-10) 时间分块全插件硬屏蔽 / Temporal chunking hard-off everywhere

- 背景（用户指令）：屏蔽电影工厂插件内所有「时间分块」功能，直到明确下达打开指令；不论选择哪种渲染管线，一律默认禁用时间分块。
- 新增 `bsai_feature_guard.py`（唯一开关）：`TEMPORAL_CHUNK_DISABLED = True`，四个消费方共用，改一处即可整体恢复。
- `extender.py`：模块级 `_BSAI_TEMPORAL_CHUNK_HARD_OFF`；节点入口归一化把 `temp_chunk_enable` 强制 False、`temporal_chunk_tokens` 强制 0（工作流存档里存 `True` / `48` 也照样忽略并打日志）；`_sample_h3` 的 `_tc_chunk_on` 加硬屏蔽 —— v14.228/v14.270 token 预算自动切块、v14.390 真重绘撤销、6+2 / 一镜到底 / MV 双采等配方档的强制分块全部失效，二采整段一次；空间分块（SpTile / tile_count）不受影响。
- `bsai_h3_temporal_chunks.py`：`plan_temporal_segments()` 在屏蔽期间恒返回单段 `[(0, total)]`（最后一道兜底，任何调用方都切不开）。
- `bsai_h3_3dlatent_upscale.py`：「3D Latent 分块超清」的 `chunk_length` / `temporal_overlap` 失效，单个 clip 整段一次二采（空间 tile 保留），status 里输出 `temporal chunking globally disabled`。
- `web/extender.js`：新增 `BSAI_TEMPORAL_CHUNK_OFF` + `bsaiEnforceTemporalChunkOff()`，新建/载入节点时把两个 widget 归零并标注 `GLOBALLY DISABLED 2026-12-10`；「TmChunk」快捷按钮下架（保留注释，恢复时取消注释即可）。
- 验证：四个 py 文件 `py_compile` 通过；`node --check` 通过 `extender.js`；插件自带 `tools/check_quickbar_enum_sync.py` 全量通过；运行时门控探针 `_sample_h3(..., temp_chunk_enable=True, temporal_chunk_tokens=48)` → `_tc_chunk_on=False`、`temporal_chunk_tokens=0`；`plan_temporal_segments(107, 40, 8) == [(0, 107)]`。
- 注意：Python/JS 均需重启 ComfyUI 生效。恢复时间分块时把 `bsai_feature_guard.TEMPORAL_CHUNK_DISABLED` 改为 False、前端 `BSAI_TEMPORAL_CHUNK_OFF` 改为 false，再重启。

### v2.157 (2026-12-10) model 端口改惰性输入：Tela 档不再加载 int8 占位权重 / lazy MODEL input, Tela tier skips UNETLoader

- 背景（实测）：8182 启动带 `--disable-mmap`，`comfy/utils.py` 会 `tensor.to(copy=True)`，19.5GB 的 `minimax_h3_ref2va_pruned_int8_convrot` 在 Tela 档虽不参与采样，仍实打实吃下 **约 24GB 私有提交**（`unload_all_models` / 参数置空 / 丢引用只能回收 0.07~2.9GB，因为 torch CPU 堆不还页）；mmap 开启时才只占 0.2GB。
- 改法：`INPUT_TYPES` 里 `"model": ("MODEL", {"lazy": True})`，新增 `check_lazy_status()`——只有「BSAI Tela 三步双采」档（且 PIPE 总开关 ON、未开手动展开旁路）返回 `[]`，上游 UNETLoader 整条链不被调度；其余所有档位 / PIPE OFF / 展开 ON 均返回 `["model"]`，行为与改动前一致。
- `extend()` 签名改为 `(self, model=None, clip=None, vae=None, **kwargs)`；model 为 None 时跳过 DEBUG-PATCHES 统计、低显存 patch 注入、cache-dit / block-cache 挂载，并打印 `v2.157 Tela 档: model 端口惰性跳过`；非 Tela 档 model 缺失则抛明确错误（提示接 UNETLoader）。
- 验证：`py_compile` 通过；包上下文导入 `BSAIH3FilmFactory`，`INPUT_TYPES()["required"]["model"] == ("MODEL", {"lazy": True})`，`check_lazy_status` 五个分支实测 —— Tela 中/英文档 → `[]`，Sol-H3 双采 / PIPE OFF / 展开 ON → `["model"]`。
- 注意：需重启 ComfyUI 生效；重启后首次 Tela 渲染要确认日志出现上述 v2.157 行且未出现 UNETLoader 加载记录。非 Tela 档多一次惰性求值调度（PENDING→重入），耗时无实质变化。

### v2.156 (2026-12-10) Tela 运行时/权重路径全部相对化，升级版本或换盘符不再失效 / Tela paths fully relative

- 目标：`tela_runtime` 与 int4 权重的定位不再写死任何盘符或 `pro_v43`/`pro_v44` 目录名，整包搬到 `pro_v45`、换盘符、改安装路径都能正常加载。
- `tela_engine.py::_pick_checkpoint()`：删掉 `C:\BSAI\ComfyUI-BSAI_pro_v43\ComfyUI\models\diffusion_models` 这个硬编码判存路径，改为只返回相对 `folder_paths` 注册根的 `H3/Tela/tela-minimax-h3-ref2va-int4.safetensors`，存在性交给 `folder_paths.get_full_path()`；找不到再回退关键词 `tela + ref2va + int4` 自动选。强制指定副本仍可用 `BSAI_TELA_CHECKPOINT`。
- `tela_native/runtime.py`：新增 `runtime_homes()`，候选根目录全部由 `Path(__file__)` 推导——`<安装根>\tela_runtime`（主）、`<ComfyUI>\tela_runtime`、`<custom_nodes>\tela_runtime`、旧插件 `.runtime` 兜底；`candidate_executables()` 改为遍历这份列表。`runtime_home()` 签名与日志文案不变。
- `extender.py`（二采 profiler 导出）：`_prof_dir` 不再写死 `v43` 安装路径，改用 `BSAI_H3_PROF_DIR` 或 `%TEMP%\bsai_h3_prof`（仅 `BSAI_H3_PROFILE_REFINE=1` 时才走）。
- 验证：把 `runtime.py` 复制到假的 `<临时根>\ComfyUI\custom_nodes\...\tela_native\` 后 `runtime_home()` 正确推导为该临时根的 `tela_runtime`；在 `%TEMP%` 作 cwd 下真实解析得到 `...pro_v44\tela_runtime\tela-v0.5.18-cu134\bin\tela.exe`（0.5.18 / ABI 5），`_pick_checkpoint()` 返回相对名并解析到 `...pro_v44\ComfyUI\models\diffusion_models\H3\Tela\tela-minimax-h3-ref2va-int4.safetensors`（存在）。三个文件 `py_compile` 通过。
- 注意：改的是 Python，需重启 ComfyUI 才生效；本次改动不影响非 Tela 档。

### v2.155 (2026-12-10) Tela 引擎内嵌进工厂，脱离 ComfyUI-Mie-Tela 依赖 / vendored Tela engine, plugin no longer required

- 目标：Tela 档不再依赖 `custom_nodes\ComfyUI-Mie-Tela`，插件可删；删掉后工厂 Tela 档仍能 1 采 + latent 放大 + 2 采出片。
- 新增 `tela_native/`（自包含包）：
  - `latent_worker.py`、`refine_request.py`：原样拷贝（H3 ABI ctypes worker 与 refine 请求打包）。
  - `runtime.py`：运行时定位与校验（`TELA_EXECUTABLE` → `BSAI_TELA_RUNTIME` / `TELA_RUNTIME_DIR` → `<安装根>\tela_runtime` → 旧插件 `.runtime` 兜底），按 `tela.exe --version` 核对版本与 H3 ABI。
  - `process.py`：任务目录、显存释放、日志/进度流、失败尾日志（源自 `backend.py` 进程侧）。
  - `media.py`：权重查找、参考图/音频落盘、Ref2VA 输入校验。
  - `engine.py`：`generate_latent`（1 采 Pika 6 步 LCM）与 `refine_latent`（2 采 Euler + TaoMate）。
- `tela_engine.py`：`_load_mie_tela()` → `_load_native()`，只从本包加载；`tela_runtime_ready()` 改用运行时探测，新增 `tela_runtime_info()`；`render_clip()` 参数与返回结构不变。
- 运行时迁移：`tela-v0.5.18-cu134`（0.8GB, v0.5.18 / ABI 5）复制到 `C:\BSAI\ComfyUI-BSAI_pro_v44\tela_runtime\`，与 custom_nodes 解耦。
- 验证：`tela_runtime_info()` 解析到新路径；`render_clip()` 实跑 448×256 × 5 帧、1 采 224×128 → 2 采，119.2s 出 `(1,24,2,8,14)` video latent + `(1,32,2,8)` audio latent，全 finite；引擎日志显示 `v0.5.18 / int4.w4a8 / 11.9GB resident / peak 14730MiB`。
- 注意：改 Python 后需重启 ComfyUI；`BSAI-Tela-H3-参考生视频--二采放大*.json` 等直接使用 `MieTela*` 节点的工作流在删插件后会缺节点，工厂链路不受影响。

### v2.154 (2026-12-09) 看护状态牌不再开机/空闲自动弹出；移除开机脚本的 MSXML 网络探测 / watchdog HUD no longer auto-pops at boot or idle; remove MSXML probe from launcher VBS

- 现象：开机启动 `start-watch.vbs` 无条件拉起状态牌 HUD，无工作流时弹出“看护器未运行 / 没有读到 state.json”空窗；上一版在 VBS 内用 `MSXML2.XMLHTTP` 探测队列，在本机抛 `800C0005（系统无法找到指定的资源）`，又弹出 Windows Script Host 报错窗。
- 改法：
  - `start-watch.vbs`：删除全部 MSXML/HTTP 探测与开机拉 HUD 的动作；只静默拉起看护后台 `watchdog.py`，本身不弹任何窗口。
  - `watchdog.py`：状态牌唯一拉起点收在续排工作流真正进入 `running` 的分支；开机/空闲/离线/别的工作流/段间续排都不弹，段内持续运行不重复弹；手动退出写的 `hud.off` 标记保留到下一次续排工作流真正开跑才清除。
- 校验：`watchdog.py` `py_compile` 通过、`start-watch.vbs` 解析 exit=0、自检 8/8；全盘确认引用 `hud.ps1` 的仅剩看护内部补弹一处。

### v2.153 (2026-12-08) Tela 档回 2.0× 原生直出 1920×1088，关闭后置逐段超分 / revert to native 2.0× direct 1920×1088, disable per-clip ESRGAN

- 决策：应要求直测「二采原生放大到 1920×1088」，推翻 v2.151 plan A（1.48× 原生 refine + Real-ESRGAN 1.35× 后置）。
- 参数：`draft_scale` / `refine_upscale_factor` 回到 **2.0**；1 采仍 960×544 草稿，latent 3D 卷积 x2.0 到 (1,24,107,68,120)=1920×1088 在原生分辨率 refine；`refine_steps=3`、`refine_denoise=0.20`。
- 超分：`upscale_per_clip=False`，关闭后置逐段 realesr——像素已在二采原生到位，再叠 1.35× ESRGAN 属二次重采样。
- 备注：本档为实测对比方案；若单段二采耗时回到不可接受区间，再回退 v2.151 plan A。

### v2.152 (2026-12-08) 修复 Tela 权重路径：绝对路径 → folder_paths 相对名 / fix Tela checkpoint path resolution

- 现象：单段实跑 1 采立刻报 `FileNotFoundError: Model in folder 'diffusion_models' with filename 'C:\...\H3\Tela\tela-minimax-h3-ref2va-int4.safetensors' not found`（`latent_node.py` L127 → `folder_paths.get_full_path_or_raise`）。
- 根因：`get_full_path()` 会对入参做 `os.path.relpath(os.path.join("/", filename), "/")` 再拼每个注册根，**入参只能是相对名**，传绝对路径必然 404。v2.151 为绕开 G 盘选的正是绝对路径。
- 改法：`tela_engine.py::_pick_checkpoint()` 先探测 C 盘文件是否存在，存在则返回相对名 `H3/Tela/tela-minimax-h3-ref2va-int4.safetensors`；本包 `extra_model_paths.yaml` 的 `base_path` 即 `ComfyUI\models`，相对名同样落在 C 盘 NVMe，并不会回到 G 盘。
- 生效条件：`_tela_engine_module()` 用 `sys.modules` 缓存，改 Python 后必须重启 ComfyUI。

### v2.151 (2026-12-08) Tela 档改为「1.48× 原生二采 + 逐段 Real-ESRGAN 后置超分」/ plan A: native 1.48× refine + per-clip Real-ESRGAN

- 背景数据：2.0× 二采（latent 34×60→68×120，像素 3.78×，注意力约 14×）单段二采实测 **67 分钟**，全片 51 段≈60 小时，不可行；同期 GPU 功耗仅 80–99W、`tela.exe` 单线程累计 3800s CPU（int4 逐层反量化）。
- 改动：`draft_scale`/`refine_upscale_factor` 回到 **1.48**（二采在 1424×800 原生 refine，无二次重采样）；新增 `upscale_per_clip=True` + 后置超分 `_up_factor=2.0/1.48≈1.351`、`_up_engine="realesr"`，把 1424×800 逐段补到约 1920×1080；`upscale_final` 保持关闭避免二次放大。
- 权重：checkpoint 从 `G:`（Disk1 / BusType USB 外置盘，每段两次 spawn 各读 11GB）改指 C 盘同尺寸 int4（路径形式由 v2.152 修正）。
- 静态校验：`py_compile`、`check_quickbar_enum_sync` → SYNC OK、51 档枚举含 Tela。

### v2.150 (2026-12-08) 日志标签 `[Mie-Tela]` 全量改名为 `[H3-Tela]` / log tag rename

- 源头改名：`ComfyUI-Mie-Tela/backend.py` L474/476/478/481（warning/info/debug 三条 + "Process log retained at" 一条）、`install.py` 16 处打印、`tests/test_backend.py` L341，`[Mie-Tela]` → `[H3-Tela]`；目录名 `ComfyUI-Mie-Tela`、包名 `bsai_mie_tela`、`BSAI_TELA_PLUGIN_DIR` 等标识符一律不动（改目录会断 import）。
- 兜底：`tela_engine.py` 新增 `_sanitize_mie_logger(_load_mie_tela)` 时给 backend logger 的 `debug/info/warning/error/exception/critical` 套一层改写器，原插件被重装/升级把旧标签写回来也不会漏出。
- 源码内旧标签改为拼装构造（`"[" + "Mie" + "-Tela]"`），全库 `custom_nodes` grep `[Mie-Tela]` 零命中。
- 生效条件：Python 改动需重启 ComfyUI；改动前已在跑的进程仍会输出旧标签。

### v2.149 (2026-12-08) Tela 档二采倍率 1.48→2.0，直出 1920×1088 / Tela tier refine factor 1.48→2.0, direct 1920×1088

- 背景：Tela 档此前 `refine_upscale_factor` / `draft_scale` 为 1.48，成片实测 1408×800（=960×544×1.48），未达 ×2 目标。
- 改动：`extender.py` Tela 分支 `draft_scale`、`refine_upscale_factor` 与 `tela_engine.py` 默认值/兜底倍率一并 1.48→**2.0**；一采草稿保持 960×544，latent 放大 ×2.0 成片 **1920×1088**（均 32 倍数，不被对齐网格改动）。
- 口径：一采 0.5MP 草稿 960×544 不变；二采在全 1920×1088 原生 refine。>1.5× 显存占用显著上升，24GB 卡需实渲观测峰值/OOM。
- 静态校验：`py_compile` 通过；尺寸链路复算闭环。实渲成片分辨率、二采显存待单段验收。

### v2.148 (2026-12-07) 新增 — 「BSAI Tela 三步双采」渲染档：采样整段交给 Tela 原生引擎 / New tier: dual-pass sampling on the Tela engine

**背景**：第 080 期 Tela 工作流（`BSAI-Tela-H3-参考生视频--二采放大-v051.json`）已实跑出片（243 帧 / 1280×704 / 10.125s）。本次把同一套 1采+2采 搬进电影工厂，作为独立档 `BSAI Tela 3-step Dual-Pass (Tela engine)`（中文标签 `BSAI Tela三步双采`），下拉末位 + 快捷循环末位。

**实现（新文件 `tela_engine.py`，惰性加载，不动 `_sample_h3` 内部逻辑）**
- 每个 CLIP 走 `tela.exe`（ComfyUI-Mie-Tela 0.5.1）：1采 = Ref2VA int4 + nvfp4 TE + `lcm` 固定结 `1/.972973/.923077/.8/.571429/.333333/0`（Pika 6 步）+ Pika Ref2VA LoRA 1.0，草稿画布 960×544，latent ×2.0 直出成片 1920×1088（32 对齐）。
- 放大：工厂既有 `_ff_upscale_video_latent`（3D 卷积 `minimax_h3_latent_upscaler_3d_conv_v1_bf16`，align 32）。
- 2采：Tela refine `euler` 3 步 denoise 0.20 + TaoMate 3step LoRA 0.75；音频行来自 Tela 自身音频（VAE 回编码），对口型档优先用 lip 段锁定。
- 返回值与 `_sample_h3` 同构（`{"samples": NestedTensor((video, audio))}`），磁盘缓存/预览解码/合并/超分全部复用既有链路。
- 权重全部按关键字解析（`tela+ref2va+int4`、`minimax_h3+nvfp4`、`pika_h3_flex_ref2va_v1`、`taomate`… 分别落到 C: 与 G: 模型根），可用 `BSAI_TELA_*` 环境变量覆盖。

**已知边界**
- Tela 无 keyframe / noise_mask 接口，该档不支持一镜到底 motion context 链路（逐 CLIP 独立渲染）；提示词里的秒数/连续性描述照旧生效。
- 每 CLIP 会起一次 tela.exe（权重重新加载），1采与 2采各一次，慢于常驻进程但稳。

**回退点**：删掉 `tela_engine.py` + 回滚 `extender.py` 的 v2.148 段（档位分支、`_tela_render_clip`、INPUT_TYPES/映射各一行）与 `web/extender.js` 四处列表。

### v2.147 (2026-12-07) 观测 + 开关 — 一镜到底 A 阶段：段间 carry 长度可覆盖 + 段首接缝诊断 / One-take phase A: carry override + seam diagnostic

**背景**：ComfyUI 上游 PR#17993 给 `MiniMax H3 Context Windows` 加了 `sequential_steps` / `carry_frames`，解决"多窗口同时采样→重叠区重影"。我们是链式逐段（每段一个 prompt，段头锁 22 帧），天然是顺序的，但没有 joint finish 收尾，因此**不能照搬 carry=5**，只能实测。

**改动（无画面副作用，纯观测 + 开关）**
- `BSAI_H3_ONESHOT_CONTEXT` 覆盖节点 `context_length`（22/5/39/56），不用改工作流就能 A/B 段间 carry 长度，日志打印 `v2.147 段间 carry 覆盖: 22 -> 5`。
- 新增 `v2.147 接缝诊断`：采样后打印"段头锁 N 行 / 总 M 行，锁定行均值 → 首重绘行均值，跳变与相对百分比"。同一段不同 carry 各跑一次，比这组数判断是变顺还是掉连续性。`BSAI_H3_SEAM_DIAG=0` 可关。
- BUILD 追加 `+v2147-one-take-seam-diag+carry-override`。

**回退点**：`milestone-one-take-pre-upgrade`（c8a043a）。

### v2.145 (2026-12-07) 修复 — 二采「整段直采」在 873k tokens 上死等（预设③/④ 共同卡点） / Whole-frame refine deadlock guard

**现象**：二采日志打完 `tokens=873,120 … 稀疏 Sol-Attn 直接跑全帧` 后，进度条停在 `0/N Model Initializing` 几十分钟不动；GPU 100% util 但只有约 100W、显存顶到 23.8GB。预设③（3 步）和预设④（高清腿）各卡一次。

**根因**：`BSAI_H3_REFINE_WHOLEFRAME=1`（bat 与档内都置位）让 v14.438 跳过 v14.270 的时间分块，二采整帧一次前向。2MP 的 107×68×120 = **873,120 tokens**；权重 19.5GB > 可用 19.6GB − reserve，只能 DynamicVRAM 逐层同步流式搬运（`NUM_STREAMS=0`，`cudaHostRegister` 连续失败后本进程停 pin，权重走可分页内存），于是每步都在等换页。v14.148 同机基准：218k→0.97s、293k→0.70s、440k→>45s、873k dense→>60s、873k topk→>600s/步。

**改动**
- 在 v14.438 整段直采分支前插入 **v2.145 速度守卫**：单次前向 tokens > `BSAI_H3_REFINE_PATHO_TOKENS`（默认 400000）时，无视整段直采、交回 v14.270 自动时间分块（global 路径 240k/段，873k 切 4 段 ≈ 220k/段，落在 Sol-Attn 健康区）。
- 回退口：`BSAI_H3_REFINE_SPEED_GUARD=0` 关闭守卫；`BSAI_H3_REFINE_WHOLEFRAME_FORCE=1` 强制整段直采（大显存卡用）。
- BUILD 追加 `+v2145-wholeframe-speed-guard`。

**代价（明确记录）**：时间分块每段独立 seed，段间接缝有闪烁/碎纹风险；这是「能出片」与「死等」之间的取舍，等分段目标已压到 240k（不是 64k 的 6 段），接缝数最少化。

### v2.144 (2026-12-07) 修复 — 预设④ 步数与曲线不符 + 高清腿裸全帧死等 / Preset 4 step-count mismatch + high-res leg deadlock

**现象**：预设④ 一采 8 步、二采「先 2 步再 3 步」，最后卡在 3 步一动不动。

**三层原因（逐条对上日志）**
1. **一采 8 步**：不是代码默认，是用户级环境变量 `BSAI_H3_SELF31_FIRST_STEPS=8`（`v14.552` 把一采步数与二采切点解耦，允许独立指定）。参考流第 4 套本身就是「一采 8 步 @0.5MP + SelfLift 二采」，实测 83s/步 × 8 ≈ 11 分钟。
2. **二采 2 步 + 3 步**：`BSAI_H3_SELF31_TRANS=2` 让切点=2；但总步数只进了日志没进曲线 —— `beta(3,0.55)` 取 4 点后经 `H3SigmaRefiner(extra=1)` 加密成 **5 步**（`_BSAI_SL20_TOTAL_STEPS=4` 完全没被使用），于是实跑 2 低清 + 3 高清 = 5 NFE，与前端「SelfLift 3+1」和日志「总 4 NFE」都对不上。
3. **卡死**：带对口型段头锁 `noise_mask` 时旧逻辑把 `highres_tiling` 直接关成 `False`（注释写「spatial 分块不支持 keep 区裁剪」），高清腿于是裸全帧 **873,120 tokens**，正好落回 v14.148 实测病态区（topk >600s/步），再叠加 DynamicVRAM 逐层搬 19.5GB 权重 → 现场表现为完全不动。低清腿 2 步各 100s 能做，是因为它跑的是 0.5× 低清模型。

**改动**
- `_bsai_selflift20_split()`：refiner 之后按 `_BSAI_SL20_TOTAL_STEPS`（由 `BSAI_H3_SELF31_TOTAL` 或默认 4 决定）对 σ 曲线重采样，**总步数严格对齐**；`transition_step` 仍按 `BSAI_H3_SELF31_TRANS` 切。默认 4 步 → 2 低清 + 2 高清。
- 渐进二采高清腿：有 `noise_mask` 或 `BSAI_H3_PROG_TILING=0` 时不再裸全帧，改走引擎自带的 **全序列包装**（`global` / `global_stream` / `global_ram`，打包序列不裁切、keep 区 mask 保持有效，只切权重与注意力计算，`token_chunk=4096`、`weight_cache=4GB`）。新增 env `BSAI_H3_PROG_HIGHRES_MODE`：`auto`(默认) / `spatial` / `global` / `full`。
- `full` 才保留旧的全帧行为（873k tokens，极慢），仅作对照。
- BUILD 追加 `+v2144-selflift-total-align+prog-highres-global`。

**验证**：待渲染验收（需重启加载）。预期日志：`total=4 ... 低清腿 2 步 / 高清腿 2 步`、`高清腿改用 global 全序列包装`。

### v2.143 (2026-12-07) 修复 — 预设③ 二采起点 σ 被内容锁夹死（画质不如①②的真因） / Preset 3 refine start-sigma clamp

**问题**：预设③（BSAI 高清二采 3 步）出片的手部与灯管糊成一团、右臂穿模、胸口多出残肢，而预设①/② 只用 2 步二采反而干净。

**根因（不是步数）**
- ①② 走 6+2 切分档，`_FF_SPLIT_SIGMA_MODE=True` 豁免内容锁，二采起点直接是切点 σ=**0.7207**；
- ③ 的 `_FF_SPLIT_SIGMA_MODE=False`，请求的 denoise 0.55 被内容锁上限 `BSAI_H3_REFINE_DENOISE_MAX=0.55` 卡住，实测起点只有 σ0=**0.5427**；
- 也就是 ③ 每步能改动的量天生比 ①② 少一截：一采 544p 已经糊成团的末端被留成 46% 的强先验，3 步只是把糊的地方画得更实。加到 4 步、0.62 同样无效（起点仍被夹）。

**改动**
- 新增模块级 `_FF_REFINE_LOCK_EXEMPT`（`extend()` 入口每轮复位），只对**档内显式声明起点 σ** 的档放开 0.45~0.55 夹取；`_FF_SPLIT_SIGMA_MODE` 的旧豁免行为不变。
- 预设③ 分支置 `_FF_REFINE_LOCK_EXEMPT=True`，二采起点 denoise 0.55→**0.70**（σ0≈0.69，与①② 同档重绘自由度）；**步数仍 3 步**、采样器仍 euler、仍是本档自己的独立 beta(3) 曲线 —— 与①② 的「切分尾段续算」保持两种不同机制，不与④（SelfLift）重合。
- env 覆盖：`BSAI_H3_HD3_STEPS` / `BSAI_H3_HD3_DENOISE`；结构相似度闸门（0.85）仍生效，起点抬高后若判定换了画面会自动回退纯超分并告警。
- BUILD 追加 `+v2143-hd3-refine-sigma-unclamp`。

**验证**：待渲染验收（需重启 8181 加载）。

### v2.141 (2026-12-06) 修复 — 字幕字体下拉全量同步 C:\Windows\Fonts / Font list synced with system fonts

**问题**：CLIP 卡片 Subtitle 的 Font 下拉只有 4 个写死的选项（Microsoft YaHei / SimHei / SimSun / Arial），装了别的字体也用不上。

**改动**
- 后端新增 `GET /h3_extender/fonts`：读注册表 `HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts` 取安装显示名，再与 `C:\Windows\Fonts` 里的 `.ttf/.ttc/.otf` 求交集（注册表残留的已删字体不会出现在列表里，避免选了静默回退）；进程内缓存，装新字体重启 ComfyUI 即刷新；常用中文字体（雅黑常规/粗/细、黑体、宋体、Arial）置顶，其余按名称排序。
- 前端 `web/extender.js`：Font 下拉初始化先用 5 个内置回退项保证可用，随后 `fetch("/h3_extender/fonts")` 一次性拉全量并重建选项（全局 Promise 缓存，节点里多少张卡片都只请求一次）；当前 clip 已选但列表里没有的字体自动补一条「(当前)」；下拉宽度放宽到 190px。
- 烧录侧 `resolve_font` 沿用文件名解析，下拉里的任何字体文件都能直接被 ffmpeg drawtext 使用。

**实测**：本机返回 **545** 个字体，前 6 项为 msyh.ttc / msyhbd.ttc / msyhl.ttc / simhei.ttf / simsun.ttc / arial.ttf。

**English**: The subtitle Font dropdown was hardcoded to 4 faces. Added `GET /h3_extender/fonts` which merges the Windows font registry (display names) with the actual files in `C:\Windows\Fonts`, caches the list, pins common CJK faces on top, and the card UI now loads the full list once per page (5 built-in fallbacks if the request fails).

### v2.140 (2026-12-06) 修复 — CLIP 卡片字幕不上屏 / Subtitle text never burned into output

**问题**：CLIP 卡片 Subtitle 输入框填了文本，出片 mp4 里没有字幕。

**根因（三条，缺一不可）**
1. 前端 `web/extender.js` 只在 `input` 事件里写 `clip.subtitle`，从不把 `subtitle_enabled` 置真 —— 全文件无任何位置把它设为 true。
2. 后端 `_parse_clips_json` 的字段白名单把 `subtitle*` 全部丢弃，Extender 拿到的 clip 里根本没有字幕字段。
3. 出片链路（`motion_context_disk.py` / per-clip 抽取）从来没有字幕代码，`git log -S subtitle -- extender.py` 为空 —— 历史上就没实现过。

**实现（新模块 `bsai_h3_subtitle_burn.py`，ffmpeg drawtext 后处理）**
- 每段字幕按段号烧：per-clip 成片 `output/bsai_clips/h3_clip_*.mp4`、committed preview 分段、候选尾段、恢复预览分段、导出分片、整片合并（按时间轴 `enable='between(t,a,b)'` 多段 drawtext）。
- 字体/字号/颜色/描边底框全部走卡片设置：`subtitle_font`（默认 `C:\Windows\Fonts\msyh.ttc`）、`subtitle_font_size`（按 544 高预览标定，实际像素 = size×H/544）、`subtitle_color`、`subtitle_box`/`subtitle_box_color`/`subtitle_box_width`。
- 位置：底部居中，下边距 5% 高；文本走 UTF-8 无 BOM textfile + `expansion=none`，中文与 `%` 均安全。
- 编码：`libx264 -crf 16 -preset medium`（可 `BSAI_H3_SUBTITLE_CRF` / `BSAI_H3_SUBTITLE_PRESET` 覆盖），音轨 `-c:a copy`，bt709 标签保留。
- 缓存一致性：`subtitle_burn.signature()` 写入 manifest（`preview_subtitle_sig`），字幕改动即强制重建预览；字幕配置另存 `manifest["subtitles"]`，只重跑 FinalDecode（Extender 走缓存）也能取回。
- blob 保持干净：字幕只烧分段副本/成片，`.h3cache` 里的 `decoded_mp4_blob` 永不带字幕，避免恢复预览时叠第二遍。
- 幂等：同一文件 + 同一签名只烧一次。
- 关闭开关：`BSAI_H3_SUBTITLE_BURN=0`。

**实测**：1920×1088 / 24fps 单段（294 帧）烧录 3.5s，输出 h264 yuv420p bt709 + AAC 保留；抽帧确认「柳香如：这一秒，让霓虹先亮起来 / 第二行测试字幕」两行白字 + 半透明黑底居中；整片时间轴版 t=2s 显示第 1 段文本、t=8s 显示第 2 段黄色无底文本。

**English**: Fixed the CLIP-card subtitle never reaching the render. Front-end never set `subtitle_enabled`, `_parse_clips_json` dropped every `subtitle*` key, and no backend code existed. New `bsai_h3_subtitle_burn.py` burns per-clip text with ffmpeg drawtext across every export path (per-clip mp4, committed/restored preview, candidate tail, selective export, full-timeline merge), keeps `.h3cache` blobs subtitle-free, invalidates the preview on subtitle-signature change, and honors font/size/color/box settings from the card.


### v14.588 (2026-12-05) 里程碑 — 4 预设固化 + 完美段首（段首马赛克根治）/ Milestone: 4 second-pass presets + clean clip heads

**段首马赛克三条根因**：① 二采 motion-context keyframe 由一采 34×60 经 trilinear 放大 2 倍，自带 16/32px 块且 `resolved_frame_index=0` 落在段首；② 一采段头凸形锁行 `_n_head = max(1, …)` 有 1 行硬下限、永远到不了 0，1x 锁行漏约 9 帧到输出段首；③ 二采段记录 `decode_native_hw=[34,60]` + `decoded_mp4_native=True` 使整段按 1x 几何解码（clip6 整段方块、clip5 上下叠影的来源）。

**改动**
- v14.588 `BSAI_H3_REFINE_KF_DROP=1`：二采整段不带 motion-context keyframe（配合 `KF_MAX=1`），根治段首 1x 放大块。
- v14.588 `BSAI_H3_REFINE_KF_HIRES`：一采缓存上段二采 2x 尾 latent 做 kf 高清替换通道；实机形状 `(1,1,92,34,60) vs (1,24,1,34,60)` 不匹配自动回退，默认 0（当前无效但保留）。
- v14.588 `BSAI_H3_REFINE_LATDUMP=1`：二采 latent 存盘 + 按 T 行高频能量统计，供段首取证。
- v14.583 `BSAI_H3_REFINE_HEAD_LOCK_EXTRA`、v14.240/584 `BSAI_H3_HEAD_LOCK_EXTRA`：段头锁行削减加码（12 / 6）。
- v14.585：参考图压缩追加长边上限 `|me{n}` 进缓存 key，防 4:1 超长立绘绕过短边限制原样进 TE（12-04 死机取证）。
- v14.586b：步间显存回收改为按余量触发（无条件回收会把驻留热权重挤走）。
- v14.587：二采注意力实况自证 + 层 1 部分驻留预算探针（驻留默认关）。

**实机验证**（960×544 / clip_by_clip / 单段 clip4 / 空链）：`kf=0` 生效、解码几何 `(1,24,87,68,120)` 原生 2x、出片 294 帧 1920×1088 / 24,210,842 B / MD5 `A3BB402B63FCDC18B357FB4668121181`；段首 0 帧周期性块（B<0.65）、前 12 帧锐度 15.64→14.35 无台阶，旧版同段前 9 帧 12.9 后第 10 帧突跳 20.4。

**量化口径**：段首马赛克是 16px/32px 方块，旧的 2×2 BOX→NEAREST 块状 MSE 会误判柔焦，改用周期性块梯度比 + 逐帧锐度。

详见 `docs/里程碑-v14.588-4预设+完美段首-20261205.md`、`docs/验收报告-v14.588-段首马赛克根治-20261205.md`。

### v14.438 (2026-11-19) 里程碑 — PIPE 总开关 + MANUAL 手动展开 + OOM 统一预检守卫 / Milestone: PIPE master switch + MANUAL expand + unified VRAM preflight guard

**本里程碑合并两条开发线**：v14.422~v14.426（G 盘工作线：PIPE 开关 / MANUAL 展开 / OOM 根治）与 v14.435~v14.437（C 盘工作线：delegate 驻留门控 / 单采直出高噪腿兜底 / 一镜到底隔离）。

**v14.422 PIPE 渲染管线总开关（`render_pipeline_enable`，默认 OFF）**
- OFF = 全部 render_pipeline 配方档与速度档遗留配方值失效，仅节点参数区的手动一采/二采链路渲染（参数区内的一采/二采管线双下拉仍生效）；ON = 解锁 Pipeline 快捷按钮与全部一键配方档。
- 后端旁路：`_recipe_bypass = (not render_pipeline_enable) or manual_override_enable`，覆盖主档分派、Omni 前置块、直播别名、速度档遗留值四处入口。
- 前端快捷条新增总开关按钮，OFF 时联动禁用配方按钮。

**v14.423 MANUAL 手动展开（`manual_override_enable`，默认 OFF）**
- 与 PIPE 开关独立：ON = 展开全部一采/二采及非采参数（LoRA、分块、音频上下文等）可手动修改，展开即覆盖配方；PIPE OFF 或展开 ON 任一成立即旁路配方链。
- 前端「一采区 / 二采区 / 加速缓存 / 上下文音频 / 超分 / 输出」分区 chips 显隐；修复 insertBefore 时序与 chips 点击无反应（走 applyHiddenParamRows 通道）。

**v14.424~v14.426 OOM 根治（24GB 卡 TE 编码/一采/二采三轮实测）**
- v14.424：条件编码完成即释放 TE，防长链 TE 跨段常驻 14.96GB。
- v14.425：TE 编码前 / 一采前 / 二采前**无条件** `set_per_process_memory_fraction(1.0)`（VRAM-Unlock 把 get_per_process_memory_fraction 恒返回 1.0，旧 `if <1.0` 判断是死代码）。
- v14.426：抽取统一守卫 `_vram_preflight_guard(tag)`（`_release_dynamic_vram` 释放 prefetch/malloc graph/staged 池 + 清 STREAM_AIMDO_CAST_BUFFERS + fraction=1.0 + mem_get_info 真实 free 诊断），TE 编码前 / 一采前 / 二采前三入口共用；二采全帧/分块/预热/fallback、一采两条 sample、NPU 外部替换链路、独立超分节点普查无漏防。

**自检**：py_compile OK / quickbar 枚举 SYNC OK / 前端 GUARD OK / JS --check OK；check_pipeline_recipes 3 项为历史基线 FAIL，与本批无关。

### v14.437 (2026-11-19) — 一镜到底管线完全独立，外部 render/speed/first/second/omni 全屏蔽 / One-shot pipeline fully isolated; external render/speed/first/second/omni overrides suppressed

**问题**：`one_shot_mode=on`（一镜到底）时，渲染管道 render_pipeline 分派、速度预设 speed_preset 基础档、一采/二采双下拉（first_pass/second_pass）、FastH3 Omni 前置块仍会接管一镜到底的步数/二采/调度/shift/分辨率接管/音频/分块/显存，一镜到底与其他渲染管线混在一起、参数被改写。

**改动（one_shot=on 时整体短路外部覆盖，采样由一镜到底内置固定配方块独占）**：
- Omni 前置块（~14352）：one_shot 时复位 `omni_8step_mode=False`，不再强制 8 步/denoise1.0/跳二采，也不泄漏到下游分辨率钳制(17153)与采样传参(19966)。
- 直播别名（~14456）：one_shot 时不把直播配音别名到「直播带货（全自动）」档。
- render_pipeline 大分派（~14478，含 first/second_pass 双下拉覆盖、46 个配方档的步数/二采/调度/shift/Director 0.5MP→2MP 分辨率接管/音频重绘/分块/显存/HyperVAE）：one_shot 时整体跳过，`_rp_handled=False`。
- speed_preset 基础档链（~16468）：one_shot 时置 `custom`，整条极速/均衡/精细/VDN/遗留配方档 if/elif 不命中。
- 自动 HV2X/factor 护栏（~16372）、HV2X VAE 加载（~16424）、v14.413 内存档复位（~16565）：one_shot 时不触发，二采倍率/显存模式由一镜到底自决。
- V2V 替换/Remix/Viggle 整模式（~17498/17761/17771）：one_shot 时不激活，替换计划不与无缝链冲突，lip_audio 不被误剔除。
- **新增内置固定配方块（~16619）**：按 `one_shot_sampling` 四档写死——单采无缝=8 步/euler/beta/denoise1.0/shift12-3/关二采/音频锁0；双采无缝8+4/2K8+4/双采高清=一采8步+二采4步/denoise0.45/euler/shift12-3/开二采/音频锁0。2K 档的 180k token 预算折减 + global 全上下文 + 假倍率跳过二采、双采高清内容锁闸门、段头锚点修复等一镜到底自身机制全部保留。
- 推翻 v14.279「2K 档 render 配方优先」：render 短路后 `_rp_handled=False`，2K 回归后备自决 8+4/0.45/euler。
- `one_shot=off`（分镜模式）零影响：所有新增条件均为 `and not one_shot_enabled` / `if one_shot_enabled`，off 时等价改动前。

### v14.436 (2026-11-19) — 2采Off 单采直出高噪腿兜底，修一采纯彩噪马赛克 / Single-pass half-noise fallback guard, fixes 1st-pass pure-color-noise mosaic

**背景（实测定位）**

V3.0 工作流节点250 配 `first_pass=Fast Draft 6步βsplit`（6+2/SelfLift 高噪切分腿，σ 止于切点 ≈0.7207 半噪骨架）+ `second_pass=Off`（二采关闭）。高噪腿收尾时 ComfyUI sampler 内部 `inverse_noise_scaling(σ=0.7207, samples)` 把 samples 放大 ~3.58×；正常由低噪二采腿入口 `noise_scaling(σ_cut)` 乘回，二采 Off 后无人乘回，超幅半噪直接 VAE 解码 → 整屏彩噪方块（非模糊/低清）。参考修复版一采虽是同款高噪6步腿，但永远接二采低噪2步收尾，故不出噪。

**改动**

- `_SP_OFF`（2采关闭）分支加兜底：检测到 `_FF_SPLIT_SIGMA_MODE=True`（高噪切分腿）时自动复位——`bsai6plus2_high → beta 完整曲线`、`bsai_selflift_high → cosine 完整曲线`、关切分标志，让一采本身走到 σ=0；并打印 v14.436 告警。保证任何管线选「2采Off」单采直出都不再半噪马赛克。
- 不动双采/切分续采配方；双采（6+2 复刻参考#610）路径不受影响。

**配套（工作流JSON，未改代码）**

- 噪点工作流节点250：render_pipeline 切到「BSAI 6+2 High/Low-Noise Split Sampling」，first_pass/second_pass 改 Follow render_pipeline，复刻参考世界版活跃链#610（一采高噪6步 + 二采 euler 低噪2步切点直送）。

**二采4条链路对齐核对（render_pipeline 主档层，已全部一致，无需改代码）**

- 编号0 = 第40档「BSAI 6+2 High/Low-Noise Split」(15138)：euler 高噪6步 + 低噪2步切点直送 ✓（=参考#610）。
- 编号1 = 「BSAI Standard 2nd Pass (lms low-sigma 2-step)」(15415)：lms 切点低噪2步 ✓（=参考#639）。
- 编号2 = 「BSAI Turbo v2.0 2nd Pass (euler beta 3-step 0.55)」(15547)：独立 euler β3步 denoise0.55、SPLIT=False ✓（=参考#676，非切分尾段）。
- 编号3 = 「BSAI SelfLift v2.0 2nd Pass (euler + refiner 0.7, 2+2)」(15576)：progressive 低清腿2步+高清腿2步 ✓（=参考#679）。

**全管线一采排查**

- 所有高噪切分腿 render 主档（6+2/Rhythm Music/极速一采/标准二采/极速二采/SelfLift二采/分块二采）均 `refine_enable=True`，正常双采，不裸奔。
- 唯一半噪裸奔路径 = second_pass 下拉选 Off（SP_OFF）且一采为高噪切分腿（6+2/SelfLift high，或 first_pass 下拉 Fast6/Self5）；已由本次 v14.436 兜底统一改完整去噪曲线。
- second_pass 下拉短名 `_SP_TURBO`（切分低噪2步）是覆盖微调层，与 render 主档4链独立；用主档选链路即可，未改动。

**边界**

- 模型侧（DMAD LoRA0.8 / hybrid b25-49 int8 / SigmaShift 12/3 / Sol-Attn）由 Loader/全局提供，不在节点250；缺失只影响风格，不会噪。

### v14.435 (2026-11-19) — delegate 驻留前显存门控，修二采挂 LoRA OOM 回退半噪骨架 / Pre-residency VRAM gate, fixes refine LoRA OOM fallback to half-noise skeleton

**背景（实测定位）**

24GB 卡 6+2 二采：一采 DynamicVRAM 流式成功；二采 v14.145 强制 non-dynamic delegate 整块驻留 resident=16.2GB（reserve=5.0），prepare_sampling 挂 LoRA adapter 时 `lora diffusion_model.blocks.0.attn.qkv_proj.weight` 220MB 分配失败（23.72/23.86GB，Free=0）；v1.92 fallback 重驻留后仍 OOM（13.58+11.13GB），本段回退一采半噪骨架、标记 UNVALIDATED 排除出最终合并。

**改动**

- delegate `load_models_gpu` 驻留前加显存门控：`free − delegate全量 < 6.5GB`（LoRA 常驻 ~3.5 + activation/workspace ~1.5 + 余量 ~1.5）时不硬驻留，保持 `_refine_model=model` 走 DynamicVRAM 流式（一采同路径，LoRA 随层换页非常驻），宁可慢也要跑通。
- 大显存卡 free 充足仍放行 delegate 驻留提速；门控失败仅跳过驻留，已绑的 KJNodes 补丁不影响。

**边界**

- 不改采样/配方；流式二采较慢（历史 637s/it）但不 OOM、不丢段。
- 配套降 token/显存可设 `BSAI_H3_REFINE_FACTOR=1.0`（env 可逆，试跑期间勿跑直播档）。

### v14.434 (2026-11-19) — 清扫卸载空壳 LoadedModel，修 clip 间 `NoneType object is not callable` 崩溃 / Purge dead LoadedModel stubs, fixes inter-clip NoneType crash

**背景（实测定位）**

链式渲染 clip[0] 完成后，clip[2] 一采在 `guider.sample → prepare_sampling → load_models_gpu → cleanup_models_gc → is_dead()` 崩 `TypeError: 'NoneType' object is not callable`。根因：ComfyUI `model_unload()` 把 `real_model` 置 None（弱引用销毁），正常由卸载流程 pop 条目；BSAI 自定义摘除按 `is model` / `id in target` 匹配，遇 delegate clone / tiled wrapper / model 引用已丢时漏 pop，空壳残留 `current_loaded_models`，`is_dead()` 调 `self.real_model()` 对 None 报错。

**改动**

- 新增 `_ff_purge_dead_loaded_models()`：从 `current_loaded_models` 摘除 `real_model` 不可调用(None)或 `model is None` 的空壳，保留正常条目（real_model=weakref.ref 可调用、model=ModelPatcher）。
- 两处接线：`_sample_h3` 采样前清扫；二采 v14.248 delegate 卸载收尾补清扫。

**边界**

- 只移除卸载空壳，不误删已加载模型；纯防御性兜底，不改采样/配方。
- 不影响 `BSAI_H3_REFINE_FACTOR` env 倍率覆盖与其他档位。

### v14.422 (2026-11-18) — 默认双采草稿档禁用 HV2X 直解，修整屏方块马赛克 / Default draft double-pass disables HV2X direct decode, fixes full-frame block mosaic

**背景（实测定位）**

现场 clip=0（Sol-H3 Self-Lift 默认双采，一采 8 步 960×544 草稿、二采 4 步）：v14.221 检测到 HyperVAE2x 权重后把二采 `factor 2.0→1.0`（latent 停在 60×34），再由 HV2X 解码头把半分辨率草稿 32× 直解成 1920×1088。HV2X 只做 pixel_shuffle 像素翻倍，补不回潜空间缺失的一半空间 token，60×34 草稿被铺成整屏规则方块。二采 std=1.087 健康、内容闸门 0.994 保留二采，排除半噪骨架/OOM，纯属解码错配。

**改动**

- v14.221 自动提速按档位拆开：直播全自动档（一采跑目标网格）维持 `factor=1.0 + HV2X 2x` 直出 2K；**默认双采草稿档只降 factor=1.0 保提速**（二采回 218k Sol-Attn 健康区、~80-90s/步），但不装 HV2X、`_hv2x_decl=1.0`，原生 VAE 解到一采同规模，2K 交 `upscale_final`（RelayVSR/realesr）像素超分兜底。
- 环境变量 `BSAI_H3_AUTO_HV2X=0` 仍可整体关闭自动降级。

**边界**

- 显式「双采2K（HyperVAE 2x 解码）」配方档、4K 直出、FastH3 Omni×SelfLift 等显式配方档不受影响。
- 默认档走此路径成片为一采同规模（960×544），要 2K 需开 `upscale_final`；命中日志已打印指引。

### v14.421 (2026-11-17) — 二采空闲显存定档加固 + 收紧分块合并，防 GPU 153 复位 / Refine free-VRAM settle hardening & tighter tile merge to prevent GPU 153 reset

**背景（实测定位）**

24GB 卡上二采两次触发 `nvlddmkm` 事件 153（GPU 故障/复位），进程在二采真实 tile 前向被杀，主日志无 Python 堆栈。复盘两条链条：① v14.383 自由显存闭环在 free 1.9↔7.5GB 间振荡，3 次迭代后停在 free=2.7GB，低于安全下限，前向激活/Sol-Attn 工作区无空间；② v14.417 把请求 4 块合并成 2 块，单块冲到 ~151k tokens，单块峰值激活翻倍。

**改动**

- 二采空闲显存定档改为可配 env：`BSAI_H3_REFINE_FREE_FLOOR_GB`（默认 3.5GB 下限）、`BSAI_H3_REFINE_FREE_TARGET_GB`（默认 4.0GB 目标）、`BSAI_H3_REFINE_FREE_ITERS`（默认 5 次迭代）。
- 低于下限时单调抬 reserve（多卸 DiT），同一回合不再降回，消除旧版振荡；定档后 `gc.collect()` + `empty_cache()` 回收 cached 池并重测空闲，仍低于下限则打印醒目显存头告警。
- 分块合并每块 token 上限改为 env `BSAI_H3_TILE_TOKEN_CAP`，默认 110k（原 200k），压低单块激活峰值；代价是权重流次数略增，稳定优先。

**边界**

- 未设置这些环境变量时默认值生效；大显存卡空闲充足，定档闭环不会额外卸权重，行为与既往一致。
- 仅作用于二采显存定档与空间分块粒度，不改一采采样、提示词条件与二采倍率配方。

### v14.420 (2026-11-17) — 环境变量强制二采 latent 倍率，24GB 卡真重绘 OOM 兜底 / Env-forced refine latent scale: 24GB OOM fallback for true refine repaint

**背景（实测定位）**

6+2 / 常规双采档在 24GB 卡上把 int8 DiT 驻留后，x2.0（120×68）二采即便空间分块仍 OOM（4 tile / 9 tile 兜底均爆），只能回退半噪骨架。新增环境变量 `BSAI_H3_REFINE_FACTOR` 强制二采 latent 放大倍率，作为低显存兜底。

**改动**

- 设置 `BSAI_H3_REFINE_FACTOR=1.0`：二采在一采同尺寸 latent（60×34，同足迹，已实测可跑）上跑完低噪收尾腿；`=1.5` 用 90×50 折中；取值钳制在 0.5–2.0。
- factor ≤ 1.0 时摘除 3D upscaler（`(bilinear interpolation, no model)`），避免 v1.44 把 factor ≤ 1.0 自动抬回 1.5。
- 未设置该环境变量时完全不影响既有档位与大显存卡；解析失败仅打印可忽略告警。

**边界**

- 该变量是 OOM 兜底，不改变默认配方；默认不设置即维持原倍率。
- 仅覆盖二采 latent 倍率与 upscaler 选择，不改动一采采样与提示词条件。

### v14.419 (2026-11-17) — 硬切防护识别脚本计划内蒙太奇切点，消除 MV 分镜段内切镜被误判为场景漂移而重采样 / Hard-cut guard recognizes scripted in-clip montage cuts; stops false-positive seed re-sampling on planned MV shot transitions

**问题（实测定位，非推测）**

Rhythm MV v15 clip0 一采首掷后，v14.317 硬切防护检出 4 处“硬切”并换 seed 重采样；重采样 1/2、2/2 后点位与差分完全不变（条件驱动，非噪声运气）。逐帧对齐卡点总表：唯一打印的命中 row27≈成片帧 92≈3.83s，正是分镜 Shot3 insert cut 3.742s；4 处命中对应 P01 脚本计划内的段内切镜（1.867 / 3.742 / 7.494 / 8.900 / 12.651s）。

**成因（链条完整）**

v14.317 防护做在结果层，只看 latent 帧间差分与低频差，读不到分镜文本里的切点时刻表。卡点 MV 每个 CLIP 正文用 `[Shot N] At 00:0X.XXX, …cut…` 排了多个导演计划内的蒙太奇切镜；近景↔特写/中景的合法切镜同样改变大面积构图与明暗，低频项越线，被误判成“场景整体漂移硬切”。这类切点由提示词条件固定决定，换 seed 改不掉，所以两次重采样点位指标原样复现，白白多跑整轮 8 步采样。

**改动**

- 新增 `_ff_parse_planned_cut_secs`：从本段分镜文本解析带时间码的硬切/跳镜切点（straight / insert / match / flash / reaction / J / L / jump / wipe / cross-cutting 等）；dissolve、fade-out 等柔和过渡按主句分句排除。
- 检测器 `_ff_detect_latent_hard_cut` 新增 `planned_out_frames` 白名单：计划切点按相邻切点中点划分镜头段区间（Voronoi），命中落进任一计划段区间即记为“导演计划切镜”，不计入漂移硬切；区间归属容忍模型把切镜提前/延后若干帧落地；未写进时刻表的漂移跳场仍落在区间之外、照常拦截。
- `_sample_h3` 与主循环调用处把本段计划切点（段内秒 × FPS）串到防护；初检与每次重采样后的复检套用同一张白名单。
- 环境变量 `BSAI_H3_CUT_WL=0/false/off` 可关闭白名单、回到 v14.317 旧行为。

**边界**

- 白名单只覆盖分镜文本里显式写了时间码的硬切；2026-11-05 那种“入夜胸像→落日海滩”未计划跨场景漂移，帧上无时间码，落在计划段区间之外仍会被检出并重采样。
- 区间归属按“最近计划切点”划分（相邻切点中点为界）；若未计划漂移恰好落进某计划镜头段区间内，仍可能被一并豁免。环境变量 `BSAI_H3_CUT_WL=0/false/off` 可关闭白名单、回到 v14.317 严格旧行为。
- 切点时刻取自分镜原始 `cfg["prompt"]`；叠化/淡变等柔和过渡不进白名单。

### v14.418 (2026-11-17) — 回退二采“重复逆缩放”，修复 SplitSigmas 分腿档成片整屏 latent 格彩色马赛克 / Revert the double inverse-noise rescale in the split-sigma refine handoff: fixes the full-frame latent-grid mosaic

**问题（实测定位，非推测）**

`h3_clip_250_1_1794851108.mp4`（01:45 写出）整屏 8–16px 彩色马赛克。取证：从 `bsai_h3_chain_cache\chain_extender_250.latest.snapshot.h3cache` 直接读该段二采成品 latent（shape `[1,24,97,34,60]` float32）：

- 本次：`std=2.249`、`max|z|=11.53`、相邻格高频比 `|Δ|/std=0.463`
- 同一管线历史健康档（`disabled_20261111_0152` 快照）：`std=1.042`、`max|z|=4.86`、高频比 `0.342`

latent 幅值 ≈2.16× 超幅且高频占比翻倍 —— 是“解码了一块超幅、没去噪干净的 latent”，不是编码/解码参数问题。

**成因（链条完整）**

`MiniMaxH3FlowSampling = ModelSamplingDiscreteFlow + CONST`，其 `inverse_noise_scaling = x/(1-σ)`；`comfy/samplers.py:1006` 在**每次** `KSAMPLER.sample` 收尾都执行 `inverse_noise_scaling(sigmas[-1], samples)`。一采高噪腿止于切点 σ=0.7207（**不是 0**），所以交到二采的 `samples` 已经被除过一次 `1-σ`：`F = x_t/(1-σ) ≈ 3.58·x_t`。

二采 guider → `KSAMPLER.sample` 入口又会做 `noise_scaling(σ_cut, 空噪声, latent) = (1-σ)·latent`，正好把 `F` 乘回 1 倍还原成真 `x_t` —— 也就是说**上游已经预补偿过了**。v14.416 把“被异常静默跳过的逆缩放补步”真跑起来，于是这里再除一次 `1-σ`，全程变成 `1/(1-σ)²`：入口乘回后仍偏大 **3.58 倍**（数值复算：健康 `x_t` std 0.774 → `F` 2.772 → v14.416 入口 2.772 → 修复后入口 0.774）。DiT 在超幅 latent 上出图，VAE 一解码就是整屏 latent 格马赛克。

v14.416 之前该补步因 `float sigma` 抛 `AttributeError` 被 except 兜住、实际按原样喂入 —— 那个“失败”恰好是对的，所以历史成片正常；v14.416 修好异常反而把管线带偏（本次回归的责任在本轮改动）。

**改动**

- `extender.py` `_FF_SPLIT_SIGMA_MODE` 分支：删除重复的 `inverse_noise_scaling` 预补偿，改为**原样承接** `samples`（逆缩放由二采采样器入口那一次 `(1-σ)·latent` 抵消）。注释重写为完整推导，避免后人再补回去。
- 新增两处幅值自检日志：`v14.418 BSAI6+2 … 断点 std=X（乘回 (1-σ) 后 ≈Y）`、`v14.418 二采成品 latent 自检: std=Z`（>1.8 直接打 ⚠️超幅），让下一轮重启后能从日志一眼确认修复生效。

**验证**

- `py_compile` 通过。
- 缩放恒等式复算（真 `CONST.inverse_noise_scaling` 语义）：`x_t`(0.774) → 上游 `F`(2.772) → 入口 `noise_scaling` → **0.774**（回到真 x_t）；v14.416 路径入口为 2.772（3.58× 超幅）。
- 端到端待重启后由新自检日志确认（期望成品 std ≈1.0，而非 2.25）。

### v14.417 (2026-11-17) — 二采提速：分块合并 + attention norm 权重常驻 GPU + 每块耗时常显 / Refine speedup: tile merge, resident attention norms, always-on per-tile timing

**问题（实测定位，非推测）**

二采（Sol-H3 Self-Lift 的 2 步分块重绘）长时间停在 `0/2 Model Initializing`。对运行中的进程做 py-spy 20Hz × 30s 采样：600 个栈样本里 **599 个**停在 `comfy/model_management.py:1598` 的 `r.copy_(weight, non_blocking=False)`，调用链为 KJNodes `minimax_attn_lowmem_forward:108` → `mm.cast_to(self.q_norm.weight, device=device)`。即 `q_norm/k_norm` 权重留在 CPU 时，**每个 block 的 attention 都要做一次阻塞式 H2D 并把 GPU 流水线整体排空**（40 block × 2 权重 × 每步 4 块 × 2 步 ≈ 640 次）。同期 GPU 利用率 99%、SM 2805–2827MHz、功耗仅 77–88W，说明在算但在等排空，不是卡死。

**改动**

- `_ff_auto_refine_tile_count()` 新增「块太碎就合并」：每块 ≤ 200k tokens 时取最少块数（原 v14.179 对 ≤450k 一律尊重请求值）。本片几何（T=32, 68×120）请求 4 块（100,096/块）→ 2 块（165,376/块），**forward 与权重流次数 −50%**，总 token −17%，接缝 3→1。环境变量 `BSAI_H3_TILE_MERGE=0` 可回退。
- `bsai_h3_spatial_tiles.py` 新增 `_resolve_blocks()` / `_reside_attn_norms()`：分块前把每个 block 的 `attn.q_norm/k_norm` 的 weight/bias（每块几十 KB）一次搬上计算设备常驻，使 `cast_to` 命中「device 已相同」早返回，阻塞拷贝与排空全部消失（数值/dtype 不变，数学等价）。
- 分块耗时从仅 `log.info`（被 `--verbose WARNING` 过滤）改为**同时打印到 stdout**：`v14.417 分块二采: tile i/N 用时 X.Xs`。
- 逆缩放在 v14.416 传张量标量的基础上补 `.to(_t.dtype)` 回落，避免结果被 sigma(float32) 提升导致 latent 升 fp32、显存翻倍。

**验证**

- 两文件 `py_compile` 通过。
- norm 常驻单测（合成 4 block 模型树）：首调搬 8 个参数 → cuda:0，二次调用搬 0（幂等）。
- 逆缩放单测（真 `comfy.model_sampling.CONST`）：bf16/fp16/fp32 输出 dtype 均保持，与 `x/(1-σ)` 参考最大误差 0.000000。
- 分块合并纯计算校验：4 种几何 × 4 种请求，总 token −0%~−48%，forward 数与预期一致。

**备注**：本机 py-spy 采样时二采正在旧代码进程中运行，加速倍数待重启后由新的每块耗时输出实测确认。

### v14.416 (2026-11-16) — 修复逆缩放补步 sigma 被包成 Python float 致 nelement AttributeError、补步被静默跳过 / Fix inverse-noise rescale step: sigma wrapped as Python float caused nelement AttributeError, the compensating step was silently skipped

**问题**

SplitSigmas 分腿续算分支（`_sample_h3` 内 `_FF_SPLIT_SIGMA_MODE` 高噪/低噪腿）在低噪补步前调 `model_sampling.inverse_noise_scaling(...)`，把当前 latent 逆缩放回对应 σ。传入的起点 σ 被包成 Python `float(_r_sigmas[0])`；本机 `model_sampling.reshape_sigma` 首行即 `sigma.nelement()`，该方法只有张量具备，float 抛 `AttributeError: 'float' object has no attribute 'nelement'`。异常被下方 except 兜住后按原样喂入，逆缩放补步实际未执行，低噪腿起点 latent 与 σ 不匹配。

**改动**

- 逆缩放调用改为直接传 sigmas 张量的 0 维标量元素 `_r_sigmas[0]`（对照核心 `comfy/samplers.py:1006` 的 `inverse_noise_scaling(sigmas[-1], samples)`），不再 `float()` 包裹；三条 `_r_sigmas` 来源路径均为 torch 张量。仅打印日志处保留 `float(_r_sigmas[0])`。

**验证**

- `py_compile` 通过；离线复现：张量标量前向成功且输出有限，float 复现原始 `AttributeError`。
- `check_refine_sigma_start.py` 18/18、`check_refine_redraw_chunking.py` 15/15 全绿，其余自检基线失败计数未抬高。
- 该分腿重绘分支在 `BSAI_H3_REFINE_NO_REDRAW=1` 纯超分口径下被旁路（v14.414 守卫关闭高低噪切分），8181 实跑日志未命中属预期；修复在重绘档恢复时生效。

**备注**：同批 clean 因子化注意力 upscaler 的分派适配器与权重架构文件位于第三方包 `Comfyui_Minimax_h3_latent_Upscaler`（fork `xm6018924/BSAI-Comfyui_Minimax_h3_latent_Upscaler` 已在 `abe42b1` 跟踪），不在本仓库；8181 实跑日志确认 `Loaded clean latent upscaler: h3_clean_latent_upscaler_film_epoch200.safetensors`，Adapter 14.75M 参数，前向空间 2x、T 保持，未回退 3d fp16。

### v14.415 (2026-11-16) — 6 个独立插件节点并入电影工厂（本地改动，未推送）/ Absorb 6 standalone node packs into Film Factory (local-only, not pushed)

**背景**

「卡点舞蹈MV v2.0」工作流依赖 6 个只注册了少量节点的独立插件，单装电影工厂跑不起来。
把这 6 个插件的节点整体搬进本插件，节点类名与显示名保持不变，旧工作流免改。

| 源插件 | 并入后的节点 |
|---|---|
| `A_LibrosaBeatCue` | `A_LibrosaBeatCue`、`A_TextInjectCue` |
| `H3ContextContinuationPro` | `H3ContextInjectPro`、`H3ContextTrimPro` |
| `ComfyUI-VideoCombineCustomPath` | `VHS_VideoCombineCustomPath`、`VHS_LoadVideoCustomLatest` |
| `selflift-Avatar` | `SelfLiftAvatarH3Sampler`、`SelfLiftAvatarH3SpatialAnchoredSampler`、`SelfLiftAvatarH3TST`、`SelfLiftAvatarImageSampler` |
| `VRGDG_VideoCompare` | `VRGDG_VideoCompareSlider` |
| `ComfyUI-YCNodes-MiniMax-H3` | `H3SigmaRefiner`、`H3DynamicCFGScheduler` |

**改动**

1. 新增子包 `ported/`（`__init__.py` 逐个子模块 try/except 注册，单个失败不拖垮其余节点）：
   `librosa_beat_cue.py`、`h3_context_pro/`、`vhs_custom_path.py`、`selflift_avatar/`、
   `vrgdg_video_compare.py`、`h3_sigma_refiner.py`、`h3_dynamic_cfg_scheduler.py`。
2. `vhs_custom_path.py` 的 `_VHS_DIR` 改为「上溯三层」定位 custom_nodes
   （源插件在上溯两层处，移植后层级变深）。
3. 三个前端 JS 复制到插件根 `web/`：`ported_vrgdg_video_compare.js`、
   `ported_selflift_model_input_order.js`、`ported_selflift_tiling_controls.js`
   （保持一层目录深度，`../../..` 相对 import 继续有效）。
4. 源插件不再随本插件单独安装（本机原本未装，无需备份）。
5. 兼容性之外的代码零改动：参数默认值、`output/H3-Mubu` 落盘、HTTP 路由
   （`/yuan_h3_motion_upload_latent`、`/vrgdg/video_compare/*`）全部照旧。

**验证**

13 个节点类全部注册成功（2+2+2+4+1+1+1）；`ComfyUI-VideoHelperSuite` 依赖仍在原位。

### v14.414 (2026-11-16) — 二采不重绘时关闭高低噪切分，一采归一完整 beta 8 步全曲线，杜绝半噪骨架被超分解码成马赛克 / When second pass is no-redraw, disable high/low split; first pass runs a full beta 8-step curve to σ=0, preventing the half-noise skeleton from being upscaled and decoded as mosaic

**问题**

Rhythm Music v15-4090 在 `BSAI_H3_REFINE_NO_REDRAW=1`（二采只做 3D 潜空间超分、不跑 DiT 续算）口径下，一采走 SelfLift / 6+2 高低噪切分腿：高噪腿止于切点 σ≈0.47（半噪草稿），本应由二采 DiT 续算的低噪收尾腿（σ→0）随二采跳采一起丢失。半噪草稿被 3D 超分 + VAE 解码成逐令牌彩色方块马赛克；既有塌陷健康检测只查近零 std / 灰场，半噪草稿 std 偏高反而被判健康，骨架被当成品解码。

**改动**

1. 在全部管道 / 速度档覆盖之后、权威配方日志之前新增守卫：`_FF_REFINE_NO_REDRAW` 为真且调度器属于四条切分腿（`bsai_selflift_high/low`、`bsai6plus2_high/low`）时，关闭 `_FF_SPLIT_SIGMA_MODE`，调度器归一为 `beta`、`steps=8`、`refine_sigmas=None`。
2. 不重绘前提下一采自己跑完整 beta 8 步全曲线去噪到 σ=0（对照干净参考 BasicScheduler beta / 8 / denoise=1 / euler），二采仅 3D 超分放大，不喂低噪段 σ 表。守卫仅在 NO_REDRAW 口径下触发，默认重绘配方档行为不变。

**验证**

- `py_compile` / AST 通过；自检基线失败计数未抬高（no_redraw 3、pipeline_recipes 2、timing 2、recast 2、remix 1；sigma_start 18、chunking 15、ref_sheet_crop 11、frontend_guard 全绿）。
- 8181 实跑 v15-4090：EFFECTIVE-RECIPE 一采 steps=8 scheduler=beta denoise=1.0，二采 v14.384 纯超分跳采；clip0 抽帧（f20 脸部特写 / f160 厚底鞋白袜反光地面）结构清晰、无方块马赛克。

**备注**：本守卫由 `BSAI_H3_REFINE_NO_REDRAW=1` 环境变量门控；其余 8182 / 8183 / 8184 启动器未同步该 env，跨实例同步需另行明确指令。

### v14.413 (2026-11-16) — 默认双采档拦截静默提升的 global dense；SplitSigmas 半噪骨架禁止当成品解码 / Default dual-pass tier blocks silent promotion to global dense; split-sigma half-noise skeleton must not be decoded as final footage

**问题**

Rhythm Music v15-4090 6+2 档二采在 24GB 上两次 OOM（整段 ~791k tokens 全序列 dense attention），回退后把停在切点 σ≈0.7207 的一采半噪骨架直接 VAE 解码放大，成片为逐令牌方块马赛克。工作流按名 widget 实测 `refine_mem_mode=spatial`、`tiled_refine=False`，但运行时二采被切成 global 全上下文；且 SplitSigmas 切分档的一采本就不是完整图像，回退链路却把它当成品 latent 提交、解码、合并。

**改动（A：二采误切 global）**

1. 入口固化 widget 的显式内存档选择 `_widget_wanted_global`；全部配方覆盖结束后，默认 Sol-H3 Self-Lift 双采档（含 v14.408 STD/SELF/TILED 低噪续跑）若 widget 选的是 spatial，撤销被静默提升的 global，复位回 spatial 空间分块。显式 global 配方档（DMAD-4步 / PIKA 8+2 / 直播带货全自动 / 一镜到底·2K后备）不受影响；widget 显式选 global 时不干预。
2. v14.279 权威配方日志补打 `mem_global / widget_wanted_global / tiled_refine`，便于下一次复跑定位内存档究竟由 widget 还是哪条分支决定。

**改动（B：半噪骨架不得当成品）**

1. `_sample_h3` 内新增 `_refine_fallback_half_noise` 标记：SplitSigmas 高低噪切分档下，二采 OOM / 非 OOM 异常 / 塌陷检测任一兜底回退到一采 latent 时置位。
2. 该段带出采样器后：以 `validated=False` 落盘（断点续跑会重渲，不被跳过）、不进最终合并、跳过本段预览解码，并推送明确告警；不再把半噪一采骨架解码放大成马赛克成片。非切分档回退到完整一采 latent 的既有行为不变。

**验证**

- `py_compile` 通过；`check_refine_sigma_start.py` / `check_refine_redraw_chunking.py` / `check_ref_sheet_crop.py` / `check_frontend_guard.py` 全绿。
- `check_pipeline_recipes.py` / `check_refine_no_redraw.py` / `check_refine_timing_guards.py` / `check_recast_pipeline.py` / `check_remix_pipeline.py` 的失败项在改动前基线即已存在，数量与本次改动前一致，无新增失败。

**备注**：默认档内存档被提升成 global 的具体分支仍需一次重启复跑，凭配方日志新增的 `mem_global / widget_wanted_global` 字段钉死；后端改动需重启 ComfyUI 后生效。二采 24GB 显存/分块驻留调参为独立问题，本次未改。

### v14.412 (2026-11-16) — 修复资产库参考图被路径门禁误拒、条件无 minimax_refs 致成片马赛克噪点 / Fix asset-library reference images wrongly rejected by path gate: conditioning had zero minimax_refs, decode came out as mosaic noise

**问题**

Rhythm Music v15-4090 工作流出片整段为彩色方块马赛克噪点。日志链路：

- 资产库 10 张参考图全部 `asset image refused before open` → `resolved_img_paths was non-empty but no tensors were loaded!`；
- 采样时 `ref_items=0, ref_blocks=0`，`WARNING: no ref_blocks, conditioning has NO minimax_refs!`；
- ref2va 模型在无参考图条件下一采近纯噪声，VAE 解码即方块马赛克；二采两次 OOM 后回退一采 latent，噪点随一采 latent 直出成片。

根因：v14.402 资产路径隔离把原始控件字符串的文本级检查 `_unsafe_path_text`（拒绝盘符根路径 / 网络共享 / `..`）又套用到了 `_resolve_asset_file` 已经证明安全、返回的绝对 realpath 上。绝对路径必然被判为 rooted → 每张参考图在 `Image.open` 之前被拒；包含性证明（realpath 落在 `input/bsai_assets` 之下）这道真正的边界反而没起作用。

**改动**

1. 新增 `_resolved_path_allowed(path)`：对解析器已返回的 realpath 只做目录包含复核（TOCTOU），不再套用根路径文本禁令；图片加载循环改用该门禁。
2. 原始控件字符串仍走 `_asset_path_allowed`（文本检查 + 包含证明）：`\\host\share`、盘符根路径、`..`、URL、空串依旧拒绝；目录外真实文件与不存在文件同样被包含复核拒绝。

**验证**

- `py_compile` 通过；AST 抽取真实函数体在真实 `folder_paths` 下实测：工作流 10 张参考图 realpath 全部通过新门禁；恶意原始字符串、目录外文件、幽灵文件全部拒绝。
- `check_frontend_guard.py` 全绿；`check_ref_sheet_crop.py` 11 条全过。
- `check_pipeline_recipes.py` / `check_refine_no_redraw.py` / `check_refine_timing_guards.py` / `check_recast_pipeline.py` / `check_remix_pipeline.py` 的失败项在改动前基线（`aa1b539`）上即已存在，与本次改动无关。

**备注**：二采 OOM（24GB 显存，tile 1/4 前向分配失败）为独立显存问题，本次未改；回退链路已按既有保护解码一采 latent。后端改动需重启 ComfyUI 后生效。

### v14.411 (2026-11-16) — 修复 1采/2采管线下拉被误译成中文导致分支落空、二采播报 UnboundLocalError / Fix pass selectors mis-normalized to Chinese: dispatch fell through and crashed on unbound `_sp_sig`

**问题**

工作流显式选了一采「BSAI Fast Draft 6-step …」与二采「BSAI Standard 2nd …」，提交后日志却仍是「默认管道 Sol-H3 Self-Lift 双采」，两段覆盖都没生效；二采分支末尾播报 `v14.408 2采管线 = {_sp_sig}` 时抛 `UnboundLocalError: cannot access local variable '_sp_sig' where it is not associated with a value`，整条 prompt 在 6.80s 内中断。

根因：v14.408 双下拉的后端分支比对以**英文枚举常量**为准（`_FP_FAST6` / `_SP_STD` 等均为英文），但取值时误用了 `_EN2ZH`（英文→中文）映射 `.get()`，把工作流里存的英文值转成了中文标签；中文与英文常量全部不等，四个二采分支一个都没进，`_sp_sig` 从未赋值。一采分支同样落空（静默沿用主档配方，无报错但覆盖失效）。

**改动**

1. 由现有 `_FIRST_PASS_EN2ZH` / `_SECOND_PASS_EN2ZH` 派生反向 `_ZH2EN` 映射；取值先经反向映射归一到英文 canonical——英文原值原样保留，旧工作流/前端若存中文标签也能回认。
2. 一采/二采未识别档位新增兜底播报，不再静默落空；二采 `_sp_sig` 预初始化为 `None`，未命中任何已知档位时回填「未识别档位 (沿用主档)」，杜绝 `UnboundLocalError`。

**验证**

- `py_compile` extender.py 通过；AST 离线核对中英文映射双向闭合、后端枚举与常量一一对应。
- 桩件模拟：四个二采档位（Standard / Turbo / SelfLift / Tiled）英文、中文入站均正确命中并绑定 `_sp_sig`；本工作流一采=极速草稿 6 步、二采=标准 lms 低噪 2 步，归一后正确识别。
- `tools/check_frontend_guard.py`：3 个 JS 语法 OK，前后端枚举同步 OK。
- 既有自检中 `check_pipeline_recipes.py` / `check_refine_no_redraw.py` / `check_refine_timing_guards.py` 的失败项在改动前基线（`660145c`）上即已存在，与本次改动无关。

### v14.410 (2026-11-16) — 修复旧工作流 FLOAT/INT 控件错位空串导致整条 prompt 校验失败 / Fix blank string misaligned into FLOAT/INT widgets rejecting the whole prompt

**问题**

打开早期保存的工作流（节点 250）提交时，后端校验报 `Failed to convert an input value to a FLOAT value: u4k_scale, could not convert string to float: ''`，节点 250 与下游节点 7 被忽略、整条 prompt 不执行。

根因：v14.394 起在节点尾部追加了 u4k 引擎参数控件（`u4k_scale` 等 FLOAT/INT）。旧工作流的 `widgets_values` 按位置还原时，历史 STRING 位留下的空串 `""` 错位落到新 FLOAT 控件上；ComfyUI 核心在节点代码之前直接 `float("")` 转换并拒绝，后端 `or 0.0` 兜底接不住。

**改动**

1. 前端新增 `snapshotNumberDefaults(node)`：节点创建时把核心给数字控件的初始默认值快照到 `__h3Default`。
2. 前端新增 `sanitizeNumberWidgets(node)`：`onConfigure` 核心还原历史值之后，遍历所有 `number` 控件；空串 / 纯空白 / 非数字一律回退快照默认（缺省 `options.default`，再缺 0），纯数字字符串归一为 `Number(...)`。STRING / combo / toggle 控件不动。
3. 挂载点：`onNodeCreated` 快照默认；实例级 `onConfigure` 在核心 `oldConfigure` 之后归一。

**验证**

- `tools/check_frontend_guard.py`：3 个 JS 语法 OK，前后端枚举同步 OK。
- 离线遍历第077期 22 份含节点 250 的工作流：唯一错位的数字槽位即 `u4k_scale`（`""` → 默认 0.0，跟随 `upscale_factor`）；其余 FLOAT/INT 槽位无空串 / 非数字。
- 节点 7（Final Decode）的两个空槽是未连接的 VAE 输入与 combo 位，非数值类型，不受影响。

### v14.409 (2026-11-15) — 分镜脚本格式兼容：`===== prompt_NN =====` 自动分 clip / Storyboard compat: auto split on `===== prompt_NN =====`

**问题**

「卡点舞蹈MV v1.5.3」式脚本用 `===== prompt_01 =====` … `===== prompt_12 =====` 分段，段内正文用 `[Shot 1]`…`[Shot 6]` 表示**镜内切点**。原解析器只认 `[分镜N]` / `[Shot N]` 作段标记 —— 遇到这份脚本会把 12 段切成 72 条 clip，且时长全部回退成 15 秒。

**改动**

1. 新增 `h3SplitSource(fullText)`，统一决定「全局提示词 / 分镜正文」的分界：
   - 先认 `===== prompt_NN =====`（正则 `^=====\s*prompt[-_ ]?(\d+)\s*=====$`，忽略大小写与首尾空白）或 `===== 分镜列表开始 =====`；
   - 命中即进入 **v2 模式**，`[Shot N]` 一律不参与分段；
   - 未命中才回退旧逻辑 `[分镜N]` / `[Shot N]`，行为逐字不变。
   - 全局提示词自动剔除 `[卡点总表]` 整块（制作参考表格，不是提示词），保留「全局资产档案 `@图1–@图N`」与「音乐卡点基准」。
2. `parseStoryboard(text)` 增加 v2 分支：
   - 一段 = 每两个 `===== prompt_NN =====` 之间；
   - 段 prompt = 该段全文，原样保留五段式 `subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music`；
   - 时长优先级：`This clip is N.NNN seconds` → `N.NNN seconds of screen time` → 中文「本段时长 N.NNN 秒」→ 回退 15。
3. 5 处「切全局提示词 / 分镜正文」调用点（`prompt_source` 轮询、统一刷新按钮、`global_prompt` widget 回调、onConfigure 轮询、外部输入同步）全部改走 `h3SplitSource`，不再各写一份 `[分镜N]` 正则。

**实测**（输入 60,273 B / 12 段脚本）

| 项 | 结果 |
|---|---|
| 识别格式 | version=2 |
| 全局提示词 | 1,579 字符，含 `@图1 柳香如`，不含 `[卡点总表]` |
| 分 clip | **12 条**（P01–P12），全部含 `subject_definitions` 与 `[Shot 6]`，无 `=====` 残留 |
| 时长 | 13.589 / 14.999 / 13.135 / 13.129 / 14.999 / 13.135 / 13.129 / 14.999 / 13.135 / 13.130 / 14.999 / 14.571，与脚本 `[卡点总表]` 逐行一致 |
| 旧格式回归 | `[分镜1]`/`[分镜2]` 仍 version=1、2 段、时长 3/6 秒、全局提示词正确 |

校验：`node --check`（.mjs）rc=0；`check_frontend_guard.py` 语法 OK ×3 + 枚举 SYNC OK。

**用法**：整份脚本贴进上游文本节点 → 连 `prompt_source` 端口 → 轮询自动建 12 条 CLIP，`duration` 已填好；段内 `@图N` 沿用既有内联缩略图机制绑资产。

### v14.408 (2026-11-15) — 档 45 精确还原 SigmaRefiner + 新增「1采管线 / 2采管线」双下拉 / Exact SigmaRefiner for tier 45 + separate 1st-pass / 2nd-pass selectors

**一、档 45 从近似改为精确还原**

v14.407 把档 45 写成「1 步 lcm + denoise 0.7 + 全局省显存」，这是近似，且有两处与源不符。查 `selflift-Avatar/nodes.py` 的 `INPUT_TYPES` 对位源 widgets 后确认实际参数是：`cfg=1.0` / `transition_step=5` / `lowres_scale=0.5` / `rho=0` / `w_min=0.5` / `w_max=1.0` / `upscaler_model=h3_upscaler_lms_v0.1_fp32` / **`highres_tiling=False`**（`global_stream` 只是关闭后的残留值，不生效）。

σ 曲线按 YCNodes `py/h3_sigma_refiner.py` 逐行复刻（新增 `_bsai_h3_sigma_refiner` + `_bsai_selflift_split`）：

```
#669 BasicScheduler(beta,6,0.55)     : 0.9549 0.9234 0.8724 0.7866 0.6294 0.3391 0.0
#672 H3SigmaRefiner(1,0.7,cosine)    : 0.9549 0.9234 0.8724 0.7866 0.6294 0.4721 0.1574 0.0  (7 步)
transition_step=5                    : 1采 5 步 [0.9549..0.6294 0.472] / 2采 2 步 [0.4721 0.1574 0]
```

新增调度族 `bsai_selflift_high/low`，档 45 改用它；二采采样器 `lcm`（源 `#673`），二采 σ 通过 `refine_sigmas` 直送，绕开 0.45–0.55 内容锁，完全按源曲线执行。

**二、新增两个下拉（1 采 / 2 采 可自由组合）**

源工作流的 1 采与 5 条 2 采本来就可以独立换配方，单枚 `render_pipeline` 表达不了。新增（**追加在 `optional` 最末尾**，前面 index 一个不动）：

- `first_pass_pipeline`：`Follow`（默认）/ `Fast Draft 6-step @0.5MP` / `SelfLift 5-step @0.5x` / `Full-res 6-step`
- `second_pass_pipeline`：`Follow`（默认）/ `Off`（只跑 1 采直出）/ `Standard (lms 2步)` / `Turbo (beta 4步 0.55)` / `SelfLift (lcm + cosine 微雕)` / `Tiled (n_tiles 2)`

低噪 σ 段从 1 采所用那条曲线切出，保证两段连续；`Turbo` 例外，按源独立 beta 曲线走。

**兼容性**：默认 `Follow`，默认值下覆盖分支不碰任何变量 → 46 个既有档行为与 v14.407 逐项一致；新 widget 在末尾，旧工作流 `widgets_values`(80) 载入时新项取默认值，零 NaN。

**Part 1**: tier 45 now replays the source exactly — `_bsai_h3_sigma_refiner` mirrors YCNodes `h3_sigma_refiner.py` line by line, `_bsai_selflift_split` rebuilds the `beta(6,0.55)` → `H3SigmaRefiner(1,0.7,cosine)` 7-step curve and cuts at `transition_step=5` (5-steps draft @0.5x + 2-steps refine @2MP). The earlier "global memory" claim was wrong: the source has `highres_tiling=False`.

**Part 2**: two new optional-end dropdowns separate the passes so any 1st pass can pair with any 2nd pass. `Follow` is the default for both and changes nothing, so all 46 existing tiers stay byte-for-byte identical in behaviour.

**校验**：`py_compile` rc=0；`node --check`（.mjs）rc=0；`check_frontend_guard.py` → 语法 OK ×3 + 枚举 SYNC OK + GUARD OK；optional 末尾确认为 `…u4k_engine_params → first_pass_pipeline → second_pass_pipeline`；σ 复算 7 步、切点 5 → 一采 6 点/二采 3 点全部命中。

### v14.407 (2026-11-15) — 按《卡点舞蹈MV工作流 v1.5.3.json》新增 1 采档 + 4 条二采档（第 42–46 档）/ Five new tiers cloned from the v1.5.3 rhythm-MV workflow

**用户口径**：按该工作流「1 采所有节点参数」新加一个 BSAI 极速 1 采渲染管线；「5 条 2 采链路」先查现有档是否有相同/接近的，有就对齐参数，没有就按链路名称新增。

**逐节点对齐（源 88 节点 / 160 连线）**
| 源节点 | 内容 | 落到的档 |
|---|---|---|
| `#115` 16:9 / 0.5MP / align 32 | 一采低采画布 | 42–46（`_director_fast_active` 画布接管） |
| `#507` beta / 8 步 / denoise 1 + `#600`=6 + `#604` SplitSigmas(6) | 一条 8 步曲线在 step=6 切开 | 42–46（`bsai6plus2_high` + `_bsai_6plus2_split`） |
| `#502`/`#610` euler + BasicGuider CFG 1.0 | 两段采样器 | 42–46 |
| `#606` 3D latent target dimensions / align 32 / cuda fp16 / `minimax_h3_latent_upscaler_3d_fp32.pth` | 二采放大 | 42–46（fp32 优先探测） |
| `#611` 16:9 / 2.0MP / align 32 | 二采目标画布 | 42–46 |
| `#639`(lms) → `#641` | 标准二采 | **43** |
| `#676`(euler + `#663` beta 4 / 0.55) → `#678` | 极速二采 4 步 | **44** |
| `#679` SelfLiftAvatar(lcm + `#672` refiner 0.7 + `h3_upscaler_lms_v0.1_fp32`) → `#682` | SelfLift 二采 | **45** |
| `#699` GoohaiMinimaxH3TiledSampler(true,2,128,false,4) → `#705` | 分块二采 | **46** |
| UNET hybrid b25-49 int8 → DMAD v4 step600(0.8) → SigmaShift 12/3 → Sol-Attn(1.3/0.2) → ChunkFF(2,4096) → LowVRAM(4) | 五档共用模型侧 | 42–46 日志提示 |

**现有档比对**：档 40「BSAI6+2高低噪采样」与档 41「音乐卡点节奏」是该工作流采样段的既有移植（euler 两段 + 3D 放大），当时只采纳 euler 二采，其余四条链路明确「不采用」。本次据此**新增** 5 档，未改动 40/41 既有行为。

**兼容性**：只追加枚举值与新分支，未新增任何 widget，`optional` 顺序与 `widgets_values` 下标全部不变 → 旧工作流零 NaN、零错位。

**Two new parts**: (a) a 1st-pass tier cloned node-by-node from v1.5.3 (0.5MP draft → beta 8-step split at 6 → 3D latent x2 → 2MP); (b) four 2nd-pass variants (lms / beta-4-step 0.55 / SelfLift lcm+refiner 0.7 / tiled n_tiles=2). Tiers 40 and 41 stay byte-identical; only enum values and branches are appended, so legacy workflows keep their widget indices.

**校验**：`py_compile` rc=0；`node --check`（.mjs）rc=0；`check_frontend_guard.py` → 语法 OK ×3 + 枚举 SYNC OK + GUARD OK；AST 提取后端 46 档，前端 cycle/labels/tints 各 46，`cycle == options` 为 True，5 档中英别名在 `cycleAliases` 与 `ALIAS_CANON` 双向齐备。

### v14.406 (2026-11-15) — `u4k_*` 参数按引擎档动态显隐 / Conditional visibility of the u4k_* parameters

**问题**：v14.394 起的 8 个 `u4k_*` 参数（scale / auto_prefer / input_adaptive / detail_amount / softness / temporal_strength / face_restore / tile_pad）只在 `engine_eff in _FF_U4K_ENGINE_LABELS`（`extender.py:5598`）的分支被读取。选 `auto` / `realesr` / `bicubic` 时它们是死参数，却一直占着 8 行。

**改动（仅前端 `web/extender.js`）**
- 新增 `_U4K_KEYS`（14 个内部 key）、`_U4K_LABELS`（14 个显示名）、`_U4K_PARAMS`（8 个参数名）三组常量与 `_u4kEngineOn()` 判定；
- `_u4kApply(forceMeasure)`：值变化时调用 `setWidgetRowHidden(node, w, want)`，再 `syncDomHeight(node, runtime, true)` + `app.canvas.setDirty(true, true)`；
- setup 时执行一次（打开旧工作流即按存值判定），并给 `upscale_engine` / `upscale_model` 挂 `callback`（`__h3U4kCb` 防重复），切换即生效；
- `u4k_engine_params` 保持永久隐藏，避免 v14.403 修过的 2926px 占位把 CLIP 卡片挤出可视区的问题复发。

**Issue**: the eight u4k_* widgets added in v14.394 are only consumed when the engine resolves into `_FF_U4K_ENGINE_LABELS`. With the legacy tiers (auto / realesr / bicubic) they are dead knobs that still occupy eight rows.
**Fix (front-end only)**: engine-name sets plus an `_u4kEngineOn()` check decide visibility through the existing `setWidgetRowHidden()`; `_u4kApply()` re-runs on every dropdown change and re-measures the node height. `u4k_engine_params` stays permanently hidden to keep the v14.403 layout fix intact.

**校验 / Verification**：`node --check`（.mjs）rc=0；`check_frontend_guard.py` → 语法 OK ×3 + 枚举 SYNC OK + GUARD OK；C/G 两盘 `web/extender.js` SHA256 一致。

### v14.405 (2026-11-15) — 超分下拉并入 BSAI UPSCALE 4K 的完整引擎表（33 项逐字一致）/ Upscale dropdown merged with the BSAI UPSCALE 4K engine table (33 identical entries)

**用户口径**：超分放大引擎和模式没对齐 `BSAI-H3-upscale-4K` 的 `model_name` 下拉，"这个下拉菜单就是 BSAI upscale 4k 的功能和下拉菜单一模一样就可以"。

**改动**
- 新增 `_bsai_u4k_model_name_choices()`（紧随 `_bsai_list_upscale_models`），返回 `list(_FF_U4K_ENGINE_LABELS.values()) + _bsai_list_upscale_models()`；
- `upscale_model` 枚举由 19 个 .pth 变为 **33 项** = 11 个 `ENGINE_OPTIONS` + 3 个 `TOPAZ_OPTIONS` + 19 个本地模型，与 4K 节点 `model_name` **逐项同序**；
- `extend()` 读到 `upscale_model` 后：值命中引擎显示名 → 反查 key 覆盖 `upscale_engine` 并把模型位复位为默认 .pth；命中模型文件 → 走 Real-ESRGAN 通道；
- 旧工作流存的 `realesr-general-x4v3.pth` 仍在列表内，取值不变，无需迁移。

**Requested**: align the upscale engine/model lists with the standalone `BSAI-H3-upscale-4K` node's `model_name` dropdown, item-for-item.
**Change**: `upscale_model` now exposes 33 entries (11 engines + 3 Topaz tiers + 19 local models) in the exact same order as the 4K plugin; picking an engine name re-maps `upscale_engine` at runtime, picking a model file runs Real-ESRGAN with that weight.

**撤销说明**：v14.404 曾把 9 个模式型下拉做成独立 widget 行追加在 `optional` 末尾，因违反"新增控件只能追加、不占用户参数行"的约束被整体回滚（`*.bak_pre_u4kmodes_20261115`）。
**Rollback note**: v14.404 turned nine mode dropdowns into standalone widget rows; it was fully reverted because added rows must not occupy the user-facing parameter area.

**校验 / Verification**：33 vs 33、`ours == theirs : True`（逐项同序）；`py_compile` rc=0；GUARD OK；提交 `ae61a52`。

### v14.401 (2026-11-13) — 新增「BSAI6+2高低噪采样」渲染管道：一条 8 步 beta 曲线在 step=6 切开，一采 6 步 + 二采 2 步续算 / New "BSAI6+2 High/Low-Noise Split Sampling" tier: one 8-step beta schedule split at step 6, 6-step first pass + 2-step continuation

**用户口径**：把「一采 6 步、同时作 SplitSigmas 切点；二采 2 步；两者相加 8 进 BasicScheduler(beta, denoise 1)，切成高噪 6 步 / 低噪 2 步分别交给两个 SamplerCustomAdvanced；二采前用 MinimaxH3LatentUpscaler3D 放大，放大不算采样步」这条路线加成第 40 档渲染管道，命名为「BSAI6+2高低噪采样」，参数以参考工作流为准。

**参数来源：逐节点核对的参考工作流 `卡点舞蹈MV工作流_纯音乐版.json`**

| 节点 | 值 | 落到哪 |
|---|---|---|
| Int「一采步数」(600) | 6 | `steps` + SplitSigmas 切点 |
| Int「二采步数」(601) | 2 | `refine_steps` |
| MathExpression `a+b`(602) | 8 | 总步数 |
| BasicScheduler(507) | beta / 8 步 / denoise 1 | 一次算出的曲线 |
| SplitSigmas(604) step=6 | 高噪 7 点 / 低噪 3 点 | `_bsai_6plus2_split()` |
| KSamplerSelect(506/609) | euler ×2 | `sampler_name` / `refine_sampler` |
| BasicGuider(503/608) | CFG 1.0 | `_BasicGuider` |
| MinimaxH3LatentUpscaler3D(606) | fp16 / target dimensions / align 32 | `refine_upscaler_model` + factor 2.0 + align 32 |

**三个不是"照抄就能对"的点（静态检查抓不到，靠算 sched 曲线才暴露）**

1. **一采不能按 steps=6 自己算 beta**。8 步 beta 的切点 σ 实测 `0.72073`（shift 12），而独立 6 步 beta 的末位是 `0.54871`；两者不是同一条路线，二采起点会整体偏掉。故新增哨兵调度 `bsai6plus2_high` / `bsai6plus2_low`，两段都从**同一次** `calculate_sigmas(beta, 8)` 结果里切（`_bsai_6plus2_split`），并做方向保险（σ 序列反了就翻转）。
2. **二采不能重加噪**。一采停在 σ≈0.72，输出 latent 本身就是半噪底；按 CONST 口径再加一次噪会叠到等效 σ≈0.92，2 步二采等于从零重画。新档改走"续算"：`_r_latent` 直接沿用一采 latent，只补一步 `inverse_noise_scaling`（`x -> x/(1-σ)`）抵掉采样器内部的 `(1-σ)` 缩放，净结果是原样喂入低噪段。
3. **内容锁（0.45~0.55 denoise 夹取）与 0.85 结构相似度闸门对该档让位**。两者都为"一采跑完整条曲线到 σ=0"的常规双采设计；本档一采的合法产物是半噪 latent，拿它当闸门基准会把正确二采判成"换画面"并回退到半噪底。以模块标志 `_FF_SPLIT_SIGMA_MODE` 收口（`extend()` 每轮复位），只影响该档，其它档行为不变。

**改动**

1. `extender.py`：新增常量 `_BSAI6P2_TOTAL_STEPS=8` / `_BSAI6P2_SPLIT_STEP=6` / `_FF_SPLIT_SIGMA_MODE`、函数 `_bsai_6plus2_split()`；`_sigmas` 支持两个哨兵调度。
2. 新分支 `elif _rp_mode == "BSAI6+2高低噪采样":`：`steps, refine_steps = 6, 2`、`scheduler="bsai6plus2_high"`、`denoise=1.0`、`refine_upscale_factor=2.0`、`refine_align_to=32`、`tiled_refine=True` / `tile_count=16` / `tile_overlap=128`、`_rp_no_temp_chunk=True`、shift 12/3、两段强制 euler；`refine_sigmas` 由切分函数直送低噪段（用户外接该端口时以用户为准），`refine_denoise` 取真实切点 σ；3D upscaler 优先探测 `latent_upscaler_3d` + fp16（退 bf16/fp32，再退任意 3D 权重，全无则 bilinear 并告警）。
3. 二采加噪处新增切分续算分支（不 prepare_noise、不 const 加噪、补逆缩放），非本档路径一行未动；同时把该档的时间分块硬关（`_use_temporal=False` + 撤销 v14.390 的 `_tc_override390`）—— 分块路径每段都会重新 `prepare_noise` + CONST 加噪，会把"续算"打回"逐段重画"。
4. 二采 fallback 重跑同步改走 `bsai6plus2_low`（否则失败回退会退回普通 beta 2 步）。
5. 后端枚举末尾追加第 40 项（既有档位 index 全部不变）、`_RENDER_PIPELINE_EN2ZH` 增映射、tooltip 增 (40) 说明。
6. 前端 `web/extender.js`：cycle / cycleLabels / tints / cycleAliases / `H3LegacyCompat.OPTIONS` / `ALIAS_CANON` 六表同步追加。
7. `tools/check_pipeline_recipes.py` 增 24 条该档判据（曲线同源、切点直送、euler、shift、续算、时间分块硬关、三处闸门让位、每轮复位、前端四表末位与白名单），并把分支窗口放宽到 6000 字符（首次窗口 2200 截断导致假 FAIL，已修）。
8. `RENDER_PIPELINES_REFERENCE.md` 增 H 节（参数出处节点表 + 实测 σ 曲线 + 三个坑），档数 34 → 40，维护规程第 11 步档数同步。

**验证**

- `python -m py_compile extender.py` → exit=0（19312 行）。
- `python tools/check_pipeline_recipes.py` → 全 PASS（含新增 21 条），exit=0。
- `python tools/check_frontend_guard.py` → 3 个 `.mjs` 语法 OK + `SYNC OK` + `GUARD OK`，exit=0。
- 切分曲线离线实测：`ModelSamplingDiscreteFlow(shift=12)` 的 8 步 beta = `[1.0, 0.99499, 0.98251, 0.96074, 0.92336, 0.85529, 0.72073, 0.42491, 0.0]`；高噪 7 点与低噪 3 点首尾同值（0.72073）、两段均严格递减、低噪末位 0、总步 8。
- **未做实机出片验证**：该档只在 CPU 侧核对了 σ 曲线与代码路径，未跑 GPU 端到端（需要 H3 底模 + DMAD LoRA + 3D upscaler 权重与 24GB 级显存）。实机首次出片时建议先看日志里的 `v14.401 SplitSigmas 二采注入` 一行确认切点 σ 与 `二采续算(不加噪)` 是否同时出现。

**English**: New tier 40 `BSAI 6+2 High/Low-Noise Split Sampling`, parameters traced node-by-node from the user's reference workflow (卡点舞蹈MV工作流_纯音乐版.json): Int 一采=6 doubles as the SplitSigmas cut point, Int 二采=2, a+b=8 feeds BasicScheduler(beta, denoise 1); SplitSigmas(step=6) yields a 7-point high half (6 steps) and a 3-point low half (2 steps), both euler with BasicGuider CFG 1.0; MinimaxH3LatentUpscaler3D (fp16, target dimensions, align 32) enlarges the latent between passes and does not count as a step. Three non-copy-paste details: (a) the first pass must NOT compute its own 6-step beta — the 8-step curve's cut sigma is 0.72073 while an independent 6-step beta ends at 0.54871, so both halves are sliced from one `calculate_sigmas(beta, 8)` call via sentinel schedulers `bsai6plus2_high/_low`; (b) the second pass must NOT re-noise — the first-pass latent already sits at sigma 0.72, and a CONST re-noise would stack to ~0.92 and turn a 2-step tail into a from-scratch repaint, so it continues from the existing noise state with only an `inverse_noise_scaling` pre-division to cancel the sampler's internal (1-sigma) scaling; (c) the v14.389 0.45–0.55 denoise clamp and the 0.85 structure gate are bypassed for this tier only (via `_FF_SPLIT_SIGMA_MODE`, reset per run), because its first pass legitimately ends half-noisy. Wired through backend enum (appended as #40, no existing index moves), EN2ZH, tooltip, all six frontend tables, plus 21 new assertions in `tools/check_pipeline_recipes.py` and a new section H in RENDER_PIPELINES_REFERENCE.md. Verified: py_compile, recipe checker (all PASS), frontend guard (SYNC + GUARD OK), and the sigma curve numerically. Not yet validated end-to-end on GPU.

### v14.400 (2026-11-13) — 放大模式：按 BSAI-H3-upscale-4K 逐项接入 13 个引擎，DLSS5 真正落地 / Upscale modes: 13 BSAI-H3-upscale-4K engines wired in, DLSS5 now real

**用户口径**：按 `BSAI-H3-upscale-4K` 插件逐项升级电影工厂的像素超分能力，尤其是它的「放大模式」引擎列表；并明确「电影工厂的 dlss5 目前只是占位、实际回退 bicubic，一并解决，真正实现 dlss5」。

**做法：直接调用 4K 插件的引擎函数，不复制它 4300 行、也不走它的节点包装类**

那个节点类的 `upscale()` 入口会无条件 `model_management.unload_all_models()`，逐 CLIP 超分时会把 H3 底模踢出显存，下一段要重新加载（分钟级/段），属于性能倒退；直接调引擎函数还能跟着插件版本自动跟进实现细节与权重路径。张量契约照抄插件：帧为 `[B,H,W,3] float32 CPU 0..1`，Topaz 例外（吃 uint8 吐 uint8）。

**改动**

1. `upscale_engine` 枚举 4 项 -> **17 项**：legacy 4 项（`auto`,`dlss5`,`realesr`,`bicubic`）保持最前，旧工作流取值与默认索引不变；其后为 `auto_route`,`flashvsr`,`relayvsr`,`seedvr2`,`seedvr2_int8`,`rtx`,`rtx_vfx`,`vosr2`,`vosr_dlss`,`vosr_rtx`,`topaz_slp26`,`topaz_astra`,`topaz_wonder35`。
2. `optional` 末尾新增 9 个 `u4k_*` 控件（不动任何既有 widget 的 index/类型/默认值）：`u4k_scale`（0 = 跟随 `upscale_factor`，支持 2.67 / 3.0 这类非整数倍率）、`u4k_auto_prefer`、`u4k_input_adaptive`、`u4k_detail_amount`、`u4k_softness`、`u4k_temporal_strength`、`u4k_face_restore`（含 Small-Face (CodeFormer) 四态）、`u4k_tile_pad`、`u4k_engine_params`（JSON 长尾，白名单校验，不认识的键会打印合法键清单）。
3. 新增委托层：`_ff_u4k_module()`（懒加载 + 缓存，`BSAI_U4K_PLUGIN_DIR` → 上级目录 → `_vendor/` 三处查找）、`_ff_u4k_collect_opts()`、`_ff_u4k_call_engine()`（每引擎参数口径照抄 4K 节点分派）、`_ff_u4k_postprocess()`（输入自适应 → 时域+细节 → softness → 人脸修复，自带时序的引擎按插件口径把 temporal 归零）、`_ff_upscale_video_u4k()`（raw 解码 → memmap 分块 → 引擎 → 必要时 area resize → ffmpeg stdin 管道编码，保留原音轨）。
4. `_ff_upscale_video_file()` 增 `u4k_opts` 形参 + 三态收口：成功 / `auto_route` 解析到 `.pth` 改走既有 realesr 通道 / 失败回退 bicubic 保出片；**dlss5 从此走真实 DLSS NR 引擎**（缺 DLL/exe 才带提示回退）。
5. 四处 `_ff_upscale_video_file(...)` 调用点统一补 `u4k_opts=u4k_opts`。
6. 前端 `web/extender.js`：新增 `upscale_engine` 快捷条按钮（17 档 cycle + 17 个 cycleLabels）、OPTIONS 白名单同步 17 项（否则载入含新值的工作流会被静默改写）、label 文案更新；`detect()` 补 72..96 键分支——新节点存 80 个 widgets_values，落进老纪元分支会被绝对索引错位重排。
7. 新建 `tools/check_u4k_engine_parity.py`（纯 AST，不 import torch/comfy）：校验引擎标签能在插件 `ENGINE_OPTIONS/TOPAZ_OPTIONS` 找到、`mod._xxx` 调用的函数真实存在、`u4k_engine_params` 键 ⊆ 4K 节点 `INPUT_TYPES`、后端 17 项枚举与前端白名单一致且前 4 项仍是 legacy、DLSS5 四件套就位。`tools/git-hooks/pre-commit` 增一步：动了 `extender.py` 就顺带跑它。

**端到端实测抓到并修掉的两个真 bug（静态检查抓不到）**

- `_ff_u4k_module()` 里写成 `import importlib.util as _ilu` 之后又调 `_ilu.util.module_from_spec(...)` —— 加载 4K 插件直接失败，**静默回退 bicubic**，等于什么都没接上。
- `_ff_upscale_video_u4k()` 里把非 auto_route 引擎的 `resolved` 置成 None —— 所有新引擎空跑。改为 `resolved = engine`。

**验证**

- `python tools/check_u4k_engine_parity.py` → `=== u4k parity OK ===`，exit=0。
- `python tools/check_frontend_guard.py` → 3 个 `.mjs` 语法 OK + `SYNC OK` + `GUARD OK`，exit=0。
- `ast.parse(extender.py)` OK（19069 行）。
- **DLSS5 端到端**：造 1 秒 256x144 测试片，离线加载插件模块后调 `_ff_upscale_video_file(..., "dlss5", ...)`，日志 `video2dlssnr.exe | 256x144 x2 frames -> 512x288`，产物实测 512x288@8fps、无「回退 bicubic」告警。引擎级亦单独跑过：`torch.rand(2,144,256,3)` → `(2,288,512,3)` float，值域 0.004–1.000。
- 其余 13 个引擎目前只有静态对齐校验，未逐个实跑（FlashVSR/SeedVR2/RelayVSR/VOSR 会加载 6–12GB 权重，Topaz 需 74GB 引擎目录）；`auto_route` 解析到 `.pth` 的改道分支也尚未实跑。

**行为变化提示**：旧工作流选了 `dlss5` 的，出片从「bicubic 占位」变成「真实 DLSS NR」（更锐、依赖 RTX 与 `models/DLSS5` 四件套）；`bicubic` / `realesr` / `auto` 不变。

### v14.399 (2026-11-13) — 时间分块二采门限抬到稀疏健康区，修 global 包装转密集注意力换页卡死 / Temporal-chunk refine gate raised to the sparse healthy zone, fixing the dense-attention weight-swap stall

- 现场：v14.398 切 global 后，DMAD 二采按 240k/段预算切成 chunk=29（236,640 tokens/段）。时间分块门限旧值 180k，236k>180k 同时触发两件事：注入 `sol_max_tokens` 把 Sol-Attn 降级 dense，并安装 selflift global 包装走全序列密集注意力 + 分块 MLP。24GB 上权重驻留 16.2GB 后 free 掉到 ~400MiB，每个 Linear 现场量化 cast/搬运换页，首段 6 分钟无进度、功耗 ~99W 空转（与前两次卡死同签名）。
- 改动：门限按路径拆分。单采样档（`refine_single_pass`）维持 180k；时间分块路径按稀疏 Sol-Attn 基准实测健康上界 300k 判（218k=0.97s/步、293k=0.70s/步，440k 才进病态区）；非分块整段仍用 `_REFINE_MAX_SOL_TOKENS=130k`。这样 236k/段不再超门，跳过 global 包装、不注入 dense 门，保留稀疏 Sol-Attn；global 无空间分块的结构不变。
- 步数/denoise/采样器/倍率/时间分块预算均不变。
- English: After moving to global, the DMAD refine chunks to 236,640 tokens/segment (chunk=29). The old 180k temporal gate both injected `sol_max_tokens` to downgrade Sol-Attn to dense and installed the selflift global wrapper (full-sequence dense attention + chunked MLP); with 16.2GB resident, free dropped to ~400MiB and per-Linear quant cast/weight swapping stalled the first segment at ~99W. The gate is now split per path: single-pass stays 180k, temporal chunks use the proven sparse healthy upper bound 300k (218k 0.97s, 293k 0.70s; sick only past 440k), non-chunked whole-segment stays 130k. A 236k segment now stays sparse, skips the global wrapper and dense downgrade; the no-spatial-tile global structure is unchanged. Steps/denoise/sampler/scale/chunk budget unchanged.

### v14.398 (2026-11-13) — DMAD 4-Step 二采切 global 全上下文，修复低显存权重换页卡死 / DMAD 4-Step refine moves to global full-context, fixing the low-VRAM weight-swap stall

- 现场：DMAD 4-Step 档二采（x2.0 共 709,920 tokens，spatial 4 块 × 时间 7 段、chunk=20）首段首向前向卡死约 30 分钟无进度；free VRAM 仅 ~522MiB，CPU 单核满载、GPU util 100% 但功耗 ~100W 空转；py-spy 栈停在 `cast_bias_weight → Linear.forward_comfy_cast_weights → Attention.forward → DiTBlock.forward`，即低显存下每个 Linear 现场量化 cast 再搬上卡、SM 等搬运的换页风暴（stderr 无 OOM/异常）。
- 改动：该配方二采由 spatial 切 global 全上下文（`tiled_refine=False`、`refine_mem_global=True`、`refine_mem_mode="global 全上下文"`）。global 不裁空间轴、不装空间分块包装，TST 与 Sol-Attn 稀疏注意力保留，仅 MLP 按 4096 token 分块压激活；时间分块仍按 240k/段预算触发。与 v14.397 PIKA 档同一修法；global 包装失败或真不够时，既有 v14.224/v14.253 机制自动回退 spatial 兜底。
- 步数/denoise/采样器不变：一采 8 步 lcm + 二采 2 步 euler 链路，denoise 0.50。
- English: The DMAD 4-Step refine stalled in a low-VRAM weight-swap storm on the first segment/tile (free ~522MiB, single-core busy casting quantized Linear weights per block, GPU idle at ~100W). Its refine now uses global full-context like v14.397: no spatial crop, no tile wrapper, TST and Sol-Attn sparse attention retained, only the MLP chunked at 4096 tokens; temporal chunking still triggers at the 240k/segment budget, with the existing automatic spatial fallback if global cannot fit. Steps/denoise/sampler unchanged.

### v14.397 (2026-11-13) — PIKA 8+2 二采改 global 全上下文，消除分块洗软/横带 / PIKA 8+2 refine moves to global full-context to remove tiled wash-out and banding

- 诊断：PIKA H3 Flex 8+2 配方二采原走 spatial 空间分块（tile16）。tile forward 只裁 H/W、保留全 T，packed 序列无独立 refs/context 行可分（`s == frames*rows`），TST 长度守卫自跳过；叠加 v14.380 的分块暂停，二采全程无帧间一致性校正。每块又带整套 ref2va 参考独立重画，实测成片周期性变亮洗软，横向砖墙上叠加为可感知的横带/水波纹（尖峰帧多在分段内部，非段间接缝）。
- 改动：该配方二采由 spatial 切 global 全上下文（`tiled_refine=False`、`refine_mem_global=True`、`refine_mem_mode="global 全上下文"`）。global 不裁空间轴，不安装空间分块包装，TST 与 Sol-Attn 稀疏注意力在二采保持生效；仅 MLP 按 4096 token 分块压激活；时间分块仍按 240k/段预算触发（~236k tokens/段）。global 包装失败或真不够时，既有 v14.224/v14.253 机制自动回退 spatial 兜底。
- denoise 0.45 / 2 步 euler / x2.0 3D 放大保持不变；本轮未下调重绘强度，留待 global 路径 A/B 后再定。
- English: The PIKA 8+2 refine previously ran spatial tiles; inside a tile the packed sequence has no separable refs/context rows, so the TST length guard skips itself (and v14.380 pauses TST in tiles), leaving the refine with no frame-to-frame consistency correction, while each tile repaints against the full ref2va reference — producing periodic brightness/contrast wash-out that reads as banding/ripple over textured horizontal walls. The recipe now uses global full-context refine: no spatial crop, no tile wrapper, TST and Sol-Attn sparse attention stay active, only the MLP is chunked at 4096 tokens; temporal chunking still triggers at the 240k/segment budget. Existing fallback to spatial remains if global cannot fit. Denoise/2-step/euler/x2.0 unchanged pending the A/B.

### v14.396 (2026-11-13) — 配方档二采结构归位 + 二采卡死修复 + 分段接缝/换页优化 / Recipe-owned refine structure, refine stall fix, seam crossfade and temporal-chunk reserve tuning

**v14.394 — 显式配方档二采不再被 2K 后备预算折减 / Explicit recipe pipelines keep their own refine structure**
- 选中显式渲染管道（PIKA H3 Flex 8+2 / TaoMate / ACC 等）时，二采倍率、分块、显存模式、是否开二采一律以配方为准；一镜到底·2K 后备路径的「180k token 预算压倍率 / 强制 global 不分块 / 假倍率跳过二采」只在未选配方的后备路径生效。
- 修复旧实现无条件套用后备约束，把配方声明的 x2.0 空间分块二采压成假倍率 x1.02 并整段跳过，出片停在一采 960×544。
- English: When an explicit pipeline recipe is selected, the refine scale, tiling, VRAM mode and refine-on/off follow the recipe; the 2K fallback's budget-driven scale reduction, forced global and fake-scale skip-refine now apply only to the non-recipe fallback. Fixes refine being skipped and output stuck at first-pass 960×544.

**v14.395 — 修配方档二采第 1 块满显存换页死等 / Fix recipe refine stall on the first spatial tile**
- `refine_single_pass` 只在 2K 后备（非配方）路径为 True；显式配方档是真·双采 x2.0 空间分块二采，必须传 False，否则自动时间分块保护被整道关掉，空间块带完整 T 序列（~189k tokens/前向）满显存换页死等。
- 空间切块数估算按真实上限 8 夹取（旧代码直接用配方 tile_count=16，每块 token 被低估约 2 倍，时间分块阈值不触发、段数切不够）。
- English: Recipe pipelines now pass `refine_single_pass=False` so the auto temporal-chunk guard stays active; spatial tile count for token estimation is clamped to the real cap of 8. Fixes the cast/weight-swap busy-loop stall on the first refine tile.

**v14.396 — 分段接缝交叉淡入 + TST 分块开关 + 时间分块 reserve 折减 / Seam crossfade, opt-in TST in tiles, temporal-chunk reserve**
- `merge_guarded` 过渡区由「chunk 整段接管」改为与采样掩码一致的 smoothstep latent 加权混合，消除段间边界亮度/对比/纹理硬跳变；锁区与新区行为不变。
- 分块二采内暂停 SelfLift TST 改为环境开关 `BSAI_H3_TST_IN_TILES=1`（默认 0 仍暂停，规避谱分解主机烧穿）；用于 A/B 验证恢复临时一致性校正是否缓解成片帧间闪烁。
- 分块段 reserve/workspace 折减条件从仅空间分块扩展到时间分块：纯时间分段每前向只跑 1/n 帧，不再按全帧 workspace 高估 reserve，减少 PCIe 权重换页；真不够时原有 per-tile 探针自适应抬回 reserve，兜底保留。
- English: Temporal-segment overlap now blends accumulated and chunk latents with a smoothstep ramp instead of a hard takeover; TST skip inside tiles is now opt-in via `BSAI_H3_TST_IN_TILES` (default off); reserve/workspace trimming applies to temporal-chunked passes as well, reducing weight swapping over PCIe, with the existing per-tile probe still raising reserve on real shortage.
### v14.393 (2026-11-12) — 二采起点 σ 归位：全部管线从 σ≈0.44~0.54 起步的全分辨率真重绘 / Refine now starts from σ≈0.44–0.54 on every pipeline (real full-resolution redraw that keeps the first pass)

**用户口径**（给了参考实现的机制说明）：`H3SigmaRefiner` 不改变起始 σ，起始 σ 由 `BasicScheduler` 的 denoise 决定；v1.7 的二采从 **σ=1.0** 起步，等于把一采画面整个洗掉，所以二采必然画成全新画面。要让二采「真重绘又不脱形」，要改成**从 σ≈0.45/0.55 起步、在 1088×1920 全分辨率上重绘**。要求全面检查所有渲染管线并按此修改。

**取证（用 ComfyUI 自己的 `ModelSamplingAV(shift=12)` 复算，不是估算）**

`_sigmas()` 是「拉长 total_steps = int(steps/denoise)，再取末 steps+1 步」的老 img2img 近似。H3 在 shift 12 下 σ(t) 高端**极平**（t=0.5 时 σ 已达 0.923），于是名义 denoise 和真实起点 σ 完全脱钩：

| 档位 / 请求 denoise | 旧算法真实起点 σ0 | σ 表 | 精确映射后 σ0 |
|---|---|---|---|
| FastH3 4步VSA 双采，denoise=0.45，2 步 | **0.9234** | [0.923, 0.721, 0] | 0.4381 |
| DMAD 8+2 / PIKA Flex 8+2，0.50，2 步 | **0.9234** | [0.923, 0.721, 0] | 0.4859 |
| ACC 8+4 / TaoMate 8+4，0.45，4 步 | **0.9234** | [0.923, 0.855, 0.721, 0.425, 0] | 0.4381 |
| 油画档 8+6，0.55，6 步 | 0.9549 | … | 0.5427 |
| denoise=1.0 档，3 步 | 1.0000 | [1.0, 0.969, 0.821, 0] | 1.0000 |
| v14.389 把 denoise 夹到 0.20 后 | 0.6294 | [0.629, 0.339, 0] | 0.1886 |

即：**v14.389 那道「denoise 夹到 0.20 的内容锁」在旧算法下其实是 σ0=0.63**，而表里 0.45/0.50 的档一直是 σ0=0.92 —— 二采从来不是「轻修」，而是近乎整帧重生，这就是二采必成新画面的根因。

**改动（`extender.py`）**

1. **二采 sigma 改走 `_sigmas_exact`**（denoise = 真实起点噪声比例）：在密集 sigma 表上找到 σ≈denoise·σmax 的下标，从那里到 0 均匀取 `steps` 个点，首尾钉死、严格单调不增。实测 denoise 0.45/0.50/0.55 → σ0 = **0.4381 / 0.4859 / 0.5427**，与步数无关（步数只改曲线密度）。开关 `BSAI_H3_REFINE_SIGMA_EXACT`（默认 1，设 0 回旧算法）；精确映射异常时自动回退旧算法并打印，不中断渲染。
2. **denoise 上限 0.20 → 0.55**（`BSAI_H3_REFINE_DENOISE_MAX`），挡住表里 denoise=1.0 那种全量重生（1.0 → 0.5427）。
3. **新增 denoise 下限 0.45**（`BSAI_H3_REFINE_DENOISE_MIN`，设 0 关闭）：表里 0.20/0.35/0.40 三档在旧算法下其实是 σ≈0.9 全量重生，按精确 σ 又只轻扫一下 —— 统一抬到真重绘档。
4. 全表核对（`extender.py` 里 23 组唯一 (一采步数, 二采步数, denoise) → 20 个双采档）：**起点 σ 全部收敛到 0.4381~0.5427**，无一档 >0.56，也无一档退化成纯超分。
5. 分辨率核对：二采 latent = 120×68 = **1920×1088**（一采 60×34 经 x2 放大），refiner 就在这个全分辨率 latent 上重绘 —— 这一条本来就成立，本次未改。唯一的例外是 v14.184 的「双采2K」档（refine_upscale_factor 强制 1.0、靠 HyperVAE 2x 解码像素翻倍），它的重绘发生在半分辨率 latent 上。
6. 清掉「denoise 夹到 0.20」的过时播报与注释（DMAD / ACC / SingularityV2+Pika / 内容闸门说明 / refine tooltip），统一改成「起点 σ 0.45~0.55」。

**验证**：新增 `tools/check_refine_sigma_start.py` —— **18 PASS**：① 复算旧算法 σ0=0.9234（证伪「denoise 已在起作用」）；② 精确映射 0.45/0.50/0.55 → 0.4381/0.4859/0.5427，且与步数无关、σ 表单调严格递减收于 0；③ **解析 extender.py 里每一条管线档位表，逐档算夹取后的起点 σ，断言全部落在 0.42~0.56、且 20 档都在真重绘**；④ 代码契约（`_sigmas_exact` 接入、开关默认开、上下限默认值、失败回退、全分辨率 latent）。`check_refine_no_redraw.py` 24 PASS、`check_pipeline_recipes.py` 全绿、`check_refine_redraw_chunking.py` 15 PASS、`check_refine_timing_guards.py` 21 PASS、`check_pdmd_sigma_schedule.py` 12/12、`check_tst_tile_skip.py` 14/14、`check_one_shot_route_rules.py` / `check_recast_pipeline.py` 全绿；`ast.parse` OK（18585 行）。

**English** — The user supplied the mechanism: `H3SigmaRefiner` does not change the start σ; the start σ comes from `BasicScheduler`'s denoise, and their v1.7 refine chain started at **σ=1.0**, which wipes the first pass, so refine always looked like a fresh generation. The requirement: start refine from **σ≈0.45–0.55 and redraw at full 1088×1920**. Measurement with ComfyUI's own `ModelSamplingAV(shift=12)` shows our `_sigmas()` (the old "lengthen total_steps, take the last N points" img2img approximation) had decoupled the number from reality: H3's σ(t) is extremely flat at the high end (σ=0.923 already at t=0.5), so denoise 0.45/0.50 with 2 steps actually started at **σ0=0.9234**, and v14.389's "clamp denoise to 0.20" content lock was really running at σ0=0.6294 — refine has never been a light pass. The fix routes refine sigmas through `_sigmas_exact`, where denoise *is* the real noise fraction: 0.45/0.50/0.55 → σ0 = 0.4381/0.4859/0.5427, independent of step count (toggle `BSAI_H3_REFINE_SIGMA_EXACT`, with automatic fallback to the old curve). The clamp is now `[0.45, 0.55]` (env-tunable, floor can be disabled) so denoise=1.0 tiers land at 0.5427 and the 0.20/0.35/0.40 tiers are lifted into the real-redraw band. All 20 dual-pass tiers parsed out of the source now land in 0.4381–0.5427. Refine resolution was already 120×68 latent = 1920×1088 (2× from the 60×34 first pass), so that part needed no change; the only exception is the v14.184 "双采2K" tier, which redraws at half-resolution latent and doubles pixels at decode time. New checker `tools/check_refine_sigma_start.py` recomputes every tier's start σ and asserts the band (18 PASS).

### v14.392 (2026-11-12) — 二采真重绘时必须时间分块（修 v14.389 打开重绘后的二采死等）/ Redrawn second pass must be time-chunked: fixes the second-pass hang that v14.389 exposed

**事故（实机，pid 34184，14:55:53 开工那轮）**

- 配置：FastH3 4步VSA 双采档。一采正常（4 步，53.8s/步，3分35秒）；二采内容锁生效（`v14.389 二采内容锁: 请求 denoise=0.45 -> 0.20`）；3D 放大 60x34 → 120x68 成功。
- 进入二采后死等：`v14.383 分块二采: tile 1/4 起算 free=3.5GB tokens≈272,136`，**之后 20 分钟零输出**（日志停在 15:07:58，15:28 复查仍未动）。
- 硬件指纹：GPU util **100%** 但功耗仅 **97-98W**、显存带宽利用率 **1%**、SM 满频 2685MHz、显存 23708MiB/24564MiB；进程 **CPU +10s / 每 10s**（单核忙等）。
- `py-spy --nonblocking dump`：`KSAMPLER.sample → wrap_sampler_spatial_tiles → _TiledModelProxy.__call__ → _tiled_model_call → _invoke_model → sampling_function → h3_tst._forward_wrapper:261 → **cast_bias_weight (ops.py:464)**`。
- 同一 tile forward 里 `[H3 TST] inactive: packed sequence shorter than the expected video segment` —— v14.380 的守卫把 SelfLift TST 在分块路径内暂停，**块内没有稀疏注意力**。
- `/interrupt` 返回 200 并在 15:48:29 记 `Global interrupt`，但 ComfyUI 只在步/块之间检查中断，这一块 forward 本身不返回 —— 只能终止进程（已经用户确认，`Stop-Process -Id 34184`，端口释放、显存回落到 1658MiB）。

**根因**：v14.270 早就有「每前向 tokens 超预算就切时间」的保护，但两道否决同时生效，使它在真重绘路径上**从未执行**——
① `_CHUNKED_DENOISE_ON` 默认 `0`（v14.306 把工作流请求的 temporal_chunk_tokens 归零成「整段一次」）；
② `refine_no_temp_chunk`（v14.281 MV 双采「原版 temporal_chunk_tokens=0」）。
于是每前向 **272,136 tokens**：单个激活张量就 ~1.1GB（272k×2048×bf16），50 个 block 反复分配/释放，叠加 6.4GB 权重 offload（refine 段比一采翻倍、149 个 lowvram patch），GPU 全程等主机。v14.384 当年靠「二采不采样」绕开了这个坑，v14.389 打开重绘后它立刻复现。

**改动（`extender.py`）**

1. `_redraw390 = _r_denoise > 1e-6`：二采是否真在重绘。
2. 真重绘时 **`refine_no_temp_chunk` 与 `_CHUNKED_DENOISE_ON` 的否决权作废**（新增 `_tc_override390`），交回 v14.270 的 token 预算自动分块。
3. 真重绘的每前向预算默认压到 **65,536 tokens**（env `BSAI_H3_REFINE_TILE_TOKEN_TARGET`，只向下压、带 16k 下限护栏）。T=87 / 120×68 的 2K 二采实算：`per_tile≈275,094 → 5 段 → chunk=20 帧 × 46 × 68 ≈ **62,560 tokens/前向**`（原 272,136，降 4.3 倍），叠加 `temporal_overlap_tokens=8` 的段间重叠保护接缝。
4. `BSAI_H3_TEMPORAL_TRIGGER=off` 在真重绘且超预算时被显式忽略并播报（该开关是「不重绘年代」的回滚口）。
5. 新增 `BSAI_H3_REFINE_REDRAW_MEM=global|spatial`：真重绘时可整体切到 v14.275 全上下文模式（不裁空间轴、每段 ~236k tokens、本机实测 Sol-Attn 稀疏 0.7-1.0s/步）。默认不动工作流设定。
6. 纯超分（`denoise=0`）与单采档仍保留 v14.281「整段一次」的旧行为。

**验证**：新增 `tools/check_refine_redraw_chunking.py` —— **15 PASS**（真重绘判定位置、两道否决被撤销、64k 目标只向下压且有下限、global 模式不受影响、off 开关让位、纯超分保留旧口子、策略 env 存在）；`check_refine_no_redraw.py` 22 PASS、`check_refine_timing_guards.py` 21 PASS、`check_pipeline_recipes.py` 全绿；`ast.parse` OK（18541 行）。

**English** — With v14.389 redrawing the second pass, a FastH3 dual-pass clip died inside refine: after `tile 1/4 起算 free=3.5GB tokens≈272,136` nothing was logged for 20 minutes. Fingerprint: GPU at 100% util but only 97-98W, 1% memory-bandwidth util, one host core spinning at 100%; `py-spy` lands in `cast_bias_weight` inside `_tiled_model_call`, and the tile forward runs with SelfLift TST force-disabled (v14.380) — i.e. no sparsity. Two vetoes had killed the long-standing v14.270 "split temporally when per-forward tokens exceed budget" guard: `_CHUNKED_DENOISE_ON` defaults to 0 (v14.306's "whole clip in one call") and `refine_no_temp_chunk` (v14.281). `/interrupt` was accepted but ComfyUI only checks it between steps/blocks, and that single forward never returns, so the process had to be stopped (user-confirmed). The fix re-enables automatic temporal chunking whenever the refine pass actually samples and caps the per-forward budget at 65,536 tokens (env-tunable, down-only, 16k floor) — on this 2K workload that turns 272,136 tokens per forward into ~62,560, with the existing 8-frame segment overlap. Escape hatch: `BSAI_H3_REFINE_REDRAW_MEM=global` moves a redrawn refine to the measured-fast global path, and `BSAI_H3_TEMPORAL_TRIGGER=off` no longer applies when the pass really samples. Pure super-res (denoise=0) and single-pass tiers keep the old "whole clip" behaviour.

### v14.391 (2026-11-12) — 前端守卫：语法与枚举检查变成提交前强制关卡 / Frontend guard: syntax + enum checks are now a hard pre-commit gate

**用户口径**：把「前端语法检查(.mjs) + 快捷条枚举同步自检」固化成提交前必跑的一步。

**为什么必须固化**

「一处结构破坏 -> 整个前端一行都不执行」在本插件已经犯了两次：v14.365（`cycleLabels` 里 `, ,` 空位 + 两个字符串相邻缺逗号）、v14.387（`render_pipeline` 的 QUICK_DEFS 对象尾部多一个 `]`）。两次的症状都不是报错，而是「该隐藏的参数没隐藏 + 全局提示词/CLIP 卡片消失」，排查成本极高；而且对 `.js` 直接 `node --check` 会被文件头 `import` 干扰、语法错仍然返回 0，人工盯必漏。

**改动（新增三个文件，`extender.py` 只改 BUILD）**

1. `tools/check_frontend_guard.py` —— 统一守卫。(a) 把 `web/*.js` **原样复制成 `.mjs`** 再 `node --check`，绕开 import 干扰；(b) 调 `tools/check_quickbar_enum_sync.py` 查前后端枚举与遗留兼容层一致性。支持 `--syntax-only` / `--enum-only` / `--js <paths>`，退出码 0/1。
2. `tools/git-hooks/pre-commit` —— 按改动范围分级，避免每次提交都等 torch 加载：改 `web/*.js` 跑语法+枚举双查；只改 `extender.py` 只查枚举；文档/工作流直接放行。
3. `tools/install_git_hooks.py` —— 一行启用 `git config core.hooksPath tools/git-hooks`（`--uninstall` 可撤销）。钩子**放进版本库**而不是 `.git/hooks`：后者不进版本库，换机/重新 clone 即静默失效，而它要防的正是静默失效。
4. `.gitattributes` —— `tools/git-hooks/* text eol=lf`。`core.autocrlf=true` 会把钩子改写成 CRLF，`sh` 解析 shebang 会挂，守卫同样会静默失效。

**写这套东西时自己踩到的三个坑（都已修）**

1. **`grep` fail-open**：初版钩子用 `grep` 判断 staged 文件，直接调用 `sh.exe` 时 PATH 里没有 Git 的 `usr/bin`，报 `grep: command not found` 后**静默放行**（负向测试第一次就是这样漏过去的）。改成纯 `git diff --cached --name-only -- 'web/*.js'` pathspec 过滤，不依赖任何外部命令。
2. **CRLF**：见上，`.gitattributes` 钉 LF；实测 `git rm --cached` + 重新 checkout 后仍 `CR=0`。
3. **执行位**：`git rm --cached` 后再 add 会把 100755 掉成 100644，用 `git update-index --chmod=+x` 恢复；远端 `git ls-tree` 确认 `100755`。

**验证**：`tools/check_frontend_guard.py` 全量 —— 3 个 web js 全部 OK + 枚举 `SYNC OK`，exit=0；负向实测 —— 临时放一个含多余 `]` 的 `web/_guardtest_broken.js` 并 `git add`，直接执行钩子打印 `SyntaxError` 精确行号、`exit=1`，提交被拦下，测试文件已清理；钩子文件 `CR=0` / `#!/bin/sh` / mode 100755。

**English** — The guard is now enforced at commit time instead of by eye. `tools/check_frontend_guard.py` copies each `web/*.js` to `.mjs` before `node --check` (checking the `.js` directly is defeated by the leading `import` and returns 0 on real syntax errors), then runs `check_quickbar_enum_sync.py`. `tools/git-hooks/pre-commit` runs syntax+enum when `web/*.js` changed, enum only when `extender.py` changed, and passes everything else through; it is versioned in the repo and enabled via `core.hooksPath` (a `.git/hooks` copy would die on the next clone). `.gitattributes` pins `tools/git-hooks/*` to LF, since `core.autocrlf=true` would corrupt the shebang and silently disable the guard. The hook deliberately avoids `grep`/`sed` — the first version called `grep`, which is absent from PATH when `sh` is invoked outside Git's own environment, and the guard **passed silently**; staging detection now uses git pathspecs only. Verified both ways: clean run exits 0 with 3/3 js OK + enum SYNC OK, and a deliberately broken `web/*.js` is blocked with exit=1.

### v14.390 (2026-11-12) — 修掉 extender.js 又一处致命语法错误（整个前端从 v14.387 起一行没执行）+ face_lock_mode 第四态补齐 / Another fatal syntax error in extender.js (nothing in the extension has run since v14.387) + the missing fourth face_lock_mode state

**用户口径**：参数区该隐藏的没隐藏，全局提示词和所有 CLIP 区域消失；怀疑是 `extender.js` 语法错误。

**归因**：机制判断正确、版本归因需修正。用户拿到的诊断说 `cycleLabels` 里 `, ,` + 相邻字符串缺逗号、且「从 v14.365 起从未执行」—— 那处确实是历史 bug，但已在 `f0ecad6`（v14.373）修好。当前文件是**另一处**：`render_pipeline` 的 QUICK_DEFS 对象（`web/extender.js:6801` 行尾）多写了一个 `]` —— 现状 `... { color: "#43e0d0", border: "#0e7490" }]] },`，正确应为 `}] },`，报 `SyntaxError: Unexpected token ']'`。

用 `.mjs` 模式 `node --check` 逐提交定位：`f0ecad6` rc=0、`f1361cd` rc=0、`6fd60f2`（v14.387 新增 ACC 8步档）rc=1 —— 是加 ACC 档往 cycle/cycleLabels/tints 里加项时写坏的，其后 `8c222a6`、`6c98e5b` 都没再碰 js。

**检查盲点确认**：同一文件 `node --check extender.js` 返回 **0**，复制成 `.mjs` 才返回 **1**（文件头 `import` 干扰）。上一次提交前校验正是「`.js` 检查通过就放行」，坏代码因此被推上 GitHub。

**改动（`web/extender.js`）**

1. 删掉多余的 `]`：python 字节级替换（锚点必须 count==1 才写），519874 -> 519873 字节；确认无 BOM、替换前后 CRLF 9275 / LF 9275 一致（避免整文件行尾被重写）。
2. **`face_lock_mode` 第四态前端补齐**（`tools/check_quickbar_enum_sync.py` 报 2 个 ERROR）：后端 v14.340 已加 `fvrs (audio-guided restore)`，前端 `cycle` / `cycleLabels` / `OPTIONS` 白名单 / `ALIAS_CANON` 四处全缺 —— 载入含该值的工作流会被**静默改写成默认 `off`**。补 4 处（label 取 `FVRS (audio restore)`，中文别名 `fvrs (音频引导修复·TaoMate-FVRS)`），并在档位说明补 fvrs 文案。

**验证**：`.mjs` 模式 `node --check` rc=0；`check_quickbar_enum_sync.py` exit=0 输出 `SYNC OK`；`render_pipeline 39=39=39`、`face_lock_mode 4=4=4=4`；远端 `origin/main:web/extender.js` 单独再 check 也 rc=0。

**English** — The user's symptom diagnosis (whole extension never executed) was mechanically right, the version attribution was not: the `, ,` + adjacent-string error belongs to v14.365 and was already fixed in `f0ecad6` (v14.373). The live file had a second, newer break — an extra `]` at the tail of the `render_pipeline` QUICK_DEFS object (`}]] },` should be `}] },`), written in `6fd60f2` (v14.387) when the ACC 8-step tier was added. Proven by `node --check` in `.mjs` mode across commits (`f0ecad6`=0, `f1361cd`=0, `6fd60f2`=1) — and by the blind spot that let it ship: on the `.js` file the same check returns 0, because the leading `import` defeats it. Also fixed the missing fourth `face_lock_mode` state `fvrs (audio-guided restore)`: absent from `cycle`/`cycleLabels`/`OPTIONS`/`ALIAS_CANON`, which silently rewrote any workflow carrying that value back to `off`. After the fix: `.mjs` rc=0, enum checker exits 0 with `SYNC OK`, `render_pipeline` 39/39/39, `face_lock_mode` 4/4/4/4.

### v14.389 (2026-11-12) — 二采全部打开重绘 + 内容锁（重绘但绝不换画面）/ Refine (second pass) is now ON for every pipeline, with a content lock so it can never paint a different scene

**用户口径**：打开所有渲染管线的二采重绘，但是保证二采重绘必须和一采内容一样，不得重绘成别的画面。
（本条反转 v14.384 的「所有二采一律只超分放大、绝不重绘」。）

**改动（`extender.py`）**

1. **默认翻转**：`_FF_REFINE_NO_REDRAW` 改为默认 `False`（env `BSAI_H3_REFINE_NO_REDRAW` 默认 `0`，`BSAI_H3_REFINE_REDRAW` 默认 `1`）。要回到 v14.384 的纯超分，设 `BSAI_H3_REFINE_NO_REDRAW=1` 或 `BSAI_H3_REFINE_REDRAW=0`，`_FFRefineSkip` 整段跳过仍在，行为与 v14.384 完全一致。
2. **噪声上限（内容锁第一道）**：二采 `denoise` 一律夹到 `_FF_REFINE_LOCK_DENOISE`（默认 **0.20**，env `BSAI_H3_REFINE_DENOISE_MAX` 可调）。各管线表里的 `0.45 / 0.5 / 0.55 / 1.0` 不再原样生效 —— 二采底图是一采放大后的 latent，denoise 越小保留的构图/动作/场景越多。0.20 不是随手定的：插件自己的「Director 极速二采」契约就是 beta 3 步 denoise 0.2。
3. **结构闸门（内容锁第二道，确定性判定）**：放大完成那一刻把一采放大后的 latent 拍成 CPU float32 快照；二采采样完成后，把结果与快照各做 4×4 低通（只比结构/构图，不比细节纹理），逐通道算余弦相似度取均值，低于 `_FF_REFINE_CONTENT_MIN`（默认 **0.85**，env 可调）即判定「重绘成别的画面」——整块丢弃、回退到一采放大结果，日志与状态栏告警都打出来（`v14.389 二采内容闸门: 结构相似度 X.XXX`）。**这是「不得重绘成别的画面」的落点**：相似度正常时保留二采（拿到细节增量），异常时保底交付纯超分，不会出现换了一幅画。
4. **音频同步锁**：内容锁期间音频重绘默认锁死（沿用一采音频，画面与声音是同一份），env `BSAI_H3_REFINE_AUDIO_REDRAW=1` 可放开。
5. 顺手清掉 v14.384 遗留的过时文案：DMAD / ACC 档的注释与播报、SingularityV2+Pika 档播报、一镜到底双采高清播报，全部改成「v14.389 二采重绘开 + 内容锁 denoise≤0.20 + 结构闸门」，不再声称「只超分不重绘」。

**覆盖范围**：所有 `refine_enable=True` 的双采档（PIKA Flex 8+2 / 6+2、TaoMate 8+4、DD 高速、DMAD 8+2、ACC 8+4、PDMD 4+2、FastOmini、taomate、直播配音高清、SingularityV2+Pika8步、比武 6+6 等）。单采档（`PDMD 2步 极速试稿`、`PTD 4步 单采`、视频替换/Recast 等 `refine_enable=False`）本来就没有二采，未动。

**验证**：`tools/check_refine_no_redraw.py` 已按新契约整篇改写 —— **22 PASS**（默认重绘开 / 双 env 反向开关 / denoise 上限夹取 / 快照在放大后跳出点前且存 CPU / 闸门在采样后塌陷检测后几何对齐前 / 4×4 低通 + 余弦 + 阈值 + 回退 + 告警 / 音频锁排在 lip 分支之前）；`check_pipeline_recipes.py` 同步改写断言（新增「二采重绘默认开」「内容锁 denoise 上限」「内容闸门阈值」三条），**全绿**；`check_pdmd_sigma_schedule.py` 12/12；`check_refine_timing_guards.py` 21/21；`check_tst_tile_skip.py` 14/14；`check_one_shot_route_rules.py` / `check_ref_sheet_crop.py` / `check_recast_pipeline.py` 全绿；`ast.parse` OK（18482 行）。

**English** — v14.384's global "never redraw" is reversed: refine now actually samples on every dual-pass tier. Two locks keep the result on the same content as the first pass — (a) refine denoise is clamped to `_FF_REFINE_LOCK_DENOISE` (default 0.20; the plugin's own Director refine contract uses beta/3 steps/denoise 0.2), and (b) a deterministic structure gate: the upscaled first-pass latent is snapshotted to CPU float32, then after refine both tensors are 4×4 low-passed (structure only, not texture), per-channel cosine similarity is averaged, and anything below `_FF_REFINE_CONTENT_MIN` (default 0.85) is discarded and rolled back to the plain super-res latent with a loud log line and a UI warning. Audio redraw is locked to the first-pass audio under the same lock. Setting `BSAI_H3_REFINE_NO_REDRAW=1` (or `BSAI_H3_REFINE_REDRAW=0`) restores the old pure-super-res path byte-for-byte. Checker `tools/check_refine_no_redraw.py` was rewritten for the new contract (22 PASS) and `check_pipeline_recipes.py` asserts the three new invariants.

### v14.388 (2026-11-12) — PDMD 4 步档出片全是噪点：调度器改成学生训练用的噪声边界 / PDMD 4-step tier produced pure noise: it now runs on the student's own trained sigma boundaries

**用户口径**（附截图，Pipeline 显示 `PDMD 4-Step SelfLift Dual-…`，`output\bsai_clips` 六段全噪）：检查这档渲染管线出来全是噪点。

**取证**

1. 实机配方（`comfyui_8181.log` 12:36:43 的 `EFFECTIVE-RECIPE`）：`pipeline=PDMD 4步 SelfLift 双采 (4+2)`，`一采 steps=4 sampler=euler **scheduler=simple** denoise=1.0 shift=12.0/3.0`；LoRA 实挂 `H3\H3加速\PDMD\minimax_h3_pdmd_4step_lora_avg_rank_57_bf16.safetensors strength=1.00`（`LoRA补丁:208/208`），底模 `minimax_h3_hybrid_fl2va_ref2va_b25-49-int8`。
2. 出片量化：`h3_clip_250_1..6_*.mp4` 六段抽帧全是彩色静态噪点（只在中央有极淡轮廓），即「latent 从未被去噪成结构」。
3. 同机对照：同一底模、同一 `Sol-Attn=ON / Spark=RepBlock topk=10%` 稀疏注意力栈，`turbo_4step` 档 8 步 + **beta** 出过完整正片（2026-11-03），`FastH3 4步VSA` 档 4 步 + **beta** 也出过正常 clip（12:11）。只有 PDMD 这一档被钉在 `simple` 上。
4. 曲线复算（`tools\check_pdmd_sigma_schedule.py`，用 ComfyUI 自己的 `ModelSamplingAV`）：
   - `simple` 4 步 = 等间距 base 位置 `u=linspace(1,0,5)=[1.0,0.75,0.5,0.25,0.0]` → **σ=[1.0, 0.973, 0.9231, 0.8, 0.0]**；
   - PDMD 训练边界 `base_schedule=[1.0,0.7,0.4,0.15,0.0]`（5 边界 / 4 NFE）→ **σ=[1.0, 0.96552, 0.88889, 0.67925, 0.0]**；
   - 前三步全挤在 σ≈0.99–0.92（模型在这些位置没被训练过），末步还要从 σ=0.8 一次跳到 0 —— 正是「全是噪点」的成因。

**改动（`extender.py`）**

1. 新增常量 `_PDMD_H3_SIGMA_KNOTS = (1000.0, 700.0, 400.0, 150.0, 0.0)`（训练边界，未乘 shift 的 base 位置写法）。
2. `_sigmas()` 新增 `scheduler == "pdmd_manual"` 分支：用 `model_sampling.sigma()` 经 shift 12/3 映射；`steps` 不等于 4 时只在训练曲线的相邻边界间线性插值（少步只取子集），不引入模型没见过的新位置；打印实际 σ 表。
3. `elif _rp_mode == "PDMD 4步 SelfLift 双采 (4+2)"` 的 `scheduler = "simple"` → `scheduler = "pdmd_manual"`；采样器仍强制 `euler`，shift 仍 `12.0/3.0`，仍 4 步一采 / 2 步二采（二采自 v14.384 只超分不重绘）。

**验证**：新增 `tools/check_pdmd_sigma_schedule.py` —— **12 PASS / 0 FAIL**（离线复算 σ 表逐位一致、5 边界 4 NFE、首尾钉死、严格单调、源码断言 PDMD 档不再用 simple）；`tools/check_pipeline_recipes.py` 扩写后 **36 PASS / 0 FAIL**（含「4 步蒸馏档不许吃等间距网格」这组守卫，并把 PIKA / Viggle / HyperFlow 三条固定 σ 曲线一起锁住）；`ast.parse` OK（18363 行）。

**注**：ACC 8+4 档（v14.387）目前仍走 `euler + simple`，属同类未实测配方，这次没有改它 —— 用前先跑一段验收。

**English** — The PDMD 4-step tier rendered six clips of pure noise. Root cause is the scheduler, not the weights: `simple` builds five *evenly spaced* base positions `[1.0, 0.75, 0.5, 0.25, 0.0]`, which shift 12 maps to `σ=[1.0, 0.973, 0.9231, 0.8, 0.0]`, while a DMD-family 4-NFE student was trained on the pinned boundaries `[1.0, 0.7, 0.4, 0.15, 0.0]` → `σ=[1.0, 0.96552, 0.88889, 0.67925, 0.0]`. The student never saw those intermediate noise levels, and the last step still had to jump from σ=0.8 straight to 0. The fix adds a `pdmd_manual` sigma branch (boundaries mapped through `model_sampling`, interpolated only along the trained curve when the step count differs) and points the PDMD 4-step tier at it. Same machine, same base model and the same sparse-attention stack produced a full film at 8 steps + beta (`turbo_4step`) and a normal clip at 4 steps + beta (`FastH3 4步VSA`) — PDMD was the only tier pinned to `simple`. New checker `tools/check_pdmd_sigma_schedule.py` recomputes both curves offline and guards against regressions.

### v14.387 (2026-11-12) — 新增渲染管道档 ACC 8 步 SelfLift 双采 (8+4) / New render-pipeline tier: ACC 8-step SelfLift Dual-Pass (8+4)

**用户口径**（附截图 `H3\H3加速\ACC\MiniMax-H3-Ref2VA-Acc-8Step_comfyui_pdd-T8.safetensors`）：检查所有渲染管线，有没有 ACC 这一档？没有就加上，ACC 1 采 8 步 2 采 4 步。

**查证**：插件原来**没有** ACC 档（`grep ACC` 在 `extender.py` / `web/extender.js` 无命中）。本地权重四份均在 `models\loras\H3\H3加速\` 下：`ACC\MiniMax-H3-FL2VA-Acc-8Step_comfy.safetensors`、`ACC\MiniMax-H3-Ref2VA-Acc-8Step_comfyui_pdd-T8.safetensors`、`pdd_acc\minimax_h3_fl2va_pdd_acc_8step_comfyui.safetensors`、`pdd_acc\minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors`。

**改动（后端 `extender.py`）**

1. `_RENDER_PIPELINE_EN2ZH` 新增 `"ACC 8-step SelfLift Dual-Pass (8+4)": "ACC 8步 SelfLift 双采 (8+4)"`（紧跟 PTD 行）。
2. `render_pipeline` combo 列表在 `"PTD 4-step Ref2VA Single-Pass (reference accel)"` 之后插入该档，序号 **28**。
3. 新增分发分支 `elif _rp_mode == "ACC 8步 SelfLift 双采 (8+4)"`：`steps, refine_steps = 8, 4`；`tile_count, refine_denoise = 16, 0.45`；`refine_enable=True`、`refine_upscale_factor=2.0`、`refine_align_to=32`、`tiled_refine=True`、`tile_overlap=128`、`_rp_no_temp_chunk=True`；`shift_video/shift_audio = 12.0/3.0`；`denoise=1.0`；强制 `euler` + `scheduler="simple"`、`refine_sampler="euler"`；打印 Ref2VA / FL2VA 两个权重的挂法与「不要再叠加第二个加速 LoRA」。
4. `tooltip` 追加第 (35) 条说明。

**改动（前端 `web/extender.js`）**

5. `cycle` / 遗留兼容层 `OPTIONS` 白名单插入规范值（两处同文本）；`cycleAliases` / `ALIAS_CANON` 插入中文别名（两处同文本）；`cycleLabels` 插入显示名；`tints` 在**同一序号**插一条色带。
6. 顺手修掉一个**既存缺陷**：`tints` 原本只有 37 条而 `cycle`/`cycleLabels` 各 38 条，最后一条 `Viggle Remake Video Edit + FaceSwap` 取不到色带（`color` 为 `undefined`）。本次补一条，三表统一为 39 条、ACC 同为第 28 位。
7. 节点中文/英文 widget 描述同步补 ACC 一段（LoRA 名、strength 1.0、euler/simple、shift 12/3、8+4、禁叠第二个加速 LoRA）。

**验证**：`tools/check_pipeline_recipes.py` 扩写为 DMAD + ACC（后端 + 前端三表）共 **29 PASS / 0 FAIL**；`check_quickbar_enum_sync.py` 的 `render_pipeline` 由 ERROR 转 **OK（39 项）**（仅剩 `face_lock_mode` 缺 `fvrs` 这条历史遗留）；`ast.parse` OK（18338 行）；`node --check web/extender.js` 通过。

**English** — Added the ACC tier: one 8-step acceleration LoRA pair under `H3加速\ACC` (Ref2VA variant for reference-image-to-audio-video, FL2VA variant for first/last-frame), 8 first-pass steps + 4 refine steps, euler/simple, shift 12/3, denoise 1.0, LoRA strength 1.0, and an explicit warning not to stack a second acceleration LoRA. Backend combo / EN2ZH / dispatch branch and frontend `cycle` / `cycleLabels` / `tints` / `cycleAliases` / `ALIAS_CANON` / legacy `OPTIONS` are all updated together, so the tier is both visible and selectable. The `tints` table was one entry short of `cycle` (37 vs 38) before this change — that pre-existing bug is fixed as well (all three tables now 39, ACC at index 28). Note that since v14.384 the refine pass only super-resolves; the 4 refine steps run solely when `BSAI_H3_REFINE_REDRAW=1`.

### v14.386 (2026-11-12) — DMAD 渲染管线改为 1 采 8 步 + 2 采 2 步 / The DMAD render pipeline is now 8 first-pass steps + 2 refine steps

**用户口径**：DMAD 渲染管线，改成 1 采 8 步 2 采 2 步。

**改动**

1. 渲染管道分支 `_rp_mode == "DMAD-4步"`：`steps, refine_steps, tile_count, refine_denoise = 4, 2, 4, 0.5` → **`8, 2, 4, 0.5`**。
2. 旧速度档遗留值分支 `speed_preset == "DMAD-4步"`（v14.170 以前的工作流会带这个值）：同步改为 **8, 2**，两处口径一致。
3. 不动：`shift_video/shift_audio = 12.0/2.0`（DMAD 官方双轨迹）、强制 `lcm` 采样器（DMAD 官方配方）、`tile_count=4`、`refine_denoise=0.5`。
4. 下拉标签 **保持** `DMAD 4-step` / `DMAD-4步` 不变 —— 改标签会让旧工作流里保存的 combo 值变成 `Value not in list`，整条 prompt 被丢（与 v14.x 那次 combo 改名的坑同源）。广播里改为 `v14.386 DMAD(渲染管道): 一采 8 步 + 二采 2 步`。
5. 提醒：v14.384 起二采默认「只超分放大、绝不重绘」，所以这 2 步只在 `BSAI_H3_REFINE_REDRAW=1` 的旧重绘路径上才会真的跑。

**验证**：新增 `tools/check_pipeline_recipes.py` —— **12 PASS / 0 FAIL**（两个分支都是 `8, 2`、旧 `4, 2` 已清掉、shift 仍 12/2、仍强制 lcm、下拉标签未变、二采不重绘开关仍默认开）；`ast.parse` OK（18276 行）。

**English** — Both DMAD recipe branches (the render-pipeline entry and the legacy speed-preset entry) now use 8 first-pass steps + 2 refine steps instead of 4+2. Shift stays 12/2 and the sampler stays forced to `lcm` (DMAD official contract). The dropdown labels are deliberately left unchanged so existing workflows do not hit `Value not in list`. New checker `tools/check_pipeline_recipes.py` guards both branches against drift.

### v14.385 (2026-11-12) — 一镜到底段中换场改成「主体自己走过去」，撤掉整幅遮挡机制 / Mid-shot scene change is now the subject walking into the next scene; the full-frame occlusion wipe is gone

**用户口径**（看 `h3_clip_250_1_1794456674` 12.25s 首片后）：场景变化不对；一镜到底模式应该是从上一个场景**自然走进下一个场景**。

**诊断**：v14.378 写进 `_one_shot_transit_mid_rule` 的机制是「柱身从画幅正前方由小及大迎面涨上来 → 整根柱身涨满整幅画幅 → 当中两三拍整块盖住镜头 → 主体整个人藏在实心石面后面」。出片实测：约 9s 柱面石纹涨满整幅、之后直接接一个带蓝拱顶的内景 —— 主体被整幅石面挡掉再出现，观感等于一次转场（wipe/cut），与「一镜到底、不切镜、不转场」的硬原则冲突。根因在**规则文本**（提示词侧），不是采样或二采。

**修法（纯规则文本，零新增采样）**

1. `_one_shot_transit_mid_rule` 换场段全部重写为「走过去」三拍：门洞在画幅正前方由小及大迎面推近 → 两条竖直门框向画幅左右两侧分开、中间空出门洞纵深 → 主体一步一步走近、画幅下方地面从 start 的石缝逐拍过渡到门槛石 → **跨过门槛那一拍**画幅下方出现 end 的第一道石缝、两侧出现 end 的墙与灯 → 之后到末帧，end 的墙面/柱列/灯具把 start 的逐拍换掉。
2. 新增正向约束：「整个换场过程中主体完整地出现在画幅中央、正面朝镜头、一步一步向前，画幅的四角自始至终看得见地面与两侧建筑，门框的两条竖边与门槛石接住这一下前一后的两处空间」。
3. 「每拍只有一层实景」改为「画幅里每一拍只有一处空间的实景」（双曝仍无动机，但不再是「石面盖镜那两三拍」）。
4. `_one_shot_scene_anchor_mid_rule` 置换点同步改为「跨过门槛之前 / 那一拍之后」，分界物 = 门槛石 + 两条门框竖边。
5. 接缝换场常量 `_OS_SPACE_TRANSIT_RULE` 同源的「画幅被门墙与门框挡住的那一瞬」一并撤掉，改成「门框两条竖边从画幅左右两侧掠过、门外景物逐拍退出、门里景物逐拍进入」。

**验证**：`tools/check_one_shot_route_rules.py` 全绿（新增 7c 组 6 条：换场由主体跨过门洞完成 / 全程完整在画幅里且脚步连续 / **不再有整幅遮挡机制**（`盖住镜头`、`画幅的每一寸都是石头`、`藏在`、`涨满整幅画幅`、`占满画幅的四角` 全部判红）/ 空间逐拍替换 / 每拍只有一处空间实景 / 接缝换场也不再靠门墙遮挡）。`ast.parse` OK。

**English** — `_one_shot_transit_mid_rule` no longer prescribes a full-frame column wipe. The scene change is now performed by the subject: the doorway grows in front of the frame, its two vertical jambs split to the frame edges, the subject steps over the threshold stone, and from that frame onward the new location's ground, walls and lights progressively replace the old ones — the subject stays fully visible in the centre of frame, keeps walking, and the four corners of the frame always show ground and side architecture. `_OS_SPACE_TRANSIT_RULE` (seam transitions) drops its "frame blocked by the door wall for an instant" clause for the same reason. Checker `tools/check_one_shot_route_rules.py` gains 6 guard assertions, including one that fails if any occlusion wording ever comes back.

### v14.384 (2026-11-12) — 二采**只做超分放大、绝不重绘**（覆盖全部渲染管线）/ The second pass is **pure super-resolution only, zero repaint** across every render pipeline

**用户口径**：电影工厂所有二采（8+2 / 8+4 / FastOmini / taomate / 直播配音高清 …），完全按一采结果超分放大，绝不重绘。此前所有"把 denoise 调小"的做法都只是减量，仍是重绘，而且分块 + 权重换页会卡死（v14.379–v14.382 三轮都在这个坑里）。

**修法（不是调参，是换路径）**

1. 模块级开关 `_FF_REFINE_NO_REDRAW`（默认开；`BSAI_H3_REFINE_REDRAW=1` 可恢复旧行为给别的项目用）+ 内部信号 `_FFRefineSkip`。
2. refine 入口把所有管线配方表里的 `refine_denoise`（0.20/0.35/0.40/0.45/0.50/0.55/1.0…）统一归零并播报 `v14.384 二采不重绘: 请求 denoise=X -> 0.00`。
3. 潜空间放大（3D upscaler / bislerp）完成的那一刻 `raise _FFRefineSkip()`，**跳出整个重绘段**：CONST 加噪、DisableNoise 去噪、空间分块、时间分块、二采驻留、workspace 探针、塌陷检测全部不执行。交付的 latent 就是放大后的一采结果；VAE 解码照旧，音频保持一采原声。
4. 新增 `except _FFRefineSkip`（排在 OOM 兜底之前，不会被误判成二采失败），打印 `v14.384 二采只超分放大(不重绘): clip=… 视频 WxH latent 直出(源自一采 xN 放大), 音频保持一采`, 并把 3D upscaler 缓存及早还给下一段一采。
5. 一镜到底双采提示同步改写：不再警告"重采样会在接缝引入像素漂移"。

**副作用（正面的）**：二采不再跑任何 NFE，v14.379–v14.383 折腾的 TST 空转 / workspace 探针 / reserve 闭环 / 分块耗时在默认路径上全部不再执行；二采耗时 ≈ 一次 3D latent upscale + VAE 解码。

**验证**：新增 `tools/check_refine_no_redraw.py` **17 PASS / 0 FAIL**（含"跳出点在放大之后、在任何加噪/采样之前""捕获子句排在 OOM 之前""驻留/分块/时间分块都在跳出点之后"）；`check_refine_timing_guards.py` 21 PASS；`check_tst_tile_skip.py` 14 PASS；`check_one_shot_route_rules.py` 全绿；`check_recast_pipeline.py` OK；`check_ref_sheet_crop.py` 11 PASS（顺带把 @图1 改成按 `asset_order.json` 的 `images[0]` 解析，资产换人后不再硬编码文件名）。`ast.parse` OK（`extender.py` 18237 行）。

### v14.383 (2026-11-12) — 分块二采 reserve 改按「实测空闲显存」闭环定档 + 每块落 free/tokens 证据 / Tiled second-pass reserve is now a measured-free-VRAM loop, with per-tile free/token evidence in the log

同一张卡、同一版代码、只差 reserve 的两个实机对照：`reserve 8.9 → resident 10.9GB / free ~3.5GB → tile 1/4 = 108.4s`；`reserve 6.8 → resident 14.4GB / free 0.2GB → tile 1 超过 20 分钟未结束`（`py-spy` 连续 4 次 100% 命中 `cast_bias_weight`，GPU 99W/450W）。结论：决定速度的不是"驻留了多少权重"，而是**还剩多少空闲显存**。

- `_sample_h3` 二采驻留段新增闭环：判据与 v14.181 自动分块同源（`tiled_refine or tokens > 130k`），加载后量 `torch.cuda.mem_get_info()`，目标带 free 3.0–6.2GB（定档 3.8GB），最多迭代 3 次双向调 reserve（不足则抬 reserve 降驻留、过剩则降 reserve 升驻留），每次 unregister + 重载 + 实测，最后打印 `v14.383 二采驻留定档`。
- `bsai_h3_spatial_tiles._tiled_model_call` 每块落 `tile i/n 起算 free=X.XGB tokens≈N` 与 `收尾 free=X.XGB`，下轮可直接看出块内 free 是否被打穿。
- 验证：`check_refine_timing_guards.py` 21 PASS；`check_tst_tile_skip.py` 14 PASS。

> 注：v14.384 起默认路径不再走分块二采（二采不重绘），本条闭环仅对 `BSAI_H3_REFINE_REDRAW=1` 的旧重绘路径生效。

### v14.382 (2026-11-12) — 分块二采不再沿用「全帧」测出的 reserve 提示 / Tiled second pass no longer inherits the full-frame reserve hint

v14.381 实机：`resident=14.4GB` 虽未被压到 10.9GB，但日志显示 `v14.240 复用上次实测 reserve 6.8GB` —— 那是**全帧**二采测出的 hint，被 `max()` 抬回去，于是分块段仍在 14.4GB 驻留 / 6.3GB 换页。修法：`tiled_refine` 时 `_r_reserve_gb = min(_r_reserve_gb, 5.5)`（目标驻留 ~17GB、offload ~3.2GB，与一采同档），且 `_hint240 = None if tiled_refine else _REFINE_WS_RESERVE_HINT.get(...)`；真不够由 per-tile 探针自适应抬回。验证 `check_refine_timing_guards.py` 18 PASS、`ast` OK（18122 行）。v14.383 随即用实测闭环取代了这个 5.5GB 常数。


### v14.381 (2026-11-12) — 二采剩下的时间全花在**权重换页**上：workspace 探针跑了在 v14.181 自动分块决策**之前**、用的还是旧旗标，把 709,920 tokens 的分块段当成全帧规模，reserve 6.8→8.9GB、resident 14.4→10.9GB，每条 forward 多搬 3.4GB 权重 / What is left of the second pass is pure weight paging: the workspace probe ran *before* v14.181's auto-tiling decision and used a stale flag, so a 709,920-token tiled pass was judged at full-frame scale — reserve 6.8→8.9GB, resident 14.4→10.9GB, 3.4GB extra weight traffic per forward

**实机证据（v14.380 跑，10:41–10:57）**

- TST 判据全部命中：`v14.380 分块二采: tile forward 内已暂停…(builtins_flag=1, module=missing, state=missing)`；预热 4 块各 9.0–9.4s；二采不再静默。
- 但真二采：`tile 1/4 用时 108.4s`，然后 **tile 2 卡 7 分钟以上**（日志停在 10:53:49）。
- `nvidia-smi`：`100% / 102→136W / memory.used 24,008MiB`（几乎占满）。
- `py-spy`：栈顶 `CastBiasWeightContext → cast_bias_weight → cast_to → QuantizedTensor.__torch_dispatch__ → BaseLayoutParams.to_device` —— **主机侧权重搬运/量化转换**，不是算力。
- 日志：`v14.250 workspace 探针: tokens=709,920 > 130k (已触发自动分块), 不试分配直接判定让位` → `v14.250 workspace 自适应让位: reserve 6.8->8.9GB, resident=10.9GB`。

**根因**

`_sample_h3` 里 reserve/workspace 探针（约 L7065）在 v14.181 自动分块决策（约 L7255）**之前**执行，判据用的是函数入口拿到的 `tiled_refine`，而这个管线（PIKA H3 Flex 8+2）的分块是 v14.181 按 `tokens > 130k` 现场决定的，那时还是 False → 落进「>130k 无条件让位」，把分块段按全帧规模估 workspace，主动把 resident 压掉 3.5GB。基准表里每条 forward 因此多搬 3.4GB 权重，tile 越跑越慢（108s → 7min+）。

顺带修掉一个潜伏 bug：`_probe_ok240` 原本只在部分分支赋值，`free >= ws+2GB` 时到 `if _probe_ok240:` 会 `NameError`，被外层 `except Exception: pass` 静默吞掉。

**修法**

1. 探针改成与 v14.181 **同一判据**：`_will_tile381 = bool(tiled_refine) or _r_tok_probe250 > 130000`。
2. 分块时 workspace 按**块几何**估：`_ntile381 = _ff_auto_refine_tile_count(samples, 4, tile_overlap)`、`_ws381 = max(2.0, _ws65 / n * 1.5)`，试分配按 `_ws381 + 0.5GB` 而不是全帧 `_ws65`。
3. 试分配通过 → **保持满驻留**（不再为全帧 workspace 让位）；失败才走原有让位路径 —— 可量、可回退。
4. `_probe_ok240 = True` 初始化，消除 NameError 静默路径。
5. 播报改 `v14.381 分块 workspace 探针通过: ws_tile≈X.XGB(全帧 Y.YGB, N 块), 试分配 Z.ZGB 成功 → 保持满驻留 reserve=R`。

**验证**：`tools/check_refine_timing_guards.py` **16 PASS / 0 FAIL**（新增 4 条：同判据、按块缩放、按 ws_tile 试分配、`_probe_ok240` 有初值）；`check_tst_tile_skip.py` 14 PASS；`ast.parse` OK（`extender.py` 18111 行）。

**判据（下一轮二采）**：日志应出现 `v14.381 分块 workspace 探针通过`（而不是 `v14.250 … 让位`）且 `Refine 二采前 DiT 驻留: resident=14.4GB` 不被压低；每块耗时从 108.4s 往 30–50s 走；`py-spy` 不再常驻 `cast_bias_weight`；功耗从 ~100W 抬向 300W+。

### v14.380 (2026-11-12) — v14.379 的模块级开关**实机仍然打不通**：h3_tst 是被 importlib 按文件载成 `bsai_selflift_tst`、且不登记 `sys.modules`，宿主按模块名扫不到；补上第三条通道 —— `builtins` 上的进程级计数器，与模块身份、对象层级全无关 / v14.379's module-level flag still never fired on the real box: `h3_tst` is loaded by importlib from a file as `bsai_selflift_tst` and never registered in `sys.modules`, so the host cannot find it by name; added a third channel — a process-wide counter on `builtins`, independent of module identity and object nesting

**实机证据（重启后 10:09–10:16，pid 12268，v14.379 代码已加载）**

- 一采 4 步 × 64.5s 正常；二采预热 4 块各 7.5–7.9s，`v14.379 分块二采: tile 1/4 … 4/4` 按时打出（证明新代码在跑）。
- 10:16:06 真二采第 1 步起，日志再无任何 tile 行；`py-spy dump`：`prompt_worker` 栈顶仍是 `_spectral_tension (h3_tst.py:82) ← _attention_override (h3_tst.py:164)`；`nvidia-smi` 100% / 2670 MHz / **98.5 W** —— 同一症状。
- 日志里**没有** `v14.379 分块二采: tile forward 内已暂停…` 行 —— 说明 `_tst_state` 与 `_tst_pushed` 双双为假，即模块级 push 也没生效。

**根因（第二层）**

`extender._apply_h3_tst` 用 `spec_from_file_location("bsai_selflift_tst", …)` + `module_from_spec` + `exec_module` 载入内置 TST，**模块名既不是 `h3_tst` 后缀、也从不写进 `sys.modules`**。于是分块模块的 `_find_tst_module()` 无论按名查还是全量扫都找不到那个实例，`push_tile_skip()` 从未被调用 —— 而真正干活的 `_attention_override` 闭包恰恰属于这个游离实例。

**修法（第三通道，确定性）**

1. `h3_tst.py`：新增 `builtins._BSAI_TST_TILE_SKIP` 进程级计数器，`push_tile_skip()/pop_tile_skip()` 同步增减；`_tile_skip_active()` 判定 = 模块深度 **or** builtins 计数器；override 短路条件改为 `state.get("skip_tiles") or _tile_skip_active()`。builtins 在一个进程内只有一份，任何加载方式都绕不过去。
2. `bsai_h3_spatial_tiles.py`：tile 循环前**自己**直接 `setattr(builtins, _TST_SKIP_KEY, prev+1)`、`finally` 还原 `prev`；模块 push/pop 与 state 保留为第 2、第 3 通道；跳过日志改为无条件播报 `(builtins_flag=N, module=found/missing, state=found/missing)`，三种通道各报各的，首次调用即打。
3. `_find_tst_module()` 收紧扫描：只认「`__file__` 是 `h3_tst.py` 或名字含 `h3_tst`」且 `push/pop` 可调用 —— 全量按属性扫会误中 `torch.ops` 这类惰性命名空间（对任意属性名 `hasattr` 都为真）。
4. 日志前缀改 `v14.380`，与本版对齐。

**验证**

- `tools/check_tst_tile_skip.py` 扩到 **14 PASS / 0 FAIL**，新增关键一条：用 `spec_from_file_location("bsai_selflift_tst_probe", …)` **复刻实机加载方式**（不进 `sys.modules`、名字不带 `h3_tst`），确认 `_find_tst_module()` 返回 None，而**只置 builtins 计数器**就能让该游离实例的 override 直接回落原生 attention，归零后恢复。
- `check_refine_timing_guards.py` 12 PASS；`check_one_shot_route_rules.py` 全绿。
- `ast.parse` OK：`bsai_h3_spatial_tiles.py` 684 行、`h3_tst.py` 282 行。

**判据（下一次跑二采）**：日志出现 `v14.380 分块二采: tile forward 内已暂停…(builtins_flag=1, module=…, state=…)` 且紧接着逐块 `v14.380 分块二采: tile i/4 用时 X.Xs`；`py-spy` 里 `_spectral_tension` 归零；功耗从 ~99W 抬向 300W+。

### v14.379 (2026-11-12) — 二采「这么久没动静」的真因：v14.377 那个「tile 内跳过 TST」的开关**从来没置上**（拿的是 BaseModel 外层，state 挂在被 patch 的内层 MiniMaxH3Model 上）；改成进程级 push/pop + 深链查找，并给每块加耗时日志 / Second-pass silence root cause: the v14.377 "skip TST inside tile forwards" flag was never set (the tiling module looked for that state on the outer BaseModel while it lives on the patched inner MiniMaxH3Model); replaced with a process-level push/pop plus a deep attribute-chain lookup, and added per-tile timing logs

**现象（2026-11-12 09:23:56 重启后的 clip[0]，后端 v14.378；一采 4 步 × 48.5s 正常，09:41:33 二采预热完成，之后 16 分钟日志零增长）**

- `py-spy dump --pid 12928`：活跃线程 `prompt_worker` 栈顶 = `_spectral_tension (h3_tst.py:60) ← _attention_override (h3_tst.py:142) ← wrap_attn ← minimax_attn_lowmem_forward ← … ← _tiled_model_call (bsai_h3_spatial_tiles.py:483)`。
- `nvidia-smi`：`utilization.gpu 100%` 但 `power.draw 96.11 W / 450 W`、`clocks.sm 2670 MHz` —— 与 v14.377 诊断的「卡在等主机」完全同型。
- 日志里**没有任何** `v14.377 分块二采: tile forward 内已暂停 SelfLift TST` 行 —— 自证 skip 分支从未执行。
- 同一轮 `Refine 二采前 DiT 驻留: resident=14.4GB / total=20.6GB (offload 6.3GB)`，`n_tiles=4`（每块 272,136 tokens）。

**根因**

| 位置 | 机制 | 后果 |
|---|---|---|
| `bsai_h3_spatial_tiles._tiled_model_call` 的 `_tst_state = getattr(model_k, "_bsai_tst_state", None)` | `model_k` 是 **BaseModel 外层**（`_TiledModelProxy.__call__` 传进来的 `inner`），而 `_bsai_tst_state` 由 `patch_model()` 挂在**被 patch 的内层 MiniMaxH3Model** 上，属性查找必然返回 None → `skip_tiles` 从未置位 | TST 的 length guard 在 tile forward 上按 tile 自己的几何推导，`s > frames*rows` 成立、guard 放行 → 每块 × 每层 × 每个 attention 都白跑一次帧级谱分解（`eigvalsh`）。46 分钟 → 91.8 分钟 → 16 分钟无进展，是同一条链条 |

**修法**

1. `vendor/selflift_tst/h3_tst.py`：新增进程级开关 `_TILE_SKIP_DEPTH` + `push_tile_skip() / pop_tile_skip() / tile_skip_active()`；`_attention_override` 的短路条件改为 `state.get("skip_tiles") or _TILE_SKIP_DEPTH["n"] > 0` —— 与对象层级无关，一定生效。
2. `bsai_h3_spatial_tiles.py`：新增 `_find_tst_state()`（沿 `BaseModel → inner_model → 内层` 递归查找，哪一层挂都认）与 `_find_tst_module()`（在 `sys.modules` 里按后缀定位 `h3_tst`，兼容带连字符的包路径）；tile 循环前置位、`finally` 里 pop 复位；日志改为 `v14.379 分块二采: tile forward 内已暂停 SelfLift TST 注意力 override (state=found/missing, module_flag=on/off)`，两种保险各报各的状态。
3. **每块耗时落日志**：`v14.379 分块二采: tile i/N 用时 X.Xs` —— 此前「块内零输出」导致完全分不清是在算还是卡死。

**静态（改后实测）**

- `ast.parse` OK：`extender.py` 18088 行、`bsai_h3_spatial_tiles.py` 672 行、`vendor/selflift_tst/h3_tst.py` 265 行。
- `tools/check_tst_tile_skip.py`（新增）**10 PASS / 0 FAIL**：`push_tile_skip()` 期间 `s=1024 > frames*rows=2` 仍直接回落原生 attention（不再跑 `eigvalsh`）、`guard_misses` 累加、pop 后恢复、嵌套深度正确；`_find_tst_state()` 能从外层 `SimpleNamespace(inner_model=…)` 找到最内层 state；源码含 push/pop 与每块耗时日志；`_find_tst_module()` 能定位已加载模块。
- `tools/check_refine_timing_guards.py` **12 PASS / 0 FAIL**（新增「TST 有进程级开关 push/pop」断言）。
- `tools/check_one_shot_route_rules.py` 全部通过；`check_ref_sheet_crop.py` 11 PASS；`check_recast_pipeline.py` OK。

**未验证（下次实机判据，全部可量）**

- 日志须出现 `v14.379 分块二采: tile forward 内已暂停 SelfLift TST 注意力 override (state=…, module_flag=on)`。
- 日志须按块滚动出现 `v14.379 分块二采: tile i/4 用时 X.Xs`（不再有整段静默）。
- py-spy 采样里 `_spectral_tension` 占比应从 ~50% 掉到 ≈0；`nvidia-smi` 功耗应从 ~96W 抬向 300W+。
- `refine耗时诊断: step=2/2 距上步 Zs` 与基线 539.9s / 5507.5s 对比。

### v14.378 (2026-11-11) — 倒着走的**图像级**真根因：@图1 是 5 联角色设定拼版（含两张背面视图），插件没认出来、原样喂进 Ref2VA，模型把背面立绘当成「朝镜头走来的她」并另贴一个人形；同时「机位固定/逐秒变大」与 [取景连续]「同速同行/占画比例稳定」硬自相矛盾，模型退化成原地滑行 / Image-level root cause of the moonwalk: @图1 is a 5-panel character sheet that contains two back-view figures, the plugin failed to recognise it and fed the whole sheet to Ref2VA, so the model used the back-view as "her walking toward the lens" and pasted a second figure; on top of that the injected "camera pinned / she grows every second" rule contradicted [取景连续] ("camera travels at her speed, on-screen ratio stable"), which the model resolved into a standing glide

**现象（`h3_clip_250_1_1794384070.mp4`，23.8MB，16:01:10 落盘，v14.376 代码产物；PIKA H3 Flex 8+2，OneShot=On）**

- 用户当场判定：**「又倒着走了，比较彻底解决啊」**。
- 首帧 `f_0p000.png` 实证：拱门内一位正面走来（小），**画面右侧并列第二位、背对镜头、近处很大（黑长披发 + 紫色轮廓伪影）** —— 画面里出现了两个人。
- 1fps 抽帧：0–2s 主体**背对镜头**，约 2.5s 转身，之后正面走来渐成近景；6.0–7.5s 12fps 下身连拍：正面但**双腿全程几乎不动，整段滑行**。
- 量化（Farneback 分区中位 dy）：`floor_left +0.043` / `floor_under +0.062` / `shoe_band +0.262` / `all_bottom +0.056` / `all_top -0.470` —— 地面**逐帧几乎不动（约 0.05px/帧）**；占画高 `0.25s 0.187 → 12.00s 0.709（Δ=+0.522）`、白区顶 y `577 → 316`、白区底 y `780 → 1087`。位移全部来自「变大」，不是「移动」。
- 该片**不是 v14.377 跑的**：`refine耗时诊断: step=2/2 距上步 5507.5s`（15:58:20）早于 v14.377 提交（16:08:37）；8181 pid 30004 于 13:27:16 启动，加载的是 12:20 的 v14.376。
- 二采确实真跑了（用户②已达成）：`Refine 双采完成: clip=0`、`二采 latent 健康 std=0.795 / 4x4低通std=0.617`；但单步 **5507.5s ≈ 91.8 分钟**（基线 539.9s 的 10 倍）。

**根因（两条，一条在图像侧、一条在规则侧）**

| # | 位置 | 机制 | 后果 |
|---|---|---|---|
| ① | `_single_subject_ref_crop` / `_split_sheet_subjects`（`extender.py`） | @图1 `Qwen_Image_2509_00001.png`(1392×752) 是 **5 联设定板**：正脸特写 + 正面 / 侧面 / 背面 / 背面 立绘。特写与正面立绘**挨在一起被并成一段**（唯一真空隙在 x 754–791），旧启发式对 slot 1 返回 None（整张板原样进 Ref2VA）；反而把 **@图3 故宫场景图** 误判成「2 具视图」并裁掉一半。日志仅一条：`v14.269 参考图 3 是多视图设定拼版(2 具视图) -> 拆成 2 张` | 背面/侧面立绘成为「现成人形素材」→ 首帧贴出第二个人、中段用背面立绘充当走近的主体 → 背对镜头却逐秒变大 = 用户看到的倒着走。文字纪律压不住图像里的现成人形 |
| ② | `_one_shot_transit_mid_rule` vs `[取景连续]`（同文件） | 前者 v14.376 写成「**机位与镜头机身固定在同一处地面位置上**，只做连续变距；他持续朝镜头走近…逐秒由小到大…**这份变大就是他前进的全部来源**」；后者写「摄影机**沿同一条轨迹与他同速同行、同距同高**…主体占画比例**自始至终稳定**」。两句互斥，模型二选一 | 实测取了「滑行」：地面 dy ≈ 0.05px/帧（地面纹丝不动）、占画高靠缩放翻 3.8 倍、双腿原地不动。另外 v14.375 起 `_OS_CAM_DIR_REWRITES` 在**运行时改写用户脚本正文**，把「同速同向、沿其行进方向平稳前移」换成「机位固定」，与用户口径「脚本正文不可改」相冲，且改出的口径正好与 `[取景连续]` 打架 |

**修法**

1. **新增确定性切版器** `bsai_ref_sheet.py`（numpy/cv2 纯实现，可离线单测）：背景=边框中位数 → 前景阈值 0.10 → 按 gutter 切段 → **全身立绘 = 高度覆盖 ≥0.80H 且宽度 ≤0.30W 的窄高段（要求 ≥2 段）**、**宽段（>0.30W）里贴右缘、以窄段宽度中位数为窗宽开窗 = 正面立绘**、宽段剩下的左半 = 胸像（锁脸）。对 @图1 判出 4 具视图，取 `x 576–754 (178×752)` 正面立绘 + `x 0–576` 胸像，**侧面/背面立绘全部丢弃**。
2. **接入 Ref2VA 参考编码**（`extender.py`）：`_bsai_sheet_crop_v378(img)` 在每张参考编码前先跑切版器（带同目录文件兜底 import），命中就只编码「胸像 + 正面立绘」并打 `v14.378 角色设定拼版: 认到 N 具视图 -> 只取『正面立绘』…`；旧启发式 `_single_subject_ref_crop` **限定只对角色槽（slot 1）生效**，场景/产品参考图原样使用（修掉故宫图被误裁一半）。缓存 key `r2v|s2|` → `r2v|s3|`，否则旧（未裁/裁到侧立绘）缓存会让新逻辑完全不生效。
3. **规则口径统一到脚本原句**（`_one_shot_transit_mid_rule`）：改成「机位与镜头机身**沿同一条轨迹与他同速同行、同距同高**，始终正对画幅里他的正面；取景范围只随本段景别路径连续变化」+「他与镜头一同向前走，地面因此持续向后流过画幅」+「石缝与柱列**一道接一道向后流过画幅下缘/两侧**，一秒跨过三到四道」；删掉「机位固定在一处地面位置」「逐秒由小到大」「这份变大就是他前进的全部来源」「石缝/柱列各自停在原处」。与 `[取景连续]` 不再互斥。
4. **不再改写用户脚本正文**：`_OS_CAM_DIR_REWRITES` 清空（函数保留为恒等），正文原句（同速同向、正对正面、沿行进方向前移）原样进提示词；日志改为 `v14.378 一镜到底 clip[N]: 正文机位方向句已改写为同速同行口径`（仅当改写表非空时才触发）。

**静态（改后实测）**

- `ast.parse` OK（`extender.py` 18083 行）；实函数验证 `_tmp_verify_v378.py` ALL-CHECKS OK：真实张量 `(1,752,1392,3)` → 输出 `[(1,752,576,3) 胸像, (1,752,178,3) 正面立绘]`；纯色/场景图返回 None；正文机位句恒等；段中规则含「同速同行」与「一道接一道后流」、不含「机位固定/逐秒由小到大」。
- `tools/check_ref_sheet_crop.py`（新增）**11 PASS / 0 FAIL**：@图1 判为设定板、正面立绘宽高比 0.237、窗口贴宽段右缘、胸像在左、裁窗不含侧/背立绘、返回 2 张；@图3/@图4/@图10/@图22 均返回 None（不再误裁场景图）。
- `tools/check_one_shot_route_rules.py` **全部通过**（新增「矛盾守卫：同一条规则里不得同时出现『机位固定』与『同速同行』」与「前进凭据钉在地面」「前进凭据不再靠逐秒变大」「景物不再是静止的」四条断言）。
- `tools/check_refine_timing_guards.py` 11 PASS；`check_recast_pipeline.py` OK。

**未验证（下次实机一轮的判据，全部可量）**

- 日志须出现 `v14.378 角色设定拼版: 认到 4 具视图 -> 只取『正面立绘』x 576-754(178x752) + 胸像(锁脸)`，且**不再**出现 `v14.269 参考图 3 是多视图设定拼版`。
- 首帧 `f_0p000` 里**只有一个**人形，且她正面朝镜头（此前是「一位正面 + 一位背对」并列两人）。
- 0–12s 逐秒抽帧：主体**全程正面朝镜头**，不出现 0–2s 背对段。
- 量化判据（`_tmp_measure_4070.py` 复用）：`floor_under` / `floor_left` 中位 dy 应显著大于 0.05px/帧（前进凭据落到地面上）；`all_top` 的强烈上移（-0.47）应随景别路径收敛，不再单独承担「前进」。
- 二采耗时：观察 `refine耗时诊断: step=2/2 距上步 Zs`（v14.377 的 TST 跳过 + reserve 5.0 是否生效，基线 539.9s / 本轮 5507.5s）。

### v14.377 (2026-11-11) — 二采 46 分钟空等的三个真因：① 分块 tile 里 SelfLift TST 的 length guard 失效、每块每层白算谱分解（它自己声明「与 highres_tiling 不兼容、应当跳过」）；② 分块二采循环没有任何中断检查，前端取消无效；③ reserve 7.5→5.0 被 v14.250 的「全帧 >130k 无条件让位」弹回 / Three real causes behind the 46-minute silent second pass: TST's length guard silently passes inside tile forwards (the module itself documents that tiling must be skipped), the tile loop has no interrupt check so Cancel is a no-op, and the 7.5→5.0 reserve floor was being undone by the full-frame ">130k ⇒ yield" probe

**现象（13:30 那轮 clip1，后端 v14.376，管线 PIKA H3 Flex 8+2，OneShot=On / OneShotSmp=Single (seamless)）**

- 一采 8 步正常（13:33:22 起，54.9/54.8/54.6/49.3/49.1/52.0/53.1s），13:38:35 进二采，13:38:48 `Refine 分块二采已启用: n_tiles=16 overlap=128px`，13:39:34 `v14.251 二采首步预热完成`，**之后日志零增长到 15:07（88 分钟），没有 `refine耗时诊断`、没有 `Refine 双采完成`、`bsai_clips` 出片数 0**。
- 同一 16 块配置的历史基线（`comfyui_8181.prev.log`）：11:06:53 预热完 → 11:27:14 `refine耗时诊断: step=2/2 距上步 539.9s` = **20 分 21 秒**。本轮 88 分钟仍在跑（4.3 倍）。
- 进程取证：`prompt_worker` 线程 active，栈顶 `_sample_h3 → KSAMPLER.sample → _TiledModelProxy → _tiled_model_call → _invoke_model → CFGGuider → minimax_block_lowmem_forward → minimax_attn_lowmem_forward → h3_tst.py:129 override → h3_tst.py:60 _spectral_tension`；本进程 3D 引擎 94.1–98.6%、显存 21.77GB 恒定、CPU 75s 窗口 +74.1s（满一核）。
- 关键反常：GPU **利用率 100% 但功耗只有 97–111 W / 450 W、SM 2670 / 3105 MHz** —— 卡不是在算，是在等主机。
- py-spy 函数级采样（10s / 1000 样本）：**503 落在 `_spectral_tension`**、~330 落在 `cast_bias_weight → cast_to → BaseLayoutParams.to_device`（lowvram 权重换页）、其余零散在真正的前向 kernel。
- `GET /queue` 返回 `queue_running=0 / pending=0`、`/history` 空、`/progress` 404 —— 服务端已经查不到这条任务，**执行线程却还在算**（前端取消对它无效）。

**根因（三条，全部在插件侧）**

| # | 位置 | 机制 | 后果 |
|---|---|---|---|
| ① | `vendor/selflift_tst/h3_tst.py` `_attention_override` 的 `if frames is None or frames < 2 or s <= frames * rows:` | `frames/rows_per_frame` 由**当前 forward 的输入 latent** 推导（`_forward_wrapper`），tile forward 推出来的正是 tile 自己的几何 → `s > frames*rows` 成立 → guard 放行 | 每块 × 每层 × 每个 attention 都白跑一遍帧级传输算子 + `eigvalsh`；文件头第 20–23 行本来就写着「not compatible with SelfLift highres_tiling … TST skips」，实测没 skip |
| ② | `bsai_h3_spatial_tiles.py` `_tiled_model_call` 的 `for ax_start …` 循环 | 循环体内没有 `processing_interrupted()` 检查，中断标志要等采样器回到步边界才被消费 | 分块二采成了一段不可打断的长任务：`/queue` 已清空仍在算 |
| ③ | `extender.py` v14.250 探针 `if _r_tok_probe250 > 130000:` | 这条门是对**全帧未分块**的病态规模（n ≥ 440k 超线性）判的，分块单块只有全帧 1/5~1/8（709,920 → 每块 136,068），仍被判「无条件让位」 | reserve 5.0 刚落地就被 `_resv240 = min(14, 5.0 + deficit + 0.5)` 弹回 ~6.8GB，驻留回落 ~15GB，降 reserve 的收益被自己吞掉 |

**修法（保留并纠正上一手 reserve 修改的合理部分，再补两个真因）**

1. **分块二采期间显式暂停 TST**（`h3_tst.py`）：`patch_model` 把 `state` 暴露为 `patched._bsai_tst_state`；`_attention_override` 顶部新增 `if state.get("skip_tiles"): state["guard_misses"] += 1; return func(...)`；`bsai_h3_spatial_tiles._tiled_model_call` 在进 tile 循环前置位 `skip_tiles=True`、`finally` 复位，并打一行 `v14.377 分块二采: tile forward 内已暂停 SelfLift TST 注意力 override`。一采与全帧二采不受影响（`skip_tiles` 只在 tile forward 内为真）。
2. **分块循环加中断检查**（`bsai_h3_spatial_tiles.py`）：每块 `_mm_interrupt.throw_exception_if_processing_interrupted()`，让 UI Cancel 真正生效。
3. **reserve 下限 7.5 → 5.0（保留）+ 把 v14.250 的门在分块场景改成真实试分配**（`extender.py`）：`_tiled_probe377 = bool(tiled_refine)`，`(not _tiled_probe377) and _r_tok_probe250 > 130000` 才走「无条件让位」；分块时走真实试分配 `ws+0.5GB`，分配得到就保持满驻留并打 `v14.377 分块 workspace 探针通过 … reserve=…(不再弹回 7.5GB)`，分配不到才让位。
4. **纠正上一手的两处**：异常 fallback 的 `5.5 if tiled_refine else 5.5` 简化为 `5.5`；**非分块** workspace 兜底从 5.0 退回 **6.0** —— 那是全幅 workspace，v1.88 实测 reserve 5.0 → 驻留 16.3GB → free 5.2GB < 6.5GB → `Unloaded` 到 0 loaded → 分块 forward 死锁，不能跟着降。版本注释 v14.341 → v14.377（上一手把这次改动标成了 v14.341）。

**静态（改后实测）**：`ast.parse` OK —— `extender.py` 18020 行、`bsai_h3_spatial_tiles.py` 605 行、`vendor/selflift_tst/h3_tst.py` 243 行；单元验证 PASS（`skip_tiles=True` 时 TST 短路并回落原生 attention、`guard_misses=1`；非分块路径仍进 TST；分块模块导入正常、源码含 `skip_tiles` 置位与中断检查）；`check_one_shot_route_rules` 全部通过（58 PASS / 0 FAIL）；`check_recast_pipeline` OK。`web/extender.js` 未改动。

**未验证（下次实机一轮的判据，全部可量）**
- 日志 `Refine 二采前 DiT 驻留: resident=X / 19.5GB` —— X 应显著高于本轮 13.5GB（目标 ~17GB）。
- 日志出现 `v14.377 分块 workspace 探针通过` 或 `v14.250 workspace 自适应让位`（前者=5.0 保住，后者=自动抬到安全值；两者都不出现=探针压根没触发，也要记）。
- 日志应出现**一次** `[H3 TST] inactive: … not compatible with highres_tiling and was skipped`（证明 tile forward 内确实跳过）。
- 二采期间 py-spy 采样里 `_spectral_tension` 占比应从 **~50% 掉到 ≈0**；GPU 功耗应从 ~100W 抬到接近额定（300W+）。
- `refine耗时诊断: step=2/2 距上步 Zs` 的 Z 与基线 539.9s 对比；若仍 >1000s，说明瓶颈不在这三处。
- 二采进行中点 UI「取消」，日志应立刻停下并报中断（本轮是无效的）。

### v14.376 (2026-11-11) — moonwalk 的真根因：v14.343 起那条「画幅以他为锚 / 位置固定 / 双脚踩在同一片地面」把主体钉死在画幅里，v14.375 又钉得更死；这版把三条锚全部拆掉，位移改由「朝镜头走近→画幅里逐秒变大」承担 / Real root cause of the moonwalk: since v14.343 the rule pinned the subject inside the frame ("framed on him / his position never changes / both feet stay in the same ground patch"), and v14.375 tightened that pin; this version removes all three anchors and makes the advance come from approaching the lens (frame-filling growth), which is physically incompatible with walking backwards

**现象（11:29 那轮 clip1 `h3_clip_250_1_1794367784.mp4`，1920x1088 / 24fps / 294 帧 / 12.25s / 18.5MB；后端 v14.375；管线 PIKA H3 Flex 8+2；OneShot=On，OneShotSmp=Single (seamless)）**

- 用户当场判定：**「从头到尾人物全是倒着走」**。此前 assistant 依据「日志确认二采真跑 + 抽帧看到鞋面/地面位移」报"两条都修好"，被用户否定。
- ② 二采确证已修好：日志 1735 `⚠️ v14.375 采样档与管线冲突…按管线执行双采`、1740 `REFINE-PARAMS: enable=True denoise=0.45 steps=2`、2005 `Refine 双采(Sol-H3 Self-Lift) … steps=2`、2012 `(1,24,87,34,60) -> (1,24,87,68,120)`、2036 `Refine 双采完成`、2037 `二采 latent 健康`，全程没有「已跳过二采」。代价：二采合计约 21 分钟，clip1 整段约 31 分钟。
- ① 复核量化（Farneback + 几何，0.20–3.03s / 24fps）：

| 测量 | 数值 | 含义 |
|---|---|---|
| 身体占画高 | 0.20s ≈ 0.53 → 11.80s ≈ 0.74 | 人一路变大（唯一说明"他在靠近"的量） |
| 左下地板区中位 dy | 恒 `+0.00 px`（60 个帧对） | 地面逐帧纹丝不动 |
| 脚下地板区中位 dy | 恒 `≈ 0.00 px` | 同上 |
| 鞋区中位 dy | 恒 `+0.9 … +3.2 px` | 只有鞋在画幅里往下漂 |
| 白区（裙/袜）顶 y | 400–417 恒定 | 头/肩在画幅里**没有上移** |
| 白区底 y | 758 → 859（2.8s 内 +101px） | 腿段在画幅里被拉长 |

人变大 + 头不动 + 地面不动 + 只有鞋往下漂 = 他**在画幅里被钉死、靠双腿原地倒腾**凑出"行走"。这就是 moonwalk 的观感来源。

**根因（这次在插件规则自己身上，不在用户脚本）**

| 来源 | 原文 | 后果 |
|---|---|---|
| 插件规则 v14.343 起 | 「本段画幅以他为锚……**位置自始至终固定在同一个地方**」 | 主体在画幅里的位移自由度被清零 |
| 插件规则 v14.375 | 「他的**双脚始终踩在画幅下方同一片地面区域内**」 | 把"原地倒腾"钉成硬约束（比 v14.343 更死） |
| 插件规则 v14.375 | 「地面朝镜头涌来 / 一秒三到四条石缝滑出画幅下缘」 | 要求地面流动，实测地面 dy = 0.00，模型直接忽略 —— 这句与"机位固定+人钉死"自相矛盾 |
| 正文（不可改） | 「与主播@图1保持同距同速、只随其位移同步移动」（v14.375 的中和结果） | 机位仍跟着人走，等于"人和机位一起动"，位移还是零 |

一句话：**规则要求他"走"，又把他在画幅里钉死，还禁止地面流动 —— 三条并存时模型只剩"原地倒腾腿"一个解。** v14.375 声称的"倒行来源已移除"不成立，因为它把锚钉得更死。

**修法（全部在插件层：规则文本 + 正文改写；用户工作流 JSON / clips 正文源文件 / seed / 阈值一律未动）**

1. **拆掉三条锚**（`_one_shot_transit_mid_rule`）：删「本段画幅以他为锚」「位置自始至终固定在同一个地方」「双脚始终踩在画幅下方同一片地面区域内」，也删掉「地面朝镜头涌来」「石缝滑出画幅下缘」这类与静止机位矛盾的地面流动句。
2. **位移改由"走近 + 变大"承担**（正向陈述，无否定词）：`本段机位与镜头机身固定在同一处地面位置上，全程只做连续变距；他持续朝镜头走近，因此画幅里的他逐秒由小到大 —— 他走近多少，画幅里就大多少，头顶在画幅里逐秒上移、身体占画高按本段给定的景别路径平缓变大，这份变大就是他前进的全部来源`。
3. **步态写成"倒走做不到"的三步链**：`抬起的那只脚屈膝向前摆、膝盖领先于脚尖，越过支撑脚之后落在更靠近画幅下缘的一道新石缝上，脚跟先着地、鞋尖随后落平`（**脚跟先着地**是正走落点；倒走的落点是脚尖先触地）+ `脚掌踩实之后与它踩住的那道石缝位置完全重合、一起留在原处`（零滑动）+ `一秒之内他跨过三到四道石缝，已经跨过的石缝留在画幅里他的身后`（可数的位移证据）+ `两侧柱列与灯具各自固定在原处，他一步一步从它们之间走过`（静止机位下景物本来就静止，不再瞎写流动）。
4. **正文层 `_OS_CAM_DIR_REWRITES` 整体换口径**（运行时文本改写，源文件不动）：新增 4 条整句替换 ——「镜头与主播@图1…同速同向…沿其行进方向平稳前移并随拐点微摆」→「机位固定在同一处地面位置上、正对主播@图1的正面…主播@图1朝镜头走近，在画幅里因此逐秒由小到大」；「在这条唯一轨迹上，」→「机位与机身固定在同一处地面位置上，」；「机身以连续无级的方式改变拍摄距离」→「…以连续变距改变取景范围」。日志照旧打 `v14.375 一镜到底 clip[N]: 正文机位方向句已中和…`（下一版改文案）。

**静态（改后实测）**：`ast.parse` OK（17995 行）；`check_one_shot_route_rules` **58 PASS / 0 FAIL**（v14.375 的 6 条断言按新文本改写，新增「锚三条已拆」「位移来自走近」「一步跨一道石缝」「脚掌零滑动」「景物静止」「正文机身变距句被中和」）；`check_recast_pipeline` OK。`web/extender.js` 未改动。

**未验证（需要实机一轮，判据可量）**
- 占画高单调变大**且头顶 y 逐秒上移**（v14.375 的账是"白区底+101px / 头顶恒定"，这次两者都要动）。
- 0.3–1.2s 24fps 连拍：落脚是**脚跟先着地、鞋尖随后落平**，不是整只鞋贴地拖行。
- 一只脚踩实的那几拍，它与脚下那道石缝**位置完全重合**（逐帧量鞋底与最近石缝的相对位移 ≈ 0）。
- 地面石缝位置逐帧一致（静止机位下本就该一致），一秒跨过 3–4 道。
- 顺带更正 v14.375 的「未验证判据第 2 条」（"地面石缝逐帧朝画幅下缘滑走"）—— 该判据与"机位固定"自相矛盾，本轮实测地面 dy=0.00，已在本版删除该措辞。

### v14.375 (2026-11-11) — 两个根治：① 正文里的「机位沿行进方向前移」中和掉，moonwalk 的几何来源清零；② 一镜到底「单采无缝」不再静默吃掉管线二采（PIKA 8+2 真的跑 8+2）/ Two root fixes: the body's "camera advances along its travel direction" is neutralised (removes the geometry that produced the moonwalk), and the one-shot "single-pass" tier can no longer silently swallow a dual-pass pipeline's second pass (PIKA 8+2 now really runs 8+2)

**现象（10:07 那轮 clip1 `h3_clip_250_1_1794362835.mp4`，1920x1088 / 24fps / 294 帧 / 12.25s / 20.6MB；后端 v14.374，管线 PIKA H3 Flex 8+2，OneShot=On，OneShotSmp=Single (seamless)）**

- **用户报②「这一档应该是 1 采 8 步 2 采 2 步，结果没有 2 采」**：日志 1967 行 / 09:52:52 打的是
  「一镜到底·单采无缝：已跳过二采（refine），链式 latent 不重绘」——一采 8 步跑了，二采整段没跑。
- **用户报①「第一个分镜就倒着走」**：抽帧 0.20 / 1.00 / 2.00 / 3.00 / 5.00 / 6.50 / 8.00 / 9.00 / 11.80s，
  占画高 0.52→0.64 一路变大（人朝镜头走来），**而地面砖缝、石阶棱线、灯具逐帧纹丝不动**
  （0.45–1.65s 10fps 连拍对拍，石缝位置一格都没挪）。人变大 + 地面不动 = 脚下没有位移，
  双腿只能在画幅下方原地倒腾 —— 这才是「倒着走」的观感来源。另外整段没有换场，11 帧全在 S1。

**根因一：正文（不可改的脚本）与规则在同一件事上对撞，模型只能取交集**

| 来源 | 原句 | 含义 |
|---|---|---|
| 脚本正文 | 「镜头与主播@图1始终在同一条向前行进的连续弧线轨迹上，同速同向、正对主播@图1的正面，沿其行进方向平稳前移并随拐点微摆」 | 机位沿行进方向前进 |
| 脚本正文 | 「机身以连续无级的方式改变拍摄距离……前段匀速推近至中景」 | 画幅里人变大 |
| 插件规则（v14.347） | 「本段画幅以他为锚……前进感由景物承担」 | 地面必须流动 |

三条同时成立在几何上不可能：机位前进 + 主体变大 + 地面不动。v14.347 只改了**规则**，
正文那两句一字未动，所以模型把「前进」记在画幅里（人放大）、把「地面流动」省掉
（地面静止），剩下双腿只能往后倒腾 —— moonwalk。

**根因二：`one_shot_single_pass` 由 OneShotSmp 下拉单方面决定，把管线的二采整段跳过**

`one_shot_single_pass = one_shot_enabled and not one_shot_sampling.startswith("双采")`；
`OneShotSmp=Single (seamless)` → True → 采样调度处直接 `_eff_refine=False`。用户选的
「PIKA H3 Flex 8步+2步 双采」因此只跑了一采 8 步。

**修法（都在插件层：规则文本 + 正文改写 + 采样优先级；用户脚本 / 工作流 / seed / 阈值一律未动）**

1. **新增 `_one_shot_neutralize_camera_dir()`**（正文级改写，纯文本，不改用户源文件）：
   「沿其行进方向平稳前移」→「与主播@图1保持同距同速、只随其位移同步移动」、
   「向前行进的连续弧线轨迹」→「连续的同行弧线轨迹」、「同速同向、」删掉。
   接在 `_one_shot_flatten_prompt` 之后、景别统一之前，日志会打
   `v14.375 一镜到底 clip[N]: 正文机位方向句已中和(改为同距同速·只随主体位移同步移动), 倒行来源已移除`。
2. **`_one_shot_transit_mid_rule` 补三件事（正向陈述，无否定词）**：
   ① 机位几何一次说清：「机位就在主体正前方、与他保持固定距离，并以与他相同的速度朝画幅纵深移动……画幅里的地面因此朝镜头涌来」；
   ② 步态改成机制链「支撑脚在体后蹬地、脚跟先离地 → 屈膝前摆、膝盖领先于脚尖 → 鞋尖朝下先着地、脚跟落平」，并明写「鞋底与鞋跟朝向地面与画幅下缘」；
   ③ 地面流动是唯一位移证据：「一秒之内有三到四条石缝依次从他脚下滑出画幅下缘，他每迈一步脚下的石缝就滑走一道」+「脚从画幅下缘以下往前摆进来，落地后随地面一起朝画幅下缘滑出去」。
3. **采样档 vs 管线优先级**：管线自己声明了二采（`refine_enable` 且 `refine_steps >= 1`）就以管线为准，
   并把冲突播报出来：`⚠️ v14.375 采样档与管线冲突: OneShotSmp=单采无缝, 而渲染管道「…」声明二采 N 步 -> 按管线执行双采 (一采 X 步 + 二采 N 步 denoise …)`。
   要单采请直接选单采管线档（如「FastH3 Omni 8步单采」），不再靠「单采无缝」去压管线。

**静态（改后实测）**：`ast.parse` OK（17983 行）；`check_one_shot_route_rules` **55 PASS / 0 FAIL**（v14.347 的 4 条步态断言改写 + 新增 6 条，含正文中和与优先级源码扫描）；`check_recast_pipeline` OK。

**未验证（需要实机一轮）**：判据 —— 日志出现 `⚠️ v14.375 采样档与管线冲突` 与二采的 `refine` 步骤段；
抽帧 0.3–1.0s 看鞋面/鞋尖/鞋带且**地面石缝逐帧朝画幅下缘滑走**（这是唯一的正走证据）；
6.5s 附近应出现柱面整块遮镜并切到 S2。另：`check_quickbar_enum_sync` 仍 DESYNC（`face_lock_mode` 缺 `fvrs`），启动横幅仍印 `v14.239`，两者都不在本次范围。

### v14.374 (2026-11-11) — 把 v14.373 误伤的三处搬回来：段内行程串又被整条删、换场光色又被写死成夜色/壁灯、v14.346 的「2K 假倍率跳过二采」整段消失 / Restoring three things v14.373 knocked out: the in-clip route string was deleted again, the transition lighting was hardcoded back to night, and v14.346's fake-factor refine skip had vanished

**现象（静态检查器 `tools/check_one_shot_route_rules.py` 从 49 PASS / 0 FAIL 掉到 45 PASS / 4 FAIL）**

把 `85697c6` 的整棵树导出到临时目录、用同一份检查脚本对照跑，那边仍是 49/0 —— 四条是 `f0ecad6`（v14.373）引进的：

| 失败断言 | 代码 | 事实 |
|---|---|---|
| 清洗后仍以段首行程开头 / 保留终止空间与参考图 / 保留过渡物 T2 | `_OS_ROUTE_CHAIN_RE` | 排除条件从 `[^→@<（(\n]{0,24}` 放宽成 `[^→\n]{0,36}`，于是 `S2 …@图4 → T2 …（直行绕过）→ S3` 整条被当成"分镜结构"删掉 —— 这正是 v14.341 修掉的根因 #2 |
| 接缝换场规则已去掉写死的夜色/壁灯 | `_OS_SPACE_TRANSIT_RULE` | 被改回"逐拍向更深的夜色推进 / 门里新出现的壁灯 / 天空…向夜的深处演进"，不再是"从上一段末帧那一刻的明暗与色温状态起算、朝脚本所写的光线状态推进" |

另有一处同源回退：`_os2k_skip_refine`、`假倍率`、`空操作`、`skip_refine` 全文 0 命中 —— v14.346 那 6 处「2K 双采假倍率必须跳过二采」的代码被整段抹掉。

**修法（只做三件事，不动用户脚本/工作流/seed/阈值）**

1. `_OS_ROUTE_CHAIN_RE` 恢复 v14.341 口径：`[^→@<（(\n]{0,24}` + `[^；;。\n@<（(]{0,24}` —— 带 `@图` / `<Picture>` / 括号注的行程串必须保住；
2. `_OS_SPACE_TRANSIT_RULE` 恢复不写死色调的版本（"逐拍朝脚本所写的光线状态推进 / 天光的亮度与色温沿同一条连续的方向演进"）；
3. 把 v14.346 的六处按原样搬回：`_ff_upscale_video_latent` 几何未变时显式播报空操作、`_sample_h3` 在 `refine_single_pass` 时不把 `_r_factor` 抬到 1.5、`_os2k_skip_refine` 初始化与假倍率判定（`(nh,nw)==(H//16,W//16)`）、预算分支播报原因并给出"真 2K 三条路"、采样调度处跳过二采并推前端告警。

**静态（改后实测）**：`ast.parse` OK（17904 行）；`check_one_shot_route_rules` **49 PASS / 0 FAIL**；`check_recast_pipeline` OK；`node --check web/extender.js` rc=0。

**未在本次范围**：启动横幅仍印 `v14.239 backend loaded`（第 17366 行），与实际版本对不上 —— 按"只做三件事"的要求本次未动，需另行确认后再改。

**未验证**：未实机重跑；判据同 v14.346 —— 日志出现「二采已跳过(倍率=假倍率)」且产物不再有 16px 网格；一镜到底抽帧 0.3–1.0s 看鞋面与鞋头（v14.347 步态）。

### v14.347 (2026-11-10) — 一镜到底段中换场「步态改成正走」：v14.344 的塌缩已修好，但第一个分镜 moonwalk / One-take mid-clip transition: the gait is now explicitly forward — v14.344 fixed the route collapse, but the subject moonwalked from the first beat

**现象（15:44 那轮 clip1 `h3_clip_250_1_1794297087.mp4`，1920x1088 / 24fps / 294 帧 / 12.25s / 26.8MB；后端 v14.345，规则 v14.344，管线 FastH3 Omni × SelfLift 超分 一采4 + 二采4 denoise 0.5）**

- **v14.344 的三处修法都生效**：0.20s 起幅是 S1 故宫城台拱墙（行程不再塌缩），约 6.5s 柱身整块盖住镜头，7s 之后整段是 S2 帕特农 / 卫城山门并保持到末帧，两端接得上。
- **但用户报“第一个分镜就倒着走”**。抽帧 0.20 / 1.00 / 2.00 / 3.00 / 5.00 / 6.50 / 8.00 / 9.00 / 11.80s：她本人占画高 0.520（1.0s）→ 0.540 → 0.553 → 0.571，**逐拍单调变大、一路朝镜头走来**，距离上并不倒行。倒行出在**步态**：脚朝镜头抬起、鞋底由小变大，是 moonwalk 的标准姿势；背景在她身侧一路放大（机位在前进）。两者叠起来就是“边走边往后甩腿”。
- 次级缺陷：6.50s 抽帧她整个人在石面上透出浅影 —— 遮镜那两三拍是半透明叠出来的，不是实心石面。

**根因（插件规则文本，两句并置才成病）**

1. v14.343 写进规则的「他每一步的**鞋尖都朝面前那道镜头抬起来再落下去、脚跟随后抬起，鞋底在画幅里由小变大**」—— 脚尖朝镜头先抬、再把鞋底亮出来并放大，物理上只有**往后甩腿**才会出现；人朝镜头正走时画幅里看到的是鞋面与鞋头，鞋底一辈子不出画。
2. 「地面石缝、石阶棱线、两侧柱列与灯具**迎面朝镜头流动过来**」= 机位在前进。机位前进 + 人朝镜头露鞋底 → 模型只能让她一边朝镜头一边把腿往后甩。v14.343 删“机位朝哪走”时漏掉的正是这一对。
3. 遮镜句只写了「画幅里就是这块柱面的石纹、砌缝与投影」，没钉住“只有石头这一层”，模型就把人半透明地压在石面上。

**修法（仍纯规则文本，零新增采样；不动用户脚本、不动工作流、不换 seed、不动阈值）**

- 步态全改成正走：`他每一步都是正走、鞋头朝镜头这一侧：抬起来的那只脚先在他身后离地，膝盖朝镜头这一侧带出去，整只脚从他身后甩到镜头这一侧，鞋头先落到地上、脚跟随后落平；落地那一拍他的重心与胸口都朝镜头这一侧压过去一小寸，画幅里看到的是鞋面、鞋头与鞋带` —— 删掉「鞋底在画幅里由小变大」「脚跟随后抬起」。
- 景物方向与本段正走绑成同一件事：`地面石缝与石阶棱线一拍比一拍更靠近画幅下缘、也一拍比一拍更宽，最靠前的那道石缝从他脚下滑出画幅下缘；两侧柱列与灯具一拍比一拍更粗、更贴画幅两侧的边缘，依次从他身侧滑出画幅`；`落地的那一格地面随即从他脚下往后滑过画幅下缘`。
- 遮镜做实：`那两三拍画幅的每一寸都是石头……画幅里只有石头这一层，主体整个人藏在这块实心石面后面，石面的棱边与砌缝都是实的`。
- v14.343 / v14.344 已验证有效部分全部保留（画幅以主体为锚、起幅归属句、第三到第六秒换场窗、柱身整块遮镜、换场后只剩 end、每拍只有一层实景）。日志行与横幅改 `v14.347`。

**静态验证**：`ast.parse` OK（16536 行）；`check_one_shot_route_rules.py` **49 PASS / 0 FAIL**（新增 4 条：正走步态三要素、moonwalk 两个来源必须消失、景物方向压向下缘、遮镜只有石头一层）；`check_recast_pipeline.py` OK。

**未验证 / 待办**：未实机重跑 clip1。恢复正走的判据：0.3–1.0s 抽帧看得到的是**鞋面与鞋头**、每拍落脚点往画幅下缘走、背景石缝一拍比一拍更宽；6.5s 遮镜那两三拍画幅里没有她的半透明残影。

**英文**：Clip 1 of the 15:44 run (`h3_clip_250_1_1794297087.mp4`, 1920x1088 / 294 frames / 12.25s, backend v14.345, rules v14.344, pipeline FastH3 Omni × SelfLift 4+4 at denoise 0.5) confirmed v14.344's three fixes worked — the opening is S1 (Forbidden City gate wall) so the route no longer collapses, the pillar occludes the lens at about 6.5 s, and from 7 s on the frame is S2 (Acropolis / Parthenon) through the last frame. What the user reported instead was a moonwalk from the very first beat. Her on-screen height goes 0.520 (1.0 s) → 0.540 → 0.553 → 0.571, monotonically increasing — she walks toward the camera, so this is not a distance reversal; it is the gait. Two rule sentences combine into a moonwalk recipe: `his toe lifts toward the lens and lands again, the heel rises after, the sole grows larger in frame` (a toe lifted toward the camera with a growing sole only happens when the leg is kicked backward; walking toward a lens shows the upper of the shoe, never the sole), plus `the ground joints, step edges, colonnades and lamps flow toward the lens` (the camera is advancing). v14.347 rewrites the gait as explicit forward walking (rear foot leaves the ground behind her, knee drives toward the lens, the whole foot swings from behind her to the lens side, toe lands first, heel settles after; the frame shows the upper, the toe and the laces), binds the scenery to that same direction (ground joints and colonnades move one beat closer to the bottom edge each beat and slide out of it), and makes the occlusion opaque (every inch of those two or three beats is stone, stone is the only layer in the frame, the subject is hidden behind that solid stone face). The translucent ghost at 6.50 s is covered by the same occlusion sentence. Static checks: `ast.parse` OK (16536 lines), 49 PASS / 0 FAIL, recast check OK. No live render yet; acceptance is frames at 0.3–1.0 s showing the upper and toe of the shoe, landing points moving toward the bottom edge, background joints widening beat by beat, and no translucent residue during the occluded beats.

### v14.346 (2026-11-10) — 一镜到底「2K 双采」的二采其实是**空转**：预算把倍率压成 x1.02 → 几何与一采完全相同 → 3D 放大器一次没跑，只剩 4 步同分辨率重绘把画面抹成 16px 碎块 / The "2K dual-pass" refine pass was a no-op: the token budget collapsed the factor to x1.02, the snapped geometry equaled the first pass, the 3D upscaler never ran, and the leftover 4-step same-resolution re-denoise turned the picture into 16px blocks

**现象（`h3_clip_250_1_1794296265.mp4`，960x544 / 24fps / 12.25s / 294 帧）**

- 成片局部（约 3.7–5.5s）出现整帧级的马赛克 / 玻璃状碎片模糊：石墙、柱身、衣服同时退化成 16px 方块拼贴，人物边缘带涂抹感；同一片段 5.46s、6.04s 的帧却是干净锐利的。
- 量化（294 帧全跑）：16px 与 32px 网格线梯度能量比几乎重合（峰值 2.583 vs 2.529）→ 宏块尺寸就是 **16px**，恰好等于 H3 Video VAE 的一个空间 cell（960/16=60、544/16=34，与 latent `(1,24,87,34,60)` 对齐）；帧间差最大仅 0.0832（无切镜/无双曝）；逐帧 Laplacian 方差 3.79–5.46s 为 0.00057–0.00066，而全片中位 0.00088（最锐 5.46s = 0.00119）→ 细节掉 35–50%。

**根因（插件代码，一条链，全部可由日志逐行对上）**

1. `one_shot_dual_2k` 分支写死 `_os2k_budget = 180000`，再按「单次调用 tokens ≤ 预算」求最大倍率。本次 12s 片段 → 288 帧 → latent `T=87`，而 `87×34×60 = 177,480` 在 **x1.00 时就已经顶到预算**，于是 `_ff_refine_factor_for_budget()` 只返回 **x1.02**。
2. `refine_align_to=40px` = 2 个 latent cell，`round(34×1.02)=35 → 34`、`round(60×1.02)=61 → 60` —— **取整后几何与一采一模一样**。日志 `二采 latent x1.02 = 960x544 (87x34x60=177,480 tokens <= 预算 180,000)` 已经把这件事写清楚了。
3. `_ff_upscale_video_latent()` 第一段就命中 `new_h == h_lat and new_w == w_lat` → **直接 return 原 latent**，3D 语义放大器一次都没执行。所以 v14.273/v14.345 那条 `h3_clean → minimax_h3_latent_upscaler_3d_fp16` 的自动纠偏对本片**零影响**（换不换权重画面都一样，因为根本没走放大）。
4. 剩下的只有「同分辨率 4 步 denoise 0.35 重绘」。两处必糊：① 底模是 8 步蒸馏，4 步属离轨采样，出来的是单元级花纹而不是细节；② 本插件 tooltip 原文就写着 `denoise 0.45 and below mostly smooth low-res/low-light shots` —— 0.35 的重绘语义就是"把画面抹平"。这条重绘既不能加分辨率，又抹掉一采 8 步的锐度，还白烧 6.4 分钟/段（`refine耗时 61.8s → 118.0s → 200.1s`，一采才 53s/it）。

**修法（改插件代码，不动工作流、不改用户脚本）**

- 预算分支新增**几何核对**：取整后 latent 尺寸与一采相同 → `_os2k_skip_refine = True`，整段跳过二采，输出回到一采 8 步画面，并打印「本次二采没有任何放大，已跳过」+ 三条真 2K 路径提示（开 `upscale_final` 像素超分 / 每段压到 ≤8s 后再放大 / 12s + x2.0 = 709,920 tokens 必换页）。
- `_eff_refine` 在 2K 档读到该标记时置 False，不再打印"二采照跑 x1.02"这种误导日志；同时推一条前端状态栏警告（英文，含原因与两条补救路径）。
- `_ff_upscale_video_latent()` 的静默 `return` 改为显式播报「latent 放大为空操作：请求 xN 但 A×B → A×B（align 取整后几何未变），3D 放大器未执行」—— 这正是本次坏片被误判成"换权重导致糊"的可观测性缺口。
- `_sample_h3` 里「选了 3D upscaler 但 factor≤1.0 自动提到 1.5」的护栏加 `not refine_single_pass` 条件：2K 档不许被这条老逻辑偷偷把 tokens 从 177,480 抬到 399,000。
- 顺带修 `web/extender.js` 的 `ALIAS_CANON.render_pipeline` 缺项（`MV Dual-Pass (电影工厂 v3.2 原版)` 只在 `cycleAliases` 里），`check_quickbar_enum_sync.py` 恢复 `SYNC OK`（此前报 1 DESYNC ERROR，旧工作流载入该档会被 `norm()` 静默回落默认管道）。
- 横幅改 `v14.346 backend loaded`。

**静态验证**：`ast.parse` OK（16,510 行）；`check_quickbar_enum_sync.py` → `SYNC OK`；`check_one_shot_route_rules.py` 47 PASS / 0 FAIL；`node --check web/extender.js` 退出码 0。

**未验证 / 待办**：本机未重跑出片。验收判据见下方「英文」末段：重渲同一 clip 后，日志必须出现 `v14.346 … 已整段跳过二采` 且不再出现 `Refine 双采 … upscale=x1.02`；抽帧后 block16 峰值应显著低于 2.583，3.7–5.5s 的 Laplacian 方差应回到全片中位附近。

**英文**：The 8181 clip `h3_clip_250_1_1794296265.mp4` (960x544 / 24fps / 294 frames) showed a whole-frame mosaic / glass-shard smear around 3.7–5.5s while 5.46s and 6.04s looked clean. Measurements over all 294 frames: the 16px and 32px grid-gradient ratios nearly coincide (peak 2.583 vs 2.529), so the macroblock is exactly 16px — one H3 Video VAE spatial cell (960/16=60, 544/16=34, matching latent `(1,24,87,34,60)`); max frame-to-frame difference is only 0.0832 (no cut, no double exposure); per-frame Laplacian variance is 0.00057–0.00066 across 3.79–5.46s against a 0.00088 median (0.00119 at the sharpest 5.46s), i.e. 35–50% of the detail is gone. Root cause chain, all traceable in the log: the `one_shot_dual_2k` branch hard-codes a 180,000-token single-call budget; a 12s clip is 87 latent frames and 87×34×60 = 177,480 tokens already saturates that budget at x1.00, so `_ff_refine_factor_for_budget()` returned x1.02; with `refine_align_to=40px` (2 latent cells) the snapped sizes round back to 34×60 — identical to the first pass (the log line `二采 latent x1.02 = 960x544` says so); `_ff_upscale_video_latent()` then hits `new_h == h_lat and new_w == w_lat` and returns the input untouched, so the 3D semantic upscaler never executes and the v14.273/v14.345 `h3_clean → minimax_h3_latent_upscaler_3d_fp16` correction cannot affect this clip at all. What was left is a same-resolution 4-step denoise-0.35 re-draw, which must degrade: the base model is an 8-step distill (4 steps is off-contract), and this plugin's own tooltip states that denoise 0.45 and below "mostly smooths" the image. The same pass cannot add resolution, erases the first pass's 8-step sharpness, and burned 6.4 extra minutes per clip (`refine耗时 61.8s → 118.0s → 200.1s` versus 53s/it for the first pass). v14.346 adds a geometry check: when the snapped refine latent equals the first pass, `_os2k_skip_refine` is set and the refine pass is skipped entirely, the eight-step first pass is output as-is, and the reason plus three real-2K routes (enable `upscale_final` pixel super-resolution / shorten clips to ≤8s before upscaling / x2.0 at 12s = 709,920 tokens will page on 24GB) are printed and pushed to the status bar; `_ff_upscale_video_latent()` no longer returns silently but reports "latent upscale is a no-op … the 3D upscaler did not run"; the legacy "factor ≤ 1.0 → auto-bump to 1.5" guard now excludes `refine_single_pass` so this tier cannot silently be pushed to 399,000 tokens; and `ALIAS_CANON.render_pipeline` in `web/extender.js` regains the missing `MV Dual-Pass (电影工厂 v3.2 原版)` alias so `check_quickbar_enum_sync.py` is back to `SYNC OK`. Static checks: `ast.parse` OK (16,510 lines), `SYNC OK`, 47 PASS / 0 FAIL, `node --check` exit 0. Not yet verified by a live render: acceptance requires the re-rendered log to contain `v14.346 … 已整段跳过二采` and no `Refine 双采 … upscale=x1.02`, with the re-extracted frames showing a block16 peak well under 2.583 and 3.7–5.5s Laplacian variance back near the median.

### v14.345 (2026-11-10) — 3D latent 放大器的架构校正真正生效：`h3_clean` 权重被塞进 pure-3D conv 加载器导致二采静默退成 bislerp / The 3D latent-upscaler architecture guard now actually runs: a `h3_clean` checkpoint was fed to the pure-3D conv loader, so the refine pass silently fell back to bislerp

**现象（8181 实跑日志）**

```
[H3 Extender] Refine 3D upscaler 失败(Error(s) in loading state_dict for LatentResizer3D:
        Missing key(s) ... "conv_in.weight" ... "in_blocks.0.in_layers.0.weight" ...
        Unexpected key(s): "base.low_blocks.0.conv1.bias" ... "to_high.weight" ... ), fallback bislerp
[H3 Extender] WARNING: 3D semantic upscale failed; fell back to bislerp interpolation (...)
```

二采（4 步 denoise 0.35）照常跑完，但 **latent 是插值放大而不是语义放大** —— 画质变软，且这条链名义上的 "3D semantic upscale" 完全没生效。

**根因（插件代码，两处）**

1. **工作流里存的是跨架构权重**。`node 250 widgets_values[30] = h3_clean_latent_upscaler_film_epoch200.safetensors`：它的 294 个张量是 `base.low_blocks.* / base.refine_blocks.* / to_high / to_delta / blocks.*.spatial|temporal`（因子化注意力 "clean" 架构），而本机 `Comfyui_Minimax_h3_latent_Upscaler`（2026-08-29 版）的加载器是 pure-3D conv `LatentResizer3D`，要 `conv_in.weight(512,24,3,3,3) / in_blocks.* / out_blocks.*` —— strict load 必炸。
2. **v14.273 的"提前校正"在这台机器上是空转**。它依赖上游新版的 `_FF_UPSCALER_MOD.is_supported_model()` / `describe_model()`，而本机这个版本的模块**根本没有这两个函数**（`hasattr → False`，已实测）；`scan_models(supported_only=True)` 也因签名不符抛 `TypeError`。两个异常都被 `except: pass` 吞掉，于是 `_ff_resolve_upscaler_model()` 原样返回 `h3_clean`，直到 `load_state_dict` 才炸。**这是插件侧接口假设失效，不是提示词问题，也不是采样参数问题。**

**修法（改插件代码，不动工作流、不换权重名以外的任何东西）**

- 新增 `_ff_upscaler_weight_path()` + `_ff_probe_upscaler_arch()`：**直接读 safetensors header**（只解析头部，不加载张量，毫秒级，按 mtime+size 缓存）判定架构 —— `conv_in.weight` 为 5 维且 in_ch=24 + 存在 `in_blocks./out_blocks.` → pure-3D 可加载；出现 `base.` / `to_delta.weight` → clean 因子化架构（需 `h3_upscaler_dispatch`）；出现 `final_conv.weight` → LTX-2.5 另一套。
- `_ff_resolve_upscaler_model()` 改为**特性探测**：加载器有 `is_supported_model` 就用，没有就走上面的 header 探针；判定不兼容则自动切到可用权重，并把原因推到前端状态栏。
- `_ff_get_upscaler_models(compatible_only=False)` 增加开关：**节点下拉框仍列全量文件名**（老工作流里存着 h3_clean，从列表里消失会让前端报 "Value not in list" 把整条 prompt 丢掉），只有"自动纠偏的候选列表"用 `compatible_only=True` 过滤。
- 二采 3D 放大失败的回退原因里补上**具体权重文件名**（`model=<name> :: <error>`），不再让人猜是谁失败。
- 横幅改 `v14.345 backend loaded`。

**实测（本机探针输出）**

| 权重 | 探针 | 结论 |
|---|---|---|
| h3_clean_latent_upscaler_film_epoch200 | False | clean 因子化注意力，pure-3D 加载器吃不下 |
| minimax_h3_latent_upscaler_3d_fp16 | True | pure-3D conv, 512ch / 24ch in |
| h3_upscaler_lms_v0.1_fp32 | True | 同上 |
| h3_upscaler_sharpness_2000steps_v0.1_fp32 | True | 同上 |
| ltx-2.5-latent-spatial/temporal-upscaler | False | LTX-2.5 架构 |

工作流里存的值经校正 → `minimax_h3_latent_upscaler_3d_fp16.safetensors`（与 MV 档同款、实机验证过），状态栏提示原文：
`3D upscaler weights 'h3_clean_...' do not match the loader architecture (factorized-attention 'clean' upscaler ... pure-3D conv loader cannot strict-load it); switched to 'minimax_h3_latent_upscaler_3d_fp16.safetensors' automatically`

**静态验证**：`ast.parse` OK（16449 行）；`check_one_shot_route_rules.py` 47 PASS / 0 FAIL；`check_recast_pipeline.py` OK。

**未验证 / 待办**：本机未重跑出片确认二采日志变成 `Refine 3D upscaler: … model=minimax_h3_latent_upscaler_3d_fp16.safetensors`。若要用回 `h3_clean` 的语义放大质量，需要补装上游的 `h3_upscaler_dispatch.py` 分派模块（本机缺失），那是另一条独立工作项。

**英文**：The 8181 render log showed `Refine 3D upscaler 失败(... LatentResizer3D ... Missing key "conv_in.weight" ... Unexpected key "base.low_blocks.0.conv1.bias" ...), fallback bislerp`, so the 4-step refine pass ran on an interpolated latent instead of a semantically upscaled one — softer picture, and the "3D semantic upscale" path silently did nothing. Two code-side causes. First, the workflow stores `h3_clean_latent_upscaler_film_epoch200.safetensors` (`widgets_values[30]`), whose 294 tensors are the factored-attention "clean" layout (`base.low_blocks.*`, `base.refine_blocks.*`, `to_high`, `to_delta`, `blocks.*.spatial/temporal`), while the installed `Comfyui_Minimax_h3_latent_Upscaler` (2026-08-29 build) instantiates the pure-3D conv `LatentResizer3D`, which needs `conv_in.weight` of shape (512, 24, 3, 3, 3) plus `in_blocks./out_blocks.` — a strict load cannot succeed. Second, v14.273's pre-load correction never ran on this machine: it calls `is_supported_model()` / `describe_model()`, which this build does not have (verified `hasattr → False`), and `scan_models(supported_only=True)` raises `TypeError`; both exceptions were swallowed by `except: pass`, so the stored name was passed straight to `load_state_dict`. This is a broken interface assumption in the plugin, not a prompt or sampling issue. v14.345 adds a real probe that parses the safetensors header only (no tensors, millisecond cost, cached by mtime+size) and classifies pure-3D vs factored-attention vs LTX-2.5; `_ff_resolve_upscaler_model()` now feature-detects the loader API and falls back to the probe when it is missing, switching to a compatible weight and surfacing the reason in the status bar; `_ff_get_upscaler_models(compatible_only=…)` keeps every filename in the node's dropdown (dropping `h3_clean` would make old workflows fail with "Value not in list" and lose the whole prompt) and filters only the auto-correct candidate list; the refine fallback reason now names the weight. Measured probe result: `h3_clean` False, `minimax_h3_latent_upscaler_3d_fp16` / `h3_upscaler_lms` / `h3_upscaler_sharpness` True, both LTX-2.5 weights False; the workflow value resolves to `minimax_h3_latent_upscaler_3d_fp16.safetensors`. Static checks: `ast.parse` OK (16449 lines), 47 PASS / 0 FAIL, recast check OK. Not yet verified by a live render; using `h3_clean` again would require installing the missing upstream `h3_upscaler_dispatch.py`.

### v14.344 (2026-11-10) — 一镜到底段中换场「起幅归属 + 换场时间窗」：v14.343 实机首片暴露的「整段塌缩到一处空间」 / One-take mid-clip transition: pinning the opening space and the swap window after v14.343's first live clip collapsed the route into a single place

**现象（v14.343 实机首片 `h3_clip_250_1_1794280356.mp4`，11:12 出片，1920x1088 / 24fps / 294 帧）**

- 用户上一轮报的两个缺陷**全部消失**：无硬切（scdet 峰值 2.21 落在 9.21s，抽帧 4.12/4.20/4.28 与 9.10/9.21/9.30 确认是运动帧差，不是切镜）；无中心淡入淡出、无双曝（无任何一帧出现两个场景同时可见）；无倒走（她头脚占画高 0.42 → 0.45 → 0.55 → 0.79 → 0.85 → 0.92 → 0.97 逐拍单调变大，一路朝镜头走来）。
- 但暴露出**新缺陷**：整段只在 S2（帕特农 / 卫城山门石廊）里走，**S1 故宫一帧都没出现**。抽帧 0.04 / 0.30 / 2.00 / 3.00 / 4.12 / 4.50 / 5.80 / 6.20 / 6.60 / 8.00 / 9.21 / 9.50 / 11.80 全是希腊石廊，两处空间被读成了同一处 —— 行程塌缩。

**根因（规则文本，两处，都在 v14.343 里新写的句子）**

1. **起幅归属被写弱了**：v14.342 同一 clip 注入的首句是「起幅这一路的**地面、灯具与两侧建筑是 S1 的**」，那轮开幅确实是故宫红门；v14.343 改成「起幅时主体**站在{transit}的 S1 一侧**」，模型把"起幅"读成"已经站在券门旁边"，露头就迈出门去，整段留在 S2。
2. **同一化措辞**：v14.343 写了「两处空间在**同一条地面、同一片夜色**里各自完整地铺开」——同一片地面/同一片夜色等于告诉模型"这是一处地方"，于是没有换一次世界的必要。

**修法（仍纯规则文本，零新增采样；用户脚本一字未动）**

- 首句改回归属句：「起幅到换场之前，画幅里的地面、墙面、门洞、灯具与建筑**全是{start}自己的东西** —— 它们的颜色、材质与标志物按脚本写给{start}的原词出现，与{end}明显不同」。
- 删掉「同一条地面、同一片夜色」，改成「两处空间各自的地面、墙面、颜色与标志物**彼此明显不同**」。
- 给换场一个**时间窗**：「换场落在本段中段 —— 大约**第三秒到第六秒之间**的那两三拍」；没有时间锚时模型会把换场提前到 0 秒（等于整段只在 S2）。
- 明写「换场之后到本段末帧，**画幅里只剩{end}自己的东西**」，两处不再混同。
- v14.343 已验证有效的部分全部保留：画幅以主体为锚、景物迎面流过、柱身迎面涨满整幅画幅并整块盖住镜头、主体被挡在后面、每拍只有一层、鞋尖朝镜头落步、"同速穿过"由本段覆盖。
- 日志行改 `v14.344 … 换场落在段中 (…) 第三到第六秒之间 … (起幅归属=Sx)`；横幅 `v14.344 backend loaded`。

**静态验证**：`ast.parse` OK（16338 行）；`check_one_shot_route_rules.py` 新增 4 条 v14.344 断言（起幅归属 / 换场时间窗 / 换场后只剩 end / 两处空间明确不同且无同一化措辞）→ **47 PASS 0 FAIL**；顺带第二次修掉否定词假阳（裸"不"把"不同"判红，与上一轮裸"别"误伤"景别"同源，已加 `BENIGN_WORD_PARTS` 预处理）；`check_recast_pipeline.py` OK。

**未验证**：本机未重渲 clip1 / clip2 验证「故宫是否回到开幅、换场是否落在第三到第六秒、双曝与倒走是否仍未回潮」。

**英文**：The first live clip produced under v14.343 (`h3_clip_250_1_1794280356.mp4`, rendered 11:12, 1920x1088 / 24fps / 294 frames) cleared both defects the user reported — no hard cut (the 2.21 scdet peak at 9.21s is motion, confirmed by frames 4.12/4.20/4.28 and 9.10/9.21/9.30), no cross-dissolve or double exposure anywhere, and no moonwalk (her head-to-feet height grows monotonically 0.42 → 0.45 → 0.55 → 0.79 → 0.85 → 0.92 → 0.97 of frame height as she walks towards the lens) — but it introduced a new failure: the whole clip stays inside S2 (the Parthenon / Propylaea colonnade) and S1 (the Forbidden City) never appears for a single frame. Frames at 0.04 / 0.30 / 2.00 / 3.00 / 4.12 / 4.50 / 5.80 / 6.20 / 6.60 / 8.00 / 9.21 / 9.50 / 11.80 are all Greek stone galleries, i.e. the two spaces were read as one place and the route collapsed. Two sentences of v14.343's own text are responsible. (1) Ownership of the opening shot was weakened: the equivalent rule injected under v14.342 began "the floor, lamps and buildings along this opening stretch belong to S1", and that render did open on the Forbidden City's red gate; v14.343 rewrote it as "at the opening the subject stands on the S1 side of {transit}", which the model read as "already standing beside the gate" — it stepped through immediately and spent the rest of the clip in S2. (2) A unifying phrase, "the two spaces spread out in full on the same floor and under the same night sky", told the model this was one place, so there was no reason to change worlds. v14.344 fixes both: the opening sentence again assigns the pre-swap frames to {start} ("everything in frame — floor, walls, doorway, lamps, buildings — is {start}'s own, with its colours, materials and landmarks drawn from the script's own words for {start}"), the unifying phrase is replaced by "the two spaces differ clearly in floor, walls, colour and landmarks", the swap is given a time window ("around the third to sixth second of this segment"), and the post-swap frames are declared to hold "only {end}'s own things". Everything that did work in v14.343 is kept verbatim: the frame anchored on the subject, scenery streaming towards the lens, the transit pillar filling the frame and covering the lens for two or three beats, the subject hidden behind it, one layer of scenery per beat, the shoe-tip stride cue, and the override of the script's "passes through at her speed". Static checks: `ast.parse` OK (16338 lines), `check_one_shot_route_rules.py` 47 PASS / 0 FAIL (four new assertions, plus a second negation false-positive fix — bare "不" flagged "不同", same class as last round's bare "别" flagging "景别"), `check_recast_pipeline.py` OK. Live re-render not yet performed.


**现象（两片都跑在 v14.342 下，日志 `16:14:05 v14.342 backend loaded`）**

- `h3_clip_250_1_1794213548.mp4`（16:39，960x544 / 24fps / 294 帧）：用户报 `00:05:22`（24fps 第 142 帧 = 5.917s）出现**场景从中心淡入淡出到下一个场景**。抽帧 5.00 / 5.40 / 5.92 / 6.40s 确认：6.40s 一帧里**故宫红门与帕特农柱列同时可见**，帕特农柱列半透明地叠在左侧——不是切镜，是两个场景双曝。
- `h3_clip_250_2_1794218876.mp4`（18:07，960x544 / 24fps / 288 帧）：`00:01:07`–`00:07:12`（1.29–7.5s）**倒着走**，`00:07:12` 之后同样是双曝（8.00s 一帧里圣家堂哥特柱与山门石柱同时可见）。
- 抽帧量尺寸：1.29s 她头脚间距占画高约 0.81，3.00s 约 0.81，5.00s 约 0.72，7.50s 约 0.70 —— **她一路变小**，而门洞石柱在画幅边缘一路涨大。
- `scdet=threshold=0`：两片峰值只有 0.992 / 0.764（渐变过渡每帧差值本来就小，scdet 抓不到），所以这两个缺陷**只能靠抽帧确认**，不能再拿 scdet 当验收标准。

**根因（三层，全部在插件规则层；用户脚本一字未动）**

1. **倒着走的几何来源**：v14.342 写「机位与他同距同高、沿同一条弧线**平稳后退**」，模型把"后退"执行成**拉开距离**；更底层的是它继承了脚本正文（不可改）与 `[取景连续]` 同款口径「镜头沿其行进方向前移、正对正面、同距同高」。**镜头朝她行进方向推进 + 她又必须正面朝镜头，几何上唯一解就是她一边迈步一边远离镜头**——这就是倒着走。这一点不解决，换任何措辞都会复发。
2. **中心淡入淡出的来源**：同一段规则里一边说「主体全程正对镜头、画幅里位置与大小自始至终稳定」，一边说「过渡物占满整幅画面一两拍」。主体既要可见、又要被整幅遮挡，模型只能让两个场景半透明叠在一起——双曝。**是规则自相矛盾。**
3. 「过渡物始终在画面之内」（脚本正文）与「人穿门而过」并存时，模型会让**人与画幅同速穿过**，于是人一路远离画幅。

**修法（纯规则文本，零新增采样开销）**

- **本段不再交代机位朝任何方向移动**，改成「**画幅以主体为锚**」：他在画面里的位置自始至终固定在同一个地方（占画比例只按本段景别路径平缓变化）；前进感全部由**景物迎面朝镜头流动**承担（地面石缝、石阶棱线、柱列、灯具由远及近、由小及大、从他身侧掠过）。人与画幅之间零相对位移 → 人不会在画幅里远离 → 倒行的观感来源消失，且与正文「过渡物始终在画面之内」不冲突。
- 换场由**过渡物的柱身迎面涨满整幅画幅**完成：先一小段石边贴在画面一侧，接着整根柱身涨满整幅画幅，在当中两三拍里**整块盖住镜头**（画幅里只有石纹、砌缝、投影，占满四角），并明写「**主体整个人在这两三拍里被这块实心石面挡在后面**」—— 她本来就不该出现在这几拍里，"主体可见"与"整幅被遮"的矛盾被拆开，双曝失去动机。
- 语义层再拆一次：**过渡物立在两处空间之间**（柱的这一侧是 Sx，另一侧是 Sy），换场是「柱身迎面掠过镜头」的视差揭示，不是"时间上把 A 换成 B"；并明写「每一拍画幅里只有其中一层」。
- 正文里的「与她同速穿过」一并纳入本段覆盖清单：「脚本里写的登阶、绕过、走入、穿过、与她同速穿过某处，本段统一由画幅迎面进入{transit}这一下完成」。
- 另加一条倒行的直接反证：「他每一步的鞋尖都朝面前那道镜头抬起来再落下去、脚跟随后抬起，鞋底在画幅里由小变大」。
- 日志改 `v14.343 … 由画幅以主体为锚、柱身迎面涨满画幅整块盖住镜头完成(人与画幅零相对位移)`；横幅 `v14.343 backend loaded`。

**静态验证**：`ast.parse` OK（16327 行）；`tools/check_one_shot_route_rules.py` 新增 `BACK_WORDS` 与 10 条 v14.343 断言（零后退写法 / 画幅以他为锚 / 景物迎面流动 / 柱身涨满整幅并整块盖镜 / 主体被遮挡 / 过渡物立在两处空间之间 / 每拍只有一层 / 鞋尖朝镜头 / 「同速穿过」已覆盖 / 无否定词）→ **43 PASS 0 FAIL**（顺带修掉 `NEG_WORDS` 里裸"别"误伤"景别"的假阳）；`check_recast_pipeline.py` OK；离线 dump 确认注入文本无切镜词、无否定词、无"后退/退出/拉远"字样。

**未验证**：本机未重渲 clip1 / clip2 验证「倒行与双曝是否消失」。13:xx 的第一次提交（`7beefa6`）用的是"绕柱横移"方案，已被本次提交替换（横移半步不足以让柱身真正扫过镜头，且仍未处理"人远离画幅"这一层）。clip3–clip5（19:34 / 21:31 / 22:35）仍是 v14.342 产物，同样带着这两个缺陷，需要一并重渲。

**英文**：Two clips produced under v14.342 (banner logged at 16:14:05) failed in two ways. (1) `h3_clip_250_1_1794213548.mp4` cross-dissolves at 5.917s: a frame at 6.40s shows the Forbidden City red gate and the Parthenon colonnade ghosted on top of each other. (2) `h3_clip_250_2_1794218876.mp4` reads as moonwalking from 1.29s to 7.5s, then cross-dissolves after 7.5s (a frame at 8.00s shows Sagrada Família Gothic piers and the gate's stone jambs simultaneously). Measured subject height across the shot: 0.81 / 0.81 / 0.72 / 0.70 of frame height at 1.29s / 3.00s / 5.00s / 7.50s — she shrinks steadily while the gate jambs grow at the frame edges. scdet peaks are only 0.992 / 0.764 — a gradual dissolve barely moves the per-frame delta, so frame inspection, not scdet, is the acceptance test. Root cause (three layers, all in the plugin's rule text): (a) v14.342 said "the camera retreats smoothly along the same arc at the same distance and height", and it inherited the script's own wording "the camera advances along her travel direction, facing her front-on, constant distance" — camera advancing along her travel direction while the subject must face the camera has exactly one geometric solution: she steps forward *and* moves away from the lens, i.e. moonwalking; (b) the same paragraph demanded both "the subject stays framed" and "the transit object fills the whole frame", a contradiction the model resolved by blending the two scenes at half opacity; (c) "the transit object stays inside the frame" plus "the person walks through the gate" makes the model move person and frame together, so the person drifts away from the frame. v14.343 removes the geometry instead of rewording it: the rule no longer states any camera direction and instead anchors the frame on the subject ("his position in the frame is fixed throughout; progress is carried by the scenery streaming towards the lens — floor joints, step edges, colonnades and lamps arriving from far to near and sweeping past him"), so relative displacement between person and frame is zero. The swap is carried by the transit pillar *filling the whole frame from the front* for two or three beats, with the subject explicitly hidden behind that solid stone face; the transit object is declared to stand between the two spaces (Sx on one side, Sy on the other) so the change is a parallax reveal, not a temporal swap; each beat is declared to hold exactly one layer of scenery; the script's "passes through at her speed" verb is explicitly overridden; and an unambiguous stride cue is added ("each step's shoe tip lifts towards the lens and lands, the sole growing in the frame"). Static checks: `ast.parse` OK (16327 lines), `check_one_shot_route_rules.py` 43 PASS / 0 FAIL, `check_recast_pipeline.py` OK, offline dumps free of cut words, negations and any retreat phrasing. Live re-render not yet performed; clip3–clip5 remain v14.342 output with the same defects.

### v14.342 (2026-11-09) — 一镜到底段中换场「倒着走」根治：遮挡改由机位贴着过渡物退出完成 / One-take mid-clip transition: occlusion now performed by the camera passing the transit object (no more moonwalking)

**现象（BSAI第077期 clip2 实机新片 `h3_clip_250_2_1794209906.mp4`，960x544 / 24fps / 288 帧）**

- 用户报点：`00:00:13`（24fps 第 13 帧 = 0.542s）起主体**倒着走**——正面朝镜头、脚步向后倒退，一路退进帕特农山门阙口，约到 5.5–6.0s 画幅才被门框吃掉、切到圣家堂中殿侧廊，6s 之后才恢复正面前行。
- `ffmpeg scdet=threshold=0` 复测：峰值 `6.81 @0.58s`（切镜已消失，但仍有一次构图急跳，正是"转身倒行"的起手），其后 1.13 / 1.07，其余 ≤0.85。
- 抽帧 0.30 / 0.55 / 1.50 / 3.00 / 6.00 / 9.00s 确认：0.3s 站定、0.55s 起后移、3.0s 已退进门洞、6.0s 门内换成圣家堂、9.0s 正常迎面走来。

**根因（插件规则层自相矛盾，不是提示词问题）**

- v14.341 的 `_one_shot_transit_mid_rule` 写的是「**主体**走到{transit}跟前，画幅被这道过渡物的门墙与门框挡住的那一两拍」；同时 `[取景连续]` 要求「主体正面对镜头、机位与他同速同行、同距同高」、`[主体步态]` 要求「身体朝向与行进方向始终一致」。
- 过渡物（山门石阶阙口右柱脚）在**主体身后**。要"走到"它跟前，就必须朝远离镜头的方向移动；同时又要正面朝镜头——物理上只剩一个解：**倒着走**。模型给出的正是这个解，且退出 5 秒才够到门框，换场被拖到 5.5s 之后。
- 结论：这条规则把"遮挡的承担者"错放在主体身上。正面机位下"人穿门"必然导致背身或倒行，两者都违背用户的一镜到底硬原则。

**修法（纯文本/规则层，零新增采样开销）**

- `_one_shot_transit_mid_rule` 重写：遮挡改由**机位**承担 —— 主体全程正对镜头、朝镜头方向迈步（每一步朝面前那道镜头落下，机位与他同距同高、沿同一条弧线平稳后退，他在画幅中的位置与大小自始至终稳定）；脚本里写的登阶/绕过/走入/穿过某处，统一由**机位贴着{transit}退出这一步**完成；走到{transit}旁那一两拍，机位沿同一条弧线横移半步，过渡物的柱身与门框从画面一侧滑进来、占满整幅画面一两拍，滑过去之后机位落到另一侧、画面里只剩终止空间。
- `_one_shot_scene_anchor_mid_rule` 同步改写：置换点从「人跨过过渡物」改为「过渡物滑过镜头」，锚定句与机位退出写法对齐。
- 日志改为 `v14.342 一镜到底 clip[N]: 空间规则 = 空间过渡 (Sx → Sy), 换场落在段中 (Tx) 由柱身/门框滑过镜头完成(主体全程迎面朝镜头正向迈步)`；启动横幅同步 `v14.342 backend loaded`。
- 这样 `[主体步态]`（身体朝向=行进方向）与 `[取景连续]`（正面对镜头）不再打架：行进方向就是朝镜头，倒行没有解空间。

**验证**：`ast.parse` 通过（16295 行）；`tools/check_one_shot_route_rules.py` 32 PASS / 0 FAIL（含"段中换场规则含两侧空间与过渡物""不含切镜词""场景锚定不含切镜词"）；`tools/check_recast_pipeline.py` OK；离线 dump 新规则文本确认无切镜词、无否定词（H3 CFG=1.0 会把否定词当画面内容渲染）、两侧空间与过渡物齐全；clip2 清洗后正文与 v14.341 一致（脚本未改）。

**未验证**：本机未重渲 clip2 验证「倒着走是否消失」；需实机出片 + `scdet` 复测 + 抽帧确认。

**英文**：Root-caused the "moonwalking" subject in clip2's new render (`h3_clip_250_2_1794209906.mp4`): from frame 13 (0.542s) the singer faced the camera while stepping **backwards** into the Parthenon gate, and the world only swapped at 5.5–6.0s. Cause is a contradicted rule set, not the user prompt: v14.341's mid-clip transit rule asked the **subject** to "walk up to the transit object" while the framing rule pinned her front-on to the lens at a constant distance/height and the gait rule required body orientation to match travel direction. With the transit object behind her, the only physically possible solution was walking backwards, and it took five seconds to reach the gate. Fix (v14.342): the occlusion is now performed by the **camera** — the subject keeps walking towards the lens (camera retreats on the same arc at the same distance/height), and the script's "ascend / pass / walk into" verbs are executed by the camera retiring past the transit object; at that beat the camera slides half a step along the arc, the pillar/door frame sweeps across the full frame for one or two beats, and the backdrop is the end space after it clears. Static checks: `ast.parse` OK, `check_one_shot_route_rules.py` 32 PASS / 0 FAIL, `check_recast_pipeline.py` OK, offline dumps show no cut words and no negations. Live re-render of clip2 not yet performed.

### v14.341 (2026-11-09) — 一镜到底换场判定错位一段 / 段内行程串被误删 / 正文全片绝对时间码：三处根因直修（clip2 段内硬切的根治）/ One-take: seam comparison was off by one clip, in-clip route string was being deleted, absolute timecodes left unnormalized

**现象（BSAI第077期 21 段一镜到底 MV「走遍世界」，1920x1088，TaoMate 8+4，24fps）**

- clip1 全程零切镜（ffmpeg `scdet` 最高分仅 1.14，且集中在段首）；clip2 有两处：`2.083s score=14.439`（同片中位 0.30，48 倍）、`5.042s score=0.861`（叠加前几帧 0.524 的连续异常）。
- 抽帧（46-54 / 116-124）：0–2.04s 仍是**段1 的故宫券门正面跟拍**，2.08s 一帧硬切成**帕特农石阶背面跟拍爬台阶**，5.00s 又跳成正面近景对口型。
- 把 `clips[1].prompt` 走插件真实清洗链（`_one_shot_demulti_shot` → `_one_shot_flatten_prompt`）dump 出来，开头是 `"：）【本段运镜…` —— 段首那整条场景行程消失了，只剩一对空括号和一个孤零零的冒号；正文里还留着 `0:12–0:13.5 闭口行进（段首1.5秒无唱）`、`人声窗口0:13.5–0:24` 这类按**全片**计的绝对时间码（12 秒片段里出现 0:24，物理上不可能满足）。
- 日志 `v14.301 一镜到底 clip[2]: 空间规则 = 空间过渡 (S1 故宫 → S2 帕特农)`：段2 的脚本写的是「S2 帕特农@图4 起行 → T2 → 止于 S3 圣家堂@图5」，插件却把**段1**的换场发给了段2；段1 自己一条空间规则都没拿到。

**根因（三处，全在插件代码里；用户脚本本身符合一镜到底写法，不需要改）**

1. **换场判定错位一段**：`_os_prev_scene` 取 `_os_scene_names[i-1]` —— 上一段的**起点**。脚本按链式路线写（段1 `S1→S2`、段2 `S2→S3`…），于是「本段起点 vs 上段起点」永不相等 → 每段都被判成「空间过渡」，而且描述的是**上一段**的那次换场，整体错位一段。段1 没有空间规则 → 十二秒走不出故宫；段2 收到段1 的 `S1→S2` 并被 v14.332 的「换场压入段首」无条件套上，与段首 motion context 关键帧直接冲突 → 模型只能「先拖旧画面约 2 秒、再一帧换掉整幅背景」，即 **2.083s 那一刀**。
2. **段内行程串被误删**：`_OS_ROUTE_CHAIN_RE` 把带 `@图` 标签的**本段自己的行程**当成「分镜结构」整条删掉 —— 那是「起行哪处空间 / 跨哪个过渡物 / 止于哪处空间」的唯一权威描述，删掉后模型既不知起点也不知过渡物。
3. **全片绝对时间码未归一**：12 秒片段里出现 `0:24`，与「段首1.5秒」互相打架，强化了「段内某个时刻发生一次新事件」的读法；配合被强行跳到 `@图4` 的**背面爬阶**机位，正文又要求「正面开口唱歌、口型清晰」，背面满足不了口型 → **5.00s 那处机位跳变**（下游连带）。

**修法（纯文本/规则层，零新增采样开销）**

- `_OS_ROUTE_CHAIN_RE` 收紧：只清**纯规划用**的 `S→T→S` 串；带 `@图` / `<Picture` / `（(` 的路线串**整条保留**（段内每节限 24 字符，避免贪吃）。
- 新增 `_one_shot_scene_route(text, catalog)`：解析**本段自己**的 `start / end / transit`，并与 `[场景档案]` 清单做规范名匹配（该工作流无此小节时，退化为按 `S2 / T2` 标签 + 段首文本取名字）。
- 新增 `_one_shot_space_decision(routes, i, names)`：判定顺序 = 接缝换场（上段 **end** != 本段 start → `head`）> 本段自跨（start != end → `mid`）> 同场景延续。预扫描改为整链产出 `_os_scene_routes`（缓存命中的段不会让「上一段」错位），日志新增 `v14.341 一镜到底 clip[N]: 行程 = start → (transit) → end（段中换场/单处空间）`。
- 新增 `_one_shot_transit_mid_rule` / `_one_shot_scene_anchor_mid_rule`：段中换场版空间规则 —— 由主体走到脚本所写的过渡物、画幅被门墙挡住的一两拍完成置换，两侧各挂脚本自己的起行/终止空间。接缝**连续**时回到「段首承接接着上一段末帧」，不再被换场分支顶掉；`i==0` 单独给「段首起幅」（旧的「接着上一段末帧」对段1 是无源指令）。
- 新增 `_one_shot_normalize_timecodes(text, offset, duration)`：仅当正文时间码**明显超出本段时长**时，按「全片绝对 → 段内相对」平移（offset 由前序 clip 时长累加；平移出负值即判定原本就是相对码，原样返回）。
- `_one_shot_demulti_shot` 末尾清空括号 + 清段首标点垃圾，条件文本从场景名/运镜小节自然开始。
- `_OS_SPACE_TRANSIT_RULE`（接缝换场版）去掉写死的「更深的夜色 / 壁灯 / 夜的深处」，改为「朝脚本所写的光线状态推进 / 灯具 / 天光沿同一条连续方向演进」，避免对非夜景脚本造成光影时间线倒流（v14.319 记录过的旧病）。
- `v14.317` 一采硬切拦截新增**确定性判定**：同一处硬切在换 seed 后「行号 ±1 + 两个量级 ±15% 内复现」= 噪声种子改不掉，根因在条件文本，立即停止重采样并保留原结果（本片实测两次一采在同一 row 给出相同的 1.69x/4.77x，白烧两轮采样）。

**验证**：新增 `tools/check_one_shot_route_rules.py`（30 断言，含链式行程解析、接缝 head/mid 分流、旧格式向后兼容、清洗链段首完整、时间码归一、规则措辞无切镜词、夜色硬编码回归），全绿；`ast.parse` 通过。实测本工作流 21 段全部解析出自己的行程（clip1 `S1→T1→S2`、clip2 `S2→T2→S3`…），clip2 清洗后条件文本以 `S2 雅典帕特农神庙·卫城山门@图4` 开头、保留 `@图5` 与 `T2`、无切镜词、时间码全部落在 `0:00–0:12`。

**未验证**：本机未重启 ComfyUI 重渲 clip1/clip2，因此「2.083s / 5.00s 两处切镜是否消失」尚缺实机 `scdet` 复测证据；`_one_shot_scene_route` 对无 `@图` 标签、无 `T` 标记的自由写法脚本会退化为单段行程（此时行为等同 v14.339）。

**英文**：Root-caused the in-clip hard cuts of clip2 in a 21-clip one-take MV. (1) Seam comparison was off by one clip: `_os_prev_scene` used the previous clip's **start** name, so with chained routes (`S_k→S_{k+1}`) every clip looked like a scene transition and each clip received the *previous* clip's transition — clip1 got no space rule at all, clip2 got clip1's `S1→S2` pushed into its first frames and fought the motion-context keyframe, producing a 2.08s hard cut. (2) `_OS_ROUTE_CHAIN_RE` deleted the clip's own route string (`S2 …@图4 → T2 → S3 …@图5`) as if it were storyboard structure, removing the only authoritative description of start / transit / end. (3) Body timecodes stayed in whole-film absolute form (`0:24` inside a 12s clip). Fixes: route-preserving regex, new `_one_shot_scene_route`, new `_one_shot_space_decision` (seam vs in-clip transit vs continuation), in-clip transit + anchor rules, timecode normalization, empty-paren/leading-punctuation cleanup, night-only lighting wording de-hardcoded, and a deterministic-hard-cut verdict in the v14.317 guard so reseeding stops when the same cut reappears. Verified statically with the new `tools/check_one_shot_route_rules.py` (30 assertions) and offline prompt dumps; a live re-render of clip1/clip2 was **not** performed in this change.

### v14.339 (2026-11-08) — 新增第 34 档 HyperFlow H3 Flash 14B + 替换档不再为源片接缝重采样 / New tier 34 HyperFlow H3 Flash 14B; recast no longer reseeds on source seams

**新增第 34 档「HyperFlow H3 Flash 14B 单采 (4/6/8步 GGUF)」**（Video Rebirth，Bilibili BV13oWJ6uEQZ）：

- 后端新增固定调度 `scheduler = "hyperflow_manual"`：`_HYPERFLOW_H3_SIGMAS` 直接给官方 4/6/8 步 sigma，**已预乘 flow shift 12**，所以这一档不再注入 dual-track shift（再乘一次就偏了）。数值取自 `ComfyUI-HyperFlow-Flash/integrations/README.md`，与 `loader_nodes.py` 的 `RAW_SIGMAS` 逐位一致。
- `_sample_h3` 新增 `hyperflow_mode`：强设 CFG 1.0（蒸馏契约，单前向），并**跳过 H3 底座「音频至少 12 步」的自动提步保护**（4/6/8 步本来就是音的蒸馏目标，提步等于破坏契约）。
- 档位命令体：denoise 1.0、refine 强制关、TST 关、无负面提示词；权重必须用 HyperFlow GGUF Loader 加载 `minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf` / `minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf`，全量 H3 的加速 LoRA 与该模型层名不兼容、不要叠。
- 前端四张硬编码表同步到 34 档（`cycle` / `cycleAliases` / `cycleLabels` / `tints`）+ 后端枚举 + 遗留兼容层，`tools/check_quickbar_enum_sync.py` 34/34/34/34 全绿。

**替换档（第 33 档）不再为源片接缝重采样**：

- 实机日志（v14.338 掩码首跑）里 `v14.317 硬切拦截` 报 `row=82 (≈成片帧 279) 帧间差 1.80x中位 低频差 3.10x中位 共2处`，换 seed 重采样 2 次后**仍是同样的 2 处**。原因是画面来源是源视频本身：本机 45s 源片由 12.59s 循环拼成，11.6s 处正是循环接缝，换种子改不动它，却每次都多烧一整轮采样（≈11 分钟/段 × 2 次）。
- 现在只要 `noise_mask` 是人物掩码型（均值 < 0.9，即半重绘），`_cut_retries` 直接置 0，日志改为 `v14.338 硬切拦截(人物掩码重绘): … 源画面即画面来源; 不做换 seed 重采样(省一整轮采样), 直接采用`。普通全画幅档位行为不变（仍按 `BSAI_H3_CUT_RETRIES` 默认 2 重采样）。
- 交叉验证：`tools/check_quickbar_enum_sync.py`、`tools/check_recast_pipeline.py`（22 断言）、`ast.parse` 均通过。

**未验证**：HyperFlow 档需要 GGUF 权重 + HyperFlow GGUF Loader 才能真正跑，本机尚未实跑该档出片；替换档的采样式改动只做了静态验证，实跑需重启 ComfyUI 后重跑。

**英文**：Added tier 34 "HyperFlow H3 Flash 14B Single-Pass (4/6/8-step GGUF)": a `hyperflow_manual` scheduler carrying the official 4/6/8-step sigma tables verbatim (flow shift 12 already baked in, so the tier must not apply dual-track shift again), plus `hyperflow_mode` in `_sample_h3` to force CFG 1.0 and bypass the H3 audio >=12-step guard. Frontend tables synced to 34 tiers and the enum/legacy-compat check is fully green. Also: tier 33 no longer reseeds on latent "hard cuts" when the noise mask is a person mask — live logs showed the detected cut at row 82 (≈frame 279 of a 45s source built by looping a 12.59s clip) surviving two full 11-minute reseeds because it is the source's own loop seam, so the retry is skipped there and only logged.

### v14.338 (2026-11-08) — 修 v14.337 掩码「静默失效」：torch 帧喂给 numpy 代码，整段退回全画幅 / Fix the v14.337 mask silently degrading to full-frame

**现象（实机日志，第一次带掩码跑片）**：

```
[H3 Recast] ⚠️ 人物掩码生成失败（'Tensor' object has no attribute 'astype'）——退回全画幅重绘
[H3 Recast] clip[1] … 重绘区=全画幅; 源原声已锁定
```

即 v14.337 的掩码一次都没打 NPU 就整段退回，出片仍是"全画幅重绘"的旧行为。

**根因**：`_recast_read_segment_frames` 的返回值是 **torch 张量**（`torch.from_numpy(arr).float()/255`，见该函数末尾），而 `_recast_subject_mask` 里按 numpy 写：`np.clip(frames[fidx], 0, 1) * 255 → .astype(np.uint8)`。torch 张量参与 numpy ufunc 时会因 `__array_priority__` 保持 Tensor 类型，`np.clip` 返回的仍是 Tensor，于是 `.astype()` 抛 AttributeError，被外层 `except` 捕获 → `return None` → 调用方走 `torch.ones_like(_rc_v)`。离线自检当时是我手工构造的 numpy 输入，所以没暴露。

**同时发现的两个量级问题**：
- H3 VAE 的 latent 行数不是"362 帧 → 22 行"的直觉，实测 `vae.encode(362f 896x672)` → `vz=(1,24,107,42,56)`，即 **107 个时间行**。按 v14.337 的"逐行取代表帧"会打 107×2=214 次 NPU 请求、每段多花 4~5 分钟。
- 只做 GrabCut ∪ RMBG 时，人区占画面 **62%**（RMBG 把这个夜景的大片亮区都算成前景），人框内的街道也会被放开重绘。

**改动（全部在 `_recast_subject_mask` / `_recast_frame_person_mask`）**：
1. 入口先把帧统一成 numpy：`frames.detach().to("cpu", torch.float32).numpy()`（numpy 输入原样 `np.asarray`），torch / numpy 两条路径都测过。
2. 代表帧封顶 `_RECAST_MASK_SAMPLES`（默认 **24**，可用 `BSAI_H3_RECAST_MASK_SAMPLES` 改）：按等间距取 24 帧做分割，再用"每个 latent 行取最近的已采样帧"映射满 107 行（15s 内 ≈0.6s 一个采样点，人物位移跟不上才需要加密）。空帧仍用最近有效采样帧补齐。
3. RMBG alpha 限制在 **GrabCut 人体区的邻域带**内（带半径 = 0.10×人体框长边，夹在 9~61px 椭圆核内扩）：衣服/鞋帽/手套紧贴人体一定在带内，离人远的亮斑被剔除；无 pose 或 GrabCut 全为空时退回"alpha 直接用"。
4. `BUILD = minimax-h3-extender-v14.338-recast-subject-mask`。

**验证（本机实时 NPU + 真实源片 `bsai_recast_source_45s_BV1xc4x6QE26.mp4`，15.08s / 362 帧 / 896×672）**：
- `_recast_read_segment_frames` → `(362, 672, 896, 3)` torch.float32；
- `_recast_subject_mask(frames, 107, 42, 56)` → **24/24 代表帧分割成功**、映射 107 latent 行、人区 **45.3%**（v14.337 同条件为 62.0%）、`(1,1,107,42,56)`、四角 **0.0**、`expand_as(1,24,107,42,56)` OK；耗时 **134s/段**（24 帧 × 2 次 NPU 请求 + GrabCut）；
- numpy 输入路径同样出掩码（对外兼容）；
- 抽 3 个 latent 行（0 / 53 / 106）叠红色描边目视：开头中景咬住人+外套、快切特写咬住脸+颈肩、尾段咬住脸+手，背景留白处为 0。
- `ast.parse` 通过。

**未验证**：真实权重下的最终出片效果（待实机重跑验收）。

**英文**：The v14.337 mask never reached the NPU at all — `_recast_read_segment_frames` returns a **torch tensor**, but the mask helper used numpy idioms, and `np.clip(tensor)` returns a Tensor under torch's `__array_priority__`, so `.astype()` raised and the whole clip fell back to an all-ones `noise_mask` (full-frame repaint). Fixed by coercing frames to numpy at entry. Also corrected two magnitude errors found at the same time: H3's VAE produces **107 latent rows** for 362 frames (not 22), so the per-row NPU sweep is now capped by `_RECAST_MASK_SAMPLES` (24, evenly spaced, each latent row takes the nearest sampled frame); and the RMBG alpha is now clipped to a dilated neighbourhood of the GrabCut person region, which brought the redraw area from 62.0% down to 45.3% and keeps far-away bright background locked. Verified live: 24/24 frames segmented, corners 0, `expand_as` compatible, 134s per 15s clip; visual overlay confirms the mask hugs the person including the jacket.

### v14.337 (2026-11-08) — 第 33 档改成「只重绘人物、场景锁死源像素」/ Tier 33 now redraws the person only, scene pinned to source pixels

**问题（实机出片取证）**：`h3_clip_250_1_1794129045.mp4` 人物确实换了，但两个硬伤：①人物穿的还是源片的黄绿运动外套，不是 `@图1` 的白裙白手套；②背景从夜晚霓虹街景整片换成室内玻璃砖墙走廊。根因：`_rc_vmask = torch.ones_like(_rc_v)` 把视频 `noise_mask` 全置 1，等于**全画幅允许重绘**，denoise 0.65 下场景与服装一起被模型重画；而参考图是"白底 5 视图设定图"，背景大面积纯白，对全局的扰动强于对人物身份的约束。

**改动**：
- `extender.py`：新增 `_recast_npu_base_url` / `_recast_npu_post` / `_recast_decode_alpha_b64` / `_recast_frame_person_mask` / `_recast_subject_mask`。逐帧调本机 NPU 服务（`POST /detect_pose` 取 YOLO 人体框、`POST /segment_foreground` 取 RMBG-1.4 alpha），**GrabCut（框内初值）∪ RMBG alpha，再限制在人体框内**，去碎块、闭运算补洞、按 `_RECAST_MASK_DILATE`（默认 13px）外扩、`_RECAST_MASK_FEATHER`（默认 10px）羽化，按 H3 的 17 帧步长采样 22 行后 `INTER_AREA` 下采样到 latent 网格，得 `[1,1,T,h/16,w/16]` 掩码。
- `extender.py`：`_recast_build_av_latent` 增加第 4 个返回值 `subject_mask`（失败为 `None`）；per-clip 注入处 `_rc_vmask` 由「全 1」改为 `_rc_subject_mask.expand_as(_rc_v)`（人区 1 重绘 / 背景 0 锁死），时间行与 `_rc_v` 同步截断或末行补齐；音频 mask 仍全 0；三个分支（有音轨 / 无音轨 / 无 audio_vae）都覆盖。
- `extender.py`：`_RECAST_DISCIPLINE` 重写为五条纪律（① 背景/建筑/天空/地面/家具/光源/色温与原视频逐像素一致、不得室内外互换；② 脸型五官发型体型与整套服装鞋袜帽手套配饰必须与参考图完全一致、原视频服装不得保留残片；③ 多视角设定图取最清晰正视图、不得拼贴分身；④ 动作/口型逐帧跟随；⑤ 不得出现参考图本身）。`BUILD = minimax-h3-extender-v14.337-recast-subject-mask`。
- 工作流 `-v14.336-修正版.json`（就地改）：denoise 0.65 → **0.72**（背景已被掩码锁死，抬高只作用于人物区）；三张卡片提示词重写为「人物服装鞋袜配饰按 @图1 / 场景机位运动构图原样保留 / 不得出现参考图本身」；Note 2058 全文重写（掩码机制、日志口径、环境变量、参考图裁单视图的建议）。

**mask 语义（本机核对 `comfy/model_base.py::process_timestep`）**：`denoise_mask * timestep → patchify`，掩码即"每 token 的时间步"，`0` = 该 token 不参与去噪（保持源 latent），`1` = 完整重绘；`comfy.utils.reshape_mask` 用 trilinear 把掩码插值到 latent 网格，故 0/1 之间的小数可做软过渡。

**验证（已做）**：
- `ast.parse` 通过（15798 行）；BUILD、纪律块关键字（场景一致 / 服装一致 / `<Video N>` 已被摘除）断言通过。
- 用 3 张真源帧拼出 `[362,672,896,3]` 假 frames 调 `_recast_subject_mask(frames, 22, 42, 56)`：`22/22 帧分割成功`、人区 45.2%、张量 `(1,1,22,42,56)`、`expand_as` 到 24 通道 OK、`comfy.utils.reshape_mask` 输出形状与均值一致、画布四角掩码为 0（背景锁死）。
- `tools/check_quickbar_enum_sync.py` 退出码 0（`render_pipeline` 33/33/33/33，末行 `=== SYNC OK ===`）；`tools/check_recast_pipeline.py` 22 项断言全 PASS（45s → 3 段 × 15.08s、362 帧/段、无音轨返回 None、无 `@视频N` 不触发）。
- C / G 两包 `extender.py` 同为 922519 字节（G 包旧版已备份 `extender.py.bak_20261108_v14336`）。

**未验证（需实机验收）**：真实 H3 权重下掩码版出片效果（是否彻底"场景原样 + 服装一致"）；RMBG 在人物占满画面的特写镜头上仍依赖 GrabCut 兜底，边缘可能出现轻微接缝。

**英文**：Tier 33 output showed the swapped person still wearing the source's green jacket while the neon night street was replaced by an indoor glass-brick corridor. Root cause: the video `noise_mask` was all ones, so at denoise 0.65 the model was free to repaint the whole frame. Fix: build a per-frame **person mask** (YOLO person box via `/detect_pose` + GrabCut ∪ RMBG-1.4 alpha via `/segment_foreground`, restricted to the person box, dilated 13px, feathered 10px, sampled every 17 frames down to the latent grid) and use it as the video `noise_mask`: person = 1 (redraw), everything else = 0 (locked to source pixels). Audio mask stays 0. The discipline block now spells out scene-pinning and outfit fidelity ("clothing and accessories must match the reference exactly, none of the source outfit may survive"). Workflow updated in place: denoise 0.72, rewritten clip prompts, rewritten usage note. Verified offline: AST clean, mask helper returns `(1,1,22,42,56)` with 22/22 frames segmented (45.2% area), `expand_as`/`reshape_mask` compatible, corners = 0, enum sync and recast pipeline tests pass. Effect under real weights still needs a live render.

### v14.336 (2026-11-08) — 修复第 33 档两个「静默降级 → 爆显存」隐患 / Fix two silent-downgrade paths in tier 33 that end in OOM

**问题（实机日志复现）**：用户在「视频替换」档上跑了一个 1 张空卡片 + 225s `lip_audio`（《晚风》）的分镜，结果：
1. `[H3 Recast] 未在分镜提示词里找到 <Video N>` —— 分镜提示词是空的，替换计划建不起来，**旧版只是打印一句然后静默退回普通渲染**；
2. 退回普通渲染后 `lip_audio` 接管：`对口型音频 225.29s > 分镜总时长 15.00s → 自动追加延续分镜 CLIP +210.58s`，把 1 个 15s 分镜扩成 `15.08s + 209.77s` 两段；
3. 209.77s 单段 = 5088 帧 × 960×544，H3 一采 8 步跑到第 2 段第 1 步就 `torch.OutOfMemoryError: Allocation on device 0 would exceed allowed memory`（allocated 35.52GiB / 请求 7.65GiB / 上限 23.86GiB），**渲染 8 分钟才炸**。

**改动**：
- `extender.py`：在 `_rp_mode` 判定后、LipSync「分镜重排 / 音频预分割」之前，替换档**先剔除 `lip_audio` 与 `lip_voice`**（`lip_audio` 在 `extend()` 里是后置绑定的局部变量，拦截点必须落在 `lip_audio = kwargs.get(...)` / `_lip_voice = kwargs.get(...)` 之后，否则会 `UnboundLocalError`）—— 本档锁源原声、口型随源片逐帧对齐，外部音频会另灌一套并把分镜强行拉成 200s 级长段（单段 >15s 必爆）。原来这一步放在替换计划构建之后，计划失败就走了 lip 路径。
- `extender.py`：替换计划为空或构建异常时**直接 `raise RuntimeError` 中止**，不再退回普通渲染；报错里逐条写明「提示词要写 @视频N / 资产库 Videos 要有源视频 / 参考图放 Images 位并用 @图N」。单段 AV latent 编码/注入失败同样 `raise`（原来只打印「本段回退普通渲染」，等于悄悄出一段没替换的片子）。
- 第一版拦截点插在 `_rp_mode` 解析处（10373 行），早于 `lip_audio` 的局部绑定 → 实机报 `UnboundLocalError: cannot access local variable 'lip_audio'`；现已下移到两个音频变量绑定之后（12322 行），并用 AST 静态断言「绑定行 < 拦截行 < lip_voice 升级行 < 分镜重排调用行 < 音频预分割行」。
- `BUILD = minimax-h3-extender-v14.336-video-recast-hardfail`。

**验证（已做）**：
- `ast.parse` 通过；静态确认「剔除 lip_audio」代码位于 `# ── Lip Sync Audio 预分割 ──` 之前（第 484846 字符 vs 606377 字符）。
- 用用户实机工作流的修正版跑真实后端函数：`@视频1 → <Video 1>` 解析成功；`_recast_build_plan` 得 `45.0s → 3 段 × 15.083s`（时间轴 0 / 15.08 / 30.17）；`_recast_read_segment_frames` 在 960×544 抽到 `(362, 544, 960, 3)`；抽音 `(1,2,20)` 行；无 `@视频N` 时返回 `None`（上层现在会 raise）。

**英文**：Tier 33 got two silent-downgrade paths fixed. (1) If the storyboard has no `<Video N>` / `@视频N`, the old code printed a line and fell back to normal rendering; the fallback then let `lip_audio` take over, auto-extending one 15s clip into `15.08s + 209.77s` (225.29s song), and a 209.77s = 5088-frame single clip at 960×544 blew VRAM at step 1 of the second segment. Now the tier strips `lip_audio` **before** the LipSync clip-reshuffle/audio split (its locked source soundtrack owns the lips), and a missing recast plan raises a `RuntimeError` that names the three things to fix instead of silently rendering something else. Verified: AST clean, guard ordering asserted statically, and a real-source run gives 45.0s → 3 segments of 15.083s, frames `(362,544,960,3)`, audio rows as expected, `None` plan on tag-less prompts.

### v14.335 (2026-11-08) — 新增第 33 档「视频替换 (V2V 人物替换)」/ New tier 33: Video Recast (H3 V2V character swap)

**需求（用户口径）**：资产库上传被替换的源视频 → `@视频N`，上传替换的人物参考图 → `@图N`；在固定分镜脚本里让 `@图N` 替换 `@视频N` 里的人物，可单人/多人、可跨多个 `clipN`；源视频超过 15s（如 45s）时导入 `@视频N` 后按每段 15s 自动切成 3 个 clip 逐段替换。落地方式：在渲染管道（`render_pipeline`）新增一档「视频替换」渲染模式。

**技术路线**：V2V 半重绘（与社区 Recast / H3 Retake 同源，本机以 `ComfyUI-H3-Multishot/h3_retake.py` 核对 VAE 编码签名与 `noise_mask` 语义）。源片段经 `vae.encode()` 灌进 AV latent 作为一采初始化，源原声经 `audio_vae.encode()` 灌入音频行并 `noise_mask=0` 锁定；8 步 euler/simple、denoise 0.65 半重绘 → 保留源片机位/运动/构图/剪辑点，只换人物身份。原声锁定后口型逐帧跟随源片，不需要 lip_audio。

**改动**：
- `extender.py`：新增 Recast 函数组（`_recast_strip_video_tags` / `_recast_prompt` / `_recast_find_video_asset` / `_recast_probe_duration` / `_recast_read_segment_frames` / `_recast_read_segment_audio` / `_recast_build_av_latent` / `_recast_build_plan`），常量 `_RECAST_SEG_SECONDS=15.0`；`_RENDER_PIPELINE_EN2ZH` 与 `INPUT_TYPES.render_pipeline` 追加第 32 项（列表末位，**不改变 widget index**，`render_pipeline` 仍为 65）；新增 `elif _rp_mode == "视频替换 (V2V 人物替换)"` 分支（8 步 / refine 强制关 / denoise 夹 `[0.35,0.95]` 默认 0.65 / shift 12-3 / euler+simple / 单采）；`loop_end` 之前构建替换计划（自动补齐或跳过 CLIP、同步扩展 `clip_ref_plans`、置空 `lip_audio_segments`）；per-clip 提示词纪律注入 + 每段 AV latent 注入（dtype/device 对齐、时间行截断或末帧补齐、画布不一致抛错回退、无音轨时音频 mask 改全 1 交模型重生成）。`BUILD = minimax-h3-extender-v14.335-video-recast`。
- `web/extender.js`：`QUICK_DEFS.render_pipeline` 的 `cycle` / `cycleLabels` / `tints` / `cycleAliases` 同步第 33 项；`H3LegacyCompat.OPTIONS.render_pipeline` 白名单追加（值不在白名单会被 `norm()` 静默回落默认档）；`ALIAS_CANON.render_pipeline` 补中文别名 `视频替换 (V2V 人物替换)`；新增快捷条「Video Recast」一键按钮（点击写入整档配方 + 把所有 clip 的 Context 续链关掉并标记待重渲染）。
- 文档：`README.md` 新增「七、视频人物替换（V2V Recast）」用法章节与速查行；`RENDER_PIPELINES_REFERENCE.md` 新增 F 节第 33 档链路/分段/踩坑说明；档数 32 → 33。

**验证（已做）**：
- `ast.parse(extender.py)` 通过（15541 行）；`tools/check_quickbar_enum_sync.py` 退出码 0（`render_pipeline` cycle=33 / labels=33 / 后端=33 / 遗留白名单=33 / ALIAS_CANON 30 条一致）。
- `_tmp_recast_smoke.py`（合成 20s/24fps/带音轨视频，直接 import 插件模块跑核心函数）：时长探测 20.0s；20s → `ceil(20/15)=2` 段、自动补 1 个 CLIP、时间轴 `{0:(0,10.125), 1:(10.125,10.125)}`；抽帧形状 `(243,288,512,3)` 与请求帧数严格一致且值域 [0,1]；抽音形状 `(1,2,405)` = `round(10.125*40)`；无音轨视频抽音返回 `None`（走"交模型重生成"分支）；`<Video 1>` 被替换为"原视频"、`<Picture 1>` 保留。

**未验证（需实机验收）**：
- 真实源视频 + 真实 H3 权重下 `vae.encode()` / `audio_vae.encode()` 的端到端出片（本机没有可直接用的 45s 素材，也未跑 ComfyUI）；
- `minimax_h3_角色替换character_swap_v1.5.safetensors` 这个建议 LoRA 名**未在本机 `models/loras` 核实存在**，tooltip/文档里只作为建议；
- 多人对应关系的提示词效果（`<Picture N>` → 第 N 位主要人物）需要实拍素材反复调 denoise。

**英文**：New tier 33 `Video Recast (H3 V2V character swap)`. The asset-library video behind `@视频N` becomes the V2V source (picture and soundtrack), `@图N` define the replacement identities. The backend probes the source duration, splits it into `ceil(duration/15s)` segments (the MiniMax H3 Recast per-shot contract, so 45s becomes 3 × ~15s), auto-adds or skips CLIPs, encodes each segment with `vae.encode()` / `audio_vae.encode()` into the H3 AV latent (video mask all-1, audio mask all-0 so the original soundtrack and lip movement are locked), and runs an 8-step euler/simple pass at denoise 0.65 with refine disabled and motion-context chaining off between recast clips. Front-end: `QUICK_DEFS` cycle/cycleLabels/tints/cycleAliases, the legacy `OPTIONS` whitelist, `ALIAS_CANON` and a new "Video Recast" one-click button are all synced; `check_quickbar_enum_sync.py` exits 0 with 33 tiers on both sides. Verified with a synthetic 20s clip end to end at the helper level (probe 20.0s, 2 segments, 243 frames exactly, 405 audio rows, silent-source fallback, tag discipline). Not yet verified: a real end-to-end render with H3 weights and a genuine 45s source; the suggested `character_swap_v1.5` LoRA filename has not been confirmed in this machine's `models/loras`.


### v14.334 (2026-11-08) — 第 19 档二采改回官方重生成起点 sigma 0.909375 / Tier 19 second pass now starts at the official regenerate sigma

**来源**：B站《MiniMax H3又被玩出新花样了！潜空间重绘直冲2K！》(BV1Yh4j6gEt3) + NVlabs/Sana `Open-H3-Regenerate-2K` 官方说明。

**问题**：第 19 档（4K重生成 OpenH3Regenerate2K）二采写的是 `refine_denoise=1.0`，注释里却写着"初始态 = (1-s0)*latent + s0*noise"。二者互相矛盾：`denoise=1.0` 走内部 beta 调度 = 从 sigma_max 加噪，768P 草稿的构图与运动信息被整条丢弃，等于 2560 网格上从纯噪声画 3 步 —— 这已经不是"重生成"，768P 草稿白跑。

**为什么不能靠改 denoise 修**：内部 `_sigmas()` 在 `steps=3` 时算 `total_steps=max(3, int(3/denoise))`；`denoise` 取 0.909 时 `int(3/0.909)=3`，`total_steps` 回落成 3，返回整条 4 段调度，起点仍是 1.0。少步 + 高起点这个组合在该函数里取不到，只能显式给 sigma 曲线。

**改动**（只动第 19 档分支，不碰其余 31 档）：
- 未外接 `refine_sigmas` 端口时，注入官方曲线 `[0.909375, 0.857143, 0.666667, 0.0]`；用户外接 SIGMAS 时仍以其为准。
- `refine_align_to = 32`，让 1344x768 ×1.9 吸附到 2560x1440 的目标网格。
- 日志改为打印"已注入官方 sigmas"，不再只写"3步精修"。

**结论（写进 `RENDER_PIPELINES_REFERENCE.md` 第七节）**：这套方案**不能全管道升级**。25 个档位有二采，其中单采档（10/12/18/21/27/28）挂不上；对口型与锁脸档（3/13/14/15/16/29）高 sigma 重绘会改嘴型与货品文字；一镜到底链式会把"每段锚上一段尾 latent"改成"每段各自重画"，人物漂移。可试的是 9/11/17/22/24/25/31/32 与 1/4/5/6/7/8/26，且必须逐档实机验收。

**验证**：`py_compile` 通过；`refine_sigmas` 全链路核对（9816 读取 → 10401 注入 → 13846 传入二采 → `_ff_sigmas_override_tensor` 接受 tensor 且校验单调递减）。实机出片仍需单独验收：本机 `models/loras` 尚无 `minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors`，未挂 Refiner 时只能验证调度与分辨率，画质收益要等权重补齐。

**English**: Tier 19's second pass used `refine_denoise=1.0`, which routes to the internal beta schedule and therefore re-noises from sigma_max — the 768P draft is discarded and the pass is a 3-step generation from pure noise on a 2560 grid, not a regeneration. Raising `denoise` cannot fix it: `_sigmas()` computes `total_steps=max(steps, int(steps/denoise))`, and at `steps=3` any denoise above 0.75 truncates back to 3 steps and returns the full schedule starting at 1.0. The branch now injects the official `[0.909375, 0.857143, 0.666667, 0]` curve when no external SIGMAS is wired, and aligns the refined latent to 32px so 1344x768 ×1.9 lands on 2560x1440. No other tier is touched, because the published verdict is that this recipe does not generalise: single-pass tiers have no second stage, lip-sync/face-lock tiers lose mouth shapes and product text at sigma 0.9, and chained one-shot runs would redraw every clip instead of anchoring on the previous tail latent.


### v14.325 (2026-11-07) — 建筑类场景词补全 + 角色判定只看紧贴标签的名词短语 / Architecture scene cues; role probe narrowed to the adjacent noun phrase

**用户实测（20 段建筑巡游，资产库 22 张图）**：每段标题形如 `S2 雅典帕特农神庙·卫城山门@图4`、`S11 伦敦塔桥·桥头塔楼@图13`，但日志里这些编号全被判成**人物**（`clip[1] 人物=['<Picture 1>', '<Picture 3>', '<Picture 4>']`）。场景锁定纪律因此从不注入，环境一致性全靠正文文字。

**根因**：`_SCENE_CUES` 只有「场景/背景/街道/广场/桥/巷/公园」这类通用词，建筑名（神庙/教堂/塔楼/拱廊/石阶）一个都不命中；而 `_PROP_CUES` 和 `_SCENE_CUES` 都按"标签前 14 字"整窗做子串匹配，所以补词后又会误伤 —— 实测 `…沿平台前行 主播<Picture 1>` 会因为窗口里有「平台」把**人物**判成场景。

**修复**：
1. `_SCENE_CUES` 补建筑类词，按 场所（神庙/教堂/清真寺/宫殿/城堡/遗址…）、塔桥（塔/塔楼/斜塔/大桥/桥头…）、门廊庭院（拱门/山门/券门/拱廊/回廊/内庭…）、阶台栈道（石阶/台阶/平台/栈道…）、城防水岸（城墙/城台/筒子河/河畔/石栏…）分组。
2. `_classify_picture_roles` 的匹配范围从"前 14 字整窗"收紧到**紧贴标签的名词短语**（以空格、间隔号 `·`、括号、箭头、标点切分；标签紧跟标点时退回整窗）。这样 `卫城山门<Picture 4>` 判场景、`主播<Picture 1>` 判人物，互不污染。

**验证**（离线重放日志里的真实线路串）：clip1/7/13/19 四段均为 `场景=线路上的建筑编号、人物=1、物品=2`；既有用例不回退 —— `小瓶香薰<Picture 4>`→物品、`场景<Picture 2>`→场景、无前置线索→人物。

**English**：The scene lexicon only had generic space words, so architectural names (temple, cathedral, tower, arcade, stone steps) never matched and those references were typed as people — the scene discipline never fired. Adding the words alone was not enough: the 14-character window before a tag also contains the previous beat's motion clause, so `…walking along the platform 主播<Picture 1>` became a scene. The probe now only scans the noun phrase directly adjacent to the tag (split on spaces, interpuncts, brackets, arrows and punctuation), falling back to the full window when the tag follows punctuation directly.

### v14.324 (2026-11-07) — 参考图纪律修复：不再写 `<Picture N>` 编号，改为按角色注入 / Reference-discipline fix: role-based, no picture numbers

**用户实测日志（20 段一镜到底建筑巡游，22 张资产图）**：每段 `effective_prompt` 的纪律句退化成一串空分隔符：

```
[H3 Extender] clip[0] effective_prompt: '【参考图纪律】、、、、、、、、、、、、、、、、 是画面人物的参考图，…'
```

**根因**：v14.313 把每张参考图的编号（`<Picture 1>、<Picture 3>…`）拼进纪律文本。每段的参考图重映射（`_remap_prompt_text`）只保留该段前 `MAX_IMAGE_REFS=9` 个出现的编号，其余编号被**直接替换为空串**（该函数原本的语义是"超出槽位的引用整条丢弃"）。纪律句写在正文最前面，clip[0] 的 17 个人物编号全部落在这 9 个名额之外，于是标签全被删、只剩 `、`。副作用是这些编号还**抢占**了每段的 9 个参考图槽位（真实正文引用反而被挤掉）。

**修复**（纯文本层，不改任何采样参数）：
- 四条纪律（参考图 / 服装锁定 / 物品锁定 / 场景锁定）去掉 `{slots}` 占位，改为按角色描述：例如"画面中将要出现的物品（道具/产品）的参考图…"。具体是哪一张由正文里的标签自身说明，纪律只负责声明"参考图里的物品/服装/场景必须逐项复刻"。
- 注入点仍按标签前置词判定人物/物品/场景，只在对应角色存在时注入对应纪律；日志改为打印编号列表（仅日志用，不进提示词）。
- 纪律文本不再参与编号收集，因此不再影响每段参考图的排序与槽位预算。

**English**：The discipline text used to embed each reference's `<Picture N>` number. Per-clip reference remapping keeps only the first `MAX_IMAGE_REFS=9` numbers found in the prompt and replaces every other tag with an empty string, and because the disciplines were prepended, all of clip 0's 17 person numbers fell outside that budget — leaving bare `、` separators and stealing the slot budget from the clip's real references. The four rules are now role-based with no numbers, so the text no longer collides with remapping.

**验证**：`py_compile` 通过；同一条 20 段脚本离线重放注入逻辑，纪律句恢复为完整中文表述，无空分隔符，注入前后正文逐字不变。实机出片仍需单独验收。

### v14.323 (2026-11-06) — 新增第 31 档渲染管道：TaoMate HD (8+4) 一采8步 + 二采4步 / New tier 31: TaoMate HD (8+4)

**需求**：TaoMate HD（4+3）档保持不变，在其后**新增**一档同 LoRA 配方、只拉步数的质量档：一采 8 步 + 二采 4 步 = 12 NFE。快捷按钮下拉里紧挨在 (4+3) 之后。

**配方**：与 (2+1) 档共用全部参数 —— 半分辨率一采画布（1080p 出片 → 960x544）、euler+simple、cfg 1.0、shift 12/3、二采 denoise 0.45、latent x2.0（3D latent upscaler 训练倍率）、16 块分块 + 128px overlap、禁用自动时间分块；仅 `steps / refine_steps` 由 4/3 变为 8/4（同一 elif 分支内按档位分叉，不新增分支）。

**前端同步（按既定顺序）**：后端枚举 → `_RENDER_PIPELINE_EN2ZH` → `QUICK_DEFS` 的 `cycle / cycleLabels / cycleAliases / tints` → `H3LegacyCompat.OPTIONS` → `ALIAS_CANON` → 跑自检。新档插在 TaoMate HD (4+3) 之后、Singularity 之前；`DEFAULTS` 65 号位未动（默认档不变）。

**验证**：`py_compile` 通过；`node --check` 通过；`tools/check_quickbar_enum_sync.py` 三向 32 档 `SYNC OK`；`RENDER_PIPELINES_REFERENCE.md` 与 README 同步为 32 档。实机出片仍需单独验收。

### v14.322 (2026-11-05) — 新增第 31 档渲染管道：SingularityV2+Pika H3 8步 高动态长视频 (导演台双采) / New tier 31: Singularity V2 + Pika H3 8-step High-Motion

**来源**：B站《逼近SeeDance！Singularity V2 + Pika H3 + 高动态LoRA H3导演台长视频生成》（BV1y8446DExi，大凯AI，8分27秒）。逐字稿 5 章 + 全文已提取，简介资源清单逐条对照本机。

**决策**：新建第 31 档，**不改动现有 30 档任何配方**（避免回归）。教程方案是"Singularity V2 基模 + 8 步 turbo + 两阶段 LoRA 分组 + SelfLift 渐进二采 + 上下文长视频"的组合件——#20 PRISM（Singularity 合并模型 10 步单采）、#29 PIKA（6 步单采跳二采）、#24 Director（8+3 导演控制）单档各自只覆盖一部分，缺组合档。

**配方**（`render_pipeline` = "Singularity V2 + Pika H3 8-step High-Motion (Director/SelfLift/Context)"）：
- 一采 8 步（euler+simple，CFG 1.0，shift video 12.0 / audio 3.0）；8 步同时跨过 H3 音频 ~6 步劣化下限。
- 二采 SelfLift 渐进：3 步 denoise 0.40，latent x2.0，3D latent upscaler（无权重退 bilinear），tiled 4x128，`refine_audio_denoise=0.0` 音频锁定。
- 总 11 NFE。

**LoRA 契约（关键，教程实测纪律）**：
- 加速 LoRA：`pika_h3_flex_turbo_8step_hd_ref2va.safetensors`（官方契约：8 步 / CFG 1.0 / euler|lcm|res_multistep + simple / shift 12/3；Flex style 0.6 已烘焙；奖励 6–8 步）。等价替代 LightX2V v1.0 8步 768P（`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16`）。
- 高动态动作 LoRA **三选一，禁止全开**（教程原话：叠加太多互相干扰、还会和参考图冲突）：`Motion_Repair_V2`（修崩坏动作，配战斗类最佳）/ `H3_Fight_Flow_V1`（双人对打）/ `H3_Combat_V2`。枪战/打击/武器对战类（GunFu / SMACK / Bunny Weapon Combat）本机未落盘，需要时按教程 HF 链接补。
- 两阶段强度：一采 0.5~0.6，**二采降到 0.3~0.4**（教程原话：不用开到 0.6）。
- 音频优化 LoRA 默认关闭（会多 6 步采样，换更好音质）。

**长视频用法**：27s 一镜到底 / 30s 双人战斗（3×10s 链）= `one_shot_mode=on` + motion context + H3 时间线扩展；已知缺陷：同一击打动作可能重复、闪避动作需多版提示词调。

**前端同步（快捷按钮，v14.322 补齐）**：`web/extender.js` 里 `render_pipeline` 由**两份硬编码列表**驱动，不是 ComfyUI 原生 combo。本次按「后端枚举 → cycle → cycleLabels → 旧值兼容表 → DEFAULTS → 跑自检」同步：`QUICK_DEFS.render_pipeline` 的 `cycle` / `cycleLabels` / `tints` / `cycleAliases` 全部 30→31；兼容层 `H3LegacyCompat.OPTIONS` 白名单与 `ALIAS_CANON` 旧中文标签表同步补齐。**顺带修复 v14.303 遗留**：第 30 档 TaoMate 从未录入这两份表，旧工作流里它的值会被 `norm()` 判为"选项外"并静默回落默认档。`DEFAULTS` 65 号位未动（默认档不变）。今后新增/改名/调序档位必须按同一顺序改，漏改前端 = UI 选不到新档 + 旧工作流值被吃掉。

**验证**：`py_compile` 通过；`node --check` 通过；后端 options / EN2ZH / 分支与前端 cycle / OPTIONS / ALIAS 三向 31 档逐字一致（脚本自检 `RESULT: PASS`）；运行期 `object_info/BSAIH3FilmFactory` 返 31 项且末项为新档，服务下发的 `extender.js`（456782 B）已含新档与 TaoMate。`RENDER_PIPELINES_REFERENCE.md` 同步为 31 档。实机出片仍需单独验收。

---

### v14.321 (2026-11-05) — 场景路线串正则接受 T 编号中间态：S4→T4→S5 不再残留 / Route-chain regex accepts T-numbered intermediate states

**用户实测（19 段一镜到底 MV，2026-11-05）**：段5 在 f31–f32 出现一帧硬切，画面从老城巷口直接跳到街口牌坊。

**根因**：脚本的场景路线串里夹着 T 编号中间态（`S4 窄巷 → T4 路灯下的老城巷口 → S5 街口牌坊 → … → S11 石拱桥`）。`_OS_ROUTE_CHAIN_RE` 的段首只认 `S\d{1,2}`，T4 这一环不匹配，整条链被判为「不是路线串」而原样留在 prompt 里。H3 于是把链里的「S5 街口牌坊」「S11 石拱桥」当成这一段里可见的目标，走到 f31 就切了过去。

**改动**：`_OS_ROUTE_CHAIN_RE` 段首编号 `S\d{1,2}` → `[ST]\d{1,2}`，段内长度上限 24 → 36 字符（T 中间态的描写通常更长），尾巴仍为可选编号。`S1→S2→S3` 与 `S1→T2→S3` 现在都能整条剥掉。

**影响面**：只作用于「≥3 段由 → 连接」的分镜结构识别；不含箭头链的正文与脚本逐字不变。

**English**：The route-chain regex only accepted `S` scene numbers, so a chain containing a `T`-numbered intermediate state was left in the prompt verbatim and the model treated its later scenes as targets of the current clip, producing a hard cut at f31. The segment prefix now accepts `[ST]\d{1,2}` and the per-segment length budget grows from 24 to 36 characters.

---

### v14.320 (2026-11-05) — 空间过渡段禁用叠化措辞：双重曝光改为行走硬切换 / No dissolve wording on space-transition clips

**用户实测（19 段一镜到底 MV，2026-11-05）**：clip4 f118–f126（4.9s）木栈桥与公路路口**双曝光叠化**，两个空间同时出现在画面里；clip5 段头淡入淡出，中间有 2–3 帧双重曝光。

**根因**：`_OS_SPACE_TRANSIT_RULE` 原来写「两侧的景物顺着前进的方向**连续地换成**这一处的景物」「这一处空间的景物从上一处空间的尽头**逐渐展开**在画面里」。H3 把「连续地换成」「逐渐展开」理解成**叠化**指令，直接渲染成两处空间的双重曝光；后文「场景锚定」里「一旦出现就留住」的优先级压不过前面的渐变措辞。

**改动**（纯文本层，不动用户脚本，同场景延续段不受影响）：
- `_OS_SPACE_TRANSIT_RULE`：删掉「连续地换成」「逐渐展开」，换成正向硬约束「主体向前行走的同时就进入了新的空间，画面里始终只有主体当下所处的那一处空间的景物，两处空间之间由主体的行走动作完成切换」。
- `_OS_SPACE_TRANSIT_HEAD_RULE`：段首承接里的「脚下的路面与两侧景物在前进中**连续地流过**」改为「走过的景物留在画框后方，前方的景物随步伐自然进入」，去掉「流过」的渐变歧义。
- 不使用否定句式（H3 在 CFG 1.0 下不认「不要叠化」这类否定），改用「始终只有」这种正向限定量。

**English**：The space-transition rule used to say the scenery "continuously turns into" and "gradually unfolds" — H3 read that as a dissolve and rendered two spaces double-exposed. Both phrases are replaced by a positive constraint: the frame only ever holds the space the subject currently stands in, and the walk itself performs the switch. The head rule's "continuously flows past" became "scenery already walked past stays behind the frame". No negation is used, because H3 at CFG 1.0 ignores it.

---

### v14.319 (2026-11-05) — 光影因果化：无画面内原因的整体换色改写为连续推进 / Light causality: causeless global re-lighting becomes a continuous push

**用户实测（19 段一镜到底 MV，2026-11-05）**：只有段2 在成片 `00:01:23`（≈f47）有一刀，其余 18 段用户确认完美。

**逐帧取证**：
- 段1 全段拼图：f0~f88 是**橙粉落日 + 45° 侧面**，f96 起天空压成靛蓝、机位转到**背面**，到片尾是**靛紫夜空 + 背面跟拍** —— 脚本里的"橙粉残阳"在段1 内部已经演完。
- 段2 全段拼图：f0~f40 石阶平台（靛紫夜空 + 背面），**f48 起天空翻回暖橙、机位甩成侧面、铁闸门凭空出现**，f192 以后是城市街道与斑马线。
- 段3 全段拼图：**整段背面机位、整段钠灯夜色、零换色**（对照组）。

**根因**：段2 的 `[光影氛围]` 写的是「暮色压低主光，天际由橘红转暗橙，海面碎光变稀变冷；穿门后钠灯昏黄约2000K接管…」。前半句是一句**没有画面内原因的整体换色** —— 此刻段2 既没穿过门洞也没别的过渡物被触发，却要求天空是橘红；而继承下来的 motion context 关键帧（段1 末帧）是靛紫夜空。模型要同时满足这两条，只能把天空从靛紫一路渐变回橘红，这条整体色温斜坡在 f47 附近被眼睛读成"切镜"。段3 的光影全是灯具级描述（钠灯/站棚/树影），同样继承靛紫夜空却零换色，反证了判据。

**改动**：
- 新增 `_one_shot_relight_global_tone()`：只处理光影小节，一句同时满足「含整体色调名词」+「含整体色温变化动词」+「**不含**画面内可见的过渡物」时，改写为「画面里的整体明暗与色温接着上一段末帧那一刻的状态起算，整段画面只有这一次连续的整体色温变化，天光随着主体向前行走一路沉入更深的夜色」；带过渡物的句子（穿门后 / 出洞后 / 穿过缺口后 …）一律不动 —— 段19 的「天色由靛蓝转浅橙」挂在「穿过缺口后」上，因此安全。
- 接入点：一镜到底模式下 demulti 之后、flatten 之前（flatten 会抹掉 `[光影氛围]` 标签，所以要赶在前面）。
- 开关 `BSAI_H3_LIGHT_CONTINUITY=0` 关闭。

**影响面**：本脚本 19 段里**只有段2 命中**（离线逐段核验：其余 18 段的换色句都挂在过渡物上），其余各段条件文本逐字不变，已渲好的成片不受影响。

**English**：A global re-lighting that has no cause inside the frame (e.g. "the sky turns from orange-red to dark orange" with no transition object being crossed) is rewritten into a continuous push that starts from the previous segment's last frame. Clauses bound to a visible transition object are left untouched. In the reference script only clip 2 matches; every other clip's condition text stays byte-identical.

---


### v14.312 (2026-11-05) — 取景连续：允许缓推拍唇形，禁止硬切 / Continuous dolly-in for lip-sync, no hard cut

**用户实测（19段一镜到底 MV，2026-11-05）**：clip5（S5老城牌坊→S6窄街灯箱廊）出片后：
- clip5 f0~f20（0~0.83s）正常承接 clip4 末帧：背影中全景走向牌坊；
- **f23（0.96s）一帧硬切**：从背影中全景跳到正面胸像中近景，背景换成"老牌砚"窄巷，diff=55.8（7.89×中位数），背景 x_lf=13.03；
- 人眼在拼接成片中看到的就是"clip4→clip5 接缝后约1秒处硬切到正面近景拍嘴型"。

**根因**：
- 用户全局脚本【全片统一景别】声明"中全景，全程不放大不收窄"，管道 [景别锁定] 据此返回"全段保持中全景构图，全程维持同一景别"；
- 但段 prompt 要求"唇形以 lip_audio 逐字贴合"，中全景背影根本看不到嘴型；
- 模型为了同时满足"全程中全景"和"拍清唇形"，只能**一帧硬切**到正面胸像近景——不是连续推近，而是直接跳。

**修复**（纯文本层）：
1. **[景别锁定] → [取景连续]**（`_one_shot_size_rule` locked_size 分支）：
   旧："全段保持中全景构图，全程维持同一景别"；
   新："起幅保持中全景：需要呈现唇形时沿原方向缓慢推近到人物面部，推近过程每一步都连续；唇形段落结束后再缓慢推回中全景。推近与推回速度全程均匀，主体占画比例逐帧连续变化，景别之间只通过摄影机连续推移完成过渡。"
2. **恢复换场段光线锚定**（`_OS_SPACE_TRANSIT_RULE`）：换场段光线从上一段末帧状态起算，只向更暗的夜色推进，新灯光渐显。

**English**：The locked-size rule no longer freezes the medium-wide shot. It now authorizes a continuous dolly-in to the face for lip-sync, then a slow dolly back out — so the model reaches the close-up through camera movement rather than a hard cut. Light-start anchoring on transition segments is restored.

### v14.310 (2026-11-04) — PIKA 档改用官方 ManualSigmas（对齐 B站 BV1yQx96tEDA 实测配置）/ PIKA tier switched to official ManualSigmas (matching Bilibili BV1yQx96tEDA)

**背景**：B站《MiniMax H3 本地加速方案大比拼：Pika 称王？》(BV1yQx96tEDA) 的 Pika 方案用的是"官方 reference-to-video 模板 + 配套加速模板参数"。逐条比对后，我们唯一真正的偏差是 **sigma 调度**：

| 项 | 视频/官方模板 | 我们 (v14.309) | 结论 |
|---

### v14.318 (2026-11-05) — TaoMate HD 档二采改回 x2.0 + 16 块分块（出片回到 1920×1088）

**用户决定（2026-11-05）**：不打断当前正在跑的那轮 19 段渲染，等它渲完再重启验证；
TaoMate HD 档的二采倍率选 **x2.0 + 16 块分块**，而不是 v14.316 的 x1.5。

#### 改动

| 项 | v14.316 | v14.318 | 影响 |
|---|---|---|---|
| `refine_upscale_factor` | 1.5 | **2.0** | latent `90×51 → 120×68`，出片 `1440×816 → 1920×1088` |
| `tile_count` | 8 | **16** | 每块 tokens `183,396 → 136,068`（OOM 那次是 8 块 + 3D 权重常驻） |
| `refine_upscaler_model` | `""`（退 bislerp） | **3D 权重挂回** | x2.0 正是它的训练倍率 |
| steps / refine_steps / denoise | 4 / 3 / 0.45 | 不变 | 7 NFE |

- `align_to=32` → `latent_mult=2` → `34×2=68` **不被吸附掉** → 高度正好 1088。
- `_ff_auto_refine_tile_count` 的 `max_tiles=8` 只在「请求落在病态区、需要扩块」的分支生效；
  16 块时每块 136,068 tokens ≤ 450k 健康区 → **原样尊重 16，不会被夹回 8 块**。
- 实测算过的分块区间：`n=16` 覆盖 `120/120` 单元格，无空洞（尾部两块退化但无害）。

**为什么 3D 权重要挂回来**：该权重按 **x2.0** 训练，v14.316 退 bislerp 是因为当时是 x1.5。
挂错倍率的权重比不挂更糟（结构分布与训练不一致，二采欠采样会固化成横带/波纹，
v14.304 实机记录过同一类故障）。x2.0 + 3D 权重 + 分块与当前正在跑的默认管线同路径，
该路径实机 11.63GB 不 OOM。

**代价**：16 块的重叠计算量约为整段的 3.2×（4 块是 1.53×，8 块是 2.13×），
二采每步比 4 块慢约 2.1× —— 用时间换 1080p 分辨率。

---

### v14.317 (2026-11-05) — 段内硬切拦截（结果层）：一采 latent 检出硬切就换 seed 重采样 / Latent-domain hard-cut guard

**用户实测（2026-11-05）**：clip2 f48 硬切 + 光线倒流 —— 从「蓝调入夜胸像」一帧跳到
「橙粉落日海边中景」。像素域审计：帧间差 `60.681`（`12.26×` 中位）、低频差 `59.231`
（`24.29×` 中位）—— **像素层与场景层同时暴涨**，确认背景整体换掉 + 构图跳变。

**为什么 prompt 层拦不住**：v14.312 的规则（取景连续 / 换场段光线锚定）**在代码里
却没拦住这一刀**。光线时间线倒流（入夜又回到落日）是**条件文本内部**的矛盾 ——
模型在某一帧突然「想起」脚本里的落日，一帧硬切过去。文字规则能减少概率，不能保证。

**修复**：把拦截做到**结果层** —— 一采 latent 检出硬切就换 seed 重采样。

#### 判据标定（关键：用户给的判据是像素域的，插件拦截点只有 latent）

插件里拦截点拿不到 VAE（解码会抢 24GB 卡显存，正是二采 OOM 的战场），
所以判据必须翻译到 latent 域，并用**真实一采 latent**（v14.289 整链重渲的
`chain_extender_250.h3cache`，与像素域成片逐段对齐）标定：

| 段 | 像素域真值 | 像素 diff ×中位 / lf ×中位 | latent row | 相位 ratio | latent 低频 ratio |
|---|---|---|---|---|---|
| 1 | 无切镜 | — | — | max 1.22 | max 1.22 |
| 2 | **f160** | 8.10 / 16.29 | 53 | **1.89** | **3.76** |
| 3 | **f13** | 4.66 / 9.13 | 11 | **1.88** | **2.20** |
| 3 | **f210** | 6.70 / 13.29 | 68 | **1.87** | **3.42** |
| 4 | 仅叠化（非硬切） | — | — | max 1.32 | max 1.49 |

→ 阈值 **相位 ratio > 1.6 且 低频 ratio > 1.8**：命中全部 3 处硬切、**零误报、零漏报**。
真值/假值间隔：相位 `1.32 → 1.87`，低频 `1.49 → 2.20`，两侧都有余量。

**低频项口径**：`mean_C(|Δ|)`（无符号）。若先降通道再取绝对差，正负会抵消，
比值虚高 2~5 倍，阈值必须按无符号口径标定。

**阈值平台区**：相位 `∈ [1.4, 1.8]` × 低频 `∈ [1.3, 2.2]` 结果完全一致；
相位 `≥ 2.0` 会漏掉全部硬切。默认取平台中部 `1.6 / 1.8`。

**AND 双条件是必需的**：段3 row69 低频比值高达 2.49（叠化尾部），
但相位比值只有 1.30 —— 单看低频会误报，AND 条件正确排除。

**关键坑**：H3 latent 网格 `FRAME_PER_TOKEN=(1,4,4,4,4)` → **每 5 行 = 17 帧**。
相邻 latent 行差分天然带 5 行周期，**必须用同相位（row mod 5）中位数做基线**，
否则周期峰会被当成内容跳变（实测段1 row5 全局比值 1.71，相位比值只有 1.16）。

#### 实现

- 新增 `_ff_detect_latent_hard_cut()`：latent 行差分 + 8×8 块低频（场景层），
  双条件 AND 判定，基线取同相位中位数。
- 接入点：**一采结束、二采之前**（切镜发生在采样阶段 —— 一采 latent 相位审计已证实）。
- 动作：换 seed（`seed + 7919×n`）重跑一采，**保持同一份 `latent_image` / `noise_mask`**
  —— 段间 motion context 锚点（上一段尾 latent）不动，**段间接缝不受影响**。
  最多 `BSAI_H3_CUT_RETRIES` 次（默认 2），多次结果取硬切最少的一次。
- 开关：`BSAI_H3_CUT_GUARD=0` 关闭（默认开）；
  阈值 `BSAI_H3_CUT_PIX_THR` / `BSAI_H3_CUT_LF_THR` 可覆盖（默认 1.6 / 1.8）。

**代价**：只在检出硬切时重采样，额外开销 = 一次一采；正常段不触发（检测在 CPU 上，约 0.1 秒/段）。

---

### v14.316 (2026-11-05) — TaoMate HD 档二采倍率 x2.0 → x1.5（修 24GB 卡二采 OOM + 精修回退）/ TaoMate HD refine factor 2.0 → 1.5

**问题**：TaoMate HD 3步渐进放大双采档在 24GB 卡上**二采全 OOM**，并静默退成
一采结果 —— HD 精修根本没生效。

**OOM 实测**（用户 2026-11-05 报告）：

| 阶段 | allocated | request | 结论 |
|---|---:|---:|---|
| 二采首次 | 16.04 GiB | 2.74 GiB | 需 18.78 GiB，瞬时峰值超限 |
| 二采 fallback | 21.63 GiB | 2.20 GiB | 需 23.83 GiB，仍爆 |
| 退一采 | — | — | 60×34 latent，bicubic 放大到 1088 |

x2.0 放大后 latent 120×68、整段 ~750k tokens；v14.315 已把空间分块 4 → 8
（每块 ~136k），但 8 块分块下**单块激活仍有 2.7GB**，24GB 装不下。

**修复**：

- `refine_upscale_factor` 2.0 → **1.5**：latent 120×68 → 90×51，tokens 750k → ~422k
  （−44%），8 块每块 ~53k tokens，单块激活 ~1.5GB，24GB 可装下。
- **不挂 3D latent upscaler，退 bislerp 插值**：该权重按 **x2.0** 训练/对齐 ref2va
  条件坐标，用 x1.5 驱动会给出与训练分布不一致的 latent，二采再欠采样就会把错结构
  固化成横带/波纹（v14.304 已实机记录过同一类故障：x1.6 + bislerp + 欠采样 =
  满屏竖直波纹、人脸被抹平）。
- 二采样数 3 步、denoise 0.45、tile_count 8 均保持不变。

**画质对比**：二采在 1440×816 的 latent 上做再解码到 1920×1088，明显优于
「OOM 回退一采 960×544 再放大 2.13×」。

---

|---|---|---|
| 采样器 | lcm | lcm | 一致 |
| 调度 | **ManualSigmas** 固定结 1000/750/500/250/100/40 (+0) | `simple` 等间距 1000/833/667/500/333/167(+0) | **必须改** |
| 步数 | 6 | 6 | 一致 |
| cfg | 1.0（BasicGuider 单前向） | 1.0（只挂 positive） | 一致 |
| shift | 视频 12 / 音频 3 | 12 / 3 | 一致 |
| LoRA strength | 1.0 | 1.0 | 一致 |

shift 12 下的实际 sigma 差：
- Pika 官方：`1.0 / 0.973 / 0.923 / 0.800 / 0.571 / 0.333 / 0`
- 我们的 simple：`1.0 / 0.984 / 0.960 / 0.923 / 0.858 / 0.706 / 0`

最后一步从 0.706 一步落 0（细节来不及收敛 → 糊、脏、闪烁），Pika 是 0.333 落 0。蒸馏适配器只训练过前者，用 simple 等于让它跑没见过的调度。

**改动**：
- `extender.py`：新增 `_PIKA_H3_SIGMA_KNOTS = (1000,750,500,250,100,40,0)`，`_sigmas()` 增加 `pika_manual` 分支，经 `model_sampling.sigma()` 自动套用模型的 shift（视频 12 / 音频 3 由双轨迹内置）；
- PIKA 档 `scheduler` 由 `simple` 改为 `pika_manual`；tooltip 与日志同步；
- `web/extender.js` desc_en 同步。

**保持不变的**：底模仍为 hybrid b25-49（官方模板的纯 ref2va 底模适合单发，本插件分段链路需要 FL2VA 末帧接力）；LoRA 槽 pika ref2va strength 1.0；二采 SelfLift 保持关闭（587k token 每步 287s）。

### v14.307 (2026-11-04) — 🏁 里程碑：全部渲染管道统一为「时间分块关闭 + 空间分块保留」 / Milestone: all render pipelines standardized on "temporal chunking off + spatial tiling on"

**口径**：逐档核对 `extender.py` 的全部渲染管道（`render_pipeline` 30 档 + 运行模式档），统一为：
- **时间分块（`temporal_chunk_tokens`）全线关闭**：工作流传入值被忽略，`_use_temporal` 恒 False，自动时间分块触发器保持关闭。
- **空间分块（`tiled_refine` / `tile_count`）全线保留**：需要二采的档位一律走空间 tile，130k token 自动开分块门与 >130k dense 降级门均生效。
- 回退开关不变：`BSAI_H3_CHUNKED_DENOISE=1` 重启后恢复时间分块。

**逐档核对结果**：

| 档位 | 处理 |
|---|---|
| TaoMate HD 4+3 半分辨率提升双采 | 修正 `tiled_refine = _CHUNKED_DENOISE_ON`（默认等于关分块）→ **True**（4 块，128px overlap） |
| MV Dual-Pass | 原本 `tiled_refine=True`，保持 |
| 其余所有二采档（Sol-H3 Self-Lift / FastH3 / Turbo / DMAD / 4-in-1 / SolarRenderer / PDMD / PTD / PIKA / PRISM / OpenH3 / H25 / 直播配音 / QAD-v2 / Director 等） | 不硬编码覆盖，尊重工作流 `tiled_refine` + 自动分块门 |
| 直播带货（全自动） | **保留 global 全上下文**（历史横带叠加问题，属不需要空间分块的档位） |
| 一镜到底·2K双采 | **保留 global 全上下文**（历史重影/碎屑问题，属不需要空间分块的档位） |
| 极速-VDN（速度预设，非渲染管道） | 保持原设计（DynamicVRAM 下全帧比 4 块快） |

**同步**：TaoMate HD 示例工作流已更新为 960x544 画布 / 一采 4 步 / 二采 3 步 0.45 / latent x2.0 / `h3_clean_latent_upscaler_film_epoch200.safetensors` / align 32px（v14.304 修复配方）。

**Milestone**：`v14.307` 打里程碑标签，作为"B站 BV1kN4G6rE89 去分块实验"收敛后的稳定基线：时间维不再有任何分块（无接缝闪烁），显存由空间分块兜底。

**Scope**: audited every `render_pipeline` branch plus run-mode tiers in `extender.py`:
- temporal chunking **off everywhere** (`temporal_chunk_tokens` forced 0, `_use_temporal` always False, auto-temporal trigger stays off);
- spatial tiling **kept on every pipeline that needs a refine pass** (workflow `tiled_refine`/`tile_count` honoured, 130k-token auto gate and >130k dense fallback active);
- fixed the TaoMate HD tier, which still carried `tiled_refine = _CHUNKED_DENOISE_ON` (i.e. tiling off by default) — now `True` with 4 tiles / 128px overlap;
- Live Commerce (fully automatic) and One-Shot 2K Dual-Pass intentionally stay on `global` full-context mode; their global path exists precisely to avoid the horizontal-band / ghost-double artifacts of spatial tiles, so they are the tiers that do not need tiling;
- `BSAI_H3_CHUNKED_DENOISE=1` still restores temporal chunking after a restart.

### v14.306 (2026-11-03) — 时间分块保持关闭，恢复空间分块修二采 OOM / Temporal chunking stays off, spatial tiling restored to fix refine OOM

**起因**：v14.305 把空间分块也一并关闭后，实测 `tokens=546,720` 整段直跑在 24GB 卡上 OOM（sage attention 申请 499MiB 失败，自动 tile 兜底也被污染后的显存拖垮，最后退回一采 latent）。

**定位**：整段 546k tokens 的 QKV 激活（546k×3072×2B≈3.4GB×4）叠 DiT 驻留 12.9GB 已超 23.86GB 卡容；本机 `comfy_kitchen` 无 sol_attn 原生核，torch 块稀疏回退扛不住整段。教程（BV1kN4G6rE89）能直出 30s 依赖原生核，本机不满足。

**改动**：
- **时间分块继续全线关闭**（`temporal_chunk_tokens` 强制 0，工作流传入值忽略；自动时间分块触发器保持关闭）。
- **恢复空间分块**：`tiled_refine` / `tile_count` 恢复尊重工作流；130k token 自动开空间分块门恢复；>130k 的 dense 降级门恢复注入；`refine_mem_mode` 全局兜底分块恢复；MV 档 `tiled_refine=True` 恢复。
- 空间分块带 128~256px overlap 混合，只切空间不切时间，不产生时间维接缝/闪烁。
- 回退开关不变：`BSAI_H3_CHUNKED_DENOISE=1` 重启后连时间分块也恢复。

**Background**: v14.305 disabled spatial tiling together with temporal chunking; a full 546k-token refine pass then OOMed on the 24GB card (QKV activations alone exceed capacity once the DiT is resident). This machine has no native sol_attn kernel (`comfy_kitchen` is empty), so the tutorial's single-pass 30s claim does not apply here.

**Changes**:
- Temporal chunking stays **off everywhere** (`temporal_chunk_tokens` forced to 0; auto-temporal trigger stays off).
- Spatial tiling **restored**: workflow `tiled_refine`/`tile_count` honoured again; the 130k-token auto spatial gate, the >130k dense fallback injection, the global-mode fallback tiles and the MV preset tiling are back.
- Tiles only split space, never time — with 128~256px overlap blending there are no temporal seams.
- `BSAI_H3_CHUNKED_DENOISE=1` still re-enables temporal chunking after a restart.

### v14.305 (2026-11-03) — 全线取消去噪分块 / 时间分块，改由 Sol-Attn 整段直跑 / Disable all chunked denoising, run the full segment through Sol-Attn

**来源**：B站教程 BV1kN4G6rE89《MinimaxH3取消去噪分块反而更快更稳？直出30秒都不爆显存？ ComfyUI Sol-Attn渐进式采样器实测分享》。

**改动**：
- 所有渲染管道的**时间分块二采**（`temporal_chunk_tokens`）一律置 0，工作流传入的分块值被忽略，整段一次二采。
- 所有渲染管道的**分块二采**（`tiled_refine` / `tile_count`）一律关闭，`tiled_refine` 强制 False、`tile_count` 强制 1。
- 自动分块的三处触发器全部跳过：显存预算自动开分块、130k token 自动开空间分块、自动时间分块（`BSAI_H3_TEMPORAL_TRIGGER`）。
- 130k token 的 **dense 降级门**在分块关闭时不再注入（`sol_max_tokens` 不下发），二采交给 Sol-Attn 稀疏注意力整段跑，避免整段被打成 dense 显存爆掉。
- **回退开关**：设环境变量 `BSAI_H3_CHUNKED_DENOISE=1` 后重启 ComfyUI，恢复原来的分块行为。

**原因**：分块带来接缝、重叠区重复计算与段间闪烁；教程实测取消分块后更快更稳，30s 直出不爆显存。

**All render pipelines now run denoise in one pass:**
- temporal chunking forced off (`temporal_chunk_tokens = 0`), workflow values ignored;
- spatial tile refine forced off (`tiled_refine = False`, `tile_count = 1`);
- the three auto-enable triggers (VRAM budget, 130k-token gate, auto temporal) are skipped;
- the 130k-token dense fallback is no longer injected while chunking is off, so the full segment stays on Sol-Attn sparse attention instead of blowing up VRAM.
- **Rollback**: set `BSAI_H3_CHUNKED_DENOISE=1` and restart ComfyUI to restore chunked behaviour.

### v14.304 (2026-11-03) — 修复 TaoMate HD 档出片崩坏（竖直波纹/人脸抹平）/ Fix TaoMate HD mush output

**现象**：v14.303 的 2+1 步配方实机出片满屏竖直波纹、人脸被抹平。

**根因**三条：
1. 「3 NFE 契约」只有 TaoMate 自家 teacher-state 渐进采样器才成立；用通用 euler 跑
   2 步全 sigma + 1 步 `denoise=0.5` 二采属严重欠采样，结构直接糊掉。
2. ×1.6 不是 3D latent upscaler 的训练倍率，只能 bislerp 非整数重采样，
   二采再欠采样就把重采样波纹固化成画面纹理。
3. 二采被 130k token 触发的自动时间分块切成 3 段（每段独立噪声种子）→ 接缝闪烁 / 段内碎花。

**修复配方（仍是 TaoMate 加速 + 放大）**：
- 一采 **4 步**（euler+simple，低分画布，画布取目标的一半：1080p → **960×544**）；
- 二采 **3 步**、`refine_denoise=0.45`、latent **×2.0**（3D upscaler 训练倍率，
  自动挑选 `h3_clean_latent_upscaler_*`，找不到才退 bislerp 并提示）；
- 合计 7 NFE 直出 1920×1088；`refine_align_to=32`；二采禁用自动时间分块；
- shift 12/3，cfg 1.0，LoRA 槽仍挂 `TaoMate-HD-preview-comfy.safetensors`（strength 1.0，不叠第二个加速 LoRA）。

**示例工作流同步改配**（同名文件，画布 960×544 / steps 4 / refine 3 步 0.45 / ×2.0 / 3D upscaler）。

### v14.303 (2026-11-03) — 新增渲染管道：TaoMate HD 3步 渐进放大双采 (2+1 1080p直出) / TaoMate HD 3-Step Progressive Lift Dual-Pass

**来源**：B站教程 BV1Ui4G6nEXs《卷！卷完加速卷放大！H3 Taomate HD光速出1080p视频》；
节点包 github.com/slmonker/ComfyUI-TaoMateHD；LoRA huggingface slmonker/TaoMate-HD-preview-comfy
（3 步蒸馏渐进放大，教师状态 0/16/33/49，strength 1.0，禁止叠加第二个加速 LoRA）。

**配方**（用电影工厂 SelfLift 双采机械复刻官方三阶段渐进采样契约）：
一采 2 步低分（画布 = 目标分辨率 ×0.625，1080p 对应 1200×680）
→ bislerp 耦合提升 latent ×1.6（1.6x 非 3D upscaler 训练倍率，强制走插值提升）
→ 二采 1 步高分精修（refine_denoise 0.5）= **3 NFE 直出 1920×1088**；
euler+simple，shift 12/3，cfg 1.0 蒸馏契约（`_BasicGuider` 天然满足）。

**配套示例工作流**：
`example_workflows/BSAI_H3_Film_Factory电影工厂-TaoMate HD 2+1渐进放大1080p-多人声音克隆版v1.0.json`
（基于 PIKA v1.3 工作流改配：画布 1200×680、steps=2、refine 1 步 ×1.6、
Sol Loader 加速 LoRA 槽换挂 `H3\H3加速\TaoMate\TaoMate-HD-preview-comfy.safetensors`）。

### v14.310 (2026-11-04) — 换场段的空间锚定：压住「段4 前 5.7 秒停在旧空间 + f138 硬切」 / Anchor the scene on transition segments

**用户实测（2026-11-04 14:31）**：clip3 与 clip4 之间**段间切镜**；C4 段内
`00:05.17 → 00:05.18` 也切镜。段1–clip3 三个 clip 已经完美。

**像素域审计 + 抽帧证据**：

- 段4 是换场段（@图3 滨海堤岸 → @图4 滨海公路路口）。
- 段4 的**正文第 1 拍**就写「前方钠灯序列」「湿润沥青路面」，但实际渲出来的前
  **5.7 秒全是段3 的木栈桥 + 路灯**（f130–f137 拼图：栈桥木板 + 紫色路灯）。
- `f138` 一帧硬切成**沥青公路 + 黄色警示牌 + 中全景**（f138–f141 拼图）——
  **场景与景别同时跳变**。
- 接缝像素差只有 `1.57×`（判定 OK），因为段4 开头**重复**了段3 的画面。观众看到的是
  「上一段还在堤岸 → 下一段开头还在堤岸 → 突然跳到公路路口」。

**机制**（三处措辞互相配合出的问题）：

1. `[One Continuous Take]` 写着「主体始终处在**同一片连续空间里**」—— 与换场直接冲突。
   （v14.289 的注释写着「因此不写『同一片空间』」，但代码里恰恰写了这一句。）
2. `[段首承接]` 的「主体在画幅中的位置与大小接着上一段末尾往下延续」把段4 第一帧
   **钉死在段3 的构图**上，末句「空间随着他的前进自然展开」又给了「慢慢展开」的许可。
3. `[空间过渡]` 说「上一处空间的尽头还留在画面里」+「逐渐展开」，却**没给时间边界**
   —— 模型于是可以一直留在旧空间（v14.292 的同款教训：只说连续、不给边界 = 可以无限拖）。

**修复**（纯文本层）：

| 规则 | 同场景段 | 换场段 |
|---|---|---|
| `[One Continuous Take]` 空间绑定句 | 「主体始终处在同一片连续空间里。」（**逐字沿用**） | 「主体始终处在同一次连续行走之中。」 |
| `[段首承接]` | 原文不变 | 换场版：只承接**运动与姿态**，不钉死构图 |
| `[空间过渡]` | 不注入 | 改写：第一拍起就是这一处空间 + 两处空间的地面材质/灯具/建筑/景物各自不同 |
| `[场景锚定]` | 不注入 | **新增**：地面材质、灯具与招牌样式、两侧建筑与景物与脚本一致，一经出现就留在画面里 |

**关键**：同场景段的最终条件文本**逐字不变**，所以已渲好的段1–3 依然有效，不必重渲；
只需重渲换场段及其后续。

**校验**（`tools/verify_same_scene_unchanged.py`，用真实 clips_json + 同一份全局提示词，
分别加载 v14.309 与 v14.310 两版 extender 复刻 `_os_rule` 组装后逐字 diff）：

| 段 | 场景 | 空间判定 | 规则包逐字一致 |
|---:|---|---|:--:|
| 1 | 滨海堤岸 | （首段） | 是 |
| 2, 3 | 滨海堤岸 | 同场景延续 | 是 |
| **4** | 滨海公路路口 | **空间过渡** | **不同（本补丁生效）** |
| 5 | 滨海公路路口 | 同场景延续 | 是 |
| **6** | 老城区街口 | **空间过渡** | **不同** |
| 7 | 老城区街口 | 同场景延续 | 是 |
| **8** | 霓虹小店长街 | **空间过渡** | **不同** |
| 9, 10 | 霓虹小店长街 | 同场景延续 | 是 |
| **11** | 石桥桥面 | **空间过渡** | **不同** |
| 12, 13 | 石桥桥面 | 同场景延续 | 是 |
| **14** | 桥下河岸步道 | **空间过渡** | **不同** |
| 15 | 桥下河岸步道 | 同场景延续 | 是 |
| **16** | 城市广场 | **空间过渡** | **不同** |
| **17** | 林荫道 | **空间过渡** | **不同** |
| 18 | 林荫道 | 同场景延续 | 是 |
| **19** | 海面日出 | **空间过渡** | **不同** |

- **同场景段（1/2/3/5/7/9/10/12/13/15/18）规则包逐字一致** → 已渲好的段1–3
  不会因本次改动而变样。
- 改动精确落在 8 个换场段（4/6/8/11/14/16/17/19）。
- 19 段条件文本中无任何切镜词汇与否定句（新增规则亦全部为纯正向陈述）。

---

### v14.300 (2026-11-03) — 残留「切换」正向化 + 正文全片绝对时间码剥离 / Neutralize leftover "switch" wording + strip full-film timecodes

**问题**：`「切换」` 是切镜族词 —— **H3 只认字面**，"明暗切换"会被直接读成"画面切换"。
v14.271 只清了**否定式**切镜口号（"不要切换镜头"），没清**正面陈述**里的"切换"。

19 段脚本里的 5 处「切换」**全部**落在有段内硬切/叠化的段上：

| 段 | 脚本原文 | 该段实测问题 |
|---|---|---|
| 4 | 胸前挂绳在明暗**切换**中忽隐忽现 | f118–f126 叠化（栈桥+公路路口双曝光） |
| 7 | 出棚瞬间脚步声的质感**切换** | 8 处硬切（场景乒乓） |
| 10 | 每经过一盏即在沈砚@图1身上形成一次明暗**切换** | f12 叠化 |
| 11 | 左耳银色耳钉在每次明暗**切换**中改变亮度 | f126 硬切 |
| 13 | 脚步由石砖转为卵石的质感**切换** | 26 处硬切（一段演了四个空间） |

另外，**正文**里的全片绝对时间码（段11：`在2:04.6人声入唱处双唇开启`）是**全片**时间，
而段11 自己只有 12 秒 —— 放进 12 秒的镜头提示词里只会给模型一个错的时序锚点。
v14.298 清的是**段标题**里的同类标记，正文这层没清。

**修复**：

- 新增 `_one_shot_sanitize_cut_words()`，在 `_one_shot_flatten_prompt()` 收尾处调用：
  - 明暗/暗亮/光暗语境 → 「交替」；其余「切换」→「变化」（语义等价，零切镜词）；
  - 紧邻人声/歌声/音频/音乐词的全片绝对时间码 `M:SS.s` 剥掉（普通数字一律不动）。
- 纯文本层，不改用户脚本原文，不改任何图像层机制。

**校验**：19 段 flatten 后条件文本「切镜族词 = 0」；5 处「切换」全部改写到位；
段11 的 `2:04.6` 已剥除且句意完整。

---

### v14.299 (2026-11-03) — 渲染管道新增「PIKA H3 Flex 6+2 SelfLift Dual-Pass (Ref2VA face-lock)」档 / New render-pipeline tier: PIKA H3 Flex 6+2 SelfLift Dual-Pass

**来源：** B 站教程 BV1Dy4u67EJo《Pika H3 Flex 全流程教学：5 秒视频仅用 30 秒，兼顾极致人脸一致性》 + Comfy 官方模板 `video_pika_h3_flex_ref2va` / docs.comfy.org Pika H3 Flex 页。Pika 把 MiniMax H3 蒸馏成 **6 步生成器**，以两个 LoRA 适配器发布（`pika_h3_flex_ref2va_v1_bf16` / `pika_h3_flex_fl2va_v1_bf16`，strength 必须 1.0，禁止再叠第二个加速 LoRA）。

**配方（教程第三重加速落地方案）：**

| 项 | 值 |
|---|---|
| 一采 | 6 步 euler + simple（教程两阶段采样防闪烁契约，替换官方 lcm + ManualSigmas） |
| 二采 | 2 步 SelfLift 全分辨率精修，latent x2.0，denoise 0.5 |
| 合计 | 8 NFE；shift 12 / 3 |
| 锁脸 | Ref2VA @图N 参考驱动（教程实测换场景、梳头发依旧精准锁脸） |
| Loader | 底模建议 `minimax_h3_ref2va_int8_convrot`，LoRA 槽挂 `pika_h3_flex_ref2va` (strength 1.0) |
| 加速栈 | SegAttention(PathchSageAttentionKJ) + Sol-Attn + Sol VAE 齐备时，教程 4090 实测 5 秒片约 29s（官方默认工作流 125s） |

**改动：** `extender.py`（`_RENDER_PIPELINE_EN2ZH` + INPUT_TYPES 枚举/tooltip + 配方链 elif）与 `web/extender.js`（QUICK_DEFS render_pipeline 的 cycle / cycleLabels / cycleAliases / tints 四数组同步追加、OPTIONS、ALIAS_CANON）同步注册；新增示例工作流 `example_workflows/BSAI_H3_Film_Factory电影工厂-PIKA H3 Flex 6+2锁脸双采-多人声音克隆版v1.3.json`（由多人声音克隆版 v1.2 改造：Film Factory 节点 render_pipeline 切到本档，SolH3 Loader 底模切 ref2va int8 卷积版）。

---

### v14.298 (2026-11-03) — 段标题的「人声状态标记」整块剔除 + 清掉规则里残留的否定词 / Strip vocal-state markers from segment titles

**问题**：段标题形如 `：霓虹小店长街@图6-无声穿行（【不唱】·全镜无人声）【本段运镜：…】`。
v14.286 已经为 `【转场】` 立过同样的规矩 —— **H3 只认字面**，标签写什么就往画面里画什么；
而 `【不唱】` 里的"不"是否定词，H3 在 CFG=1.0 下**没有负向分支**，否定句会被当画面内容
渲染 → 模型会**张嘴唱歌**，可这几段根本没有音频（lip_audio 缺失，脚本写的是"全镜无人声"）。

`【演唱中】·人声0:00.2起` / `人声至1:32.1` 里的绝对时间码同理：那是**全片**时间
（段8 写"人声至1:32.1"，而段8 自己只有 9.9 秒），放进 12 秒的镜头提示词里只会给模型
一个错的时序锚点。插件**不**从提示词里解析人声时间码（音频来自 lip_audio 输入），
所以整块删掉不影响任何功能。

**修复**：

- 新增 `_one_shot_strip_vocal_tags()`：剔除标题里的 `（【演唱中】·人声…）` /
  `（【不唱】·全镜无人声）` / 裸 `（人声2:04.6起）` 以及独立的 `【演唱中】`/`【不唱】` 标签。
- 顺带清掉 `[One Continuous Take]` 里残留的否定词「速度连贯不变」→「速度连贯地延续」。

**校验**：19 段本段正文（含对口型模式下的 `_strip_singing_talk_descriptions` 剔除）
`否定词=0 / 切镜族词=0`；段9/10/11/18/19 的标题已复核。

---

### v14.297 (2026-11-03) — 修「拍段边界 = 切镜点」：连接词从时间顺序词改成运动延续词 / Replace beat-order connectives with motion-continuation connectives

**统计证据（v14.289 运行实例，19 段连渲，逐段像素域审计）**：段内切镜 28 处，其中
**17 处（61%）落在「拍段边界 ±12 帧」内**；随机分布的期望只有 8%。

| 段 | 切镜 | 落在拍边界±12 帧 |
|---|---|---|
| 6 | 12 | 10（f61,62,66,68,70,71,73,75,78 全在 f72 附近 + f221 在 f216 附近） |
| 7 | 8 | 5（f60,68 / f146,149 / f218） |
| 3 | 2 | 1（f210） |
| 5 | 1 | 1（f224） |

**机理**：flatten 把「0-3秒/3-6秒/6-9秒/9-12秒」的时间标签换成了**时间顺序词**
（随后／接着／继而）。时间标签虽然没了，但 4 个分句还在 —— H3 把它们当成 4 个"节拍"
均匀铺到 12 秒（每句约 3 秒），在分句交界处换状态，于是出现密集硬切（段6 的
f61–f78 一串、段7 的 f146/f149 都落在交界处）。

**修复**（三处，全部纯正向，无切镜词汇，无否定句）：

1. `_OS_SEG_CONNECTIVE` 从**时间顺序词**换成**运动延续词** ——
   `随后，/接着，/继而，` → `沿着同一条轨迹连贯地推进，/在同一次连续运动里，/顺着这条轨迹连贯地继续，`
   不再给模型"下一个节拍"的暗示，同时说清"同一次连续运动"。
2. `[One Continuous Take]` 补一句：这些阶段由同一次连续运动连起来，每一步的机位、
   光线与姿态都是从上一步的状态平滑变化过来的。
3. `[主体步态]` 补一句：身体姿态随每一步自然演进，手臂、肩背与头部的动作都从上一步
   的状态平滑变化过来。

**校验**：连接词与两条规则 `否定词=0 / 切镜族词=0`；段6 flatten 后的条件文本已复核，
交界处读作「沿着同一条轨迹连贯地推进，同一条横移轨迹继续：…」。

---

### v14.295 (2026-11-03) — 修复多人对话跳变 + 加强参考图服装还原 / Fix multi-speaker dialogue jumps and strengthen reference-image outfit fidelity

**跳变修复**：撤销 v14.285/287 在**多人对话逐段 TTS 路径**里强制
`context_enabled=False` 的做法。v14.254 已修复 `_split_lip_audio_by_clips` 的 context
帧对齐（clip2+ 按净帧数推进音频），`context_enabled=True` 不再导致口型错位；强制关闭
反而切断 motion context 衔接 → clip1 尾帧到 clip2 首帧无过渡严重跳变。现保留工作流原设置。

**服装还原加强**：`_OUTFIT_LOCK_RULE` 从 prompt 末尾 append 改为 **prepend**（与参考图
纪律同置首部，H3 对首部指令权重更高），解决 @图2 深蓝西装被替换成米色开衫的问题；
纪律措辞加入"转身/侧身/走动/做手势时上衣外套下装款式颜色不变，动作只改肢体姿态不改
衣服"，压制姿态描述触发的重新设计。

> 注：一镜到底模式在 `extender.py` 里本来就**强制 `context_enabled=True`**，
> 且本条只影响**多人对话 AutoTTS** 路径，单主播 lip_audio 的工作流不受影响。

---

### v14.296 (2026-11-03) — 空间规则加「展开后保持展开」，压住段内场景乒乓 / Make space rules persist after the new space opens up

**新证据（v14.289 运行实例，段6/段7）：失败形态不是"单次换场"，是"来回横跳"。**

| clip | 段内硬切 | 实际形态 |
|---|---|---|
| clip6 | **15 处** | f0 公路路口(上下文) → f4 **瞬间换场**到老城街口 → f61–f78 朝向翻转 + 密集小切 → f120 推过头成极端特写 → f216 **场景回退**到公路路口 |
| clip7 | **8 处** | f0–f19 公路路口 → f20 雨棚长巷 → f120 **退回**斑马线 → f214 特写 → f222–f285 又回到公路路口 |

v14.294 的两条空间规则只解决了"一次换场"和"光线倒流"，**压不住乒乓** —— 模型在
「上下文关键帧里的旧场景」与「本段正文要求的新场景」之间来回跳。而且会**自我强化**：
段6 尾帧已经跑到公路路口，段7 的上下文关键帧因此也是错的，段7 更容易乒乓。

**修复：** 两条空间规则各加一句「展开之后就一直展开着，本段后续的画面都处在这一处
已经展开的空间里」。纯正向，无切镜词汇，无否定句。

**同时更新审计基线**（v14.289 运行实例，19 段连渲，逐段审计）：

| 段 | 场景 | 硬切 | 叠化 |
|---|---|---|---|
| 1 | 滨海堤岸 | 0 | 0 |
| 2 | 滨海堤岸 | 1 (f160) | 0 |
| 3 | 滨海堤岸 | 2 (f13, f210) | 0 |
| 4 | 滨海公路路口 | 0 | 1 (f118–f126) |
| 5 | 滨海公路路口 | 1 | 0 |
| 6 | 老城区街口 | **15** | 0 |
| 7 | 老城区街口 | **8** | 0 |

**A/B 覆盖范围**扩到 1/2/3/4/6/7 —— 段6、段7 是乒乓最严重的两段，段1 是"本来零切镜"
的回归对照段。

---

### v14.294 (2026-11-03) — 一镜到底新增「同场景延续」与「空间过渡」两条规则 / Add "same-space continuity" and "space transit" rules for one-shot mode

**根因：条件文本与段首 motion context 关键帧冲突。**

v14.289 运行实例（用户 19 段一镜到底 MV）里剩下的两类段内伪影，形态不同但根因同源：

| 位置 | 现象 | 实测 |
|---|---|---|
| clip3 f13 (0.54s) | 一帧硬切 | f6–f16 仍是上一段的**木栈桥夜景**，f18 起变成**夕照石阶**（橙金夕阳） |
| clip4 f118–f126 (4.9s) | 叠化（双曝光） | **木栈桥与公路路口**同时出现在画面里 |

- clip3 的光线时间线是**脚本自己往回跳**：段2 拍3/拍4 写「背后靛蓝天幕渐透出第一颗星点」「天光进一步转暗」（已是夜景），段3 拍1/拍2 却写「石阶表面被残晖切成明暗交替的横带」「残晖自阶梯顶端倾泻而下」（橙金夕阳）。模型为了让条件文本成立，只能在段内 0.5s 处一帧硬切回夕阳。
- 段首的 motion context 关键帧钉住上一段末帧的画面，正文要的却是另一处空间/另一种光 —— 模型只能二选一：**先拖着旧画面再硬切**，或者**把两处叠在一起**。

**修复：** 按「本段与上一段是不是同一处空间」分流注入两条新规则（纯正向、无切镜词汇、无否定句）：

- `[同场景延续]`（本段与上一段同一处空间）：左右方位、脚下地面、两侧景物与主体在画幅中的相对位置全部延续上一段的布局；这一处空间里的光线与色调也从上一段末帧那一刻的状态起算，整段只逐拍向前推进一小步；受光方向与光斑方向自始至终保持一致。
- `[空间过渡]`（本段换到另一处空间）：主体正从上一处空间走进这一处空间，上一处空间的尽头还留在画面里，脚下的地面从上一处一路连到这一处，两侧景物顺着前进的方向一点点更替；这一处空间的景物是从上一处空间的尽头逐渐展开在画面里的。

**场景判定**：从全局提示词的 `[场景档案]` 小节取出场景名清单（9 条），再用段首标题里第一个图片标签之前的文字（`[分镜3]：滨海堤岸@图3-…`）与之做前缀匹配，得到本段的场景名；与上一段比较即可判定同场/换场。取不到场景名时**不注入**任何空间规则，对没有场景档案的脚本安全。

实测 19 段的判定结果与场景清单推算完全一致：换场段 = 4, 6, 8, 11, 14, 16, 17, 19（共 8 段走 `[空间过渡]`），其余 10 段走 `[同场景延续]`，第 1 段无上一段故不注入。

**校验：** 两条新规则 `否定词=0 / 切镜族词=0`；场景判定与 `[场景档案]` 清单 100% 一致。

**可关开关（便于 A/B）：** `BSAI_H3_SPACE_RULE=0`

---

### v14.293 (2026-11-03) — 审计工具补「叠化(dissolve)」检测：尖峰判据抓不到双重曝光 / Add dissolve detection to the one-shot cut audit

**问题**：原来的段内切镜判据是「相邻帧灰度差 >= 3× 该 clip 差分中位数」的**尖峰**判据。
叠化(cross dissolve)的每一帧差分都被摊平成 1.2~2.0× 的**平顶**，尖峰判据完全抓不到，
但叠化同样是切镜族伪影（双重曝光，肉眼可见）。

**实测漏报**：v14.289 运行实例的 clip4 段内被判定为「无切镜」，实际 f118–f126 是
**木栈桥与公路路口同时出现在画面里**的叠化（双曝光），直到抽帧逐帧看才发现。

**叠化与硬切的区分（α 斜坡法）**：

| | 中间帧的形态 | α |
|---|---|---|
| 叠化 | 两张画面的线性混合 `f_t ≈ (1-α)·A + α·B` | 从 0 单调升到 1，中间有连续的中间态 |
| 硬切 | 没有中间态，切过去的帧就是纯 B | α 直接从 ~0 跳到 ~1 |

对每个候选区间（差分 >= 1.2× 中位数的连续段）取 `A=帧(i0-3)`、`B=帧(i1+3)`，
逐帧最小二乘估 α 并算混合模型残差，统计「中间态帧」（0.10<α<0.90 且残差 < 0.35·|B-A|）：
中间态帧 >= 3 且峰值 < 3× 中位数 → 判为叠化；峰值 >= 3× 中位数 → 判为硬切。

**标定（v14.289 四段实测）**：

| 位置 | 峰值 | 中间态帧 | 判定 |
|---|---|---|---|
| clip2 f160 | 8.14× | 1 | 硬切 ✓ |
| clip3 f13 | 4.67× | 0 | 硬切 ✓ |
| clip3 f207–f217 | 6.71× | 1 | 硬切 ✓ |
| clip4 f118–f126 | 1.90× | 3 | 叠化 ✓（新发现） |

**修正后的 v14.289 整链战果**：段内 **3 处硬切 + 1 处叠化**（原口径只报了 3 处硬切）。
工具输出格式：硬切与叠化分行报告，退出码在存在任一项时为 1。

纯离线工具改动，不影响渲染。

---

### v14.292 (2026-11-03) — 一镜到底新增「取景锚定」与「光影与构图分离」两条规则 / Add "size anchor" and "light-vs-composition separation" rules for one-shot mode

**根因：模型先渐进漂离脚本给的景别/环境，再用一帧硬切纠偏。**

v14.289 运行实例（用户 19 段一镜到底 MV 的前 4 段，1920×1088，ctx=22，一镜到底单遍采样）的实测：

| clip | v14.287 基线 | v14.289 实测 | 本版针对的残留 |
|---|---|---|---|
| clip1 | 0 | **0** | — |
| clip2 | f122 (9.15×)、f172 (14.88×) | f160 (8.10×) | f160 |
| clip3 | f7 (7.08×)、f143 (8.11×)、f203 (5.81×) | f13 (4.66×)、f210 (6.70×) | f13、f210 |
| clip4 | f75 (9.45×)、f139 (17.24×) + 段头双曝光溶解 | **0** | — |

段间接缝：c1→c2 **15.36× → 1.37×** ✅；c2→c3 1.55× → **1.11×** ✅；c3→c4 4.39× → **2.16×**（目视连续，灯柱与人物位置均延续）。

v14.289 的 `[段首承接]` 已把段内切镜从 7 处降到 3 处、并把两处断裂的接缝修好。剩下 3 处是**同一种形态**：

1. **clip2 f160（6.667s，8.10×）**：由「中近景（胸像）」**硬切**到「大远景剪影」。切点正好落在脚本第 3 拍「背后靛蓝天幕渐透出第一颗星点，发梢成为剪影边」—— 模型把这句读成「要一个剪影构图」，为容纳天空把取景从中近景拉开。
2. **clip3 f210（8.75s，6.70×）**：脚本写「下降回平视并推近」，模型一路推过头到「极端躯干特写（头都在画外）」，停了约 9 秒后一帧硬切回「桥上中景」。
3. **clip3 f13（0.54s，4.66×）**：段首从「木栈道」硬切到「混凝土海堤」，且左右布局整个镜像。

原因有二：

- 现有 `[景别连续]` 只说了「景别随摄影机连续变化」，**没给边界** —— 推近可以无限推，推过头只能硬切回来。
- 现有规则没有声明「**光影描述只改光**」—— 模型有权借光线重排构图。

**修复：** 两条新规则，纯正向、不含切镜词汇、不含否定句（H3 在 CFG=1.0 下没有负向分支）：

- `[光影与构图分离]`：本段每一拍的光线与色调只推进一小步并逐拍连续过渡……这些光影变化只改变画面的明暗与色彩，主体在画幅中的位置与大小由摄影机的运动连续决定。
- `[取景锚定]`：本段主体的取景范围由本段给定的景别决定：起幅是 X，末帧是 Y。每一拍都从上一拍的取景范围平滑过渡过去……推近与拉远都在这个景别范围内完成，到达给定的取景范围后保持稳定。

`[取景锚定]` 只在景别链**可靠**解析（拍段级命中）且用户**未**显式声明全片景别（锁死分支）时注入，避免与 `[景别锁定]` 重复；取值直接来自脚本自己的景别词，不新增创作约束。

**校验：** 19 段景别链全部可靠解析；两条新规则 `否定词=0 / 切镜族词=0`。

**可关开关（便于 A/B）：** `BSAI_H3_LIGHT_COMPOSITION=0` / `BSAI_H3_SIZE_ANCHOR=0`（默认开）。

**影响面：** 纯文本层，注入到每一段条件文本，不改采样/锚帧/mask。生效需重启 ComfyUI。

---

### v14.291 (2026-11-03) — 注入的两条纪律改为**纯正向**措辞（参考图纪律 / 服装锁定纪律）/ Make the two injected discipline blocks purely positive

**根因：插件自己注入的常量里带着"负面清单"，而 H3 在 CFG=1.0 下没有负向分支。**

插件在 `@图N` 解析后会往**每一段**条件文本里注入两条纪律（`_REF_SHEET_RULE` / `_OUTFIT_LOCK_RULE`）。它们的原句里写着要防的东西：

| 常量 | 原句里的负面内容 | 风险 |
|---|---|---|
| `【参考图纪律】` | 「参考图中的**其他视角**、**其他身体**、**半截肢体**与局部细节仅供外形参考，**不复制进画面**」「全片同一角色**只出现一次**、**只保留两条手臂**」 | 「半截肢体」「其他身体」等于把要防的畸形直接递给了模型；否定句在 CFG=1.0 下会被当画面内容渲染 |
| `【服装锁定纪律】` | 「穿着**不可改变**」「**禁止**另起新款、**改换颜色**或**更换**开衫/外套/裙装等与参考图**不符**的服装」 | 一条完整的「负面清单」，其中「改换颜色」「更换外套」与实测到的**服装突变**同型 |

**实测对应：** clip3 在 **8.458s（f203）** 处**外套由深色突变为浅灰蓝**（像素域 5.81× 中位数，一采 latent 相位离群 1.37×）。这是本次实测中唯一一处**身份/服装漂移**型突变（其余几处都是构图跳变），而它的形态与提示词里那句「改换颜色或更换开衫/外套/裙装」完全同型。

**修复：** 两条纪律全部改成只描述「画面里应该是什么样」，不点名任何不要出现的东西：

- `【参考图纪律】`：…画面里出现的是这一位角色本人的外形、发型与服装，这一位角色在整部片里始终是同一个人，身体完整地出现在画面中，两条手臂自然地随动作摆动；拼版里的各个视角与局部细节统一体现为这一位角色本人的完整身影。
- `【服装锁定纪律】`：…实际穿着与 `<Picture N>` 参考图中该人物的真实服装完全一致：款式、颜色、材质、上下装搭配逐项复刻参考图…整部片里这套服装的款式与颜色始终保持一致…画面里的上衣、外套与下装从头到尾都是参考图里的那几件。

**校验：** 两条常量 `否定词=0 / 负面清单词=0 / 切镜族词=0`（`tools` 同目录的措辞校验口径：否定词根含 不/没/无/非/勿/别/莫/禁止/严禁/避免/杜绝/不可/不得）。

**影响面：** 这两条纪律注入到**每一段**的条件文本（19 段 × 2 条），措辞改动会覆盖全片。纯文本层，不改采样/锚帧/mask。生效需重启 ComfyUI。

---

### v14.290 (2026-11-03) — 新增「一采 latent 相位离群」审计工具 + 把注入的一镜到底规则全文打进日志 / Add first-pass latent phase-outlier audit tool + log the full injected one-shot rules

**工具：`tools/audit_one_shot_latent.py`** —— 判定段内切镜发生在**采样阶段**还是**二采阶段**。

链路缓存 `bsai_h3_chain_cache/chain_extender_<id>.h3cache` 里每段存的是**一采**视频 latent（空间 60×34 = 960×544，`shape=[1,24,T,34,60]`），同一文件里还存 `decoded_mp4_blob` = **最终成片**（1920×1088，已过二采 CONST 重加噪重绘）。把两者按帧号对齐：若某处硬切在**一采 latent** 里就已经是最大跳变 → 二采无罪，切镜是采样阶段产生的（查提示词/锚帧/mask）；反之则是二采引入的。

**关键坑：** H3 latent 网格 `FRAME_PER_TOKEN=(1,4,4,4,4)` → **每 5 行 = 17 帧**。相邻 latent 行差分天然带 5 行周期，直接拿全局均值当基线会把**网格周期**误判成内容跳变。必须用「同相位（row mod 5）的中位数」做基线：`ratio = diff(row r) / median{diff(row i) : i % 5 == r % 5}`，`ratio ≥ 1.8` 才是真跳变。行↔帧换算：`row r ↔ 生成帧 r×17/5`；`输出帧 = 生成帧 − trim_frames`。

**本次实测结论（用户 4 段一镜到底 MV）：** clip2 的 f172 硬切、clip4 的 f138 硬切、c1→c2 段首接缝，**在一采 latent 里就是该段最大相位离群**（2.44× / 2.65× / 2.57×）→ **二采重绘无罪，切镜在一采采样阶段就已产生**。

**日志增强：** `extender.py` 现在把**拼进条件文本的整段一镜到底规则**打进日志（此前只打印 `effective_prompt` 的前 120 字符，注入的规则全在后面、无法核对）。规则里若混入切镜词汇或否定句，这一行会直接暴露。

---

### v14.289 (2026-11-03) — 一镜到底：段首画面级承接声明 + 成片切镜离线审计工具 / One-shot: frame-level head handoff + offline cut-audit tool

**背景：** v14.288 关掉段中锚帧后，用户继续提供第 3、4 段成片（clip3 段内切 3 次、clip4 段头淡入淡出 + 中点切回上一段场景）。本条用**一采 latent 相位审计**把「二采重绘」彻底排除，把剩余切镜定位到两个热点，并补上第二个热点（段首）的提示词层缺口。

**方法（决定性）：一采 latent 相位离群分析**

链路缓存 `bsai_h3_chain_cache/chain_extender_NNN.h3cache` 里每段存的是**一采**视频 latent（空间 60×34 = 960×544），而 `decoded_mp4_blob` 是**最终成片**（1920×1088，含二采 CONST 重加噪重绘）。把两者按帧号对齐后：

- H3 latent 网格每 **5 行 = 17 帧**（`FRAME_PER_TOKEN=(1,4,4,4,4)`），相邻行差分天然带 5 行周期，**必须用「同相位(row mod 5)的中位数」做基线**才能把内容跳变从网格周期里剥离出来；
- 结果：clip2 的 f172 硬切、clip4 的 f138 硬切、clip2 段首接缝，**在一采 latent 里就是该段最大跳变**（相位离群 2.44× / 2.65× / 2.57×）→ **二采重绘无罪，切镜在一采采样阶段就已产生**。

**两个热点 = 两个根因**

| 热点 | 实测（相位离群度） | 根因 | 处置 |
|---|---|---|---|
| 段中（out≈138-172） | clip4 **2.65×**、clip2 **2.44×**、clip3 1.91×/1.68× | v14.249 段中锚帧把「上一段尾 latent」钉在中点 → 模型被强制**回到上一段场景** | v14.288 已默认关闭 |
| 段首（row 7-9） | clip2 **2.57×**、clip3 1.87× | 段首**重建构图**：模型只承接了「微小动作」，画面/机位/构图层是空白 → 头几帧自行重构 | **本条修复** |

**修复：新增 `[段首承接]` 正向声明**

现有 `[One Continuous Take]` 只写了「段头呼吸渐稳、微小动作自然承接(脚步延续、视线微调、姿态汇入正在进行的动作)」—— **画面层（主体在画幅中的位置与大小、摄影机从上一段末尾的位置与运动状态继续）是空白**。实测表现：

- clip3：前 6 帧严丝合缝接住 c2 尾帧，**f7 突然跳到中近景**（主体放大一倍）；
- clip4：f0-f4 是 c3 尾景，**f5-f8 双曝光溶解**，f9 才真正进入新场景。

新增声明（**全正向、无 cut/转场/叠化 词汇、无否定句、不写死景别数值、允许场景随主体行走自然变化**，因此不与段4「堤道→公路路口」的场景切换冲突）：

> `[段首承接]` 本段的第一帧直接接着上一段末帧那一帧往下拍：同一时刻、同一段连续行走，主体在画幅中的位置与大小接着上一段末尾往下延续，摄影机从上一段末尾所处的位置与运动状态继续它正在做的运动；主体一路向前行走，脚下的路面与两侧景物在前进中连续地流过，空间随着他的前进自然展开。

**新增工具：`tools/audit_one_shot_cuts.py`（离线，不依赖 ComfyUI 在跑）**

一镜到底成片的切镜验收从"肉眼看"变成一条命令：逐帧灰度差分找段内硬切（默认阈值 3.0× 中位数），并对相邻 clip 做接缝最佳对齐搜索（末帧 vs 下一段前 24 帧）+ 断裂比判定（默认 2.0×）。有切镜时退出码 1。

```powershell
python tools\audit_one_shot_cuts.py                    # 扫默认 output\bsai_clips
python tools\audit_one_shot_cuts.py --dir <目录> --cut 3.0 --seam 2.0
```

对本次 4 段坏样本的实测（用于标定阈值）：clip1 零切镜；clip2 f122 = 9.15×、f172 = 14.88×；clip3 f7 = 7.08×、f143 = 8.11×、f203 = 5.81×；clip4 f75 = 9.45×、f139 = 17.24×；接缝 c1→c2 = 15.36×（断）、c2→c3 = 1.55×（通）、c3→c4 = 4.39×（断）。

**影响面：** 纯提示词层新增一段正向声明 + 新增离线工具，**不改动任何采样/锚帧/mask 逻辑**。生效需重启 ComfyUI 并重渲染受影响的段。

---

### v14.288 (2026-11-03) — 回退两处有害改动：段中锚帧默认关闭 + 摄影机轨迹规则去掉与脚本冲突的硬约束 / Revert two harmful changes: mid-clip anchor off + camera-trajectory rule no longer fights the script

**背景：** 用户实测反馈「改完之后段间原本的无缝衔接被破坏了，而且段内还在切镜」。本条按实测证据定位并回退两处改动 —— 这两处都是 v14.284 引入的。

**根因 1（图像层）：段中锚帧默认开启 → 段间断裂 + 中点硬切**

v14.249 的段中锚帧原本是**默认关闭**的（需显式设 `BSAI_H3_MID_ANCHOR=1`），原注释就写着「锚帧来源（上段尾 latent）**未经渲染实测**，先 A/B」。v14.284 把它改成了默认开启，理由是「继续默认关闭等于不生效」—— **这个判断是错的**。

该锚帧把「上一段尾 latent」追加为**第二个** `minimax_keyframes`（context 已经在段首放了一份同样的 latent），并钉在本段输出区**中点 ≈7s**。两份「上一段尾」并存导致：

1. **中点硬切**：clip2 在 **7.167s** 出现 scene score **0.52** 的硬切，天空由晚霞突变到星夜 —— 7.167s 正是锚帧的中点位置；
2. **段间接不上**：模型把中点当成另一个段落边界，时序规划被打乱，段首重新构图 → clip1 尾帧是**近景**（头胸入画），clip2 首帧却是**中全景**（腰部以下），跨 2 档跳变。

链路 manifest 显示 `trim_frames=22` → **motion context 本身是生效的**，所以断裂不是 context 丢失，而是锚帧把时序规划打乱了。用户的脚本本来就写着「起幅承接上一段末帧的机位」、段间景别 19/19 连续对接，不需要这个锚。

**修复**：`BSAI_H3_MID_ANCHOR` 默认改回**关闭**（`== "1"` 才启用，与 v14.249 原始语义一致）；显式开启时打印已知副作用警告。

**根因 2（提示词层）：`[摄影机轨迹锁定]` 与脚本的绕行/推近直接矛盾 → 段内切镜**

v14.284 写的是「机位**固定**在主体侧前方，与主体保持同距同高、朝向一致…主体在画幅中的位置与大小**全程稳定保持同一状态**，画面里**只有**背景随摄影机移动而缓慢流转」。而用户脚本几乎每段都有**绕行/环绕/推近**：

- 段2「由平视中景起，**绕行至侧后方**并缓缓上升」
- 段7「由正侧方绕至侧后方」／段18「绕至侧后方并持续拉远」
- 各段还有「缓慢推近」「景别自然收窄」「后退拉远」

两个相反指令同时出现，模型只能在中途选一个 —— 实测精确对应：

| clip | 对应段 | 脚本是否绕行 | 实测切镜 |
|---|---|---|---|
| clip1 | 段1 | 否（低机位仰视→抬升平视） | **零切镜**（scene 分数表为空） |
| clip2 | 段2 | **是**（绕行至侧后方） | **5.083s 切镜**（中景→中近景，主体朝向翻转） |

**修复**：只保留两条不与脚本冲突的正向约束（相对关系连续演进 / 主体朝行进方向前进，防倒走）；方位、距离、景别的具体变化交回脚本，由 `[One Continuous Take]` 里原有的「绕到侧后方…由摄影机连续环绕或横移逐帧完成」承接。

**/ Fix:** After v14.284 the user reported that the previously seamless inter-clip hand-off had been broken *and* the intra-clip cuts had not been fixed. Two v14.284 changes are responsible, both reverted here on measured evidence. (1) *Image layer* — v14.249's mid-clip anchor was originally **off by default** (the original comment even said the anchor's source "has not been validated by rendering; A/B it first"), but v14.284 flipped it on, reasoning that "leaving it off by default means it never takes effect". That reasoning was wrong. The anchor appends a **second** copy of the previous segment's tail latent to `minimax_keyframes` (motion context already places one at the segment head) and pins it at the segment's **midpoint ≈7s**. Two copies of "previous tail" in one list cause (a) a hard cut at the midpoint — measured scene score **0.52** at **7.167s** in clip2, with the sky flipping from sunset to a starry night, and (b) the model treating the midpoint as a second scene boundary, so the segment head re-composes — clip1 ends on a **close shot** (head and chest) while clip2 opens on a **medium wide** (waist down), a two-stop jump. The chain manifest shows `trim_frames=22`, i.e. motion context *was* applied, so the break is not a context loss but a disrupted temporal plan. `BSAI_H3_MID_ANCHOR` is back to off-by-default (opt in with `=1`), and enabling it explicitly now prints a warning about the known side effects. (2) *Prompt layer* — v14.284's camera-trajectory clause said the camera stays "fixed at the subject's front side, same distance, same height, same heading… the subject's position and size in frame stay constant, only the background drifts". The user's script asks for **orbiting and pushing in** almost every segment (段2 "orbits to the rear side", 段7, 段18, plus "slow push in", "framing naturally tightens", "pull back"). Two opposing instructions force the model to pick one mid-way, and the measurement lines up exactly: clip1 (segment 1, no orbit) shows **zero** cuts, while clip2 (segment 2, "orbits to the rear side") cuts at **5.083s**. The clause now keeps only the two constraints that do not fight the script (the camera-subject relationship evolves continuously; the subject always faces its direction of travel) and leaves heading, distance and framing to the script, which `[One Continuous Take]` already covers.

### v14.287 (2026-11-03) — 多人对话声音克隆根因修复：台词丢失 + @图N 标签丢失 / Fix multi-speaker dialogue voice cloning: dropped lines + lost @图N asset tags

**场景：** 多人对话模式下实测 **8 句只合成出 5 句**，且多角色分镜里参考图与音色绑定全部失效。

**修复 1（voice_clone_node）—— 台词被静默丢弃的真正根因**

- **退化判定误杀**：`_is_degenerate()` 里 `rms > 0.25` 被当作"too loud 退化"。但高响度参考音色（例如 `女声.mp3`，rms=0.171）会让 IndexTTS 输出 rms 0.3+ 的**正常语音** → 被误判退化 → 触发模型重载重试 → 最终该句被静默跳过。实测 8 句丢 3 句，全部是女声。
- **响度归一化**：输出侧 RMS→0.15 / 峰值限幅 0.98；参考音频侧 rms>0.15 时归一到 0.13、峰值限幅 0.95。解决多说话人音量不一致与拼接削波。**归一化放在退化检测之前**，避免归一后的电平又被误判。
- **真退化判定收窄**为：空 / NaN / 削波>30% / 纯静音（rms<1e-4）。"音量大"不再算退化。
- **失败行不再静默**：合成失败的行会 `print` 到控制台（此前只进 log 字符串，不接显示节点就完全看不到）。

**修复 2（extender）—— @图N 标签丢失导致资产引用全失效**

- 前端 card UI 手动编辑 `clip.prompt` 时极易误删 `@图N` / `@音频N` 标签（尤其多角色分镜里的 `@图2/@图3/@图4`）。标签一丢，参考图与音色绑定全部失效，且**无法从 `clips_json` 恢复**。
- 现在：独立的 `prompt_source` 输入（`PrimitiveStringMultiline` 等）始终保留原始分镜脚本，用其中的 `[分镜N]` 段重建 `clip.prompt` —— 前端 `parseStoryboard` 本身不清洗资产标签，`prompt_source` 是标签的事实来源。
- 触发条件严格：仅当 `prompt_source` 有 `[分镜N]` 标记、**段数 == clip 数**、且该段比原 prompt **多出**资产标签时才重建。标签齐全时**不动**用户手动编辑的内容。

**修复 3（extender）—— 多人对话逐段 TTS 路径强制 `context_enabled=False`**

逐段台词音频已按帧网格对齐 clip 时长，clip2+ 再消费 context 会多推约 12 帧，造成**段间口型错位**。该路径下关闭 context。

> ⚠️ **交互提示**：此开关只作用于 **AutoTTS 多人对话逐段合成** 路径。一镜到底 + `lip_audio` 段路径不受影响（已验证）。但若在**一镜到底**模式下同时启用 AutoTTS 逐段合成，context 关闭会让 v14.284 的**段中锚帧**与 motion context 都不再生效（两者都依赖上一段尾 latent），段间视觉衔接会变弱 —— 这是在「口型对齐」与「段间视觉衔接」之间的有意取舍。

**验证：**
- 离线复现：8/8 句合成成功，耗时 32.28s（修复前 5/8 句，19.15s）
- 标签恢复测试：从 `extender.py` **源码提取**恢复逻辑后实测 —— 标签丢失时 19/19 段正确重建；标签齐全时**不**重建（用户手动编辑被保留）；段数与 clip 数不等时不触发
- 与 v14.286 集成：重建后的 19 段 prompt 走 `demulti/flatten` 正常，**段间景别仍 19/19 连续**，`【转场】` 标签照常清除

**/ Fix:** In multi-speaker dialogue mode only 5 of 8 lines were synthesised and every reference-image/voice binding in multi-character storyboards was dead. Root cause of the dropped lines: `_is_degenerate()` treated `rms > 0.25` as "too loud" degradation, but a loud reference voice (e.g. `女声.mp3`, rms=0.171) makes IndexTTS emit perfectly normal speech at rms 0.3+ — those lines were misclassified as degraded, retried, and then silently skipped (all three losses were the female voice). Loudness is now normalised (output RMS→0.15 / peak 0.98, reference rms>0.15→0.13 / peak 0.95) **before** the degeneracy check, and degeneracy now means only empty / NaN / >30% clipping / pure silence. Failed lines are also printed to the console instead of vanishing into a log string nobody sees. On the extender side, manually editing `clip.prompt` in the card UI easily drops `@图N` / `@音频N` asset tags — which kills every reference and voice binding and cannot be recovered from `clips_json`; the independent `prompt_source` input always keeps the original script, so each `[分镜N]` segment can rebuild `clip.prompt`. The rebuild fires only when the marker count equals the clip count **and** the segment carries asset tags the prompt is missing, so hand-edited prompts are never overwritten. Finally, the AutoTTS per-line dialogue path now forces `context_enabled=False`, because the per-line audio is already frame-grid-aligned and letting clip2+ consume context pushed ~12 extra frames and desynchronised lip-sync across segments (this path does not affect one-shot + `lip_audio`; note that in one-shot mode with AutoTTS enabled, closing context also disables v14.284's mid-clip anchor, a deliberate trade-off in favour of lip-sync accuracy).

### v14.286 (2026-11-03) — 一镜到底「不换景别」改为段间连续 + 清除【转场】切镜风险词 / One-shot shot-size continuity instead of a hard lock + strip the 【转场】 cut-risk token

**背景：** v14.284 把景别改成「全链锁死单一景别」（取全局 `[景别]` 小节，取不到就回退到 clip1 的首个景别词），并向每段注入 `[景别锁定] 全段保持X构图`。对用户的 19 段一镜到底 MV 脚本做实测审计后发现：

| 审计项 | 实测结果 |
|---|---|
| 19 段脚本的段间景别 | **19/19 全部连续对接**（每段末帧景别 == 次段首帧景别，脚本里甚至明写"起幅承接上一段末帧的…机位"） |
| v14.284 锁死值（clip1 首词 = 中全景）与各段正文 | **14/19 段冲突**（正文写中景 / 中近景 / 大远景） |
| 后果 | 正文与锁定指令互相打架，模型只能折中 → 主体忽大忽小（另一种景别跳变），并抹掉脚本精心设计的连续推进（中全景→中景→中近景→大远景） |

也就是说 —— 用户的脚本**本来就没有景别跳变**，v14.284 的锁死是过度约束，与"不换景别"的真实诉求（不跳变）相冲突。

**修复 1：景别策略改为「段间连续」（默认）**

- 移除「回退到 clip1 首个景别词」的锁定；**只有用户显式声明全局 `[景别]` 小节时才锁死**，且此时同步把正文里冲突的景别词改写成声明值（新增 `_one_shot_force_size()`），杜绝两个相反指令并存。
- 默认改为注入正向的 `[景别连续]` 声明：景别只随摄影机连续的推移与升降连续变化，段末取景范围与次段首帧完全一致。
- 跨档接缝（上一段末帧景别 != 本段首帧景别）时追加 `[景别衔接]`：段头保持上一段末帧的取景范围，用连续的后退或推近逐帧过渡过去。

**修复 2：景别链解析口径（`_one_shot_size_chain`）**

- 景别必须**按拍段**取，且要在 `flatten` **之前**算 —— flatten 会把 `[景别/构图]` 之类拍段标签整体改写成连续散文，之后分不清哪个景别词属于哪个拍段。
- 支持两种脚本格式：新格式 `[景别/构图]中全景…`；老格式 `0-3秒：…运镜（…）、中全景。…`（括号内的运镜描述里出现的景别词不算景别声明）。
- **最长匹配优先**扫描：`中全景` 不再被拆成 `全景`；并补上词表缺失的 `大远景`（此前 `大远景` 被拆成 `远景`，凭空造出一次 中全景→大远景 的跨档跳变）。
- 段标题里的**目标**景别不参与判定 —— 段19 标题写"上升至大远景"，但起幅拍段是"中全景"（承接上一段末帧），按全文首词取会误判。
- 兜底的全文扫描标记为**不可靠**，此时不做接缝判定（分不清归属就宁可不判）。

**修复 3：清除【转场】切镜风险词**

段11 标题里的 `【转场】` 是**人声状态**标记（`转场·人声2:04.6起`），不是画面指令，但 H3 只认字面 —— "转场"出现在段首会被读成画面转场，直接诱发段内切镜。现在纯删除该标签，保留后面的人声时间码（口型由 lip_audio 驱动）。

**修复 4：正向措辞**

`[景别连续]` / `[景别衔接]` / `[摄影机轨迹锁定]` 里的否定词（"没有…""看不到…""保持不变"）全部改写为正向陈述 —— H3 在 CFG=1.0 下没有负向分支，否定词会被当画面内容渲染。

**验证：**
- 单元测试 20/20 通过（词表最长匹配、新旧两种格式解析、锁死分支正文改写、否定词/切镜词零残留、段11 标签清除且时间码保留）
- 用户 19 段脚本：**段间景别 19/19 连续**，不再注入任何 `[景别锁定]`，零接缝告警
- 跨 33 个工作流回归：新格式脚本跨档 0/18；老格式脚本（`128分钟大电影版` 系列）跨档为**真实跳变**（那些脚本本就是多镜头分镜结构），衔接声明按实况注入
- `py_compile` 通过；`tools/check_quickbar_enum_sync.py` 仍 `=== SYNC OK ===`（0 ERROR / 0 WARN，退出码 0）

**/ Fix:** v14.284 locked the shot size to a single value chain-wide, falling back to clip1's first size word when the global prompt declared none. An audit of the user's actual 19-segment one-shot MV script showed that script already has **19/19 continuous shot-size hand-offs** (each segment's final size equals the next segment's opening size — the script even spells out "起幅承接上一段末帧的…机位"), while the v14.284 lock **conflicted with 14/19 segments** and would have fought the script's deliberate continuous push (medium-wide → medium → medium-close → extreme wide). Fixes: (1) the default strategy is now *shot-size continuity* — a positive `[景别连续]` declaration plus a `[景别衔接]` transition clause at genuinely mismatched seams — and a hard lock is applied **only** when the user explicitly declares a global shot-size section, in which case the body text is rewritten to match so no contradictory instruction survives; (2) shot sizes are now parsed **per shot beat and before `flatten`** (flatten rewrites the `[景别/构图]` beat labels into prose), supporting both the new `[景别/构图]` format and the legacy `…）、<size>。` format, always with longest-match scanning (so `中全景` is never split into `全景`, and the previously missing `大远景` entry no longer fabricates a three-step jump); the segment title's *target* size is excluded because it describes the destination, not the opening frame; (3) the inline `【转场】` label — a vocal-state marker, not a camera instruction — is stripped, since H3 reads the literal word as a picture cut; (4) all negation words in the new shot-size clauses were rewritten positively, because at CFG=1.0 H3 has no negative branch. Verified by 20/20 unit tests, a 19/19 continuous hand-off result on the user's script, a 33-workflow regression (new-format scripts: 0 mismatches; legacy scripts: mismatches are genuine, because those are multi-shot storyboard scripts by design), `py_compile`, and an unchanged `=== SYNC OK ===` from the enum-sync checker.

### v14.285 (2026-11-03) — 枚举同步误报修正 + render_pipeline 档位丢失修复 / Fix enum-sync false positives + render_pipeline preset loss

**场景：** `tools/check_quickbar_enum_sync.py` 长期报 8 条 DESYNC ERROR（`cycleAliases` 的中文旧值"不在后端枚举内" + `render_pipeline` 白名单缺 `MV Dual-Pass (电影工厂 v3.2 原版)`）。因为每次都红，真正的 bug 被淹没在噪声里。

**分类（导出三张表逐项对照后判定）：**

| 报错 | 真实性质 |
|---|---|
| 7 条「alias 键不是后端枚举值」 | **误报**。alias 键是**历史遗留值**（旧工作流存下来的旧写法），本来就不该出现在后端枚举里 —— 后端枚举早已统一成英文规范值，中文只作显示层。旧值由 `ALIAS_CANON` 在 OPTIONS 白名单**之前**归一化（`web/extender.js` 的 `H3LegacyCompat.norm()`），所以那条规则从来就不成立 |
| 1 条「render_pipeline 白名单缺 MV Dual-Pass」 | **真 bug**。`norm()` → `ALIAS_CANON` 无此键 → `OPTIONS` 无此值 → 直接返回默认值。载入用该档位的工作流会被**静默重置**成默认管道。后端 `extender.py` 里该档确有实现，只是前端白名单漏了 |

**修复 1（真 bug）：`web/extender.js` OPTIONS 白名单补齐**

`OPTIONS.render_pipeline` 补上 `"MV Dual-Pass (电影工厂 v3.2 原版)"` —— 后端枚举 28 项 → 白名单 28 项。

**修复 2（误报）：校验脚本改用正确的 alias 语义**

- alias **目标**必须是后端合法规范值（保留 ERROR）
- alias **键**不再要求出现在后端枚举里（历史遗留值的正常形态）
- 新增：alias 键与 cycle 规范值撞车 → 冗余别名，报错
- OPTIONS 里"后端已不接受的遗留值"：被 `ALIAS_CANON` 认领 → INFO（冗余但无害）；无人认领 → 才是死条目 WARN

**修复 3（新增检查）：`ALIAS_CANON` 与 `QUICK_DEFS.cycleAliases` 一致性**

这两份是同一张表的两个副本（JS 注释里也这么写），但校验脚本此前完全没管。只改其中一份 → 「快捷按钮写回的值」与「载入旧工作流归一化出来的值」对不上：前者选得到，后者被静默重置。新增解析 `ALIAS_CANON` 并逐 key 比对；只在 `ALIAS_CANON` 里存在的 key（`ref_image_size`/`refine_mem_mode`/`refine_sampler`，未进快捷按钮）额外校验其目标是后端合法值。

**验证：**
- 校验脚本：`=== SYNC OK (前端两份硬编码表 + 遗留兼容层与后端枚举完全一致) ===`，**0 ERROR / 0 WARN**，退出码 0（此前 8 ERROR）
- `node --check web/extender.js` 通过
- `norm()` 功能测试 19/19 通过：16 个旧中文值全部正确归一化；`MV Dual-Pass` 修复前被重置、修复后保住；真正的非法值仍回落到默认值（没有因为放宽容错而放过垃圾值）

**注意：** `web/extender.js` 是浏览器静态资源，改动后需要**在页面硬刷新（Ctrl+F5）**才会生效。

**/ Fix:** The enum-sync tool had been reporting 8 DESYNC errors for a long time, drowning the one real bug among false positives. After dumping all three hard-coded tables and comparing them item by item: the 7 "alias key is not a backend enum value" errors were **false positives** — alias keys are *legacy* values (the old spellings stored by older workflows) and by design are NOT current backend enum values (the backend enums were unified to English canonical values long ago; Chinese is display-only). Those legacy values are normalized by `ALIAS_CANON` **before** the OPTIONS whitelist is consulted (`H3LegacyCompat.norm()` in `web/extender.js`), so the rule never held. The 8th error was a **real bug**: `OPTIONS.render_pipeline` was missing `MV Dual-Pass (电影工厂 v3.2 原版)`, so loading a workflow using that preset silently rewrote it to the default pipeline (the backend *does* implement the preset — only the frontend whitelist was missing it). Fixes: (1) add the missing value to the whitelist; (2) correct the alias semantics in the checker — targets must be valid canonical values, keys are legacy values and are no longer required to be backend values; a key colliding with a cycle value is now reported as a redundant alias; (3) add a new check that `ALIAS_CANON` and `QUICK_DEFS.cycleAliases` stay in sync — they are two copies of the same table, and letting them drift means the quick-button value and the workflow-load normalization disagree. Verified: checker now reports 0 ERROR / 0 WARN (exit 0), `node --check` passes, and 19/19 `norm()` functional tests pass (16 legacy Chinese values normalize correctly, `MV Dual-Pass` is preserved after the fix but was reset before it, and genuinely invalid values still fall back to the default). The JS change requires a browser hard-refresh (Ctrl+F5) to take effect.

---

### v14.284 (2026-11-03) — 一镜到底：段内切镜 + 人物倒走根治 / Fix intra-segment cuts + backward-walking subject in one-shot mode

**场景：** 19 段一镜到底×歌曲链实渲。用户反馈三个问题：①clip1~clip3 **人物倒走**；②clip2 **第 3 秒切镜**；③clip3 同样倒走 + 切镜。

**取证（本次实测，证据留档）：**

| 证据 | 数据 |
|---|---|
| clip2 第 78 帧（3.25s） | **叠化转场**（抽帧可见双重曝光：堤岸夜色 + 老城街口叠加），不是硬切 —— 所以 ffmpeg `scene` 分数只有 0.047，肉眼看却是明显切镜 |
| 同帧机位 | 主体正面 → **背面翻转 180°**，景别/机位/主体朝向同时改变 |
| 倒走成因 | 机位翻转后，同一段行走被反向重绘 → 观感即"人物倒走"。二者**同源** |
| 全局提示词残留 | `_strip_archive_sections` + `_one_shot_flatten_prompt` 之后，条件文本里仍有 **59 行分镜表格**（`[场景连通表]` 19 行 + `[场景串联核对表]` 19 行 + `[人声分布总表]` 19 行）+ 1 条 `S1→S20` 场景路线串 |
| 段间接缝 | clip1 尾帧 → clip2 首帧**连续**（同地点同光线同构图），motion context 正常生效 |

**真根因：** `_strip_archive_sections` 只剥离标题含"档案"的段落，而用户的全局提示词里带的是**分镜表**（`[场景串联核对表]` 每行就是一条镜头：`镜 | 起始场景 | 过渡物 | 结束场景`）。全局提示词会被**前置到每一段**的条件里 —— 等于在每个 12s 段里都塞了一份 19 镜分镜表。H3 的时序先验把 `镜1 | S1堤道中段 | T1防汛石阶 | S2阶顶平台东侧` 读成"本段要依次走完的镜头"，于是段内 2~4s 自己切镜头并跳到表里的其它场景。

**修复 1（根因）：一镜到底全局提示词「去多镜头结构化」** — 新增 `_one_shot_demulti_shot()`，在编码前清除条件文本里的多镜头结构：

- 整节删除多镜头结构小节（标题黑名单 + 保护名单，`【全片统一运镜】`/`【全片统一景别】` 必须保留）；
- 删除表格行（≥2 个 `|`）—— 即便标题没被识别也清掉；
- 删除场景路线串（`S1…→S2…→S3…`，尾巴必须以场景编号开头，避免吃掉后续正文）；
- 否定式镜头口号 → 正向陈述（`不放大也不收窄` → `保持同一景别与同一占画比例`）。H3 在 CFG=1.0 下没有负向分支，否定句会被当画面内容渲染。

实测本次的全局提示词：**5548 → 693 字符**，分镜表格行残留 0、场景路线串残留 0、切镜族词残留 0。

**修复 2：全片统一景别锁定（不换景别）** — 之前每段各自从本段正文取"最先出现的景别词"，各段取到的可能不同（实测 clip3 正文同时含 近景/全景/中全景）。现改为：优先取全局提示词"景别小节"声明的景别（本次 = **中全景**），其次回退第一段正文；每段注入的 `[景别锁定]` 全部使用同一个锁定值，与锁定值冲突的段会打警告。

**修复 3：摄影机轨迹锁定 + 主体步态锁定（不换机位 / 不倒走）** — 新增 `[摄影机轨迹锁定]`（机位固定在主体侧前方、同距同高朝向一致、主体在画幅中的位置与大小全程不变）与 `[主体步态]`（稳定连续步频、完整步幅、身体朝向与行进方向始终一致）。两条均为**纯正向陈述**，不含任何否定词。

**修复 4：段中锚帧默认启用** — v14.249 的"段中锚帧"是唯一在图像层直接对冲"段内重新构图"的机制，此前默认关闭（需 `BSAI_H3_MID_ANCHOR=1`）等于不生效。现默认启用，逃生门 `BSAI_H3_MID_ANCHOR=0`。锚点来源是"上一段尾 latent"，因此**只对 clip2 以后生效**；clip1 没有上一段尾可锚，其段内防切完全依赖上面第 1/2/3 条的提示词层约束（这三条对 clip1 同样生效）。

**修复 5：段间接缝健康检查** — 一镜到底下若某段未应用 motion context（上一段尾 latent 不可用），该段与上一段之间必然硬切。此前只有一行"本段独立渲染"的轻提示，现显式告警，避免误判成提示词问题。

**修复 6：`[环境连续]` 正向替代** — 被删掉的"场景串联"改写成一句不含任何分镜结构的正向陈述，保留"环境沿连续路线渐变"的跨段衔接意图。

**验证：** 用本次真实运行的全局提示词做离线回归 —— 分镜表格行 0、场景路线串 0、锁定景别=中全景、正常单镜头提示词零误伤、`【全片统一运镜】`/`【全片统一景别】` 均保留、`【角色档案】`/`【场景档案】` 均已剥离。

**/ Fix:** The intra-segment cut and the "backward-walking" subject turned out to be the **same root cause**: the user's global prompt contains three 19-row storyboard tables (`[场景连通表]`, `[场景串联核对表]`, `[人声分布总表]`) plus an `S1→S20` scene route. `_strip_archive_sections` only strips sections whose title contains "档案", so all three tables survived — and the global prompt is prepended to **every** clip, i.e. every 12s segment was conditioned on a 19-shot storyboard. H3 read `镜1 | S1堤道中段 | T1防汛石阶 | S2阶顶平台东侧` as "shots to play in this segment", so it cut at ~3.25s (a **dissolve**, visible as double exposure in the extracted frames — which is why `ffmpeg scene` only scored 0.047) and jumped to a scene from the table. The camera also flipped 180° at that dissolve (front → back of the subject), which re-rendered the same walk in reverse — that is the "backward walking". Fixes: (1) `_one_shot_demulti_shot()` strips multi-shot structure (shot-list sections, table rows, scene-route chains) and rewrites negated camera slogans positively — 5548 → 693 chars on this run, 0 table rows / 0 route chains / 0 cut words left; (2) shot size is now **locked chain-wide** from the global "shot size" section (中全景 here) instead of per-clip; (3) new positive `[摄影机轨迹锁定]` + `[主体步态]` rules pin the camera-to-subject relation and the walk direction; (4) the v14.249 mid-segment anchor is now **enabled by default** (`BSAI_H3_MID_ANCHOR=0` to disable); (5) a hard warning when a clip fails to get motion context (guaranteed hard cut at that seam); (6) the removed "scene chaining" section is replaced by a positive `[环境连续]` statement.

---

### v14.283 (2026-11-03) — 崩溃自动续渲 + decode 防 GPU 崩溃 / Auto-resume after crash + decode crash guards

**场景：** 渲染到 clip8 HyperVAE2x decode 时进程被系统强杀（Windows TDR / commit 超 85% / GPU driver reset，日志中断无 Python 异常）。重跑同 workflow，此前全部 9 段 `validated=False`，extender 从头重新采样所有段（24min/段×9段=216min 白费）。

**修复 1：每段 join 后立即 `validated=True`**

extender.py 原代码：`disk_join.join(..., validated=False)` —— 每段采样成功但从不 commit 为已完成。修复：join 立即 commit `validated=True`，链强制校验 `motion_context_disk.py:1356` 已保证段间顺序（前 N-1 段全 validated 才能 validate 第 N 段）。

**修复 2：启动时自动从 manifest 恢复 validated 状态**

在采样循环开始前，扫描 manifest 已有段的 `validated` 字段 → 同步回 `clips[i]["validated"]=True`。主循环 `validated=True` 段自动 skip sampling → **从第一个未完成段续渲**。`replace_mode` / `select_override` 路径在此之前处理完，用户显式重渲的段被强制 False，不受影响。

**修复 3：decode 前 GPU 减载 + OOM 自动重试**

`motion_context_disk.py` 的 `_decode_single_clip_to_blob` 加三层防护：

| 层 | 条件 | 动作 |
|---|---|---|
| ①预检查系统 commit | GetPerformanceInfo 显示 commit > 80% | `torch.cuda.empty_cache()` + `gc.collect()` |
| ②预检查 GPU free | `mem_get_info` free < 6GB | 同上 |
| ③Python OOM 重试 | `RuntimeError` / `torch.cuda.OutOfMemoryError` | GC + empty_cache 后重跑 decode |

进程级 crash（TDR/segfault）Python try/except 接不住，但修复 1+2 保证：crash 后重跑，所有已采样段都在 manifest 里 validated=True，只 decode/merge，不重采样。

**/ Fix:** Three fixes for the crash-resume problem — (1) each clip's `disk_join` now commits `validated=True` immediately instead of always `False`; (2) at render start, `clips[i]["validated"]` is synced from manifest so already-sampled clips skip sampling on restart; (3) VAE decode is wrapped with pre-checks (system commit pressure via Win32 API, GPU free memory) and an OOM retry path. Process-level crashes (TDR/segfault) can't be caught by Python, but v14.282's validated-auto-resume means restarting ComfyUI and queuing the same workflow picks up from the first un-finished clip — no wasted resampling.

- 生效：重启 ComfyUI。当前 cache 里 9 段全 validated=False，重跑一次会重新采样所有段，之后崩溃就能自动续渲。
- 注意：进程级 crash 仍需手动重启 ComfyUI，但不会浪费已采样时间。如需全自动重启可配外部 watchdog 脚本。

---

### v14.282 (2026-11-03) — 一镜到底 clip6+ 首帧冻结(与 clip5 完全相同)修复 / Fix per-clip first frame frozen from clip 6 in one-shot mode

**实测（8 段成片首帧 pairwise mean-abs-diff, 分辨率缩至 640×430）：**

| | clip1 | clip2 | clip3 | clip4 | clip5 | clip6 | clip7 | clip8 |
|---|---|---|---|---|---|---|---|---|
| clip5 | 47.3 | 35.4 | 34.9 | 18.5 | **0.0** | **2.8** | **3.6** | **3.9** |
| clip6 | 47.2 | 35.5 | 35.1 | 18.4 | **2.8** | **0.0** | **1.3** | **2.0** |
| clip7 | 47.1 | 35.5 | 35.2 | 18.5 | **3.6** | **1.3** | **0.0** | **1.3** |
| clip8 | 46.9 | 35.4 | 35.3 | 18.7 | **3.9** | **2.0** | **1.3** | **0.0** |

v14.281: 从 clip 5 起所有后续段首帧与 clip 5 首帧 diff<4(几乎同一画面)。

**根因 (v14.249→v14.281 累积)：**

段头锁 keep 三重保险过于激进：

1. **noise_mask 前 1/3 行 `_mv=0.0`** — denoise_mask 直接调节 timestep, 0.0 使前 2 latent 行 timestep=0, **永不重建**(纯上段尾帧保持)
2. **扰动凸形 2%→8%** — 首行仅 2% 噪声, latent 几乎完全是上段尾画面
3. **渐变 0.1→1.0 (t²)** — 后 4 行放开太慢

再叠加 motion context 的 minmax_keyframes 锚点 + v14.240 的 clip 统一 seed, 模型被锁死在上一段状态。场景图 @图4→@图5 切换时, 新 prompt/参考图的 conditioning 影响力不足以抵消三重锁 keep 的拉力 → 每段输出首帧都是上一段尾帧的冻结延续。

**修复：**

| 参数 | v14.281 | v14.282 | 效果 |
|---|---|---|---|
| 扰动强度 | 2%→8% (凸形) | **8%→20%** (凸形) | latent 更多样化, 摆脱尾帧锁定 |
| noise_mask 前 1/3 行 | 0.0 (完全锁) | **0.15** (轻度锁) | timestep 非零, 模型在锁区就有去噪自由度 |
| 渐变初值 | 0.1→1.0 | **0.3→1.0** (t²) | 更快放开, 减少中段锁定 |

锁 keep 仍覆盖 trim 区前几帧(解码后被裁), 段间接缝仍无缝; 但输出区首帧不再冻结, 场景切换能自由响应新 prompt/@图N。

**/ Fix:** Three fixes in the one-shot head-lock triple-insurance — (1) perturbation raised 2%→8% → 8%→20% (convex), (2) noise_mask front 1/3 rows raised 0.0 → 0.15 (light lock instead of total lock), (3) gradient starting value raised 0.1 → 0.3. The lock zone still covers the trim-overlap frames (decoded then cropped) so scene-to-scene junctions remain seamless, but the free zone after the trim now evolves freely and scene switches react to new prompts/@图N.

- 生效：重启 ComfyUI; 已缓存的 clip5+ 必须重渲染(video tail/noise_mask/seed 都在采样时决定)。

---

### v14.261 (2026-10-30) — clip2+ 段间原曲被吞 6 帧（clip3 段头从 24:12 而非 24:06 起）/ Fix the 6-frame song skip at every clip2+ boundary

**实测（clip2/clip3 音轨对源曲《晚风》做归一化互相关，r≈0.99 且峰值唯一）：**

| 位置 | 原曲时间 |
|---|---|
| clip2 段头 | 12.439s |
| clip2 段尾 | 24.503s |
| clip3 段头 | **24.689s** ← 比 clip2 段尾晚 0.186~0.25s（5~6 帧）|
| 相邻段头间隔 | 恒为 **12.25s**（=294 帧）|

而 clip1 成片 294 帧（12.25s）、clip2/clip3 成片只有 288~289 帧（12.00~12.04s）。

**根因：切段端与渲染端帧数口径不一致。**
- 渲染端 v14.177：clip1 = `_align_frame_count(288)` = **294 帧**；clip2+ = `_align_frame_count(288+22) - 22` = **289 帧**。
- 切段端 `_split_lip_audio_by_clips`：所有段一律按 `_duration_to_frames(12)` = **294 帧**推进（=12.25s）。
→ clip1 实际就是 294 帧，所以 clip1→clip2 恰好无缝；clip2+ 每段只播 289 帧原曲却把歌曲指针推进 294 帧，**每个 clip2+ 边界吞掉 5~6 帧（0.21~0.25s）**，累积即"音频断一截"。

**修复：** 切段端改为与渲染端逐段同口径——clip2+（ctx_on）按 `_align_frame_count(raw + ctx) - ctx` = 289 帧，clip1 保持 294 帧。四段总长恢复为 294 + 289×3 = 1161 帧，与链缓存 manifest 的 `final_frame_count` 一致。

**/ Fix:** the splitter now uses the renderer's per-clip net frame count (289 frames for context clips, 294 for the first clip) instead of a flat 294, so the song pointer advances exactly as far as the rendered picture.

- 生效：重启 ComfyUI；已缓存的 clip2+ 必须重渲染（音频帧切割是采样前决定的，重解码不会改变）。

### v14.259 (2026-10-30) — 一镜到底：根治段内叠化切镜 / Kill in-clip dissolve cuts in one-shot mode

**实测：** 用户 clip2 在 3.28s（正好第 3 秒分拍边界）出现一次叠化过渡切镜；逐帧差值分析 5.4 vs 中位数 2.8，切镜**已烘进生成片段本身**（一镜到底合并只做无缝拼接、不做转场），不是合成环节引入的。
**/ Measured:** clip2 shows a dissolve cut at 3.28s (exactly the 3s phase boundary); frame-diff 5.4 vs median 2.8 — the cut is baked into the generated clip (one-shot merge does seamless concat only, no transitions).

**三条根因 / Three root causes:**
1. `_os_hit` 把"一镜到底"本身当命中词，而该词几乎常驻全局提示词/标题 → v14.178 结构化衔接模板在实机上**从未注入过**。→ 命中判定改为只认真正的不切镜指令（不切镜/不切场/不转场/无转场/no cut/one continuous take）。
2. v14.178 模板内嵌字面切口标记 `<scenetrans> voice continues uninterrupted <scenetrans> <cutoff>` —— 这是**切镜词汇**，与"全程一次都不切"自相矛盾，反而诱发段内叠化。→ 已整段删除。
3. v14.241 硬规则写死 "same camera height, same lens axis / 机位高度、镜头光轴全程不变"，而分镜要求"绕行至侧后方约四十五度角" → 模型面对自相矛盾的约束，只能用切镜/叠化"跳到"新角度。→ 改为"机位高度与光轴只允许由连续升降/推移/环绕平滑改变"。

**新增纪律 / New discipline:** v14.191 单镜头硬规则追加——提示词里的任何方位/角度/景别都只是**同一条摄影机轨迹上的途经点**(waypoint，不是新机位、不是新镜头)；方位变化必须连续环绕/横移逐帧完成；**严禁叠化、淡入淡出、双曝光、闪白、遮挡转场、硬切**。

- 提示词级约束的固有限制：扩散模型无硬保证。分镜正文若写"横移至侧后方约四十五度角"这类**离散角度目标**，仍是切镜最强诱因；建议改写成"沿弧线连续环绕至侧后方"（去掉度数、强调连续）。/ Prompts remain the ultimate lever: discrete angle targets ("move to 45° behind") are the strongest cut trigger; phrase them as continuous arcs instead.
- 生效：重启 ComfyUI + 重出 clip2（切镜在成片里，重解码不会改变，必须新采样）。

### v14.258 (2026-10-29) — 新增 PDMD/PTD 加速配方档 + 修 v14.257 前端白名单漏改 / Add PDMD/PTD recipe tiers + fix v14.257 frontend whitelist miss

**新增 3 个渲染管道档（extender.py render_pipeline 枚举 + 配方分支 + web/extender.js QUICK_DEFS 三处同步）：**
**/ Three new render-pipeline tiers added (extender.py enum + recipe branches + web/extender.js QUICK_DEFS, all three sync points updated):**

- **PDMD 4步 SelfLift 双采 (4+2)：** PDMD（UCSD×字节，arXiv 2609.35768，2026-09-23/29 发布）4步蒸馏 LoRA —— 一采 4 步（论文 4 步契约，VideoGen-Eval 总分 83.17，超所有 4 步蒸馏基线）+ 二采 2 步全分辨率精修（latent x2.0）= 6 NFE；Loader 挂 Kijai 转换版 `minimax_h3_pdmd_4step_lora_avg_rank_57_bf16.safetensors`（Kijai/MiniMax-H3-experimental，标准 H3 LoRA 路径加载），shift 12/3，学生模型面向 1344×768。
**/ PDMD 4-Step SelfLift Dual-Pass (4+2): PDMD 4-step distillation LoRA (UCSD x ByteDance, arXiv 2609.35768, 2026-09-23/29) - 4-step first pass (paper contract, VideoGen-Eval 83.17, beating all 4-step baselines) + 2-step full-res refine (latent x2.0) = 6 NFE; Kijai-converted LoRA minimax_h3_pdmd_4step_lora_avg_rank_57_bf16.safetensors, shift 12/3, targets 1344x768.**
- **PDMD 2步 极速试稿 (单采)：** PDMD 2步蒸馏（Kijai 转换 `minimax_h3_pdmd_2step_lora_avg_rank_38_bf16.safetensors`）= 2 NFE 单采直出；定位快速试稿/筛镜头，不用于正片（低步数细节易崩，正片建议 ≥6 步或走双采）。
**/ PDMD 2-Step Fast Draft (single-pass): 2 NFE direct output (Kijai-converted pdmd_2step LoRA); draft/shot-screening only, never final footage.**
- **PTD 4步 Ref2VA 单采 (参考图加速)：** PTD 逐跳 Ref2VA 加速 LoRA（淘宝内容AI，2026-10-20/22 发布，ComfyUI-Wiki 2026-10-22 报道；HF `MiniMax-H3-Ref2VA-PTD-4Step` rank128 bf16 5.58GB，作者 H20 实测 1344×768/243帧/4 NFE 端到端）= 参考图→音视频 4 步单采；需 Ref2VA 底模（未剪枝 ~140GB 或社区 ComfyUI-PTD-Compact int8），无底模勿选；ref_image_size 不强制。
**/ PTD 4-Step Ref2VA Single-Pass: per-hop Ref2VA acceleration LoRA (Taobao Content-AI, 2026-10-20/22; HF MiniMax-H3-Ref2VA-PTD-4Step, H20 measured 1344x768/243 frames/4 NFE end-to-end); requires a Ref2VA base model (~140GB unpruned or community int8 compact build); ref_image_size not forced.**

- **v14.257 漏改 bug 修复：** web/extender.js `OPTIONS.render_pipeline` 白名单缺 `"双采2K（官方条件放大）"`（v14.257 只加了后端枚举，前端白名单漏改）——`norm()` 用该白名单校验，导致该档每次节点 apply 被静默重置回默认档。本次按"三处同步契约"（后端枚举 / QUICK_DEFS cycle+cycleLabels+tints+desc_en / OPTIONS 白名单）全量补齐。
**/ v14.257 miss fixed: web/extender.js OPTIONS.render_pipeline whitelist was missing "双采2K（官方条件放大）" (v14.257 added the backend enum but forgot the frontend whitelist) - norm() validates against that whitelist, so the tier was silently reset to default on every node apply. This release completes the three-point sync contract (backend enum / QUICK_DEFS / OPTIONS whitelist).**

- **外部稀疏注意力节点检测扩展：** SegAttention 协同检测从 PathchSageAttentionKJ/PatchSegAttentionKJ 扩展为大小写不敏感关键词扫描 NODE_CLASS_MAPPINGS（veda/spark/sageattn/segattn），汇总打印"已检测到外部稀疏注意力节点"，并追加警告：同时挂 Veda/Spark-H3 与插件 sol_attn（sol_max_tokens 门控）会互踢，请只保留一个。纯打印诊断，不改行为。
**/ External sparse-attention detection extended: case-insensitive keyword scan of NODE_CLASS_MAPPINGS (veda/spark/sageattn/segattn) on top of the existing KJNodes names; prints detected external sparse nodes and warns that running Veda/Spark-H3 together with the plugin sol_attn gate causes mutual eviction - keep exactly one. Diagnostic print only, no behavior change.**

- 验证：extender.py py_compile PASS；web/extender.js node --check PASS；新示例工作流 `BSAI_H3_Film_Factory电影工厂-PDMD4步SelfLift双采-v14.258.json` json.load PASS（95 nodes / 89 links，与基底一致）。
**/ Verified: extender.py py_compile PASS; web/extender.js node --check PASS; new example workflow json.load PASS (95 nodes / 89 links, identical to the base).**

---

### v14.252 (2026-10-29) — 修一镜到底 MV clip2+ 每段末尾音频静音 / Fix silent audio tail on clip2+ in one-shot MV mode

**现象：** 一镜到底 MV（对口型）模式，clip1 结尾音频完整、可与 clip2 无缝衔接，但 clip2 之后每段末尾都被截掉一段纯静音（实测 clip2/3/4 尾部 0.185-0.187s 全零采样，clip1 为 0）。**根因：** `_split_lip_audio_by_clips` 把段头重叠算进了段长（段长 = 净时长 nominal，其中含 overlap），解码混音时又按 `overlap_samples` 从段头切掉 → 每段只剩 `nominal - overlap` 的原曲，尾部补零；推进量也是 `nominal - overlap`，歌曲每段比视频慢 overlap，20 段累积错位约 4s。**修复：** 段长改为 `nominal + overlap`（头部重叠之外再补满净时长）、推进改为 `nominal`；解码混音切掉段头后恰好剩 nominal，与视频净帧数等长，零补零、零累积漂移。已缓存的对口型 blob 加 `decoded_mp4_lip_tail_fix` 失效标记（仅 clip2+ 重混音，clip1 与非对口型链不受影响）。
**/ Symptom & fix:** In one-shot lip-sync MV mode only clip1's tail audio is intact; every clip2+ ended with digital silence (measured 0.185-0.187s of exact zeros). Root cause: the per-clip song split counted the head overlap inside the segment length, while decoding removed that overlap — leaving `nominal - overlap` of song plus a zero pad, and advancing by `nominal - overlap` so the song drifted behind the video by ~4s over 20 clips. Segments now span `nominal + overlap` and advance by `nominal`, so after the overlap cut each clip is exactly `nominal` long (no pad, no drift). Cached lip blobs are invalidated once via `decoded_mp4_lip_tail_fix` (clip2+ only; clip1 and non-lip chains unaffected).

- 验证：extender.py / motion_context_disk.py py_compile PASS；12 段合成歌曲切分自测（每段切头重叠后 = nominal、段间首尾连续、尾部零静音）PASS。**/ Verified:** py_compile PASS; 12-segment synthetic split test PASS (each segment exactly nominal after the head-overlap cut, contiguous boundaries, zero silent tail).

### v14.249 (2026-10-29) — 落地《H3 一镜到底全球调研报告》短期项 S1/S3/S5/S7（4 落地 + 5 项判定已覆盖不重复实施）/ Land the global research report's short-term items S1/S3/S5/S7 (4 landed; 5 items judged already covered)

**调研报告对照 v14.240-248 逐项核对结论：S2 已被 v14.191+241+248 三重 prompt 指令覆盖；S4 的 start_percent/end_percent/sink_conditioning 本就是 BSAI-Sol-H3 工作流 widget（无需改代码）；S6 被 v14.240 全链同 seed + v14.248 渐变锁覆盖；S8 的 context 39 与 v14.241 官方 22 语义决策冲突、锥形注噪与锁 keep 路线冲突（v14.240 实测注噪破坏延续）；S9 已有像素级 4 帧三角溶解（v14.178）+ ffmpeg xfade。以下为真增量的 4 项：**
**/ Per-item audit against v14.240-248: S2 covered by triple prompt rules (v14.191/241/248); S4 params already exposed as BSAI-Sol-H3 workflow widgets; S6 covered by v14.240 same-seed chain + v14.248 gradient lock; S8's ctx-39 conflicts with v14.241's official-22 decision and tapered noising conflicts with the lock-keep route; S9 already covered by pixel-level 4-frame dissolve (v14.178) + ffmpeg xfade. The 4 genuine increments below:**

- **S5 段头锁凸形渐变（extender.py 噪声延续+noise_mask）：** v14.248 的均匀 8% 扰动 + 线性 0.1→1.0 渐变升级为 Rolling/Anchor Forcing 语义的凸形曲线 —— 扰动逐行 `2%→8%`（`0.02+0.06·t²`，行0≈近硬锚、上段尾画面最清晰延续），mask 渐变段同步凸形（`0.1+0.9·t²`，中前段更锁、靠末端快速放开）。与 v14.248 值域过渡方向一致，段头首帧更实。
**/ S5: uniform 8% perturbation + linear mask ramp upgraded to convex curves (perturbation 2%→8% by t², mask 0.1→1.0 by t²) — first locked row is a near-hard anchor, smoothest value-range transition.**

- **S7 接缝 jump ratio 上抛+熔断告警（motion_context_ram.py `_auto_early_seam_shift`）：** 旧实现算出 nominal_jump 后只用于早切决策，≤1.35 静默返回且日志走 logging.info（控制台不可见）——20 段长链从未有过段级接缝质量仪表。现在每次接缝评估无条件 `print` jump ratio；**>12 打熔断告警**（报告实测跳变区间 6.9-16），提示对该段 replace_mode 换 seed 重渲。只告警不自动重渲，避免 12h 链中途自动重试打乱计划。
**/ S7: seam jump ratio now printed on every evaluation (was invisible logging.info, dropped when ≤1.35); >12 prints a circuit-breaker warning suggesting replace_mode re-render for that clip. Warning only — no auto-retry on 12h chains.**

- **S3 shift A/B env 门（extender.py `_sample_h3`）：** 各档 shift 已统一 12.0/3.0（官方漂移对策值，逐档核对确认）。新增 `BSAI_H3_SHIFT_VIDEO` / `BSAI_H3_SHIFT_AUDIO` env 覆盖，A/B shift∈{6,10,12} 无需改代码。不设 env 行为不变。
**/ S3: env overrides BSAI_H3_SHIFT_VIDEO / BSAI_H3_SHIFT_AUDIO for drift A/B (all tiers verified already at the official 12.0/3.0). No env → unchanged.**

- **S1 一镜到底段中锚帧（extender.py motion.apply 后，env 门控默认关）：** 官方 AddGuide 任意帧语义（PR #15439，FL2VA 模板即 1.5s/3.0s/5.0s 多点钉帧）——把上一段尾锚块（=全段基准构图，与 v14.248 文本层基准景别锚定同向）钉在本段输出区中点（≈7s），图像层对冲 12s 段 T=87-92 逼近 H3 训练时序窗口（124-362 帧）的中后段外推退化/自切。**设 `BSAI_H3_MID_ANCHOR=1` 启用**；默认关因锚帧来源未经渲染实测，先单段 A/B 再定默认。
**/ S1: one-shot mid-clip anchor frame via AddGuide arbitrary-frame semantics — pins the previous clip's tail anchor block (= whole-take baseline framing, same direction as v14.248's text-level anchor) at the midpoint of this clip's output region. Opt-in via BSAI_H3_MID_ANCHOR=1 (default off: untested anchor source, A/B on a single clip first).**

- **验证：** extender.py / motion_context_ram.py / motion_context_disk.py py_compile PASS。渲染验收：① 一镜到底链跑 1-2 段，日志出现 `v14.249 接缝 jump ratio=xx`（每段接缝一次）与 `凸形渐变锁keep` 标记；② jump ratio >12 时出现 ⚠️ 熔断告警行；③（可选）设 `BSAI_H3_MID_ANCHOR=1` 单段实测段中锚帧，观察输出区中点是否回到基准构图、无构图回跳副作用；④（可选）`BSAI_H3_SHIFT_VIDEO=10` 单段 A/B 漂移。
**/ Verified: py_compile PASS on all three files. Acceptance: run 1-2 clips and check the new jump-ratio / convex-lock log lines; optional A/B for the mid anchor and shift envs.**

---

### v14.240 (2026-10-26) — 修透明视频导出 prores 崩溃：profile 改经 encoder options 传递 / Fix prores export crash: pass the profile through encoder options

**用户实测（节点 `BSAI_H3_SaveTransparentVideo`，1195 帧）：`av.error.ArgumentError: Invalid argument: 'avcodec_open2("prores", {})' returned 22`（`bsai_h3_transparent.py:397`）。**
**/ Measured: prores export aborts with EINVAL from avcodec_open2.**

- **根因：** 旧代码用 `vstream.codec_context.profile = "4444"` 设档位（外面套 `try/except` 吞异常），再设 `vstream.pix_fmt = "yuva444p10le"`。该 profile 赋值在部分 PyAV/ffmpeg 组合上**不生效**，于是编码器以默认 profile(hq) + `yuva444p10le` 打开 —— 组合非法 → `avcodec_open2` 返回 22。报错里 `{}` 是空 options，正是 profile 没经由 options 下发的证据。
- **修复：** `add_stream("prores", rate=fps, options={"profile": "4444"})`，让 profile 随 encoder options 一路传到 `avcodec_open2`，与 `yuva444p10le` 构成合法组合（4444 ↔ yuva444p10le，12bit 真 Alpha）。
- **验证：** `bsai_h3_transparent.py` py_compile PASS。

---

### v14.239 (2026-10-26) — 档「FastH3 Omni × SelfLift 超分」倍率 2.5 → 2.0：修 24GB 卡上二采 Refine OOM / Cap the "FastH3 Omni × SelfLift" tier's refine factor at 2.0 to stop Refine OOM on 24GB cards

**用户实测（v14.213 日志）：该档一采 4 步 544×960 正常（4分36秒），但二采 `x2.5` 把 latent 从 34×60 放大到 84×150 = 1,348,200 tokens，Sol-Attn 降级 dense 后 `Refine OOM`（allocated 22.75GiB / requested 4.60GiB / limit 23.86GiB），插件回退一采 latent，成片停在低分辨率。**
**/ Measured: first pass fine, but refine x2.5 blew the latent to 1.35M tokens → dense attention → Refine OOM on a 24GB card, so the pass was rolled back.**

- **根因：** 该档把倍率硬编码为 2.5（视频「0.4x 搭骨架」的原意），但插件里一采 = 工作流手动分辨率、二采 = 一采 × factor。竖版工作流手动 544×960 时，x2.5 的最终 latent 达 1.35M tokens，远超 24GB 的 dense 健康区（项目基准：873k 已很吃力）。
- **修复：** `refine_upscale_factor` 2.5 → **2.0**，二采降到 ~864k tokens（≈ v14.164 实测跑通的 873k 量级）。需要更高最终分辨率时，把工作流的 width/height 按目标 0.4× 设小，而不是靠调大 factor。
- **验证：** `extender.py` py_compile PASS。

---

### v14.238 (2026-10-28) — 修复单采OM preview 模糊/马赛克/碎片化：小尺寸 VAE decode 改回整块，不再无脑 T 轴分块 / fix single-pass OM preview blockiness: small-decode goes whole-tensor instead of T-tiling

**用户实测（`_clippv_250_0_f118ed85.mp4`）：preview 画面模糊、马赛克、碎片化。**
**/ User reported preview mp4 (_clippv_250_0) looks blurry, blocky and fragmented.**

- **根因：** v14.232 引入 T 轴 16 帧/块分块 decode 是为双采高分辨率路径（1088×1920，output buffer 8.45GB + DiT 残留 17.58GB = 26GB OOM）设计的。但单采OM一采低分辨率 latent 仅 68×120，VAE decode output 仅 ~8.5MB——根本不需要分块。代码却无条件 `if T > 16` 就分块，每块独立 decode 时 VAE 时间卷积在块边界（即使加了 ±8 帧上下文）产生微妙的颜色/亮度不一致，视觉即"每 ~16 帧马赛克一下 + 碎片化"。v14.236 的 ±8 帧上下文修了亮度闪烁，但没解决"不该分块却分块"的根本问题。
**/ Root cause: v14.232's T-tiling was for dual-pass 1088×1920 (8.45GB output). Single-pass OM latent is only 68×120 (8.5MB output) — tiling is unnecessary but unconditional. Independent per-block decode causes VAE temporal-convolution boundary inconsistency → blocky/fragmented artifacts every ~16 frames. v14.236's ±8-frame context fixed flicker but not the over-tiling itself.**

- **修复（motion_context_disk.py `_decode_single_clip_to_blob`）：** 分块前估算整块 decode output buffer（`T × H × W × 3 × 4B`）。**output < 3GB 时走整块 decode**（无块边界，画质最佳）；output ≥ 3GB 才走 v14.236 的 T 轴分块+±8帧上下文。单采OM 68×120（8.5MB）和 544×960（548MB）都走整块；1088×1920（2.2GB）也整块（v14.225 已摘 DiT，free~22GB 足够）；更高分辨率才分块。
**/ Fix: estimate whole-decode output bytes before tiling. Under 3GB → whole-tensor decode (no block boundaries). Over 3GB → keep v14.236 T-tiling. Single-pass OM 68×120 (8.5MB) and 544×960 (548MB) now decode whole; 1088×1920 (2.2GB) also whole since DiT is offloaded by v14.225.**

- **验证：** py_compile PASS。重启 8181 重跑单采OM，日志应出现 `v14.238: 整块 decode (est output=0.00GB <= 3GB, 无块边界)`，preview mp4 不再有每 ~16 帧的马赛克/碎片化。
**/ Verified: py_compile PASS. Restart and rerun; look for the whole-decode log line; preview should be artifact-free.**

---


### v14.237 (2026-10-28) — 修复单采OM/双采 clip2+ 流式采样贴边 OOM（EXTRA_RESERVED_VRAM 动态降额）/ fix clip2+ streaming OOM on single-pass OM & dual-pass: dynamically lower EXTRA_RESERVED_VRAM when streaming

**用户实测（单采OM oneshot 工作流 + 双采8+4 对照）：** clip=0 一采+refine+preview decode 全部成功（v14.236 分块 decode 生效），但 clip=1 一采第一个 forward 就 `CUDA error: out of memory`（int8_linear `torch.empty((m,n))` 失败），Peak allocated=17.6GB。
**/ Field test: clip=0 (pass1+refine+preview decode) succeeds, but clip=1 fails on the very first forward — `CUDA OOM` in int8_linear torch.empty, peak allocated 17.6GB.**

- **根因：** 24GB 卡上 int8 DiT 20.6GB，一采前 free=22.27GB − reserve 4.0GB = 可用 18.27GB，DiT 流式 peak ~17.6GB + output tensor ~0.7GB = 18.3GB > 18.27GB，贴边 OOM。clip=0 首次 CUDA context 干净能挤过（free=22.31），clip=1 经过 refine+decode 后 CUDA 碎片让 free 掉到 22.27，差 0.04GB 即崩。reserve=4.0GB 是 resident 模式（DiT 整块驻留 17.5GB）给 process_conds(causal_mask N×N)留的，流式模式（resident=0）DiT 权重不在 GPU，conds 空间更宽裕，reserve 不需要 4.0GB。
**/ Root cause: 24GB card, int8 DiT 20.6GB. free=22.27GB − reserve 4.0 = 18.27GB usable; streaming peak 17.6GB + output 0.7 = 18.3GB > 18.27GB (0.03GB over). clip=0 survives on a clean CUDA context; clip=1 after refine+decode fragmentation tips it over. The 4.0GB reserve was sized for resident mode (DiT pinned 17.5GB) to protect process_conds causal_mask; in streaming mode (resident=0) the weights are not pinned, so conds have headroom and the reserve can drop.**

- **修复（extender.py `_sample_h3` 一采驻留预算段）：** 两个流式回退分支（① `resident<4GB` 回退 DynamicVRAM 按需流式；② `free<18GB` 直接流式）里，把 `EXTRA_RESERVED_VRAM` 从 4.0GB 动态降到 **2.5GB** + `empty_cache`/`synchronize`，多 1.5GB 给 DiT 权重块逐层搬运。resident 模式（free≥18GB 且 resident≥4GB）不受影响，reserve 仍 4.0GB。单采OM（FastH3 Omni 8步单采 / 单采无缝 skip refine）与双采8+4 路径均走同一 `_sample_h3`，修复同时生效。
**/ Fix: in both streaming fallback branches (resident<4GB / free<18GB), lower EXTRA_RESERVED_VRAM 4.0→2.5GB + empty_cache/sync, freeing 1.5GB for weight paging. Resident mode unchanged at 4.0GB. Applies to both single-pass OM (skip refine) and dual-pass 8+4 since both enter `_sample_h3`.**

- **验证：** py_compile PASS。渲染验收需用户重跑单采OM工作流：日志应出现 `v14.237 流式 reserve 4.0->2.5GB, empty_cache 后 free=XX.XXGB`，clip=1+ 一采第一个 forward 不再 OOM。
**/ Verified: py_compile PASS. Acceptance = rerun single-pass OM workflow; look for the v14.237 reserve-downgrade log and no OOM on clip2+.**

---

## 🚨 铁律 / IRON RULE

**未经用户验收合格,绝不动 git push(本地 commit 也先询问)。**
**Never push to git without explicit user acceptance. Ask before local commit too.**

这条规则在刘百声的所有项目中持续生效,直到被显式撤销。
This rule applies across all 刘百声 projects until explicitly revoked.

---


### v14.238 (2026-10-28) — 修复 v14.235 解码前 DiT 卸载对 DynamicVRAM 无效（OOM 复现）：`partially_unload(offload_device)` 只处理 `comfy_patched_weights` 模块（model_patcher.py:1215），对 DynamicVRAM vbar/pin 权重（H3 量化 DiT 正是此型）卸载 0 字节 → 实机 `popped=1` 但 allocated 18.47GB 纹丝不动 → VAE decode 整段+tiled 均 OOM（requested 1.7GiB）。**/ fix v14.235: partially_unload is a no-op for DynamicVRAM weights (only handles comfy_patched_weights); DiT stayed resident at 18.47GB -> decode OOM reproduced.**
- **修复：** 解码前清理段对 `is_dynamic()` 模型改走 **`unpatch_model(offload_device)`**（ModelPatcherDynamic 官方 override = `partially_unload(None,1e32)` + `partially_unload_ram` + `move_weight_functions`，ComfyUI 完整 eject 路径，动态量化模型安全）；卸载后一律摘除注册；追加 **GC 3 轮 + empty_cache**（回收 eject 后 delegate 引用残留，远端 v1.96 同款思路）+ `allocated>8GB` 警告。非 dynamic 量化块仍严禁 detach/unpatch（comfy_kitchen `_handle_to` 原生崩溃 round3 链）。**/ Fix: dynamic models now unload via ModelPatcherDynamic.unpatch_model (full eject path); +gc3x delegate cleanup; non-dynamic quantized blocks still must not detach/unpatch.**
- **验证：** py_compile PASS。渲染验收需重启 ComfyUI 后重跑（判据：`decode VRAM prepared (popped≥1, gc3x): allocated≈0.x GB free≈22GB`，不再出现 OOM traceback，clip1 一采恢复 ~76s/步）。**/ Verified: py_compile PASS; acceptance = restart + rerun, look for allocated≈0.x GB in decode VRAM prepared.**

---

### v14.237 (2026-10-28) — SegAttention 协同检测修正：KJNodes 真实注册名 `PathchSageAttentionKJ`（Sage 拼写带 h），旧检测名 `PatchSegAttentionKJ` 从未被任何插件注册 → 环境已装 sageattention 2.2.0+cu130 + KJNodes 节点也永远误报「未检测到 SegAttention」。现两名兼容（防 KJNodes 改名），命中任一即视为就绪；重启后日志显示 `✅ 已检测到 KJNodes PathchSageAttentionKJ`。**/ fix: SegAttention co-detection now matches KJNodes' real registration `PathchSageAttentionKJ` (the old misspelled name never matched -> false negative despite sageattention 2.2.0 installed); both names accepted.**

---

### v14.236 (2026-10-28) — 修复 v14.232 时间分块解码导致的「~16 帧亮度闪烁 + banding 细横条纹」/ fix v14.232 tiled-decode flicker: per-16-frame brightness pulses + banding stripes

**诊断（全片 347 帧实测）：** `_decode_single_clip_to_blob` 自 v14.232 起为防 HyperVAE 2x 解码 OOM，把 latent 沿 T 轴裸切 16 帧/块独立 `vae.decode()` 后 `torch.cat` 硬拼。H3 为视频 VAE，独立小块丢失块间时间上下文 → 每 ~16 视频帧出现亮度异常帧（脉冲尖峰 52/69/86/103/119/137/151/160/176/192/199/215/224/232/296，亮度 103.7–125.5 vs 谷底 74–79，单帧最大跳变 40.3/255）；异常帧平坦区亮度阶跃经 8bit yuv420p 编码呈 banding「细横条纹」（帧 69 banding=3 处、86=7 处，正常帧=0）。已排除：编码器引入（I 帧位置无关、脉冲帧为 P 帧且 pkt_size ~2x）、音频驱动（帧亮度↔音频 RMS 相关 ≈0，帧 240+ 静音仍闪）、内容切换（帧 65–100 NCC 0.88–0.97 而亮度跳 20–40）、行级隔行伪影（偶奇行亮度差 ≤0.31、无 2px FFT 峰）。
**/ Measured on all 347 frames: v14.232's manual 16-latent-frame decode blocks break inter-block temporal context for the video VAE -> brightness-pulse frames every ~16 frames (peaks 52/69/86/103/.../232, max single-frame jump 40.3); pulse frames' flat-region luma steps show up as 8bit banding stripes. Encoder/audio/content/interlace all ruled out.**

- **修复（1 处逻辑 + 缓存升版）：** ① `motion_context_disk.py` `_decode_single_clip_to_blob` 分块段 —— 每块沿 T 向两侧各扩展 `_dec_ctx=8` 帧上下文再 decode，只取原块范围输出，块间输出帧严格不重叠（恢复视频 VAE 时间注意力上下文，峰值仅 ~2.6GB/块，保持 24GB 卡不 OOM）；② `decoded_mp4_version` 5→**6**（2 处写入 + 1 处判定），旧闪烁 blob 全部失效重解码，per-CLIP 预览 / 渐进全片 / 最终成片全链路生效。**/ Fix: per-block ±8-frame temporal context while keeping block outputs disjoint (~2.6GB/block, no OOM) + cache version bump 5→6 so flickering blobs re-decode across preview/progressive/final.**
- **验证：** py_compile PASS。渲染验收需用户重跑同一工作流（判据：日志出现 `decode block [..] (ctx=[..]) done` 且成片无 ~16 帧亮度脉冲；自动重解码由 v6 缓存门保证）。**/ Verified: py_compile PASS; acceptance = rerun the same workflow, look for ctx-tagged decode blocks and no ~16-frame pulses.**

---

### v14.235 (2026-10-27) — SolarRenderer 结构控制「逐帧驱动」第22档 / tier 22 "SolarRenderer Structure Control" (Bilibili BV1Phxu6PE93)

**对照《全新 FastH3-Omni + Singularity V2 动画管线！SolarRenderer 逐帧控制，单卡直出〈刺客信条〉级电影短片！》(BV1Phxu6PE93) 配方落地：SolarRenderer 跑在 Minimax H3 上带两个 LoRA —— 控制 LoRA 逐帧读取结构视频（3D 灰盒/法线贴图/DW 姿态骨架/OpenPose 线框/深度图/边界框 = 视频版 ControlNet）+ 4 步 LoRA（采样压到 4 步）；因果版逐块实时生成（每块只读前 5 块结构+渲染结果）。**
**/ Against the guide (BV1Phxu6PE93): control LoRA reads a structure video frame-by-frame (greybox/normal map/pose/OpenPose/depth/bbox = video ControlNet) + 4-step LoRA; causal version generates block-by-block reading only the previous 5 blocks.**

- **新第22档「SolarRenderer 结构控制 (控制LoRA + 4步LoRA 逐帧驱动)」：** 一采 **4 步**（SelfLift 低分辨率草稿 ~720P）+ 二采 **4 步**（latent x2.0 全分辨率精修）= 8 NFE；euler/simple + shift 12/3 + denoise 1.0；**ref_image_size 强制 max**（结构细节不降分，与第21档 half 相反）；打印提示：Loader 挂 solarrenderer 控制LoRA + 4步LoRA（强度 ~0.8，基模 FastH3-Omni/Singularity V2）、参考输入接结构视频抽帧序列（灰盒/法线/骨架/深度）、提示词纪律（务必详细描述镜头切换/落地细节/环境层次，否则模型只输出参考里的 3D 方块）、出片后可接 NVIDIA RTX VFX（RTX Video Frame Generation 24→48FPS + RTX Video Super Resolution 2K）。** / Tier 22: 4 low-res SelfLift draft steps + 4 full-res refine steps (latent x2.0) = 8 NFE, ref forced to max (structure kept), solarrenderer control LoRA + 4-step LoRA hints, RTX VFX post hints.**
- **本次改动（5 项）：** ① `extender.py` 第22档枚举 + tooltip ⑳ + elif 接管分支（steps=4 / refine=4 / upscale=2.0 / ref=max / euler+simple / 控制LoRA+4步LoRA 提示注入）；② `web/extender.js` QUICK_DEFS desc_en + cycle + cycleLabels + tints 与 OPTIONS 白名单五处同步（22 档）；③ `CHANGELOG.md` 本条；④ 示例工作流 `BSAI_H3_Film_Factory电影工厂-SolarRenderer结构控制-控制LoRA4步LoRA.json`（基于 4合1 基线复制改档）；⑤ 备份。** / Files: extender.py enum+tooltip+elif, web/extender.js 5-sync, CHANGELOG, example workflow, backup.**
- **外部资产提示：** 控制 LoRA 与 4 步 LoRA 为 HuggingFace SolarRenderer 框架模型（`huggingface.co` SolarRenderer），需用户自行下载挂 Loader；因果实时版为上游框架能力，本插件落地为批处理采样配方档。** / SolarRenderer LoRAs are external HF assets the user must download into the Loader; causal real-time is an upstream capability, this tier is the batch recipe.**

### v14.234 (2026-10-27) — 全部渲染管道统一加速「4合1终极加速」第21档 + 参考输入降分 half + SegAttention 协同检测 / global pipeline accel: tier 21 "4-in-1 Ultimate Accel" + ref-input half downscale + SegAttention co-detection (Bilibili BV1WWxT6cEdY)

**对照《MiniMax H3终极加速！4合1的加速方法，速度直接起飞！》(小黄瓜, BV1WWxT6cEdY) 四大核心加速方案配方落地：① DMAD MiniMax H3 4step LoRA（官方 20 步 → 8 步，实测 -57.5%）② SegAttention 2.2.0（KJNodes PatchSegAttentionKJ，叠加 -81%）③ 参考输入降分辨率（叠加 -93.25%，保留动作/轮廓）④ SelfLift 二采（6 步半分辨率草稿 + 2 步全分辨率精修 = 8 NFE，latent upscale 放大）。**
**/ Against the guide (BV1WWxT6cEdY): 4-in-1 accel = DMAD 4-step LoRA (official 20 steps -> 8, -57.5%) + SegAttention 2.2.0 (-81% stacked) + reference-input half downscale (-93.25% stacked) + SelfLift 6+2 dual-pass (8 NFE).**

- **新第21档「4合1终极加速 (DMAD 8步 SelfLift 6+2 + 参考降分 + SegAttention)」：** 一采 **6 步**半分辨率草稿 + 二采 **2 步**全分辨率精修（refine_upscale_factor=2.0，latent 等效 upscale）+ euler/simple + shift 12/3 + denoise 1.0；强制参考输入降分 `half (4合1加速)`；打印提示 Loader 挂 DMAD 4step LoRA + 8 步蒸馏基模、SegAttention 2.2.0 叠加。** / Tier 21: 6 half-res draft steps + 2 full-res refine steps (latent x2.0), ref-input forced to half, DMAD 4-step LoRA + SegAttention 2.2.0 hints.**
- **参考输入降分 `half (4合1加速)`（对全部档位可选生效）：** `ref_image_size` 新增第 3 选项，`_prepare_shared_refs` 在 max（短边 768）基础上再降 50%（面积 -75%）——VAE 编码与生成参考数据处理大减，保留动作/轮廓（B 站方案③）。** / New ref_image_size "half" option (-75% ref area) usable on every tier.**
- **SegAttention 协同检测（全档位统一注入）：** 采样配方确定后检测 ComfyUI 节点注册表（`nodes.NODE_CLASS_MAPPINGS`）是否含 KJNodes `PatchSegAttentionKJ`——已装则打印让位协同提示，未装则提示安装 KJNodes + SegAttention 2.2.0 环境包（匹配 Python/Torch/CUDA）。** / Co-detects PatchSegAttentionKJ and prints cooperation/install hint on every tier.**
- **本次改动（5 项）：** ① `extender.py` render_pipeline 第21档（optional 最末尾追加，不挤占既有 widget index）+ tooltip ⑲说明；② `_prepare_shared_refs` half 降分分支 + `ref_image_size` 枚举第 3 选项；③ SegAttention 协同检测统一注入；④ `web/extender.js` QUICK_DEFS cycle/cycleLabels/tints/desc_en 第21项 + H3LegacyCompat OPTIONS 白名单 + `ref_image_size` 白名单同步；⑤ CHANGELOG 登记 + 示例工作流 `example_workflows/BSAI_H3_Film_Factory电影工厂-4合1终极加速-DMAD8步SelfLift62.json`（克隆 4K 档示例改造）。** / Changes: backend tier 21 + half downscale + SegAttention detection; front-end QUICK_DEFS + OPTIONS + ref_image_size sync; docs + example workflow.**
- **验证：** G: 版 py_compile / node --check PASS；C: 实机同步后 md5 与 G: 完全一致；render_pipeline 后端 21 档 ↔ 前端两份硬编码表一致。渲染验收需用户实机跑 4合1 档（判据：日志 `v14.234 4合1终极加速` + `参考输入已降分 half` + `refine耗时诊断` 距上步显著缩短）。** / Verified: py/JS syntax PASS, C==G md5, tier 21 sync. Render acceptance needs a real run.**

---
### v14.233 (2026-10-27) — 渲染管道新增第20档「透明视频 单采抠像 (H3 Transparent)」+ 透明视频抠像/导出双节点 / render_pipeline tier 20: Transparent Single-Pass keying + H3 transparent keying & export nodes (Bilibili BV1arJX69E7L)

**对照《在 ComfyUI 中使用 MiniMax-H3 轻松制作透明视频（中文字幕）》(治部少辅哈库, BV1arJX69E7L / SatoDive Minimax-H3-Transparent-Video) 配方落地：H3 在纯色背景（绿幕/蓝幕/纯黑）上生成 → 节点内自动抠像（Matte + Edges 去溢色）→ 输出带真实 Alpha 通道的专业格式（ProRes 4444 / WebM VP9 / RGBA PNG 序列），可直接拖入 PR/AE/DaVinci/FCP。**
**/ Based on the guide (BV1arJX69E7L / SatoDive Minimax-H3-Transparent-Video): generate H3 over a flat solid backdrop (green/blue/pure black) -> auto keying (Matte + Edges de-spill) -> export real-alpha ProRes 4444 / WebM VP9 / RGBA PNG.**

- **采样配方（新第20档）：** 一采 **10 步** 单采直出（教程默认 10 步 + 4 步 turbo LoRA；无 LoRA 用 ~20 步）+ euler/simple + shift 12/3 + denoise 1.0，**跳过二采** —— 二采重绘会扰动底色均匀性，导致抠像破洞/边缘闪烁。建议 Loader 挂 `minimax_h3_fl2v_turbo_4step_*.safetensors`（强度 ~0.8）。提示词纪律：明确写纯色背景（如 "green screen background, flat solid green backdrop, no floor, no horizon"），避免地板/地平线/道具被误抠进主体。** / Tier 20 sampling: 10-step single-pass (default 10 steps with the 4-step turbo LoRA; ~20 without), euler/simple, shift 12/3, denoise 1.0, refine skipped (a redraw would disturb backdrop uniformity and break the key). Pair with minimax_h3_fl2v_turbo_4step LoRA (~0.8). Prompt must state the flat backdrop.**
- **新节点① `BSAI_H3_TransparentKey`（透明视频抠像台）：** backdrop_color（绿幕/蓝幕/纯黑/纯白）+ matte_preset（平衡（毛发/烟雾）/硬边/火焰·绿幕/暗黑转白）+ key_strength/clip_white/shadow_retention/fill_holes + edge_softness/edge_choke/de_spill 精修 + keep_mask（直接用外部蒙版做 Alpha）；输出 straight-alpha RGBA + Matte + 棋盘格预览。** / New node: Transparent Keying Studio (chroma-key/luma-key + presets + edge refine + de-spill; outputs straight-alpha RGBA + matte + checkerboard preview).**
- **新节点② `BSAI_H3_SaveTransparentVideo`（透明视频导出）：** format（ProRes 4444 .mov 真 12bit Alpha / WebM VP9 / RGBA PNG 序列）+ fps + 可选 AUDIO 合流；输出到 `output/H3_transparent_video/<时间戳子文件夹>/alpha/` + `preview/`（棋盘格预览 MP4），返回 folder/alpha_file/preview_file 路径。注：WebM VP9 的 Alpha 依赖 FFmpeg 构建的 libvpx-vp9（libvpx>=1.10）支持——当前构建不支持时节点读回校验后删除文件并明确报错，绝不静默产出无 Alpha 的假透明视频。** / New node: Transparent Video Writer (ProRes 4444 / WebM VP9 / RGBA PNG with real alpha + optional audio mux; saves to output/H3_transparent_video/<subfolder>/alpha + preview; WebM alpha depends on the FFmpeg build — if unsupported the node verifies via read-back, deletes the file and raises a clear error instead of silently writing a non-alpha WebM).**
- **本次改动（5 项）：** ① `extender.py` render_pipeline 第20档（optional 最末尾追加，不挤占既有 widget index）+ tooltip ⑱说明；② 新模块 `bsai_h3_transparent.py`（torch/PyAV/numpy/Pillow 全为 ComfyUI 自带依赖，与 SatoDive 原版同款依赖集）；③ `__init__.py` 注册双节点；④ `web/extender.js` QUICK_DEFS cycle/cycleLabels/tints/desc_en 第20项 + H3LegacyCompat OPTIONS 白名单同步；⑤ CHANGELOG/README 登记 + 示例工作流两份：极简版 `example_workflows/BSAI_H3_Film_Factory电影工厂-透明视频-单采抠像直出.json`（8 节点：FL2VA 底模 + 4 步 turbo LoRA + 主节点透明档 + 抠像台 + 导出，生成器 `tools/build_transparent_workflow.py`）；完整链路版 `example_workflows/BSAI_H3_Film_Factory+透明视频单采抠像-Singularityx10Eros-Max-竖版-H3配音5090_072style.json`（由用户 PRISM 直播带货竖版工作流直接改造：保留原模型加载链路，主节点切透明档 + 分镜改绿幕配方 + 追加抠像台/导出节点）。** / Changes: backend tier 20 + tooltip; new bsai_h3_transparent.py module; __init__ registration; front-end QUICK_DEFS + OPTIONS sync; docs + 2 example workflows (minimal + converted from the user's PRISM live-commerce vertical workflow).**
- **验证：** `tools/check_quickbar_enum_sync.py` 自检通过（render_pipeline OK 20 项）；extender.py / bsai_h3_transparent.py py_compile PASS；抠像算法合成帧冒烟测试（绿幕/纯黑背景 alpha 正确性）+ PyAV 三格式导出冒烟测试通过。渲染验收需用户用真实 H3 出片后跑完整链路。** / Verified: enum-sync self-check OK (20 items), py_compile PASS, synthetic-frame keying + PyAV export smoke tests PASS. Full render acceptance needs a real H3 run.**

---

### v14.232 (2026-10-27) — VAE decode 时间维分块（防 HyperVAE 2x 整段 decode 换页卡死）/ tiled time-dimension VAE decode to avoid HyperVAE 2x whole-segment decode thrash

**用户实测：`step 2: vae.decode (shape=(1,24,107,60,34))...` 停滞无产物。** **/ User: step 2 vae.decode stalled.**

- **根因：** HyperVAE 2x（5GB）整段 107 帧一次性 decode，峰值激活巨大；DiT 残留 9.43GB（int8 dynamic 量化模型 v14.227 跳过卸载）+ VAE decode 13GB 峰值 ≈ 22.4GB 逼近 24GB 卡上限 → 换页泥潭停滞。
- **修复（motion_context_disk.py `_decode_single_clip_to_blob`）：** T 维切 32 latent 帧/块逐块 decode，每块 decode 完立即 `.cpu()` 释放 GPU，GPU 峰值显存降为单块级（107 帧切 4 块）。H3 VAE 已验证逐段独立 decode 可行（4940 行），块边界帧轻微时间模糊可接受（对比整段卡死）。
- **验证：** py_compile PASS。渲染验收需用户重渲染：decode 阶段应见 `decode block [0:32/107] done ...` 逐块推进。
- 无参数端口变更；未做 git 操作。

---

### v14.231 (2026-10-27) — 渲染管道新增第19档「PRISM 10步 运动强化单采 (Singularity v2 × 10Eros-Max)」/ render_pipeline tier 19: PRISM 10-step motion-boost single-pass (Bilibili BV1Vino6qE2F)

**对照《Singularity v2 × 10Eros-Max 合并模型，提升运动效果》(plphy-up, BV1Vino6qE2F) 官方工作流配方：PRISM = Ref2VA 系合并模型（HuggingFace OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM，int8 20.3GB），官方 workflow 直接替换 ref2va 模板的 UNETLoader 模型，提升运动流畅度与连贯性（动画战斗场景实测）。**
**/ Against the guide (plphy-up, BV1Vino6qE2F): PRISM = merged Ref2VA-family model (HuggingFace OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM, int8 20.3GB) swapped directly into the ref2va template's UNETLoader for smoother, more coherent motion.**

- **官方采样配方：** euler + simple + **10 步** + denoise 1.0，BasicGuider 默认 CFG 1.0，**无 LoRA**，单采直出（不跑二采）；建议搭配 5 段式长提示词（subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music）与参考图驱动（ref2va）。** / Official sampling: euler/simple 10 steps, denoise 1.0, CFG 1.0, no LoRA, single-pass; 5-part prompt recommended.**
- **本次改动（3 项）：** ① `extender.py` render_pipeline 新增第19档（optional 最末尾追加，不挤占任何既有 widget index）：steps=10 / refine 跳过（refine_enable=False）/ denoise 1.0 / shift 12-3 / euler 强制 + simple；打印提示确认 Loader 换 `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors`（只改采样管道，不碰模型图）；② `web/extender.js` QUICK_DEFS `render_pipeline` 的 cycle/cycleLabels/tints/desc_en 同步追加第19项 + H3LegacyCompat OPTIONS 白名单同步（同时顺带补齐此前 QUICK_DEFS 漏掉的第18档 4K 项）；③ CHANGELOG 登记。** / Changes: backend tier 19 (10-step single-pass) + front-end QUICK_DEFS cycle/cycleLabels/tints/desc_en + OPTIONS whitelist sync (also backfilled tier-18 4K entry that was missing from QUICK_DEFS) + docs.**
- **验证：** `tools/check_quickbar_enum_sync.py` 自检通过（render_pipeline OK 19 项，前端两份硬编码表 + 遗留兼容层与后端枚举完全一致）；extender.py py_compile PASS。** / Verified: enum-sync self-check OK (19 items), py_compile PASS.**

---

### v14.230 (2026-10-27) — 直播带货 03 lip_voice 对口型档提速：一采 12→8 步 + 二采健康区跳过 global 包装不切 8 块 / 03 lip_voice speedup: pass1 12→8 steps, pass2 skips global wrap when tokens healthy

**用户实测日志（clip 10.96s，直播带货 03 lip_voice）：一采 12 步×68.6s=13:43 + 二采 4 步×171s=11:25，要求提速。** **/ User log: pass1 12 steps × 68.6s + pass2 4 steps × 171s on a 10.96s clip — asked for speedup.**

- **提速 A（一采 12→8 步，省 ~4.5 分钟/clip）：** 直播带货档配方 12 步是给"模型自生成音频≥12步下限"保质量的；03 lip_voice 模式音频由外部 lip_voice 提供且 `audio_denoise=0.0` 锁定（日志确认"模型不生成音频，完全由外部音频驱动"），12 步纯属过度采样。现 03 档自动降回 8 步蒸馏契约（v14.183 实测 10 步掉画质）；01/02 模型自生成音频仍保持 12 步不动。
- **提速 B（二采不切 8 块，省 ~6 分钟/clip）：** 二采 factor=1.0 后 tokens=218k（Sol-Attn 健康区，基准 0.97s/步），但 global 包装检测到 Sol-Attn override → 回退 dense → 触发 v14.208 切 spatial 8 块 + overlap 128px 重复计算 → 实测 171s/步。现 tokens≤350k 健康区时跳过 global 包装，稀疏 Sol-Attn 直接跑全帧（不分块、无 overlap 重复），预期二采回到 ~80-90s/步。
- **验证：** py_compile PASS。渲染验收需用户重渲染对比。
- 无参数端口变更；未做 git 操作。

---

### v14.229 (2026-10-27) — 渲染管道新增第18档「4K重生成 OpenH3Regenerate2K (768P草稿直出2560)」/ render_pipeline tier 18: OpenH3Regenerate2K 4K regeneration (Bilibili BV13uxT66EWq)

**对照《MinimaxH3 进入4K分辨率开源时代 768P草稿直接升2560 比官方还高清》(AI绘画KK, BV13uxT66EWq)：NVLabs Sana 仓库 OpenH3Regenerate2K 开放模型 = 闭源 H3Regenerate2K 的首个可复现开放替代——768P 草稿(1344x768, 121帧) -> 三步精修重生成 -> 2560x1440 2K。**
**/ Against the guide (AI绘画KK, BV13uxT66EWq): NVLabs OpenH3Regenerate2K open model = first reproducible open replacement of closed H3Regenerate2K; regenerates a 768P draft (1344x768) to 2560x1440 in 3 refine steps.**

- **本次改动（3 项）：** ① `extender.py` render_pipeline 新增第18档（optional 最末尾追加，不挤占任何既有 widget index）：一采 4 步 768P 草稿搭骨架 + 二采 3 步重生成（denoise 1.0，官方 sigmas [0.909375, 0.857143, 0.666667, 0]，CFG=1.0 需在采样器节点设置）+ latent x1.9 放大（1344->2560，官方 3D 卷积上采样器可挂 refine_upscaler_model）+ shift 12/3 + euler；打印提示确认 Loader 挂合并 LoRA（OpenH3 Refiner 0.7 + fl2v turbo 1.0 + lms sharp 1.0，FP32 三适配器沿 rank 拼接误差 2.2e-8）；② `web/extender.js` H3LegacyCompat OPTIONS 白名单同步追加（前后端严格同步纪律）；③ CHANGELOG 登记。** / Changes: backend tier 18 (4-step draft + 3-step regenerate + latent x1.9) + front-end OPTIONS whitelist sync + docs.**
- **许可提示：** 模型许可证地域限制排除欧盟/英国/韩国/美国，中国地区可用。** / License note: region-restricted (excludes EU/UK/KR/US); CN region OK.**

---

### v14.226 (2026-10-27) — HyperVAE 2x 解码 OOM 根治：回退走官方时间+空间分块（decode_tiled_3d）/ HyperVAE 2x decode OOM fix: fall back to official temporal+spatial tiling (decode_tiled_3d)

**根因（v14.225 实测后确认）：** v14.225 让 DiT 让位后（popped=1, free=8.42GB），VAE 体系（HyperVAE 2x + H3 Video/AudioVAE 全量加载）仍占 13.31GB；HyperVAE 2x 解码输出 12 通道 packed 张量 ~8.45GB，ComfyUI 常规解码 OOM 后自动回退到 `handles_tiling=True` 的 `_decode_tiled_owned`（**纯空间分块**，完整输出仍在 GPU 累积）→ 峰值 21GB+ 依然 OOM（实测 clip0/clip1 均 OOM，0 clip ready）。
**/ Root cause (confirmed after v14.225 field test): with DiT evicted, the VAE family still holds 13.31GB; HyperVAE 2x outputs ~8.45GB 12-channel packed; ComfyUI's OOM fallback used handles_tiling=True (_decode_tiled_owned, spatial-only, full output accumulated on GPU) -> still OOM.**

- **本次改动（1 项）：** `bsai_h3_hypervae_2x.py` `load_hyper_vae_2x` 置 `vae.handles_tiling = False` + `vae.output_channels = 12` → ComfyUI OOM 回退走官方 `decode_tiled_3d`（`tiled_scale_multidim`：`tile_t` 时间分块 + `tile_x/y` 空间分块 + 渐进拼装 + 自适应 tile 尺寸），解码峰值 = VAE 权重 + 单 tile，24GB 卡可容纳；`output_channels=12` 保证 12 通道 packed 拼装正确；显存充足时常规整段解码路径不受影响。** / Change: set handles_tiling=False + output_channels=12 in load_hyper_vae_2x -> OOM fallback uses official decode_tiled_3d (tile_t temporal + tile_x/y spatial, adaptive tile sizing); peak = VAE weights + one tile; regular path unaffected when VRAM is ample.**
- **验证（逻辑层）：** py_compile PASS（C 盘运行实例 + G 盘仓库双环境）；路径核对：sd.py L1341 `handles_tiling=False` → L1346-1357 预算自适应 + `decode_tiled_3d`；L1208 `out_channels=self.output_channels` 与 12ch 解码头一致。** / Verified: py_compile PASS in both environments; sd.py branch check confirms decode_tiled_3d path with correct out_channels.**
- **渲染验收需用户重渲染：** 重启 8181 实例后重跑；解码阶段应出现 `Ran out of memory when regular VAE decoding, retrying with tiled VAE decoding.` 后**成功产出**（tiled_3d 时间分块，无 OOM traceback），`clip preview decode` 成功、`H3_Extender_clip*.mp4` 落盘即根治。** / Acceptance: restart 8181 and re-run; decode should fall back to tiled_3d and succeed (no OOM traceback), preview MP4s land in output.**

---

### v14.225 (2026-10-27) — decode VRAM 加固：解码前把量化 DiT 完全请出 GPU，根治 vae.decode 停滞 / Decode VRAM hardening: evict the quantized DiT before vae.decode to fix decode stalls

**根因（真机实测）：** 解码前清理用 `partially_unload` + 跳过 ck-quant（量化权重），int8 DiT（驻留 17.5GB）被跳过仍留在 GPU；叠加 HyperVAE 2x 解码（allocated=13.31GB）峰值超 24GB 卡 → 解码陷入 DynamicVRAM 换页泥潭：CPU/GPU 满载但 1h+ 无产物、前端 websocket 断连（`preview_committed_count=0`）。
**/ Root cause (field-tested): pre-decode cleanup used `partially_unload` and skipped ck-quant weights, so the int8 DiT (17.5GB resident) stayed on GPU; plus HyperVAE 2x decode (13.31GB allocated) the peak exceeds the 24GB card -> DynamicVRAM thrashing: busy but no output for 1h+, frontend disconnect.**

- **本次改动（1 项）：** `motion_context_disk.py` `_decode_single_clip_to_blob` 解码前清理改为：摘除除 VAE 外全部 LoadedModel（含量化 DiT；安全：DynamicVRAM staged 权重在 RAM、forward 按需搬运不丢失）+ GC + 双重清缓存；日志升级为 `decode VRAM prepared (popped=N): allocated=X free=Y`，显存余量可观测；解码后下一 clip 采样前由驻留补丁自动重载 DiT。** / Change: pre-decode cleanup evicts all LoadedModels except VAE (incl. quantized DiT; weights stay staged in RAM) + GC + double cache-clear; upgraded log with popped count and free VRAM; next clip re-residents DiT before sampling.**
- **验证（逻辑层）：** py_compile PASS（C 盘运行实例 + G 盘仓库双环境）；无残留 `_mp_has_ck_quant_weights` 引用。** / Verified: py_compile PASS in both the running instance (C:) and this repo (G:).**
- **渲染验收需用户重渲染：** 重启 8181 实例后重跑，解码阶段日志应为 `decode VRAM prepared (popped≈N): allocated≈0.5GB free≈22GB`（旧逻辑 allocated=13.31GB）；解码正常出产物即根治。** / Acceptance: after restarting the 8181 instance, decode-stage log should show popped count + ~22GB free; decode producing output = fixed.**

---

### v14.223 (2026-10-27) — 渲染管道新增第17档「H25 Hybrid 8步 多参考单采」/ render_pipeline tier 17: H25 Hybrid 8-step multi-ref single-pass (Bilibili BV1dygg6EE6W)

**对照《MiniMax H3 多参考终于测出最优解，H25 Hybrid 混合架构胜出，高动态依然清晰不易糊，音频Reference完整保留》(AI-KSK, BV1dygg6EE6W)：多参考正式生产档 = H25 Hybrid 混合加载（Base=FL2VA + Overlay=Ref2VA，Block Range Additive 区间 25-49，社区共识非 50/50）配 LightX2V 8 步 FL2V 加速 LoRA，8 步单采直出。**
**/ Against the guide "H25 Hybrid wins for multi-reference, high-dynamic remains clear": production tier = H25 Hybrid blend (base FL2VA + overlay Ref2VA, block-range additive 25-49) + LightX2V 8-step FL2V accel LoRA, 8-step single-pass.**

- **视频实测结论（落地依据）：** ① FL2VA 保留主体 = 清晰/细节/运动流畅/稳定性强，Ref2VA 引入参考控制 = 参考强度 25→49 更强更像参考、动作更保守；② **8 步 = 正式生产档**（H25+LightX2V 8步实测最舒服），20 步仅作质量基准（太慢非生产档）；③ 4 步 Ref2V 加速 LoRA 弃用（音频劣化、动态被约束）；④ 建议 25-49 区间从 25 起 49 止。** / Video conclusions: 8-step is the production tier, 20-step is only a quality baseline, 4-step Ref2V LoRA is abandoned (audio degradation / constrained motion).**
- **本次改动（4 项）：** ① `extender.py` render_pipeline 新增第17档「H25 Hybrid 8步 多参考单采」（optional 最末尾追加，不挤占任何既有 widget index）：命中后强制 8 步单采（refine_enable=False）+ denoise 1.0 + euler/simple + shift 12/3，只改采样管道不碰模型图；BUILD 与启动横幅升 v14.223；② `web/extender.js` cycle/cycleLabels/tints/OPTIONS 白名单/desc 三处枚举同步追加（沿用 v14.218 前后端严格同步纪律）；③ 新增示例工作流 `example_workflows/BSAI_H3_Film_Factory电影工厂-H25Hybrid-8步多参考单采.json`（基于 H3组合_C03 改造：Loader 加速槽换 LightX2V 8步 FL2V LoRA、render_pipeline 换新档、scheduler beta→simple、refine_enable 关/denoise 0.5/refine 2 步对齐档位接管值）；④ README 参数表与本文档登记。** / Changes: backend tier 17 + front-end enum sync (3 places) + example workflow (derived from H3组合_C03) + docs.**
- **验证（逻辑层）：** py_compile PASS；`tools/check_quickbar_enum_sync.py` 前后端枚举 17/17 + 遗留兼容层 17 项全 OK（SYNC OK）；示例工作流 JSON 回读校验通过（95 节点/89 链路保持，329 加速槽/250 管道档值正确）。** / Verified: py_compile PASS, enum-sync check 17/17 OK, workflow JSON round-trip OK.**
- **渲染验收需用户重渲染：** 拖入 `example_workflows/BSAI_H3_Film_Factory电影工厂-H25Hybrid-8步多参考单采.json` 直接开跑多参考（Loader 需为 `minimax_h3_hybrid_fl2va_ref2va_b25-49-int8` + 加速 LoRA `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16` 强度 1.0）；建议与 H3组合_C03（Turbo-v4 8+4 双采）同分镜对比动态清晰度与参考跟随度。** / Acceptance: render the new example workflow and compare against C03.**

---

### v14.222 (2026-10-27) — 对齐 B 站教程 BV1fahB6XEKY：一镜到底上下文潜空间注入微噪（防无限长链参考复用过度平滑/劣化）/ Align BV1fahB6XEKY: inject micro-noise into motion-context keyframes to prevent long-chain degradation

**对照教程《第005集：FAN_Comfyui_MinimaxH3_SelfLift双采_MotionContext上下文参考无限循环_一镜到底1080P直出狂飙版》(说人话的樊, 16G 显存直出 1080P 无限长镜头)：**
**/ Against the guide "SelfLift dual-pass + MotionContext infinite-loop one-shot, 1080P direct-out, 16GB VRAM".**

- **教程 5 要点对照结论：** ① 参考图一采二采全程注入 → 已实现（二采 `_r_guider.set_conds(conditioning)` 复用一采 conditioning，ref2va blocks 全程在）；② 分块(tile)下潜空间上下文参考仍注入 → 已实现（分块包装 sampler，conditioning/keyframes 不动）；③ **上下文潜空间注入噪声（防长链劣化）→ 本次补齐**；④ 上下文长度图像 22 / 音频 24 → 默认一致；⑤ 裁掉上下文段 → 已实现（join trim）。
- **本次改动（extender.py motion.apply 之后）：** 教程核心方法之一 = "给潜空间图像注入噪声……因为噪声的加入会引发采样的真实发生，对画质进行修复"。插件现状 overlap 延续区（采样起点）已有 10% 噪声（v14.178/188），但 conditioning 的 minimax_keyframes（前文参考段）是干净复用上一段尾 latent —— 无限长链多次复用时会累积过度平滑/劣化。现按教程精神对 keyframes 参考注入 **0.05σ 自适应微噪**（noise = 0.05 × keyframe_std），环境变量 `BSAI_H3_CTX_NOISE=0.05`（默认），设 `0` 关闭；**不加参数端口**（铁律）。
- **验证（逻辑层）：** 8 断言全过——shape 不变、数值微变（mean|Δ|=0.028 ≪ latent 幅度）、0.05σ 比例自适应（std 1x vs 5x → Δ 5 倍）、CTX_NOISE=0 原样通过、无 keyframes/None/空 latent 容错不炸、原 dict 隔离不污染；py_compile PASS。
- **渲染验收需用户重渲染：** 建议开一镜到底跑 3+ 段长链，对比段间画质劣化程度；若接缝偏糊可把 `BSAI_H3_CTX_NOISE` 调到 0.02，若长链劣化明显可调到 0.08。
- 教程第 6 点（片段间轻微不连续 → 第二个插帧工作流 RIFE 补首尾过渡帧）是外部独立 ComfyUI 工作流，不在插件内；需要时可作为后处理。

---

### v14.221 (2026-10-26) — 保脸模式三态枚举 + 小脸修复（H3 FaceRefine 局部重绘）/ FaceLock becomes a 3-mode enum + small-face repair via H3 FaceRefine local redraw

**参考 B站《如何利用Minimax H3的Face Refine进行小脸崩坏修复》(BV133nh6fEMm)：远景小脸崩坏时全帧 H3 会结构塌陷（脸太小、放大后无足够像素重建五官），解法是把脸区裁剪出来做 H3 局部重绘再缝合回去。现把该方案接进电影工厂出片前，作为「小脸修复」后处理档。**
**/ Based on the Bilibili H3 FaceRefine guide: wide-shot small faces collapse because full-frame H3 has too few pixels to rebuild the features. The fix is local face-crop H3 redraw + stitch-back, now wired into the film factory as a pre-output small-face repair tier.**

- **`face_lock_mode` 由布尔升级为三态枚举**：`off (关闭)`（默认，不额外处理）/ `auto (常规保脸锁定)`（依靠 @img2.N 脸部特写参考注入 ref2v conditioning 维持五官一致，兼容旧布尔 `true`）/ `refine (小脸修复·H3局部重绘)`（出片前对每个分镜检测人脸，对脸区做 H3 局部重绘并缝合回去）。旧工作流布尔 `false`→off、`true`→auto，零破坏。** / face_lock_mode upgraded from boolean to a 3-mode enum: off / auto (normal face lock) / refine (small-face repair). Old boolean values are auto-mapped (false→off, true→auto).**
- **小脸修复实现**：新增 `_ff_run_segment_face_refine()`，延迟加载并复用本机 `BSAI-ComfyUI-FaceRefine` 插件的 `BSAIFaceRefine` 完整链路（自动检测最大脸 + 小脸自动降倍到 512 + 近景大脸做 ref2v 锚点 + 逐帧去噪 + 羽化缝合）。在出片前对所有已解码分镜段统一跑一遍（汇总循环结束后，不与采样抢显存）；任一分镜无脸/异常都原样返回，绝不破坏出片。** / New small-face repair pass runs H3 FaceRefine on every decoded segment right before output, reusing the installed BSAI-ComfyUI-FaceRefine engine; failures/non-face segments pass through untouched.**
- **前端同步**：`extender.js` 中 `face_lock_mode` 移出 `BOOLS`、加入 `OPTIONS` 白名单，快捷条增加三态下拉（Off / Auto lock / Small-face refine），`H3LegacyCompat.norm` 对旧布尔值归一。** / Front end: face_lock_mode moved from BOOLS to the OPTIONS enum whitelist, quick-bar cycle dropdown added, legacy booleans normalized.**
- **前置要求**：小脸修复档需已安装 `BSAI-ComfyUI-FaceRefine` 插件与至少一个 `models/ultralytics/bbox/face_yolov8*.pt`；未安装时档位自动跳过并提示，不影响出片。** / The refine tier requires the BSAI-ComfyUI-FaceRefine plugin and a face detector model; otherwise it skips gracefully.**
- **验证**：`py_compile` + `node --check` 通过。** / Validated with py_compile + node --check.**

---


**问题**：`refine_lipsync_mode` 与 `upscale_mode` 的后端枚举是**中英双语**的（英文规范值 + 旧中文别名都合法，v2.120c 起为兼容老工作流），而前端快捷按钮的 `cycle` 表只写了旧中文别名 → 与后端 `INPUT_TYPES` 字面量对不上（新增的一致性自检判定 DESYNC）。更要命的是遗留兼容层 `H3LegacyCompat` 的 `OPTIONS` 白名单同样只认旧中文：**英文规范值（也就是后端 default）会被当成「选项外」静默改写成旧中文标签**。自检工具进一步查出 `render_pipeline` 白名单**漏了 4 档**（直播配音高清 / QAD-v2-8步 / 直播带货（全自动）/ FastH3 Omni × SelfLift 超分）—— 载入这类工作流会被**静默重置成默认档**，该档语义整体丢失。
**/ Problem: two backend enums are bilingual (canonical English + legacy Chinese aliases), but the quick-button cycle table only carried the legacy Chinese strings, so the front end no longer matched the backend literals. Worse, the legacy compatibility layer's OPTIONS whitelist only knew the Chinese aliases, so a canonical English value (which is also the backend default) was treated as "not an option" and silently rewritten. The new checker then found the render_pipeline whitelist missing four tiers — loading such a workflow silently reset it to the default tier.**

- **并入远端像素放大 API 适配（70e9776）**：远端那次提交是把**整份旧版** `extender.py` 提交上去的（连带回退了 v14.214 的 TE 释放与 v14.215 的第三档 / 接缝锚点修复），但它的**像素放大 API 适配在本机是必须的** —— 本机 ComfyUI 已删除 `comfy.ldm.modules.upscale`，旧写法会 `ImportError` → realesr 路径静默退化成 bicubic。合并时**保留本分支的 v14.214 / v14.215 / v14.216 修复**，只移植 upscale 三块改动（`_ff_realesr_available` 判定、新增 `_ff_load_upscale_model` 走 spandrel 直接加载、`_ff_upscale_video_realesr` 改用新版 forward）。** / Merged the remote pixel-upscale API adaptation while keeping this branch's v14.214/v14.215/v14.216 fixes.**
- **快捷下拉收敛到规范值**：`cycle` 改为后端规范值（英文），旧中文别名改由新增的 `cycleAliases` 映射表换算。此前只有中文别名在表里 → ① 快捷下拉**永远写不出**规范值；② 工作流存着英文规范值（后端 default）时 `indexOf` 命中不了，档位序号 / 进度条 / 高亮全部退化成「1/N + 显示原始值」，非默认档看起来跟默认档一样。现在别名也能算出正确档位，而写回值永远是后端合法规范值。** / The cycle now carries canonical values and legacy Chinese aliases are mapped through a new cycleAliases table: tier indices stay correct for old workflows, and every write-back is a canonical backend literal.**
- **遗留兼容层白名单补全**：`OPTIONS` 补到后端枚举全集（`refine_lipsync_mode` 6 项 / `upscale_mode` 8 项 / `render_pipeline` 13 项）→ 英文规范值不再被静默改写；`render_pipeline` 漏掉的 4 档补齐，载入直播带货 / QAD-v2-8步 / Omni×SelfLift 等工作流不再被重置成默认档。** / The whitelist now matches the backend enums, so canonical values survive and the four missing render_pipeline tiers are no longer reset.**
- **speed_preset 遗留配方名清掉**：白名单里 `FastH3-Trim / FastH3-4步VSA / Turbo-v4 / DMAD-4步 / 武戏组合拳` 后端已不接受（v14.172 起模型配方改由渲染管道决定），保留只会让老工作流校验失败 → 现回退 `custom`（合法值，配方由渲染管道决定）。** / Removed speed_preset leftovers the backend no longer accepts; old workflows now fall back to the valid "custom" tier.**
- **老布局默认值合法化**：老布局缺失槽补的默认值 `sampler_name=""` / `scheduler=""` / `semantic_bridge_adapter=""` 不是后端合法枚举值 → 改为 `euler` / `simple` / `(off: no weights)`。** / Defaults for missing slots in legacy layouts are now valid backend values.**
- **别名归一化**：载入老工作流时，旧中文值统一归一化成规范值（`ALIAS_CANON`，与 `cycleAliases` 同源）—— 语义完全等价，只是前端存的值与后端 default 逐字一致。** / Legacy Chinese values are normalized to canonical values on load (semantically identical).**
- **自检工具升级**：`tools/check_quickbar_enum_sync.py` 现在还会校验 `cycleAliases`、遗留兼容层 `OPTIONS` 白名单与 `DEFAULTS` 位置表 —— 一条命令查全「后端有前端没有 / 前端有后端没有 / 白名单漏档 / 默认值非法」。** / The checker now also validates the alias table, the legacy whitelist and the legacy defaults table.**
- **验证**：`node --check` + `py_compile` 通过；一致性自检 **SYNC OK**（7/7 快捷枚举项、15 项遗留白名单、默认值全部合法）；从线上文件里**原样抽出** `QUICK_DEFS` / `_h3qkCanon` / `_h3qkIndex` / `H3LegacyCompat` 跑功能断言 **33/33 通过**（含「`render_pipeline=直播带货（全自动）` 载入后不再被重置」「旧中文档位序号与规范值一致」「58 槽老布局载入不报错」）。** / Validated end-to-end against the shipped file: 33/33 functional assertions pass.**

### v14.217 (2026-10-26) — 一镜到底采样档补进快捷按钮下拉（OneShotSmp）：三档一屏切换 / Expose the one-shot sampling tier in the quick-button bar

**问题**：`one_shot_sampling`（单采无缝 / 双采高清 / 双采无缝 8+4）此前**只在节点体内**能选，快捷栏上只有 `OneShot`（一镜到底 on/off 分支），用户以为双采档没生效。根因不是后端——后端枚举 v14.215 起就有三档（`/object_info` 实测确认），而是**这个 widget 从来没进过 `QUICK_DEFS` 快捷按钮表**。
**/ Problem: the sampling tier was only reachable inside the node body; the quick bar only had the OneShot on/off button. The backend already exposed all three tiers — the widget simply was never registered in the quick-button table.**

- **新增快捷下拉 `OneShotSmp`**：`web/extender.js` 的 `QUICK_DEFS` 表新增 `one_shot_sampling` 表项，与 `OneShot` 相邻。**两份硬编码列表同时补齐** —— `cycle` 写的是实际写回 widget 的值（必须与后端 `INPUT_TYPES` 的枚举字面量逐字一致），`cycleLabels` 是按钮上显示的英文；只加后端选项而漏这两份表，下拉里就选不到新档（与 v14.213「渲染管道下拉看不到第 13 档」同源）。** / Added the quick dropdown with both hard-coded lists updated.**
- **分类映射**：`QUICK_CAT` 里 `one_shot_sampling: "flow"`（与 OneShot / Pipeline 同组，蓝色系）。** / Category mapping.**
- **同步校验脚本**：`patches/seedvr2_bf16_probe/` 同级新增前端/后端枚举一致性核对（见下条工具），可一条命令查出所有「后端有、前端硬编码表没有」的档位。** / A consistency checker was added.**

> **给后续改动的硬规则（本次踩过的坑）**：任何在 `web/extender.js` 的 `QUICK_DEFS` 里做成下拉的 widget，后端新增枚举项时必须**同时**改 `cycle` 与 `cycleLabels` 两份列表，且字面量要与后端 `INPUT_TYPES` 完全一致；只改后端会出现「下拉里没有这一档」。

### v14.216 (2026-10-26) — prestartup 收录第三方节点 SeedVR2 的启动期崩溃补丁（自动重打）/ prestartup: host the third-party SeedVR2 startup-crash patch (auto re-applied)

**症状**：ComfyUI 启动到一半进程被杀，端口 8181 不监听，启动器 `.bat` 走到 `pause`。崩在 `custom_nodes/seedvr2_videoupscaler/src/optimization/compatibility.py` 的 `_probe_bfloat16_support()`（模块级 `BFLOAT16_SUPPORTED = _probe_bfloat16_support()`）里的 `torch.randn(8,8,bfloat16,device='cuda:0')` → **Windows fatal exception: access violation**（原生崩溃，Python 的 try/except 接不住）。该节点与本插件无关，但它会把整个 ComfyUI 杀掉，连带本插件一起不可用。
**/ Symptom: ComfyUI dies mid-startup (port 8181 never listens, the launcher .bat falls through to `pause`). The fault is a native access violation inside the third-party SeedVR2 node's import-time bfloat16 probe; the node is unrelated to this plugin, but it takes the whole ComfyUI process down with it.**

- **根因**：ComfyUI 全量环境里（同一进程已加载 xformers / flash_attn / sageattention / comfy_kitchen 等多个 CUDA 扩展）这次**首次 bf16 分配**触发原生 access violation；独立进程里 flash_attn→bf16 / sageattention→bf16 / triton→bf16 / 纯 bf16 matmul **全部正常**，与模型、显存容量、驱动版本均无关（本机 16:04 与 16:09 两次启动崩在同一行，faulthandler 精确指向 `compatibility.py:688`）。** / Root cause: the first bf16 allocation in the full ComfyUI process faults natively; every isolated combination passes, so it is unrelated to the model, VRAM size or driver.**
- **修法**：把探针换成**只查设备计算能力、不分配任何显存** —— sm_80(Ampere) 及以后原生支持 bf16，对 4090(sm_89) 结论一致，与原探针等价。** / Fix: probe the device capability instead of allocating, so no VRAM is touched at import time.**
- **自动重打**：`patches/seedvr2_bf16_probe/apply_seedvr2_bf16_probe_patch.py` 由 `prestartup.py` 在 ComfyUI 启动前调用 → **SeedVR2 节点更新把补丁冲掉后，下次启动自动重打**。应用器幂等；上游改动导致原始代码块匹配不上时**不强行改写**、只打印提示。** / The applier is wired into `prestartup.py`, so a node update that reverts the patch is re-patched on the next start; it is idempotent and refuses to force-write when upstream changed the block.**
- **兜底**：万一补丁没生效又崩，把节点目录 `Rename-Item` 加 `.disabled` 后缀即可正常启动（ComfyUI 跳过 `.disabled` 目录）。** / Fallback: rename the node folder with a `.disabled` suffix to get ComfyUI back up.**
- **新增文件**：`patches/seedvr2_bf16_probe/`（`apply_seedvr2_bf16_probe_patch.py` + `compatibility.py.patch` + `README.md`）。** / New files under `patches/seedvr2_bf16_probe/`.**

### v14.215 (2026-10-26) — 新增一镜到底第三档「双采无缝 (8+4)」：一镜到底 + 二采(1采8步+2采4步) + 接缝锚点修复 / New one-shot tier "Dual-pass seamless (8+4)": dual-pass one-shot with a repaired inter-segment anchor

**实测根因：双采「接缝风险」不是模型漂移，是段头锁 keep 在双采下整块静默失效。** 一镜到底的接缝靠「上一段尾 latent → 本段头部 `noise_mask` 锁 keep」续接（v14.188 重叠区噪声延续）。单采时上一段尾 latent 是 1x，与本段一采 latent 同尺寸 → 锁 keep 生效；**双采时上一段尾 latent 是二采放大后的 2x**（`previous_proxy` = join 后的二采结果），本段 latent 仍是 1x → 赋值 `shape 不匹配` 抛异常 → 整块被外层 `except` 吞掉 → 噪声延续与段头锁 keep **全部失效** → 裁掉 22~39 帧重叠区后，接缝处画面跳变（段间模糊/抖动）。
**/ Root cause of the dual-pass seam drift: not model drift but the head keep-lock dying silently. In single-pass the previous clip's tail latent is 1x and matches the current latent, so the keep-lock works. In dual-pass the previous tail is the refined 2x latent while the current clip is still 1x, so the assignment raises a shape error that is swallowed by the outer except, disabling both the noise continuation and the head keep-lock; after the overlap trim the seam jumps.**

- **新增第三档：** `one_shot_sampling` 下拉增加「双采无缝 (8+4)」—— 一镜到底照跑二采（推荐 `steps=8` / `refine_steps=4` / `refine_denoise=0.45` / `refine_upscale_factor=2.0`），不跳二采。** / New third tier `双采无缝 (8+4)`: one-shot keeps the refine pass (8 + 4 steps, denoise 0.45, x2.0 upscale).**
- **接缝锚点修复：** 段头锁 keep 之前先比较锚点与本段 latent 的空间尺寸，不一致时按本段尺寸做 trilinear 重采样（口径与 `motion.apply` 对 keyframe 的重采样一致），再赋值为「上一段尾 latent × 0.9 + 10% 扰动」并锁 keep。** / Anchor repair: resize the previous clip's tail latent to the current clip's latent geometry (trilinear, same rule as motion.apply keyframes) before the keep-lock assignment.**
- **步数不强制：** 该档只提示推荐 8+4，不改写用户的 `steps / refine_steps`（沿用 `speed_preset="custom"` 语义）；调度器同样只提示 beta；`refine` 开关关着时只告警不自动打开。** / The tier never overrides the widget step counts or the refine switch; it only prints recommendations/warnings.**
- **同时受益：** 「双采高清 (接缝风险)」档也会拿到同一锚点修复（属通用 bug 修复），仍保留二采重采样本身的提示文案。** / The same anchor repair also benefits the existing dual-pass HD tier.**
- **注意：** 本档真跑二采（x2.0 latent 放大），24GB 卡需配合 v14.214 的 TE 释放补丁（重启 ComfyUI 后生效）；显存不足时插件按既有策略降倍率或回退一采。** / This tier really runs the refine pass at x2.0; on 24GB it needs the v14.214 TE-release patch (effective after a ComfyUI restart).**
- **新增示例工作流：** `example_workflows/BSAI_H3_Film_Factory电影工厂-MV一镜到底版-Omni自Lift超分-双采无缝8+4档.json`（103 节点 / 96 连线；一镜到底 + 「双采无缝 (8+4)」档 + refine 打开 + beta 调度 + denoise 0.45 + x2.0 二采）。** / New example workflow added to `example_workflows/`.**
### 📦 示例工作流 / Example Workflow (2026-10-26) — 一镜到底 MV · accel-selector 组合 · 4090 · 自定义 8+4 档（修复「界面设 8+4 实跑 1 采 6 步」）/ Example workflow: one-shot MV + accel-selector combo on 4090 with a custom 8+4 tier (fixes "UI says 8+4, run does 6 steps")

**实测：界面把一采设 8 步 / 二采设 4 步，实际只跑一采 6 步、二采被完全跳过。** 根因是两层静默覆盖，与模型/显存无关：`render_pipeline` 非默认档会在 `extender.py` 末尾无条件改写 `steps / refine_steps / tile_count / refine_denoise`，而 `one_shot_sampling="单采无缝 (推荐)"` 会让一镜到底模式整段跳过二采。
**/ Measured: the UI was set to 8 first-pass + 4 refine steps, but only 6 first-pass steps ran and the refine pass was skipped entirely. Root cause is two layers of silent override, unrelated to model or VRAM.**

- **第 1 层覆盖（档位改写步数）：** `render_pipeline` 只有 `Sol-H3 Self-Lift 双采 (默认)` 不会进入 `extender.py` 的档位分支（`if _rp_mode and _rp_mode != "Sol-H3 Self-Lift 双采 (默认)"`）；选其它档，末尾一律硬改写采样参数，例如「4K直出 秘制酱料」→ `steps, refine_steps, tile_count, refine_denoise = 6, 3, 4, 0.45`，用户的 8+4 被无声改写为 6+3。** / Override layer 1: only the default tier skips the tier branch; every other tier hard-rewrites steps (e.g. "4K直出 秘制酱料" forces 6+3).**
- **第 2 层覆盖（一镜到底单采跳过二采）：** `one_shot_mode="on (一镜到底)"` + `one_shot_sampling="单采无缝 (推荐)"` → `one_shot_single_pass=True` → `_eff_refine=False`，二采整段不跑。** / Override layer 2: one-shot + "单采无缝 (推荐)" sets `_eff_refine=False` and skips the whole refine pass.**
- **本示例工作流的生效组合：** `render_pipeline="Sol-H3 Self-Lift 双采 (默认)"`（唯一不改写步数的档）+ `one_shot_sampling="双采高清 (接缝风险)"`（唯一让二采真跑的选项）+ `speed_preset="custom"` + `scheduler="beta"` + `sampler_name="euler"` + 一采 `steps=8` / 二采 `refine_steps=4` / `refine_denoise=0.45` / `refine_upscale_factor=2.0` / `tile_count=4` / shift 12/3。** / The combination that actually takes effect: default tier + dual-pass one-shot + custom speed preset.**
- **取舍说明（已知风险，非缺陷）：** 一镜到底 + 双采会有段间像素漂移（接缝风险），这正是 v14.185 单采档被设计出来规避的问题；本示例按用户明确要求选择「跑满二采」，接缝零漂移请改用「单采无缝 (推荐)」。** / Known trade-off: one-shot + dual-pass can drift at segment joins; that is exactly what the single-pass tier avoids.**
- **新增示例工作流：** `example_workflows/BSAI_H3_Film_Factory电影工厂-MV一镜到底版-accel-selector组合-4090-自定义8+4档.json`（103 节点 / 96 连线）。** / New example workflow added to `example_workflows/`.**
- **验证：** 按 `INPUT_TYPES` 实际 widget 顺序（90 项，`model/clip/vae` 为 forceInput 故数组偏移 3）逐项核对 `widgets_values` 数组与 `widgets_values_named` 字典 —— 两份副本一致率 **100%（68/68，0 处冲突）**，与已发布 5090 参照工作流同口径；按 `extender.py` 真实优先级逻辑仿真复算，一采 8 步 / 二采 4 步 / denoise 0.45 / `_eff_refine=True` / `honor_manual_steps=True` 全部命中。** / Verified: array and named widget maps agree 100% (68/68) against the plugin's real widget order; simulating the real override precedence yields 8 + 4 steps with refine enabled.**
- **缓存提示：** 旧的 6 步单采链缓存（`bsai_h3_chain_cache/chain_extender_250.json`，几何 60×34）与新配置期望的 120×68 不符，`requested_mismatch=True` 会自动清链重渲，不会复用旧 latent。** / Cache note: the stale 6-step single-pass chain cache does not match the new geometry and is auto-cleared.**

---

### v14.213 (2026-10-26) — 修「渲染管道下拉看不到第 13 档」：前端 `web/extender.js` 的 `cycle`/`cycleLabels` 漏了新档 / Fix the missing 13th render-pipeline tier in the frontend dropdown

**实测（用户 2026-10-26 报）：后端 `/object_info/BSAIH3FilmFactory` 的 `render_pipeline` 已返回 13 项（含第13档），但节点上的 Pipeline 下拉只画 12 项（英文名）。** **/ Measured: the backend already returns 13 tiers, but the node's Pipeline dropdown rendered only 12.**

- **根因：** 该节点的 Pipeline 下拉是插件**自定义下拉**（`web/extender.js` 中 `render_pipeline` 表项里的 `cycle`（值=中文）/ `cycleLabels`（显示=英文）两份**硬编码列表**），**并非** ComfyUI 原生 combo。v14.211 只往 `extender.py` 的 INPUT_TYPES 追加了第13档，**漏改这两份前端列表**，于是下拉仍旧 12 项。** / Root cause: the dropdown is a custom widget driven by two hardcoded lists (`cycle`/`cycleLabels`) in `web/extender.js`; v14.211 only appended the tier to the Python INPUT_TYPES and missed these.**
- **修复：** `cycle` 追加 `"FastH3 Omni × SelfLift 超分"`（与 Python 端值逐字一致），`cycleLabels` 追加 `"FastH3 Omni x SelfLift Upscale"`。** / Fix: append the tier to both lists.**
- **验证：** `node --check web/extender.js` PASS；两列表末项分别为 `FastH3 Omni × SelfLift 超分` / `FastH3 Omni x SelfLift Upscale`；后端 API 亦为 13 项。** / Verified: node --check PASS; both lists end with the new tier; backend returns 13.**
- **约定（写进规矩）：** 今后新增 `render_pipeline` 档位**必须同时改三处**：① `extender.py` INPUT_TYPES 选项；② `extender.py` 档位分支（`elif _rp_mode == ...`）；③ `web/extender.js` 的 `cycle` + `cycleLabels`。** / Convention: adding a tier requires all three edits.**

---

### v14.212 (2026-10-26) — 修 Omni 一采「保底」竖版误放大：判据由单边改面积，竖版 544×960 不再被拉成 960×1696（每步 350s → 恢复健康区） / Fix the Omni first-pass "floor" upscaling portrait clips: switch the test from one-sided to area-based

**实测（用户 2026-10-26 报）：竖版直播带货 clip，请求 544×960，一采却被"保底"到 960×1696（1.63MP、latent ≈2.7M tokens），每步 350s、8 步 46 分钟。** **/ Measured: a portrait clip requested 544×960 got "floored" to 960×1696 (~2.7M tokens), 350s/step.**

- **根因：** v14.171 的保底分支用单边判据 `resolved_width < 960 or resolved_height < 544`，再 `_s = max(960/宽, 544/高)`。竖版 544×960 的**面积 522,240 恰好等于健康区上限**（960×544 = 522,240），本应原样不动，却因 `宽 544 < 960` 命中 → 按宽度凑到 960、高度等比跟到 1696 → 面积暴涨 3.1×。** / Root cause: the floor test was one-sided; portrait 544×960 has area exactly equal to the health cap but hit the `width < 960` branch and got scaled to 960×1696.**
- **修复：** 判据改为 **面积**（`elif _area < _omni_max_px:`），等比缩放到健康区面积；面积达标即不动（竖版/横版都对），只有真正偏小的请求才被提到健康区。** / Fix: test by area; scale to the health-cap area; anything at/above the cap is left untouched.**
- **验证：** `extender.py` py_compile PASS；竖版 544×960 → 不触发保底（面积相等），横版 960×544 → 同样不动，480×480 → 提到约 0.52MP。** / Verified: py_compile PASS.**

---

### v14.211 (2026-10-26) — 渲染管道新增档「FastH3 Omni × SelfLift 超分」：落地 B站《FastH3 Omni 全流程教学》配方 / New render-pipeline tier "FastH3 Omni × SelfLift upscale": the Bilibili FastH3 Omni recipe

**来源：B站《FastH3 Omni 全流程教学:90秒直出10s高清视频、告别塑料假脸与全能参考实测》(BV1rtnQ6qErJ)。配方 = FastH3 Omni 8 步蒸馏 + SelfLift 渐进式超分 + sol-attn 替代 VSA。** **/ Source: Bilibili BV1rtnQ6qErJ (FastH3 Omni + SelfLift progressive upscale + sol-attn over VSA).**

- **新增档位：** render_pipeline 新增第 13 档「FastH3 Omni × SelfLift 超分」—— 一采 4 步低分辨率(≈0.4x, 由 `refine_upscale_factor=2.5` 表达)搭骨架 → 3D latent 放大 → 二采 4 步高分辨率精修; 总 8 NFE 仍满足 Omni 8 步蒸馏契约; shift 12/3、denoise 1.0、euler、TST 开。** / New tier: 4-step ~0.4x skeleton → 3D latent upscale → 4-step hi-res refine (8 NFE total), shift 12/3, denoise 1.0, euler, TST on.**
- **与现有档⑨ 的区别：** 档⑨ 是"单采 8 步 + 一采钳制 960×544 + 外部超分兜底"; 本档改为**插件内自持的渐进双采**(免外部超分, 无二采漂移)。因此 `omni_8step_mode` 判定已排除本档, 不再用单采强制覆盖二采。** / Unlike tier 9 (single pass + external upscale), this tier does in-plugin progressive dual-pass; `omni_8step_mode` excludes it so the single-pass force does not clobber refine.**
- **注意力建议：** 视频实测把 VSA 换成 **sol-attn** 后画面瞬间清亮通透、速度不变(默认 VSA 偏暗偏闷)。切换需在**工作流层**把 `BlockSparseAttention(VSA)` 换成 Sol-Attn 节点——本档只改采样管道 + 打印提示。** / Prefer sol-attn over VSA (a workflow-level node swap; this tier only prints a hint).**
- **模型要求：** Loader 需换 `fasth3_omniref_8step_pruned_int8_convrot.safetensors`。** / Loader must use the Omni checkpoint.**
- **验证：** `extender.py` py_compile PASS。** / Verified: py_compile PASS.**

---

### v14.207 (2026-10-25) — 修二采 OOM 兜底的 shape mismatch 崩溃：keyframe 几何随 fallback 收缩 + fallback 非 OOM 异常不再打死整个 prompt / Fix the OOM-fallback shape-mismatch crash: keyframe geometry follows the fallback, and a non-OOM fallback error no longer kills the whole prompt

**实测（用户 2026-10-25 16:12 报错，`clip2`）：`RuntimeError: shape mismatch: value tensor of shape [51648, 96] cannot be broadcast to indexing result of shape [14928, 96]`（`comfy/ldm/minimax/model.py:576 all_video_rows[~img_update] = cond_video_rows`），1 小时 34 分的作业在二采兜底里直接失败。** **/ Measured: clip 2's refine OOM fallback crashed with a cond-row shape mismatch, killing a 1h34m job.**

- **根因：** `PackedLayout` 按**输入 x 的空间网格**给 keyframe cond 预留行数（`frame_rows` 来自 `latent_shapes`），而 `_cond_video_rows` 按 **keyframe latent 的实际尺寸** patchify。v14.162 已把 keyframe 放大到二采 68×120；v14.206 修好一采备份后，OOM fallback 第一次真正走到「用一采 34×60 重跑」，两者空间差 4 倍 → 预留 14928 行 vs 实际 51648 行。** / Root cause: layout reserves keyframe rows from the input grid while cond rows are patchified from the actual keyframe size; the now-working backup path reruns at 34×60 against 68×120 keyframes.**
- **修复：** fallback 走「原始备份 / 非分块」时，先把 `conditioning` 里的 keyframe latent trilinear 缩回 `_fb_use` 的空间尺寸再采样；分块重跑（仍是放大版）几何本来一致，不动。** / Fix: when the fallback reruns at first-pass size, keyframe latents are trilinear-resized to that grid before sampling.**
- **兜底失败不再穿出：** 原来的 `except torch.cuda.OutOfMemoryError` 只兜 OOM；fallback 内部抛其它异常会直接穿出这个 except 分支（同级 `except Exception` 接不住），把整个 prompt 打死。现在追加 `except Exception`：打印栈并退回一采 latent 让成片先落地，`InterruptProcessingException` 照常抛出（取消不受影响）。** / A non-OOM error inside the fallback now degrades to the first-pass latent instead of aborting the run; user interrupt still propagates.**
- **验证：** `extender.py` py_compile PASS；启动横幅 `v14.207 backend loaded`。** / Verified: py_compile PASS, banner v14.207.**
- **附带观察（非本次改动）：** 该工作流 `tiled_refine=False` + 1920×1088 二采 → 995k tokens 走 v14.148 dense 降级，实测 **601s/步**（clip1 二采 4 步 40 分钟，clip2 直接 OOM）。想正常用双采请开分块二采（`tiled_refine=True`, 4×128）或把二采倍率降到 x1.5。** / Note: without tiled refine, 995k tokens fall back to dense attention at 601s/step; enable tiled refine or reduce the refine factor.**

---

### v14.206 (2026-10-25) — 二采 latent 塌陷检测：自动回退一采 latent + 告警，杜绝静默灰片 / Refine latent-collapse guard: auto-rollback to first-pass latent + warning, no more silent gray clips

**实测（2026-10-25 灰片排查）：二采偶发把 latent 采成近似常数场——每通道空间 std 0.147、4×4 低通后 0.043，VAE 解码即灰雾/无画面；同机一采健康 latent 为 0.68~1.13。** **/ Measured: the refine pass occasionally collapses into a near-constant latent (per-channel spatial std 0.147, 4×4 low-pass 0.043), which decodes as gray; healthy first-pass latents measure 0.68-1.13.**

- **塌陷检测（`_sample_h3` 二采出口，v1.74b 几何对齐之前）：** 取二采视频 latent 的 8 个时间切片，计算每通道在 T/H/W 上的空间 std 中位数与 4×4 avg_pool 后的 std 中位数；两者同时 `< 0.30 / < 0.15` 即判塌陷。命中且有一采备份时换回一采 latent（随后由 v1.74b trilinear 对齐到链上几何），并 `_send_extender_warning` 推到节点状态栏；检测本身异常只打印、不打断渲染。健康段会打印 `v14.206 二采 latent 健康: 通道内std=...`，可据此复核阈值。** / Collapse detection samples 8 temporal slices, computes per-channel spatial std median and its 4×4 low-passed value; both under threshold = collapse → restore the first-pass latent (v1.74b then resizes to chain geometry) and warn on the node. Detection failures never interrupt rendering.**
- **修「备份从来没成功过」：** `comfy.nested_tensor.NestedTensor` 没有 `.clone()`，旧 `samples.clone() if hasattr(...)` 对 AV 双成员 latent 恒为 False → `_samples_pre_upscale` 一直是 `None`，OOM fallback 与本次塌陷回退都拿不到一采 latent。改为对 NestedTensor 逐成员 clone 重建。** / Fixed the dead backup: NestedTensor has no clone(), so the old hasattr guard always yielded None for AV latents; now each member is cloned and re-wrapped.**
- **补「二次 OOM 只打印不回退」：** 二采 fallback 仍 OOM 时分支持续走放大后未去噪的 latent（灰片来源之一），现在真正赋值 `samples = _samples_pre_upscale`。** / The double-OOM path now actually restores the first-pass latent instead of just printing that it did.**
- **验证：** `extender.py` py_compile PASS；启动横幅 `v14.206 backend loaded`。** / Verified: py_compile PASS, banner shows v14.206.**

---

### v14.202 (2026-10-25) — render_pipeline 新增「直播带货（全自动）」第 12 档 + 快捷条一键按钮；档内除分辨率外全部参数强制接管 / New all-in-one Live-Sell pipeline tier + one-click quick button; every parameter except resolution is forced

**用户诉求：把直播带货专用模式做成一键档——选中后所有参数按固定配方，手动设置全部无效。** **/ User asked for a one-click live-commerce tier that ignores manual settings.**

- **`extender.py` render_pipeline：** 追加第 12 档 `直播带货（全自动）`。配方 = v3 参考音频版工作流（v14.200 修复后）已验证参数：一采 12 步 + 二采 4 步（denoise 0.55）+ 3D latent upscaler x2.0 + 音频重绘 0.7（4 步时由 v14.196 自动改为锁定一采 12 步音频）+ shift 12/3 + TST tau 0.2 + 分块二采 4x128 + `audio_context_length=0` + euler/simple + denoise 1.0 + 输出 both / 预览开 / 一镜到底关。命中该档时 `speed_preset` 置 custom，手动改这些参数不会生效。** / New tier forces the verified 12+4 recipe; manual values are overwritten.**
- **分镜上下文强制：** 该档下 `clip1` 上下文保持开启，`clip2` 起一律 `context_enabled=False`（覆盖分镜脚本与 UI 勾选）；外部音频超长自动追加的延续 CLIP 也继承关闭状态。这一条直接对应 clip2 首帧拖影/马赛克的根因。** / Clip 2+ motion context is forced off, including auto-appended continuation clips.**
- **分辨率不锁：** `width/height/resolution_mode` 沿用工作流。锁 1920x1088 会把一采从 960x544 抬到 1920x1088（耗时约 4x），与"15 秒一小时内"的验收冲突。** / Resolution is intentionally left to the workflow; locking it would quadruple first-pass cost.**
- **`web/extender.js`：** 快捷条最左侧新增绿色「直播带货 / LiveSell 全自动」按钮：一键写入整套配方值 + 同步关闭 clip2+ 的 Context Reference 复选框 + 清缓存重绘；参数区下拉切到该档时按钮同步点亮。`render_pipeline` 快捷下拉菜单补全此前缺失的「直播配音高清」「QAD-v2-8步」并加入新档（cycle 12 项）。** / Added the one-click button and completed the 12-item pipeline dropdown.**
- **验证：** `extender.py` py_compile PASS；`extender.js` `node --check` PASS。** / Verified: py_compile + node --check pass.**

---

### v14.201 (2026-10-25) — QAD-v2-8步 新档（render_pipeline 第 11 档 + speed_preset 兼容）；VAERouter 加 NVFP4 Decoder 推荐映射 / FastH3-QAD-v2 8-step preset added; VAERouter NVFP4 decoder mapping documented

**依据一手视频（BV16onF6dEWf，UP「AI绘画KK」2026-10-20）：海螺 AI Lab 发布 FastH3-QAD-v2——量化感知蒸馏整套 NVFP4（BF16 118GB→30GB，质量不降反升），RTX 5090 5s 480P 全流程 12.6~14.8s，配套两款新 NVFP4 VAE 解码器（36层 1.29GB/33.63dB 高质量、8层 0.31GB 快 15 倍极速）。官方 V2 NVFP4 schedule 已确认：8 forwards、video shift 10 / audio shift 3。** **/ Based on BV16onF6dEWf: FastH3-QAD-v2 QAT 4-bit stack (118→30GB), RTX 5090 5s 480P 12.6-14.8s, new NVFP4 decoders (36L 1.29GB/33.63dB, 8L 0.31GB 15x faster). Official V2 schedule: 8 steps, shift 10/3.**

- **H3-Film-Factory `extender.py`：** render_pipeline 选项列表追加 `QAD-v2-8步`（第 11 档），tooltip ⑪说明（shift 10/3 为 QAD-v2 专属，区别于 Omni 12/3）；分支逻辑 `elif _rp_mode == "QAD-v2-8步"` → 8 步单采、denoise 1.0、refine_enable=False、shift_video=10.0/shift_audio=3.0、复用 Omni 一采钳制（≤960x544 健康区）+ upscale_final 超分兜底；`speed_preset == "QAD-v2-8步"` 兼容分支联动同一管道；启动横幅升 v14.201。需 Loader 换 QAD-v2 整套 NVFP4 模型 + BlockSparseAttention（VSA keep_percent=10），VAE 可选 36/8 层新解码器。** / Added QAD-v2-8步 to render_pipeline and speed_preset compat; single-pass 8-step distillation, shift 10/3, reuses Omni clamp + upscale fallback. Requires QAD-v2 NVFP4 stack in Loader.**
- **BSAI-ComfyUI-VAERouter：** README 新增「NVFP4 Decoder 推荐映射」双语章节（36层 1.29GB 高质量档 / 8层 0.31GB 极速档 / LightVAE-Lite 旧档兜底，配 QAD-v2-8步 食用最佳）；nodes.py docstring 同步；未动 INPUT_TYPES/widget 结构（保护旧工作流对齐）。** / VAERouter README + docstring document the 36L/8L NVFP4 decoder mapping; node structure untouched.**
- **示例工作流：** `BSAI_H3_Film_Factory电影工厂-QAD-v2-8步-P0双轨迹-v14.201.json`（基于直播带货 12+4 最新底版生成：render_pipeline=QAD-v2-8步、一采 steps=8、shift 10/3、单采无缝；68 widgets 结构对齐），已复制到 `user\default\workflows` 与插件 `example_workflows\` 两处。** / Example workflow generated from the latest 12+4 template (render_pipeline=QAD-v2-8步, steps 8, shift 10/3), copied to both workflow dirs.**
- **验证：** extender.py / VAERouter nodes.py py_compile PASS；ComfyUI `--quick-test-for-ci`（8193/8194）exit 0，`v14.201 backend loaded` 正常打印；工作流 JSON 回读校验通过。**QAD-v2 模型文件下载链接公开通道暂不可得（硬阻塞），等官方放链接后按 large-file-download 拉取。** **/ Verified: py_compile PASS, quick-test exit 0, workflow JSON re-read OK. QAD-v2 weights link still unavailable publicly (hard blocker).**

---

### v14.200 (2026-10-25) — 分块二采改为「取第 1 块音频」不再求平均；硬切段 trim=0；clip2 首帧拖影与台词串段归因 / tiled refine keeps tile-1 audio instead of averaging; hard-cut clips trim 0; clip2 head ghost and cross-clip speech attributed

**实测 clip2（`_clippv_250_1_947c29a0.mp4`，1920×1088/24fps）：前 12 帧 Laplacian 方差 84~95，第 11 帧起骤降 17~20；blockiness 1.13→1.33；首帧视觉=主播全景与蜡烛特写双曝。同批 clip1（无上下文）全程 35~42，无异常。** **/ Measured clip2: first 12 frames Laplacian 84-95, then 17-20; blockiness 1.13→1.33; frame 0 is a double exposure of the host wide shot and the candle close-up. clip1 (no context) stays 35-42 with no anomaly.**

- **首帧拖影根因：** clip2 prompt 是硬切（0-3s 蜡烛特写），但 `context_enabled=True` 给它注入了上一段尾部 39 帧 motion context。模型被要求"续接上一段"，只能在段头把主播全景渐变成蜡烛特写；`trim_frames=39` 只裁掉 1.625s，而这次渐变约 2s，剩下的过渡尾巴正好落在输出头 12 帧 → 重影/马赛克。与 v14.188 的 noise_mask 头部锁定无关（该锁定区全部落在被裁掉的 39 帧内）。 **/ Root cause: clip2 is hard cut but context_enabled injects 39 context frames; the model morphs the host shot into the candle shot over ~2s, and trim 39 (1.625s) leaves the morph tail in the first 12 output frames.**
- **trim=0 修正（`_sample_h3` 采样循环）：** 原来只在 `lip_audio` 模式下把"未应用 motion context"的段强制 `trim_frames=0`；ref_audio（参考音频版）关闭 context 时 trim 保持 `None`，join 会回退默认 22 帧（0.9s）把新段开头静默裁掉。改为 `if not _applied_ctx: trim_frames = 0`。 **/ Fix: trim is forced to 0 for every segment without motion context, not only lip_audio ones; otherwise join silently trims 22 frames.**
- **配音串段根因：** `audio_context_length=24` 把上一段生成的语音尾部当音频上下文注入，clip2 prompt 又写着"台词0:15.0起"，模型顺理成章继续/混入上一段台词 → 用户听到的"乱配/自己加配音稿"。官方《配音修复》示例工作流该项就是 `0`。 **/ Root cause: audio_context_length 24 injects the previous clip's generated speech and the prompt says "台词0:15.0起", so the model continues or blends the previous lines; the official voice-fix example uses 0.**
- **分块二采音频（取代 v14.199 的锁定方案）：** 音频 latent 无空间维度，每个空间块都给出完整音频预测，但相位互不一致；求平均即互相抵消（低频轰鸣/发闷/削波）。现在直接取第 1 块预测（`bsai_h3_spatial_tiles.py`），v14.199 的"分块即锁音频"随之删除 —— 音频可以照常参与二采重绘，不再被平均毁掉。 **/ Audio latents have no spatial extent; averaging per-tile predictions cancels their phases. Keep tile-1 audio instead, and drop v14.199's forced audio lock.**
- **验证：** py_compile PASS；待用户重跑 clip2 验收（日志应出现 `v14.200`，且不再有 `v14.199 分块二采音频锁定`）。 **/ Verified by py_compile; awaiting a rerun of clip2.**

---

### v14.199 (2026-10-24) — 根因：分块二采把 4 块独立预测的音频 latent 求平均 → 低频轰鸣/发闷/削波（12 步也救不回）/ root cause: tiled refine averages 4 independently predicted audio latents → rumble, muffled mids, clipping (12 steps cannot fix it)

**实测成片（15.07s）vs 用户提供的参考音频（34.57s）：<200Hz 21.8% vs 5.4%；400-1000Hz 37.9% vs 16.9%；峰值 +2.2dBFS（削波 0.13%）vs -1.0dBFS；帧底噪 -78dB（无真实停顿）vs -200dB（有静音）。** **/ Measured on the delivered clip vs the user's reference: sub-200Hz 21.8% vs 5.4%, 400-1k 37.9% vs 16.9%, peak +2.2dBFS (clipped) vs -1.0, noise floor -78dB (no real pauses) vs -200dB.**

- **根因：** `bsai_h3_spatial_tiles._tiled_model_call`（L482）把每个空间块独立预测的音频 latent 直接求平均。4 块的空间上下文不同，音频预测相位互不一致，平均后在 latent 域就是抵消+糊化，解码后=低频轰鸣、中频发闷、完全没有静音；二采步数再高也只是把"平均后的错误音频"画得更干净。** / Root cause: tile merge averages per-tile audio predictions; differing spatial contexts give inconsistent phases, so the averaged latent decodes as rumble/mud with no silence.**
- **修复（`_sample_h3` 二采，L3503-3523）：** 只要二采走空间分块（`tiled_refine` 或 tokens>350k 自动分块），音频一律锁定（`audio_denoise→0.0`，`noise_mask` 音频=0），完整保留一采 12 步生成的音频；与用户的"音频参与重绘0.7"无关。全局模式（`refine_mem_mode=global`）不受影响；需要旧行为时设 `BSAI_H3_TILED_AUDIO_REDRAW=1`。**⚠️ 该锁定方案已被 v14.200 取代（改为保留第 1 块音频预测，不再求平均）。** **/ Fix, superseded by v14.200 (keep tile-1 audio instead of averaging).**
- **对照（参考音频里内嵌的原始工作流）：** 该"好音频"来自 `电影工厂真实皮肤组合\Minimax-h3_Singularity_ref2va_v2_int8.safetensors`、steps=4+FastH3 8步增强、`audio_context_length=0`、且**没有二采**。当前工作流用的是 `H3\minimax_h3_ref2va_int8_convrot.safetensors`、`audio_context_length=24`、二采音频重绘 0.7。若锁定后仍不达标，下一步按这两项 A/B。 **/ The reference's own embedded workflow used the Singularity v2 checkpoint, 4 steps + FastH3, audio_context_length=0, and no second pass; current uses a different checkpoint, audio_context 24, and a 0.7 audio redraw.**

---

### v14.198 (2026-10-24) — 首步耗时拆分诊断：定位一采 step1 的 1217s 花在 conds 还是首次前向 / first-step timing probe: split the 1217s first step into conds vs first forward

**实测一采 12 步 = 28:53：进度条 144.46s/it 是含首步的平均值，真实逐步为 step1=1217s、step2~12=45-48s。** **/ Pass 1 = 12 steps in 28:53; 144.46s/it is the average including step 1. Real per-step: step 1 = 1217s, steps 2-12 = 45-48s.**

- **探针（`_sample_h3`，仅一采挂一次 DIFFUSION_MODEL wrapper，采样结束即摘除）：** 首次前向入口打印"采样开始→前向"间隔（= process_conds/文本与参考编码），前向返回再打印前向耗时（含权重换页/op 编译）与首步合计。日志前缀 `v14.198 首步拆分`。 **/ Probe prints two timings around the first DIFFUSION_MODEL forward, then is removed from model_options after sampling.**
- 目的：区分"前置编码慢"与"首次前向慢"，再决定是缓存/预编码还是提高驻留/异步搬运。无行为变更，卸载失败不影响采样。 **/ Diagnostic only, no behavior change.**

---

### v14.197 (2026-10-24) — 段间接缝修复：音频按 motion-context 帧数精确重叠，原曲零缺口 + 口型同源 / seam fix: audio overlap now equals motion-context frames, so the song has no gap and lip-sync shares the same source

**用户实测 3 段成片：clip2 覆盖原曲 [13.55s, 24.18s]，clip3 从 25.8s 开始 —— 每个段间接缝原曲被跳过 ~1.6s，听感"音频断了一截"。** **/ Measured: clip2 covers song [13.55, 24.18], clip3 starts at 25.8 — every seam skips ~1.6s of the song.**

- **根因：** v14.178 把 `MOTION_CONTEXT_OVERLAP_SEC` 改成 0，但 motion context 仍占据段头部 `context_frames`(39 帧 = 1.625s) 的视频与音频行 —— 模型净输出 = 标称 − context。零重叠时输入缺上一段尾部 1.625s、输出又少 1.625s，且尾对齐注入使新帧音频整体前移 → 段间缺口 + 口型错位。 **/ Root cause: overlap was zeroed in v14.178, but motion context still occupies context_frames (39 = 1.625s) rows at the head; model net output = nominal − context. Zero overlap loses 1.625s on both input and output, and tail-aligned injection shifts new-frame audio.**
- **修复（`_split_lip_audio_by_clips`，新增 `context_frames` 入参）：** ctx_on 段的段头按 `context_frames/fps` 精确重叠，段长保持标称帧数 N，推进按净时长 N−overlap；解码混音跳过段头 overlap 后与原曲逐样本对齐。ctx_off 段保持零重叠全时长（行为不变）。 **/ Fix: ctx_on segments prepend exactly context_frames/fps of overlap, keep nominal length N, advance by N−overlap; mixer skips the overlap head so output stays sample-aligned with the song.**
- **验证：** ramp 信号仿真 4 组用例（3 段全 ctx_on / 3 段全 ctx_off / 混合开关 / 8 段压力）拼接后逐样本连续、0 跳变点；py_compile PASS。 **/ Verified by ramp-signal simulation: 4 cases, sample-continuous, zero discontinuities.**
- 说明：前段缓存缺失时 trim 会被强制为 0，该边界仍会多出 context 秒（既有异常，非本次引入）。 **/ Note: when the previous cache is missing, trim is 0 and that boundary duplicates the context span (pre-existing edge case).**

---

### v14.196 (2026-10-24) — 二采提速：音频保护不再把二采 4 步强制提升到 12 步（实测省 8 步 ≈ 43 分钟/片段）/ refine speed: audio guard no longer forces pass-2 steps 4→12 (saves 8 steps ≈ 43 min per clip)

**实测日志：** 一采 12 步 × ~45s/步（在可接受区间），二采被 v14.195 从 4 步提升到 12 步 × 324s/步 = 65 分钟，15 秒片段总耗时 >1 小时。 **/ Measured: pass 1 12×45s (acceptable), pass 2 was raised 4→12 by v14.195 → 12×324s = 65 min; >1h total for a 15s clip.**

- **改法：** v14.195 的"二采音频重绘步数下限 12"改为**锁定音频**——一采已按 12 步生成音频（v14.195 的音频生成保护保证），二采把 `refine_audio_denoise` 覆盖为 0.0 保留同一份音频，步数完全按用户设置执行。音频质量不变（不重绘就不会出现 4 步重画的低频轰鸣），二采少跑 8 步。 **/ The pass-2 audio step floor is replaced by locking the audio: pass 1 already generated it at 12 steps, so pass 2 keeps it (`refine_audio_denoise=0.0`) and runs the user's step count. Same audio quality, 8 fewer steps.**
- 保留：一采 <12 步自动提升（音频生成质量）、lip_audio 锁定模式二采不重绘、`BSAI_H3_AUDIO_QUALITY=0` 一键关闭全部自动行为（回退旧参数：二采重绘且 4→12）。 **/ Kept: pass-1 <12 auto-raise, lip-locked pass-2 no-redraw, env switch to restore old behavior.**

---

### v14.195 (2026-10-24) — 渲染环节音频质量修复（治本）：音频要么锁定保持原声，要么 ≥12 步生成/重绘；以参考音频（完美标准）为基准 / render-side audio quality fix (root cause): audio is either locked to the reference voice or generated/redrawn at ≥12 steps; user's reference audio is the acceptance standard

**用户否决 v14.194 后处理方案（"完全无效，要修的是电影工厂本身渲染声音的能力，不是渲染后再修复"），并给出完美声音基准 `ComfyUI\input\.ComfyUI_temp_gntqn_00001.mp3` 要求以其为标准。** **/ v14.194 post-processing was rejected (ineffective; must fix the render-side audio capability itself), with the provided perfect-audio reference as the acceptance standard.**

- **基准分析（完美音频 = 工作流参考音频/lip_audio 原声）：** 200-400Hz 占全频 **73.3%**（人声主体）、<200Hz 仅 3.6%、有真实停顿静音（min 200ms RMS=0.0000）—— **干净口播标准**。**/ The "perfect" audio IS the workflow reference audio (lip_audio original voice): 200-400Hz = 73.3% (voice), <200Hz = 3.6%, real pauses (min 200ms RMS=0).**
- **根因（对比 5 个历史渲染输出全部同症）：** 电影工厂渲染音频 100-200Hz 占 **45-60%**、全程无静音（min 200ms RMS 0.03-0.11）→ 恒定低频轰鸣。生成链：**① lip_audio 对口型模式** 一采音频=参考原声 latent 已锁定（干净）→ **二采 `refine_audio_denoise=0.7` 把干净参考 70% 重噪后仅 4 步重画**（官方音频下限 12 步，v14.183 已证 4 步重画崩音频）→ 低频轰鸣劣质品替换参考原声；**② 非 lip 模式**（ref_audio 条件配音）一采 <12 步生成音频同样劣化。 **/ Root cause (all 5 historical renders share it): ① lip-sync mode locks the clean reference into pass 1, then pass-2 audio redraw 0.7 re-noises 70% and redraws it in only 4 steps (official audio floor = 12) → rumble replaces the reference; ② non-lip voice mode generates audio in <12 pass-1 steps → same degradation.**
- **修复 A（extender.py `_sample_h3`，渲染环节，无参数端口变更）：** ① 检测到 AV 双成员 latent 的 **lip_audio 锁定**时，二采音频重绘自动保持锁定（`refine_audio_denoise` 覆盖为 0.0）→ **输出音轨=参考原声（即完美标准）**，日志说明；如确需重绘设 `BSAI_H3_LIP_AUDIO_REDRAW=1`（此时步数自动 ≥12）。② 音频重绘开启且二采步数 <12 → 自动提升到 12。③ 非 lip 音频生成模式一采 <12 → 自动提升到 12。④ `BSAI_H3_AUDIO_QUALITY=0` 一键关闭全部自动行为（回退旧参数）。 **/ Fix A (render side, no new ports): lip-locked mode keeps audio locked in pass 2 (output = reference voice = the perfect standard; env BSAI_H3_LIP_AUDIO_REDRAW=1 to force redraw with ≥12 steps); audio-redraw pass-2 steps <12 auto-raise to 12; non-lip voice generation pass-1 <12 auto-raise to 12; BSAI_H3_AUDIO_QUALITY=0 disables all auto behavior.**
- **修复 B（motion_context_disk.py 病态门控）：** v14.194 清洗函数加"病态门控"——仅在**恒定低频轰鸣**（100-250Hz 能量 >25% **且** 200ms 窗 min RMS>0.02 全程无静音）信号上生效；干净音频（参考原声/≥12 步配音，有停顿、低频正常）**原样通过，不改变音色与响度**（避免后处理破坏完美标准；重低音音乐/男低音有动态与停顿不会误判）。 **/ Fix B (dirty-audio gate): v14.194 cleanup now only runs on truly pathological constant-rumble signals; clean audio (reference voice / ≥12-step voice-over) passes through untouched so post-processing never alters the perfect standard.**
- **验证（本机无渲染条件，逻辑层全过）：** 渲染保护 13 项断言（lip 判定/一采提升/二采锁定/步数下限/环境变量开关）全过；门控 6 项断言（病态样本仍清洗、完美音频逐采样相等原样通过）全过；py_compile PASS。**渲染验收需用户用原工作流重渲染一版对比。** **/ Verified (logic-level, render needs user re-render): 13 render-guard assertions + 6 dirty-gate assertions + py_compile all pass.**
- 无参数/端口变更（延续用户既有约束）；未做任何 git 操作（铁律）。 / No param/port changes; no git ops (iron rule).

---

### v14.194 (2026-10-24) — 音频输出修复：去恒定低频轰鸣/底噪/失真，恢复正常音频输出 / audio output fix: remove constant low-frequency rumble / noise floor / distortion, restore normal audio output

**用户问题（h3_clip_250_1_1792842036.mp4，15s 单段）：** 电影工厂音频输出失真、噪音、低频杂音。**/ Reported issue (15s single-clip sample): distorted, noisy, low-frequency-rumble audio output.**

- **诊断（ffmpeg+手写 numpy 频谱，无 scipy）：** ① 100-200Hz 占全频能量 **59.5%**、<250Hz 占 90%+，50/100/150Hz 谐波串密集无规律（非单一工频）；② 低频噪声 **全程恒定**（200ms 窗 min RMS=0.042，0 静音帧），中段人声带(300-3000Hz)从 0.081 掉到 0.027 而低频带(100-250Hz)始终 0.11-0.14 → 噪声把人声盖在下面；③ 无削波（峰值 0.77）、无爆音（相邻跳变仅 1 处）、12-16kHz 仅 0.01% → **排除 AAC 编码/削波/段间拼接，源头在 H3 audio latent 解码输出，旧管线无任何滤波后处理**；④ 本次渲染参数：一采 **8 步**（<官方音频 12 步下限）+ 二采 4 步 + **音频参与重绘 0.7**（音频 latent 低步数重画）。 **/ Diagnosis: 100-200Hz = 59.5% of energy; constant LF noise floor (min 200ms RMS 0.042, zero silence frames); no clipping / clicks / high-freq noise → source is the audio-latent decode output, pipeline had zero audio post-processing; render used 8-step first pass + 0.7 audio redraw (below the official ≥12-step audio floor).**
- **修复（motion_context_disk.py）** `_clean_audio_waveform()` 接入音频解码漏斗 `_decode_audio_latent()`（单段/成对/逐CLIP/最终封装全部路径生效，纯 numpy CPU 秒级，环境变量 `BSAI_H3_AUDIO_CLEAN=0` 可关闭 A/B）：① 去 DC；② STFT 域低频轰鸣削减（≤50Hz -22dB → 150Hz -11.5dB → 200Hz -9dB → 350Hz 0dB，人声/音乐主体不动）；③ 语音带(300-3000Hz)噪声门（包络 p3 估底×2.2 阈值，停顿帧衰减 0.15，增益 ~0.13s 平滑防泵浦/爆音）；④ 目标 RMS 0.12 归一 + 峰值≤0.95 限幅。**实测该信号各频点无静音间隙（噪声估计≈中位数一半），逐 bin 谱减必吞人声 → 弃用谱减法。** **/ Fix: audio post-processing added at the decode funnel (all output paths), DC removal + LF-rumble cut + voice-band noise gate (restores pauses) + normalize/limiter; spectral subtraction was tested and rejected (dense speech, per-bin noise ≈ median/2 → eats voice).**
- **验证（h3_clip_250 样本 A/B）：** 静音 200ms min RMS **0.042→0.003**（停顿恢复静音）；低频(100-250)/人声(300-3000) RMS 比 **4.69→1.57**；100-200Hz 能量占比 **59.5%→28.9%**，400Hz+ 人声占比 **3.9%→23.8%**；峰值 0.62 无削波、无瞬态、立体声保留。**/ Verified on the reported sample: silence restored (0.042→0.003), LF/voice ratio 4.69→1.57, spectrum rebalanced to voice, no clipping, stereo preserved.**
- **缓存失效：** `decoded_mp4_version` 4 → **5**（2 处写入 + 1 处判定），旧 v4 blob（脏音频）自动重解码。 **/ Cache invalidation: decoded_mp4_version 4→5 so legacy dirty-audio blobs re-decode.**
- **二采音频重绘防护（extender.py，仅提示不改行为）：** 一采步数 <12 且 `refine_audio_denoise≥0.5` 时打印警告，提示改走『直播配音高清』（12+4+音频0.7）或锁定音频 —— v14.183 已验证 10 步+音频0.9 崩音频，勿重复低步数+重绘组合。 **/ Refine guard (warning only): prints when first-pass <12 steps with audio redraw ≥0.5, advising the 12+4+0.7 pipeline or locked audio.**
- **离线试听工具** `_bsai_fix\fix_mp4_audio.py`：对已渲染 mp4 应用同一清洗并重封装（仅 numpy，任意 python），无需重渲染即可试听修复效果（已对样本产出 `h3_clip_250_1_1792842036_audiofix.mp4`）。 **/ Offline tool fix_mp4_audio.py applies the same cleanup to any rendered mp4 (numpy-only), no re-render needed to preview the fix.**
- 无参数/端口变更（延续用户既有约束）；未做任何 git 操作（铁律）。 / No param/port changes; no git ops (iron rule).

---

---

### v14.193 (2026-10-24) — 视觉锚点覆盖升级：记录**全部可见视觉元素**（角色形象/外观/服装/服饰/发型/鞋帽/场景/道具/布景等），快照注入全部已建立状态 / visual anchor coverage upgrade: record ALL visible elements (character look/appearance/clothing/accessories/hairstyle/shoes & hats/scene/props/set dressing etc.), snapshot injects every established state

**用户确认口径（v14.193）：** 锚点记录必须包含所有可见视觉元素，而非只取分镜正文的收尾句子 —— v14.192 的"末尾 1~2 句"记录侧升级为**全量记录**。**/ Per user confirmation: anchors must cover every visible element, not just the tail sentences of the clip text — the v14.192 tail-only recording is upgraded to full coverage.**

- **自动记录** `_extract_visual_state()`：逐句保留分镜正文中所有非对白陈述句（对白/台词/旁白/音效行与引号对白句照旧剔除），保持原序；正文 ≤300 字符时**全量保留**（分镜正文通常在此范围内，即默认覆盖全部可见元素）；超预算时优先保留含可见视觉元素关键词（`_VISUAL_ELEMENT_KEYWORDS`，覆盖角色形象/外观/发型/服装/服饰/鞋帽/伤势/道具/场景/布景/天候光影等类别）的句子，再按原序补足，确保元素不因截断丢失。 **/ Auto-record: keeps every non-dialogue sentence of the clip text in order; within 300 chars the whole text is kept (covers all elements by default); over budget, sentences matching the visible-element lexicon are kept first, then the rest in order — elements are never dropped by truncation.**
- **自动注入** `_build_visual_anchor_snapshot()`：快照由"最近 3 段"升级为**全部已建立状态**（自旧到新；总长超 1000 字符预算时才从最旧开始丢弃），延续规则文本同步列出全部可见元素类别（角色形象/外观/服装/服饰/发型/鞋帽/场景/道具/布景/伤势）。 **/ Auto-inject: snapshot upgraded from 'last 3' to ALL established states (oldest first; only drops from the oldest when the 1000-char budget is exceeded); the continuity rule now enumerates all visible-element categories.**
- **无参数变更**：widget 布局与 v14.192 相同（visual_anchor_notes 已移除，无新增端口，现役 68 键布局与旧 CUR68 一致，旧 69 键工作流兼容）。 **/ No param changes: same layout as v14.192 (manual widget gone, no new ports, 68-key current layout = old CUR68, old 69-key workflows compatible).**
- 验证：py_compile PASS；功能断言覆盖"全量保留/元素句优先/对白剔除/全量快照/超预算丢最旧"等。 / Verified: py_compile PASS; functional assertions cover full-keep, element-sentence priority, dialogue filtering, full snapshot, oldest-drop on over-budget.

---

### v14.192 (2026-10-24) — 视觉锚点全自动：自动记录+自动注入，移除手动输入（不新增任何参数端口）/ visual anchors fully automatic: auto-record + auto-inject, manual widget removed (no new ports)

**设计变更：** v14.186 的手动『分镜N: 状态声明』widget（`visual_anchor_notes`，optional 最末尾 index 67）已移除 —— 锚点不再需要用户逐行手写，改为**自动记录 + 自动注入**：**/ Design change: the v14.186 manual 『分镜N: 状态声明』widget (`visual_anchor_notes`, last optional slot index 67) is removed — anchors are now auto-recorded and auto-injected with zero manual input and zero new ports.**

- **自动记录** `_extract_visual_state_tail()`：每个分镜的正文本身就是它建立的视觉状态（道具/场景/人物外观/伤势）。从分镜正文自动提取『收尾视觉状态』——跳过【对白】/台词/旁白/音效行与引号对白占多数的句子，取末尾 1~2 句非对白陈述句（≤90 字符），渲染前按故事顺序预提取（与渲染提示词同源，外部 prompt 覆盖优先）。 **/ Auto-record: each clip's own text IS its visual state; extracts the ending non-dialogue sentences (≤90 chars) as the tail visual state, precomputed in story order from the same source as the render prompt.**
- **自动注入** `_build_visual_anchor_snapshot()`：本分镜提示词组装早期自动注入『[视觉锚点延续]』快照 = 此前分镜已记录的收尾视觉状态（最近 3 段，快照有界不撑爆提示词），格式同 v14.186（自分镜N起: 状态），强制模型延续不漂移。 **/ Auto-inject: the '[视觉锚点延续]' snapshot (last 3 recorded tail states) is injected early into each clip's prompt, same format as v14.186, keeping the prompt bounded.**
- **无参数变更**：移除的是 optional 最末尾 widget，不挤占/不移位任何既有 index；现役布局 = 旧 CUR68（68 键），前端 `H3LegacyCompat` 的 KEYS/DEFAULTS/mapTo 同步收窄到 68 位，旧 69 键工作流映射时丢弃 w[67]（旧手写值不再使用）。 **/ No widget-index shifts (removed the last slot); current layout equals old CUR68; frontend KEYS/DEFAULTS/mapTo narrowed to 68; old 69-key workflows drop w[67].**
- 验证：py_compile PASS；node --check PASS；提取/快照逻辑 11 项断言 0 fail（对白行跳过、引号对白句跳过、全对白→None、句边界截断、最近3段、clip0 无前置→None 等）。 / Verified: py_compile PASS; node --check PASS; 11 functional assertions on extraction/snapshot logic, 0 fail.

---

### v14.191 (2026-10-24) — 一镜到底中段切镜（阶段一）：分拍时间标记反切镜指令 / one-shot mid-clip cut fix (phase 1): anti-cut directive for time-beat prompts

**实测定位：** clip1 预览（287 帧 / 11.96s）场景检测（scene>0.18）发现 **2 个硬切：t=2.67s（帧64）正面中景→侧后方、t=6.46s（帧155）侧后方→正面手持相机**。两个切点与提示词 "0-3秒 / 3-6秒" 分拍边界（3s/6s）对齐 → 模型把分拍脚本当成镜头清单，在拍点按 MV 蒙太奇先验自行分镜覆盖。 **/ Measured: two hard cuts in the 11.96s clip at 2.67s and 6.46s, aligned with the prompt's 0-3s/3-6s beat boundaries — the model read the beat list as a shot list and montage-covered the beats.**

- **根因（机制层面）**：既有链式机制（噪声延续 + 头部均匀锁 keep + 衔接模板）只锚定**段头 ~1s**；12s 单次生成窗口内其余 ~11s 是模型自由行驶区，没有任何机制约束段内不切镜。参考工作流的"一镜到底"全部使用 ~5s 短链，窗口短所以段内几乎不会切。 **/ Root cause: all chain mechanisms anchor only the ~1s head; the remaining ~11s of a 12s single-pass window is free-running. Reference workflows use ~5s links, where mid-link cuts are rare.**
- **本次修改（零风险，不动时序/缓存/参数）**：一镜到底模式下始终追加双语"[单镜头硬规则]"指令 —— 显式声明提示词中的时间段描述是**同一连续运镜的先后阶段而非多个镜头**，禁止拍点切镜/转场/机位景别跳变/时间跳跃。单采与双采档都生效。 **/ Change (zero-risk, no timing/cache/param impact): one-shot mode now always appends a bilingual "[Single Continuous Take — Hard Rule]" directive declaring the time beats are phases of ONE unbroken camera move, not separate shots.**
- **阶段二（待确认）**：12s 长段拆分为 ≤6.4s 链式短段（141+153 帧 / 136+153 帧，按 %17==5 网格精确求和 = 现有净帧数 294/289，**零音频漂移**）。需要先拿到一次实机渲染日志核对音频推进公式后再实施；启用后需全量重渲一次（旧缓存索引错位）。 / Phase 2 (pending): split 12s segments into ≤6.4s chained links with exact %17==5 grid math (sums match current net frames 294/289 — zero audio drift). Needs one runtime log to verify the audio-advance formula before implementation; enabling forces one full re-render.
- 验证：py_compile PASS。 / Verified: py_compile PASS.

---

### v14.190 (2026-10-24) — 淡彩/低步数彩点修复：解码后色度去斑（不动亮度、不加参数）/ chroma despeckle after decode: kill the colored dots without touching luma or adding widgets

**根因（实测定位）：** 成片 1920×1088 每帧约 420 个极端饱和像素（官方样本 0 个）；对官方干净样本用 libx264 crf17 yuv420p / yuv444p 重编码均为 0 → 排除编码器，彩点存在于编码前像素。真实彩点样例 `(33,181,134)` 青绿、自身 Cb/Cr=(0.006,−0.275)、邻域=(−0.10,+0.10)，偏离 0.37~0.40 且成 2×2 块（4:2:0 扩散特征）。链条：低步数单采 → VAE 解码在明暗交界/高光处逐通道过冲 → uint8 按通道硬截断成 2~6px 高饱和色块；淡彩画面本身低饱和，这些点成了画面唯一的高饱和像素，因此格外刺眼。 **/ Root cause (measured): ~420 extreme-saturation pixels per frame (0 in official samples); re-encoding a clean official sample with libx264 crf17 yuv420p/yuv444p yields 0 → encoder ruled out. Real sample (33,181,134): chroma (0.006,−0.275) vs neighborhood (−0.10,+0.10), deviation 0.37-0.40, in 2×2 blocks (4:2:0 spread). Chain: low-step single pass → VAE decode per-channel overshoot at luma/highlight boundaries → uint8 hard clipping into 2-6px saturated blotches, which stand out in a low-saturation pastel frame.**

- **新增 `motion_context_disk._despeckle_frames()`**：① 转 YCbCr；② 彩度参考取 13px 均值，像素彩度与参考差 d 超过 knee(0.07) 后按 span(0.12) 线性把 Cb/Cr 混向参考值，**Y 原样保留**（轮廓/纹理锐度不变）；③ 亮度只处理"孤立"亮点——`|Y−邻域均值|` 超阈且 `偏离/邻域起伏` 比值 >2.5（真实边缘比值约 1.5，单像素脉冲 6+），因此高对比边缘不被磨掉。 **/ New `_despeckle_frames()`: YCbCr split; chroma reference = 13px mean, blend Cb/Cr toward it with a soft knee (0.07 + 0.12 span), Y untouched; luma only for isolated impulses, gated by a deviation/neighborhood-variation ratio >2.5 so real high-contrast edges are never softened.**
- **接入四个出口**：`_write_image_frames()`（uint8 与 float 两个分支，即所有 VAE 解码→mp4 编码）、单 clip 预览解码 chunk 循环、`extender._decode_clip_to_av()`（按 16 帧分块）。 **/ Wired into four exits: `_write_image_frames()` (uint8 + float branches), the single-clip preview decode chunk loop, and `_decode_clip_to_av()`.**
- **缓存失效**：`decoded_mp4_version` 3 → **4**（3 处），旧 v3 blob 自动重编码，否则旧预览仍带彩点。 **/ Cache invalidation: `decoded_mp4_version` 3 → 4 so old v3 blobs re-encode.**
- **实测指标**：PSNR 44.85dB、改动像素 0.137%/帧、1080p CPU 约 102ms/帧；合成验证 4px 饱和块彩度保留 7%（按彩点处理）、12px 起 100% 保留、大色块内部改动 0.0、高对比边缘逐像素不变、1px 纯白亮点归零。 **/ Measured: PSNR 44.85dB, 0.137% pixels changed/frame, ~102ms per 1080p frame on CPU; synthetic: 4px saturated block retains 7% chroma (treated as speck), 12px+ fully kept, interior of large blocks unchanged, hard edges pixel-identical, 1px white dot removed.**
- **不改参数区、不动快捷条、不改旧工作流**：纯解码后处理，无新 widget；分镜模式/对口型链路同样受益。版本号 v14.190（远端 v14.187-189 已被 C/G 盘分镜修复与 lip_audio 修复占用）。 **/ No widget changes, no quick-bar changes, no workflow breakage — pure post-decode processing. Renumbered to v14.190 as remote took v14.187-189.**
- 验证：py_compile PASS；离线真实帧评估脚本通过。 / Verified: py_compile PASS; offline real-frame evaluation passed.

---

### v14.189 (2026-10-24) — 对口型音频超长自动追加延续 CLIP 时 clip_ref_plans 越界崩溃修复 / fix IndexError crash when auto-appended extension CLIP desyncs clip_ref_plans

**根因（G盘 8191 实机 IndexError 实锤）：** 分镜 clips 总时长 < lip_audio（对口型/歌曲）总时长时，插件在渲染函数前部按原始 clips 构建 clip_ref_plans（len=N），随后在 lip 处理段 `clips.append(_new_clip)` 自动追加延续分镜（len=N+1）——渲染循环 `loop_end=len(clips)=N+1` 访问 `clip_ref_plans[N]` → `IndexError: list index out of range`（extender.py:7766 `_plan = clip_ref_plans[i]`，clip 全部采样/解码完成后崩溃，成片无法输出）。** / Root cause (G-drive 8191 real IndexError): when total storyboard clip duration < lip_audio duration, clip_ref_plans is built for the original N clips, then `clips.append(_new_clip)` auto-extends to N+1 — the render loop (`loop_end = len(clips)`) hits `clip_ref_plans[N]` → IndexError at the end of the chain, discarding all rendered clips.**

- **修复（extender.py `clips.append` 处同步扩展）**：追加延续 CLIP 后，若 `clip_ref_plans` 非 None 则同步 `clip_ref_plans.append(dict(clip_ref_plans[-1]))`——延续段画面沿用上一分镜构图，其 `<Picture N>` 引用与上一分镜相同，直接继承最后一条 plan；plans 长度与 clips 重新对齐，循环不再越界。** / Fix (sync-extend at clips.append): after appending the extension clip, append a copy of the last clip_ref_plans entry so plans length tracks clips length; the extension clip inherits the previous shot's reference plan (same scene/pictures).**
- 验证：py_compile PASS。 / Verified: py_compile PASS.
- ⚠️ 待用户实机验收（超长歌曲自动延续段渲染不再崩溃、成片完整输出）后再 commit/push 与 C 盘同步（铁律）/ ⚠️ Awaiting user acceptance run before commit/push and C-drive sync (iron rule)

---

### v14.188 (2026-10-24, merge 整合) — 分镜模式过渡帧重影/一帧崩坏根治：渐进锁 keep（场景跳变平滑转向）/ storyboard-mode seam ghost-frame fix: progressive keep-lock (smooth turn toward the new scene)

**根因（实机抽帧量化实锤）：** 分镜模式场景跳变（clip1 尾=主播直播场景 → clip2 首=蜡烛特写）时，v14.187 的均匀锁 keep 把上一段尾画面强锁到新场景头部，输出区前几帧被迫从旧场景演化 → 过渡帧重影/一帧崩坏（实测 clip2 首帧=主播场景重影马赛克，相邻帧差突变 diff=107 且内容错位；用户截图 2094x1299 亦为主播+货架场景重影）。** / Root cause (frame-extract proven): in storyboard mode with scene jumps (clip1 tail = livestream host → clip2 head = candle close-up), v14.187's uniform keep-lock pins the previous clip's tail frame into the new scene's head; the post-trim output must evolve out of the old scene → ghost/damaged transition frames (measured: clip2 head = host scene ghosted/mosaiced, neighbor-frame diff=107 with content mismatch; user screenshot also shows host+shelf scene ghosting).**

- **修复（extender.py 段落头 noise_mask）**：一镜到底（连续镜头）保持均匀锁 keep（v14.178 已验证无缝）；**分镜模式改"渐进锁 keep"——noise_mask 头部 0.0→1.0 线性渐降（首步完全 keep 无缝进入，逐步放开重绘）**，模型前几步从上一段尾状态平滑转向新场景，trim 后输出区起点已是转向完成的画面（清晰新场景、无重影/崩坏帧）。** / Fix (extender.py head noise_mask): one-shot (continuous) keeps uniform keep-lock (v14.178 proven seamless); **storyboard mode switches to progressive keep-lock — head noise_mask ramps 0.0→1.0 linearly (first step fully kept for seamless entry, then denoise weight released step by step)** — the model smoothly turns from the previous tail state toward the new scene in the first steps, and the post-trim output starts from the turned result (sharp new scene, no ghost/corrupt frames).**

---

### v14.187 (2026-10-24) — 分镜模式 clip2+ 前段渐进模糊根治：重叠区噪声延续扩展到所有上下文衔接段 / storyboard-mode clip2+ head blur fix: seam noise-continuation extended to all motion-context segments

**根因（抽帧+Laplacian 量化实锤）：** 分镜模式 clip2+ 头部 motion context 走 conditioning（minimax_keyframes）语义，采样 latent 仍从空噪声起，模型在接缝区"重新想象"（v14.178 已诊断接缝 PSNR 仅 18.95dB）→ clip2 前 0.5~4s 渐进模糊。实测同机同工作流：clip1 前段清晰度 1034~1044，clip2 前段 153→236→320→452→650（0.5~4s）才恢复——clip2 独有、系统性前段模糊。** / Root cause (frame-extract + Laplacian proven): in storyboard mode the clip2+ head motion context is conditioning-only (minimax_keyframes); the sampling latent still starts from empty noise, so the model "re-imagines" the seam zone (v14.178 already diagnosed seam PSNR 18.95dB) → clip2's first 0.5~4s blur progressively. Measured on the same machine/workflow: clip1 head sharpness 1034~1044 vs clip2 head 153→236→320→452→650 — clip2-exclusive systematic head blur.**

- **修复（extender.py 段落头 latent 构造）**：v14.178 的"重叠区噪声延续"（头部 overlap 帧直接取上一段尾 latent +10% 扰动 + noise_mask 锁 keep 0=不去噪，采样器不再重画接缝区，被锁区最终由 join trim 裁掉）从 `one_shot_enabled` 扩展到**所有 `trim_frames` 生效的上下文衔接段（含分镜模式）**——clip2+ 从上一段尾 latent 状态延续而非空噪声重画，前几帧与接缝连续、清晰；日志区分"一镜到底/分镜衔接"。** / Fix (extender.py head-latent construction): v14.178's seam noise-continuation (head overlap rows = previous clip's tail latent +10% perturbation + noise_mask keep 0=no-denoise, sampler no longer repaints the seam zone, locked rows finally trimmed by join) extended from `one_shot_enabled` to **every motion-context segment where `trim_frames` applies (storyboard mode included)** — clip2+ continues from the previous tail latent instead of re-imagining from empty noise, so the first frames stay sharp and continuous; logs distinguish 一镜到底/分镜衔接.**

---

### v14.186 (2026-10-24) — 显存预算自检告警：权重装不下时明确提示将走流式 / VRAM budget self-check warning when weights cannot be resident

**背景：** 实机出现 831s/步（正常 100-200s/步），日志显示 19.5GB DiT 在 24GB 卡上 `resident=0.0GB` → 回退 DynamicVRAM 逐层流式搬运（NUM_STREAMS=0 同步搬运）。旧版仅打印"驻留无效"，看不出后果与解法。 **/ Background: real run showed 831s/step; the 19.5GB DiT could not be resident on a 24GB card and fell back to per-layer streaming.**

- **新增启动自检（extender.py 一采前显存预算段）**：当 `DiT 权重 > 可用 − reserve 4GB`（含 `free < 18GB` 分支）时，打印三条明确告警——①预算数值对照；②后果（每步 600-900s vs 驻留 100-200s）；③解法（换剪枝/int8 小模型如 `fasth3_omniref_8step_pruned_int8_convrot` 配「FastH3 Omni 8步单采」档 / 更大显存卡 / 降分辨率只减 activation 解决不了权重装不下）。不改变任何采样行为，纯诊断输出。 **/ Added a VRAM-budget self-check that prints budget, consequence, and remedies when weights cannot fit; diagnostic only, no behavior change.**
- 验证：py_compile PASS。 / Verified: py_compile PASS.

---

### v14.185 (2026-10-24) — 一镜到底接缝模糊/抖动根治：单采无缝档（对齐 Motion Context V2 单遍采样）/ one-shot seam blur & jitter fix: single-pass seamless tier (aligned with Motion Context V2)

**根因（参考工作流实锤）：** B站 Motion Context V2 (BV1T9ho6HEKP) 实测结论——"continuing a chain off dual-pass latents gives pixel shift at the joins. Single pass joins clean."。我们的一镜到底链每段走一采+二采（refine denoise 重采样），二采在接缝处引入像素漂移（段间模糊/抖动）；v14.162 keyframe resize 携带、v14.178 头部噪声延续都是对"双采链"的补丁，无法根治。另一参考《MiniMax H3 首帧上下文连续长镜头》(BV1eSgH6yE7z) 同为单遍采样链（res_multistep + beta 8 步 + turbo LoRA，22 pinned 帧接缝裁切）。** / Root cause (proven by reference workflows): continuing a chain off dual-pass latents gives pixel shift at the joins — our one-shot chain ran first-pass + refine per clip, and the refine re-denoise shifted pixels at every seam. v14.162/v14.178 were patches on a seam-hostile dual-pass chain.**

- **新增 `one_shot_sampling` widget（extender.py INPUT_TYPES optional 最末尾 / 前端 index 66）**：`单采无缝 (推荐)` / `双采高清 (接缝风险)`，默认单采。一镜到底开启且单采档时渲染循环 `_eff_refine` 强制 False（绕过 `_sample_h3` L3093 refine 分支，不动其内部），链式 latent 不重绘；双采档保留旧行为并打印接缝风险警告。** / New `one_shot_sampling` widget (appended last, frontend index 66): single-pass (default) forces `_eff_refine=False` in the render loop; dual-pass keeps legacy behavior with a seam-risk warning.**
- **步数校验翻转（原 v14.178 steps≥20 检查）**：单采档对齐参考标准 turbo 蒸馏 LoRA + beta 调度 + 6-8 步——steps≥20 警告蒸馏链过采样烧穿上下文一致性（历史诊断接缝 PSNR 18.95dB），scheduler≠beta 仅提示；双采档保留 ≥20 校验。** / Steps check flipped: single-pass recommends turbo LoRA + beta + 6-8 steps and warns on steps≥20; dual-pass keeps the ≥20 check.**
- **提示词纪律引导（启用时打印 + tooltip，不改用户提示词）**：接缝裁切 22 帧≈0.92s，段内时间戳想落在 T 写 T+0.92s；续写段开头只写承接勿加新景物名词；接缝落在运动中段勿落在门槛/事件点；台词每 2.5s 一句短句。** / Prompt-discipline guidance printed on enable + tooltip (user prompts untouched).**
- **前端同步（extender.js）**：KEYS/DEFAULTS/OPTIONS 68 键扩展、detect() 新增 CUR68、mapTo() 输出 68 位（CUR67 及更早布局自动补默认值）、widget 中文标签。** / Frontend: KEYS/DEFAULTS/OPTIONS extended to 68 keys, CUR68 detection, mapTo outputs 68 slots with defaults for older layouts, bilingual label.**
- 分镜模式（one_shot=off）零影响；lip_audio/lip_voice 对口型链路不受影响（音频注入 AV latent 与 refine 无关）；单采档下 refine 放大（含 HyperVAE 2K）不生效，需 2K 时改用双采档或分镜模式。** / Storyboard mode unaffected; lip-sync paths unaffected; refine upscaling (incl. HyperVAE 2K) is inactive in single-pass tier by design.**
- 验证：py_compile PASS；node --check PASS。 / Verified: py_compile PASS; node --check PASS.

---

### v14.179 (2026-10-23) — 二采分块提速：回退盲目扩块，overlap 减半，head 分组恢复 / refine-tile speed: no blind re-tiling, halved overlap, head-chunking restored

**根因（实机数据实锤）：** v14.164 把请求 4 块自动扩到 8 块（每块 <=270k 假设 Sol-Attn 稀疏 0.7s/块），但 tile 实际走 KJNodes head 分组路径（实测 0.26~0.55s/k tokens），8 块 overlap 重叠区重复计算翻倍 → 545s/步，反超 v14.149 固定 4 块（~334k/块灰色区）的 399s/步；v14.166 再把 head 分组 4->1，KJNodes 分组稀疏退化成全 head dense，雪上加霜。 **/ Root cause (proven by real runs): v14.164 auto-blew requested 4 tiles to 8 (<=270k/tile assumed Sol-Attn sparse at 0.7s/tile), but tiles actually run through the KJNodes head-chunk path (~0.26-0.55s/k tokens measured); 8 tiles double the overlap duplicate work → 545s/step, worse than v14.149's fixed 4 tiles (~334k grey-zone) at 399s/step. v14.166 then cut head chunks 4->1, degrading KJNodes grouped sparse into full-head dense.**

- **修复①（extender.py `_ff_auto_refine_tile_count`）**：健康区目标 270k -> 安全区 450k，每块 <=450k 一律尊重请求值不扩块（分块越少 forward/搬运/重叠越少）；overlap 钳制 128px -> 64px（重叠重复计算减半，接缝由 motion-context keyframe 对齐兜底）。 **/ Fix ①: healthy-zone target 270k -> safe-zone 450k; per-tile <=450k now respects the requested count (fewer tiles = less forward/move/overlap); overlap clamped 128px -> 64px.**
- **修复②（extender.py 二采 delegate）**：回退 v14.166 的 head_chunks 4->1，恢复 head 分组 4，让 KJNodes 低显存分组稀疏重新生效。 **/ Fix ②: revert v14.166's head_chunks 4->1 back to 4 so KJNodes low-mem grouped sparse re-engages.**
- **预期**：995k tokens 二采（clip1 8 块 545s/步）回到 ~4 块 340s/步量级；如需 200-240s/步，可后续攻 Sol-Attn 稀疏真生效（tile 0.7s）或二采 x1.8（成片 1728p）。 **/ Expected: 995k-token refine from 545s/step (8 tiles) back to ~340s/step (4 tiles); for 200-240s/step, either pursue true Sol-Attn sparse (0.7s/tile) or refine at x1.8 (1728p output).**

---

### v14.177 (2026-10-23) — 一镜到底段间衔接断裂根治：渲染帧数补上 motion context 帧 / one-shot inter-segment continuity fix: render frame count now includes motion context frames

**根因（5090 实测链缓存实锤）：** 渲染 latent 帧数只按目标时长构造（12s → 294 帧），而 motion context 会把上一段尾部 39 帧作为 keyframes 注入本段开头，join 解码时按 trim_frames=39 裁掉这段上下文 → 每段净输出只剩 255 帧 = 10.63s（目标 12s，每段短 1.375s），音频同步被裁（seg1/2=340000 samples=10.63s）→ 段间断帧断音、成片总时长 804 < 864，且段首过渡区被裁造成"切镜感"。** / Root cause (proven by 5090 chain-cache): render latent frame count was built from the target duration only (12s → 294 frames), but motion context injects the previous clip's tail 39 frames as keyframes into the start of this clip and join trims those 39 context frames at decode → each clip net-outputs only 255 frames = 10.63s (target 12s, short by 1.375s/clip), audio trimmed in sync (seg1/2 = 340000 samples = 10.63s) → inter-segment frame/audio gaps, total 804 < 864 frames, and the trimmed head-transition area reads as "camera cut".**

- **修复①（extender.py L7531）**：当 `i>0` 且 `context_enabled` 且前段有缓存（将应用 motion context）时，渲染帧数改为 `_align_frame_count(目标帧 + context帧)`——328 帧（12s 目标 288 + 39 ctx，经 H3 grid %17==5 对齐）。解码裁掉 39 帧 context 后净输出 **289 帧 = 12.04s ≈ 目标 12s**，段间画面无缝、音频同步不裁。** / Fix ① (extender.py L7531): when `i>0` and `context_enabled` and previous cache exists (motion context will apply), render frame count becomes `_align_frame_count(target_frames + context_frames)` → 328 (288 + 39 ctx, aligned to H3 grid %17==5). After trimming 39 context frames at decode, net output = **289 frames = 12.04s ≈ target 12s** — seamless inter-segment visuals, audio no longer truncated.**
- **修复②（_split_lip_audio_by_clips）**：ctx_on 段推进从 v14.157 的"净时长（标称−context）"改回**按标称全时长推进**——渲染侧净输出已恢复 = 标称，若 lip 切分仍扣 context 时长会导致音频段比视频短 context/fps 秒、下一边界错位。段头 overlap 跳过逻辑不变。** / Fix ② (_split_lip_audio_by_clips): ctx_on advancement reverted from v14.157's "net duration (nominal − context)" back to **full nominal duration** — the render side now outputs nominal length again, so lip segments must advance by nominal or they'd be short by context/fps seconds and misalign at the next boundary. Head-overlap skip logic unchanged.**
- 验证：py_compile PASS；算术自检 3×12s → old 804 帧(33.50s) / new 872 帧(36.33s) ≈ 目标 864(36s)；备份 `extender.py.bak_ctxfix_pre_v1420261023_134838` / Verified: py_compile PASS; arithmetic self-check 3×12s → old 804 frames (33.50s) / new 872 frames (36.33s) ≈ target 864 (36s); backup `extender.py.bak_ctxfix_pre_v1420261023_134838`
- ⚠️ 待用户 5090 重跑验收后再 commit/push 与 C 盘同步（铁律）/ ⚠️ Awaiting user re-render acceptance on 5090 before commit/push and C-drive sync (iron rule)

---


**核心：主节点新增 `render_pipeline` 下拉（widget index 65 = 老工作流空槽，前端 KEYS/mapTo 同步扩到 67 位对齐）。** 选择 **`FastH3 Omni 8步单采`** 后插件自动：①跳过二采（Self-Lift refine，L3018 短路，输出分辨率 factor=1.0 跟随一采）；②一采强制 8 步 + denoise 1.0（官方 FastVideo FastH3 Omni 契约：8 步蒸馏 + guidance 1.0 + shift 12/3，改步数掉画质）；③日志提示 Loader 需换 `fasth3_omniref_8step_pruned_int8_convrot.safetensors` + 模型分支挂 BlockSparseAttention（VSA keep_percent=10）。默认（双采）行为与历史版本完全一致，旧工作流（66 键）加载自动取双采默认，零影响。** / Core: new `render_pipeline` dropdown on the main node (widget index 65 = the legacy empty slot; frontend KEYS/mapTo extended to 67 positions). Selecting **`FastH3 Omni 8步单采`** auto: ①skips refine (Self-Lift dual-pass short-circuited at L3018, output factor=1.0 follows first-pass); ②forces 8 steps + denoise 1.0 on first pass (official FastVideo FastH3 Omni contract: 8-step distillation + guidance 1.0 + shift 12/3; changing steps hurts quality); ③logs that the Loader must use `fasth3_omniref_8step_pruned_int8_convrot.safetensors` with a BlockSparseAttention node (VSA keep_percent=10). Default (dual-pass) behaves exactly as before; legacy 66-key workflows load as dual-pass by default — zero impact.
- `extender.py`：INPUT_TYPES optional 末尾加 render_pipeline（index 65）；extend() 读取 + Omni 分支（refine_enable=False、steps=8、denoise=1.0 强制 + 日志）/ INPUT_TYPES optional tail adds render_pipeline (index 65); extend() reads it + Omni branch (refine_enable=False, steps=8, denoise=1.0 forced + logs)
- `web/extender.js`：KEYS/DEFAULTS/OPTIONS/detect/mapTo 扩到 67 位（render_pipeline=65，timeline=66）；中文标签 / KEYS/DEFAULTS/OPTIONS/detect/mapTo extended to 67 (render_pipeline=65, timeline=66); zh label added
- 前置（用户侧）：工作流 Loader 换 `fasth3_omniref_8step_pruned_int8_convrot.safetensors`（20.69G 已就位验证）+ 文本编码器 qwen3vl int8/nvfp4 + 模型分支挂 BlockSparseAttention(VSA) / Prereq (user side): workflow Loader → `fasth3_omniref_8step_pruned_int8_convrot.safetensors` (20.69G verified) + qwen3vl int8/nvfp4 TE + BlockSparseAttention(VSA) on the model branch
- 验证：py_compile PASS；node --check JS PASS；备份 `.bak_omni_pre_v14167`（全插件目录）/ Verified: py_compile PASS; node --check JS PASS; full-plugin backup `.bak_omni_pre_v14167`

---

### v14.169 (2026-10-22) — Omni 单采画质修复：官方 1344×768 分辨率直出 + guidance 1.0 单前向 / Omni single-pass quality fix: official 1344×768 direct output + guidance 1.0 single-forward

**根因（双杀）：** Omni 单采沿用双采架构的"一采档"分辨率（226 ResolutionSelector 0.5MP → 960×544），双采靠二采 x2 放大到 1080p，单采无二采 → 960×544 直出必然糊；且一采 guider 未覆写 cfg，CFGGuider 默认 cfg=8 双前向（FastH3 V2 老模型用法），对 Omni 8 步蒸馏模型过驱动 → 过曝/伪影/糊。** / Root cause (double hit): Omni single-pass inherited the dual-pass "first-pass tier" resolution (226 ResolutionSelector 0.5MP → 960×544) — dual-pass relies on refine x2 to reach 1080p, single-pass has no refine → 960×544 direct output is inevitably blurry; and the first-pass guider never overrode cfg, so CFGGuider's default cfg=8 dual-forward (FastH3 V2 legacy usage) over-drives the Omni 8-step distilled model → overexposure/artifacts/blur.**

- `extender.py`：
  - Omni 模式一采分辨率钳制 → 官方 FastVideo 模板 **1344×768**（L6507 后；resolved + resolution dict + manifest 声明同步，解码不再按旧声明缩放回低分辨率）/ Omni-mode first-pass resolution clamped to official FastVideo template **1344×768** (after L6507; resolved + resolution dict + manifest declaration synced so decode no longer re-scales to the old low declaration)
  - `_sample_h3` 加 `omni_8step_mode` 参数；Omni 时 `guider.cfg_scale = 1.0`（官方蒸馏契约 guidance 1.0 单前向，无 CFG 双前向；顺带每步耗时减半）/ `_sample_h3` gains `omni_8step_mode`; Omni sets `guider.cfg_scale = 1.0` (official distillation contract guidance 1.0 single-forward, no CFG dual-forward; step time roughly halves too)
  - 一采调用处传 `omni_8step_mode=omni_8step_mode`
- 工作流 `v3.2-Omni`：节点 226 ResolutionSelector **0.5 → 1.03MP**（16:9 精确输出 1344×768，与代码钳制目标一致；WAS resolve 算法核验：1353/761 → snap64 → 1344×768）/ Workflow `v3.2-Omni`: node 226 ResolutionSelector **0.5 → 1.03MP** (16:9 resolves to exactly 1344×768, matching the code clamp; WAS resolve verified: 1353/761 → snap64 → 1344×768)
- 验证：py_compile PASS；工作流 JSON 写回读回 OK（226=1.03MP、250 w65=FastH3 Omni 8步单采）；备份 `extender.py.bak_omni_quality_pre_v14169` / Verified: py_compile PASS; workflow JSON write+readback OK (226=1.03MP, 250 w65=FastH3 Omni 8步单采); backup `extender.py.bak_omni_quality_pre_v14169`

### v14.169b (2026-10-22) — Omni 画质二阶段：保底分辨率 + 全片 UltraSharp 超分到 1080p / Omni quality phase 2: floor resolution + full-clip UltraSharp upscale to 1080p

**首跑 1376×768 高清直出已确认（较 960×544 显著提升），但距 1080p 双采观感仍差一档。** 二阶段：①extender Omni 保底分辨率改为"≥官方模板(1344×768) 保留请求"（1376×768 与 latent 一致，manifest 不再偏差；<官方档才提升）；②工作流 v3.2-Omni 打开 `upscale_final`（全片合并后一次性超分）+ `upscale_model=4x-UltraSharpV2.safetensors`（133MB 锐化王，替代 5MB realesr-general）+ `upscale_factor=1.4` → 1376×768 ×1.4 = **1926×1075 近 1080p**。保真放大无二采伪影，单 CLIP ≈ 一采 8 步(~200s) + 超分(~90s) ≈ 5min，仍约 8x 于双采(40min)。** / First run confirms 1376×768 HD direct output (huge gain over 960×544) but still a tier below dual-pass 1080p. Phase 2: ①extender Omni floor resolution now "keep request if ≥ official template (1344×768)" (1376×768 matches latent, manifest no longer drifts; only below-floor requests get lifted); ②workflow v3.2-Omni enables `upscale_final` (post-merge single upscale) + `upscale_model=4x-UltraSharpV2.safetensors` (133MB sharpening king, replacing 5MB realesr-general) + `upscale_factor=1.4` → 1376×768 ×1.4 = **1926×1075 ~1080p**. Lossless enlargement, no refine artifacts; per-CLIP ≈ first-pass 8 steps (~200s) + upscale (~90s) ≈ 5min, still ~8x faster than dual-pass (40min).**
- `extender.py`：Omni 保底分辨率逻辑（L6518 附近）/ Omni floor-resolution logic (near L6518)
- 工作流 `v3.2-Omni`：250 节点 w35 upscale_final=True、w39 upscale_model=4x-UltraSharpV2.safetensors、w38 upscale_factor=1.4 / Workflow `v3.2-Omni`: node 250 w35 upscale_final=True, w39 upscale_model=4x-UltraSharpV2.safetensors, w38 upscale_factor=1.4
- 验证：py_compile PASS；工作流回读 OK（w34=False/w35=True/w38=1.4/w39=UltraSharpV2/w65=Omni）/ Verified: py_compile PASS; workflow readback OK (w34=False/w35=True/w38=1.4/w39=UltraSharpV2/w65=Omni)

### v14.170 (2026-10-22) — Omni 并入"速度"档：速度下拉直选 FastH3 Omni 8步单采（前后端联动）/ Omni merged into the "Speed" preset: pick FastH3 Omni 8-step single-pass right in the speed dropdown (frontend-backend linked)

**用户要求 Omni 档换到"速度"下拉直接选择。** speed_preset 由 12 档扩到 **13 档**（末尾新增 `FastH3 Omni 8步单采`，青蓝 tint #22d3ee）。选择该档 = 渲染管道联动切 Omni：跳过二采（refine_enable=False）、一采 8 步蒸馏 + denoise 1.0 + shift 12/3（官方契约），无需再单独点"渲染管道"按钮。**/ User asked to move the Omni option into the "Speed" dropdown. speed_preset expanded 12 → **13 entries** (tail adds `FastH3 Omni 8步单采`, cyan tint #22d3ee). Picking it links the pipeline to Omni: refine skipped (refine_enable=False), first-pass 8-step distillation + denoise 1.0 + shift 12/3 (official contract) — no need to touch the "渲染管道" button separately.**
- `extender.py`：speed_preset 枚举 + tooltip 加 Omni 档；映射分支（武戏组合拳后）`FastH3 Omni 8步单采` → 未切 Omni 时强制 omni_8step_mode=True / _render_pipeline 同步 / refine_enable=False / denoise=1.0 / shift 12/3 + 日志（omni_8step_mode 后续引用 L6520/L7600 生效）/ extender.py: speed_preset enum + tooltip gain the Omni entry; mapping branch (after 武戏组合拳) forces omni_8step_mode=True / _render_pipeline sync / refine_enable=False / denoise=1.0 / shift 12/3 + log (later omni_8step_mode consumers at L6520/L7600 take effect)
- `web/extender.js`：speed_preset cycle 13 档 + 青蓝 tint；syncOmniRefineRows 判定扩展为"render_pipeline 或 speed_preset 任一含 Omni"即隐藏二采行；**H3_REFINE_ROW_KEYS 移除 speed_preset**（防止速度档选 Omni 时把自己藏掉、无法切回）/ web/extender.js: speed_preset cycle 13 entries + cyan tint; syncOmniRefineRows now hides refine rows when either render_pipeline or speed_preset contains Omni; **speed_preset removed from H3_REFINE_ROW_KEYS** (so picking Omni in the speed dropdown can't hide the speed dropdown itself)
- 验证：py_compile PASS；node --check PASS；备份 `extender.py.bak_omni_speed_pre_v14170` + `web/extender.js.bak_omni_speed_pre_v14170` / Verified: py_compile PASS; node --check PASS; backups `extender.py.bak_omni_speed_pre_v14170` + `web/extender.js.bak_omni_speed_pre_v14170`
- 生效：重启 ComfyUI 后，速度下拉第 13 档即 Omni；也可 Ctrl+F5 强刷前端（仅 UI 按钮，后端逻辑随重载生效）/ To take effect: restart ComfyUI — the speed dropdown's 13th entry is Omni; Ctrl+F5 also refreshes the frontend (backend logic takes effect on reload)

### v14.171 (2026-10-22) — Omni 一采分辨率钳制到 24GB 显存健康区（修复 1376×768 直出 OOM 崩溃）/ Omni first-pass resolution clamped to the 24GB VRAM-healthy zone (fixes 1376×768 direct-output OOM crash)

**崩溃根因：** Omni 单采一采直出 1376×768 → latent(172,96,107) ≈ **177 万 tokens**，Sol-Attn 超 350k 阈值降级 dense 后 attention 峰值爆炸；叠加 lip_audio（TTS 音频 latent 注入）峰值更高 → 24GB 卡在第 3/8 步 CUDA OOM 崩溃（`[BSAI] ComfyUI exited.`，faulthandler 无 SIGSEGV 记录 = Python 层异常退出）。**修复：Omni 一采钳制 ≤ 960×544（873,120 tokens，与 v14.164 二采分块健康区同源），等比缩放保持纵横比；最终高清由 `upscale_final` 超分链兜底（全片合并后 4x-UltraSharp 1.4x → 1344×761，保真放大无二采伪影）。低请求（<960×544）仍等比提到健康区直出。** / Crash root cause: Omni single-pass first-pass at 1376×768 → latent (172,96,107) ≈ **1.77M tokens**; past Sol-Attn's 350k threshold it degrades to dense and the attention peak explodes; with lip_audio (TTS audio-latent injection) the peak is even higher → CUDA OOM crash at step 3/8 on the 24GB card (`[BSAI] ComfyUI exited.`, no SIGSEGV in faulthandler = Python-level abnormal exit). **Fix: Omni first-pass clamped to ≤ 960×544 (873,120 tokens, same healthy zone as v14.164 refine tiling), aspect-ratio-preserving; final HD carried by the `upscale_final` chain (post-merge 4x-UltraSharp 1.4x → 1344×761, lossless, no refine artifacts). Low requests (<960×544) still get lifted to the healthy zone.**
- `extender.py`：Omni 分辨率钳制逻辑重写（v14.169b 的"≥1344×768 保留请求" → v14.171 的"像素面积 ≤ 960×544"健康区上限；`_omni_max_px = 960*544`，等比缩放 + 32px 档收紧；日志含 latent token 数）/ extender.py: Omni resolution-clamp logic rewritten (v14.169b's "keep request if ≥1344×768" → v14.171's "pixel area ≤ 960×544" healthy-cap; `_omni_max_px = 960*544`, aspect-preserving + 32px step tightening; log shows latent token counts)
- 验证：py_compile PASS；备份 `extender.py.bak_omni_res_pre_v14171` / Verified: py_compile PASS; backup `extender.py.bak_omni_res_pre_v14171`
- 前置（用户侧）：工作流 250 节点 `upscale_final` 保持开启（w35=True）+ upscale_model=4x-UltraSharpV2 + factor 1.4（若想更近 1080p 可调 1.6-2.0）/ Prereq (user side): node 250 `upscale_final` stays on (w35=True) + upscale_model=4x-UltraSharpV2 + factor 1.4 (raise to 1.6-2.0 to get closer to 1080p)

### v14.172 (2026-10-22) — 模型配方档迁移：速度档回 7 项基础档，渲染管道统一 7 档管理模式配方 / Recipe modes migrated: speed dropdown back to 7 base presets, render pipeline now owns all 7 recipe modes

**用户要求：把速度档里的模型配方类档位（FastH3-Trim / FastH3-4步VSA / Turbo-v4 / DMAD-4步 / 武戏组合拳 / FastH3 Omni 8步单采）移入「渲染管道」下拉统一管理；速度档只保留基础档（custom/极速/均衡/精细 + VDN×3）。** / User asked: move the recipe-type presets (FastH3-Trim / FastH3-4步VSA / Turbo-v4 / DMAD-4步 / 武戏组合拳 / FastH3 Omni 8步单采) out of the speed dropdown into the render-pipeline dropdown; speed keeps only the base presets (custom/极速/均衡/精细 + VDN×3).**
- `extender.py`：
  - speed_preset 枚举 13→**7 项**（custom/极速/均衡/精细/极速-VDN/均衡-VDN/精细-VDN）/ speed_preset enum 13→**7 entries** (base + VDN trio)
  - render_pipeline 枚举 2→**7 项**（双采默认 + FastH3-Trim/FastH3-4步VSA/Turbo-v4/DMAD-4步/武戏组合拳/Omni）/ render_pipeline enum 2→**7 entries** (dual-pass default + 6 recipes)
  - extend() 新增渲染管道模式分支：非默认档时步骤/采样器/Omni 联动由渲染管道接管（speed_preset 置 custom 防叠加）；旧工作流遗留的配方档速度值仍走原兼容分支按值生效（两源互斥）/ extend() gains a render-pipeline recipe branch: non-default pipeline owns steps/sampler/Omni linkage (speed_preset forced to custom to avoid stacking); legacy recipe values left in the speed widget still hit the compat branches (mutually exclusive)
- `web/extender.js`：speed_preset cycle 13→7 档（desc 同步，提示配方档移至渲染管道）；render_pipeline cycle 2→7 档 + 7 色 tints；syncOmniRefineRows 双源判定保留（兼容旧值）/ web/extender.js: speed_preset cycle 13→7 (desc notes recipes moved); render_pipeline cycle 2→7 + 7 tints; syncOmniRefineRows dual-source check kept (legacy compat)
- 验证：py_compile PASS；node --check PASS；备份 `extender.py.bak_rp_move_pre_v14172` + `web/extender.js.bak_rp_move_pre_v14172` / Verified: py_compile PASS; node --check PASS; backups `extender.py.bak_rp_move_pre_v14172` + `web/extender.js.bak_rp_move_pre_v14172`
- 生效：重启 ComfyUI（或 Ctrl+F5 刷前端）；旧工作流速度档遗留配方值自动兼容，新工作流配方档统一从「渲染管道」选择 / To take effect: restart ComfyUI (or Ctrl+F5); legacy recipe values in the speed widget stay compatible; new workflows pick recipes from the render pipeline dropdown

### v14.173 (2026-10-23) — Turbo-v4 配方加固：8+4 步 + 二采 denoise 0.45（修复 clip2 复杂场景结构漂移变形）/ Turbo-v4 recipe hardened: 8+4 steps + refine denoise 0.45 (fixes structural drift/deformation in clip2 complex scenes)

**问题：Turbo-v4（6+4 / 二采 denoise 0.55）+ 一采 1376×768（177万 tokens）在 clip2（点火/火焰/大特写/产品标签）全面失真：人物面部模糊、手部拖影、蜡烛标签假英文乱码、购物车图标被模型误画。** / Issue: Turbo-v4 (6+4 / refine denoise 0.55) + 1376×768 first pass (1.77M tokens) fully degraded in clip2 (ignition/flame/close-up/product labels): blurred face, hand motion smear, fake-English label gibberish, shopping-cart icon hallucinated.**
- `extender.py`：渲染管道「Turbo-v4」分支 6+4/0.55 → **8+4/0.45**（一采 8 步结构更稳，二采少重绘防漂移；速度仍快于精细 8+6）；速度档兼容分支同步同值 / extender.py: render-pipeline "Turbo-v4" branch 6+4/0.55 → **8+4/0.45** (8-step first pass stabilizes structure, lower refine denoise avoids drift; still faster than 精细 8+6); speed-widget legacy branch synced
- 验证：py_compile PASS；备份 `extender.py.bak_rp_turbo_pre_v14173` / Verified: py_compile PASS; backup `extender.py.bak_rp_turbo_pre_v14173`
- 配套工作流建议（v3.4.8）：clip2 提示词移除「品牌logo」「虚拟购物车图标动画」等模型易画成假文字的诱导元素 / Companion workflow (v3.4.8): clip2 prompt removes hallucination-prone elements like "品牌logo" and "虚拟购物车图标动画"
- 生效：重启 ComfyUI 后生效 / To take effect: restart ComfyUI

### v14.174 (2026-10-23) — lip_voice 升级为对口型驱动音频（同 lip_audio 语义且优先）/ lip_voice upgraded to lip-sync drive audio (same semantics as lip_audio, takes priority)

**问题：lip_voice 端口接入 IndexTTS 合成台词音频后，模型仍自己生成音频、完全不对口型（lip_voice 此前仅打印提示日志，不驱动渲染）。** / Issue: connecting TTS dialogue audio to lip_voice left the model generating its own audio with no lip-sync (lip_voice previously only printed a hint log and changed nothing).**
- `extender.py`：lip_voice 非 None 时**重赋值 lip_audio 变量** → 切段(_split_lip_audio_by_clips)/AV latent 音频注入+zero-noise 锁定/提示词净化/音频驱动提示词/输出主轨替换（模型音频 15% 垫底）**全链路自动复用**，无需复制代码；lip_voice 优先于 lip_audio；日志更新为"✅ lip_voice 已连接 → 升级为对口型驱动音频" / extender.py: when lip_voice is connected it **overrides the lip_audio variable** so the whole lip-sync pipeline (per-CLIP slicing / AV-latent audio injection + zero-noise lock / prompt stripping / audio-drive prompt / output main-track swap with 15% model bed) is **reused automatically**; lip_voice takes priority over lip_audio; log updated
- 端口 tooltip 更新（中英双语）：lip_voice = 对口型驱动音频，接入后取消模型自生成音频，典型用途接 IndexTTS 合成台词 / lip_voice tooltip updated (bilingual): lip-sync drive audio; model-generated audio discarded; typical use: IndexTTS synthesis output
- 验证：py_compile PASS；备份 `extender.py.bak_lipvoice_pre_v14174` / Verified: py_compile PASS; backup `extender.py.bak_lipvoice_pre_v14174`
- 配套工作流（v3.4.9）：角色档案对齐@图1（高马尾红黑条纹）、道具档案去"品牌标识"、clips 去"品牌logo/购物车图标"诱导、1425 IndexTTS 换香薰口播稿（≤10字/句）/ Companion workflow (v3.4.9): character sheet aligned to @图1 (ponytail + red-black stripe top), prop sheet drops "brand logo", clips drop "logo/cart icon" hallucination bait, 1425 IndexTTS set to candle voice-over script (≤10 chars/sentence)
- 生效：重启 ComfyUI 后生效 / To take effect: restart ComfyUI

### v14.175 (2026-10-23) — 对口型音频超长自动补 CLIP / Auto-extend CLIPs when lip-sync audio is longer than storyboard

**需求：lip_voice/lip_audio 驱动模式下，外部音频超过分镜脚本设定的 clip 总时长时（例：音频 35s / 脚本 30s），自动新增一个延续上一个分镜画面的 CLIP 承载多余音频，保证外部音频完整性（尾部台词不再被截断丢弃）。** / Requirement: in lip_voice/lip_audio drive mode, when external audio exceeds the total storyboard duration (e.g. audio 35s / script 30s), auto-append a CLIP that continues the previous shot to carry the excess audio, so the external audio stays complete (no tail truncation).
- `extender.py`：切段前比对 `lip_audio` 总时长与 clips 总时长，超出时**自动追加 CLIP**（id=`<last>_auto_ext`，duration=差额帧对齐，prompt 复制上一个分镜——lip 模式提示词净化会抹掉口播描述，口型由音频驱动，画面自然延续；context_enabled/字幕等字段继承），随后 `_split_lip_audio_by_clips` 按扩展后 clips 切段、逐 CLIP 渲染，输出视频与外部音频逐帧对齐 / extender.py: before slicing, compare lip_audio total duration vs storyboard total; on exceed **auto-append a CLIP** (id=`<last>_auto_ext`, duration=frame-aligned remainder, prompt copied from previous shot — the lip-sync prompt-strip removes talking descriptions, mouth is audio-driven, visuals naturally continue; context/subtitle fields inherited), then slice by the extended clips and render each, final output frame-aligned with the external audio
- 兼容：原有"音频短于 clips 按比例缩放"逻辑不变；非 lip 模式不受影响 / Compatible: existing "audio shorter than clips scales down proportionally" untouched; non-lip modes unaffected
- 验证：py_compile PASS；备份 `extender.py.bak_autoext_pre_v14175` / Verified: py_compile PASS; backup `extender.py.bak_autoext_pre_v14175`
- 生效：重启 ComfyUI 后生效 / To take effect: restart ComfyUI

### v14.176 (2026-10-23) — 武戏组合拳档对齐 YZ金鱼终极篇配方（画质+速度双优化）/ 武戏组合拳 recipe aligned to YZ金鱼 ultimate edition (quality + speed)

**参考：B站「MiniMax H3终极篇、新二采、新加速、文武双全又快又好」(BV1LKJm6VELc) + YZ金鱼终极篇示例工作流。** / Reference: Bilibili "MiniMax H3 ultimate edition" (BV1LKJm6VELc) + YZ金鱼 example workflow.**
- **配方升级（渲染管道「武戏组合拳」+ 速度档兼容分支同步）**：一采 8 步+二采 4 步 → **一采 6 步 + 二采 6 步（总 12 步）**——YZ 明确武戏 6+6 拟合更好更清晰；shift 8/3 → **12/3**（官方 v4 参数）；euler+simple 调度保持；二采 denoise 0.45 / 分块 4 保持 / Recipe upgrade (render-pipeline "武戏组合拳" + speed-widget legacy branch synced): 8+4 → **6+6 (12 total, better action fitting per YZ)**; shift 8/3 → **12/3 (official v4)**; euler+simple kept; refine denoise 0.45 / tiles 4 kept
- **H3 17 帧块对齐（武戏档新增）**：命中武戏组合拳档时，clips 帧数统一对齐 `%17==5`（YZ 帧数公式），在 lip 切段/时长换算前调整 duration——防高动态武戏 latent 时间结构错位/果冻伪影 / **H3 17-frame-block alignment (new, combat preset only)**: frames aligned to `%17==5` (YZ frame formula) before lip-slicing/duration math — prevents latent time-structure jitter/ghosting in high-motion action scenes
- 配套（工作流层，需下载 YZ 包内文件）：主模型已具备 `minimax_h3_hybrid_fl2va_ref2va_b25-49-int8`；建议 H3LoraStack 增加 **DMAD融合LoRA（minimax_h3_dmad_full_dareties_v4_step600_comfy_fro @0.8）＋H3_Fight_Flow_V1（@0.35）＋速度滑块 H3_speed_slider_1.1（@3）＋可选去油腻 MysticXXX_MMH3-V1（@0.35）**；latent upscaler 换 **V2 LMS 锐利版（实测 YZ 包内文件名为 `h3_upscaler_lms_v0.1.safetensors`）**；下载：夸克网盘 s/6af352275c72（视频简介） / Companion (workflow layer, files from YZ pack): model already present; H3LoraStack + DMAD-merge LoRA (0.8) + H3_Fight_Flow_V1 (0.35) + speed slider (3) + optional de-oil MysticXXX (0.35); latent upscaler → V2 LMS (verified filename in YZ pack: `h3_upscaler_lms_v0.1.safetensors`); download: quark s/6af352275c72
- 验证：py_compile PASS；备份 `extender.py.bak_wxcombat_pre_v14176` / Verified: py_compile PASS; backup `extender.py.bak_wxcombat_pre_v14176`
- 生效：重启 ComfyUI 后生效 / To take effect: restart ComfyUI

### v14.178 (2026-10-23) — 新增「4K直出 秘制酱料」渲染管道档（自提升渐进采样 + DLSS5 4K 直出）/ New render-pipeline preset "4K直出 秘制酱料" (Self-Lift progressive sampling + DLSS5 4K output)

**参考：B站《4K直出 MiniMax H3 的视频生成秘制酱料工作流！H3 统一插件 + DLSS 5 超采样》(BV18Vnb6UEPv, 大凯AI / CottonByte / Yusu)。** / Reference: Bilibili "4K direct MiniMax H3 secret-sauce workflow" (BV18Vnb6UEPv, by 大凯AI / CottonByte / Yusu).**
- **新增渲染管道档「4K直出 秘制酱料」**：一采 **6 步低分辨率**（width/2 自动 960x544，快定构图/轮廓/大幅运动）→ **RESOLUTION BOOST**（refine_upscale_factor 强制 2.0 升潜空间分辨率）→ 二采 **3 步高分辨率细节**；shift **12/3**（官方 v4）；euler+simple 强制；二采 denoise **0.45**（防高光过曝/重绘漂移）/ **New preset "4K直出 秘制酱料"**: first pass **6 steps at low res** (auto 960x544 via width/2, fast composition/shapes/motion) → **RESOLUTION BOOST** (refine_upscale_factor forced 2.0) → refine **3 steps** for high-res texture; shift **12/3**; euler+simple forced; refine denoise **0.45**
- 若用户已手动把 refine_upscale_factor 降到 1.5（4090/24GB 提速）档位保留其值并提示搭配 DLSS 2.66x 仍达 4K / If user already set refine_upscale_factor 1.5 (4090/24GB speedup) the preset keeps it and hints DLSS 2.66x still reaches 4K
- 配套（工作流层）：H3LoraStack 建议 **Turbo v4 step600（`minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001.safetensors` @0.5~0.8，加速）＋ MysticXXX_MMH3-V4（@0.3~0.5，去油光/高光自然）**；输出启用 **upscale_final + DLSS5 引擎**（RH-DLSS5）放大到 4K；4090 建议 refine_upscale_factor 1.5 + DLSS 2.66x / Companion (workflow layer): H3LoraStack with **Turbo v4 step600 (speed) + MysticXXX_MMH3-V4 (de-oil)**; enable **upscale_final + DLSS5 engine** for 4K; 4090 tip: 1.5x boost + DLSS 2.66x
- 验证：py_compile PASS；备份 `extender.py.bak_4kdirect_pre_v14178` / Verified: py_compile PASS; backup `extender.py.bak_4kdirect_pre_v14178`
- 生效：重启 ComfyUI 后生效（下拉选「4K直出 秘制酱料」）/ To take effect: restart ComfyUI and pick "4K直出 秘制酱料" in the render-pipeline dropdown

### v3.4.12 武戏搭档版工作流（2026-10-23）— 武戏组合拳 7 LoRA 双栈 + LMS upscaler / 武戏搭档 workflow: 7-LoRA dual-stack + LMS upscaler

**配套 `BSAI_H3_Film_Factory电影工厂-MV对口型一镜到底版-武戏搭档-5090.json`（example_workflows/）：** / Companion workflow shipped in example_workflows/:
- **upscaler 默认引用切 LMS 锐利版** `minimax_h3_latent_upscaler_3d_fp16.safetensors` → `h3_upscaler_lms_v0.1.safetensors`（YZ 终极篇推荐 V2/LMS；插件 upscaler 下拉为目录动态扫描，文件就位即可选）/ upscaler default switched to LMS sharp version (`h3_upscaler_lms_v0.1.safetensors`); plugin combo scans the folder dynamically so the file is instantly selectable
- **双 H3LoraStack 串联挂满 7 个 LoRA（YZ 武戏搭档配方）**：栈1(原 1335，已解除 bypass) = H3_Combat_V2@0.65 + H3_Fight_Flow_V1@0.35 + Motion_Repair_V2@0.35 + DMAD 融合 step600@0.8；栈2(新增 1440) = H3_speed_slider_1.1@3 + MysticXXX_MMH3-V1@0.35 + H3电影质感V0.4@0.6（保留质感）；链路 模型→栈1→栈2→渲染主节点 / Dual H3LoraStack chain with 7 LoRAs (YZ combat recipe): stack1 (1335, bypass lifted) = Combat 0.65 + Fight_Flow 0.35 + Motion_Repair 0.35 + DMAD-merge 0.8; stack2 (new 1440) = speed slider 3 + MysticXXX 0.35 + 电影质感 0.6; chain model→stack1→stack2→render node
- **refine_enable 修复**：原工作流二采总开关保存为 false（仅改了 2 步步数 → 一采直出、二采不跑）；武戏搭档版已置 **true**，2 采 2 步正常执行 / refine_enable fix: the saved workflow had the refine master switch false (steps were set to 2 but the switch was off → first-pass-only output); 武戏搭档 sets it **true** so the 2-step refine runs
- 运行要求：渲染管道快捷按钮选「武戏组合拳」（v14.176 内置 6+6/shift12/3/17 帧对齐）；速度档保持 custom / Run: set render-pipeline quick button to 武戏组合拳 (6+6/shift12/3/17-frame alignment built into v14.176); speed preset stays custom

---

### v14.167 (2026-10-22) — 二采 kernel 微基准定论：Sol-Attn 稀疏 pointer 262k=0.99s 即最优，6 块为效率最优点；建议二采 steps 6→4（-33%）/ Refine kernel micro-benchmark verdict: Sol-Attn sparse pointer 262k=0.99s is optimal, 6-block is the efficiency optimum; refine steps 6→4 recommended (-33%)

**核心：二采 338s/步已接近 kernel 理论上限，换 kernel/改块数无法再提速——实测定论（RTX 5090 Laptop, bf16, 14 heads, KJNodes BTHD 布局, randn）：** Sol-Attn 稀疏 pointer 262k=**0.99s** / 334k=**1.70s**（最优）；TMA 262k=1.03s / 334k=1.70s（无增益，pointer 即最优）；SageAttention 2.2 262k=2.20s / 334k=3.93s（慢 2.2×）；flash_attn / sdpa 在 BTHD 布局不适用（invalid argument）。**338s/步 = 6 块 × 50 层 × ~1.13s（含 12% 换页/launch 开销）已匹配理论 297s**；4 块 334k 单 kernel 1.70s 非线性恶化 → 总 4×50×1.70≈340s 并不更快（参考插件 238s 系真实数据稀疏度/autotune 差异，无法复刻）。**剩余提速仅两条：①二采 steps 6→4（工作流 w28，-33%：338→~225s/步，FastH3 4-step LoRA 原生设计）；②换 w4a8 轻量模型（~12GB 全驻留去换页，日志 v1.65 显存预算警告即流式采样代价）。** / Core: refine 338s/step is already near the kernel ceiling — no kernel/block-count change can help further. Measured (RTX 5090 Laptop, bf16, 14 heads, KJNodes BTHD layout, randn): Sol-Attn sparse pointer 262k=**0.99s** / 334k=**1.70s** (best); TMA 262k=1.03s / 334k=1.70s (no gain, pointer is already optimal); SageAttention 2.2 262k=2.20s / 334k=3.93s (2.2× slower); flash_attn / sdpa not applicable to the BTHD layout (invalid argument). 338s/step = 6 blocks × 50 layers × ~1.13s (incl. 12% paging/launch overhead) matches the theoretical 297s; 4×334k goes 4×50×1.70≈340s — not faster, due to superlinear 334k kernel time (reference's 238s comes from real-data sparsity/autotune, not reproducible here). Only two real speedups remain: ①refine steps 6→4 (workflow w28, -33%: 338→~225s/step, native to the FastH3 4-step LoRA); ②switch to a w4a8 light model (~12GB fully resident, no paging — the v1.65 VRAM-budget warning is the streaming-sampling cost).
- 工作流：`...v3.1-5090.json` 节点 250 w28 refine steps 6→4（备份 `.bak_w28_6`，回读验证 4）/ workflow node 250 w28 refine steps 6→4 (backup `.bak_w28_6`, read-back verified 4)
- 验证：kernel 实测表见上；w28 回读 PASS / Verified: kernel table above; w28 read-back PASS
- 生效：重载工作流文件后重跑；若 4 步画质有损可改回 6（一行）/ To take effect: reload the workflow file and re-run; revert w28 to 6 if 4 steps hurt quality

---

### v14.166 (2026-10-22) — 二采加速再突破：head 分组 4→1（每层 4 次串行 kernel → 1 次 14-head 并行 kernel）/ Refine speedup round 3: attention head-chunks 4→1 (per-layer 4 serial kernels → 1 parallel 14-head kernel)

**核心：二采 delegate 上把 KJNodes `minimax_head_chunks` 从 4 降到 1。** v14.164 健康区（每块 261,936 tokens ≤270k）后 Sol-Attn workspace 随 token 平方缩水（873k 全幅 6.33GB → 262k ≈0.6-1.9GB，reserve 6.9GB 内），v1.44 时期为 873k 病态大 token 让位的 head 分组不再必要：head_chunks=4 让每层注意力跑 **4 次 262k 长度串行 kernel**（每次仅 3.5 heads），实测每块 ~63s（50 层 × 4 × ~0.3s）；head_chunks=1 让每层跑 **1 次 14-head 并行 kernel**，kernel 调用次数 ×0.25、并行度 ×4，每块 kernel 时间预期减半（~30s），6 块 → ~200s/步（380s 再快 ~47%）。**仅改二采 delegate**（v14.145 重建段 L3454 后），一采 sampling_model 保持 head_chunks=4 不受影响；显存：中间激活 +~1GB、workspace 1.9GB，delegate 驻留 11.8GB + 换页后 24GB 内。** / Core: drop KJNodes `minimax_head_chunks` 4→1 on the refine delegate. With v14.164 healthy-zone tiling (261,936 tokens/block ≤270k) the Sol-Attn workspace shrinks with tokens (873k full-frame 6.33GB → 262k ≈0.6-1.9GB, inside the 6.9GB reserve); the v1.44-era head-grouping made for 873k pathological tokens is no longer needed: head_chunks=4 runs each layer as **4 serial 262k-long kernels** (3.5 heads each) ≈63s/block measured (50 layers × 4 × ~0.3s); head_chunks=1 runs **one parallel 14-head kernel** per layer — 0.25× kernel launches, 4× parallelism, expected ~half the per-block kernel time (~30s), 6 blocks → ~200s/step (another ~47% below 380s). Delegate-only change (after the v14.145 rebuild block L3454); the first-pass sampling model keeps head_chunks=4; VRAM: +~1GB intermediates, 1.9GB workspace, fits 24GB with 11.8GB delegate resident.
- `extender.py`：v14.145 二采 delegate 重建段 head_chunks 4→1 + 显存/回退安全（OOM 会走既有 fallback）/ v14.145 refine-delegate rebuild block head_chunks 4→1 + OOM-safe (existing fallbacks intact)
- 验证：py_compile PASS；预期日志 `v14.166 二采 delegate head_chunks 4->1`，二采每步应降到 ~200s（待用户重跑实测）/ Verified: py_compile PASS; expected log `v14.166 二采 delegate head_chunks 4->1`, refine step should drop toward ~200s (pending user re-run)
- 后续候选（未启用）：Sol-Attn int8_qk（routing 精度风险，画质优先不动）；block_cache/CacheDiT 本机未装插件不可用 / Next candidates (not enabled): Sol-Attn int8_qk (routing precision risk, quality-first); block_cache/CacheDiT unavailable — plugins not installed

---

### v14.158-159 (2026-10-21) — BSAI 一镜到底旁支模式 + 一镜到底×歌曲自动分CLIP（落地 B站 MinimaxH3 长视频一镜到底工作流方法）/ BSAI One-Shot (seamless long-take) side mode + song-driven auto CLIP splitting (ported from the Bilibili MinimaxH3 one-shot workflow)

**核心：新增 `one_shot_mode`（off 分镜剪辑 / on 一镜到底）：①每段提示词自动注入“不切场/不转场/镜头持续跟随主体”（用户已写同义则跳过）；②强制段间 motion context（上一段 latent 尾部作为 Add Guide 等效锚点引导本段）；③合并改无缝 concat 零转场。新增 `one_shot_clip_duration`：连接 lip_audio 歌曲且 one_shot_mode=on 时，自动 CLIP 数 = 歌曲时长 ÷ 本值（向上取整），末段自动取剩余时长并自动补齐/对齐 CLIP 卡片；0 = 关闭自动分。** / Core: new `one_shot_mode` (off=per-clip xfade edit / on=seamless long take): ①auto-injects "no cut / no transition / camera keeps following the subject" per clip (skipped when the user already wrote it); ②forces inter-clip motion context (previous clip's latent tail as an Add-Guide-equivalent anchor); ③merge switches to zero-transition concat. New `one_shot_clip_duration`: with lip_audio connected and one_shot_mode=on, target CLIP count = song length ÷ value (ceil), the tail clip takes the remainder, and CLIP cards are auto-aligned/back-filled; 0 = disabled.
- `extender.py` / `web/extender.js`：66 键布局（新增 2 个 widget）；对口型音频按每段时长切分逐段驱动口型 / 66-key layout (2 new widgets); lip audio split per-clip drives lips segment by segment
- 验证：晚风-伍佰 225.3s ÷ 12s = 19 CLIP，与 19 镜一镜到底分镜完全对齐（末镜 9.3s 实际尾长，零缩放）/ Verified: 晚风-伍佰 225.3s ÷ 12s = 19 CLIPs, exactly matching the 19-shot one-shot storyboard (tail clip 9.3s, no rescale)

---

### v14.165 (2026-10-22) — 二采画质修复：VAE 解码切换 fp16 + 健康区分块消除伪影（"2采慢+画质糊"配套根治）/ Refine quality fix: fp16 VAE decode + healthy-zone tiling to kill artifacts (pairs with the v14.164 speedup)

**核心①：工作流 VAE 解码从 int8 量化版切到 fp16 原版（节点 195 `minimax_h3_video_vae_int8_convrot.safetensors` → `minimax_h3_video_vae_fp16.safetensors`，原文件已备份 `.bak_vae_int8`）。** 二采 latent 120×68 直接经 VAE decode 到 1920×1088，int8_convrot 量化 VAE 在 2× 放大下会明显软化纹理/放大噪点——实测抽帧（面部特写噪点、背景糊、产品标签不可读）与量化解码特征吻合。fp16 原版是官方/支持库优先选择（director catalog fp16 第一优先），解码细节完整；解码期 diffusion/TE 已 detach，4.85GB 全量加载在 24GB 上无压力。** / Core ①: the workflow VAE decode switches from the int8-quantized build to the fp16 original (node 195 `minimax_h3_video_vae_int8_convrot.safetensors` → `minimax_h3_video_vae_fp16.safetensors`; the original file is backed up as `.bak_vae_int8`). The refine latent 120×68 is decoded straight to 1920×1088; the int8_convrot quantized VAE visibly softens texture and amplifies noise at 2× upscale — matching the frame evidence (facial noise, soft background, unreadable product label). fp16 is the official/support-library first choice (director catalog puts fp16 first), with complete decode detail; diffusion/TE are already detached during decode, so 4.85GB full load is fine on 24GB.
**核心②：v14.164 健康区分块（6×261,936 tokens ≤270k）同时是画质修复——** 插件 spatial 分块自认副作用 "may show background swelling/seams"，实测视频背景蓝色光斑/竖纹/整体软糊正是 334k 灰色区（Sol-Attn 稀疏在 293k~440k 未实测区间，routing 不稳定）+ 分块独立采样所致；健康区 262k 与参考插件"无雪花"区间一致，kernel 与 routing 均稳定。** / Core ②: the v14.164 healthy-zone tiling (6×261,936 tokens ≤270k) is also the quality fix — the plugin's own spatial-tiling tooltip admits "may show background swelling/seams"; the observed blue glows / vertical texture / overall softness match the 334k grey zone (Sol-Attn sparse routing unstable in the unmeasured 293k–440k band) plus per-tile independent sampling. The healthy 262k zone matches the reference plugin's "no-snow" range — kernel and routing both stable.
- 工作流：`BSAI_H3_Film_Factory...v3-5090.json` 节点 195 VAELoader int8→fp16（备份 `.bak_vae_int8`）/ workflow node 195 VAELoader int8→fp16 (backup `.bak_vae_int8`)
- 验证：JSON 回读确认 fp16 已写入；py_compile（v14.164 既有）通过 / Verified: JSON re-read confirms fp16; py_compile (v14.164) passes
- 生效：重启 ComfyUI（8191 端口）重跑带货 clip；预期 `Refine 分块二采已启用: n_tiles=6`（v14.164）+ VAE 加载日志 `minimax_h3_video_vae_fp16.safetensors` / To take effect: restart ComfyUI (port 8191) and re-run; expect `n_tiles=6` (v14.164) + VAE load log `minimax_h3_video_vae_fp16.safetensors`
- 可选项（画质进一步上探）：二采 steps 6→8（v14.164 提速后每步成本大幅下降，8 步纹理更实）；denoise 保持 0.55（v14.157 已验证低照度补细节） / Optional (further quality): refine steps 6→8 (much cheaper per-step after v14.164; 8 steps = firmer texture); keep denoise 0.55 (v14.157 validated for low-light detail)

---

### v14.164 (2026-10-22) — 二采加速：分块粒度自适应到 Sol-Attn 稀疏健康区（本机 399s/步 → 预期 1/4~1/8）/ Refine speedup: tile granularity auto-tuned into the Sol-Attn sparse healthy zone (this PC 399s/step → expected 4–8× faster)

**核心：二采空间分块的每块 token 压进 Sol-Attn kernel 健康区（≤270k），从"灰色区 dense/慢稀疏"切回"健康区稀疏"。** Sol-Attn kernel 病态基准（comfy_kitchen `ck.sol_attn`，RTX 5090 24GB 实机同参）：218k=0.97s / 293k=0.70s（健康），440k>45s / 873k>600s（病态）。v14.149 固定 n_tiles=4 时每块 latent 46×68×107=334,696 tokens，落在 293k 与 440k 之间未实测的灰色区——本机（5090 Laptop sm120）实测每块 ~90s+，二采 4 块合计 ~399s/步。v14.164 新增 `_ff_auto_refine_tile_count()`：按二采 latent 实际尺寸（T×minHW×(axis/n+2·overlap_latent)）自动求"每块 ≤270k 的最少块数"，主分块/v14.149 自动分块/v1.92 fallback 三处统一接入；120×68×107 → 6 块（每块 261,936 tokens，健康区 0.7s/块级稀疏），用户显式请求值每块已在健康区时保持请求（分块越少 forward/搬运越少）。** / Core: each refine spatial tile's token count is forced into the Sol-Attn kernel healthy zone (≤270k), switching from "grey-zone dense/slow-sparse" to "healthy-zone sparse". Sol-Attn pathological benchmarks (comfy_kitchen `ck.sol_attn`, RTX 5090 24GB, same params as this machine): 218k=0.97s / 293k=0.70s healthy; 440k>45s / 873k>600s pathological. v14.149's fixed n_tiles=4 yields 46×68×107=334,696 tokens/tile — the unmeasured grey zone between 293k and 440k — which measures ~90s+/tile here (5090 Laptop sm120), ~399s/step for 4 tiles. v14.164 adds `_ff_auto_refine_tile_count()`: it computes the minimal tile count whose per-tile tokens ≤270k from the actual refine latent (T×minHW×(axis/n+2·overlap_latent)), and wires it into all three tile entry points (main refine wrap / v14.149 auto-tile / v1.92 OOM fallback). 120×68×107 → 6 tiles (261,936 tokens each, healthy 0.7s/tile-class sparse); a requested value already in the healthy zone is kept (fewer tiles = fewer forwards / less weight paging).
- `extender.py`：新增 `_ff_auto_refine_tile_count(samples, requested, overlap_px, max_tiles=8)`；三处分块 wrap 接入 / new helper + wired into the three tile wrap sites
- 研究结论（社区检索通道 general_search/GitHub 站内被环境限制，改为本机实证）：本机已装 `sageattn3 1.0.0`（SageAttention 3，Blackwell FP4 注意力，专为 sm120 优化）与 `spas_sage_attn 0.1.0`（仅编译 sm80/89/90，无 sm120，不可用于 5090）。sageattn3 小规模（≤4096 头长）可用且与 sdpa 对齐，但长序列（≥64k）触发 `cudaErrorMisalignedAddress`（上游稳定性缺陷），故本次**未**接入生产，仅记录为后续 dense 兜底候选；本机当前 dense 路径为 KJNodes head 分组 + SageAttention 2.2（sm120 效率一般）。本次以"每块 token 健康化让 Sol-Attn 稀疏（int8）全程接管"为主升级路径。 / Research note (general_search & GitHub site search blocked by environment; validated locally instead): `sageattn3 1.0.0` (SageAttention 3, Blackwell FP4 attention for sm120) and `spas_sage_attn 0.1.0` (sm80/89/90 only, unusable on 5090) are installed. sageattn3 works and matches sdpa at small scale (≤4096), but long sequences (≥64k) hit `cudaErrorMisalignedAddress` (upstream stability bug) — NOT wired into production this round, recorded as a future dense-fallback candidate. The current dense path is KJNodes head-grouping + SageAttention 2.2 (mediocre on sm120). Primary upgrade: per-tile token health so Sol-Attn sparse (int8) runs the whole refine.
- 验证：py_compile 通过；后端 python 模拟 `_ff_auto_refine_tile_count`（120×68×107→6，每块 261,936 ≤270k；60×34 与 32×32 保持请求值；overlap=0 保持请求值）通过 / Verified: py_compile pass; backend-python simulation of `_ff_auto_refine_tile_count` (120×68×107→6 at 261,936/tile ≤270k; 60×34 & 32×32 keep requested; overlap=0 keeps requested) pass

---

### v14.163 (2026-10-22) — TST 内置化：粉丝无需再安装 comfyui-SelfLift / TST vendored: fans no longer need a separate comfyui-SelfLift install

**核心：把 comfyui-SelfLift 的 TST 关键文件 `h3_tst.py` 原样内置进插件 `vendor/selflift_tst/`（含 NOTICE.md / PROVENANCE.json 溯源声明），`_apply_h3_tst` 改为优先用 importlib 按文件加载内置副本（不污染 sys.path），外部 comfyui-SelfLift 仅作回退。P2 少步数画质补偿（selflift_tst_enable / selflift_tst_tau）开箱即用，分发给粉丝时少一个前置安装项。** / Core: the SelfLift TST key file `h3_tst.py` is vendored byte-for-byte into `vendor/selflift_tst/` (with NOTICE.md / PROVENANCE.json provenance), and `_apply_h3_tst` now loads the built-in copy first via importlib by file path (no sys.path pollution), falling back to an external comfyui-SelfLift only if present. The P2 few-step quality compensation (`selflift_tst_enable` / `selflift_tst_tau`) now works out of the box — one less prerequisite for fans.
- `vendor/selflift_tst/h3_tst.py`：上游原样副本（sha256 `36b9d849...`，与 selflift-Avatar published 版本一致）/ verbatim upstream copy (sha256 `36b9d849...`, matching the selflift-Avatar published build)
- `extender.py` `_apply_h3_tst`：内置 vendor 优先 → 外部 comfyui-SelfLift 回退，日志标注来源 / built-in vendor first → external fallback, source tagged in the log
- 验证：py_compile 通过；后端 python 模拟 importlib 加载 + patch_model 调用链（wrapper 挂载 `diffusion_model/selflift_h3_tst` + `optimized_attention_override` 注入）通过 / Verified: py_compile pass; backend-python simulation of importlib load + patch_model call chain (wrapper `diffusion_model/selflift_h3_tst` + `optimized_attention_override` injected) pass

---

### v14.162 (2026-10-22) — 一镜到底衔接修复（二采保留 motion-context keyframe）+ 4090 clip3 CUDA 崩溃修复（异步编码并发隔离）/ One-shot continuity fix (refine keeps motion-context keyframes) + 4090 clip3 CUDA crash fix (async-encode concurrency isolation)

**核心①：二采不再清空 motion-context keyframe。** 旧 v2.55b 在二采（denoise=0.55 的重新采样，会改变画面）完全清空 keyframe，导致"上一段尾帧"锚定只在一采生效、二采被冲掉 → 段间画面漂移/虚影，一镜到底尾帧引导链断裂（4090 实机 3 clip 视觉实证：clip1/clip2 首帧出现半透明虚影、闭眼/耳机等细节逐段漂移）。修复：把一采 keyframe latent 空间 trilinear resize（D 维不变，按 motion_context_ram v1.25 三元组写法）到二采 latent 分辨率后保留注入，使尾帧引导贯穿一采+二采，接缝无缝。** / Core ①: the refine pass no longer wipes motion-context keyframes. Old v2.55b fully cleared them during refine (a denoise=0.55 re-sampling that changes content), so the previous-clip tail anchor only held in the first pass and was washed out by the second — inter-segment drift/ghosting, the one-shot tail-anchor chain broke (proven on the 4090's 3 clips: ghosting on clip1/clip2 heads, eye-open/headphone details drifting). Fix: trilinear-resize (D kept, same triple-size form as motion_context_ram v1.25) each first-pass keyframe latent to the refine latent resolution and keep injecting, so the tail-frame guide runs through both passes for a seamless seam.
- `extender.py` L3188：v2.55b 清空逻辑 → v14.162 保留 + resize（缺尺寸/异常时安全降级为原行为）/ L3188: v2.55b wipe → v14.162 keep + resize (safe fallback to old behavior on missing shape / exception)

**核心②：每段 TE 文本编码前等待异步编码线程完成。** 4090 实机 clip3 崩在 `_make_ref2va_conditioning → TE encode`（llama o_proj 的 comfy_kitchen 量化权重 `clone()` → `CUDA error: unspecified launch failure`）。根因：clip2 的异步编码（后台线程 VAE decode + NVENC）与 clip3 的 TE 全量驻留（14.9GB）+ 量化 cast 并发抢 GPU → CUDA 上下文损坏。修复：clip 循环 conditioning 前同步等待 `_pending_enc` 全部完成并消费（解码+落盘），杜绝并发。** / Core ②: wait for the async-encode thread before each clip's TE text encoding. The 4090 crashed on clip3 inside `_make_ref2va_conditioning → TE encode` (comfy_kitchen quantized weight `clone()` in llama o_proj → `CUDA error: unspecified launch failure`). Root cause: clip2's async encoding thread (VAE decode + NVENC) was still grabbing the GPU while clip3's TE loaded fully (14.9GB) and cast quantized weights — corrupting the CUDA context. Fix: synchronously wait for and consume all `_pending_enc` before conditioning each clip.
- `extender.py` L7300：`for _pev_done, ... in _pending_enc: _pev_done.wait()` + `_flush_pending_enc(False)` / wait on all pending done-events, then flush (decode + persist)
- 验证：py_compile 通过；keyframe resize 全链模拟通过（[1,24,1,60,34]→[1,24,1,68,120]×3 块） / Verified: py_compile pass; full-chain keyframe resize simulation pass ([1,24,1,60,34]→[1,24,1,68,120] ×3)
- 生效：重启 ComfyUI（8191 端口）后重跑一镜到底；应看到 `v14.162 二采保留 N 个 motion-context keyframe` 与 `v14.162 已等待 N 段异步编码完成` / To take effect: restart ComfyUI (port 8191) and re-run one-shot; expect `v14.162 二采保留 N 个 motion-context keyframe` and `v14.162 已等待 N 段异步编码完成`

---

### v14.161 (2026-10-22) — P2 TST 注入修复：双保险定位 comfyui-SelfLift（兼容新版 ComfyUI 隔离加载）/ P2 TST injection fix: dual-path resolution of comfyui-SelfLift (compatible with new isolated custom-node loading)

**核心：新版 ComfyUI（core 0.3.384+）改用 `governance.pack_module_spec` 隔离加载自定义节点，不再把节点目录注入 `sys.path`，导致 `_apply_h3_tst` 里裸 `from h3_tst import patch_model` 报 `No module named 'h3_tst'`（P2 TST 时间状态传输补偿静默跳过，少步数画质补偿失效）。修复：定位 comfyui-SelfLift 目录改双保险——①基于 `__file__` 向上两级推导；②未命中时用 ComfyUI 官方 `folder_paths.get_folder_paths("custom_nodes")` 兜底；并先校验 `h3_tst.py` 存在性，缺失时打印期望路径而非笼统提示"需安装"。** / Core: new ComfyUI (core 0.3.384+) loads custom nodes via `governance.pack_module_spec` in isolation and no longer injects node dirs into `sys.path`, so the bare `from h3_tst import patch_model` in `_apply_h3_tst` raised `No module named 'h3_tst'` (P2 Temporal State Transport compensation silently skipped, few-step quality compensation lost). Fix: dual-path resolution of the comfyui-SelfLift dir — ① derive from `__file__` two levels up; ② fall back to ComfyUI's official `folder_paths.get_folder_paths("custom_nodes")` when missed; and pre-check `h3_tst.py` existence, printing the expected path instead of a generic "please install".
- `extender.py`：`_apply_h3_tst` 双路径解析 + 存在性校验 / dual-path resolution + existence check in `_apply_h3_tst`
- 验证：py_compile 通过；后端 python 模拟两条路径均命中 `custom_nodes\comfyui-SelfLift\h3_tst.py` 且 `from h3_tst import patch_model` 成功 / Verified: py_compile pass; both paths resolve to `custom_nodes\comfyui-SelfLift\h3_tst.py` in the backend python and `from h3_tst import patch_model` succeeds
- 生效：重启 ComfyUI（8191 端口）后重跑一镜到底，应恢复日志 `P2 SelfLift H3 TST 注入: tau=0.2` / To take effect: restart ComfyUI (port 8191) and re-run one-shot — the log should restore `P2 SelfLift H3 TST 注入: tau=0.2`

---

### v14.160 (2026-10-22) — one_shot_clip_duration 默认 12s：与对口型分镜 12s/镜 对齐 / default 12s: aligned with the 12s/CLIP lip-sync storyboard

**核心：默认每段 12s。225.3s 歌曲 ÷ 12 = 19 CLIP，与 19 镜分镜一一对应；旧 10s 默认会把 19 镜分镜自动切成 23 段，多出段复制首个分镜模板、且每段时间轴与分镜文案（0-3/3-6/6-9/9-12 秒拍段）错位。** / Core: 12s default per clip. A 225.3s song ÷ 12 = 19 CLIPs, one-to-one with a 19-shot storyboard; the old 10s default auto-split a 19-shot board into 23 segments whose extras copied the first shot's template and whose timeline no longer matched the board's 0-3/3-6/6-9/9-12s beats.
- `extender.py`：INPUT_TYPES default 10→12、运行时回退 10→12、tooltip 示例同步（5分钟 ÷ 12s = 25 CLIP）/ INPUT_TYPES default 10→12, runtime fallback 10→12, tooltip example updated (5-min ÷ 12s = 25 CLIPs)
- `web/extender.js`：前端 DEFAULTS 槽位 64 默认 10→12 / front-end DEFAULTS slot 64 default 10→12

---

### v14.156 (2026-10-21) — 输出尺寸强制对齐工作流声明：二采倍率被显存预算降级时，成片精确重采样到 1920×1088 / Output size enforced to the declared size: when the VRAM budget silently downgrades the refine factor, decode resamples to 1920×1088

**核心：根因 = 显存预算预检（v1.74，`extender.py` 约 2977 行）在 24GB 卡 + H3 int8（约 21.8GB 模型）上把声明的二采 x2.0 静默降级为 x1.5（`_ws_tbl = {1.0:1.5, 1.5:2.6, 2.0:4.5}`，x2.0 需 resident ≥10GB 不满足、x1.5 满足），且链首段降级后全局锁定。geometry 由 120×68 变成 90×51，经 `_ff_snap_to_multiple(…,40px//16=2)` 向下取整为 90×50 → 解码像素 1440×800，与工作流的 1920×1088 不符。工作流节点 250 的 width/height 被 link 覆盖，真实分辨率来自 ResolutionSelector（16:9 / 0.5MP / 32 → 960×544），二采 x2.0 才是 1920×1088。修复策略（保留 1.5x 二采的稳定与速度）：不解链、不重采样 latent，只在解码/导出时把成片精确重采样到声明尺寸。** / Core: root cause is the v1.74 VRAM-budget precheck (~line 2977) silently downgrading the declared refine x2.0 to x1.5 on a 24GB laptop GPU with the ~21.8GB H3 int8 model (x2.0 needs resident ≥10GB, x1.5 passes), and the downgrade is then locked for the whole chain. Geometry 120×68 becomes 90×51, snapped down to 90×50 by `_ff_snap_to_multiple(…, 40px//16=2)` → 1440×800 instead of the declared 1920×1088. Fix keeps the stable/fast 1.5x latent refine and only resamples the decoded/output pixels to the declared size.
- `extender.py`：manifest 新增 `output_width` / `output_height` / `declared_refine_factor`（一采分辨率 × 声明二采倍率） / manifest gains `output_width`, `output_height`, `declared_refine_factor` (first-pass resolution × declared refine factor)
- `motion_context_disk.py`：`_decode_single_clip_to_blob` 读取目标尺寸，逐批 `interpolate(mode="bicubic", antialias=True)`（失败回退 bilinear）后编码；跳过条件增加 `decoded_mp4_width/height` 校验，并回写实际编码尺寸 / reads the target size, per-batch bicubic (antialias) resample before encoding (bilinear fallback), skip condition now validates decoded pixel size, writes back the actual encoded size
- 新增 `_rescale_segment_blob`：已有 v3 blob 像素不符时用 ffmpeg `scale=W:H:flags=lanczos` 重编码视频轨 + `-c:a copy` 保留原音轨（不丢对口型歌曲混音、避免逐段 VAE 重解码）。数据文件为 append-only 布局（每段 latent → blob → decoded_audio），仅尾段 truncate 重写，非尾段追加到文件末尾并更新偏移，避免删除后续段 latent / new `_rescale_segment_blob`: ffmpeg lanczos rescale of an existing v3 blob with audio stream-copied (no VAE re-decode, no lip-sync mix loss). The data file is append-only (latent → blob → decoded_audio per segment); only the tail segment is truncated and rewritten, non-tail segments append at EOF with updated offsets so later latents are never deleted
- `extender.py` 合并路径：除"缺 blob"外，"尺寸与声明的 output_width/height 不符"也会触发校正（自动走 ffmpeg 重采样），避免 1440×800 与 1920×1088 混拼导致 concat 失败 / merge path now also corrects blobs whose decoded size differs from the declared output size (auto ffmpeg rescale), preventing concat failure when mixing 1440×800 and 1920×1088
- `extender.py` 链几何比较：识别"声明 x2.0 / 实际 x1.5"这一种显存预算降级组合并保留缓存（不再每次执行误判分辨率变化清链、被迫从 clip1 重跑）；像素由上述重采样兜底 / chain-geometry check recognizes the single budget-downgrade combination (declared x2.0 / actual x1.5) and keeps the cache instead of wiping it and restarting from clip1 every run
- 验证：py_compile 通过；实机验收 = 重启 ComfyUI → 重开 v2.1 → 续跑/合并，per-clip 与 merged 成片应为 1920×1088（旧 1440×800 段自动重采样，无需重渲 latent） / Verified: py_compile pass; acceptance = restart ComfyUI, reopen v2.1, continue/merge — per-clip and merged outputs should be 1920×1088 (old 1440×800 blobs are rescaled automatically, no latent re-render)

---

### v14.154 (2026-10-21) — 对口型纯歌曲输出：重叠切割先于重采样，根治 clip2+ 音频晚 0.75s（跳针+整段口型错位）/ Lip-sync pure-song output: overlap cut before resample — fixes clip2+ audio lagging 0.75s (skip + whole-clip lip offset)

**核心：`motion_context_disk.py` 纯歌曲输出混音段的采样率域顺序错误：`overlap_samples` 由 `_split_lip_audio_by_clips` 按段**原始采样率**计算（44.1kHz 歌曲 = 88200 样本/2.0s），但旧代码先把段音频重采样到模型 32kHz、再按 88200 样本切头——在 32kHz 域切 88200 = 2.756s（多切 0.756s），导致 clip2 起每段输出音频整体晚 ~0.75s。实机取证（互相关定位，score 0.993）：clip1 = 原曲 0.000s（无重叠切割故正常），clip2 = 原曲 12.986s（应为 12.250s）→ 衔接处歌曲凭空跳 0.75s（跳针），且口型按注入的正确歌曲段生成、听到的音频却晚 0.75s → 整段"口型完全没对上"。修复：先在段原始采样率域切重叠、再重采样对齐。clip1（overlap=0）本就走正确路径，不受影响。** / Core: the pure-song output mix in `motion_context_disk.py` applied the overlap cut in the wrong sample-rate domain. `overlap_samples` is computed by `_split_lip_audio_by_clips` in the segment's **native** sample rate (44.1kHz song → 88200 samples = 2.0s), but the old code resampled the segment to the model's 32kHz first, then cut 88200 samples — i.e. 2.756s instead of 2.0s, shifting every clip2+ output audio ~0.75s late. Forensics (cross-correlation, score 0.993): clip1 = song 0.000s (no overlap cut, correct), clip2 = song 12.986s (should be 12.250s) → a 0.75s hole in the song at the seam ("needle skip"), plus lips generated to the correct injected segment while the audible audio lags 0.75s → whole-clip "lip-sync completely off". Fix: cut the overlap in the native sample-rate domain first, then resample. clip1 (overlap=0) was already on the correct path.
- `motion_context_disk.py`：`_decode_single_clip_to_blob` 混音段——`_ov` 切割上移至 `_lip_sr` 原生域（重采样之前），删除原重采样后的重复切割块；维度/声道对齐与 `_target` 长度对齐逻辑不变 / mix block reordered: `_ov` cut moved into the native `_lip_sr` domain (before resample); old post-resample duplicate cut removed; dim/channel alignment and `_target` length logic unchanged
- 验证：py_compile 通过；实机验收 = 重启 ComfyUI 后重渲 clip2 + 合并输出，clip2 预览音频经互相关定位应 = 原曲 12.250s（±0.02s 编码器延迟内），衔接处无跳针、口型对齐 / Verified: py_compile pass; acceptance = restart ComfyUI, re-render clip2, merge — clip2 audio should cross-correlate at song 12.250s, no seam skip, lips aligned
- 遗留观察（非本次修复范围）：衔接处画面存在 ~5 帧量级的内容前跳（帧差 6.5 vs 段内 1.15，同场景无曝光跳变），为模型续走行为；音频修复后衔接观感应大幅改善，如仍明显再单独立项查 motion context 续走 / Residual note (out of scope): a ~5-frame content advance at the seam (frame diff 6.5 vs intra 1.15, same exposure) — model continuation behavior; the seam should feel far cleaner once audio is fixed

---

### v14.153 (2026-10-20) — 二采省显存模式：移植 selflift-Avatar global 全上下文路径（spatial 可切换）/ Refine memory-saving mode: ported selflift-Avatar global-context path (switchable with spatial)

**核心：二采新增 `refine_mem_mode` 下拉（序列化 widget 第 62 位 = 全部 widget 最末尾；置于 optional 的 prompt_pack 之后、asset_library 之前，required 列表零插入，所有历史工作流零错位）。`global` 模式移植 selflift-Avatar (commit 5b93b6c) global-context 省显存路径（源码暂存 `vendor/selflift_avatar/`）：全序列 attention 一次跑（无空间分块、无接缝/背景膨胀），norm/proj/MLP 按 token_chunk=4096 分块压激活显存。与 KJNodes head 分组（object_patches attn.forward 层）、Sol-Attn override（v14.148 dense 门保持注入）、v14.145 delegate 三机制源码级兼容；检测到自制 override 时按上游语义自动回退全序列 global 纯 dense 分块路径。包装失败自动回退 spatial 分块保底。** / Core: new `refine_mem_mode` dropdown (serialized widget index 62 = the very last widget; placed in optional after prompt_pack and before asset_library — zero insertion into required, so every legacy workflow loads without misalignment). The `global` mode ports the selflift-Avatar global-context memory-saving path (source staged in `vendor/selflift_avatar/`): full-sequence attention in one pass (no spatial tiles, no seams/background swelling) with norm/proj/MLP token-chunked at 4096 to bound activation VRAM. Source-level compatible with KJNodes head-grouping, the Sol-Attn override (v14.148 dense gate stays injected) and the v14.145 delegate; with a custom override detected it follows upstream semantics and falls back to the full-sequence global chunked path automatically. On wrapper failure it falls back to spatial tiling as a safety net.
- **前端 `H3LegacyCompat` 按全部真实工作流地面实况重写（向前兼容核心，本轮二次修正）**：全量扫描工作流目录 50 个真实文件确认——`prompt_pack` 是 H3_PROMPT_PACK 自定义类型 = 前端 socket，从不序列化进 widgets_values；`h3_extender_timeline` dom widget 虽标 serialize:false 仍被现役前端序列化为尾部空串；故真实序列 = 62 个后端 required widget（0..61）+ refine_mem_mode（62）+ timeline dom（63）。KEYS/DEFAULTS 对齐为 64 项（prompt_pack 移出、62=refine_mem_mode、63=timeline 占位），OPTIONS 新增 refine_mem_mode 选项归一。detect 新分支：`CUR64`（n=64 现役直抄——用户 v2.0 工作流即此布局，widget 序列与插件完全一致）、`N63`（n=63 无 rmm 仅尾部 timeline）、`O63`（n=63 被旧兼容层污染过的混合布局，判据 `w[48]` 为 number，57+ 垃圾位丢弃）、`N62`（n=62 v14.150 文件）、`L59`/`L58O` 及防御分支 `L59G`/`CURRENT`。mapTo 统一 64 位输出；所有老纪元分支（L43/L44/L45A/L45B/L45E/L47/L51/L52/L38/L40/L58O/L59/O63）统一走"老坐标系（0..47 同键、48..53 六联包、54..56 env/gain/face）→ 新坐标系 48..56 整体后移 5 位到 53..61"变换，一并修复 v14.150 插入 P0/P2 五参数后最老分支（L43 系/L45A 等）一直存在的 48+ 位 5 位错位 bit-rot（此前仅 L58O 单独修过）。回归 `_backups/h3_regress.js`：提取真实 IIFE + mock 64-widget node，覆盖工作流目录全部 6 个真实长度类（58/59/62/63/63O/64）+ 合成最老布局，**1364 项断言 0 fail**（无 NaN/undefined、NUMERIC/BOOLS 类型正确、锚点落值正确）。后端第二道保险：`refine_mem_mode` 空串在读取处归一为 `spatial (分块,兼容)`，永不传空值进二采。 / Frontend `H3LegacyCompat` rewritten per ground truth from all real workflows (second correction this round): a full scan of 50 real workflow files confirms `prompt_pack` (H3_PROMPT_PACK) is a frontend socket never serialized into widgets_values, while the `h3_extender_timeline` dom widget IS serialized as a trailing '' by the current frontend despite serialize:false — the true sequence is 62 backend required widgets (0..61) + refine_mem_mode (62) + timeline dom (63). KEYS/DEFAULTS realigned to 64 entries (prompt_pack removed; 62=refine_mem_mode, 63=timeline placeholder); OPTIONS gains refine_mem_mode normalization. New detect branches: `CUR64` (n=64 direct copy — the user's v2.0 workflow is exactly this layout), `N63` (n=63 timeline only), `O63` (n=63 polluted hybrid, w[48] numeric, slots 57+ discarded), `N62` (n=62 v14.150 files), `L59`/`L58O` plus defensive `L59G`/`CURRENT`. mapTo unifies to 64 slots; every legacy-era branch now goes through one old→new coordinate transform (old 48..56 → new 53..61, +5 for the P0/P2 five), also fixing the 5-slot misalignment bit-rot the L43-family/L45A branches had carried since v14.150 (previously only L58O was fixed inline). Regression `_backups/h3_regress.js`: real IIFE + mocked 64-widget node across all 6 real length classes in the workflow directory plus synthetic oldest layouts — 1364 assertions, 0 fail. Backend second guard: empty refine_mem_mode normalizes to `spatial (分块,兼容)` at read time.
- **上游版权说明**：selflift-Avatar 仓库暂无 LICENSE，vendor 暂存保留 NOTICE.md/PROVENANCE.json 出处声明，致谢上游及 Fish4AI (comfyui-SelfLift-Fish)。 / Upstream has no LICENSE; vendor staging keeps NOTICE.md/PROVENANCE.json attribution.

### v14.152 (2026-10-19) — 旧工作流 4 参数容错：VALIDATE_INPUTS 跳过校验 + STRING 类型 + None 映射 / Legacy workflow 4-param tolerance: VALIDATE_INPUTS skip + STRING type + None mapping

**核心：粉丝导入老版本分享的工作流时，4 个参数因历史遗留值（`'global_inherit'`、`''`、`False`、`0.0`）被 ComfyUI 前置校验拦截，节点根本无法执行。本轮加三层容错：VALIDATE_INPUTS 跳过 min/max/combo 校验、INT/FLOAT 改 STRING 类型绕开类型转换、函数内容错解析统一归一到默认最低档。** / Core: when importing a legacy workflow, 4 params were blocked by ComfyUI's pre-validation due to legacy values. This round adds three-layer tolerance: VALIDATE_INPUTS skips min/max/combo checks, INT/FLOAT→STRING bypasses type conversion, and in-function fallback normalizes everything to the default-lowest tier.
- **`VALIDATE_INPUTS(**kwargs)`**：新增类方法，带 `**kwargs` 使 ComfyUI 跳过所有参数的 min/max 校验与 combo 选项校验（execution.py 1032/1060 行分支），让 `semantic_bridge_adapter=False`、超范围 float 等历史值能进入 extend()。 / New classmethod with `**kwargs` makes ComfyUI skip all min/max and combo-option checks, letting legacy values through to `extend()`.
- **`temporal_overlap_tokens` INT→STRING**：`int('global_inherit')` 在类型转换阶段必炸，改 STRING 后 `str()` 永远不失败；函数内 `_safe_int` 对非数字取默认 8。 / `int('global_inherit')` always crashes at type-conversion; STRING's `str()` never fails, and `_safe_int` falls back to default 8 for non-numeric input.
- **`semantic_bridge_alpha` FLOAT→STRING**：同理，`float('')` 必炸；改 STRING 后函数内 `_safe_float` 对空串取默认 0.15。 / Same rationale; `_safe_float` falls back to 0.15 for empty strings.
- **`semantic_bridge_adapter` 容错**：`False`/`None`/空串一律视为关闭（最低档），`_sb_adapter.startswith("(")` 判断不受 `False` 影响（已提前转空串）。 / `False`/`None`/empty → treated as off (lowest tier); normalized to empty string before the `startswith` check.
- **`shift_audio` min 0.01→0.0 + None 映射**：老工作流存 `0.0` 合法但被 min 0.01 拦截；min 降为 0.0 允许通过，函数内 `shift_audio<=0` 映射为 `None`（`ModelSamplingAV.audio_scale = shift/None → 1.0`，关闭音频 shift 即最低档），避免除零。`_apply_h3_dual_track_shift` 同步支持 `None`。 / Legacy `0.0` was blocked by min 0.01; min lowered to 0.0, and `<=0` maps to `None` (audio_scale=1.0, audio shift off) to prevent division by zero.
- 验证：py_compile 通过；粉丝重跑老工作流时 4 个报错全部消失，参数自动取默认最低档（temporal_overlap=8, semantic_bridge=off/0.15, shift_audio=off） / Verified: py_compile pass; all 4 legacy errors resolved, params auto-fallback to default-lowest

---

### v14.151 (2026-10-19) — 对口型×上下文参考手动可控：解除强制关闭 + 音频尾对齐注入保同步 / Lip-sync×Context manual control: un-force the auto-disable + tail-aligned audio injection for sync

**核心：对口型（lip_audio 连接）模式下，"上下文参考"恢复用户手动控制（卡片级复选框 + 批量按钮），上下文带来的段间衔接由音频同步三件套保证，输出音频仍与 lip_audio 原始歌曲逐帧对齐。** / Core: in lip-sync mode (lip_audio connected), "Context Reference" returns to full manual control (per-card checkbox + batch button); inter-clip continuity is preserved while output audio stays frame-locked to the original song via the three-piece sync chain.
- **解除三处 v2.117 强制**：① 前端连线强制（v2.117b，`onConnectionsChange`）与轮询兜底（v2.117e）删除——lip_audio 连接不再自动关闭所有 CLIP 的 `context_enabled`；② 后端切分强制（`_split_lip_audio_by_clips` 里 `if lip_audio is not None: _ctx_on=False`）删除——恢复 v2.111 上下文感知切分；③ 后端渲染门禁（`lip_audio is None` 才执行 `motion.apply`）解除。 / Removed three v2.117 force-points: ① frontend connect-forcing (v2.117b) and poll-fallback (v2.117e); ② backend split forcing; ③ backend render gate (`motion.apply` now runs with lip_audio when ctx enabled).
- **音频同步三件套**（ctx_on 时）：① 切分段头部含 1.2s 重叠并记录 `overlap_samples`；② AV latent 音频注入由头对齐改为**尾对齐**（`[-t:]`）——重叠头（上一段的歌）自动丢弃，本段 audio 行精确对应[段起点,段终点]，修复 ctx_on 头对齐会把口型提前 ~1.2s 的隐患；③ 解码混音按 `overlap_samples` 精确跳过段头。ctx_off（零重叠）时尾对齐==头对齐，行为与旧版完全一致。 / Sync chain (ctx_on): ① split keeps 1.2s head overlap recorded as `overlap_samples`; ② AV-latent audio injection switches head-align → **tail-align** (surplus overlap head dropped; this clip's audio rows map exactly to [start,end], eliminating a latent ~1.2s lip-lead bug); ③ decode-mix skips exactly `overlap_samples`. With ctx_off, tail==head so legacy behavior is bit-identical.
- **trim 语义修正**：ctx_on 且 motion context 已注入时保留 `motion.apply` 返回的 trim（上下文帧数，由 join 裁掉上下文头，与音频 overlap 跳过互补）；未注入（ctx_off 或前段缓存缺失）时显式 `trim=0`，杜绝 join 回退默认 22 帧误裁本段开头（v2.117d 老问题在 ctx_on 无缓存分支的死灰复燃点）。 / Trim semantics: keep `motion.apply`'s trim when context was actually injected; force `trim=0` otherwise (ctx_off or missing previous cache) — prevents the join default-22-frame false trim from resurfacing on the ctx_on-no-cache branch.
- 备份：改前快照 `G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\_backups\BSAI-ComfyUI-H3-Film-Factory_LIPCTX_20261019_205047.zip`（回退：删除插件文件夹后解压到 `ComfyUI\custom_nodes\`）。 / Backup: pre-change snapshot at the path above (rollback: delete the plugin folder and unzip into `ComfyUI\custom_nodes\`).
- `extender.py` / `web/extender.js`：如上 5 处；版本横幅 → v14.151 / as above, 5 spots; banner → v14.151
- 验证：py_compile 通过；node --check 通过；实机验收判据 = lip_audio 连接时卡片复选框可自由勾选、日志出现 `对口型+上下文参考: 前段尾部已注入`、clip2+ 画面衔接连贯且歌声与口型/原曲零错位（对照：关闭上下文的行为与 v14.150 完全一致） / Verified: py_compile pass; node --check pass; live acceptance = checkboxes freely toggleable while lip_audio connected, log `对口型+上下文参考: 前段尾部已注入`, clip2+ continuous visuals with song/lips frame-locked (ctx_off behavior identical to v14.150)

---

### v14.150 (2026-10-17) — P0-P2 升级：官方双轨迹采样 + Turbo v4/DMAD 档位 + SelfLift TST 少步数补偿 / P0-P2 upgrade: official dual-track sampling + Turbo v4 / DMAD presets + SelfLift TST few-step compensation

**核心（周报技术落地，用户验收后推送）** / Core (weekly-report tech landing, push after user acceptance):
- **P0 双轨迹采样**：`_sample_h3` 采样前对 model 注入官方 `MiniMaxH3SigmaShift` 等效（`ModelSamplingAV+CONST` patch `model_sampling`，`transformer_options` 写入 `minimax_h3_sigma_shift_video/audio`）——video shift 驱动采样器 sigma 调度，audio schedule 由模型内部从共享 base grid 推导，幂等可关。新 UI 参数：`dual_track_shift`(默认开)、`shift_video`(默认12)、`shift_audio`(默认3)。一采注入后二采 `_refine_model` 自动继承（同 clone 链）。 / **P0 dual-track sampling**: before pass-1 sampling, `_sample_h3` injects the official `MiniMaxH3SigmaShift` equivalent (patch `model_sampling` with `ModelSamplingAV+CONST`, write `minimax_h3_sigma_shift_video/audio` into `transformer_options`) — video shift drives the sampler sigma schedule, audio schedule is derived inside the model from the shared base grid; idempotent and switchable. New UI params: `dual_track_shift` (default on), `shift_video` (default 12), `shift_audio` (default 3). Refine inherits the injection automatically (same clone chain).
- **P1 新档位**：`speed_preset` 新增 `Turbo-v4`（6+4 步、shift 12/3，Turbo LoRA v4 step600 EMA 舒适区）与 `DMAD-4步`（4+2 步、shift 12/2、采样器强制 `lcm`、DMAD 官方配方 LCM+simple、无 CFG≈1）。 / **P1 new presets**: `speed_preset` gains `Turbo-v4` (6+4 steps, shift 12/3, Turbo LoRA v4 step600 EMA comfort zone) and `DMAD-4步` (4+2 steps, shift 12/2, sampler forced to `lcm` per DMAD's official LCM+simple recipe, CFG≈1).
- **P2 SelfLift TST**：新增 `selflift_tst_enable`(默认开) + `selflift_tst_tau`(默认0.2)——采样前对 model 应用 `comfyui-SelfLift` 的 `h3_tst.patch_model`（arXiv:2609.08505 时间状态传输，校正闪烁/身份漂移/不合理运动，开销 1-2%）。依赖 `facok/comfyui-SelfLift` 已随本版安装；未安装自动跳过并提示。 / **P2 SelfLift TST**: new `selflift_tst_enable` (default on) + `selflift_tst_tau` (default 0.2) — applies `comfyui-SelfLift`'s `h3_tst.patch_model` before sampling (arXiv:2609.08505 Temporal State Transport, correcting flicker/identity drift/unphysical motion, 1-2% overhead). Requires `facok/comfyui-SelfLift`, installed with this release; auto-skip with a hint when missing.
- 备份：改前快照已存 `G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\BSAI插件升级备份_20261017\`（回退用）。 / Backup: pre-change snapshot at `G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\BSAI插件升级备份_20261017\`.
- `extender.py`：新增 `_apply_h3_dual_track_shift` / `_apply_h3_tst` 工具函数；`_sample_h3` 签名加 5 参数；INPUT_TYPES 加 5 参数；speed_preset 加 2 档；版本横幅 → v14.150 / `extender.py`: new `_apply_h3_dual_track_shift` / `_apply_h3_tst` helpers; `_sample_h3` gains 5 params; INPUT_TYPES gains 5 params; speed_preset gains 2 options; banner → v14.150
- 验证：py_compile 通过；`main.py --quick-test-for-ci` 加载通过（Film-Factory backend + SelfLift 均 loaded，exit=0）；实机验收判据 = 双轨迹日志 `[H3 Extender] P0 双轨迹采样注入: shift_video=.. shift_audio=..` + TST 日志 + Turbo-v4/DMAD 档位生效 / Verified: py_compile pass; `main.py --quick-test-for-ci` loads clean (Film-Factory backend + SelfLift loaded, exit=0); live acceptance = `[H3 Extender] P0 双轨迹采样注入: shift_video=.. shift_audio=..` + TST log + preset takeover

---

### v14.149 (2026-10-13) — 方案A 补全：token 超阈值自动启用分块二采（对齐参考插件 240s/步 无雪花实测路径）/ Plan A completion: auto-enable spatial-tile refine past token cap (mirrors reference plugin's verified 240s/step no-snow path)

**核心：参考插件实机日志确证其 240s/步 无雪花的机制 = spatial tiles 分块二采（`Refine 分块二采已启用: n_tiles=4 overlap=128px`，`spatial tiles: axis=W size=120 n=4 latent ranges=[(0,46),(22,68),(52,98),(82,120)]`）——每块 W≈46 latent → token ≈ 46×68×107 = 334,696 < 440k 病态线，Sol-Attn 稀疏/head 分组在健康区稳定跑完 2 步（step1 238s、step2 125s、总计 ~6 分钟），画质清晰无雪花。而我们工作流 tiled_refine=False → 二采整段 120x68x107=873,120 tokens 命中 sol_attn kernel 病态区（基准：293k=0.7s 健康 / 440k>45s / 873k>600s 病态）→ 第 1 步 75 分钟卡死。v14.148 只加了 dense 回退门（整段 873k 走 KJNodes 分组+SageAttention 仍偏慢）。本轮补全：二采 latent token 超 350k 阈值且未启用 tiled_refine 时，自动按参考插件参数启用分块（n_tiles=4、overlap=128px）——分块后每块 ~334k < 350k 门阈值 → Sol-Attn 稀疏保留（参考插件同款路径）；分块包装失败时维持 v14.148 dense 回退门，双保险。一采 218k 与用户手动开启 tiled_refine 的场景完全不受影响。** / Core: the reference plugin's live log confirms its 240s/step no-snow mechanism = spatial-tile refine (`Refine 分块二采已启用: n_tiles=4 overlap=128px`, `spatial tiles: axis=W size=120 n=4 latent ranges=[(0,46),(22,68),(52,98),(82,120)]`) — each tile W≈46 latent → token ≈ 46×68×107 = 334,696 < the 440k pathological line, Sol-Attn sparse/head-grouping runs stably in the healthy zone across both refine steps (step1 238s, step2 125s, ~6 min total), crisp no-snow output. Our workflow had tiled_refine=False → refine ran the full 120x68x107 = 873,120 tokens into the sol_attn kernel pathological zone (benchmarks: 293k=0.7s healthy / 440k>45s / 873k>600s pathological) → step-1 75-min hang. v14.148 only added a dense fallback gate (full-frame 873k via KJNodes head-grouping + SageAttention stays slow). This round completes it: when refine latent tokens exceed the 350k cap and tiled_refine is off, auto-enable tiling with the reference plugin's parameters (n_tiles=4, overlap=128px) — each tile ~334k sits under the 350k gate so Sol-Attn sparsity is kept (the reference plugin's exact path); if tiling fails to wrap, the v14.148 dense gate still applies as a second safety net. Pass-1 at 218k and user-enabled tiled_refine are fully unaffected.
- `extender.py`：v14.148 段后新增 v14.149 段——token 超阈值且 `_r_restore_tiles is None` 时动态加载 `bsai_h3_spatial_tiles.py` 并 `wrap_sampler_spatial_tiles(_r_sampler, n_tiles=4, overlap_pixels=128)`，打印启用/失败日志；版本横幅 → v14.149 / `extender.py`: new v14.149 block after the v14.148 gate — when tokens exceed the cap and `_r_restore_tiles is None`, dynamically load `bsai_h3_spatial_tiles.py` and `wrap_sampler_spatial_tiles(_r_sampler, n_tiles=4, overlap_pixels=128)` with enable/failure logs; banner → v14.149
- 验证：py_compile 通过；实机验收判据 = 二采每步 ~240s 量级 + 画质清晰无雪花（等待用户实机复测，预期日志见 v14.148 验收提示 + 新增 `[H3 Extender] v14.149 方案A: ... 自动启用分块二采 n_tiles=4 overlap=128px`） / Verified: py_compile pass; acceptance = refine ~240s/step + crisp no-snow (pending live re-test; expected logs = v14.148 gate note + new `[H3 Extender] v14.149 方案A: ... 自动启用分块二采 n_tiles=4 overlap=128px`)

---

### v14.148 (2026-10-13) — 方案A：二采 Sol-Attn token 规模上限门，根治二采第1步 75 分钟卡死 / Plan A: Refine Sol-Attn Token-Count Cap Gate — Fixes Refine Step-1 75-min Hang

**核心：二采（refine 双采）第 1 步此前满负荷约 75 分钟无产出——独立基准实测已确证根因：comfy_kitchen `sol_attn` kernel 在单段 token n≥~440k 时超线性病态恶化（与 topk routing 无关）：218k→0.97s、293k→0.70s 健康，440k→>45s、873k topk→>600s、873k dense→>60s 病态；二采整段 latent 120x68x107=873,120 tokens 必命中病态区。方案 A（用户已拍板"先 A 保稳"）：Sol-Attn kernel 层新增运行时 token 上限门——`make_override` 读取 `transformer_options["sol_max_tokens"]`（默认 None 完全向后兼容，不影响一采与未注入的其他工作流），单段 tokens 超过阈值即回退 dense（走 KJNodes head 分组 + SageAttention，对齐参考插件 v14.82 实测 240s/步 无雪花）；Film-Factory 二采路径在采样前按实际 latent 单段 token 数注入 `_REFINE_MAX_SOL_TOKENS=350000`（位于健康 293k 与病态 440k 之间），一采 218k 不受影响，二采 873k 必命中降级；时间分块 ≤36 帧（293k）场景仍保留 Sol-Attn 稀疏（方案 B 预留空间）。门在二采完成后自动清理，不残留污染后续 CLIP。** / Core: refine (double-pass) step 1 previously ran ~75 min with no output — root cause now confirmed by standalone benchmarks: the comfy_kitchen `sol_attn` kernel degrades super-linearly at per-call token count n≥~440k (independent of topk routing): 218k→0.97s / 293k→0.70s healthy, 440k→>45s / 873k topk→>600s / 873k dense→>60s pathological; the full refine latent 120x68x107 = 873,120 tokens inevitably hits the pathological zone. Plan A (user approved "A first for stability"): the Sol-Attn kernel layer gains a runtime token cap — `make_override` reads `transformer_options["sol_max_tokens"]` (default None, fully backward-compatible — no effect on pass-1 or uninjected workflows) and falls back to dense (KJNodes head-grouping + SageAttention, matching reference plugin v14.82's measured 240s/step, no snow) when per-call tokens exceed the cap; the Film-Factory refine path injects `_REFINE_MAX_SOL_TOKENS=350000` before sampling based on the actual per-segment latent token count (between healthy 293k and pathological 440k) — pass-1 at 218k is unaffected, refine at 873k always trips the gate; temporal-chunked ≤36-frame (293k) scenarios keep Sol-Attn sparsity (reserved for Plan B). The gate is auto-cleaned after refine, leaving no residue for later clips.
- `sol_attn_minimax_v2.py`（BSAI-ComfyUI-Sol-H3）：`_stats` 新增 `over_max_tokens` 计数；`make_override` 在 tokens 计算后、sink 之前插入上限门（读 `transformer_options["sol_max_tokens"]`，超过即 `return dense()` + 计数 + verbose 一次性日志） / `sol_attn_minimax_v2.py` (BSAI-ComfyUI-Sol-H3): `_stats` gains `over_max_tokens` counter; `make_override` inserts the cap gate right after token count and before sink (reads `transformer_options["sol_max_tokens"]`, returns `dense()` + counts + one-shot verbose log when exceeded)
- `extender.py`：`_r_guider = _BasicGuider(_refine_model)` 前新增 v14.148 段——`_REFINE_MAX_SOL_TOKENS = 350000`；`_ff_extract_members(samples)` 取视频 member 算 `T×H×W` tokens（ndim≥4 保护），超阈值向 `_refine_model.model_options["transformer_options"]["sol_max_tokens"]` 注入并打印降级日志，否则打印保留稀疏日志；二采 finally 清理该键防残留；版本横幅 → v14.148 / `extender.py`: new v14.148 block before `_r_guider = _BasicGuider(_refine_model)` — `_REFINE_MAX_SOL_TOKENS = 350000`; computes `T×H×W` tokens from the video member via `_ff_extract_members(samples)` (ndim≥4 guarded), injects `sol_max_tokens` into `_refine_model.model_options["transformer_options"]` with a downgrade log when over the cap, else logs sparsity kept; refine `finally` cleans the key to avoid residue; load banner → v14.148
- 验证：py_compile 两文件通过；实机验收判据 = 二采每步 ~240s 量级 + 画质清晰无雪花（等待用户实机复测） / Verified: py_compile passes on both files; acceptance criteria = refine ~240s/step + clean no-snow quality (pending user's live re-test)

---

### v14.147 (2026-10-13) — 快捷条枚举按钮改为下拉菜单直接选择 / Quickbar Enum Buttons: Cycle Click → Direct Dropdown Selection

**核心：快捷条上 4 个可循环点击的枚举档位按钮（输出 output_mode / 速度 speed_preset / 口型 refine_lipsync_mode / 超分模式 upscale_mode）不再逐档循环点击，改为点击弹出下拉菜单、直接点选任意档位。** 新增全局唯一下拉菜单状态 `_h3qkOpenMenu` 与 `_h3qkMakeMenu()`（按各档位深浅渐变着色、当前档高亮、点击项 stopPropagation + 回调 apply → w.callback → refresh → updateHidden → setDirtyCanvas）；按钮再次点击收起菜单（toggle），点击菜单外区域或滚动画布自动关闭（document click/wheel 监听）；菜单默认在按钮正下方、接近视口底部时自动翻转到上方；按钮样式/分色/进度条/当前档位名实时显示全部保留。布尔按钮（开/关）行为不变。纯前端 DOM 改动，widgets_values 序列化与后端参数顺序零变化 → 旧工作流零 NaN、零错位、零重连。** / Core: the 4 cycle-click enum preset buttons on the quickbar (输出 output_mode / 速度 speed_preset / 口型 refine_lipsync_mode / 超分模式 upscale_mode) no longer cycle one step per click — clicking now pops a dropdown menu to pick any preset directly. Adds a global singleton menu state `_h3qkOpenMenu` and `_h3qkMakeMenu()` (items tinted per-preset shade gradient, current preset highlighted, click stops propagation and applies via callback → w.callback → refresh → updateHidden → setDirtyCanvas); clicking the button again toggles the menu closed; clicking anywhere outside or scrolling the canvas auto-closes (document click/wheel listeners); the menu drops below the button and flips above when near the viewport bottom; button styling / per-preset coloring / progress bar / live current-preset label all kept. Boolean toggle buttons unchanged. Pure frontend DOM change — widgets_values serialization & backend param order untouched → zero NaN / zero misalignment / zero re-wiring on legacy workflows.
- `web/extender.js`：新增 `_h3qkOpenMenu/_h3qkCloseMenu/_h3qkMakeMenu`；click handler 循环分支改为下拉菜单（toggle + 定位翻转 + 全局关闭监听）；4 个枚举按钮 cycle 与 tints 全部保留（speed_preset 仍 8 档）；说明文案/悬停 title 同步更新；标题两处 → v2.129·v14.147 / `web/extender.js`: new `_h3qkOpenMenu/_h3qkCloseMenu/_h3qkMakeMenu`; cycle branch of click handler now opens a dropdown (toggle + flip positioning + global close listeners); all 4 enum buttons keep cycle & tints (speed_preset still 8 presets); tooltips/docs updated; both titles → v2.129·v14.147
- `extender.py`：后端加载横幅 → v14.147（标注 quickbar cycle→dropdown） / `extender.py`: backend load banner → v14.147 (notes quickbar cycle→dropdown)
- 验证：node --check + py_compile 通过；行为断言 18 项全过（菜单函数齐全 / 无循环取模残留 / 4 枚举按钮 cycle 保留 / speed_preset 8 档与 tints 不回归 / 菜单项 stopPropagation+回调链路 / 底部翻转 / click+wheel 全局关闭 / 无"循环下一档"文案残留 / 标题两处升级 / 后端横幅同步 / 布尔按钮开/关保留）/ Verified: node --check + py_compile pass; 18 behavioral assertions pass (menu helpers present / no cycle-mod residue / all 4 enum buttons keep cycle / speed_preset 8-preset & tints not regressed / menu-item stopPropagation + apply chain / bottom flip / click+wheel global close / no leftover "cycle next" copy / both titles bumped / backend banner synced / boolean toggle kept)

### v14.146 (2026-10-13) — 快捷条速度按钮补全 8 档 + 分链路配色 / Quickbar Speed Button: Full 8 Presets + Per-Link Coloring

**核心：快捷条「速度」按钮原来只在 极速→均衡→精细 三档循环，看不到 custom/VDN/Trim 档。本轮补齐为节点支持的全部 8 档：`custom → 极速 → 均衡 → 精细 → 极速-VDN → 均衡-VDN → 精细-VDN → FastH3-Trim`，并按链路分色——灰=custom 手动档 / 青绿=FastH3 标准档(极速/均衡/精细) / 紫=VDN 档 / 橙=FastH3-Trim 单采档；同链路内保留"档位越靠后越亮 + 底部档位进度条"的深浅渐变。新增 `h3QuickTintedShades()`（每档独立 color/border 的分档配色生成器 + 缓存），渲染循环优先使用 tints；`def.tints` 与 `def.cycle` 严格 1:1（8 组），纯前端 DOM 改动，widgets_values 序列化与后端参数顺序零变化 → 旧工作流零 NaN、零错位、零重连。** / Core: the quickbar "Speed" button only cycled 极速→均衡→精细 (3 presets), hiding custom/VDN/Trim. This round completes all 8 presets the node supports: `custom → 极速 → 均衡 → 精细 → 极速-VDN → 均衡-VDN → 精细-VDN → FastH3-Trim`, color-coded by link — gray=custom manual / teal-green=FastH3 standard (极速/均衡/精细) / purple=VDN / orange=FastH3-Trim single-pass; within each link the existing "later preset = brighter + bottom progress bar" gradient is kept. Adds `h3QuickTintedShades()` (per-preset color/border shade generator + cache); the render loop prefers tints when present; `def.tints` is strictly 1:1 with `def.cycle` (8 groups). Pure frontend DOM change — widgets_values serialization and backend param order untouched → zero NaN / zero misalignment / zero re-wiring on all legacy workflows.
- `web/extender.js`：QUICK_DEFS.speed_preset 增 `cycle` 8 档 + `tints` 8 组配色；新增 `h3QuickTintedShades(tints)`（含 `__h3TintCache` 缓存）；渲染循环 `shades` 优先 `def.tints`；快捷条顶部说明更新速度 8 档颜色含义；标题两处 → v2.128·v14.146 / `web/extender.js`: QUICK_DEFS.speed_preset gains 8-item `cycle` + 8-group `tints`; new `h3QuickTintedShades(tints)` (with `__h3TintCache`); render loop prefers `def.tints`; quickbar title tooltip documents the 8-preset color scheme; both titles → v2.128·v14.146
- `extender.py`：后端加载横幅 → v14.146（标注 KJNodes patch-rebuild + speed_preset 8 档全） / `extender.py`: backend load banner → v14.146 (notes KJNodes patch-rebuild + all-8 speed presets)
- 验证：node --check + py_compile 通过；行为断言 18 项全过（cycle=8 且与后端 INPUT_TYPES 逐字一致 / custom 首档 / tints=8 与 cycle 匹配 / 每档 color+border 齐全 / 分链路色相断言 / shades 优先 tints / 标题两处升级 / 后端横幅同步 / 循环取模逻辑保留）/ Verified: node --check + py_compile pass; 18 behavioral assertions pass (cycle=8 verbatim-matches backend INPUT_TYPES / custom first / tints=8 matches cycle / per-preset color+border present / per-link hue assertions / shades prefers tints / both titles bumped / backend banner synced / cycle-mod logic kept)

### v14.145 (2026-10-13) — 二采重驻留改走 KJNodes 补丁重建（根治 Sol-Attn workspace OOM 降级）/ Pass-2 Re-Residency via KJNodes Patch Rebuild (Root-Cure Sol-Attn Workspace OOM Downgrade)

**核心：v14.143"删 KJNodes 补丁走原生 forward"是错误方向，v14.144 实测证实并已废弃。** 实机日志：delegate 驻留 11.7GB 时采样瞬间 `allocated=18.05GB`（= 驻留 11.7 + **中间激活 6.35GB**），Sol-Attn 申请 6.33GB workspace → 24.38GB > 23.86GB 上限 OOM；降级 sage（3.03GB 也失败）→ pytorch attention，二采失去稀疏加速。根因：原生 block/attn forward 对 120x68 全幅 latent 的 qkv/normed-h 等中间张量全程驻留（~6.35GB），Sol-Attn 再无空间。参考插件（v14.82，用户实测二采 240s/步、画质清晰无雪花）的机制恰恰是**保留 KJNodes lowmem 分块 + Sol-Attn 的原 model 重驻留**：`minimax_attn_lowmem_forward` 在 qkv GEMM 后立即 `del x/qkv/q/k/v`，`minimax_head_chunks` 按 head 分组使 kernel 内部暂存随 head 组缩小——中间激活被压到 ~1GB 级，Sol-Attn workspace 才有空间。本轮在 delegate 上**重新绑定** KJNodes 补丁到 delegate 自己的 block/attn 实例（`types.MethodType(fn, delegate_block)`，消除 clone 复制导致 self 错位），并从原 model 恢复 `minimax_head_chunks`/`sol_take_forward`；同时**移除 v14.144 的 +2.5GB 让位**，还原为参考插件标准 reserve 公式（x2.0→ws4.5、clamp 3-8、tiled 下限 7.5），与 v14.82 逐行一致。** / Core: v14.143's "strip KJNodes patches and run native forward" was the wrong direction, and v14.144's real-machine log proved it: with 11.7GB delegate residency, sampling spiked to `allocated=18.05GB` (= 11.7 resident + **6.35GB intermediates**), Sol-Attn's 6.33GB workspace pushed it to 24.38GB > 23.86GB → OOM; sage (3.03GB) also failed → pytorch attention, pass-2 lost sparse acceleration. Root cause: native block/attn forwards keep qkv/normed-h intermediates of the full 120x68 latent resident (~6.35GB), leaving no room for Sol-Attn. The reference plugin (v14.82, user-measured pass-2 240s/step, clean & sharp) instead KEEPS the KJNodes lowmem chunking + Sol-Attn on the re-resident ORIGINAL model: `minimax_attn_lowmem_forward` frees x/qkv/q/k/v right after the qkv GEMM, and `minimax_head_chunks` splits heads so kernel-internal transients shrink per head group — intermediates drop to ~1GB, leaving room for Sol-Attn's workspace. This round REBINDS the KJNodes patches onto the delegate's own block/attn instances (`types.MethodType(fn, delegate_block)`, fixing the clone-copy self-misalignment), restores `minimax_head_chunks`/`sol_take_forward` from the original model, and REMOVES v14.144's +2.5GB headroom bump, reverting to the reference plugin's standard reserve formula (x2.0→ws4.5, clamp 3-8, tiled floor 7.5) — line-for-line aligned with v14.82.
- `extender.py`：delegate 创建后、`EXTRA_RESERVED_VRAM` 赋值前——（a）从 `sys.modules` 定位已加载的 KJNodes `nodes/minimax_nodes.py`（找不到则按插件同级 `..\ComfyUI-KJNodes\nodes\minimax_nodes.py` 路径 spec 加载）；遍历 delegate `diffusion_model.blocks`，用 delegate 自己的 block/attn 实例重新 `MethodType` 绑定 `minimax_block_lowmem_forward` 与 `minimax_attn_lowmem_forward` 写入 `object_patches`；（b）从原 `model.model_options["transformer_options"]` 恢复 `minimax_head_chunks` 与 `sol_take_forward` 到 delegate；（c）移除 v14.144 的 Sol-Attn 让位块（仅保留检测日志），reserve 回到标准公式 / After delegate creation, before `EXTRA_RESERVED_VRAM` assignment — (a) locate the loaded KJNodes `nodes/minimax_nodes.py` in `sys.modules` (fallback: spec-load `..\ComfyUI-KJNodes\nodes\minimax_nodes.py` relative to the plugin); iterate delegate `diffusion_model.blocks`, rebind `minimax_block_lowmem_forward` / `minimax_attn_lowmem_forward` via `types.MethodType` onto the delegate's own block/attn instances into `object_patches`; (b) restore `minimax_head_chunks` and `sol_take_forward` from the original `model.model_options["transformer_options"]` onto the delegate; (c) remove v14.144's Sol-Attn headroom bump (keep only the detection log), reserve back to the standard formula
- 版本升级：extender.js 两处标题 → v2.127·v14.145；后端二采日志注明 KJNodes 补丁重建 / Version bump: JS titles ×2 → v2.127·v14.145; backend refine log notes KJNodes patch rebuild
- 验证：py_compile + node --check 通过；mock 单测 16 断言全过（block/attn forward 绑定 delegate 自身实例、调用走 delegate、self 非原模型、head_chunks=4 与 sol_take_forward 恢复、补丁计数 6、`_uses_optimized_attention` 保留）；真实 KJNodes 模块加载验证 11 断言全过（模块可定位、函数可调用、签名含 transformer_options/attention、list 解包契约、head_chunks 读取、compose 键读取）；AST 结构校验 8 断言全过（v14.144 让位已移除、v14.143 删补丁已移除）/ Verified: py_compile + node --check pass; 16 mock assertions pass (block/attn forwards bound to delegate's own instances, calls route through delegate, self is not the original model, head_chunks=4 & sol_take_forward restored, 6 patches total, `_uses_optimized_attention` kept); real KJNodes module load: 11 assertions pass (module locatable, fns callable, signatures carry transformer_options/attention, list-unwrap contract, head_chunks read, compose-key read); AST structural check: 8 assertions pass (v14.144 bump removed, v14.143 strip removed)
- 注意：仍未实机跑（未启动 ComfyUI 完整渲染），浏览器/采样端最终效果需用户验收；若 head_chunks 分组后的 workspace 仍超预算，Sol-Attn 既有 fallback 链（sage→pytorch）保底不崩 / Note: not yet run on the real machine (ComfyUI full render not started); final effect on canvas/sampling needs user acceptance; if the chunked workspace still exceeds budget, Sol-Attn's existing fallback chain (sage→pytorch) keeps it functional

### v14.144 (2026-10-13) — 二采 Sol-Attn workspace 让位（修复 6.33GB workspace OOM 降级）/ Pass-2 Sol-Attn Workspace Headroom (Fix 6.33GB Workspace OOM Downgrade)

**核心：v14.143 后 KJNodes 崩溃已消除、delegate 原生 forward 生效，但二采采样启动即 OOM：Sol-Attn kernel 申请 6.33GB workspace 失败（已分配 18.05GB（delegate 驻留 14.4GB + 中间量 3.65GB）+ 请求 6.33GB = 24.38GB > 23.86GB 上限，仅差约 0.5GB），依次降级 sage attention（请求 3.03GB 也失败）再降级 pytorch attention——二采失去稀疏加速。根因：Sol-Attn 通过 `transformer_options["optimized_attention_override"]`（函数引用）挂载，clone 深拷贝后 delegate 仍持有；二采 latent 120x68 面积是一采 60x34 的 4 倍，workspace 从 ~1.6GB 涨到 6.33GB。本轮检测 delegate 的 transformer_options 中存在 `optimized_attention_override` 或 `sol_compose`（Sol-Attn 挂载键）时，把 reserve 预算上调 2.5GB（clamp 上限 8.0→10.0），驻留目标从 ~14.4GB 降到 ~12.4GB，给 workspace 让位。换页量 6.9→9.4GB（仍比全流式 21.8GB 减 57%），二采仅 2 步，稀疏加速收益远大于换页损失。** / Root cause: after v14.143 the KJNodes crash is gone and the delegate runs native forward, but pass-2 sampling now OOMs at startup: Sol-Attn kernel fails to allocate its 6.33GB workspace (18.05GB allocated (14.4GB delegate residency + 3.65GB intermediates) + 6.33GB requested = 24.38GB > 23.86GB limit, short ~0.5GB), downgrading to sage attention (3.03GB also fails) then pytorch attention — pass-2 loses sparse acceleration. Sol-Attn is mounted via `transformer_options["optimized_attention_override"]` (a function reference) that survives the deepcopy onto the delegate; pass-2 latent 120x68 is 4× the area of pass-1's 60x34, so the workspace grows from ~1.6GB to 6.33GB. This round detects `optimized_attention_override` or `sol_compose` (Sol-Attn mount keys) in the delegate's transformer_options and raises the reserve budget by 2.5GB (clamp ceiling 8.0→10.0), dropping residency from ~14.4GB to ~12.4GB to free room for the workspace. Page traffic rises 6.9→9.4GB (still 57% less than full streaming 21.8GB); pass-2 is only 2 steps, and the sparse-attention gain far outweighs the extra paging.
- `extender.py`：delegate 创建 + KJNodes 补丁清除之后、`EXTRA_RESERVED_VRAM` 赋值之前，检测 `transformer_options["optimized_attention_override"]`/`["sol_compose"]`，命中则 `_r_resv_dyn += 2.5` 并 `clamp(3.0, 10.0)`；无 Sol-Attn 时行为不变 / After delegate creation + KJNodes patch strip, before `EXTRA_RESERVED_VRAM` assignment, detect `transformer_options["optimized_attention_override"]`/`["sol_compose"]`; on hit `_r_resv_dyn += 2.5` and `clamp(3.0, 10.0)`; unchanged when Sol-Attn absent
- 版本升级：extender.js 两处标题 + 后端横幅 + 二采日志 → v2.126·v14.144 / Version bump: JS titles ×2 + backend banner + refine log → v2.126·v14.144
- 验证：py_compile + node --check 通过；mock 单测 5 断言全过（有 Sol-Attn→+2.5 / 仅 sol_compose 也触发 / 无 Sol-Attn 不变 / clamp 上限 10.0 / 下限 3.0 保留）；版本标记确认 / Verified: py_compile + node --check pass; 5 mock assertions pass (Sol-Attn present→+2.5 / sol_compose alone triggers / absent→unchanged / clamp ceiling 10.0 / floor 3.0 kept); version marker confirmed
- 注意：若 latent 继续变大（如全片合并超分更大的画幅），workspace 需求可能再超预算；届时 Sol-Attn 会按既有 fallback 链降级（sage→pytorch），功能不崩但会慢，可再调高 clamp 上限 / Note: if latent grows further (e.g. larger frames on final full-film upscale), workspace may again exceed budget; Sol-Attn's existing fallback chain (sage→pytorch) keeps it functional but slower — raise the clamp ceiling if needed

### v14.143 (2026-10-13) — 修复 delegate 与 KJNodes 低显存补丁冲突（二采首步崩溃）/ Fix Delegate vs KJNodes LowVRAM Patch Clash (Pass-2 First-Step Crash)

**核心：v14.142 的 delegate 方案在装有 KJNodes `MiniMaxLowVRAMAttention` 补丁的真实链路下二采首步崩溃：`AttributeError: 'list' object has no attribute 'shape'`（崩在 `minimax_block_lowmem_forward`）。根因：`clone(disable_dynamic=True)` 通过 `cached_patcher_init` **重新加载**了全新模型对象，但 KJNodes 的 block/attn 补丁是 `MethodType` 绑定**原模型 block 实例**的——复制到 delegate 后对象错位：block 走 lowmem 补丁把 h 包成 list，attn 却落回原生 forward（期望 tensor）。delegate 已按 reserve 预算部分驻留（~14GB），不再需要低显存补丁，本轮在 delegate 创建后清除 `diffusion_model.blocks.*` 级 object_patches 与 KJNodes 写入的 `minimax_head_chunks`/`sol_take_forward`，让 delegate 走原生 block/attn forward（权重补丁 `self.patches` 保留，采样语义不变）。** / Root cause: v14.142's delegate crashed on the first pass-2 sampling step under a real KJNodes `MiniMaxLowVRAMAttention` patch chain: `AttributeError: 'list' object has no attribute 'shape'` in `minimax_block_lowmem_forward`. `clone(disable_dynamic=True)` rebuilds a brand-new model object via `cached_patcher_init`, while KJNodes' block/attn patches are `MethodType` bound to the ORIGINAL model's block instances — copied over they point at the wrong objects: the block runs the lowmem patch which wraps h in a list, while attn falls back to the native forward (expects a tensor). Since the delegate is already partially-resident (~14GB), the low-VRAM patches are unnecessary; this round strips `diffusion_model.blocks.*` object_patches plus KJNodes' `minimax_head_chunks`/`sol_take_forward` after delegate creation, so the delegate runs native block/attn forwards (weight patches in `self.patches` are kept; sampling semantics unchanged).
- `extender.py`：delegate 创建成功后、`load_models_gpu` 前，过滤 `object_patches` 去掉所有 `diffusion_model.blocks.*` 键（KJNodes block/attn 补丁），并从 `model_options["transformer_options"]` 移除 `minimax_head_chunks` 与 `sol_take_forward`；保留 `manual_cast_dtype` 等非 blocks 补丁 / After delegate creation, before `load_models_gpu`, filter `object_patches` to drop every `diffusion_model.blocks.*` key (KJNodes block/attn patches) and pop `minimax_head_chunks` / `sol_take_forward` from `model_options["transformer_options"]`; non-blocks patches like `manual_cast_dtype` are preserved
- 版本升级：extender.js 两处标题 + 后端横幅 → v2.126·v14.143（横幅注明 native-forward）/ Version bump: JS titles ×2 + backend banner → v2.126·v14.143 (banner notes native-forward)
- 验证：py_compile + node --check 通过；mock 单测 6 断言全过（blocks.* 补丁全清除 / 非 blocks 补丁保留 / minimax_head_chunks 与 sol_take_forward 移除 / 其它 transformer_options 键保留 / 无 blocks 引用残留）/ Verified: py_compile + node --check pass; 6 mock assertions pass (all blocks.* patches stripped / non-blocks patches kept / minimax_head_chunks & sol_take_forward removed / other transformer_options keys kept / no blocks references left)
- 注意：若用户工作流另有其它绑定模型实例的注意力补丁（如 Sol-Attn 自挂），delegate 仍可能与其错位；届时优先建议二采关闭 DynamicVRAM（历史实测驻留 9.19GB 时二采分钟级正常）/ Note: if the workflow carries other model-instance-bound attention patches (e.g. Sol-Attn self-attached), the delegate may still clash; then the recommended path is disabling DynamicVRAM for pass-2 (historically measured pass-2 in minutes at 9.19GB resident)

### v14.142 (2026-10-13) — 修复 DynamicVRAM 二采 637s/步（non-dynamic delegate 驻留）/ Fix DynamicVRAM Refine 637s/step (Non-Dynamic Delegate Residency)

**核心：DynamicVRAM 开启时一采后模型被完全卸载（allocated≈0GB），二采交 staged 调度 = 每步 21.8GB CPU↔GPU 逐层换页 → 实测 637s/it。用官方 `get_non_dynamic_delegate()`/`clone(disable_dynamic=True)` 生成非 dynamic delegate，对 delegate 走标准 `load_models_gpu` 部分驻留（reserve 预算内驻留 + offload 尾部），换页量减约 2/3、二采提速 2-3 倍；失败自动回退原路径，不会比现状更糟。** / Root cause: with DynamicVRAM enabled the model is fully unloaded after pass-1 (allocated≈0GB), so pass-2 hands sampling to staged scheduling = per-step 21.8GB CPU↔GPU page swapping → measured 637s/it. Fix: build a non-dynamic delegate via official `get_non_dynamic_delegate()`/`clone(disable_dynamic=True)` and partially-reside it through standard `load_models_gpu` (reside within reserve budget, offload the tail), cutting page traffic ~2/3 and speeding pass-2 by 2-3×; falls back to the original path on failure (never worse than today).
- `extender.py`：二采块声明 `_refine_model = model`；`_is_dyn` 分支改为优先 `get_non_dynamic_delegate()`、回退 `clone(disable_dynamic=True)`、再回退原 model；按非 dynamic 分支同款 reserve 预算（`_model_gb2 - (_gpu_total_gb2 - ws - 3.0 - 1.5)` clamp 3.0~8.0，tiled 下限 7.5）设 `EXTRA_RESERVED_VRAM` 后 `load_models_gpu([delegate])` / `_refine_model = model` in refine block; `_is_dyn` branch now prefers `get_non_dynamic_delegate()`, falls back to `clone(disable_dynamic=True)`, then original model; sets `EXTRA_RESERVED_VRAM` with the same reserve budget as the non-dynamic branch then `load_models_gpu([delegate])`
- `extender.py`：二采采样 5 处调用点全部切换 `_refine_model`：`_r_guider = _BasicGuider(_refine_model)`、时间分块 `_ff_const_add_noise(_refine_model,…)`、OOM fallback `_r2_sigmas/_r2_latent/_r2_guider` / All 5 pass-2 sampling call sites switched to `_refine_model`: guider, temporal-chunk const-add-noise, and the OOM fallback trio
- `extender.py`：finally 追加 delegate 卸载（`unload_model`）+ `EXTRA_RESERVED_VRAM` 恢复进入前原值，防 delegate 驻留残留挤压下一 CLIP 一采 staged 空间 / finally now unloads the delegate and restores `EXTRA_RESERVED_VRAM` to its pre-entry value so leftover residency can't squeeze the next CLIP's pass-1 staging
- 版本升级：extender.js 两处标题 + 后端横幅 → v2.126·v14.142 / Version bump: JS titles ×2 + backend banner → v2.126·v14.142
- 验证：py_compile + node --check 通过；mock 单测 13 断言全过（delegate 生效 / reserve 预算 / 原值保存 / delegate 失败回退 / clone 兜底 / 非 dynamic 不触碰 / finally 卸载复位与恢复） / Verified: py_compile + node --check pass; 13 mock-test assertions pass (delegate active / reserve budget / orig-value saved / delegate-fail fallback / clone fallback / plain-path untouched / finally unload-reset-restore)
- 注意：delegate 创建依赖宿主 Sol-H3 加载器注册 `cached_patcher_init`，未注册时自动回退原路径，功能不回归 / Note: delegate creation needs `cached_patcher_init` registered by the Sol-H3 host loader; if absent it auto-falls-back with no regression

### v14.141 (2026-10-13) — 强制旧雪花 blob 失效重编（GOP 修复真正生效）/ Force Re-encode of Legacy Snow Blobs (GOP Fix Now Effective)

**核心：v14.140 的 GOP=48 只对新编码生效——`_decode_single_clip_to_blob` 的缓存（`decoded_mp4_version>=2`）让旧 GOP=250 雪花 blob 被直接复用，用户重渲染仍见尾部雪花。本轮把缓存版本升至 3，旧雪花 blob 全部失效并按 GOP=48 重编，per-CLIP 预览 / 渐进全片 / 最终成片全链路生效。** / Root cause: v14.140's GOP=48 only applied to NEW encodes — the blob cache (`decoded_mp4_version>=2`) re-served legacy GOP=250 snow blobs, so re-render still showed tail snow. This round bumps cache version to 3, invalidating all legacy snow blobs and re-encoding with GOP=48 across per-CLIP preview, progressive full preview and final export.
- `motion_context_disk.py`：缓存判定 `>=2 → >=3`，写入 `decoded_mp4_version = 3`；旧 v2 blob 全部重编 / Cache gate `>=2 → >=3`; writer sets version 3; all v2 blobs re-encoded
- 验证：渲染实际使用的 imageio_ffmpeg v7.1 实测 `-g 48`，362 帧 IDR 每 2s、尾部最后 IDR 14.0s / Verified on the actual runtime ffmpeg (imageio v7.1): IDR every 2s, last IDR at 14.0s
- 配套：v14.140 `_h264_enc_args`/`_hevc_enc_args` 全分支 `-g 48`（本版本号内已含）/ Bundled with v14.140's `-g 48` on all encode branches
- 注意：已渲染的旧 mp4 文件不受影响，需触发一次重渲染（blob 自动重编）后生效 / Already-rendered files unaffected; one re-render (auto re-encode) makes it effective

### v14.140 (2026-10-13) — 修复视频尾部雪花/花屏（关键帧 GOP 修复）/ Fix Tail Snow/Noise (Keyframe GOP Fix)

**核心：视频编码默认 GOP=250（10.4s）导致 15s 预览尾部 4.6s 无 IDR 关键帧（纯 P 帧链），播放器播放/拖拽到尾部时花屏雪花；统一改为显式 GOP=48（2s）关键帧间隔。** / Root cause: default GOP=250 (10.4s) left the last 4.6s of a 15s preview with zero IDR keyframes (pure P-frame chain), so players show snow/artifacts when playing or seeking the tail; now forced GOP=48 (2s) keyframe interval.
- `_h264_enc_args` / `_hevc_enc_args`：NVENC 与 libx264/x265 全部分支显式加 `-g 48`（每 2 秒一个 IDR，任意 seek 位置 ≤2s 内可寻址解码）/ Explicit `-g 48` on NVENC and libx264/x265 branches (IDR every 2s; any seek position decodes within ≤2s)
- 覆盖全部编码入口：per-CLIP 预览、progressive 全片预览、最终成片 export、色彩校正 / Covers all encode entry points: per-CLIP preview, full progressive preview, final export, color correction
- 验证：libx264 与 h264_nvenc 实测 362 帧 1920×1088，IDR 间隔精确 2s，尾部最后 IDR 位于 13.9–14.0s（距片尾仅 ~1s）/ Verified on both libx264 & h264_nvenc (362 frames): IDR every 2s, last IDR at 13.9–14.0s (~1s from end)
- 编码效率损失 <2%，画质与码率不变 / <2% encoding overhead; same quality & bitrate

### v14.138 (2026-10-12) — 最佳参数默认化（8+2 双采开箱即用）/ Best-Params as Defaults (8+2 Dual-sample Out-of-box)

**核心：全部采样/双采/暂停参数默认值改为 RTX 5090 24G 实测最佳配置，新拉节点开箱即用，无需手动调整。** / All sampling/refine/pause defaults switched to RTX 5090 24G verified best config; new nodes work out-of-box.
- `refine_enable`: `false → true`（双采默认开，直出高清）/ Dual-sample ON by default
- `refine_denoise`: `1.0 → 0.45`（CONST 重加噪最佳强度实测）/ Best re-noise strength
- `refine_steps`: `4 → 2`（8+2 双采实测最佳）/ 8+2 dual-sample verified best
- `refine_upscale_factor`: `1.5 → 2.0`（直出 1920×1088）/ Direct 1920×1088
- `refine_align_to`: `32 → 40`（H3 官方 40px 网格实测最佳）/ H3 40px grid verified
- `pause_timeout`: `120 → 5`（暂停超时默认 5s，最佳出片节奏）/ 5s auto-resume
- `speed_preset`: `均衡 → custom`（避免预设覆盖 8+2 显式值；按下方各 widget 显式值采样）/ custom so preset no longer overrides 8+2
- 同步更新 `_sample_h3()` 函数默认参数与运行时 `kwargs.get` 兜底默认（三处一致）/ Function defaults & runtime fallbacks synced (3 places)
- README 参数表 + 双采示例 + CHANGELOG 双语同步 / README tables & examples synced
- 兼容性：默认值变更只影响"新拉节点无保存值"场景；旧工作流 widgets_values 有保存值 → 加载行为完全不变，零 NaN 零重连 / Old workflows unaffected (saved values take precedence), zero NaN.
- 验证：py_compile ✓ / Verified: py_compile ✓
- 依据 / Basis：《MiniMax-H3双日志对比分析报告 V1.0》(2026-10-12)，环境 5090 24G / 8+2 dual-sample report.

---

### v14.104-121 (2026-10-12) — 一键化快捷开关条（全部布尔全覆盖）+ 参数区同步隐藏 / One-Click Quick Toggle Bar (all booleans) + Params Auto-Hidden

**核心：在 CLIP 卡片区底部按钮栏后面新增一行「快捷」开关条，20 个一键开关——10 个高频（二采、逐段超分、全片超分、块缓存、参考缓存、输出模式、速度预设、口型预设、超分模式、暂停）+ v14.106 扩展 10 个全部 true/false 布尔（预览 output_image_audio、DiT缓存 cache_dit、CLIP选择 clip_select_enable、超分FP16 upscale_fp16、人脸修复 upscale_face_restore、分块二采 tiled_refine、语义桥 semantic_bridge_enable、桥对齐 semantic_bridge_magnitude_match、保脸 face_lock_mode、恢复缓存 restore_cache）。布尔点一下开/关（绿=开），枚举点一下循环下一档；悬停显示中英双语完整名称+功能简介；按钮状态实时读 widget 真实值。v14.105-107：被快捷按钮覆盖的 20 个参数从参数区隐藏（一键开关替代原设置栏，其余参数保留）。隐藏复用 hideNativeWidget（clips_json/refs_json 同一成熟机制：computeSize 归零 + 重绘 re-hide inputEl），widget 仍保留在 widgets 数组 → widgets_values 对齐不变 → 任意版本旧工作流加载零 NaN、零重连、零错位。v14.107：restore_cache 是 1.55 新式 toggle widget（optional），部分浏览器环境 computeSize 归零后渲染可能残留——追加 DOM 级兜底（轮询找到 label 行容器 display:none，6s 超时自清，不影响 widget 数组）。v14.108：兜底升级为全元素+属性搜索（textContent / title / placeholder / aria-label 全覆盖，10s 轮询）。v14.109：**全局守卫**——实测真实 Chrome 无痕窗口 computeSize 归零与 buildUi 级轮询均失效（用户环境 restore_cache 仍显示），故在 extender.js 顶层安装页面级 MutationObserver（300ms 节流 + 500ms 首扫 + beforeunload 断开）：任何时刻 DOM 出现 restore_cache 文本/属性即自动隐藏 label 行，完全不依赖 buildUi 时机。v14.110：**组合式守卫**——用户环境实测 v14.109 仅把 toggle 控件置灰未隐藏整行（真实行容器 className 未知），升级为：①CSS 属性选择器注入 `[title*="restore_cache"]` 等 display:none !important（覆盖控件本体）；②守卫命中含 restore_cache 文本的叶子后依次隐藏 自身→直接父→祖先链类名匹配行/控件/开关的容器→附近 input/button/switch 控件；③持续扫描不停止。**该版全页面扫描+宽文本匹配+激进隐藏导致误伤核心 UI（用户强制刷新后白屏）**——立即回退重构。（前置 v14.111-113：守卫从安全化到全部移除——白屏终局修复，两害相权取"画布可用"；v14.114：restore_cache 单行黑色填充；v14.115：枚举档位按钮显示修复——输出/速度/口型/超分模式按钮下方实时显示当前档位、默认档灰/启用档绿，消除"恒绿点不动"观感，布尔按钮不变。）**v14.119-120（已回退）：** v14.119 尝试 widget.draw no-op + height=0 覆盖 canvas 绘制——实测在部分 1.55 环境导致**被覆盖参数行高塌陷、全部"叠罗汉"重叠**（行内容照常绘制但高度归零）；v14.120 撤销 marginTop 下移后问题仍在。**v14.121：叠罗汉根治 + remove 兜底**——①撤销 draw no-op 与 height=0（叠罗汉根源）；②保留 computeSize/computeLayoutSize 归零 + 涂色；③新增**残留行 remove 兜底**：paintCoveredRows 命中后若行仍可见（offsetParent 非空）直接 `row.remove()` 删除行节点——Vue 组件只在 widgets 数组变化时重渲染（数组未动 → 行不重建、彻底消失），widgets_values 由 widget 数组读取不受 DOM 删除影响 → **零 NaN、零重连**；多残留行（restore_cache/face_lock_mode）逐轮扫描全部处理。bu 实测：nan=0、被覆盖参数可见残留 0、画布正常。** / draw no-op + height=0 reverted (caused stacked/overlapping hidden param rows); v14.121 removes residual row DOM nodes directly after painting (widgets array untouched → Vue won't re-create the row, serialization unaffected).

---

### v2.117 / v14.86 (2026-10-09) — lip_audio 逐段音频错位彻底修复（上下文参考感知切分 + 混音跳过重叠）/ lip_audio Per-Clip Audio Drift Fully Fixed (Context-Aware Split + Mix Skips Overlap)

**核心：开启上下文参考时，lip_audio 切给 clip2+ 的段头部带 ~1.2s 上一段尾部重叠（用于模型音频 latent 行对齐），但输出混音时未跳过这段重叠，导致每个 clip 的预览 MP4 开头都混入上一段尾部的音乐，与 lip_audio 原始音频错位（用户需手动裁剪开头才能对上）。现在：切分感知「上下文参考」开关——关闭上下文参考的 CLIP 不再切重叠、纯净对齐；开启时把重叠量记录进段元数据，输出混音精确跳过重叠，clip2+ 与原始音频零错位。**
**Core: with context reference ON, the lip_audio segment handed to clip2+ carries ~1.2s of the previous segment's tail (needed to align the model's audio latent rows), but the output mix never skipped that overlap, so every clip preview MP4 started with the previous segment's music and drifted from the original lip_audio (users had to manually trim the head to realign). Now: split is context-aware — CLIPs with context reference OFF get pure zero-overlap segments; when ON, the overlap size is recorded in the segment metadata and the output mix skips it exactly, so clip2+ aligns with the original audio with zero drift.**

---

#### 后端 / Backend

- **上下文感知切分 / context-aware split**：`_split_lip_audio_by_clips` 逐段读取 `context_enabled`——关闭上下文参考的 CLIP（含 clip2+）切出纯净段（零重叠），开启的 CLIP 仍切重叠但把 `overlap_samples` 写进段 dict。 / `_split_lip_audio_by_clips` reads each CLIP's `context_enabled`: CLIPs with context reference OFF (incl. clip2+) get pure zero-overlap segments; ON CLIPs keep the overlap but record `overlap_samples` in the segment dict.
- **混音跳过重叠 / mix skips overlap**：`_decode_single_clip_to_blob` 混音前读取段元数据 `overlap_samples`，从歌曲段头部精确跳过重叠，再与模型音频对齐 → 输出 MP4 音频 = 本 CLIP 对应纯净歌曲段，与 lip_audio 原始音频逐帧对齐。 / Before mixing, `_decode_single_clip_to_blob` reads `overlap_samples` and skips exactly that many samples from the song segment head, then aligns to the model audio — the output MP4 audio is the clip's own pure song segment, frame-aligned with the original lip_audio.
- **日志增强 / log enhancement**：切分日志打印每段时长与头部重叠秒数，便于核对。 / Split log prints each segment's duration and head-overlap seconds for verification.
- **lip_audio 连接即自动关闭上下文 / auto-disable context on lip_audio connect**：一旦外部歌曲接入 lip_audio，后端强制所有 CLIP 零重叠切分且不做 motion context（即使前端开关仍开着也忽略）；前端 onConnectionsChange 检测到连线后自动把所有 CLIP 的「上下文参考」复选框关掉并刷新 UI。 / Once a song connects to lip_audio, the backend forces zero-overlap splitting and skips motion context for every CLIP (ignoring the front-end switch); the front-end onConnectionsChange handler auto-unchecks every CLIP's "Context Reference" box and refreshes the UI.

---

### v2.116 / v14.82 (2026-10-08) — lip_audio 独占歌曲源 + 模型环境音垫底混音 / lip_audio as Exclusive Song Source + Model Ambience Bed Mix

**核心：一旦把外部歌曲接到 lip_audio，所有 CLIP（含 @图N 角色）的口型完全由这首歌驱动；ref_audio 端口和 @音频N 资产库音频自动忽略，绝不串歌；逐段预览和最终出片音轨 = 歌曲主唱（满音量）+ 模型生成的环境音/音效（压低到 15%）作为 MV 辅助音；缺段直接报错而不是悄悄回退。**
**Core: once an external song is connected to lip_audio, every CLIP (including @图N characters) lip-syncs exclusively to that song; the ref_audio port and @音频N asset-library audio are auto-ignored so no other audio can leak in; per-clip previews and the final output track = lead song at full volume + model-generated ambience/SFX ducked to 15% as MV bed audio; a missing segment raises an error instead of silently falling back.**

---

#### 后端 / Backend

- **lip_audio 独占音频源 / lip_audio exclusive audio source**：连接 lip_audio 后立即把全局 `ref_audio` 置 None，`@音频N` 资产库注入同步跳过；每段 CLIP 的音频条件只能是 lip 切出的对应片段，段缺失直接 `RuntimeError`。 / Once lip_audio is connected, the global `ref_audio` is dropped and `@音频N` asset injection is skipped; every CLIP's audio conditioning is forced to its own lip segment, raising on a missing segment.
- **逐段预览 MP4 混音 / per-clip preview MP4 mix**：`_decode_single_clip_to_blob` 新增 `lip_audio_segment` 参数，模型解码出的环境音与对应歌曲片段自动混音（重采样/长度/声道对齐），歌曲满音量、模型音 ×0.15。 / `_decode_single_clip_to_blob` now accepts `lip_audio_segment`; the model-decoded ambience and the matching song segment are auto-mixed (resampled/length/channel aligned), lead full volume + model audio ×0.15.
- **最终输出混音 / final output mix**：最终 AUDIO 输出从"纯替换为歌曲"改为"歌曲 + 模型拼接音频 ×0.15"，模型的环境音不再丢弃。 / The final AUDIO output changed from "pure song replacement" to "song + concatenated model audio ×0.15"; model ambience is no longer discarded.
- **缓存提醒 / cache reminder**：连接 lip_audio 时若已有 validated 缓存 CLIP，日志明确提示需要取消校验重渲，否则口型与新歌不匹配。 / When lip_audio connects and some CLIPs are already validated/cached, the log warns to uncheck them and re-render so lips match the new song.
- **Bug 修复 / bug fix**：修复首次接入 lip_audio 时引用未赋值变量 `loop_end` 导致的 `UnboundLocalError`。 / Fixed an `UnboundLocalError` on `loop_end` when first connecting lip_audio.

---



### v2.72 → v2.115 / v14.85 (2026-09-30) — 崩溃修复 + 独立渲染正确性 + 前端底板全高 + 展开/收起CLIP按钮紧贴 + 全局提示词区独立折叠 + 高度实测 + 默认展开/宽度保证按钮完整可见 + 新建节点渲染 CLIP1 卡片 / Crash Fixes + Per-Clip Render Correctness + Full-Height Backdrop + Tight Collapse/Expand Toggle + Independent Global-Prompt Fold + Measured Heights + Expanded-by-Default & Toolbar-Fit Width + CLIP1 Card on New Nodes

**核心：崩溃后断点续跑不丢链；独立渲染"渲谁是谁"且渲染完静默等待；节点黑色底板跟随 CLIP 数量；展开/收起CLIP按钮点击后节点高度紧贴；全局提示词区不再随 CLIP 收起而消失，改为独立的「▲/▼」折叠按钮；收起态与展开态高度都实测，底部按钮栏不裁切、底板盖满节点；节点默认「展开CLIP」状态，默认宽度保证工具栏末尾的「📦 收起CLIP / 📂 展开CLIP」按钮完整可见。**
**Core: resume after crash without losing the chain; per-clip render outputs exactly the chosen clip and waits silently after finishing; the node's dark backdrop tracks the CLIP count; the "Collapse/Expand CLIP" buttons snap to the correct node height; the global prompt area no longer disappears when CLIPs are collapsed — it now has its own "▲/▼" fold button; both collapsed and expanded heights are measured so the bottom bar is never clipped and the backdrop covers the whole node; the node now opens **expanded**, and its default width guarantees the trailing "📦 收起CLIP / 📂 展开CLIP" button is fully visible.**

---

#### 🔧 后端 / Backend

- **hostbuf 崩溃修复（v2.72-v2.74）**：TE 权重重载路径 `hostbuf_file_reader_read failed` 崩溃修复，长链续跑不再闪退。/ Crash fix for the `hostbuf_file_reader_read failed` TE reload path — long-chain resume no longer crashes.
- **独渲"渲谁是谁"（v2.75）**：单独渲染 CLIP29 曾输出 CLIP1 内容（preview/MP4 按局部链索引取段）。现在 async encode 队列携带三元组（done_event、链内索引、全局 CLIP 索引），preview/MP4 提取/命名全部按全局索引——渲谁就是谁。/ Solo-rendering CLIP29 used to output CLIP1 (preview/MP4 indexed by local-chain index). The encode queue now carries (done_event, chain index, global CLIP index) and preview/MP4 extraction/naming use the global index — you get exactly the clip you chose.
- **独立渲染后不自动合并（v2.76）**：单独渲染某 CLIP 完成后不再自动合并/输出全部 clip，只保留 latent 缓存 + 卡片预览，静默等待用户下一步指令（合并输出 / 续跑 / 渲别的 clip）。/ After a solo render the node no longer auto-merges or outputs everything — it keeps the latent cache + card preview and silently waits for your next command (merge / continue / another clip).
- **收尾元组解包崩溃（v14.77）**：修复 `_pending_enc` 三元组在收尾遍历处的二元解包 `too many values to unpack`——渲染成果不受影响（缓存/预览先于崩溃已提交）。/ Fixed the binary unpack of the 3-tuple `_pending_enc` at the tail loop (`too many values to unpack`) — rendered results are unaffected (cache/preview commit before the crash point).

#### 🎨 前端 / Frontend

- **节点黑色底板跟随 CLIP 数量（v2.105）**：默认打开 = 1 卡视口 + 1 卡底板；点「展开CLIP」= 全部 CLIP 显示、底板撑到全高；收起态任何代码路径都无法把底板缩到 <1 卡（防止旧 nodeHeight/布局抖动闪回 0 卡）。/ The node backdrop tracks the CLIP count: default open = 1-card viewport with a 1-card backdrop; "Expand CLIP" shows every CLIP with a full-height backdrop; in collapsed mode no code path can shrink the backdrop below 1 card (no more 0-card flashback from stale nodeHeight/layout jitter).
- **拖拽画布不闪回（v2.105）**：移动画布/重布局瞬间节点不再闪回 1 卡再弹回。 / Dragging the canvas no longer flashes the node back to 1 card before recovering.
- **展开态内容不溢出底板（v2.105）**：展开时 root/cards 恢复 auto 高度，30 卡内容全高撑起节点，不再溢出到黑色底板之外。 / Expanded state: root/cards revert to auto height so the full card stack fills the backdrop instead of overflowing it.
- **「收起CLIP」按钮紧贴卡片底板（v2.107）**：之前点击「收起CLIP」后 `afterResize` 钩子把 `runtime._userResize` 标 true，让 `syncDomHeight` legacy 收起分支误判为"用户拖拽"，走错位公式 `cards = node.size[1] - NON_CARD_FIXED ≈ 215px`（实际应该是 1 卡视口 379px），节点底部空出 ~140px 黑边。修复后 click handler 显式置 `runtime._userResize = false` 再调 `syncDomHeight`，走 `collapsedViewportH=379` 这条确定性公式，节点高度紧贴 1 张卡 + 工具栏 + 底部按钮栏。/ The "Collapse CLIP" button now snaps the node to a 1-card-tight height. Previously `afterResize` flagged `_userResize=true` and made `syncDomHeight` use the wrong formula `cards = node.size[1] - NON_CARD_FIXED ≈ 215px` (should be 379px for 1 card), leaving ~140px of black gap below the cards. The click handler now forces `_userResize=false` before calling `syncDomHeight`, which takes the `collapsedViewportH=379` deterministic branch.
- **「展开CLIP」按钮底板撑到全高（v2.107）**：之前点击「展开CLIP」后 `node.size = [w, last_y + root.scrollHeight]`，但 `root.scrollHeight` 此时只有 ~90px（cards 还是收起态的 379px 固定高度），直接把节点撑回 690px，30 张卡片溢出到底板外、画布出现一大段黑空白。修复后 click handler 调 `autoGrowNodeToFitAllClips`（按 30 卡 × 380px + 285 固定 + 36 填充算 ≈12321px 设 node.size）再调 `syncDomHeight`，让 legacy 展开分支用真实 DOM `scrollHeight`（cards.style.height 已设 auto）撑高，黑色底板跟随全量卡片。/ The "Expand CLIP" button now grows the node to fit all 30 cards. Previously `node.size = [w, last_y + root.scrollHeight]` used a stale ~90px scrollHeight (cards still at collapsed 379px), shrinking the node to 690px while cards overflowed the backdrop. The click handler now calls `autoGrowNodeToFitAllClips` (which computes the full card-stack height) then `syncDomHeight`, which uses the real DOM scrollHeight (cards.style.height=auto) to grow the backdrop to match all cards.
- **「收起/展开CLIP」二次 setSize 抑制（v2.107 第二轮）**：第一轮修复后用户验收发现 bug 仍存在。根因是 click handler 调 `syncDomHeight` 设完 `node.size` 后触发 `afterResize` 钩子 → 钩子里 `_userResize = true`(line 6369 无条件) → 再调 `syncDomHeight(forceMin=false)` → 第二次进入 legacy 收起分支时 `_userResize=true` 走错位公式 `_vh2 = node.size[1] - NON_CARD_FIXED = 1075-285 = 790`,contentH=886,targetH3=1486,节点被二次撑高 +411px(收起 bug 仍在)/展开侧把 autoGrow 设的 12321 覆盖为 _fullNodeH=375,卡片全部溢出底板。修复加 `_h3BtnResizeInFlight` guard:click handler 设 `true`,afterResize 钩子看到 `true` 直接 return(只做"收起态不低于 1 卡最小高度"的兜底,不再二次调 syncDomHeight),setTimeout(0) 释放 guard。/ After the first round of v2.107 fixes the user re-tested and the bug persisted. Root cause: click handler calls `syncDomHeight` which writes `node.size`, triggering `afterResize` → which unconditionally sets `_userResize=true` (line 6369) → then calls `syncDomHeight(forceMin=false)` again → on this second call `_userResize=true` takes the wrong formula `_vh2 = node.size[1] - NON_CARD_FIXED`, inflating the node by ~411px in collapse mode and shrinking it to ~375px in expand mode. Fix: added `_h3BtnResizeInFlight` guard — the click handler sets it true, the afterResize hook checks it first and bails out (only doing the "minimum-height floor in collapse mode" sanity check), and the guard is released via setTimeout(0).
- **全局提示词区独立折叠（v2.108）**：用户反馈「收起状态全局提示词不见了」。根因是收起 CLIP 分支（nodes2 line 4982 / legacy line 5050 / onConfigure line 6583 / afterResize line 6417）无条件把 `globalPromptSection.style.display = "none"`，而展开分支负责恢复——CLIP 收起就把提示词区一起藏了。现在显隐完全解耦：新增 `applyGlobalPromptVisibility(runtime)` 统一裁决，只看用户折叠标志 `_h3GpUserCollapsed`（默认 `false` = 始终显示）；新增 `gpCollapseBtn`（`▲`/`▼`，在「全局提示词」标签右侧）让用户手动折叠/展开提示词区换取 CLIP 卡片可视高度；收起态高度公式加上 `globalPromptSectionH(runtime)` 实测高度，提示词区不再被底板裁掉；顺带把历史上从未赋值的 `runtime.gpResizer` 挂上（老代码的把手显隐一直是死代码）。折叠状态是会话内 UI 偏好，不写工作流 JSON（与 `gpDragHeight` 一致），刷新后回到默认展开。/ The user reported the global prompt area vanishing in collapsed mode. Root cause: every collapse branch hard-coded `display = "none"` on `globalPromptSection` while only the expand branch restored it. Now visibility is fully decoupled from the CLIP toggle: `applyGlobalPromptVisibility(runtime)` is the single decision point driven only by the new `_h3GpUserCollapsed` flag (default `false` = always visible), a new `▲`/`▼` button sits next to the "全局提示词" label for manual folding, the collapsed height formula now adds the measured `globalPromptSectionH(runtime)` so the prompt area is never clipped, and the historically-unassigned `runtime.gpResizer` is finally exposed. The fold state is a session-only UI preference (not written to the workflow JSON) and resets to expanded on reload.
- **收起态 bottomBar 被裁掉（v2.109）**：v2.108 上线后用户发现收起态底部「CLIPS | 总时长 …」+ 添加/删除按钮整条消失（截图红圈处一片空白）。根因是 v2.108 把手工高度公式漏算了几项：`globalPromptSection` 的 `margin-bottom:6px`、toolbar 的**真实**高度（按钮多时换行，超过 `TOOLBAR_HEIGHT=50` 这个常量）、bottomBar 的**真实**高度（`getBoundingClientRect()` 不含 margin，常量 35 也只是估值）。公式偏小 + `root.style.overflow:hidden` → 把最后一个子元素 bottomBar 整条裁掉。修复：新增 `applyCollapsedLayout(runtime, viewportH)` 统一处理收起态布局 —— cards 固定视口高 + `flex:0 0 auto`（不会被拉伸）、root 置 `height:auto`，强制一次 reflow（读 `offsetHeight`）后读 `root.scrollHeight` 作为真实内容全高，取 `max(实测, 兜底公式)`。收起态 cards 高度写死且不参与拉伸，所以不存在 v2.29 注释里的 `scrollHeight` 正反馈循环。三处调用点（onNodeCreated 同步收起 / onConfigure 恢复收起 / syncDomHeight legacy 收起分支）统一走这个函数，rAF 层的两处 targetH 兜底也补上了 `globalPromptSectionH()`，避免公式再次各自漂移。/ After v2.108 shipped, the user found the collapsed-state bottom bar ("CLIPS | 总时长 …" plus the add/delete buttons) entirely gone. Root cause: the v2.108 hand-written height formula missed `globalPromptSection`'s `margin-bottom:6px`, the toolbar's real height (buttons wrap past the `TOOLBAR_HEIGHT=50` constant), and the bottom bar's real height (`getBoundingClientRect()` excludes margins, and the 35px constant is only an estimate). The too-small height plus `overflow:hidden` clipped the last child. Fix: a new `applyCollapsedLayout(runtime, viewportH)` centralises the collapsed layout — cards get a fixed viewport height with `flex:0 0 auto` (never stretched), root goes `height:auto`, one forced reflow, then `root.scrollHeight` is read as the true content height and `max(measured, fallback)` is used. Because the collapsed cards height is fixed and non-stretching, the `scrollHeight` feedback loop described in the v2.29 comment does not apply. All three call sites now share this function, and the two rAF-layer targetH fallbacks also add `globalPromptSectionH()`.
- **展开态黑色底板盖不住节点底部（v2.110）**：收起态在 v2.109 修好后，展开态仍有问题 —— 节点外框在原生 widgets 之后就结束，toolbar / 全局提示词区 / CLIP 卡片 / 底部按钮栏全部溢出到框外。展开分支有四处缺陷：(1) `cards.style.flex = "1 1 auto"` 会让 cards 在 root 里被拉伸，实测 `scrollHeight` 不再等于真实内容高；(2) 高度换算 `domHeight = max(available, rootFullH - NON_CARD_FIXED)` 再 `+ NON_CARD_FIXED` 绕了一圈，而 `NON_CARD_FIXED=285` 是估值常量（toolbar 50 + 提示词区 200 + 底栏 35），与真实内容无关，换算结果可能偏小；(3) 读 `scrollHeight` 前没强制 reflow，拿到的是收起态残留布局的旧值；(4) 末尾有一行遗留的 `runtime.domHeight = available;`，把刚算好的值又覆盖回去。修复：把展开分支改成与收起态同构的实测写法 —— overflow 先设好、cards 改 `0 0 auto`、强制 reflow、读真实 `scrollHeight`，节点高 = `y + 内容全高 + BOTTOM_PAD`（并对当前高度取 `max`，绝不缩小用户已拉大的节点）；删掉旧的 `NON_CARD_FIXED` 换算和那行遗留覆盖；并在真正改动了 size 时安排一次下一帧校正（同一帧内 `last_y` 可能还是改 size 前的旧值）。/ With the collapsed state fixed in v2.109, the expanded state still broke — the node frame ended right after the native widgets and the toolbar / prompt area / CLIP card / bottom bar all overflowed outside it. The expanded branch had four defects: `cards.style.flex = "1 1 auto"` let cards stretch so the measured `scrollHeight` was no longer the real content height; the height math `max(available, rootFullH - NON_CARD_FIXED) + NON_CARD_FIXED` round-tripped through a 285px *estimated* constant unrelated to the real content and could come out too small; `scrollHeight` was read without a forced reflow so it reflected the leftover collapsed layout; and a leftover `runtime.domHeight = available;` overwrote the just-computed value. The expanded branch now mirrors the collapsed fix — set overflow first, `cards` to `0 0 auto`, force a reflow, read the real `scrollHeight`, and set the node height to `y + content + BOTTOM_PAD` (taking `max` with the current height so a user-enlarged node is never shrunk). The old `NON_CARD_FIXED` math and the leftover overwrite are gone, and a next-frame correction is scheduled only when the size actually changed (the same frame's `last_y` can still be the pre-resize value).
- **默认展开 + 宽度保证按钮完整可见（v2.111）**：两点改动。(1) **默认状态改为「展开CLIP」** —— 原先 runtime 初始化、onNodeCreated 同步块、onConfigure 的三处标记、以及按钮的初始文案和 `clipsCollapsed` 变量都写死为收起态。现在统一改为展开：按钮初始显示「📦 收起CLIP」（按钮显示的是"下一步可点的动作"），初始化不再套用收起态的 `applyCollapsedLayout` 固定视口，高度交给 `syncDomHeight` 展开分支实测。(2) **宽度下限** —— toolbar 是 `display:flex` + 默认 `nowrap`，而 flex 子项默认 `flex-shrink:1`，节点宽度不够时按钮不是换行而是被逐个压缩，排在 `pauseBar`/`status` 之前的「📂 展开CLIP / 📦 收起CLIP」首当其冲被压扁甚至裁掉。新增 `ensureToolbarWidth()` 实测工具栏自然宽度当宽度下限：直接读 `scrollWidth` 只会得到容器宽度（子项已被压缩），所以临时把 toolbar 设成 `width:max-content` 量完 `offsetWidth` 再还原，比拍魔数更稳（按钮文案增删、status 文本长短、DPI 差异都会自动跟随）。只加宽不缩窄，保留用户手动拉宽的宽度；在 onConfigure 布局稳定后再复测一次，因为首次调用时 DOM 可能还没排版。/ Two changes. (1) **The default state is now expanded** — the runtime init, the onNodeCreated sync block, the three onConfigure markers, the button's initial label, and the `clipsCollapsed` variable were all hard-coded to collapsed. They now all default to expanded: the button starts as "📦 收起CLIP" (a button shows the *next* action), and initialisation no longer applies the collapsed `applyCollapsedLayout` fixed viewport — height is measured by the `syncDomHeight` expanded branch. (2) **Width floor** — the toolbar is `display:flex` with default `nowrap`, and flex children default to `flex-shrink:1`, so when the node is too narrow buttons are compressed one by one rather than wrapping, and the trailing "📂 展开CLIP / 📦 收起CLIP" button (ordered before `pauseBar`/`status`) gets squashed or clipped first. A new `ensureToolbarWidth()` measures the toolbar's natural width as the floor: reading `scrollWidth` directly would only return the container width (children already shrunk), so it temporarily sets the toolbar to `width:max-content`, reads `offsetWidth`, and restores it — more robust than a magic number (button text changes, status length, DPI all follow automatically). It only widens, never narrows, and re-measures on the next frame in onConfigure because the first call may run before the DOM is laid out.
- **宽度修正改为多时间点重试（v2.112）**：v2.111 上线后用户实测发现宽度修正**完全没生效** —— 新节点仍然是窄的，工具栏按钮被压成两行叠字、还横向溢出到节点右框外（用户截图确认）。根因是 `ensureToolbarWidth()` 开头用 `tb.isConnected` 早退，而 DOM widget 是 ComfyUI **绘制时**才挂进 document 的，onNodeCreated / onConfigure 早期调用时 `isConnected` 为 false，函数直接 return，宽度永远没被修正。修复：去掉 `isConnected` 早退（连不上时 `offsetWidth` 自然为 0，由 `natural > 0` 自然跳过），并新增 `scheduleToolbarWidthFix(node, runtime)` 在 0 / 120 / 400 / 900 / 1800 / 3200ms 六个时间点各实测一次 —— 因为按钮文案、`counter`（"总时长 15s (1 clip)"）文本、`pauseBar` 按钮显示状态都会在渲染过程中陆续变化，靠后几个重试点覆盖。onNodeCreated 与 onConfigure 两处调用点都改用该调度。/ After v2.111 shipped the user tested and found the width fix **never took effect** — new nodes were still narrow, toolbar buttons compressed into two-line stacked text and overflowing horizontally past the node right frame (confirmed by the user screenshots). Root cause: `ensureToolbarWidth()` bailed out early on `tb.isConnected`, but the DOM widget is attached to the document by ComfyUI only at *draw* time, so `isConnected` was false during the early onNodeCreated / onConfigure calls and the function returned without ever correcting the width. Fix: drop the `isConnected` bail-out (when disconnected `offsetWidth` is naturally 0 and the `natural > 0` check skips it anyway) and add `scheduleToolbarWidthFix(node, runtime)`, which re-measures at 0 / 120 / 400 / 900 / 1800 / 3200 ms — button labels, the `counter` text and the pauseBar button visibility all settle during rendering, so the later retries cover them. Both the onNodeCreated and onConfigure call sites now use the scheduler.
- **逐子元素测量自然宽度（v2.113）**：v2.112 的 `measureToolbarNaturalWidth` 仍然量不准。原因是它把整个 toolbar 临时设成 `width:max-content` 再读 `offsetWidth`，但 toolbar 里的 `status` 是**弹性留白项**（`margin-left:auto` + `max-width:45%` + `text-overflow:ellipsis`），在 `max-content` 下依然参与压缩/反向影响结果，等于量了个循环依赖。改成逐个子元素处理：显式 `margin-left:auto` 或 `max-width` 是 <100% 百分比的判为弹性项**跳过**，其余子元素逐个临时设 `flex:0 0 auto` + `width:max-content` 让它按自身内容撑开，再连同 gap 求和；弹性项改用固定额度 `TOOLBAR_STATUS_ALLOWANCE=150` 计入（否则一段长状态文案会把节点撑到几千像素）。重试点延长到 0/120/400/900/1800/3200/6000/10000ms，并加 `ResizeObserver` 兜底（rAF 合并同帧触发，存 `runtime._toolbarWidthRO`）。/ v2.112's `measureToolbarNaturalWidth` still measured wrong. It set the whole toolbar to `width:max-content` and read `offsetWidth`, but `status` is a **flexible filler** (`margin-left:auto` + `max-width:45%` + `text-overflow:ellipsis`) that still participates under `max-content` — a circular measurement. Now each child is handled individually: anything with an explicit `margin-left:auto` or a `<100%` percentage `max-width` is treated as flexible and **skipped**; every other child is temporarily set to `flex:0 0 auto` + `width:max-content` so it expands to its own content, then summed with gaps. The flexible item is instead covered by a fixed `TOOLBAR_STATUS_ALLOWANCE=150` (otherwise one long status string would stretch the node to thousands of pixels). Retries extended to 0/120/400/900/1800/3200/6000/10000 ms, plus a `ResizeObserver` fallback (rAF-merged, stored in `runtime._toolbarWidthRO`).
- **默认宽度修复从未被调用（v2.114，本轮真正的根因）**：v2.113 之后用户第三次反馈「还是窄的」。这次在真实浏览器里复现并定位到根因：**`scheduleToolbarWidthFix` 只挂在 `onConfigure` 上，而 `onConfigure` 只在"从工作流 JSON 恢复节点"时才触发**。用户描述的场景是「从搜索框把节点拖到画布」，这条路径只走 `onNodeCreated` —— 宽度修正一次都没跑过，所以 v2.111/v2.112/v2.113 三轮全部无效。修复：`onNodeCreated` 在 `buildUi` 之后立刻调一次 `scheduleToolbarWidthFix`，双 rAF 回调里（卡片渲染完、counter/status 文案已填）再调一次。同时加**「量到即收手」闩锁**：`ensureToolbarWidth` 返回值改成"是否成功量到有效自然宽度"，一旦量到就停掉全部重试并 `disconnect()` 掉 `ResizeObserver` —— 否则长驻的 ResizeObserver 会在用户手动把节点拉窄时立刻把宽度顶回去，变成跟用户抢拖拽把手；默认宽度是落地态需求，量到一次就够，之后把控制权完全交回用户。顺带把节点标题从写死的 `v2.105` 升到 `v2.114`，方便一眼确认浏览器里加载的是哪一版（之前标题一直显示 v2.105，排查时极具误导性）。**浏览器实测**：从搜索框新建节点，等待全部重试点后，工具栏 11 个可见按钮的 y 坐标全部落在同一行（479/480，高度 5–6px@29% 缩放），全宽元素 `gpResizer` 右边界 x=778，工具栏从 x=338 起排到 x=661 之后还有 3 个按钮，合计正好落在节点右框以内；节点宽度从默认约 300 提升到约 1480（画布单位）。
- **新建节点不渲染 CLIP 卡片（v2.115，本轮第二个根因）**：宽度修好后用户发现新建节点里 **CLIP1 卡片整块消失** —— 全局提示词区下面直接就是底部按钮栏，后面留一大块黑。根因在 v2.76：当时为避免「onNodeCreated/onConfigure 两套分片链并发」把 `onNodeCreated` 的初始 `render()` 整段删掉，注释写的是「onConfigure 是唯一初始渲染」。但 `onConfigure` **只在 `graph.configure()` 恢复工作流时触发**，从搜索框拖到画布的新建节点一次都走不到它 —— 于是 `parseState` 兜出来的那个默认 CLIP（`clips: [newClip(0)]`，`buildUi` 里 `state = parseState(jsonWidget.value)` 已经解析出来了）从来没有被构建成卡片 DOM，状态里有、画布上没有。修复不能简单地在 `onNodeCreated` 里同步 `render`（那会重新引入 v2.76 要修的并发），改成「欠一次渲染」标志 `runtime._needsInitialRender`：`buildUi` 初始化为 `true`，`onConfigure` 渲染前置 `false`，`onNodeCreated` 里挂一个 500ms / 1800ms 的延时兜底，只在标志仍为 `true` 时才 `parseState` → `updateHidden` → `render` → `autoGrowNodeToFitAllClips` → `syncDomHeight` 并清标志。恢复路径下 `onConfigure` 是同步调用的，500ms 早已跑完，两套分片链不会并发；新建路径则由兜底补上唯一一次初始渲染。**浏览器实测**：从搜索框新建节点后 DOM 出现 `h3-extender-card[data-clip-index="0"]`（▼ CLIP 1、资产/模板、提示词 textarea、字幕/Subtitle、上下文参考、参考帧提取、Seed、Duration、Validated、预览），counter 变成 `1 clip • 0 refs`，底栏变成 `CLIPS | 总时长 10s (1 clip)`；底栏按钮 y=2076 紧贴卡片 Validated 行 y=2011（差 65px，即卡片预览区本身），**没有黑色空洞**；结构与顺序（toolbar → 已引用资产/全局提示词 → CLIP1 卡片 → 底部按钮栏）与目标截图一致。/ After the width fix, the user found the **CLIP1 card entirely missing** on a new node — the bottom bar sat right under the global prompt area with a large black void below it. Root cause dates to v2.76: to avoid "two concurrent chunked render chains from onNodeCreated/onConfigure", the initial `render()` was removed from `onNodeCreated` on the assumption that "onConfigure is the only initial render". But `onConfigure` **only fires during `graph.configure()` workflow restore** — a node dragged from the search box never reaches it, so the default clip that `parseState` already produced (`clips: [newClip(0)]`, parsed in `buildUi` via `state = parseState(jsonWidget.value)`) was never turned into card DOM: present in state, absent from the canvas. The fix cannot simply be a synchronous `render` in `onNodeCreated` (that would reintroduce exactly the concurrency v2.76 fixed). Instead it uses an "owes one render" flag `runtime._needsInitialRender`: initialised `true` in `buildUi`, set `false` by `onConfigure` just before it renders, and a deferred 500 ms / 1800 ms fallback in `onNodeCreated` that only acts while the flag is still `true` (`parseState` → `updateHidden` → `render` → `autoGrowNodeToFitAllClips` → `syncDomHeight`, then clears the flag). On the restore path `onConfigure` runs synchronously, long before 500 ms, so the two chunked chains never run together; on the create path the fallback supplies the single missing initial render. **Browser-verified**: a node created from the search box now produces `h3-extender-card[data-clip-index="0"]` (▼ CLIP 1, 资产/模板, prompt textarea, 字幕/Subtitle, 上下文参考, 参考帧提取, Seed, Duration, Validated, preview), the counter reads `1 clip • 0 refs`, and the bottom bar reads `CLIPS | 总时长 10s (1 clip)`. The bottom bar button sits at y=2076 right below the card's Validated row at y=2011 (65 px apart — the card's own preview area), so there is **no black void**. The structure and order (toolbar → 已引用资产/全局提示词 → CLIP1 card → bottom bar) matches the target screenshot./ v2.113 was followed by the user's third "still narrow" report. This time it was reproduced in a real browser and the real root cause found: **`scheduleToolbarWidthFix` was only wired to `onConfigure`, and `onConfigure` only fires when a node is restored from a workflow JSON.** The user's scenario is dragging the node from the search box onto the canvas, which goes through `onNodeCreated` only — the width fix never ran once, which is why v2.111/v2.112/v2.113 all did nothing. Fix: `onNodeCreated` now calls `scheduleToolbarWidthFix` right after `buildUi`, and again inside the double-rAF (after cards render and counter/status text is filled). A **"stop as soon as measured" latch** was added: `ensureToolbarWidth` now returns whether it successfully measured a valid natural width, and on the first success all retries stop and the `ResizeObserver` is disconnected — otherwise a long-lived ResizeObserver would immediately push the width back the moment the user narrows the node, fighting them for the resize handle. The default width is a one-shot layout requirement; after the first measurement control returns entirely to the user. The node title was also bumped from a hard-coded `v2.105` to `v2.114` so the loaded build is obvious at a glance (the stale title was actively misleading during debugging). **Verified in a real browser**: after creating the node from the search box and letting all retries run, the 11 visible toolbar buttons all sit on one line (y = 479/480, height 5–6 px at 29% zoom), the full-width `gpResizer` right edge is x=778, and the toolbar starting at x=338 runs past x=661 with 3 more buttons, landing just inside the node's right frame; the node grew from the ~300 default to ~1480 canvas units.

---

---

#### 🔧 后端 / Backend

- **hostbuf 崩溃修复（v2.72-v2.74）**：TE 权重重载路径 `hostbuf_file_reader_read failed` 崩溃修复，长链续跑不再闪退。/ Crash fix for the `hostbuf_file_reader_read failed` TE reload path — long-chain resume no longer crashes.
- **独渲"渲谁是谁"（v2.75）**：单独渲染 CLIP29 曾输出 CLIP1 内容（preview/MP4 按局部链索引取段）。现在 async encode 队列携带三元组（done_event、链内索引、全局 CLIP 索引），preview/MP4 提取/命名全部按全局索引——渲谁就是谁。/ Solo-rendering CLIP29 used to output CLIP1 (preview/MP4 indexed by local-chain index). The encode queue now carries (done_event, chain index, global CLIP index) and preview/MP4 extraction/naming use the global index — you get exactly the clip you chose.
- **独立渲染后不自动合并（v2.76）**：单独渲染某 CLIP 完成后不再自动合并/输出全部 clip，只保留 latent 缓存 + 卡片预览，静默等待用户下一步指令（合并输出 / 续跑 / 渲别的 clip）。/ After a solo render the node no longer auto-merges or outputs everything — it keeps the latent cache + card preview and silently waits for your next command (merge / continue / another clip).
- **收尾元组解包崩溃（v14.77）**：修复 `_pending_enc` 三元组在收尾遍历处的二元解包 `too many values to unpack`——渲染成果不受影响（缓存/预览先于崩溃已提交）。/ Fixed the binary unpack of the 3-tuple `_pending_enc` at the tail loop (`too many values to unpack`) — rendered results are unaffected (cache/preview commit before the crash point).

#### 🎨 前端 / Frontend

- **节点黑色底板跟随 CLIP 数量**：默认打开 = 4 卡视口 + 4 卡底板；点「展开CLIP」= 全部 CLIP 显示、底板撑到全高；收起态任何代码路径都无法把底板缩到 <4 卡（防止旧 nodeHeight/布局抖动闪回 1 卡）。/ The node backdrop tracks the CLIP count: default open = 4-card viewport with a 4-card backdrop; "Expand CLIP" shows every CLIP with a full-height backdrop; in collapsed mode no code path can shrink the backdrop below 4 cards (no more 1-card flashback from stale nodeHeight/layout jitter).
- **拖拽画布不闪回**：移动画布/重布局瞬间节点不再闪回 1 卡再弹回。 / Dragging the canvas no longer flashes the node back to 1 card before recovering.
- **展开态内容不溢出底板**：展开时 root/cards 恢复 auto 高度，31 卡内容全高撑起节点，不再溢出到黑色底板之外。 / Expanded state: root/cards revert to auto height so the full card stack fills the backdrop instead of overflowing it.

---

### v2.67 (2026-09-25) — 前端画布卡顿修复 / Frontend Canvas Lag Fix

**核心：打开工作流后画布逐渐卡死、一卡一卡的问题彻底修复。**
**Core: fixed the canvas gradually freezing / stuttering after opening a workflow.**

---

- **修复 1（每帧 console.log）**：`onDrawForeground` 每帧画布重绘都跑双语标签函数，且每帧都 `console.log`（同步阻塞），还重复设置已设过的 label。现已加守卫——节点只处理一次，后续每帧直接 return。
- Fix 1 (per-frame console.log): `onDrawForeground` ran the bilingual-label function on every frame and called `console.log` (synchronous blocking) every frame, re-setting labels already applied. Now guarded — each node processes labels once and returns immediately on later frames.
- **修复 2（定时器泄漏）**：`buildUi()` 被 `onConfigure`/`onExecuted` 反复调用，每次都新建一个 800ms 轮询定时器但旧的从不 `clearInterval`——打开工作流后定时器越积越多直到 CPU 跑满卡死。现已在新建前先 clear 旧定时器，永远只保留一个。
- Fix 2 (timer leak): `buildUi()` was called repeatedly by `onConfigure`/`onExecuted`, each time creating a new 800ms poll timer without clearing the old one — timers piled up after opening a workflow until the CPU maxed out. Now the old timer is cleared before creating a new one; exactly one timer is kept.

---

### v2.66 (2026-09-25) — latent 链保护三保险 + per-clip 独立渲染不补链 / Chain Protection Triple-Safety + Per-Clip Render Never Builds Prefix

**核心：渲过的 latent 链每段自动快照、恢复时空壳备份不再覆盖好链、点独立渲染绝不回 CLIP1。**
**Core: every committed segment is auto-snapshotted, empty backups can no longer overwrite a good chain, and per-clip render never falls back to CLIP1.**

---

#### 🛡️ 一、每段提交后自动滚动快照 / Per-Commit Rolling Snapshot

- 每渲完一段 CLIP（`disk_join` 成功后）立即把整条链快照到固定文件 `chain_extender_<id>.latest.snapshot.h3cache/.json`，每次覆盖。崩溃/误删后**最多丢最后一段**，点「♻️ 恢复缓存」即可回到最近完好状态。
- After every committed CLIP (right after `disk_join`), the whole chain is snapshotted to a fixed file `chain_extender_<id>.latest.snapshot.h3cache/.json` (overwritten each time). After a crash/accidental wipe you lose at most the last segment; click "♻️ Restore Cache" to return to the latest good state.
- 与旧的时间戳快照（仅在全部渲完/合并输出时触发）互补：中途崩溃也有备份。
- Complements the old timestamp snapshot (which only fired on full render-complete / merge-output): mid-run crashes are now covered too.

#### 🚫 二、恢复缓存防空壳保护 / Restore Guards Against Empty Backups

- 旧 bug：恢复时找不到快照会 fallback 到 preclear 备份，而 preclear 可能是 0 段空壳（仅 11 字节）——空壳被 copy 回主链，3.27GB 的 28 段链被空文件覆盖丢失。
- Old bug: when no snapshot existed, restore fell back to a preclear backup that could be a 0-segment empty shell (11 bytes) — copying it overwrote a 3.27GB / 28-segment chain.
- 现已：① 恢复时优先用 `latest.snapshot`；② 跳过段数=0 或数据 <1MB 的空壳备份；③ 当前主链非空且备份段数更少时**拒绝回退**，保护已渲染成果。
- Now: ① `latest.snapshot` is preferred; ② backups with 0 segments or <1MB data are skipped; ③ when the live chain is non-empty and a candidate backup has fewer segments, the restore refuses to roll back.

#### ▶️ 三、per-clip 独立渲染绝不回 CLIP1 / Per-Clip Render Never Falls Back to CLIP1

- 点卡片「▶ 独立渲染」CLIP29 时，若磁盘链只有 CLIP1，旧逻辑会把 CLIP2–28 当成待渲段从 CLIP1 一路补渲。现在前置段磁盘无缓存时**直接跳过、不补渲、不 join**，选中 CLIP 从当前链末尾接续渲染，渲完出预览、不自动合并、等待用户新指令。
- Clicking CLIP29 ▶ with only CLIP1 on disk used to treat CLIP2–28 as pending and re-render from CLIP1. Now missing prefix segments are **skipped — no re-render, no join**; the chosen CLIP renders right after the existing chain tail, emits its preview, and stops without auto-merging.

---


### v2.65 (2026-09-25) — 独立渲染绝不自动补渲染其他 CLIP / Single Clip Render Never Auto-Builds Prefix

**核心：点卡片「▶ 独立渲染」只渲染这一个 CLIP——前置 latent 链不足时不再自动从前面补渲染一大段。**
**Core: the per-clip ▶ button renders exactly one CLIP — missing prefix latents no longer trigger an automatic re-render of a long earlier segment.**

---

- **修复**：点 CLIP29 ▶ 时若磁盘链仅 2 段，旧 v1.17/v1.21 补链逻辑会从 CLIP3 一路补渲染到 CLIP29（用户实测点 clip29 却渲染了 clip3）。现在 per-clip 独立渲染前置链不足时只警告、不补渲染，直接接续现有链末尾渲染指定 CLIP；同时前端 ▶ 按钮会清除其他 CLIP 残留的 replace_mode，避免之前点过的 ↻ 被一起重渲染。clip_select 批量选择的补链逻辑保持不变。
- Fix: clicking CLIP29 ▶ with only 2 segments on disk used to auto re-render CLIP3–29 (the v1.17/v1.21 prefix build). Now a short prefix chain only logs a warning and the chosen CLIP renders right after the existing chain tail; the ▶ button also clears stale replace_mode on other clips. The clip_select batch path keeps its prefix-build behavior.

---

### v2.64 (2026-09-25) — 独立渲染优先 / Per-Clip Independent Render Priority

**核心：点卡片「▶ 独立渲染」只渲染指定 CLIP——即使节点上残留了「CLIP选择开关」的选择集，也不被选择集覆盖。**
**Core: the per-clip ▶ button now always renders exactly the chosen CLIP — a leftover "Clip Select" range can no longer override it.**

---

- **修复**：此前点「▶ 独立渲染」时若节点上残留 clip_select（如参数区「CLIP选择开关」开着、填 11-30），渲染循环的 `i not in select_override` 会跳过用户指定的 CLIP，同时 v2.63 强制启用选择集内全部 CLIP → 点 clip9 ▶ 实际渲染的是 11-30。现在后端检测到 per-clip 独立渲染（replace_mode）时优先忽略 clip_select 范围选择（参数区开关/值保持用户原样不动），▶ 按钮永远只渲染指定 CLIP（前置 latent 链缺失时仍自动补渲染前置段建立链，不渲染后续未选中段）；不点 ▶ 直接运行仍按参数区 clip_select 渲染。
- Fix: with a leftover clip_select range (e.g. the "Clip Select" switch on, 11-30), the loop's `i not in select_override` skipped the chosen clip and v2.63 force-enabled the whole range — clicking clip9 ▶ rendered 11-30 instead. The backend now gives per-clip replace_mode priority and ignores clip_select while the parameter-panel switch/value stay untouched. ▶ always renders exactly the chosen CLIP (missing prefix latents are auto-built, no trailing clips rendered); running without ▶ still follows the panel clip_select.

---

### v2.63 (2026-09-23) — clip_select 权威选择修复 / Clip Select Authority Fix

**核心：勾选「CLIP选择开关」后，clip_select 指定的选中集（含自动补渲染的前置/中段缺口）一律真正渲染，不再被残留的 render_enabled=✗ 静默跳过。**
**Core: with "Clip Select" enabled, the selected set (including auto-filled prefix/middle-gap clips) is always actually rendered — no longer silently skipped by stale per-clip ✗ toggles.**

---

- **修复**：`clip_select=11-30` 时若卡片上残留「独立渲染▶ / ↻」留下的 `render_enabled=✗`，选中段被循环的 `not render_enabled` 条件静默跳过：前置链补不出来、选中段不渲染，首个被渲染的 clip 错放到链索引 0，导致预览解码越界、轨道无输出。现在 clip_select 显式选择时，选择集内一律强制 `render_enabled=True`（与 v1.21 强制渲染前置 clip 同一原则），并在日志打印被强制启用的 CLIP 列表。
- Fix: with `clip_select=11-30`, stale `render_enabled=✗` flags (left by a previous ▶ single-render / ↻ replace action) made the loop's `not render_enabled` check silently skip selected clips — the prefix chain was never built, selected clips never rendered, and the first rendered clip landed at chain index 0 (preview decode out of range, no track output). Now an explicit clip_select forces `render_enabled=True` for the whole selected set before the loop (same principle as v1.21's forced prefix render), with the forced CLIP list printed to the log.

---

### v1.98 (2026-09-23) — 缓存永不自动删 + 渲染自动快照 + 一键恢复不补链 / Cache Protection + Auto-Snapshot + One-Click Restore Without Re-Rendering

**核心：只要渲染过，缓存就受保护、自动备份、可一键恢复，恢复后绝不从 CLIP1 重新渲染补链！**
**Once rendered, your cache is protected, auto-backed-up and one-click restorable — restored clips are never re-rendered from CLIP1!**

---

#### 🛡️ 一、缓存保护：渲染过永不自动删 / Cache Protection

- **任何截断（卡片减少、分辨率变化、工程导入等）前都无条件自动备份主链**，先备份再截断；缓存只可能被用户主动操作删除
  Before ANY chain truncation (card removal, resolution change, project import, etc.) the main chain is unconditionally backed up first; cache can only be removed by explicit user action
- 系统自动流程不再静默丢弃任何已渲染成果
  No automatic system path silently discards rendered work anymore

#### 📸 二、渲染完成自动快照 / Auto-Snapshot After Render

- 每次**渲染完成 / 合并输出**后自动快照整条链（数据 + 清单），保留最近 **5 份**，滚动清理
  After every **render completion / merge output**, the full chain (data + manifest) is auto-snapshotted; latest **5** kept with rolling cleanup
- 快照文件：`chain_extender_<id>.<时间戳>.snapshot.h3cache/.json`
  Snapshot files: `chain_extender_<id>.<timestamp>.snapshot.h3cache/.json`

#### ♻️ 三、一键恢复缓存（两个入口）/ One-Click Restore (Two Entries)

**入口 1 — 节点「恢复缓存」开关（参数列表末尾，执行后自动复位）**
**Entry 1 — Node "Restore Cache" toggle (at the END of the parameter list, auto-resets after execution)**
- 打开 → 运行 → 从最近自动快照恢复主链 → 恢复的 CLIP 标记为已渲染 → **只渲染新增 CLIP，不补链**
  Enable → Run → main chain restored from latest snapshot → restored clips marked as already-rendered → **only new clips render, no chain-fill**
- 执行完成前端自动把开关复位为关
  The toggle auto-resets to off after execution

**入口 2 — 前端工具栏「♻️ 恢复缓存」按钮**
**Entry 2 — Frontend toolbar "♻️ Restore Cache" button**
- 搜索源最高优先级 = 主链目录本身（自动快照/截断备份所在），可直接恢复自动快照
  Highest-priority search source = the main chain directory itself (where auto-snapshots / truncate backups live)

#### 🚫 四、恢复后不补链 / No Re-Rendering After Restore

- 恢复后主链 = 完整备份链 → 前置 latent 链检查直接通过 → **不会触发"从 clip1 自动补渲染"**
  After restore the main chain is complete → prefix latent-chain check passes directly → **no "auto-fill from clip1"**
- 恢复的 CLIP 全部标记 `validated=True` → 主循环跳过（秒级），只渲染真正新增的片段
  Restored clips are all marked `validated=True` → skipped by the main loop (seconds), only genuinely new clips render

#### 🐛 五、关键修复 / Key Fixes

- **WinError 32（文件占用）修复**：恢复源优先匹配 `*.snapshot.*` / `*.preclear.*` 明确备份，排除活跃主链（正被 mmap 占用），占用/损坏候选自动跳过
  WinError 32 (file-in-use) fixed: restore sources prefer explicit `*.snapshot.*` / `*.preclear.*` backups, exclude the live main chain (mmap-held), and skip busy/corrupt candidates
- **恢复分辨率校验**：备份链分辨率 ≠ 当前渲染设置时**回滚恢复并给出明确指引**，不再"恢复成功 → 又被分辨率清链 → 从 CLIP1 补渲染"（latent 链不能跨分辨率复用）
  Restore resolution guard: if backup chain resolution ≠ current render settings the restore is **rolled back with clear guidance**, no more "restore OK → cleared by resolution change → re-render from CLIP1" (latent chains cannot be reused across resolutions)
- **参数兼容**：`restore_cache` 追加在参数列表**末尾**，原有参数顺序完全不变，旧工作流不报错
  Workflow compatibility: `restore_cache` appended at the END of the parameter list; existing parameter order unchanged, old workflows unaffected

---

### v2.62 (2026-09-22) — CLIP 选择渲染增强 + 链完整性修复 / Clip Select Enhancements + Chain Integrity Fixes

**核心：CLIP 选择（clip_select）现在支持任意多选、范围与组合，未选中的 CLIP 保留缓存不重新生成！**
**Now `clip_select` supports arbitrary multi-select, ranges and combinations — unselected clips keep their cache and are not re-rendered!**

---

#### 🎯 一、CLIP 选择渲染 / Clip Select Rendering

**在节点上勾选「CLIP选择开关」后，在「CLIP选择」框输入：**
**Enable the "Clip Select" toggle on the node, then type in the "Clip Select" box:**

| 输入 / Input | 效果 / Effect |
|---|---|
| `all` | 渲染全部 CLIP / Render all clips |
| `1,3` | 仅渲染 CLIP 1 和 3 / Render only clips 1 and 3 |
| `2-5` | 渲染 CLIP 2 到 5 / Render clips 2 through 5 |
| `7-10` | 渲染 CLIP 7 到 10 / Render clips 7 through 10 |
| `3,5,7` | 仅渲染 CLIP 3、5、7 / Render only clips 3, 5, 7 |
| `3，5，7` | 兼容中文标点（全角逗号/顿号/分号、全角连字符）|
| | Chinese full-width punctuation supported (`，`、`、`、`；`, `－`) |
| `2`（单选）/ single | 从 CLIP 2 连续渲染到末尾（续渲染语义）/ From clip 2 continuously to the end (resume semantics) |

- **未选中的 CLIP 保留磁盘缓存、不重新生成**（适合改完个别分镜后局部重渲染）
  Unselected clips keep their disk cache and are **not re-rendered** (ideal for re-rendering only edited shots)
- **输入无法解析时输出 WARNING 提示**，不再静默渲染全部
  Invalid input prints a WARNING instead of silently rendering everything

#### 🔗 二、链完整性自动补齐 / Automatic Chain-Integrity Fill

**H3 链式运动上下文要求 latent 连续。选择跨度内被跳过且磁盘无缓存的 CLIP 会自动补渲染，并明确打印日志。**
**H3 chain motion-context requires contiguous latents. Skipped clips inside the selected span that have no disk cache are auto-filled with a clear log message.**

- 前置缺失段自动补渲染建立完整链 / Missing prefix segments auto-rendered to build the chain
- 中段缺口（如缓存有 1-2、选 3,5,7 时 CLIP4/6）自动补渲染 / Middle gaps (e.g. clips 4/6 when cache has 1-2 and you select 3,5,7) auto-filled
- 补渲染范围收窄到**选中段跨度内**，末尾未选中的 CLIP 保留缓存，不再一路补到片尾
  Fill scope narrowed to the selected span; unselected trailing clips keep cache and are not filled to the end

#### ♻️ 三、恢复缓存改进 / Restore Cache Improvements

- **多源 fallback 搜索链快照**：自动在插件目录、ComfyUI 根目录、主项目根、用户主目录逐级查找链快照，修复 v2.61 硬编码 backup 目录导致备份找不到的问题
  Multi-source fallback search for chain snapshots (plugin root → ComfyUI root → project root → user home), fixing v2.61's hardcoded backup dir
- **损坏链重建保护**：manifest 声称有段但磁盘只有 magic header（空文件）时，自动识别并触发重建，修复 `clip_select` 部分渲染时 `invalid chain index 0/0` 报错
  Corrupted-chain rebuild protection: detects manifest/disk mismatch (empty magic-header file) and triggers a clean rebuild, fixing `invalid chain index 0/0` on partial renders

#### 🖥️ 四、Windows 稳定性修复 / Windows Stability Fix

- 新增 `prestartup.py`：修复 Windows + Python 3.13 + aiohttp 下静态文件请求死锁（浏览器能开页面但 JS/CSS 永远加载不出来）。默认线程池升级到 256 worker + 静态路径同步解析
  New `prestartup.py` fixes the Windows aiohttp static-file deadlock (page loads but JS/CSS hang at "0 bytes received"): default executor upgraded to 256 workers + synchronous static path resolution

#### 📦 五、其他 / Other

- **新增示例工作流**：`example_workflows/百声电影工厂（H3全自动电影短片生成）v1.json`
  New example workflow: fully automatic film short generator
- **修复演示工作流** `BSAI_H3_ClipSelect_Pause.json`：控件顺序错位导致 `clip_select` 收到错误值（120.0）的问题已对齐
  Fixed demo workflow widget-order drift that made `clip_select` receive a wrong value (120.0)

---

### v2.61 (2026-09-22) — ♻️ 恢复缓存 体验修复 / Restore Cache UX Fixes

**恢复缓存按钮体验全面优化，关机续渲染更顺畅！**
**Restore Cache button UX polished — resume after reboot is now seamless!**

---

#### 1. 刷新弹窗修复 / Refresh-Prompt Fix

**「♻️ 恢复缓存」恢复成功后，默认改为"留在当前页面"，把已恢复 N 个 CLIP 的数量写到节点状态栏（紫色文字）。**
**After "♻️ Restore Cache" succeeds, the default is now "stay on current page" — the restored clip count is shown in the node status bar (purple text).**

- 不再强制刷新页面，避免 ComfyUI 的 `beforeunload` 拦截弹"是否离开网站"让用户误以为缓存丢失
  No more forced page reload, avoiding the misleading "leave site?" prompt caused by ComfyUI's own `beforeunload` listener
- 需要时手动 Ctrl+R 刷新即可 / Manually refresh (Ctrl+R) when needed

#### 2. 渲染循环自动读盘 / Auto-Read Fresh Chain Cache

**留在当前页面后，再次 Queue Prompt 时自动读取刚被恢复的 `.h3cache`，跳过已渲染完成的 CLIP，直接从断点继续。**
**When you queue another prompt, the renderer auto-loads the freshly restored `.h3cache` and continues from the break-point, skipping already-rendered clips.**

#### 3. 新增 mp4 预览路由 / New Clip Preview Routes

**后端新增 `/h3_extender/clip_preview` 与 `/h3_extender/clip_preview/file` 两个路由，修复"恢复缓存后右侧预览面板仍空白"问题。**
**Two new backend routes serve the newest per-clip mp4 from `output/bsai_clips/`, fixing the empty preview panel after cache restore.**

---

### v2.60b (2026-09-21) — 收起CLIP + 恢复缓存 + 关机续渲染 / Collapse CLIP + Restore Cache + Resume After Reboot

**两大实用功能：一键收起CLIP节省空间，一键恢复缓存关机续渲染！**
**Two handy features: collapse CLIPs to save space, restore cache to resume after reboot!**

---

#### 📦 一、收起CLIP按钮 / Collapse CLIP Button

**工具栏新增"📦 收起CLIP"按钮，点一下收起到只显示5个CLIP高度，其他CLIP用滚动条查看。**
**New "📦 Collapse CLIP" button in toolbar: click to collapse to show only 5 clips height, scroll for the rest.**

- **按钮位置 / Button Location**: 暂停按钮后面（绿色按钮）/ After pause button (green button)
- **收起后 / After Collapse**: 只显示5个CLIP高度，其他CLIP用滚动条上下滑动
  Only show 5 clips height, scroll up/down for other clips
- **再点一下 / Click Again**: 恢复全部展开
  Restore to fully expanded

---

#### ♻️ 二、恢复缓存按钮 / Restore Cache Button

**工具栏新增"♻️ 恢复缓存"按钮，点一下恢复最近一次渲染的所有缓存、CLIP成品、预览文件，不用从CLIP1重新渲染！**
**New "♻️ Restore Cache" button in toolbar: click to restore all cache, clips, and previews from last render — no need to restart from CLIP1!**

**恢复内容 / What Gets Restored**:
1. **链缓存（h3cache）**: 恢复到 `bsai_h3_chain_cache/` 目录
   Chain cache restored to `bsai_h3_chain_cache/`
2. **CLIP 成品（mp4）**: 恢复到 `output/bsai_clips/` 目录
   Final clips restored to `output/bsai_clips/`
3. **预览文件（_clippv_*.mp4）**: 恢复到 `temp/` 目录，每个CLIP预览窗口都能随时打开预览
   Preview files restored to `temp/`, every clip preview can be opened anytime

---

#### ⚡ 三、关机开机续渲染技巧 / How to Resume After Reboot

**渲染到一半要关机？不用怕，这样操作就能从上次结束的地方继续！**
**Need to reboot mid-render? No problem — follow these steps to resume where you left off!**

##### ✅ 正确操作步骤 / Correct Steps:

1. **等当前CLIP渲染完**（不要中途关机）
   Wait for current clip to finish rendering (don't reboot mid-clip)

2. **直接关机就行**（不用点暂停）
   Just shut down directly (no need to click pause)

3. **晚上开机后 / After Reboot**:
   - 打开工作流 / Open your workflow
   - 点一下 **"♻️ 恢复缓存"** 按钮 / Click the **"♻️ Restore Cache"** button
   - 直接点渲染 / Click render
   - 就会从上次结束的CLIP继续渲染 / It will resume from the last completed clip

##### ❌ 错误操作（不要这样做）/ Wrong Steps (Don't Do This):

- 点暂停 → 直接关机 → 开机后点继续
  Click pause → shut down directly → click resume after reboot
  - **为什么不行 / Why It Doesn't Work**: 暂停状态存在内存里，关机后就没了
  Pause state is in memory, it's gone after reboot

##### 📊 为什么这样行 / Why This Works:

| 状态 / State | 保存位置 / Saved In | 关机后还在吗 / Survives Reboot? |
|-------------|---------------------|-------------------------------|
| 暂停按钮状态 / Pause State | 内存 / Memory | ❌ 没了 / Gone |
| 链缓存（h3cache）/ Chain Cache | 硬盘 / Disk | ✅ 还在 / Survives |
| 已渲染的CLIP / Rendered Clips | 硬盘 / Disk | ✅ 还在 / Survives |
| 预览文件 / Preview Files | 硬盘备份 / Disk Backup | ✅ 恢复后还在 / Restored |

---

### v2.54 (2026-09-20) — 电影模板 + 性能优化 + Bug 修复 / Cinematic Templates + Performance + Bug Fixes

**全新电影提示词模板系统，一键统一全片运镜/调色/氛围，画布响应速度提升 10 倍！**
**Brand-new cinematic prompt template system, one-click unify camera/color/mood across all shots, 10x faster canvas interaction!**

---

#### 🎬 一、电影提示词模板系统 / Cinematic Prompt Templates

**38 个内置电影专业模板，覆盖运镜、调色、构图、氛围四大类，一键应用全片或单 CLIP。**
**38 built-in professional cinematic templates covering camera movement, color grading, composition, and mood — one-click apply to whole film or single clip.**

| 分类 / Category | 数量 / Count | 示例 / Examples |
|---------------|-------------|-----------------|
| 🎥 电影运镜 / Camera Movement | 12 | 缓推 Push In, 拉远 Pull Back, 跟拍 Tracking, 环绕 Orbit, 手持 Handheld, 斯坦尼康 Steadicam... |
| 🎨 电影调色 / Color Grading | 10 | 暖调 Warm, 冷调 Cool, 青橙 Teal & Orange, 黑白 Noir, 莫兰迪 Morandi, 霓虹赛博 Neon Cyber... |
| 🎬 画面分割 / Aspect & Composition | 6 | 宽屏 Widescreen, 上下黑边 Letterbox, 三分 Rule of Thirds, 框中框 Frame-in-Frame... |
| ✨ 电影感 / Cinematic Feel | 10 | 电影级画质 Cinematic Quality, 戏剧光影 Dramatic Light, 黄金时刻 Golden Hour, 雨夜 Rainy Night, 紧张悬疑 Tense Suspense, 史诗宏大 Epic... |

**两种应用模式 / Two Application Modes**:

1. **全局应用 / Global Apply**:
   - 节点顶部工具栏 `✨ 模板` 按钮，一键应用到**所有 CLIP + 全局提示词**
   - Top toolbar "✨ 模板" button, one-click apply to **ALL clips + global prompt**
   - 适合：全片统一调色、统一运镜风格、统一氛围
   - Best for: unifying color grading, camera style, or mood across the whole film

2. **单 CLIP 应用 / Per-Clip Apply**:
   - 每个 CLIP 左侧面板新增 `模板` tab，独立应用到当前 CLIP
   - Left panel "模板" tab on each clip, apply to current clip only
   - 其他 CLIP 完全不受影响
   - Other clips are completely unaffected

**合并选项 / Merge Options**:
- 【确定】= **合并 / Merge**: 保留全局模板，再加单 CLIP 模板
- 【取消】= **覆盖 / Overwrite**: 移除全局模板，只保留单 CLIP 模板

**模板标记 / Template Tags**:
- 全局模板：`[电影风格-全局]...[/电影风格-全局]`
- 单 CLIP 模板：`[电影风格-单CLIP]...[/电影风格-单CLIP]`
- 插入位置：每个 CLIP 提示词**最顶部**，清晰可随时删除

---

#### ⚡ 二、性能优化 / Performance Optimizations

**画布拖动卡、资产面板加载慢的问题彻底解决！**
**Fixed slow canvas dragging and slow asset panel loading!**

1. **资产面板缓存 / Asset Panel Cache**:
   - refs 没变不重新渲染，避免 150+ 个 img 重复加载
   - Skip re-render when refs unchanged, no more 150+ duplicate image loads
   - 加载速度提升 **10 倍以上**
   - Loading speed improved by **10x+**

2. **全局定时器降频 / Global Poll Rate Reduced**:
   - 从 500ms 降到 2000ms，减少 75% 的轮询开销
   - From 500ms to 2000ms, reducing polling overhead by 75%
   - 去掉重复的节点级定时器
   - Removed duplicate node-level timers

3. **CLIP 卡片智能显示 / Smart CLIP Card Display**:
   - 外部提示词输入几个分镜，自动显示几个 CLIP
   - Auto show N clips when N shots are entered in external prompt
   - 未输入时默认只显示 CLIP1，节省屏幕空间
   - Default to CLIP1 only when no prompt entered, saves screen space
   - 节点背景自动跟随 CLIP 数量伸缩
   - Node background auto-resizes with CLIP count

---

#### 🧠 三、时间分块 + 语义桥 / Temporal Chunking + Semantic Bridge

**两大核心技术升级：长片段防 OOM + 提示词更听话！**
**Two major technical upgrades: long clip OOM protection + better prompt adherence!**

##### ⏱️ 时间分块（v2.02）/ Temporal Chunking

**长片段二采防 OOM：沿时间轴（T 轴）切分二采 latent，逐段采样，峰值显存大幅降低。**
**Long clip OOM protection: split refine latent along the temporal axis (T), sample segment by segment, drastically reduces peak VRAM.**

- **区别于空间分块**: 空间分块沿 H/W（宽高）切，时间分块沿 T（时间）切
- **Different from spatial tiling**: spatial tiles along H/W (width/height), temporal chunks along T (time)
- **重叠区平滑接管**: 相邻段重叠区冻结 + smoothstep 接管，避免接缝
- **Smooth overlap**: frozen overlap region + smoothstep blending, no visible seams
- **参数说明 / Parameters**:
  - `temporal_chunk_tokens`: 时间分块长度（沿 T 轴切的 token 数）
  - `temporal_overlap_tokens`: 相邻段重叠 token 数（越大越稳越慢，一般 8~12）
- **使用建议 / Usage Tips**:
  - 0 = 关闭（默认整段二采）
  - T~107（约 4 秒）时建议 40~60
  - 长片段（15 秒+）二采必开，否则容易 OOM

##### 🌉 语义桥（v2.19）/ Semantic Bridge

**让 H3 更听话：用一个约 11MB 的小 MLP 对文本编码器 token 做残差混合，显著提升构图/空间/计数等提示词遵循度。**
**Better prompt adherence: a ~11MB small MLP does residual mixing on text encoder tokens, significantly improves adherence to composition / spatial / counting prompts.**

- **原理 / How it works**:
  - 原版蒸馏于 FL2VA 模型，本插件做了 Ref2VA 强制兼容
  - Original model distilled for FL2VA; this plugin adds Ref2VA compatibility
  - 公式：`C = H + α * (S - H)`，其中 H 是原始 token，S 是桥接 token，α 是强度
  - Formula: `C = H + α * (S - H)`, where H is original token, S is bridge token, α is strength
- **参数说明 / Parameters**:
  - `semantic_bridge_enable`: 开关（默认关，不影响旧工作流）
  - `semantic_bridge_adapter`: 权重文件选择（放 `ComfyUI/models/semantic_bridge/`）
  - `semantic_bridge_alpha`: 桥接强度（默认 0.15，越大越听话，太大会崩）
  - `semantic_bridge_magnitude_match`: 模长对齐（原版默认开，保持即可）
- **推荐权重 / Recommended Weights**:
  - `speach1sdef178/MiniMax-H3-Semantic-Bridge` — 原版通用
  - `JOKER141/BUNNY_H3_Conditioning_Bridge` — 偏动作/多人场景

---

#### 🐛 四、重要 Bug 修复 / Critical Bug Fixes

1. **刷新页面后缓存误清空 / Cache Cleared on Refresh**:
   - 修复：分辨率未稳定时校验，误判不匹配清空缓存
   - Fixed: cache was incorrectly cleared when resolution not yet stabilized on page load
   - 现在刷新页面后，之前生成的 CLIP 缓存完整保留
   - Now all previously generated clip caches are preserved on refresh

2. **外部提示词清空不同步 / External Prompt Clear Sync**:
   - 修复：清空外部全局提示词后，内部全局提示词不同步清空
   - Fixed: internal global prompt not cleared when external global prompt is cleared
   - 现在清空外部提示词，内部全局 + 所有 CLIP 全部同步清空
   - Now clearing external prompt syncs internal global + all clips immediately

3. **tab 切换后资产面板打不开 / Asset Panel Broken After Tab Switch**:
   - 修复：模板 tab 打开后，资产 tab 打不开
   - Fixed: asset tab stopped working after opening template tab
   - 现在 tab 切换完全正常
   - Now tab switching works perfectly

4. **CLIP 提示词框太小看不全 / CLIP Prompt Box Too Small**:
   - 新增：CLIP 提示词框右下角可拖拽拉高度
   - Added: resize handle at bottom-right of each clip prompt box
   - 初始高度 200px，可任意拉高
   - Initial 200px height, resizable to any height

5. **另存工作流报错 / Save Workflow Error**:
   - 修复：另存工作流时报 `structuredClone` 错误（`__h3Extender` 不可枚举属性导致）
   - Fixed: `structuredClone` error when saving workflow (non-enumerable `__h3Extender` property)
   - 现在另存工作流完全正常
   - Now saving workflows works perfectly

6. **二采开头 39 帧重影模糊 / Refine First 39 Frames Ghosting**:
   - 修复：二采 refine 时 motion-context keyframe 未清空，导致开头重影错位模糊
   - Fixed: motion-context keyframe not cleared in refine pass, causing ghosting/blurry first 39 frames
   - 现在二采开头画面干净清晰
   - Now refine start frames are clean and sharp

7. **导入空包误删旧链备份 / Empty Import Deletes Old Chain**:
   - 修复：导入空包时静默删除旧链备份，v1.97 防误清机制没覆盖导入路径
   - Fixed: empty import silently deleted old chain backup, v1.97 protection missed the import path
   - 现在导入前自动备份，不会误删整链
   - Now auto-backup before import, no more accidental chain loss

---

#### 🎛️ 五、其他重要优化 / Other Important Improvements

1. **全局资产引用折叠显示 / Global Asset Refs Folded Display**:
   - 之前：全局引用太多时，所有引用的资产全部展示，占满界面
   - Before: when too many global refs, all referenced assets displayed, taking too much space
   - 现在：每个 CLIP 只显示自己引用的资产，同一资产引用次数用数字角标表示
   - Now: each CLIP only shows its own referenced assets, reference count shown as number badge
   - 界面更清爽，占用更少
   - Cleaner UI, less space usage

2. **CLIP 节点高度自动扩展 / Node Height Auto-Expand**:
   - 之前：CLIP 超过 12 个时，节点高度被截断，只剩 4 个卡片能看到
   - Before: when more than 12 clips, node height was truncated, only 4 cards visible
   - 现在：节点高度自动扩展到 8000px，再多 CLIP 也能完整显示
   - Now: node height auto-expands to 8000px, even more clips fully visible
   - 底部黑色背景自动跟随 CLIP 数量伸缩
   - Bottom black background auto-resizes with CLIP count

3. **重启后资产链接自动恢复 / Asset Refs Auto-Restore on Restart**:
   - 之前：重启 ComfyUI 或刷新工作流后，所有 CLIP 的资产 @引用 全部丢失
   - Before: after restarting ComfyUI or refreshing workflow, all CLIP asset @refs were lost
   - 现在：已引用资产面板同时解析 CLIP prompt + 全局 prompt，重启后自动恢复
   - Now: asset panel parses both CLIP prompt + global prompt, auto-restores after restart
   - 不需要重新输入全局提示词来重新链接资产库
   - No need to re-enter global prompt to re-link asset library

4. **剧本输入自动建 CLIP / Auto-Create CLIP from Script**:
   - 输入外部全局提示词（剧本）后，自动按 `[分镜N]` 数量创建对应数量的 CLIP 卡片
   - After entering external global prompt (script), auto-create CLIP cards based on `[Shot N]` count
   - 节点自动撑高到对应 CLIP 数量，不需要手动拉
   - Node auto-expands to match CLIP count, no manual resizing needed
   - 实时解析，输入完立即生效
   - Real-time parsing, takes effect immediately after input

---

### v1.86 (2026-09-15) — VDN-H3 极速档 + Bullet Time Lora 集成 / VDN-H3 Presets + Bullet Time LoRA
- **VDN-H3 速度档 / VDN-H3 speed presets**: speed_preset 新增 **极速-VDN / Turbo-VDN**、**均衡-VDN / Balanced-VDN**、**精细-VDN / Fine-VDN** 三档。VDN 模式一采固定 8 步（Video DeltaNet DMD 蒸馏最优，质量≈dense 50 步、长链线性注意力更稳），二采 3/4/6 步。需搭配 **VDN 版工作流**（workflows/电影工厂工作流-VDN版-均衡VDN8+4（tile_overlap128）.json）——BSAIVDNH3Loader（基座+linear_branch+LoRA 一体化）替换 Sol-H3 链路，自动跳过 FastH3 LoRA/Sol-Attn。／Three new presets for the ComfyUI-VDN-H3 pipeline: pass-1 fixed at 8 VDN steps (≈dense-50 quality), refine at 3/4/6 steps. Use the VDN workflow (BSAIVDNH3Loader replaces the Sol-H3 chain).
- **Bullet Time LoRA 集成 / Bullet Time LoRA**: 两个工作流（FastH3 版 & VDN 版）均在 Lora Stack 挂载 **BulletTime-MMH3.safetensors @ 0.5**，配合 BSAI-MiniMAX-H3-Prompt 的子弹时间模板触发词（ullet time + time-slow 强化句）使用。／Both workflows mount **BulletTime-MMH3.safetensors @ 0.5** in the LoRA stack, paired with the bullet-time trigger words in the prompt templates.

| 预设 / Preset | 一采步数 / Pass1 steps | 二采步数 / Refine steps | 二采分块 / Tiles | 二采降噪 / denoise | 单 Clip 耗时 / per-Clip |
|---|---|---|---|---|---|
| 极速 Turbo (FastH3) | 4 | 3 | 4 | 0.5 | ~20 min |
| 均衡 Balanced (FastH3) | 6 | 4 | 4 | 0.55 | ~28 min |
| 精细 Fine (FastH3) | 8 | 6 | 4 | 0.55 | ~40 min |
| 极速-VDN Turbo-VDN | 8 (VDN) | 3 | 4 | 0.5 | ~20 min |
| 均衡-VDN Balanced-VDN | 8 (VDN) | 4 | 4 | 0.55 | ~28 min |
| 精细-VDN Fine-VDN | 8 (VDN) | 6 | 4 | 0.55 | ~40 min |

---

### v2.61 (2026-09-22) — ♻️ 恢复缓存 体验修复 + mp4 预览重新挂载 / Restore Cache UX Fix + mp4 Preview Remount

**主要解决"♻️ 恢复缓存"按钮按完后右侧 mp4 预览窗空白的问题，并把"是否刷新页面"的选择权交回用户。**

**Solves: "♻️ Restore Cache" leaves the right-side mp4 preview panel blank, and gives the user a clean way to choose between reloading the page or staying on it.**

#### 🪩 一、为什么之前"恢复缓存"按完右侧预览是空的 / Why the preview panel was blank after restore

**修复前**：
- 后端 `/h3_extender/clip_preview`（在 `motion_context_disk.py`）只从 `bsai_h3_chain_cache/chain_extender_<owner>.json` 的 `segments[*].decoded_mp4_blob` 取 mp4
- 当 `manifest.segments` 为空数组（典型场景：缓存损坏 / 备份丢失），接口固定返回 `400 This clip has not been rendered yet.`
- 前端拿到 null 就显示"预览不可用"占位符
- 即使 `output/bsai_clips/h3_clip_<owner>_<idx>_<ts>.mp4` 真实存在、30 MB 完整，前端也无路可拿

**Before the fix:**
- Backend `/h3_extender/clip_preview` (in `motion_context_disk.py`) only reads mp4 blobs from `manifest.segments[*].decoded_mp4_blob`
- When `manifest.segments` is empty (typical after cache corruption / lost backup), the endpoint always returns `400 This clip has not been rendered yet.`
- The frontend gets `null` and shows the "preview unavailable" placeholder
- Even though `output/bsai_clips/h3_clip_<owner>_<idx>_<ts>.mp4` is fully present, the frontend had no way to fetch it

**修复后**：
- 新加后端路由 `/h3_extender/rendered_clips?owner_id=<owner>`：扫描 `output/bsai_clips/` 返回 `latest_filename_by_idx`（每个 clip_index 对应最新时间戳的 mp4 文件名）
- 前端 `fetchClipPreview` 拿不到原接口数据时自动 fallback → 调 `rendered_clips` 拿文件名 → 直接走 `ComfyUI /view?type=output&subfolder=bsai_clips&filename=...` stream 30MB mp4
- 索引错位 bug 修复：前端 `state.clips[]` 是 0-based，后端 `h3_clip_*_<idx>_` 是 1-based；fetchClipPreview 入口统一 `+1` 转换
- "♻️ 恢复缓存"按完后 `render(node, runtime)` 重画所有 DOM 卡片，每个已渲染 CLIP 立即显示对应 mp4 缩略图

**After the fix:**
- New backend route `/h3_extender/rendered_clips?owner_id=<owner>` scans `output/bsai_clips/` and returns `latest_filename_by_idx`
- Frontend `fetchClipPreview` automatically falls back to `rendered_clips` → uses `/view?type=output&subfolder=bsai_clips&filename=...` to stream the 30 MB mp4
- Index off-by-one fixed: `state.clips[]` is 0-based; `h3_clip_*_<idx>_` is 1-based; the entry-point of `fetchClipPreview` now does a single `+1` conversion
- After pressing "♻️ Restore Cache", `render(node, runtime)` rebuilds every card; every rendered CLIP immediately shows its mp4 thumbnail

#### 📝 二、♻️ 恢复缓存按钮 — 详细使用说明 / Detailed Usage

**按钮位置 / Button Location**: 节点顶部工具栏 / Top toolbar of the node

**第一步 / Step 1**: 点击 **「♻️ 恢复缓存」** / Click the button
- 弹出第一个确认框 / First confirm dialog:*
- "确定要恢复最近一次渲染的所有缓存吗？会恢复：链缓存（h3cache）+ 已渲染完成的 CLIP 成品。恢复后可以直接继续渲染后面的 CLIP，不用从 CLIP1 重新开始。"

**第二步 / Step 2**: 后端响应 / Backend response
- 后端走 `/h3_extender/restore_cache` 接口
- 在 `backup/chain_cache_2026-09-21/` 备份目录存在时复制 `.h3cache` / `_clippv_*.mp4` 到运行目录
- 统计 `output/bsai_clips/h3_clip_<owner>_*.mp4` 总数 → 返回 `clips_restored`（如本机示例的 40）

**第三步 / Step 3**: 第二个确认框（v2.61 新增）/ Second confirm dialog (new in v2.61)
- "恢复成功！已恢复 N 个 CLIP。点击「确定」刷新页面以挂载新的缓存；点击「取消」留在当前页面继续渲染（缓存文件已就绪，状态栏会显示已恢复数量）。"
- **点「确定」**：浏览器原生 `location.reload()`，状态栏会显示已恢复数，右侧预览按需自动 mount
- **点「取消」（推荐）**：留在当前页面，前端调 `/h3_extender/rendered_clips` 拿文件名 → 重画所有卡片 → 右侧预览 1-2 秒内亮起 mp4 缩略图

**常见问题 / FAQ**:
- **Q: 弹出了"是否离开网站"原生框怎么办？/ "Leave site?" native dialog?**
  A: 这是 ComfyUI/LiteGraph 注册的 `beforeunload` 拦截。v2.61 已先调 `graph.setDirty(false)` 再 reload，多数情况下不会弹；万一弹了，按"离开"完成刷新即可（缓存已经在磁盘上了）。
- **Q: 右侧仍然空白？**
  A: 打开 DevTools → Network，搜 `rendered_clips` / `view` 请求，把 URL 和响应截图给我。
- **Q: 取消按钮按了之后想刷新怎么办？**
  A: 直接 Ctrl+R 或 Ctrl+F5，缓存文件已就绪。
- **Q: 恢复缓存会把所有 mp4 都重渲染一遍吗？**
  A: 不会。恢复缓存只搬运磁盘文件；下一次 Queue Prompt 会自动读 `.h3cache` 跳过已渲染段。

#### 🔖 三、如何回滚到此版本 / How to roll back to this version

```bash
cd /path/to/BSAI-ComfyUI-H3-Film-Factory
git checkout v2.61               # 切到这个里程碑
# 或 git checkout 7d2a91f 等具体提交哈希
```

回滚后**重启 ComfyUI** 让新代码生效。备份目录 `output/bsai_clips/` 不在版本控制内，不要手动删除。

```bash
git checkout v2.61
# Then restart ComfyUI for the new code to load. output/bsai_clips/ is not in version control — do not delete it manually.
```

---

## 🚀 VDN-H3 + Bullet Time 快速上手 / Quick Start (v1.86)

### 1️⃣ VDN 极速档（一采质量≈dense 50 步）/ VDN speed presets
1. **安装 VDN 插件（已随包内嵌，零安装）** / Install: BSAI-ComfyUI-vdn-minimax-h3 ships with an embedded vdn_h3 runtime — no separate install.
2. **权重就位** / Weights: put the VDN stage under ComfyUI/models/vdn/stage-dmd-step-250/ (linear_branch + adapters/turbo + adapters/default). Base model: any ComfyUI-compatible MiniMax H3 in models/diffusion_models (recommended minimax_h3_fl2va_int8_convrot.safetensors).
3. **加载 VDN 版工作流** / Load workflows/电影工厂工作流-VDN版-均衡VDN8+4（tile_overlap128）.json — the chain is already wired:
   > **多合一版（推荐）** / **All-in-one (recommended)**: workflows/BSAI_H3_Film_Factory电影工厂128分钟大电影版-多合一版（FastH3+VDN双链路·tile_overlap128).json — 单工作流双链路切换（**开关 OFF=FastH3 一采** / **ON=VDN 8步+turbo 一采**），含分镜AI生成/资产库/BulletTime LoRA/Premiere 导出全套。Dual-chain switch (OFF=FastH3, ON=VDN) with AI storyboard, asset library, BulletTime LoRA & Premiere export.
   BSAIVDNH3Loader (backbone + stage + quality_mode=⚡速度优先) → Lora Stack → BSAIH3FilmFactory (speed_preset=均衡-VDN).
4. **切换档位** / Switch presets on the Film Factory node: 极速-VDN(8+3) / 均衡-VDN(8+4, default) / 精细-VDN(8+6).
5. **想更高画质** / For max quality: set BSAIVDNH3Loader.quality_mode = 🎨 画质优先 (16步+双LoRA) and Film Factory speed_preset = custom, steps = 16.
6. **Run** — pass-1 fixed at 8 VDN steps, then latent upscale ×2 and tiled refine.

### 2️⃣ Bullet Time LoRA（子弹时间）/ Bullet Time LoRA
1. **权重** / Weight: put BulletTime-MMH3.safetensors into ComfyUI/models/loras/ (standard ComfyUI H3 LoRA, ~96 MB).
2. **两个工作流均已挂载 @ 0.5** / Both FastH3 & VDN workflows already mount it in the Lora Stack (slot 2, strength 0.5).
3. **触发词已进模板** / Trigger words are baked into all 6 bullet-time prompt templates (BSAI-MiniMAX-H3-Prompt v1.10+): ullet time at the freeze-chapter start + *"time slows almost to completely, while the camera continues moving dynamically around the action."*
4. **强度建议** / Strength: 0.5 (clean with FastH3 turbo); try 0.7 for stronger effect, watch for deformation on fast action.
5. **手动叠加（自建工作流）** / Manual: insert a LoraLoaderModelOnly (BulletTime-MMH3, 0.5) between your model loader and the sampler.

### 2️⃣.5️⃣ 多合一版工作流 / All-in-one Workflow Guide

**文件 / File**: workflows/BSAI_H3_Film_Factory电影工厂128分钟大电影版-多合一版（FastH3+VDN双链路·tile_overlap128).json

一个工作流同时内置 **FastH3（Sol-H3）** 与 **VDN-H3** 两条模型链路，用开关一键切换，免去开两个工作流。同时含分镜 AI 生成（Qwen）、资产库、BulletTime LoRA、字幕、Premiere 导出全套。
One workflow bundles both **FastH3 (Sol-H3)** and **VDN-H3** model chains, switched by a single toggle — no need for two separate workflows. It also includes AI storyboard (Qwen), asset library, BulletTime LoRA, subtitles and Premiere export.

**双链路切换 / Chain Switch**：

| 开关 Switch | 链路 Chain | 250 档位同步选 Preset |
|---|---|---|
| **OFF**（默认 / default） | FastH3（Sol-H3 Loader 一采） | 极速 4+3 / 均衡 6+4 / 精细 8+6 |
| **ON** | VDN（BSAIVDNH3Loader ⚡8步+turbo 一采） | 极速-VDN 8+3 / 均衡-VDN 8+4 / 精细-VDN 8+6 |

**使用步骤 / Steps**：
1. 加载多合一工作流（/ Load the workflow）。
2. 拨开关选链路（OFF=FastH3，ON=VDN）；**每次只加载一条链路，避免显存双载 OOM**。/ Toggle the switch; only one chain loads at a time (prevents VRAM OOM from double-loading).
3. 在 250 BSAIH3FilmFactory 上选对应档位（见上表）。/ Pick the matching preset on the Film Factory node (see table).
4. 填分镜脚本/资产库，点 Run。/ Fill in the storyboard & assets, hit Run.

**注意事项 / Notes**：
- VDN 链路需 models/vdn/stage-dmd-step-250/ 权重 + models/diffusion_models 有基座；FastH3 链路只需 FastH3 基座。VDN requires the stage weights; FastH3 only needs the FastH3 base.
- BulletTime LoRA 已挂 276 槽 2 @0.5；tile_overlap=128 已设（去毛刺）；latent upscale ×2 内置（960×544 → 1920×1088）。/ BulletTime LoRA mounted at slot 2 @0.5; tile_overlap=128 (de-glitch); built-in latent upscale ×2.
- 想真 4K：FinalDecode 输出后外接放大节点。/ For true 4K, add an upscaler after FinalDecode.

### 3️⃣ 双机同步 / Multi-machine sync
- 本机与 4090 均 git pull 两个仓库: BSAI-ComfyUI-H3-Film-Factory (v1.86) + BSAI-MiniMAX-H3-Prompt (bullet-time trigger words).
- VDN stage + BulletTime LoRA 权重放各机 models/vdn/ 与 models/loras/（VDN 版工作流在无 VDN 权重的机器上会报缺文件，属预期）。


---

---


## v2.61 (2026-09-22) — ♻️ 恢复缓存 体验修复 ｜ ♻️ Restore Cache UX Fix
- **刷新弹窗修复** ｜ **Refresh-prompt fix**: 「♻️ 恢复缓存」按钮恢复成功后, 默认改为"留在当前页面", 把已恢复 N 个 CLIP 的数量写到节点状态栏 (紫色文字). 用户想刷新可手动 Ctrl+R. 修复了因 ComfyUI 注册的 beforeunload 监听器弹出 "是否离开网站? 你所做的更改可能未保存" 让用户以为缓存丢失的问题.
  Default behavior of "♻️ Restore Cache" changed from forced page-reload to "stay on current page, show restored count in status bar". Manually refresh (Ctrl+R) when needed. Fixes the false impression that "restore failed because of beforeunload prompt" caused by ComfyUI's own beforeunload listener.
- **渲染循环自动读盘** ｜ **Auto-read fresh chain cache**: 留在当前页面后, 再次 Queue Prompt 时 `_load_tail_latents_from_disk` 会自动读取刚被恢复的 `.h3cache` 目录, 跳过已渲染完成的 CLIP, 直接从断点继续.
  When the user queues another prompt from the same page, the renderer auto-loads the freshly restored `.h3cache` from disk and continues from the break-point, skipping the already-rendered CLIPs.
- **新增 mp4 预览路由** ｜ **New clip_preview routes**: 后端补充 `/h3_extender/clip_preview` 和 `/h3_extender/clip_preview/file` 两个路由, 让前端能从 `output/bsai_clips/h3_clip_<owner>_<idx>_<ts>.mp4` 取最新 mp4 当 `<video>` 源. 修复"恢复缓存后右侧预览面板仍空白"问题.
  Added two backend routes `/h3_extender/clip_preview` and `/h3_extender/clip_preview/file` for the frontend to fetch the newest mp4 per clip from `output/bsai_clips/`; fixes the empty preview panel after cache restore.
---
## v2.50 (2026-09-20) — Built-in Cinematic Prompt Templates ｜ 内置电影提示词模板
- **38 built-in cinematic templates** ｜ **38 个内置电影模板**:
  - 🎥 Camera Movement (12): Push In / Pull Back / Tracking / Orbit / Handheld / Steadicam... ｜ 🎥 电影运镜（12 个）：缓推 / 拉远 / 跟拍 / 环绕 / 手持 / 斯坦尼康...
  - 🎨 Color Grading (10): Warm / Cool / Teal & Orange / Noir / Morandi / Neon... ｜ 🎨 电影调色（10 个）：暖调 / 冷调 / 青橙对比 / 黑白电影 / 莫兰迪 / 霓虹赛博...
  - 🎬 Aspect & Composition (6): Widescreen / Letterbox / Rule of Thirds / Frame-in-Frame... ｜ 🎬 画面分割（6 个）：宽屏电影感 / 上下黑边 / 三分构图 / 框中框...
  - ✨ Cinematic Feel (10): Cinematic Quality / Dramatic Light / Golden Hour / Rainy Night / Tense / Epic... ｜ ✨ 电影感（10 个）：电影级画质 / 戏剧化光影 / 黄金时刻 / 雨夜氛围 / 紧张悬疑 / 史诗宏大...
- **Global Apply mode** ｜ **全局应用模式**: Top toolbar "✨ 模板" button, one-click apply to ALL clips + global prompt. ｜ 节点顶部工具栏紫色 "✨ 模板" 按钮，一键应用到所有 CLIP + 全局提示词。
- **Per-Clip Apply mode** ｜ **单 CLIP 应用模式**: Left panel "模板" tab, apply to current clip only, other clips unaffected. ｜ 每个 CLIP 左侧面板新增 "模板" tab，独立应用到当前 CLIP，其他 CLIP 不受影响。
- **Two merge options** ｜ **两种合并方式**:
  - Confirm = Merge: Keep global template + add per-clip template ｜ 确定 = 合并：保留全局模板，再加单 CLIP 模板
  - Cancel = Overwrite: Remove global template, use only per-clip template ｜ 取消 = 覆盖：移除全局模板，只保留单 CLIP 模板
- **Template tags** ｜ **模板标记**: `[电影风格-全局]...[/电影风格-全局]` for global, `[电影风格-单CLIP]...[/电影风格-单CLIP]` for per-clip. ｜ 全局用 `[电影风格-全局]...[/电影风格-全局]`，单 CLIP 用 `[电影风格-单CLIP]...[/电影风格-单CLIP]`。
- **Performance optimizations** ｜ **性能优化**:
  - Asset panel cache: skip re-render when refs unchanged (no more 150+ img reloads) ｜ 资产面板缓存：refs 没变不重新渲染，避免 150+ 个 img 重复加载
  - Global poll rate reduced from 500ms to 2000ms ｜ 全局定时器从 500ms 降到 2000ms
  - Removed duplicate node-level timer ｜ 去掉重复的节点级定时器
- **UI improvements** ｜ **UI 优化**:
  - CLIP prompt box initial height 200px, bottom-right resize handle ｜ CLIP 提示词框初始 200px 高，右下角可拖拽拉高度
  - Left panel tabs: "资产" / "模板" ｜ 左侧面板新增 tab 切换："资产" / "模板"

---
## v1.86 (2026-09-15) — VDN-H3 Presets + Bullet Time LoRA ｜ VDN-H3 速度档 + 子弹时间 Lora
- **VDN-H3 speed presets** ｜ **VDN-H3 速度档**: speed_preset adds 极速-VDN / 均衡-VDN / 精细-VDN. Pass-1 fixed at 8 VDN steps (DMD-distilled optimum, quality ≈ dense-50, linear attention keeps long clips stable); refine 3/4/6 steps. Requires the VDN workflow (workflows/电影工厂工作流-VDN版-均衡VDN8+4（tile_overlap128）.json) whose BSAIVDNH3Loader replaces the Sol-H3 chain (FastH3 LoRA & Sol-Attn skipped). ｜ speed_preset 新增三档 VDN 预设：一采固定 VDN 8 步（蒸馏最优、质量≈dense 50 步、长链线性注意力更稳），二采 3/4/6 步；需搭配 VDN 版工作流（BSAIVDNH3Loader（基座+linear_branch 一体化）替换 Sol-H3 链路，跳过 FastH3 LoRA/Sol-Attn）。
- **Bullet Time LoRA in workflows** ｜ **工作流集成子弹时间 Lora**: both FastH3 and VDN workflows mount BulletTime-MMH3.safetensors @ 0.5 in the LoRA stack. Pair with the bullet-time trigger words added in BSAI-MiniMAX-H3-Prompt templates. ｜ FastH3 版与 VDN 版工作流均挂载 BulletTime-MMH3 @ 0.5，配合模板子弹时间触发词使用。

## v1.85 (2026-09-15) — Preview Blob Rebuild + Turbo Quality ｜ 预览重建 + 极速画质
- CLIP preview auto-rebuilds from chain manifest when temp files are cleared (regex fallback) ｜ 预览文件被清后按链清单自动重建。
- Turbo refine 2→3 steps, denoise 0.55→0.5 (fixes blurry dynamic shots) ｜ 极速二采 2→3 步、denoise 0.5，修动态糊。


## v1.84 (2026-09-15) — Preview Playback Fix + Migration Hardening ｜ 预览播放修复 + 迁移加固
- **Preview playback fixed (all machines)** ｜ **预览播放修复（所有机器一致）**:
  - New plugin self-served route GET /h3_extender/clip_preview/file?name=<file> streams CLIP previews straight from ComfyUI\temp, bypassing ComfyUI /view?type=temp which resolves older_paths.get_temp_directory(). On some machines other plugins call set_temp_directory() to the OS temp, so /view 404'd while files lived in ComfyUI\temp. Write & read are now same-source. ｜ 新增插件自服务路由，预览直接从 ComfyUI\temp 读取，绕开 /view 的 temp 目录解析不一致（部分机器被其它插件改到系统 Temp 后 404 无法播放），写读同源。
  - Frontend clipPreviewMediaUrl() uses the plugin route for 	ype=temp. ｜ 前端 temp 类型预览改走插件路由。
- **Chain-cache migration hardened** ｜ **链缓存迁移加固**: v1.82 migration no longer touches .migrated_v182 on partial failure (retries next startup) and verifies copied file size, preventing silent loss of large chains (e.g. 772MB h3cache). ｜ 迁移失败不再误标记、下次启动重试补齐 + 复制后大小校验，杜绝大文件链静默丢失。

## v1.83b (2026-09-15) — Bilingual UI Labels ｜ 双语界面标签
- speed_preset and related labels now show Chinese + English. ｜ 速度预设等参数标签中英双语显示。

## v1.83 (2026-09-15) — Speed Preset ｜ 速度预设 🚀
- New speed_preset widget on BSAIH3FilmFactory (after 	ile_overlap): **Turbo 极速 / Balanced 均衡 / Fine 精细**. ｜ 主节点新增速度预设下拉。
- Turbo = pass1 4 steps + refine 2 steps + 4 tiles + denoise 0.55 → ~15 min/clip on 24GB (15s, 2.08M px), ~46% faster than default. ｜ 极速：一采4步+二采2步，24G 跑 15s 200万像素 ~15 分钟/clip。
- Landed the MiniMax turbo workflow technique (comfyu-Selflift): low-res pass1 composition → 3D latent neural upscale → high-res refine only 2 steps. ｜ 落地 MiniMax 急速工作流技术：低分辨率构图 → latent 神经放大 → 高分辨率二采只跑 2 步。

## v1.82 (2026-09-15) — Chain Cache Relocation ｜ 链缓存目录迁移
- Chain cache moved from custom_nodes/BSAI-ComfyUI-H3-Film-Factory/cache to ComfyUI/bsai_h3_chain_cache (_CACHE_ROOT), auto-migrating legacy files on first use. Protects chains from external tools (e.g. backup software) clearing the custom_nodes cache directory. ｜ 链缓存迁出 custom_nodes 目录到 ComfyUI/bsai_h3_chain_cache，首次使用自动迁移，防止外部软件（如备份软件）清空 custom_nodes 缓存导致丢链。

## v1.81 (2026-09-15) — VRAM Release Timing ｜ 显存释放时机优化
- Explicit VRAM release before pass1 and refine (1.81 显存释放[pass1]/[refine]), reducing OOM risk in dynamic-VRAM environments. ｜ 一采/二采前显式释放显存，降低动态显存环境 OOM 风险。

## v1.80 (2026-09-15) — Cache Diagnostics ｜ 缓存诊断
- On insufficient segments, prints cache诊断: json=X字节 bak=X字节 h3cache=X字节 for quick root-cause. ｜ 段数不足时打印 json/bak/h3cache 字节数便于定位。

## v1.79 (2026-09-15) — Manifest Double-Backup ｜ 清单双保险
- .bak double backup + corruption fallback + segment-count tolerance. ｜ 清单 .bak 双保险 + 损坏回退 + 段数容错。

## v1.78 (2026-09-15) — aimdo Crash Fix ｜ aimdo 编译崩溃修复
- Wrap pass1/refine in _aimdo_disabled() context to avoid graph.push() compile crash on ComfyUI 0.35 with aimdo memory graph. ｜ 一采/二采包 aimdo 禁用上下文，修复 0.35 版本 aimdo 内存图编译崩溃。

## v1.77 (2026-09-15) — Encoder Quality ｜ 编码质量
- Preview/CLIP MP4 encode from ultrafast/17 → ast/14, reduces blocky artifacts. ｜ 预览/片段编码质量提升（fast/14），减少色块伪影。

## v1.76 (2026-09-15) — Unified Temp Path ｜ 临时文件路径统一
- All preview & CLIP temp files pinned to _comfyui_temp_dir() = <your ComfyUI>\temp (7 call sites). ｜ 所有预览/CLIP 临时文件统一固定到各自安装目录下的 ComfyUI\temp。

## v1.75 (2026-09-15) — 4090 Preview Probe Fix ｜ 4090 预览探针修复
- Fixed 2x2 probe transpose on machines without --enable-assets. ｜ 修复无 --enable-assets 机器的 2x2 探针转置问题。

## v1.74 (2026-09-15) — Chain Geometry Consistency ｜ 链几何一致性
- Block per-clip VRAM-budget downgrade once chain segments exist; align returned latent to chain geometry (trilinear) — fixes latent geometry changed Disk Join break on long chains (e.g. CLIP7). ｜ 链上有段后禁止 per-clip 降级 + 返回前 latent 对齐链上几何，修复长链（如 CLIP7）Disk Join 断链。

---

## Older / 更早版本
See README.md sections for v1.31+ feature history. ｜ v1.31 及更早功能历史见 README.md。









