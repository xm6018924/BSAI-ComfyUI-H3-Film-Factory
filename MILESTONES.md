# 里程碑档案 / Milestone Record

> 记录那些"能力形态发生改变"的节点，而不是逐条修补。每次里程碑写清：达成了什么、靠什么做到、怎么验证、怎么回退。
> Records the points where the plugin's capability shape changed, not individual patches. Each entry states what was achieved, how, how to verify, and how to roll back.

---

## M1 · 2026-12-11 · Tela 引擎 + 字幕自动上屏

**一句话 / In one line**：电影工厂在这一天从"能出片"变成"出片自带 Tela 画质 + 自带跟口型的字幕"——渲染引擎和字幕这两条最靠人工的环节同时落到插件里，跑完即成品。
The factory went from "renders clips" to "renders finished pieces": the Tela engine and speech-timed subtitles both became built-in, so a run ends with a deliverable rather than raw footage.

### 一、Tela 引擎原生双采 / Native Tela two-pass

**达成**：渲染管道里出现 `BSAI Tela 三步双采` 档，整条链路不再经过 ComfyUI 采样器——采样在 tela 子进程里完成，工厂仍管分镜、参考图、磁盘缓存与拼接。

- 引擎内嵌在 `pro_v44\tela_runtime`（v0.5.18-cu134），**不依赖 Mie-Tela 插件**，删除外部插件不影响出片。
- 一采：Tela Ref2VA int4 + nvfp4 TE + lcm/Pika 6 步（shift 12/3），草稿分辨率见日志 `1采 544x960 x 192 帧`。
- 转场：latent 3D 卷积放大器 x2.000（`minimax_h3_latent_upscaler_3d_conv_v1_bf16`，fp16，T 轴分块 overlap=5）。
- 二采：Tela refine euler 3 步、denoise 0.20 + TaoMate 0.75，分辨率原生直出（竖版即 1088×1920，不扳朝向）。
- 时间分块处于**全局屏蔽**（`TEMPORAL_CHUNK_DISABLED=True`），任何配方档的切块请求一律忽略；空间分块不受影响。
- 已知边界：Tela 无 keyframe/mask 接口，该档不参与一镜到底的 motion context 链路。

**日志怎么认**：`[H3 Extender] [H3 Tela] clip 渲染开始: ... 1采 544x960 x 192 帧 -> 2采 1088x1920` → `1采完成` → `latent 放大 x2.000` → `音频 latent` → `refine`。

### 二、字幕自动上屏 / Speech-timed subtitle burn-in

**达成**：全局提示词里写一个 `全片上屏字幕：` 块，开 SUB 开关，出片阶段就按口播音频的真实时间轴把字幕烧进画面——不用手工打字幕、不用对时间码。

**链路**：

1. 取文本：`全片上屏字幕：` 之后的连续行 → 逐句切分。
2. 取语音：对驱动音频做 VAD，得到语音段与有效语音时长。
3. 定句界：真静音停顿 / VAD 间隙 / 包络谷三类候选进**同一个单调 DP**，基础代价 0 / 0.25 / 0.9，距离项按吸附半径归一化后只占 0.6 —— "是不是真的停下来了"压过"离比例先验多近"。
4. 分段落：每条 cue 按**句中点**归属唯一一段，跨段句子不再在相邻两段各烧一遍。
5. 排版：按画面宽折 1~3 行，字号 = `subtitle_font_size` × 画面高 ÷ 544（约 4.4% 屏高，横竖自动等比）；字体、字号、颜色、底框与既有电影工厂字幕完全一致。
6. 烧录：ffmpeg drawtext，随段落盘 / 预览拼接 / 最终导出的任一出口生效。

**适用面**：`lip_voice`、`lip_audio` 两条驱动音频都走同一套字幕轴；口播与歌曲（`BSAI_H3_SUBTITLE_ROUTE`）共用候选池，只是权重不同。

**实测数据（2026-12-11 真机一次跑片）**：

```
文案 14 句 (全局提示词字幕块, global), 语音段 16, 有效语音 28.28s / 全长 31.37s
→ 14 条 cue 分发到 4/4 段 | 句界吸附 11/13
| 候选 混合候选 真静音 4 / 间隙 7 / 包络谷 0 | cov=0.9
```

`包络谷 0` 是这个里程碑的核心指标：上一版错位的根源就是句界被丢到字与字之间的包络谷上。

**本地离线复算（不占渲染机）**：32s IndexTTS 素材 8 句，7/7 句界全部落在真实发声结束点（2.84 / 5.29 / 7.15 / 11.95 / 14.92 / 22.64 / 26.84），8 条 cue 零重复；烧进 1088×1920 后抽帧核对：9.98s 第 4 句三行完整、13.59s 第 5 句正确、7.89s 句间空档无字。

**开关与回退**：

| 开关 | 作用 |
|---|---|
| 快捷栏 `SUB ON / OFF` | 总开关，默认关；开才加字幕 |
| `BSAI_H3_SUBTITLE_SYNC` | 强制指定 1/0，胜过按钮 |
| `BSAI_H3_SUBTITLE_SNAP=0` | 关掉全部吸附，回到纯比例口径 |
| `BSAI_H3_SUBTITLE_SNAP_TOL` | 吸附半径（默认自适应） |
| `BSAI_H3_SUBTITLE_ROUTE=legacy` | 退回旧"停顿/呼吸点二选一"路由 |
| `BSAI_H3_SUBTITLE_BURN=0` | 全局关烧录 |

### 三、这条里程碑是怎么走过来的 / How it got here

| 版本 | 关键一步 |
|---|---|
| v2.140 | 字幕烧录进入出片链路（此前 Subtitle 输入框只存文本、后端从不消费） |
| v2.141 | 字体清单改从 Windows 系统字体取，中文不再豆腐块 |
| v2.163 | 认 `全片上屏字幕：` 块，global 模式分发到各段 |
| v2.169 | 口播 / 歌曲按"停顿里有没有能量"分流，吸附半径自适应 |
| v2.170 | 长句按画宽折行，根治左右裁字 |
| v2.171 | 句界改混合候选 DP；cue 按句中点唯一归属（里程碑主干） |
| v2.172 | 音频端口类型前置校验，旁路节点不再抛看不懂的堆栈 |
| v2.173 | faulthandler 日志归位 `logs/`，插件根目录不再积运行日志 |

### 四、验收状态 / Acceptance

- [x] 引擎档位、字幕链路代码完成，本地离线复算全绿（32s / 55s 两套素材）
- [x] 真机 14 句字幕轴生成，包裹谷 0、零重复、4/4 段分发
- [ ] 真机成片逐段目视验收（用户跑片，本轮渲染进行中）
- [ ] 验收通过后打 tag 归档此里程碑

---

## M2 · 2026-12-14 · 二采整帧 1088 完美出片（OOM / 画质对照基准）

**一句话 / In one line**：6+2 档在 8181（DVR-on）上整帧 709,920 tokens 两步跑通，直出 1920×1088 真二采成片，latent std 健康、抽帧无马赛克/彩噪；本里程碑固化为未来二采再 OOM、或出片模糊/马赛克时的对照基准。

### 一、达成 / What landed

- 整帧二采 2 步：step1 223.98s（含预热/换页）、step2 188.29s；步间回收把 reserved 压回 2.2–2.3GB，alloc 稳在 0.60–0.66，free 20.17–20.26GB，无 OOM、无 fallback 回退一采。
- 成片 `output\bsai_clips\h3_clip_2242_1_1797240781.mp4`：1920×1088 / 24fps / 294 帧 / 12.25s / 20.84Mbps / h264+aac；decode 几何 120×68（真二采，非一采 60×34 拉伸）。
- 成品 latent：整体 1.078 / 通道内 0.834 / 4×4 低通 0.553；ε 白性 std 1.000、邻差 1.415（健康白噪）。

### 二、环境与档位（快照详见日志）

- 后端 PID 29996 / port 8181 / DVR-on（未带 `--disable-dynamic-vram`）；5090 Laptop 24GB，Torch 2.11.0+cu130 / CUDA 13.0。
- 档位：BSAI 6+2 High/Low-Noise Split；一采 6 步 euler denoise1.0 / 960×544；二采 2 步 denoise0.72 factor2.0 align32；Self-Lift 3+1；temporal_chunk=0（时间分块全局屏蔽）；整帧 tile1。
- 模型链：int8 hybrid ref2va 19.53GB + DMAD LoRA 0.8 + qwen3vl nvfp4 awq + video/audio VAE。

### 三、对照基准与复发判据 / Reference & SOP

完整读数、成功/崩坏并排表、OOM 与画质两套处置 SOP 落在：
**`logs\milestone_8181_refine_wholeframe_20261214.log`**。

核心判据（未来复发先对这几条）：

| 维度 | 健康基准（本片） | 崩坏特征 |
|---|---|---|
| 二采前 alloc / free | alloc≈0.06 / free≥20.8GB | alloc>2.6 或 free<19.7（一采残留没清） |
| 整帧可驻留余量 | free − 6.0 headroom ≥ 6.5GB | 留 3.23GB 量级即未过线，应翻 6 块兜底 |
| 成品 std 整体/通道/低通 | 1.06–1.08 / 0.82–0.83 / 0.55–0.62 | 整体>1.25 彩噪 + 低通<0.48 糊软 |
| 成片几何 | 二采 120×68 | 回退一采 60×34 拉伸到 1088（面部偏软） |
| 码率 | 20–21Mbps | 彩噪片飙 50Mbps+ |

- **OOM**：先看二采前快照 → 残留走 A 主线（purge 空壳 + gc + 二次缓存回收 + VAE/TE 离线）；余量不足走 B 兜底（自动翻 6 块空间分块，overlap128）。崩点：forward 申请瞬间 allocated 冲 23.3–23.9 GiB。
- **画质模糊/马赛克/彩噪**：先核几何是否回退一采 → 对 std 三件套 → 核 ε 白性 → 对码率 → 抽帧头/中/尾查条纹/彩噪/过油/重影。

### 四、回退与边界 / Rollback & boundaries

- 改动前基线备份：`extender.py.bak_before_AB_fix_20261214`（A 残留清理 + B 整帧不足翻 6 块；SUB AUTO 默认关为本轮附加改动）。
- 时间分块维持全局屏蔽，未获指令不得恢复；空间分块仅作 OOM 兜底；各预设档定位互不重复。
- 模型权重不放 C 盘；推送 GitHub 前先交付本地验证结果，验收合格后再推（本轮代码仅在本地）。

### 五、083 工作流参数核查（基准同源对照）/ Workflow audit

> 对象：`OneDrive\...\BSAI第083期\BSAI_H3_Film_Factory电影工厂-2027MV-极速渲染4预设.json`（206 节点，工厂 #2242，93 widgets）。与本机基准片工作流（CUR，60 节点）逐槽比对。

**判定：实际渲染管线 = `BSAI 6+2 High/Low-Noise Split Sampling`（beta 8 步在 step=6 切开）。** 一采 6 步高噪段 + 二采 2 步低噪尾段，总 8 NFE，放大不计步；euler + BasicGuider CFG 1.0，shift 12/3。**不是** Tela 三步档、**不是** SelfLift 3+1 二采档、也不是普通"整采+重加噪"双采——二采直接吃切点之后的低噪 σ 段，不受 0.45–0.55 denoise 夹取/结构闸门约束。

- 门控：`render_pipeline_enable=True`（槽81）、`manual_override_enable=False`（槽82）→ `_recipe_bypass=False`，配方档生效（后端 extender.py 16864–16868）。
- 一采：960×544 / manual / megapixels 0.4；steps 6、sampler euler、scheduler beta（档内 `bsai6plus2_high`）、denoise 1.0；context 22、audio_context 24；shift video 12 / audio 3；block_cache / ref_cache / cache_dit 全关。
- 二采：refine_enable True、refine_steps 2、factor 2.0、upscaler `minimax_h3_latent_upscaler_3d_fp32.pth`、align 32；音频锁定（refine_audio_denoise 0 / Lock lip-sync）；`refine_mem_mode=global`；tiled_refine 关 / tile_count 1 / overlap 0；空间分块总开关槽84=False、时间分块槽85=False（全局屏蔽）；refine_sampler euler（槽67，档内 env `BSAI_H3_6P2_LOW_SAMPLER` 默认 euler）。

**工厂实际激活 model 链**（500 ComfySwitch=False → on_false；on_true=1330 VDN Loader 未选中）：

```
2066 UNETLoader  hybrid fl2va_ref2va b25-49 int8
 → 2211 LoraLoaderModelOnly  DMAD full_dareties_v4_step600 0.8
 → 2071 ModelAttentionBackend  comfy kitchen attention
 → 2147 ImpactSwitch  switch=1 / False
 → 1335 H3LoraStack  Combat V2 0.65 / Fight Flow V1 0.35 / Motion Repair V2 0.35 / DMAD v4 step600 0.8
 → 1440 H3LoraStack  speed_slider 1.1 强度2 / MysticXXX V1 0.35 / 电影质感 V0.4 0.6
 → 2180 BSAI_Lora_Stack  motion_speed_slider mmh3 v1.1 强度1（其余空）
 → 2067 BlockSparseAttention sol-attn 1.3/0.2/1/12288/256/exact_kv_and_rows/True
   （备用 2240 SparkSM120 fidelity；AnySwitch 2334 取优先 2067）
 → 2068 SigmaShift 12/3 → 2072 ChunkFeedForward 2/4096 → 2073 LowVRAMAttention 4
 → 500 ComfySwitch(False) → 2120 Set Models → 2148 Get → 2242
```
CLIP `qwen3vl_32b_minimax_h3_nvfp4_awq` / video VAE `int8_convrot` / audio VAE `fp32`。

**与基准片 CUR 的差异**：93 槽仅槽86/87（字幕）取值不同——083 槽86 sync=False、槽87 asr=True；CUR 槽86=True、槽87=False。模型链：CUR 只挂 2211 DMAD 0.8；083 链上多 1335/1440/2180 三个栈，且 **DMAD v4 step600 在 2211 与 1335#4 被重复挂载两次**。其余 91 槽逐项一致，模型链底模/TE/VAE 选型与里程碑成功片同源。

**核查注意事项（复跑对照前先看）**：
1. 槽83 `refine_wholeframe=0`（widget 关），但 6+2 档整帧直采由 env `BSAI_H3_6P2_WHOLEFRAME=1` 控制（extender.py 18161），widget 关不等于整帧关；实跑以日志"整帧直跑 / 空间分块 xN"为准。
2. 槽78 字符串 `BSAI SelfLift 3+1 2nd Pass (progressive euler)` 落在 4K 引擎参数（u4k_engine_params）遗留槽，**不是**二采管线；二采管线由槽65 定。
3. 槽51 TST widget=True，但 6+2 档强制 off（对齐参考，env `BSAI_H3_6P2_TST=0`）；除非显式置 1 才恢复 TST 0.2。
4. 槽37/39/41/42（upscale engine=RelayVSR、factor2、batch4、fp16）所属旁支开关 upscale_per_clip / upscale_final 均关，这些值不执行。
5. 未进工厂链的并行备选分支（2217 pika flex ref2va、2220 dmd_ref2va_8step_turbo、2054 MOSS 8step、329 SolH3、2190 FastH3 Omni、2215 Singularity、113 Krea2、2040/2046 MOSS image、2275 Qwen-Image、2299 H3 image 等）挂着但未接线，不生效。

### 六、反例对照：「词曲MV一条龙 v1.0-5090」为何 OOM + 二采马赛克模糊

> 对象：`BSAI第083期\BSAI_词曲MV创作一条龙工作流v1.0-5090.json`（77 节点，工厂 #2242，93 widgets）。与 083 完美片逐槽并排；除分镜 JSON 与字幕两值外，工厂差异集中在 5 个槽，模型链差异在底模与 LoRA 栈。

**工厂节点差异**

| 槽 | 参数 | 083 完美片 | 一条龙（OOM/糊） | 机理 |
|---|---|---|---|---|
| 65 | render_pipeline | `BSAI 6+2 High/Low-Noise Split` | `Sol-H3 Self-Lift Dual-Pass (default)` | 采样曲线语义不同 |
| 81 | render_pipeline_enable | True | **False** | 配方链旁路（`_recipe_bypass=True`，extender.py 16868），只吃手动 widget |
| 79 | first_pass_pipeline | 遗留值→跟随 6+2 | `Full-res 6-step (euler, no draft)` | 一采完整去噪走到 σ=0（`_FF_SPLIT_SIGMA_MODE=False`，19255），非切分半噪骨架 |
| 67 | refine_sampler | euler | inherit | 二采低噪腿采样器继承一采 |
| 86/87 | 字幕 | sync off / asr on | sync on / asr off | 不影响画质与 OOM |

**模型链差异**（注意力/偏移/FF/后端完全相同：sol-attn 1.3/0.2/1/12288/256/exact_kv_and_rows/True；SigmaShift 12/3；ChunkFeedForward 2/4096；LowVRAMAttn 4；comfy kitchen attention）

| 项 | 083 完美片 | 一条龙 |
|---|---|---|
| 底模 | `H3\Hybrid\minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors`（19.5GB 口径） | `H3\minimax_h3_ref2va_pruned_w6a8_g32.safetensors`（15.6GB 口径） |
| 加速 LoRA | 2211 DMAD v4 step600 0.8 + 1335 武戏栈(Combat0.65/FightFlow0.35/MotionRepair0.35) + 1440 质感栈(speed_slider2/MysticXXX0.35/电影质感0.6) + 2180 motion_speed_slider 1 | 仅 2211 DMAD v4 step600 0.8 |

> **底模选型不是 OOM 根因（12-14 已闭环排除，勿再归因）**：先用 hybrid b25-49 int8（19.5GB）跑 OOM，之后才换 w6a8 g32（15.6GB）作为轻量替代方案；两者是先后两次底模尝试，不能反推"换回 hybrid 就能消 OOM"。真实爆点不在 DiT，而在二采前残留与驻留门控口径（见下）。

**后端实际跑法（一条龙）**：槽81=False → 槽65 不命中，默认 Self-Lift 档只强制 `refine_enable=True`，不覆盖步数/denoise/分块；槽79 FULL6 → 一采 6 步 euler 完整曲线到 σ=0；槽80 inherit → 二采跟随，吃 widget：refine_steps 2、denoise 0.45、factor 2、align 32、`refine_mem_mode=global` 整帧、tiled_refine 关；二采未接 refine_sigmas，走内部 beta 链路。

**OOM 根因（对照 M2 判据；底模已排除）**

1. 二采 global 整帧一次前向（槽62 global + 槽44 tiled off + 槽84 spatial off），709k tokens 量级；手动双采二采从 0.45 重加噪重绘，激活比 6+2 续采大。
2. 槽81 旁路后不走 6+2 档那套整帧/分块兜底配置；两条驻留门控口径不一致时，整帧放行门放行、执行驻留门未过线退逐层流式，翻块分支被挡、无二次兜底机会。
3. 底层闭环根因（12-14 排查）：A 二采前残留 ~1.44GB（挂在 torch reserved 缓存池 + 已卸载模型未摘注册表/换页缓冲）；B 整帧放行门与执行驻留门口径不一致。083 能整帧跑通 = 后端 A 残留清理 + B 整帧不足翻 6 块兜底 + 6+2 续采低激活同时成立，与底模文件无关。

**马赛克/模糊根因**

1. 普通双采 2 步低噪腿 euler 硬收敛欠采样：从 0.45 重加噪，2 步 euler 把半噪状态固化成彩噪/糊（同款机理见 extender.py 18189 注释）；6+2 二采吃同曲线后半段 σ，连续性更好。
2. 若二采 OOM 回退一采几何（60×34 拉伸到 1088）→ 面部偏软（M2 几何判据）。

**对齐 083 的修正项（仅对照，不改预设档定位；底模维持 w6a8 g32，不回换 hybrid）**：① 槽81 打开、槽65 选回 6+2 Split；② 槽67 refine_sampler=euler（不 inherit）；③ 槽79 回到 Follow 跟随主档，不要 Full-res 6-step 接管；④ 整帧跑不动时走 B 兜底 6 块 overlap128，空间分块总开关槽84 按需开；⑤ LoRA 以 DMAD 0.8 为主，武戏/质感/motion 栈按需叠加。

---

_新增里程碑请追加在下方，保持"一句话 / 达成 / 链路 / 实测 / 回退"同一结构。_