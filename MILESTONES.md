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

## 第七节 · 段首跳变诊断（2026-12-14，待方向，未改采样链路）

### 现象与样本
- 链 `chain_extender_2242`（4 段，8181 / 6+2 档 / 分镜模式 `one_shot=off`）：clip2 起每段段首几帧相对上一段尾帧出现机位拉近、人物/身份/道具重绘漂移。抽帧核对：c1 尾→c2 首帧同车间同阵容仍机位拉近、熊猫/女子外观重绘；c3（俯视 4 人）、c4（近景双人蓝光走廊）属脚本逐段设计的景别/阵容/场景切换（20 段分镜脚本，车间→长廊→大厅→观景平台），不计入缺陷。
- 注意：分镜 MV 段间转场是剧本要求；要消的是"承接段首帧不必要的漂移/糊/身份崩"，不是把所有切镜压成连续。

### 证据链（代码 + manifest + 启动 env 三方印证）
1. **上下文没丢**：manifest 段1/2/3 `trim_frames=22`，证明 motion context（上一段尾 22 帧锚点）已注入（extender.py 23185 `motion.apply`；锚点构造 motion_context_ram.py 776–826）。
2. **一采段头锁被削到 1 行**：`trim=22` 基础 `_n_head=7`（23343–23353），v14.241 −1，再被 env `BSAI_H3_HEAD_LOCK_EXTRA=6` 削（23359–23367）→ 只剩 1 行；mask 值 0.15 非 0 真锁（23497–23506），且锁区落在会被 join 裁掉的 trim 重叠区。
3. **二采段头锁被清零**：一采 mask 无 ≤0 行（0.15/0.3），`_os_head_rows=0`（8123–8135）；env `BSAI_H3_REFINE_HEAD_LOCK_EXTRA=12` 再削（8145–8153）→ 二采段头全量重绘。6+2 整帧直跑走非分块路径 10005–10047。
4. **段间连续只剩弱锚点**：keyframe 条件锚点在 6 步蒸馏 + CFG 1.0 下锚定力弱；输出区首帧不在硬锁区内，高噪自由演化后构图跑偏。
5. **两难由来**：v14.583/v2.160 削锁是为治"1× 放大块叠影糊"，但削过头丢了硬锁 → 跳变。v2.160 已铺好高清源地基（二采锁行内容用上一段 2× 尾 latent，10013–10034），不残留 1× 放大块。

### 环境事实
- 8181 bat：`BSAI_H3_HEAD_LOCK_EXTRA=6`（行 56）、`BSAI_H3_REFINE_HEAD_LOCK_EXTRA=12`（行 54）、`BSAI_H3_6P2_WHOLEFRAME=1`、`BSAI_H3_6P2_TST=0`、`BSAI_H3_6P2_LOW_SAMPLER=euler`。
- 8181 进程 PID 29996 在跑；8182/8183 未监听。改代码只在下次重启 8181 加载，不中断在跑渲染。

### 待选修复方向（定方向后再改码、本地验收，通过后才推 GitHub）
- **A 恢复段头硬锁（推荐）**：锁区严格限 trim 内、锁内容沿用 v2.160 的 2× 高清尾 latent，承接段首帧钉在上段尾；切镜段靠提示词转向，过渡可能极短。落点：23343–23369 一采锁行/ mask、8123–8162 与 10005–10047 二采锁沿用。
- **B 强化锚点条件**：不动 latent 硬锁，段首 keyframe 升为首帧强约束、降段首扰动；规避叠影糊，但锚定力受 H3 模型上限。
- **C 首帧像素级复用**：输出区首帧 latent 直接取上段尾帧，次帧起演化；连续性最强，与刻意切镜首帧可能冲突。

### 不得动的边界
- 时间分块全局屏蔽（TEMPORAL_CHUNK_DISABLED=True）不恢复；空间分块仅 OOM 兜底；各预设档定位互不重复；模型权重不放 C 盘；推送前必须本地验证 + 用户验收。

---

## 第八节 · 段首「糊/变柔」根因取证（2026-12-14 晚，方向 A 已落地待渲染验收）

### 一句话
- 段头**跳变**（机位/站位/身份突变）已按方向 A 加固段头硬锁；段首**清晰度糊**（clip2 起首帧比 clip1 尾帧柔、段内逐帧变柔）**尚未修**，根因是二采把 motion-context 尾帧锚点整段丢弃，低噪续采无锚磨平细节；叠加一采低分辨率几何 + 二采 2 步欠采样。

### 实测量化（拉普拉斯方差 lapvar，越低越糊；同口径抽帧）
- u1（clip1 尾帧原始截图）928.6；u2（clip2 首帧）498.4。
- mp4 抽帧口径：c1 尾帧 401.1；c2 首帧系列 180.3–198.9（约 45%）；c2 段内 f1=180.3 → f24=170.8 → f48=153.4 逐帧递减。
- **非本轮回归**：旧版 clip2（17:51）与新版 clip2（19:32）逐字节一致（缓存复用），糊在方向 A 改动前就存在。

### 根因链（日志 + 代码 + bat 三方印证）
1. **二采 keyframe 全丢（主嫌疑）**：8181/8183 bat `BSAI_H3_REFINE_KF_DROP=1`，日志 v14.588「二采 keyframe 全部丢弃(8 块)」「二采保留 0 个 motion-context keyframe」，二采条件 `kf=0`。代码 9403–9408 注释明确：二采清空 KF → 失去上一段尾帧锚定 → 段间漂移/被低噪续采磨平。`KF_DROP=1` 是 12-05「段首能否画清」对照实验遗留，非生产口径。
2. **二采高清锚点地基已在但未开**：9430 `BSAI_H3_REFINE_KF_HIRES` 开启后，二采尾帧 KF 用 prev2x 高清尾 latent 替换 1× 放大块；当前 bat 未设（默认 0）。
3. **段头锁 2× 源本次未命中**：非分块二采路径 10026 调 `_ff_head_lock_rows_2x` 返回 None → v14.591 加固后 `_hrows_os=0` 直接不锁行（**未回退 1× 放大块**）；日志无「prev2x 高清源」命中行。即本次二采段头实际 0 行硬锁，自由演化。
4. **叠加先天不足**：一采 latent 几何 34×60（二采放大 68×120）；二采仅 2 步低噪腿、denoise 0.45；motion context 1920×1088→960×544 trilinear 折损（日志 resolution mismatch）。

### 本次一条龙 #2242 实读档位（6+2 档）
- 960×544；一采 steps6/euler/beta/denoise1.0；二采 refine_on / steps2 / denoise0.45 / factor2 / align32 / 3D fp32 放大器；ctx22 / actx24；mem=global；oneshot=off(storyboard)；os_sampling=Single-pass seamless；wholeframe=0；sp_tile=False；temp_chunk=False。底模 15.60GB = w6a8 g32（轻量量化，OOM 后替代；勿归因 OOM 根因，勿建议换回 hybrid）。

### 待选修复（定方向后改 bat/代码，本地手动渲染验收，通过才推 GitHub）
- **D 恢复二采尾帧锚点（主推，对冲方案 B）**：8181/8183 bat 置 `KF_DROP=0`（恢复锚定）、`KF_HIRES=1`（KF 走 prev2x 高清源，防 1× 放大块残影）、`KF_MAX=1` 保留（只留最近 1 个尾帧，防多旧帧残影）。先验 prev_video 是否为上一段二采 2× 几何，避免 HIRES 仍拿到 1× 块。
- **E 补通段头锁 2× 源**：修 `_ff_head_lock_rows_2x` 返回 None 的分支（at_clip 校验 / 几何形状），让段头锁行钉在上一段高清尾 latent；与 D 互补。
- **F 画质兜底（非段连续性）**：二采步数 2→3、或一采几何/放大器复核；属档位参数调整，须保持各档定位互不重复，不在段头锁链路擅动。

### D/E 落地记录（2026-12-14 晚，待手动渲染验收，未推 GitHub）
- **D 恢复二采尾帧锚点**：8181/8183 bat `KF_DROP=1→0`、新增 `KF_HIRES=1`、`KF_MAX=1` 保留。代码 9439 放宽 HIRES 替换的 `resolved_frame_index==0` 限制——KF_MAX=1 保留的尾帧锚点 index 非 0，旧限制拿不到高清源；现 prev_video 有高清源即尝试替换，形状匹配才落地。
- **E 补通段头锁 2× 高清源**：`_ff_head_lock_rows_2x` 时间轴改为倒数第 3 维定位（不硬编码 dim2）；各 None 出口补诊断日志（pv/dst 形状、at_clip、avail、形状不符细节）；prev_video 写入点补缓存形状/失败/未取到尾 latent 诊断。
- **验收观察点（下次渲染看 8181 日志）**：
  1. `prev_video 已缓存 shape=...` 几何应与二采 2× 几何一致（验证是否真 2×）；
  2. `2x源跳过` 若出现，按日志分支定位（at_clip 不符 / 几何形状不符 / 尾帧行数不足）；
  3. 二采日志应出现 `二采保留 N 个 motion-context keyframe`（N≥1），不再是 0；`v14.588 二采 keyframe 用上一段 2x 高清尾 latent 替换`；
  4. 出片后抽帧核对 clip2 首帧 lapvar 是否回到 clip1 尾帧量级、段内不再逐帧变柔。
- 8182 无 KF/HEAD_LOCK env，走代码默认（KF_DROP=0 保留 KF、HIRES=0），未改动。

### 不得动的边界
- 时间分块全局屏蔽不恢复；8182 由用户手动掌控、不擅改；模型权重不放 C 盘；推送前必须本地验证 + 用户验收；临时探针脚本用完即删。

---

## 第九节 · 旧一条龙实例（v1.0）OOM + 二采马赛克对齐 083（2026-12-14 晚，待手动渲染验收）

### 一句话
- 附件日志那支 20 段链（`chain_extender_2242`）二采整帧 709,920 tokens 首步 OOM（alloc 23.65GB / 请求 441MiB / free 0），fallback 仍 OOM，回退一采 34×60 latent 直解码放大到 1088 → 马赛克条纹；超幅 std 整体 2.813 / 通道 2.701 / 低通 0.861。根因是工作流跑在旁路手动 Self-Lift 链、整帧硬跑且 B 兜底翻块被挡；已把当前实例 `v1.0.json` 工厂参数对齐 083/5090 的 6+2 续采曲线。**底模不是 OOM 根因（已闭环排除，勿换回 hybrid、勿归罪 w6a8 g32）。**

### 定位：当前实例 = `BSAI_词曲MV创作一条龙工作流v1.0.json`（20 段）
- 改前槽位（#2242）：#65=`Sol-H3 Self-Lift Dual-Pass (default)`、#67=`inherit`、#79=`Full-res 6-step (euler, no draft)`、#81=`False`（配方旁路）；steps6 / 二采 2 步 / den0.45 / factor2 / tile1 / global / tiled off。
- 8181 日志佐证：`v14.423 配方旁路(渲染管线总开关=关): render_pipeline 全部配方档不生效`、`EFFECTIVE-RECIPE: pipeline=(none)`、二采采样器 inherit→后端强制 lms、外接 SIGMAS 3 段=2 步。
- 同目录其余版本：`v1.0-5090.json`（已对齐 083）、`v1.0-4090.json`（4090 备选机，steps12/refine_off，本轮未动）、`无后缀.json`（clips=1 旧版，本轮未动）。

### OOM / 马赛克根因（对照 M2 判据）
1. **旁路手动链整帧一次前向**：#81 关 → 6+2 配方不命中，只吃手动 widget；Self-Lift 从 0.55 重加噪重绘，激活高于 6+2 同曲线续采。
2. **放行门 / 驻留门口径不一致**：预算估算驻留目标 13.4GB 放行整帧；实测重驻留后 resident 压到 10.7GB、free 10.5GB、留给驻留 4.54GB < 6.5GB 整块门槛，走 29% 常驻 + 逐层流式，首步激活冲到 23.65GB OOM。
3. **B 兜底翻 6 块两支都被挡**：#84 空间分块总开关=False（右支 `_sp_tile_on and ...` 不成立）；又非 wholeframe 档（左支 `_wf_fallback` 不成立）→ 9225 翻块条件不满足，整帧硬跑，无二次兜底。
4. **马赛克**：二采 OOM 失败 → 超幅回退一采 latent 60×34 直解码，bicubic 放大到 1920×1088，面部偏软/条纹（M2 几何判据：真二采应为 120×68）。
5. 二采前 free 20.92GB 本身健康（A 残留清理已生效），爆点在整帧激活 + 驻留/兜底口径，不在 DiT 权重。

### 对齐动作（实例对齐基准，不改后端档位定义；备份 `.bak_align083_20261214`）
- `v1.0.json` 四槽回填 5090 基准：
  - #65 `render_pipeline` → `BSAI 6+2 High/Low-Noise Split Sampling (beta 8-step split at 6, 3D latent upscale)`
  - #67 `refine_sampler` → `euler`（不 inherit）
  - #79 `first_pass_pipeline` → `Single-pass seamless (recommended)`（跟随主档，不再 Full-res 6-step 接管）
  - #81 `render_pipeline_enable` → `True`（解锁配方链）
- 复核：#04 steps=6、#26 refine_on=True、#28 refine_steps=2、#80 second_pass=inherit、#84/#85 分块=False，均与基准一致；全槽 diff 仅剩 #10 分镜脚本（各片自有）、#86/#87 字幕（sync/asr，不影响画质与 OOM）。
- 节点链排查：图内无独立 SelfLift/Avatar 二采采样器残留，仅工厂节点 + FinalDecode + Unload + 共用 KSampler/SigmaShift（与 5090 同构）。

### 验收观察点（下次重启加载 8181 看日志，不主动渲染）
1. 不再出现 `配方旁路 pipeline=(none)`；应命中 6+2 档（同一条 8 步 beta 曲线在 step6 切开，二采吃后半段低噪 σ，非重加噪重绘）。
2. 二采采样器 `euler`（非 lms）；整帧驻留不足时由 6+2 wholeframe 路径 B 兜底自动翻 6 块 overlap128。
3. 成片 decode 几何 120×68（真二采），不回退 60×34 拉伸；成品 latent std 整体 1.06–1.08 / 通道 0.82–0.83 / 低通 0.55–0.62；码率 20–21Mbps。
4. 若对齐后整帧仍 OOM：再补后端 B 兜底放宽（手动/旁路 global 档整帧驻留不足也翻块，不再只依赖 #84 / wholeframe 判定）——本轮未改后端，待验收后定。

### 不得动的边界
- 时间分块全局屏蔽不恢复；空间分块仅 OOM 兜底；各预设档定位互不重复（实例对齐 ≠ 改档位定义）；模型权重不放 C 盘；推送 GitHub 前先本地验证 + 用户验收；临时探针脚本用完即删。

---

## 第十节 · 段首糊：二采 2× 高清锚点断链修复（v2.161，2026-12-14 晚，待手动渲染验收，未推 GitHub）

### 一句话
588 高清替换把切片轴序写错（`[:, -1:]` 误切通道维，24 通道被压成 1、时间维没裁尾帧），叠加 prev_video 缓存块用了未定义的 `clip_index`（NameError），导致二采 keyframe 拿不到上一段二采 2× 高清尾 latent，段首 kf 仍是一采 1× latent trilinear 放大块 → 段首几帧低频发糊、段内逐帧变柔。

### 证据链（8181 日志 + manifest 三方印证）
- 日志 `v2.160 prev_video 缓存失败: name 'clip_index' is not defined`（缓存块作用域循环索引变量实为 `i`，下游 23644/23672/23747 均 `clip_index=i`）。
- 日志 8 块全部 `v14.588 kf 高清替换形状不匹配, 保留原块: (1,1,87,34,60) vs (1,24,1,34,60)` / `(1,24,7,34,60)`：通道 1 vs 24、时间 87 vs 1/7 双不匹配。
- 链缓存 manifest 实读 video = `1×24×87×68×120`（24 通道、2× 68×120 高清），即 prev_video 原始就是正确的 video，异常形状是替换侧切片/对齐写错轴造成的，不是取错成员。
- 成片抽帧 lapvar：首帧 690 → 尾帧 425（−38%），段内逐帧变柔；人物面部糊、边缘软，无马赛克条纹。

### 修复落点（extender.py，备份 `backup\extender.py.bak_pre_kffix_20261214`）
1. **缓存块（约 23401–23425）**：显式 `unbind()` 解包 AV NestedTensor 取 video 成员 `parts[0]`；`clip_index` → `i`；`at_clip` 正确写入；**保留整段 T 帧**——段头锁 2× 源（`_ff_head_lock_rows_2x`）需取末尾 hrows 行，二采 kf 替换侧再自行取尾帧，缓存侧不裁时间维。
2. **588 替换对齐（约 9447–9473）**：按 `(B,C,T,H,W)` 逐维对齐——通道（源/目标同为 24；源被压成 1 时广播复制兜底）、时间（多帧先取尾帧，目标 Tk>1 沿 T 复制尾帧锚点）、空间（trilinear 到目标 H×W）；维度对齐后再做形状相等校验。
3. **8182 bat 对齐**：补 `KF_MAX=1 / KF_DROP=0 / KF_HIRES=1 / REFINE_HEAD_LOCK_EXTRA=0 / HEAD_LOCK_EXTRA=0`（8181/8183 原本已有；8182 缺 KF_HIRES=1、KF_MAX=1，代码默认分别为关、不限块）。备份 `*.bat.bak_pre_kffix_20261214`。未把 5090 整帧策略（6P2/REFINE_WHOLEFRAME/RESERVE）强加给 4090 备选机。
4. **一采锁 mask 与缓存分支互斥重构（约 23411–23555，备份 `backup\extender.py.bak_pre_lockbranch_20261214`）**：#27 修缓存时把 prev_video 写入挂在 `if _tail_v is not None:` 主分支，原一采段头锁 mask 注入整块落在 `else:`（`_tail_v` 为 None 才进）——正常路径缓存成功即跳过锁 mask → 一采 `noise_mask` 从未写回 → 二采 `_os_head_rows=0`，10029 段头锁不落地。重构为并列：`_tail_v` 非 None 时先写缓存、再把上段尾 latent 锁进本段头部（noise_mask 锁 keep）；为 None 两者都跳过，同时消除 else 内 `_tail_v.shape` 的 None 解引用。
   - **链路闭环**：主循环写回 `latent["noise_mask"]` → 23683 同一 dict 传入 `_sample_h3` → 8134 读该 mask 数 `_os_head_rows` → 10029 二采用 `_ff_head_lock_rows_2x` 取 2× 高清源锁行并写二采 mask。
   - **修复前基线（8181 日志实证）**：三段诊断全"段头锁 0 行"；`v2.160 prev_video 已缓存` 命中 clip1/2/3；`v14.188 分镜衔接: clip[N] 头部…` 与 `v14.240 检测到一采段头锁 N 行` 零出现，与互斥判断完全吻合。

### 验收观察点（重启 8181 加载新代码后看日志，不主动渲染）
1. 出现 `v2.160 prev_video 已缓存 shape=(1,24,T,68,120) clip=i`，无 NameError。
2. 出现 `v14.588 二采 keyframe 用上一段 2x 高清尾 latent 替换 (index=…, shape=…)`，不再打印"形状不匹配"。
3. 出现 `v14.188 分镜衔接: clip[N] 头部…噪声从上一段尾latent延续 …noise_mask 分镜凸形锁keep`（一采锁 mask 已写回）；紧接 `v14.240 二采段头锁: 检测到一采段头锁 N 行` 与 `v14.240 非分块二采段头锁 keep: 段头 N 行锁定为上一段 2x 尾 latent`。
4. 二采 `kf=1`（≥1）；成片 clip2 首帧 lapvar 回到 clip1 尾帧量级，段内不再逐帧变柔；人物面部/边缘锐利度回到 M2 基准。

### 未决 / 边界
- DynamicVRAM 逐层流式下 delegate 未驻留，KJNodes 低显存补丁 + Sol-Attn 稀疏两条本次【不生效】（显存门控保守：free 20.7GB、模型 15.6GB、驻留后余量<6.5GB 回退流式）。本轮未改驻留策略，待段首糊验收后再评估是否放宽门控。
- ~~缓存块 else 分支引用 `_tail_v.shape`（None 解引用）隐患~~：已由第 4 点互斥重构根治，else 删除，锁 mask 并入主分支，无 None 解引用。
- 本地全部改动（extender.py、三份 bat、第九节对齐的 v1.0.json、本文件）**未提交未推送**，须等用户验收合格后再推 GitHub。

---

## 第十一节 · 段首承接帧二次诊断（v4 实测，待 GPU 空闲对照定位，未改代码）

### 一句话
#29 修复后锁链路已通（一采写回 mask、二采检测 2 行并锁 2× 高清源），但承接段首帧仍比上段尾帧柔一档（lapvar 160 vs 394，低 59%）；工作流参数已对齐 083，问题定位在继承链路的 latent 降采样/重绘折损，主因待对照实验区分。

### 实测证据（V4 成片，2026-12-14 23:30/23:49，备份 `C:\BSAI\5090备份\083\2027MV一起飞\V4-1920`）
- clip1（首段，无 context/kf）整段 lapvar：f24=316.6 / f48=357.2 / f144=492.9 / f240=380.0 / 尾=394.1，锐利。
- clip2（承接段）：f0=160.2 / f1=143.1 / f2=149.3 / f4=156.9 / f6=148.3 / f12=154.5 / f24=171.0 / f48=158.0 / f144=100.0 / f240=226.7。同景别承接帧 f0=160 vs 尾帧 394（低 59%）；中段 f144=100 为新分镜构图（平滑肤色/墙面，属景别特性，非退化）。
- 承接身份/机位/场景正确，无身份重绘、无场景跳变、无马赛克；二采 latent std 健康（clip1 1.105/0.863/0.579，clip2 1.020/0.834/0.624），无 OOM。
- 083 项目 Pi-H3 20 段成品对照：尾 1056.7 / 段首 970.1（仅低 8%，无缝）——注意是另一档位（pi-H3），lapvar 绝对值不作 6+2 档目标线；6+2 档合格线以本档 clip1 尾帧 394 量级为准。
- 工作流槽位 diff：083 工厂基准 vs 084 当前 v1.0，93 槽仅 #86/#87（字幕开关）不同，画质槽全部一致。

### 链路定位（三处 latent 降采样折损 + 一处重绘区错位）
1. **一采头部锚点**：上段尾 2× latent（68×120）压到一采 1× 网格（34×60）+ 8→20% 凸形扰动注入头部（23462–23504），扰动噪声稀释上段尾细节。
2. **motion context**：上段二采高清 latent trilinear 压到一采 34×60 作条件（motion_context_ram.py 675–729，日志 `context 1920x1088 -> target 960x544`）。H3 官方 RoPE 插值机制，非 BSAI 退化。
3. **二采 kf**：上段 2× 尾 latent 先压 34×60（588 替换 9467），再由条件几何对齐放大回 68×120（11264 `_ff_fit_cond_geometry`），一次缩放开；kf 锚定 t=0 段首（v14.588 注释 9524–9528 自述段首被低分辨率锚点拖糊）。
4. **二采段头锁未覆盖可见首帧**：一采 `_n_head=6` 行（≈20.4 帧），但二采只继承 `_os_head_rows=2` 行（≈6.8 帧）；成片裁掉头 22 帧重叠后可见首帧落在二采自由重绘区，不在 2 行锁区内。锁源已是 2× 高清（v2.160），理论可放宽锁行，但历史 v14.583 有放大块教训，需实跑观察。
5. 二采两段均回退 DynamicVRAM 流式（delegate 未驻留，KJNodes/Sol-Attn 补丁不生效），属 clip1/2 共有路径，非段首独有；驻留门控放宽有 OOM 风险，未决待拍板。

### 待对照实验（GPU 空闲后在 8181 单段 clip2 跑，逐项量化 f0 lapvar）
- 单段替换机制：工作流把 clip2 置 `replace_mode=True`（其余段保留 chain 缓存 `chain_extender_2242.h3cache`），主循环 `loop_end=max(selected)+1` 只渲选中段、渲完暂停；上段尾 latent 从缓存读。不必重渲 clip1。
- 量化脚本：会话工作区 `_q7/lap.py`（PIL 灰度 + 3×3 拉普拉斯 var/std），出片后抽 f0/f1/f2/f4/f6/f24/f48 帧跑脚本；基线 V4：clip1 尾=394.1，clip2 f0=160.2（低 59%）。
- A. `BSAI_H3_REFINE_KF_DROP=1` 去二采 kf：纯 bat env、零代码改动，先跑；验证低分辨率 kf 是否段首拖糊主因。承接连续性靠一采锚点 + context + 段头锁保。
- B. 全头真锁（对照价值有限）：复核发现一采/二采锁区都落在被 trim 裁掉的 22 帧重叠区内，可见首帧（第 23 帧）本就不在锁区；放宽锁行仍被裁，保护不到可见首帧。仅在 A 无效时再评估把锁区推过 trim 边界（会冻结段首动作，风险高）。
- C. 降一采头部凸形扰动系数：`_nw=0.08+0.12*wv²` → 临时改 `0.03+0.07*wv²`，看弱扰动是否少稀释上段尾细节；实跑时临时改常量、不入库。
- 对照前必须确认 8183 已让出 GPU（24G 卡被 8183 占 ~22.7GB、util 97%，并行二采 19.5GB 必 OOM 并危及 8183，严禁并行、严禁中断 8183）。

### 未决 / 边界
- 6+2 档缺少用户认可的历史合格成片做段首 lapvar 硬基准；现以本档 clip1 尾帧 394 为参照上限。
- 二采驻留门控（free 20.8GB / delegate 19.5GB / 余量<6.5GB 回退流式）是否放宽，24G 卡有 OOM 反弹风险，须用户拍板。
- 本地改动未提交未推送；临时对照帧/脚本在会话工作区 `_q7`，验收后清理。

---

_新增里程碑请追加在下方，保持"一句话 / 达成 / 链路 / 实测 / 回退"同一结构。_
## M3 (2026-12-15) 二采 OOM 根治：整帧驻留口径统一 + 自动翻 6 块

**一句话**：整帧二采放行门补上 709k~750k token 的激活足迹，余量 <6.5GB 一律自动翻 6 块空间分块，杜绝「整帧放行 → 逐层流式 → 首步 OOM → 回退一采」的降级链。

**达成**：`extender.py` v14.199，在 v1.65 预算块 `_need_tiled` 之后新增 `_act199` 判定：
- 预估二采 tokens（当前 latent T×H×W×factor²）≥400k 且 `min(free,total) - 模型全量 < 6.5GB` → `_wf_fallback=True`，复用既有 v14.59x B 兜底（tile_count=6 / overlap=128，`_chosen2` 复位为原倍率，不降档、不回退一采）。
- 与执行侧 v14.543 delegate 门（`free - 全量 < 6.5GB` 回退流式）**同一口径**，此前后者判「不能整帧」而前者已放行，是 OOM 的直接缝。
- 单采档（refine_single_pass）、<400k tokens 小图、≥32GB 卡（激活余量够）路径完全不变。
- 强制整帧：`BSAI_H3_REFINE_WHOLEFRAME_HARD=1`（回到旧的擦线行为）。

**链路**：v1.65 `_cands` 只按「驻留目标 ≥10GB」放行整帧，未计激活；v14.543 delegate 门按 free-全量判。两者不一致 → 24GB 卡上 19.53GB int8 权重 + 709k 激活恒超 23.86GB。

**实测（8183, 2026-12-15 00:2x, 24GB/23.86GB 可用）**：
- clip0 87 帧 709,920 tok：二采前 free=20.92GB，模型 19.53GB → 激活余量 1.39GB；整帧放行 → 首步 alloc=21.78 + 申请 2.70 → free 0 OOM → 回退一采（成片 bicubic 降级）。
- clip1 92 帧 750,720 tok：free 更低反而走 6 块分块跑通，tile 1/6 = 30.6s。
- 门控数值校验：20.92/19.53 → head=1.39 → 翻块；prev3 的 22.26 → head=2.73 也翻块（此前通过属 1.3GB 擦线）；32GB 卡 head=10.47 → 仍整帧；200k tok / 单采档 → 不翻。

**回退**：删掉 `_act199` 段并把 `_wf_fallback = _wf_fallback or _act199` 还原为原行即可；改后快照 `extender.py.bak_after_v14199_20261215`，改动前最近基线 `extender.py.bak_before_AB_fix_20261214`。

## 段首重影二次诊断（2026-12-15 15:00 现状，实证待 GPU 窗口）

**用户实证**：clip1 无上段 → 完美（usr1 锐利干净）；clip2/clip3 段首人物半透明双重轮廓（usr2 裙摆、usr3 全身 + 机器人头躯干），clip3 更明显，整体偏柔泛白。

**静态复核（不依赖 GPU）**：
- 二采 kf 高清替换为**整块直换**（`extender.py` 9514 `_kl14=_cand.contiguous()`），非 alpha 权重折中 → 锚点本身不直接造半透明；重影更可能来自段头锁 2× 源接缝（`_ff_head_lock_rows_2x` 6085）或一采承接透传。
- 8 个 diff hunk 已排除：分镜头锁 0.15→0.0 真锁（基线同用）、凸形扰动 8%→20%（基线同用）。
- 唯一代码分水岭：v2.161 修复轴序 B,C,T,H,W 后高清替换真正落地（旧代码 `[:, -1:]` 误切通道维，致整块跳过）。

**对照 A 就绪**：`body_A.json`（clip1+clip2 两段 render 全开）；bat `KF_DROP=1 / KF_HIRES=1 / KF_MAX=1`；链 latent 已空。判定：日志打「二采 keyframe 全部丢弃(N 块)」；段首重影消失 → 影来自二采 kf 锚点；仍在 → 转 B 锁区推过 trim 边界 / C 降一采扰动系数。

**资源约束**：8183(PID10008) 独占 ~23.5GB，24G 卡严禁并行双 H3；8181 对照须等 8183 释放（nvidia-smi 回落）。8183 clip0 62.5MB / lapvar 827–1110，目视未崩，人物边缘略软带细彩噪，旁支待验收。

## 8183 糊片旁支定性（2026-12-15 15:3x，实证已落盘片）

**成片**：`bsai_clips\h3_clip_2242_1_1797317868.mp4`（clip0，62.50MB）、`...1797319480.mp4`（承接段，62.50MB）。两段抽帧 lapvar/std 逐位一致（1109.8 / 826.6 / 1062.9）→ 承接段复用 MP4 blob，未落新画面（待查承接段是否真重渲）。

**定性**：非满屏彩噪/马赛克，是二采细节提不起的**柔化涂抹**——面部五官丢失、机械臂/服装边缘油画涂抹。局部人物区 lapvar 1236.5 vs 干净基线 `1920X1088` clip1 同机位 567.3；基线 30.40MB、全片 lapvar 389–447、std≈20 锐利。

**根因链**：8183 这条 20 段链（clip[0..19]）前端落 **Sol-H3 Self-Lift 档**（EFFECTIVE-RECIPE `pipeline=(none)`，DIAG `SPLIT=False prog=False`，`P2 SelfLift H3 TST tau=0.2`，二采 denoise 0.45 / steps 2 / factor 2.0，一采 0.4mp 960×544）。该路径二采：
1. **跳过 566 干净估计放大**（`extender.py` 9364 条件需 `_FF_SPLIT_SIGMA_MODE or _prog_enabled`，两者皆 False）→ 3D 放大器直接看一采收尾的软骨架 latent 放大；
2. refine_denoise 0.45 低力度，二采 2 步重绘提不起细节；
3. Self-Lift TST τ=0.2 时序平滑 + 一采底图分辨率有限。

**已排除**：3D upscaler 正常加载、未退化 bislerp 插值（无 fell back 警告）；同模型链（Hybrid b25-49 int8 + DMAD lora 0.8）在 8181 6+2 Split 档出的 clip1 锐利 20.30MB，故非权重/模型损坏。

**约束**：各渲染档定位互不重复，不擅把 Self-Lift 档改成 6+2 Split 的引擎/参数；此旁支改档方向待用户拍板。

## 第十二节 · 段首糊 D 方案证伪 + 整帧/分块口径定位（2026-12-15 晚，未改代码未推）

### 一句话
D 方案（恢复二采尾帧锚点）被 MD5 逐字节比对证伪：kf 锚点在 6+2 低噪腿零作用，第八节主嫌疑推翻；新定位指向「当前链二采翻 6 块分块」vs「M2 基线片整帧直跑」的门控口径差异，待实机对照区分。

### D 方案铁证（kf 锚点零作用）
- `KF_DROP=0 / KF_HIRES=1 / KF_MAX=1` 重渲 seg1（`...2_1797334444.mp4` 21.64MB）vs 对照 A `KF_DROP=1`（`...2_1797322245.mp4` 21.64MB）：MP4 MD5 + 首 f001–f005 抽帧 MD5 **逐字节相同**；lapvar 全同 61.1 / 54.0 / 59.7 / 58.3 / 56.8，段内尾 93.9。
- 二采日志确认 D 路径全部命中：prev_video 缓存 2× 源、v14.588 高清替换 index 0/1/5/9/13/17/18、v14.162 保留 1 个 motion-context kf、v14.240 段头锁 2 行——但这些锚点未参与低噪腿采样，开关对最终 latent 零影响。
- 结论：不要再在二采 kf / 高清替换 / kf 上限链路上调段首。

### 实测承接对（lapvar，越低越糊）
- 当前链：seg0 尾 146.5 → seg1 首 61.1（**41.7%**），f002–005 54.0/59.7/58.3/56.8，段内尾 93.9。
- 基线 `1920X1088`：clip2 尾 213.3 → clip3 首 145.9（**68.4%**），f002–005 134.8/147.5/150.0/125.5，段内尾 64.8。
- 形态相反：基线段首锐度 > 段内尾帧（145.9 > 64.8）；当前链段首 < 段内尾帧（61.1 < 93.9）。目视：当前段首柔化泛白雾、人物/机械臂/地面线条发软；基线面部发丝、装甲接缝、格栅线缆锐利不蒙雾。

### 路径差异定位（整帧 vs 6 块）
- 当前链二采翻 **6 块空间分块**：v14.199 判定 余量 = min(free,total) − 模型 19.53GB = 2.79GB < 6.5GB → tile_count=6 / overlap=128，每块 ≈225,216 tokens；delegate 未驻留（DynamicVRAM 逐层流式，KJNodes/Sol-Attn 补丁不生效）。
- M2 基线片**整帧直跑** tile=1 / overlap=0：模型同为 hybrid 19.53GB，free=20.82GB，探针口径 free − 6.0 headroom = 14.82GB ≥ 6.5GB 放行；两步 709k/750k tokens 无 OOM、无 fallback，patcher dyn=False 驻留型。
- 两门口径不一致（M2 遗留待办）：执行门 v14.543 按 `free − delegate 全量 < 6.5` 退流式/翻块；预算探针 v14.587 按 `free − 模型 − 6.0 headroom ≥ 6.5` 判整帧。v14.199（6c70296，12-14 18:30）按执行门收紧 → 19.53GB 权重在 24G 卡上恒判翻块。
- 二采段头锁仅 **2 行**（= 一采 mask 连续 0.0 行数；一采 `_n_head=6` 行 ≈20.4 帧，真锁 2 行、其余 0.3→1.0 t² 渐变）；成片裁头 22 帧重叠后可见首帧落在二采自由重绘区，不在 2 行锁区内。锁源已是 prev2x 高清（v2.160），无 1× 放大块叠影。

### 甲实验实机结果（2026-12-15 20:07，已跑完，甲证伪）
- `BSAI_H3_REFINE_WHOLEFRAME_HARD=1` 跳过 v14.199 翻块，seg1 成片 `...2_1797336435.mp4` 21.72MB。AMP-PROBE `tiled_refine=False tile_count=1 overlap=0` **整帧直跑**；tokens=750,720，二采 step1 216.34s / step2 181.64s，成品 latent std=1.023，真二采几何 92×68×120，全程未 OOM（patcher 仍 dyn=True DVR 逐层流式）。
- 段首 lapvar：**61.1 / 53.9 / 56.9 / 54.0 / 59.7**，段内尾 93.0；6 块分块对照 61.1 / 54.0 / 59.7 / 58.3 / 56.8 / 93.9 —— 几乎一致。抽帧与 mp4 MD5 不同（整帧/分块上下文画面细微差别），但锐度档位相同。
- 目视整帧 f001 与分块同样柔化泛白雾、人物/机械臂线条发软，未变锐利。
- **结论：甲证伪——6 块空间分块 / 整帧上下文与激活足迹不是段首糊主因，分块 wrapper 排除。** 段首锐度不由整帧 vs 分块决定。

### 待对照实验（GPU 空闲后在 8181 单段 seg1 跑，抽 f0–f5 + 尾帧量化）
- **乙 · 锁区推过 trim 边界**：改代码把二采锁行从 2 行放宽到覆盖可见首帧（≈7 行），锁源现成 prev2x 高清。风险：段首动作被钉成上段尾帧（v14.241/v14.583 当初削锁要避免的冻结）；历史有放大块教训，需实跑观察。
- **丙 · 降一采凸形扰动**：`_nw=0.08+0.12·wv²` → 临时弱化，看少扰动是否少稀释上段尾细节；实跑临时改常量、不入库。
- （甲已完成，见上；分块非主因。）

### 乙实验实机结果（2026-12-15 20:53，已跑完，乙证伪）
- 加 env `BSAI_H3_REFINE_HEAD_LOCK_ROWS=7`（默认不改路径，仅 env 显式置位覆盖二采锁行数，上限 latent T）；日志命中 `v14.240 二采段头锁行 env 覆盖: -> 7 行`、`v14.240 非分块二采段头锁 keep: 段头 7 行锁定为上一段 2x 尾 latent`。
- seg1 成片 `...2_1797339213.mp4` / 同源导出 `...2_1797339285.mp4` 21.64MB；段首 lapvar **61.1 / 54.0 / 59.7 / 58.3 / 56.8**，段内尾 93.9 —— 与未扩锁行的对照 A 逐帧完全相同（D/甲同口径）。
- **结论：乙证伪——扩二采锁行覆盖可见首帧，对段首锐度零贡献。** 锁行在二采未把可见首帧钉成上段尾高清；锁区即便推过 trim 边界也不提升段首锐度，锁行 wrapper 排除。
- 补充：6+2 SPLIT 模式二采 sigmas 由 `_bsai_6plus2_split` 切分生成 `_b62_lo`（低噪段），**低噪腿步数被 8 步 β 曲线在 step=6 切点锁死，不走提交体 refine_steps**；本档提二采步数（D2）走不通，要改得动切分配方，属档位核心改动。

### V4 对照与代码考古（2026-12-15 晚补）
- V4（`V4-1920`，12-14 23:30，用户认可最好画质）抽帧：clip2 首 160.2/143.1/149.3/156.9、尾 292.2；clip1 首 417.4/316.6/357.2、尾 369.7。当前链：clip2 首 61.1/53.9/56.9/54.0、尾 93.0；clip1 首 60.1、尾 146.5。**注意两段景别不同（V4 远端人物+大纵深车间，当前空车间近景），lapvar 受内容影响大，跨景别只能作量级参考，不能据此判整段回归。**
- 代码考古：`backup/extender.py.bak_pre_diag_20261215`（V4 后 0:41）与当前 extender.py **仅差 6 行 DIAG 打印插桩，业务逻辑零改动**；pre_kffix(12-14 20:22)→pre_diag(0:41) 的 4 个 hunk 为 v14.199 翻块门控、kf 高清替换/丢弃/上限、一采头部锁，甲已证伪翻块、D 已证伪 kf。底模两版同为 Hybrid b25-49-int8 19.53GB。
- 结论：段首柔化**不是 V4 之后的代码回归，也不是底模/分块/kf**；剩余未单独验证杠杆：①二采 patcher 驻留 vs DVR 流式（当前 dyn=True，delegate 未常驻，KJNodes/Sol-Attn 补丁受影响；放宽门控有 OOM 风险，待拍板）；②二采低噪 2 步精修是否不足；③一采头部 1× 低清锚点经二采 2× 缩放开的结构性折损；④乙扩二采锁行覆盖可见首帧。

### Tela 管线段首清晰机制对比（2026-12-15 晚）
- **Tela 段首清晰不是承接做得好，而是绕开了 latent 承接**：工厂 `_tela_render_clip`(extender.py:7848) 只传 prompt/参考图/seed/音频，不传上段尾 latent、不传 reference_video/first/last；引擎 `tela_engine.py:390` 一采空 latent 全量生成（reference_video=None）；二采 `:447` refine_latent 输入本段一采放大 latent，`_strip_keyframes(positive)` 清掉 motion-context kf，也无上段尾锚定。
- Tela 段首细节来源：① ref2va-int4 底模 + Pika 6 步蒸馏 LoRA（lcm/Pika 固定结）；② 角色参考图 conditioning 约束身份/场景；③ 二采 euler 3 步、denoise 0.20 低重绘保构图 + TaoMate 0.75 细节 LoRA 补五官纹理；④ 原生引擎子进程自管块调度（streamed_blocks），不走 ComfyUI DVR 流式 wrapper。
- 6+2 对应相反做法：一采头部 22 帧 = 上段尾 latent×(1−_nw) + 新噪声×_nw（凸形 8→20%），mask 前 1/3 真锁，头部直接继承上段 960×544 低清草稿；二采低噪腿起点 σ=0.7207、仅 2 步、无细节 LoRA；DVR 流式 delegate 未驻留，KJNodes/Sol-Attn 补丁不生效。
- **可借鉴**：二采挂细节 LoRA、降二采重绘强度、补参考图 conditioning。**不能搬**：放弃 latent 承接改全量独立生成（丢一镜到底时序连续）、换 ref2va-int4+Pika 蒸馏谱系（串档）、整块驻留（24G OOM 实证）、原生引擎块调度（子进程内部实现）。

### 本轮改动：6+2 二采细节 LoRA + 低噪腿 σ0 压档（2026-12-15，待单段对照）
- 备份：`backup/extender.py.bak_20261215_preLoRARefine`、`pipeline_recipes.json.bak_...`、`tela_engine.py.bak_...`、`pipeline_tunable.json.bak_...`。
- 新增辅助函数 `_ff_apply_refine_detail_lora(model, tag)`：env `BSAI_H3_REFINE_DETAIL_LORA`（loras 下文件名/相对名，空=关）、`BSAI_H3_REFINE_DETAIL_LORA_STRENGTH`（默认 0.45）。用 `comfy.sd.load_lora_for_models(model, None, lora, strength, 0, meta)` 叠加；路径先 `folder_paths.get_full_path`，兜底按 basename/归一化斜杠匹配（兼容中文子目录）。失败原样返回 model，不阻断渲染。
- 注入点：二采 model 初始化后、delegate clone 前（仅 `_FF_SPLIT_SIGMA_MODE` 6+2 档触发）；delegate 走 `clone()` 复制 patches（model_patcher.py:450-451），tiled 包装在外层，LoRA 内层生效。一采采样已在前序完成，叠加只作用二采。
- σ0 压档：`_bsai_6plus2_split` 低噪腿生成后，env `BSAI_H3_6P2_REFINE_SIGMA0`（空=保持切点 0.7207）；设目标 σ 则整条低噪腿按 orig0→0 比例缩到 target0→0，步数/曲线形状不变。主路径 refine_sigmas 与 fallback `_sigmas(bsai6plus2_low)` 都经此函数，压档两条路径都生效。
- 实验脚本 `_q7\_start8181_lora.ps1`：第一跑 LoRA-only（σ0 留空分离变量）；段首细节仍不足再叠加 σ0=0.55 温和档。注意 σ0 压太低会残留一采半噪，须单段对照段首 f0–f5 + 尾帧 lapvar。
- 待跑：Tela 后端(PID 11908)结束、GPU 回落、无残留 main.py 后，重启 8181 加载新代码；重渲前手清承接段 decoded blob（render_sig 不含新 env/LoRA/σ0）。

### 撤二采 6 块自动兜底、恢复整帧默认（2026-12-15 晚，待手动单段验收）
- 触发事实：烂片 `h3_clip_2242_1_1797346422.mp4` 51.15MB，日志二采 6 块（tile_count=6/overlap=128，每块 ~12240/212976 tokens）；二采前 alloc=2.67GB/free=19.73GB，v14.199 判激活余量 0.90GB<6.5GB → 翻 6 块。
- 基线对照（里程碑快照 `logs/milestone_8181_refine_wholeframe_20261214.log`，12-14 17:33）：好片二采**整帧** `tiled_refine=False/tile_count=1`，709,920 tokens，ModelPatcherDynamic，Sol-Attn 稀疏健康区，无 OOM、无 fallback、无分块；二采前 alloc=0.06/reserved=1.69/free=20.82。
- 分块考古：6c70296（12-14 18:30）把判定从旧版「仅前端显式 `spatial_tile_enable=ON` 才分块」改成 wholeframe 档预算不足也自动翻 6 块；v14.199（12-15 本地未提交）再加激活余量口径。基线 clip1–4（17:33–18:24）早于 6c70296，是整帧。
- 改动（备份 `backup/extender.py.bak_20261215_preAutotileDisable`，py_compile 通过）：新增 env `BSAI_H3_REFINE_AUTOTILE_FALLBACK`（**默认 0=恢复 6c70296 前旧默认**）。9301 第一支 `_wf_fallback`（v14.59x B 兜底）与 9335 第二支（v14.199 `_act199`）都纳入该 env 门控；默认 0 时整帧档整帧硬跑，不被预算/激活余量自动翻块，仅前端显式 `spatial_tile_enable=ON`（`_sp_tile_on`）才走空间分块。env=1 保留旧 6 块兜底。
- 注意：`BSAI_H3_REFINE_STRICT_WHOLEFRAME` 在代码中未被读取（失效 env），本次未改其语义；`BSAI_H3_REFINE_WHOLEFRAME_HARD=1` 仍只关 _act199 一支，与新开关并存不冲突。
- 风险提示：24G 卡整帧 709k tokens 余量极紧；基线成功口径是二采前 free≈20.8/alloc≈0.06。重启后端清残留后整帧余量回到基线量级再跑；若整帧首步 OOM，走 v1.92 fallback 回退一采（bicubic 拉伸），不会崩进程。
- bat 已写入 `set BSAI_H3_REFINE_AUTOTILE_FALLBACK=0`（`BSAI-Python3.13.12+pytorch2.11+Cu130-8181.bat`，STRICT_WHOLEFRAME 行后；备份 `backup/BSAI-8181.bat.bak_20261215_preAutotileEnv`，GBK 编码校验 0 替换符）。
- 待跑：用户手动重启 8181、手动参数单段；重渲前手清承接段 decoded blob（render_sig 不含新 env/分块门控）。

### 6+2 段首承接帧柔化治理：sol-attn 首尾帧窗口 + Anti-Burn 续接 LoRA（2026-12-16，待手动单段验收）
- 现象：clip2 起每段段首几帧相对上段尾帧锐度下降/柔化，后面恢复；clip0 首段无此问题。实测本次 clip=1 段首 lapvar 154–170 / std 12.4–13.8，基线同段 142–186 / 11.9–14.6；clip0 尾帧 190.7 vs 基线尾帧 376.5。
- 调研结论（官方 Comfy 指南 / ComfyWiki）：① 续接片挂 H3-Anti-Burn LoRA（续接片段面部/纹理烧片对症，0.5 起）；② sol-attn start/end 窗口保护首尾帧（官方 start 0.4 / end 0.9，原 start 0.2 / end 1.0 收尾步骤仍稀疏）；③ 二采 denoise/σ0 官方 0.1–0.5 保构图（0.45 标准双采已实证烂片，不反向走）；④ INT8 量化伪影 bf16 不可行；⑤ 重叠帧平均根因已排除（段头锁 prev2x 高清源，无插值放大）。
- 改动 A（工作流 JSON，备份 `backup/workflow_5090手动参数.json.bak_20261216_preHeadFix`）：084 期 5090 手动参数 JSON 节点 2067 BlockSparseAttention，start_percent 0.2→0.4、end_percent 1.0→0.9；widgets_values 与 widgets_values_named 双写；128 节点 / 101 链 / 39 组 / seed_widgets 校验通过。生效链：2242←2073←2072←2068←2067←2147。
- 改动 B（后端 extender.py，备份 `backup/extender.py.bak_20261216_preHeadFix`，py_compile exit 0）：10243 二采细节 LoRA 调用点加 chain-only 判断——env `BSAI_H3_REFINE_DETAIL_LORA_CHAIN_ONLY`（默认 1=仅 clip≥1 挂，首段跳过）；LoRA 文件 env `BSAI_H3_REFINE_DETAIL_LORA`，强度 env `BSAI_H3_REFINE_DETAIL_LORA_STRENGTH`。
- 权重：`h3_antiburn_universal_v1.safetensors`（HF Imagineer13/H3-Anti-Burn-LoRA，310,168,728B / 295.8MB，416 张量全 diffusion_model.* 前缀 BF16，lora_A/B 成对），落 G 盘 loras 根（C 盘 loras 软链指向 G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\ComfyUI\models\loras），folder_paths 已扫描命中（135 loras）。
- bat（备份 `backup/BSAI-8181.bat.bak_20261216_preHeadFix`，GBK）：6P2_CLEAN_UPSCALE 行后插入 `BSAI_H3_REFINE_DETAIL_LORA=h3_antiburn_universal_v1.safetensors`、`..._STRENGTH=0.5`、`..._CHAIN_ONLY=1`。
- 待跑：重启 8181 加载新代码/工作流，手动参数单段；抽承接段段首 f0–f5 + 尾帧 lapvar 对照基线 1920X1088；若段首仍柔再评估 σ0 温和压档（不碰 0.45 方向）。验收合格前不提交不推 GitHub。

#### 2026-12-16 凌晨实跑复测（链 prompt 0bb35835，seg0/seg1 落盘）
- seg1 承接段（h3_clip_2242_2_1797358919.mp4，25.81MB/288 帧）段首 lapvar：f0=170.2 / f1=157.5 / f2=160.3 / f3=161.8 / f4=166.7 / f5=154.5 / f9=154.0 / f19=164.0 / f48=151.7 / 尾帧190.7；基线同段（1797241894）f0=186.5 / f1=167.4 / f2=170.1 / f3=165.3 / f4=176.5 / f5=153.4 / f9=150.7 / f19=142.5 / f48=137.8 / 尾帧213.3。目视本轮段首无双重轮廓/半透明叠影（对照 usr2/usr3 重影实例），锐度整体低约 9%，段中 f19/f48 反超基线。
- **Anti-Burn LoRA 0.5 实证无效**：旧片（1797354462，无 LoRA）vs 本轮（LoRA 0.5）段首 lapvar 逐项差 <0.2（170.1/170.2、157.7/157.5、160.5/160.3、… 尾帧 190.7/190.7）。与官方口径「LoRA 合并进 8 位模型会削弱效果」一致；int8 hybrid 底模上该 LoRA 增益可忽略，暂不调强度。
- **锁行偏少偏差**：公式 trim=39→11 行、trim=22→6 行（23501 `((trim-5)//17)*5+2` 再 -1），但二采 noise_mask 头部连续 mask=0 实测只认到 **2 行**（8199–8203）；锁源已是 v2.160 上段 2x 高清尾 latent（6144），非 1x 放大块。待核一采 mask 为何只写 2 行。
- **方案 A sol-attn 窗口未进 DVR 路径**：14.543 备注 delegate 未驻留走 DynamicVRAM 逐层流式时，delegate 补丁 / Sol-Attn 键本次不生效，实际注意力由 DVR model 决定；14.587 读到 override=function 仅代表键在 options，不代表 DVR 前向调用。
- **低噪腿加密回归已定位并修复**：根因是**用户级环境变量 `BSAI_H3_6P2_LOW_EXTRA=0` 残留**（非代码 bug），覆盖代码默认 2，加密分支被跳过；已删用户级该变量，bat/启动器显式写回 `=2`。修复后低噪腿 2→4 步 σ=[0.7207,0.6152,0.3604,0.1055,0.0]（v14.547 加密打印正常）。
- **加密 4 步对段首锐度零增益（证伪）**：4 步版（1797365671，25.81MB）段首 lapvar 170.2/157.5/160.3/161.8/154.5/154.0/164.0/151.7/66.7/尾190.7，与 2 步版（1797358919）逐项重合；成品 latent 1.043/0.853/0.626。低噪腿步数不是段首柔化差异源，加密仅恢复代码默认行为，不构成段首杠杆。
- **阻塞**：seg2 二采 tokens=913,920（112 帧 latent）超代码基准 873k 病态线，step2 GPU 99% 满算 36min+ 不收敛；seg1 750,720 正常 390s/步。病态 kernel 占满 24G GPU，承接后续单段对照。
- Tela 对照：底模 `H3/Tela/tela-minimax-h3-ref2va-int4.safetensors`（10.97GB，env `BSAI_TELA_CHECKPOINT` 覆盖；C 盘 junction 到 G 盘实体）；Tela 原生低重绘续接段首细节饱满，6+2 二采 σ0=0.7207 高起点 + 低噪腿 2 步头部细化不足，是段首偏柔的采样侧根因。
- 已证伪杠杆汇总：细节 LoRA（Anti-Burn 0.5）、低噪腿步数（2 vs 4 逐帧重合）、KF 尾帧锚点（MD5 逐字节相同）、二采扩锁行覆盖可见首帧（lapvar 零贡献）、空间 6 块分块、ε 同源、**σ0 压档 0.72→0.55（逐项差 <0.3，零增益）**；sol-attn 窗口在 DVR 流式路径不生效。
- **σ0=0.55 压档实证（证伪）**：新片 `h3_clip_2242_2_1797368247.mp4` 25.82MB/289 帧，低噪腿 σ=[0.55,0.4695,0.275,0.0805,0.0]；段首 lapvar 170.1/157.7/160.5/161.9/154.6/154.2/163.9/151.7/66.7/尾190.7，与 0.72 版（1797365671）逐项重合，压档未保回一采细节，也未残留半噪。采样侧 σ 起点不是段首柔化差异源。
- **TaoMate 3step 细节 LoRA 实证（证伪）**：新片 `h3_clip_2242_2_1797370576.mp4` 25.81MB/289 帧，二采叠加 `TaoMate-H3-3step-ComfyUI.safetensors` 0.45（624 张量 `diffusion_model.blocks.*` 全 51 blocks，路径 `H3\H3加速\TaoMate\`，挂载日志命中）；段首 lapvar 170.2/157.5/160.3/161.8/154.5/154.0/164.0/151.7/66.7/尾190.7，与无 LoRA 0.72 版**逐项完全重合**；成品 latent 1.040/0.849/0.618（无 LoRA 1.043/0.853/0.626）。TaoMate 本是 Tela 引擎二采（低重绘 σ0.20 + TaoMate 0.75）配套，在 6+2 高噪腿（σ0.7207）+ int8 hybrid 底模上零增益。**二采侧两类细节 LoRA（Anti-Burn、TaoMate）均实证无效**。
- **二采侧杠杆闭环（全部证伪）**：细节 LoRA（Anti-Burn 0.5 / TaoMate 3step 0.45）、低噪腿步数（2 vs 4）、KF 尾帧锚点（MD5 逐字节相同）、二采扩锁行覆盖可见首帧、空间 6 块分块、ε 同源、σ0 压档 0.72→0.55；驻留被 24G 物理锁死。段首柔化改不动，根因落在一采 1× 低清头部几何经二采 2× 放大的结构性折损（见下条机理），二采采样/补丁层无可调空间。
- 剩余结构性方向（须用户拍板，不在二采采样层）：① 一采 1× 低清头部几何经二采 2× 放大的结构性折损——提高一采分辨率（960×544→更高）或换 pruned 小模型让权重整块驻留，均受 24G 显存约束，有 OOM 反弹风险；② 一采头部凸形扰动 8→20% / mask 渐变口径（历史踩坑：压扰动→锁死糊块，改 mask→跳变，勿盲改）。注意 task#24 有意 KF_DROP=0 恢复尾帧锚点，勿改回 1。
- 待核：一采 noise_mask 头部连续 0.0 行只认到 2 行的口径已查明（只数严格 0.0 行，渐变段 >0 不计，见 8199–8203），非 bug。
- 残留现象定性：早期 usr2/usr3 半透明双重轮廓叠影当前链路已不复现（帧 0 轮廓干净）；残留仅段首帧 0–3 较上段尾帧略柔（lapvar 复现基线 -9%，段中 f19/f48 反超基线），疑似一采 1× 低清头部几何经二采 2× 放大的结构性折损，采样杠杆可补空间有限。

#### 2026-12-16 凌晨续：σ0 压档 + V4 反证 + 同片落差比
- **同片尾帧→首帧落差比（lapvar）**：基线 clip1 tail=376.5 → clip2 f01=186.5（49.5%）；本轮 clip1 tail=421.4 → clip2 f01=170.1（40.4%）。两条链段首高频都腰斩，本轮多回落约 9pp；尾帧 lapvar 受动作/纹理密集度影响，不宜直接当清晰度基准。
- **V4 最佳画质反证 lapvar 不可作柔化判据**：V4-1920 `h3_clip_2242_2_1797263346.mp4`（用户判定完美）clip2 首帧 lapvar=160.2 / f1=143.1 / f2=149.3 / f3=146.0 / f5=140.5 / f9=139.3 / f19=150.2 / f48=158.0 / tail=292.2 —— 首帧 160.2 比本轮 170.1 还低 6%，目视段首观感与本轮接近（女性腿/机甲躯干/坐地角色同样略柔）。**lapvar 绝对值受构图边缘分布强烈影响，跨片比 -9% 不能定性为柔化缺陷**。
- **本轮成品 latent 三件套**：σ0=0.55 新片 `h3_clip_2242_2_1797368247.mp4` 25.82MB/289 帧，整体 std=1.046 / 通道内 0.844 / 4×4 低通 0.619（基线 1.078/0.834/0.553；上一轮 0.72 版 1.043/0.853/0.626）。整体略低、低通在健康上沿（SOP 健康 0.55–0.62），未达崩坏线（低通<0.48）。二采 ε 白性 std=1.000 邻差 1.414 健康；几何真二采 120×68 未回退一采 60×34。
- **机理闭环（代码核对）**：一采头部锚点 _src 是上段二采 2× 尾 latent 经 trilinear 压到 1×（960×544）几何（23557–23579），细节先折损；再混凸形 8%→20% 噪声（23619–23629）；一采 6 步 euler denoise 1.0 在 1× 采样，可见首帧自由演化；二采 3D latent 放大 2× 到 1920、低噪腿续采。段首柔化主要来自这条 1× 低清几何折损链，采样侧 σ/步数/LoRA/KF/锁行都改不动。
- **UltraViCo 调研（arXiv 2511.20123，评估后不采纳）**：外推质量退化根因定为 attention dispersion——超训练窗口新 token 稀释已学注意力；training-free 对超窗口 token 正 logits 乘恒定衰减 α=0.9（负 logits 不压），把注意力集中回窗口内上下文，需改 FA3/SageAttention online-softmax logits。**在本机分段续渲构架下无作用对象**：每段独立采样，上段尾帧作为首帧锚点条件注入头部，并不在同一条 attention token 序列里；段首新段 attend 的是同段后续 token + 注入锚点，不存在 UltraViCo 要衰减的"超窗口历史 token 对"。且 UltraViCo 针对单次长序列 2×→4× 外推，本机是分段独立续渲，问题属一采 1× 头部几何折损（空间分辨率/条件注入），非 attention 分散。社区共识另一条：首帧锚点必须高分辨率干净，起点糊则整段糊——与本机 1× 折损链一致。
- **驻留方向被 24G 物理锁死**：v14.543 门控 free 20.8GB − delegate 19.5GB = 1.3GB < 6.5GB 余量 → 回退 DVR 流式；整块驻留需 free≥26GB，24G 物理不可行（注释记录 resident 16.2GB 后 LoRA 220MB 分配即 OOM）。基线片同为 DVR 流式、delegate 未驻留，Sol-Attn/KJNodes 补丁不生效是 24G 硬约束的必然结果，非配置错误。
- **方向②「二采头部高清锚点」链路审计（2026-12-16，代码逐段核对）**：
  - 链路：上段二采 2× 尾 latent 缓存 `_FF_SEAM_CACHE["prev_video"]`（23543，blob 已存 68×120 二采几何，seg0 T=87 / seg1 T=97）→ 新一采头部锚点 `_src` trilinear 压到 34×60（23557–23579，一采折损点）→ 一采 6 步自由演化 → 二采 3D/bislerp 放大回 68×120 成 samples 底图（9487–9501）→ 头部锁行 `_ff_head_lock_rows_2x` 从 prev_video 取尾行高清源替换（v2.160，10163/11788）→ KF_HIRES 把 conditioning 锚点换成 prev_video（9552–9595）。
  - 基线同口径实证：里程碑日志 `milestone_8181_refine_wholeframe_20261214.log` 基线片 709k 同为 DVR-on、ModelPatcherDynamic dyn=True、逐层流式、delegate 未整驻留、Sol-Attn 分组稀疏不生效，成品 1.078/0.834/0.553。**驻留不是段首差异变量**。
  - 本机分镜模式（one_shot=off，cut_guard=auto 未启用）：头部不能强锁上段旧场景（会重影/冻结，见 23482–23488 历史）；扩锁行覆盖可见首帧 ROWS=7 历史实机零增益。
  - 独立未修折损点（低优先）：KF_HIRES 高清源先 trilinear 对齐到 `_kl14.shape`（34×60）再由 9596 resize 到 68×120，高清在 34×60 压了一道；但 KF 通道在 6+2 低噪腿已证 MD5 逐字节相同（零作用），修此不构成对症根治。
  - **结论**：方向②地基已在（v2.160 锁行高清源 + KF_HIRES），剩余变体（头部底图高清源扩帧 / KF 跳过 34×60 压缩）与历史已证伪的锁行/KF 属同一批 latent 通道；在 σ0=0.72 高噪腿（头部加噪 72%，底图内容被噪声淹没）+ 分镜模式（头部不可强锁）下增益预期≈0。架构级修复只剩提高一采分辨率（960×544→更高），受 24G 显存硬约束、有 OOM 反弹风险，须拍板。

#### 2026-12-16 提一采分辨率显存预算测算（不渲染）
- **实测锚点（8181 基线日志）**：底模 hybrid int8 19.53GB（流式换页，非全驻留）；上限 23.86GB。二采前 free 20.82GB；步中 alloc=0.81GB、reserved 峰值≈21.03GB → 非权重（激活/KV/workspace）≈1.50GB，安全垫≈2.83GB。整帧放行门槛：激活余量 min(free,total)−模型全量 ≥ 6.5GB；tokens≥400k 且余量<6.5 → 转 6 块兜底（9326–9332）。workspace 表：倍率 1.0→0.8 / 1.5→0.9 / 2.0→1.1GB（9337）。基线二采 709,920 tok（T=87）/ 791,520（T=97），在 1.1M Sol gate（_REFINE_MAX_SOL_TOKENS）下沿。历史 8183 OOM：709k tok 余量 1.39GB，首步 alloc 21.78 + 申请 2.70 → OOM。
- **路线甲（保成片 1920×1088，降二采倍率，一采提分辨率；二采 latent 回到 120×68）**：
  | 一采像素 | 一采lat | 二采倍率 | 二采lat | 二采tok(T=97) | 合计估 | 垫 |
  |---|---|---|---|---|---|---|
  | 960×544（基线） | 60×34 | 2.00 | 120×68 | 791,520 | 21.08 | 2.78 |
  | 1024×576 | 64×36 | 1.88 | 120×68 | 791,520 | 21.09 | 2.77 |
  | 1152×648 | 72×40 | 1.67 | 120×66 | 768,240 | 21.10 | 2.76 |
  | 1280×720 | 80×45 | 1.50 | 120×68 | 791,520 | 20.94 | 2.92 |
  二采 tokens 与基线持平，增量在一采（一采 tok 198k→349k，1280×720 档）。合计均 ≤21.1GB，垫 2.76–2.92GB。**相对可行的路线**；但整帧余量先天 <6.5GB 门槛，当前靠 AUTOTILE_FALLBACK=0 流式擦线，一采激活增量是新变量。
- **路线乙（保二采倍率 2.0×，成片随一采升分辨率；二采 tokens 平方涨）**：
  | 一采像素 | 二采lat | 成片≈ | 二采tok | 倍率 | 合计估 | 垫 |
  |---|---|---|---|---|---|---|
  | 1024×576 | 128×72 | 2048×1152 | 893,952 | 1.26× | 21.13 | 2.73 |
  | 1152×648 | 144×80 | 2304×1280 | 1,117,440 | 1.57× | 21.26 | 2.60 |
  | 1280×720 | 160×90 | 2560×1440 | 1,396,800 | 1.97× | 21.42 | 2.44 |
  二采 tokens 近 2×，1.12M/1.40M 顶破 1.1M Sol gate；整帧首步激活峰值大概率 OOM。**OOM 风险高，不建议在 24G 上走**。
- **测算口径局限**：非权重为线性近似，未含 KV cache 随 token×层、层间激活峰值、TE/VAE 瞬态、Sol-Attn workspace 非线性暴涨；真实峰值高于表内估算。24G + 19.53 底模整帧余量先天仅 ~2.8GB，提分辨率后是否 OOM 只能单段实跑验证。一采分辨率槽位：工作流 node 2242（BSAIH3FilmFactory）第 2/3 widget = 960/544；**二采倍率 `_r_factor` 直接取 widget `refine_upscale_factor`（8987），不随一采像素自适应**——走路线甲保 1920×1088 时，必须手动同步把二采倍率降到 ≈1.5（1280×720 档），否则倍率仍 2.0 成片自动升分辨率（滑入路线乙）。`_ff_director_refine_factor`/`_ff_refine_factor_for_budget` 仅用于 manifest 声明与预算预览（20743/20880），不在二采采样入口。

#### 2026-12-16 工作流落地：一采 1344×768 + 二采倍率 1.4（路线甲）
- **工作流**：`OneDrive\...\BSAI第084期\...v1.0-5090手动参数.json`，备份 `.bak_20261216_1344x768`。node 2242：width=1344、height=768、refine_upscale_factor=1.4；断开 2168/2169(Get_宽/高)→2242 的 width/height 连线，改由节点 widget 直接给值（内置 ResolutionSelector 只有比例+MP，给不出精确 1344×768）。226 ResolutionSelector 现悬空、无其他引用；2009 TransparentKey 是独立抠像支路，不连 2242，其 960/544 不约束采样画布。
- **几何核对（align=32，latent 步长 2，snap 向下取整）**：一采 1344×768 → latent 84×48（32 网格、/16 均整除）；二采 f=1.4 → latent 118×66 → 成片 **1888×1056**（偶数，yuv420p 可编码）。二采 tokens ≈757k（T=97，基线 791k，略降）；一采 tokens ≈96.7k（T=24，基线 49k，翻倍——主要显存增量在一采）。
- **后端覆盖核对**：默认 `Sol-H3 Self-Lift Dual-Pass (default)` 档 `_director_fast_active=False`（20693 分辨率接管不命中），一采画布用 widget 值；one_shot=off（分镜模式），20880 的 180k 预算倍率降级不命中，二采倍率保留 widget 1.4；refine_upscale_factor 输入无连线、纯 widget。
- **缓存兼容性**：旧 manifest first=960×544 / refine=2 / out=1920×1088，与新一采几何（84×48）不兼容；seg0 尾 latent 60×34 与新一采 84×48 形状不符，**不能只续 seg1+，须整条链从 seg0 重跑（清旧缓存）**才能验证段首高清锚点。
- **风险**：一采 tokens 翻倍是线性近似，未含 KV/激活峰值；24G 上仍有 OOM 反弹可能，须单段实跑验证。本轮未改 extender.py 量产代码、未提交未推 GitHub。
- **踩坑（2026-12-16）**：只改 2242 `widgets_values[1]/[2]` 不够——前端 runtime 初始化（extender.js 8691–8692）`manualWidth = properties.h3_manual_width || widget.width`，**properties 优先于 widget**；旧 `h3_manual_width/height=960/544` 在加载时被 syncResolutionMirror（manual 模式 1427）回写覆盖 widget，界面一采仍显示 960×544。修复必须同步改 `properties.h3_manual_width=1344 / h3_manual_height=768`。clips_json/refs_json 内无残留旧分辨率（已正则核对 960/544/resolved/manual_width/first_pass 均 0 次）。
- **变量链路**：226 ResolutionSelector→Set_宽/高(2166/2167)→Get_宽/高(2168/2169)→2242；Set/Get 靠标题变量名匹配、不靠物理连线。api_graph 提交时仅当 2242 口 link 指向 GetNode 才把源替换成 226 输出；断 Get→2242 物理连线后，2242 宽高走 widget。226 的 MP=0.5 预览在 manual 模式不被读。

### 未决 / 边界
- 驻留门控是否放宽、整帧量产在 24G 卡上是否可行，有 OOM 反弹风险，须用户拍板；底模 hybrid 19.53 与基线片相同，非段首糊主因。
- 8182/8183 进程不动；24G 卡严禁并行双 H3；本地改动未提交未推 GitHub，验收合格后再推。

## Mx · 2026-12-16 · PrefixStream 方案对照评估（未实施）

**来源**：B 站 BV1hqU3z4EJ3；仓库 knoic/ComfyUI-MiniMaxH3-PrefixStream（MIT，326★），另附 amao2001/ganloss-latent-space workflow。

**PrefixStream 三件事 → 对我们段首模糊的对症度**：
1. **组合 Latent 连续解码（对症"解码侧冷启动"）**：Clip Bin Lineage Decode（整链/区间拼 latent 后单次连续视频 VAE 解码）+ Context AV VAE Decode（单段解码前自动拼完整上段 latent，连续解码再裁上文帧）。README 归因：H3 因果 3D 视频 VAE 每段从零缓存起，段首缺历史上下文→偏软/色温偏移，逐段独立解码产生周期性接缝。**我们现状已核实**：`extender.py` 2751 `v=_load_segment_video(...); video=vae.decode(v)`，逐段独立冷启动，未带上段 latent 合并解码——这一环我们目前确实缺。
2. **上段 39f 前缀接力 + 原生双流 mask**：我们已有等价机制（尾帧锚点 KF_HIRES、头部锁行高清源、motion context 尾巴 latent 引导、noise_mask）。增量有限；锚点/二采侧杠杆此前逐项实证零增益。
3. **树状故事板 / 中段分叉 / 切镜新场景**：纯创作交互，与段首画质无关。

**关键边界（避免重蹈二采零增益）**：
- 此前闭环主因在**采样侧**——一采头部锚点 1× 低清几何折损链（上段二采 2× 尾 latent → trilinear 压到 1× → 混凸形噪声 → 一采 6 步自由演化）；连续解码治的是**解码侧**冷启动，两条线不互相替代，提一采分辨率（1344×768）主线不受影响。
- README"连续解码解决大部分劣化"是其自身环境结论；在我们 6+2 档是否成立，**必须先做判别实验**：同一 clip 保存 latent，分别单段独立 decode vs 拼上段 latent 合并 decode，逐帧对比段首锐度/色温/重影，不得假定有效。

**分期方案（成本递增，先验证后复刻）**：
- **步 1（最小可验证改造，优先）**：不动采样、不动现有档，在现有 6+2 出片解码前加一个"上下文合并解码"开关——本段 decode 前把上段完整 video latent 沿时间维拼到前面，连续 decode 后裁上文帧再落盘；可回退。先单段对照量化。
- **步 2（整套新管线，仅步 1 验证有效后再议）**：把 PrefixStream 作为独立新渲染管线接入（Continuation Config/Applier + Context/Lineage Decode + ClipBin 树谱）。须先评估 24G 显存（两段 latent 合并解码、整链连续解码）及与现有链缓存/锚点/二采体系的兼容层。
- 本机当前未装该插件；未改 extender.py 量产代码，未提交未推 GitHub。

## Mx · 2026-12-16 · 二采被内容闸门丢弃 · 取证与同源 ε 接线（v14.593）

**现象**：Sol-H3 Self-Lift 默认双采档，clip=0 二采 2 步跑完，latent 数值健康（整体 std=0.481 / 通道内 0.259 / 4×4 低通 0.154，成品 std=0.478），但内容闸门低通余弦 **0.802 < 0.85**，整块丢弃、回退一采放大 128×72，本段交付 pure upscale。

**证据对照（关键）**：CHANGELOG 880 行同类默认档（一采 8 步 960×544、二采 4 步）健康二采闸门余弦 **0.994 保留**。0.802 相对 0.994 明显偏低，**闸门拦对（二采确有结构偏离）的概率高于阈值误判**；在拿到被弃二采片离线对比前，不调低 0.85（那等于关掉"不得换画面"兜底）。

**本轮已落地（可回退，未渲染验证）**：
1. **默认档同源 ε 接线（v14.593）**：else 分支（extender.py 10137 附近）把 const_add_noise 那份 `_r_noise` 同时挂到 `_r_noise_same`，供整帧采样路径 v14.544 复用；对齐 6+2 分支 v14.532 的同源做法。此前加噪底图用 seed+1 的 ε、采样器又独立 prepare_noise(seed) 生成第二份异源 ε，两份叠加。注：同源 vs 异源此前作为二采侧杠杆单项对照过、对段首糊零增益，本项属噪声一致性缺口修复，不是闸门漂移主因。
2. **闸门丢弃留片取证开关（v14.593，默认关）**：env `BSAI_H3_REFINE_GATEDUMP=1` 时，丢弃分支把被弃二采 video latent、一采放大快照、余弦/阈值/形状落盘 `%TEMP%/h3refgate/gate_*.pt`，供离线判定"真换画面"还是"细节重写拉低低通余弦"。阈值/口径标定必须先有正常 + 被弃两组样本。

**几何出入澄清（清单④）**：本次被弃 clip=0 跑的是**旧链缓存残留**——manifest first_pass 1376×768、declared_refine_factor 1.5、成片 2048×1152、二采 latent 72×128（一采 48×86）；并非 1344×768 / f1.4 新档（一采应为 84×48）。48×86 来自旧 1376×768，倍率 1.5 来自旧 manifest/旧参数，新档 f1.4 未被本次运行采用。**重跑须整条链从 seg0 清缓存**，不能只续 seg1+。

**待办（未决）**：
- 开 `BSAI_H3_REFINE_GATEDUMP=1` 跑一段，取被弃二采片离线对比；若属细节重写而非换画面，再校准 0.85 阈值或低通/抽帧/通道均值口径。
- 二采漂移候选环境：DynamicVRAM 逐层流式、delegate 未驻留（KJNodes 补丁/Sol-Attn override 本次不生效）、2 步低噪腿 σ0=0.4381；这些杠杆此前对段首糊零增益，是否影响闸门余弦须结合留片样本判断。
- 静态校验：py_compile OK；`check_refine_no_redraw.py` 闸门核心断言（快照/4×4 低通/余弦/阈值/回退/告警/音频锁）全绿。3 条 FAIL（denoise 夹取/入口分支定位）为改动前基线既有漂移，备份复跑同样 3 条，与本轮无关。

**实测复核（整条链清缓存后重跑 CLIP1，2026-12-16 下午）**：
- 配方：一采 6 步 euler beta；二采 enable=True / 2 步 / denoise 0.45 / σ0=0.4381 / σ表[0.4381,0.2047,0.0] / factor 1.5 / global 整帧；时间分块屏蔽生效（tile_count=1、整段 801,792、时间分块 0 帧/段）；DynamicVRAM 逐层流式、delegate 未驻留。
- 二采 latent 健康自检：成品 std=0.536；整体 std=0.530、通道内 0.357、4×4 低通 std=0.190（数值健康，非噪崩）。
- **闸门复现**：余弦 **0.811 < 0.85**（旧记录 0.802），判定重绘成别的画面，丢弃二采、回退一采放大 128×72。留片落盘 `%TEMP%/h3refgate/gate_c0_1797402192.pt`，shape=(1,24,8,72,128)，含 refine/base/cos/threshold/shape。
- **同源 ε 接线已在日志验证生效**：整帧路径 v14.544 取到 `_r_noise_same`，日志"复用 v14.532 生成的 ε"，未回退 prepare_noise；双噪声叠加缺口已补。但闸门仍判低相似度，说明同源 ε 不是本次余弦偏低主因。
- 待离线分析留片：区分"真换画面"vs"细节重写拉低低通余弦"；需另取一份健康二采样本（基线 0.994）对照低通/抽帧/通道均值口径，不凭 0.811 单点下调阈值。

**离线口径分析（probe_gate3，纯 CPU 留片复算，同一被弃样本）**：现闸门聚合 = 抽 8 帧 → 4×4 低通 → 逐通道空间余弦 → 24 通道 × 8 帧算术平均。多口径对照：

| 聚合口径 | 余弦 |
|---|---|
| 现口径（算术平均） | 0.8113 |
| 帧中位数 | 0.8338 |
| 通道中位数 | 0.8469 |
| 全矩阵中位数 | 0.8717 |
| 每帧截尾去最差 2 通道 | 0.8331 |
| 按 base 通道能量加权 | 0.8482 |
| z-score 标准化后算术平均 | 0.8637 |
| z-score 后通道中位 | 0.8569 |

- 现口径 0.811 是所有口径里最低之一；换中位数/加权/z-score 升到 0.834–0.872，多数 ≥0.85。偏离集中在 ch4(0.500)/ch8(0.505)/ch0(0.587) 与末帧(0.633)；最差通道 base_std 并不低（非纯噪声通道），等权平均把它们等权算进来拉低整体。
- 初步指向：**闸门聚合口径偏脆弱**（少数通道/末帧绑架均值），未必是二采真换画面；但视觉定性未做前不改量产代码、不放松 0.85 兜底。待 GPU 空闲后旁路闸门跑一道对照，二采保留出片肉眼确认画面是否一致，再定修聚合口径还是查采样漂移。
- 本地改动未提交未推 GitHub，验收合格后再推。

**对照轮实测（旁路闸门 CONTENT_MIN=0 重跑 CLIP1，2026-12-16 傍晚）**：
- 二采保留出片 `ComfyUI\temp\_clippv_2242_0_ab02831b.mp4`（2048×1152 / 294f / 62.57MB），闸门 cos=0.807（与被弃样本 0.811 同档，配方稳定偏低）。
- **肉眼定性（同帧 f24/f100/f240 对照）**：一采放大版清晰可辨（街道/招牌/白衣白裙白靴/面部正常）；二采保留版整段崩成彩噪团块、人物轮廓碎裂、暗部淹没在彩噪里。量化 lapvar：一采放大 242.7/207.4/162.5，二采保留 54.9/76.2/70.1（二采高频被压平）。
- **判定：闸门 0.807 拦的是一张真崩图，不是误杀**；此前"聚合口径脆弱/可能误杀"的假设被出片否定——二采重绘本身把清晰画面破坏了。
- **根因定位（待修复重跑验证）**：整帧二采 `_r_guider.sample` 的 noise 参数误用同源真实 ε（extender.py 11848 `_r_noise_seed=_same_n` → 11863 传入）。CONST 底图已由 `_ff_const_add_noise` 用 ε 混合到 σ0；samplers.py 1004 `noise_scaling(sigmas[0], noise, latent)` 又把传入 noise 叠加一次 → 二次加噪、过噪起点，2 步低噪腿去不干净 → 残留彩噪/糊片。分块路径 11818 传 `prepare_empty_noise`（DisableNoise 口径），是正确对照。
- **修复方向**：整帧 sample 的 noise 改回 `prepare_empty_noise`，与分块路径对齐；CONST 加噪底图的 ε 仍由 `_r_noise`（10142）提供，不进 sample noise 参数。改后须重跑 CLIP1 验证：出片恢复清晰、闸门余弦回到健康区间（≥0.95）。
- 待排除叠加因素：denoise 0.45 / 2 步 / σ0=0.4381 / DynamicVRAM 流式 / delegate 未驻留；若空噪声修复后仍崩，再逐项查。

**Motion Context 插件对照调研（2026-12-16，只改不渲染）**：
- 来源：B站 BV1bDCDzpE4Z，对应仓库 `NikoDemon80/ComfyUI-H3-Motion-Context`。机制：上一段尾段直接从 latent 切片（零 h264 decode/VAE encode 往返）；masked hold 把尾帧写进本段 latent 头部、noise_mask=0 锁死不重绘不耗 token；音频同样锁到上一段真实结尾；Geiru drop 丢上一段最后 17 帧（5 个 1,4,4,4,4 周期步）规避退化尾帧/收尾动作带入下段；level_match 粗网格（12 格）逐区域 gain 平滑对齐接缝首帧亮度颜色；Trim 裁头部携带帧。
- 本机管线覆盖度对照：
  | 插件机制 | 本机现状 | 覆盖 |
  | --- | --- | --- |
  | latent 切片零往返 | `_FF_SEAM_CACHE["prev_video"]` 存上一段二采 video latent（NestedTensor parts[0]，half），段头锁 narrow 尾 hrows 行写入 | ✅ |
  | masked hold 写 latent + mask=0 锁帧 | 段头锁 keep 区 noise_mask=0，一采/二采均不二次重绘（v14.240/v2.160） | ✅ |
  | 音频尾段锁定 | 音频 noise_mask=0 锁 + `_audio_seam_tail`/declick/gain 匹配 | ✅ |
  | Trim 裁头部携带帧 | trim_frames=22 解码裁头部 + 音频对应裁 | ✅ |
  | 接缝溶解平滑 | `_oneshoot_dissolve_current_head` 4 帧三角窗 | ✅ |
  | 亮度/颜色匹配 | `_photometric_match_segment` 全局 gamma/gain/contrast + 首 3 帧局部偏移（单一全局系数） | △ 有，口径偏全局 |
  | Geiru drop 17 帧 | 无 | ❌ 缺口 |
  | 逐区域粗网格 level_match | 无（现全局系数） | △ 可补强 |
- **对症边界**：插件全部机制在承接层/接缝后处理层，治"接缝连续性"（承接帧重绘漂移、往返色漂、接缝亮度/动作僵硬、音频接缝）；**不治段首几帧模糊/柔化/碎裂**——后者根因是一采低清几何折损（见 #45 1344×768 改造待验收），采样分辨率/几何不由承接机制提升。
- 缺口评估：① Geiru drop 耦合段长/trim/token 网格（17 帧=5 步 vs 本机 22 帧=7 步），风险高，且对症"接缝后动作僵硬"，与当前模糊主因不符，不默认塞入预设1；② 逐区域 level_match 是纯像素域后处理、风险低，但同样不治模糊，仅补强接缝局部亮度一致性。
- 结论：插件核心承接/锁帧机制本机已等价具备；不直接改预设1采样/配方。是否落 level_match 逐区域增强、或加 Geiru drop 实验开关，待用户拍板。本地未提交未推 GitHub。

### 2026-12-16 落地：新档「BSAI level_match」逐区域接缝对齐（v14.595，只改不渲染，待验收）

- **用户拍板**：段首模糊继续走 #45 分辨率线验收；插件只搬第 1 项 level_match 逐区域亮度/颜色对齐，作为接缝后处理增强；**不动预设1**，新建独立渲染管线档。一采/二采参数沿用预设1（6+2 Split beta：一采 6 步高噪 + 二采 2 步低噪，x2.0 3D latent 放大，euler，shift 12/3，denoise 1.0），唯一增量 = 成片接缝追加逐区域 level_match。Geiru drop 不纳入。
- **规范名**：英文 `BSAI level_match`；中文内部值 `BSAI level_match 逐区域接缝对齐`；前端标签 `BSAI Level-Match (Seam Align)`；色带 `#6ee7b7/#059669`。
- **链路改动**：
  - `extender.py`：枚举 list 追加；EN2ZH 映射；模块全局 `_FF_SEAM_LEVEL_MATCH`（每轮 extend 复位）；分支条件并入 6+2 元组 `elif _rp_mode in ("BSAI6+2高低噪采样", "BSAI level_match 逐区域接缝对齐")`，复用同一 6+2 采样块（参数零双份漂移），仅 level_match 档置后端全局 + ram 句柄 `SEAM_LEVEL_MATCH=True`；`from . import motion_context_ram as _mc_ram` 模块句柄透传（避免名字导入绑定旧值）。
  - `motion_context_ram.py`：模块开关 `SEAM_LEVEL_MATCH=False`；常量 `_LEVEL_MATCH_CELLS=12`、`_LEVEL_MATCH_GAIN_RANGE=(0.8,1.25)`；新函数 `_level_match_segment(prev, curr, tail_n=4, head_n=64)`——参考=上段尾 4 帧平均帧，12 格粗网格逐通道 gain=ref/frame，3×3 均值平滑（edge replicate），clip[0.8,1.25]，双线性放回原分辨率逐像素乘；就地分块（8 帧/块）写回，窗口外不重写；不改画面/动作。
  - `motion_context_disk.py`：`_correct_current_segment` 在全局光度匹配之后、4 帧三角窗溶解之前，经 `getattr(_mc_ram, "SEAM_LEVEL_MATCH", False)` 读实时开关，True 时对本段头窗追加 `_level_match_segment`；其余档位 False，行为与此前完全一致。
  - `pipeline_recipes.json`：同名条目复制预设1 widgets（steps 6 / refine_steps 2 / refine_enable true / refine_denoise 0.7207 / refine_upscale_factor 2.0 / euler / bsai6plus2_high / shift 12/3），顶层 `seam_level_match:true`（非采样键，不在 `_FF_USER_KEYS` 落盘集合，不被回填误伤）。
  - `web/extender.js`：cycle / cycleLabels / tints 三表末位各加 1 条；cycleAliases + ALIAS_CANON 两处别名各加 1 条；OPTIONS 白名单数组加 1 条。
  - `tools/check_pipeline_recipes.py`：新增 level_match 档判据（枚举/映射/复用 6+2/标志置位/复位/ram 函数与常量/disk 接入/recipe widgets）；分支定位辅助兼容 `==` 与 `in (...)`；放宽历史脱节的豁免/采样器/末位/count 判据以如实匹配现状。
- **本地验证（未渲染、未碰 8181 进程、纯 CPU/静态）**：
  - 三后端文件 `py_compile` 通过；`node --check extender.js` 通过；自检 `check_pipeline_recipes.py` 全部 PASS（EXIT=0）。
  - 前端三表等长 54=54=54；英文键出现 4 次（cycle/别名值/OPTIONS/别名值），中文别名 2 次；新档末位序号标签/色带对齐。
  - level_match 函数 CPU 单元探针：形状/dtype 保持（fp32 与 fp16）、无 NaN、值∈[0,1]；亮段头部被拉向参考方向（均值 0.616→0.493，介于参考 0.350 与原值之间）；网格 gain clamp 后∈[0.8,0.991]；非暗像素逐像素乘子在界内。探针用完即删。
- **边界与待办**：level_match 只改接缝电平一致性，不治段首模糊/柔化（仍归 #45 分辨率线）；未做真实出片对照，待 GPU 空闲、用户验收后再提交/推 GitHub。本轮未恢复时间分块，未改画布朝向，未动当前 8181 用户另跑工作流。



### 2026-12-16 落地：分镜脚本「[段N]」格式 + 制作表整块剔除（v14.596 / 前端 v2.197，只改不渲染，待验收）

- **来源脚本**：`OneDrive\2025AI-完美工作流\Comfyui-BSAI\BSAI一镜到底\H3一镜到底对口型MV分镜_ace_music_flash_00004.txt`（13 段 / 149.16s ACE Music 歌曲）。它用行首 `[段N]：场景-动作（【演唱中】·人声0:00.1起）` 作段标记，旧解析只认 `[分镜N]` / `[Shot N]` / `===== prompt_NN =====` → 整篇落进全局提示词，卡片零自动分配。
- **新增格式（version 3）**：`h3SplitSource` 行首锚定 `[段N]` / `【段N】`（含 `Segment N` / `Seg N`）作切点；`parseStoryboard` 一段一卡，时长取段内最后一个 `A-B秒` 区间末值（`0-3/3-6/6-9/9-12` → 12；尾段 `4-5.1` → 5.1），显式「本段时长 N 秒」优先。段正文（含标题行）即卡片 prompt，与原格式同口径，不改一字。
- **卡片名自动分配**：`h3SegmentName` 取标题行场景名（去行首冒号 / 去人声括号 / 截 30 字）；`h3ApplySegmentName` 只补空位，用户手改过的名字永不覆盖；五个同步点（源文本实时 / 统一刷新 / 上游轮询新建卡 / 上游轮询已有卡 / onConfigure）全部接入。
- **制作表整块剔除**：`h3StripAuxSections` 按标题关键词（`总表` / `管线参数` / `人声分布` / `运镜与接缝`）删整节，替掉 v14.409 对 `[卡点总表]` 的单条硬编码。理由同 v14.284 `_one_shot_demulti_shot`：13 行机位表 + 13 行人声表留在全局提示词里，H3 会当成"本段内要走完的镜头序列"，在一段 12 秒里自己切场。`[整体风格]` / `[一镜到底总纲]` / `[角色档案]` / `[道具档案]` 保留。
- **一镜到底×歌曲不再吃掉脚本自带分段**：`one_shot_mode` + `lip_audio` + `one_shot_clip_duration>0` 时后端原本一律按目标时长均分重写卡片——本脚本把该值留在 15 就会把 13 段压成 10 段、段↔场景↔人声位置全错。新增 `_os_fit` 守卫：卡片总时长≈歌曲（±2% 或 ±0.35s）、每段≤目标时长 2 倍、且各段时长不均一（默认全 15.0 的巧合对齐仍照旧均分）时保留脚本原时长，日志打印 `脚本自带分段已与歌曲对齐 … 不按 15s 均分`。
- **后端口径收口**：`_H3_STORYBOARD_MARKER_RE` / `_H3_STORYBOARD_MARKER_NUM_RE` 两个模块常量，供 `prompt_source` 全局/分镜切点、`@图N` 标签重建（段数==卡片数时）、一镜到底扁平化"新分镜重置"三处共用；`prompt_source` 端口 tooltip 同步。段标记必须后接数字，`[段间 Motion Context]` / `[段末交接]` 不会被误判。
- **新增常驻自检**：`tools/check_storyboard_formats.py` —— 把解析层四个函数原样切出来在 node 里跑 41 条断言（切点/段数/时长/卡片名/制作表剔除/`[段间…]` 不误判/markdown 标题/三套旧格式回归），纯静态、不加载 torch。分镜解析失败是"静默零卡片"级故障，此前只能靠肉眼发现，现在一条命令兜住。
- **未做 / 边界**：真实出片未跑（按需用户验收后再渲）；未恢复时间分块；未改画布朝向；未动其他档位参数。本地未提交、未推 GitHub。

### 2026-12-16 续：预览看板 + 官方六段解析层同步认「[段N]」（v2.197-b，只改不渲染，待验收）

- **触发点**：画布上 `[A] MiniMax H3 Official Ref Prompt Preview Board`（`A_MiniMaxH3StoryboardViewer`）对同一份 13 段脚本显示 `1 shot prompt(s) · 149.16s total` / `Full prompt 3592 frames · over 15s limit` —— 主节点已分段、看板没有，是"看板看不到卡片"而不是渲染错。
- **看板（`web/js/storyboard_ref.js`）**：`SEGMENT_BLOCK_RE` + `splitSegmentBlocks` / `segmentBlockSeconds` / `segmentBlockScene` / `parseSegmentBlockClips`；`parseStoryboard` 在无 `prompt_N` 标记时先认 `[段N]`、再回退 `[分镜N]`。label = `[段N] 场景名`，时长区间末值，`overLimit` 按 15s，资产按 `@图N` 汇总；状态条加 `· [段N] one-shot segment format`；`recommendedDurationSeconds` 认小数（`5.1 seconds`）。
- **看板全局卡剔制作表**：`stripAuxSections`（关键词 `总表` / `管线参数` / `人声分布` / `运镜与接缝`，与 `extender.js` 同口径）——看板显示的全局提示词与实际下发一致，本例 3479 → 1168 字。
- **官方六段层（`official_prompt.py`）**：`_convert_segment_block_format` 为每段生成六段结构 prompt，`[Recommended duration]` 按段（12 / 5.1），`<Subject N>` 依 `[角色档案]` 顺序映射，`@图N` → `<Picture N>`；排在 `prompt_N` 幂等短路之后、`[分镜N]` 之前，legacy 逐字不变。
- **时长节点（`node.py`）**：同套转换 + `_strip_aux_sections`。必须剔：`[H3 管线参数]` 的"视频 148.25 秒与音频 149.16 秒"会被 `_max_duration_seconds` 当单段时长，读到 149.16s 直接撞 15s 上限；另补 `_PROMPT_MARKER_LINE_RE` 幂等短路，防二次转换把全局前缀再拼一层（段数翻倍）。
- **实测**：看板 13 卡 / `149.100s` / `over 0`，label `[段1] 雪夜赛博街区-起步` … `[段13] 雪夜赛博街区-尾帧`，首卡资产 `images:1/2/4`，全局卡 1168 字；官方层 13 段 `149.1s`、六段齐全、无 `@图`/`[段N]` 残留；`node.py` `segment_count=13`、clip1 `12.0@0`、clip13 `5.1@144`。
- **自检**：`tools/check_storyboard_formats.py` 41 → 71 条断言（新增看板段落切片执行 + Python 两层 importlib 直测）；`check_frontend_guard.py` 全绿。
- **改完要重启**：py 两处 → 重启 ComfyUI；js 两处 → 浏览器 Ctrl+F5 硬刷。未提交、未推 GitHub、未渲染。
- **维护备忘**：以后再加/改分镜格式，按 [docs/备忘-分镜格式升级必改两处-两个节点同步-20261216.md](./docs/备忘-分镜格式升级必改两处-两个节点同步-20261216.md) 的清单走——主节点前端、预览看板前端、extender.py、official_prompt.py、Duration 节点、自检脚本、文档共 7 处；缺一处就会出现「看板把整篇当一个 shot 且不报错」。

### 2026-12-18 落地：真一镜版 13 段脚本全链路支持（v2.199，只改不渲染，待验收）

- **来源脚本**：`chats\2026-12-16\new-chat-4\H3一镜到底对口型MV分镜_真一镜版_ace_music_flash_00004.txt`（13 段 / 149.1 秒，赛博贺岁工坊中庭，双人合唱）。与 12-16 那版的差别只在两处：制作表叫 `[行走路线总表]`、场景名统一 `赛博贺岁工坊中庭-` 前缀；段标记 `[段N]` 和 12 秒 / 5.1 秒时间窗没变。
- **四层实测**（`tools/check_storyboard_script.py` 一条命令跑完）：主节点 version=3 / 切点 3279 / 全局 1371 字 / 13 张卡；看板 13 卡、`12×12 + 5.1`、`over 0`；官方六段层 13 个 `prompt_N`、六段齐全、`[Recommended duration]` 12/5.1、`@图N` → `<Picture N>`；Duration 节点 `segment_count=13`、clip13 `5.1@144` → 124 帧。三张制作表全部剔除、四类档案全部保留。
- **补的一处保险**：制作表关键词表加 `行走路线`（`H3_AUX_SECTION_KEYS` / `AUX_SECTION_KEYS` / `_AUX_SECTION_RE` 三处同口径）。原表 `[行走路线总表]` 靠「总表」二字被剔，若下版把标题简写成 `[行走路线]`（或 `[行走路线图]`），整张 13 行机位表会漏进每段提示词——H3 会把它当"本段内要走完的镜头序列"，在一段 12 秒里自己切场，且不报错。
- **新增常驻工具**：`tools/check_storyboard_script.py <脚本文件>`。四层各跑一遍，逐段打印卡片名 / 时长 / 起点 / 对齐帧数，末行判定 `=== 四层一致，卡片自动分配可用 ===` 或逐条列出对不上的地方。以后换脚本先跑这一条，不用打开画布猜。
- **自检**：`check_storyboard_formats.py` 71 → 102 条（新增 `[v3b]` 常驻样例：13 段 + `[行走路线总表]` + 5.1 尾段；以及 `[行走路线]` 简写剔除）；`py_compile` 四文件 + `check_frontend_guard.py` 全绿。
- **未做 / 边界**：真实出片未跑（用户验收后再渲）；未动 8181/8183 进程；未恢复时间分块；未改画布朝向。本地未提交、未推 GitHub。
- **另一处口径差**（只记录，没改）：G 盘的 `G:\BSAI-Workspace\Comfyui_BSAI` 里这份插件停在 12-13，四层全都不认 `[段N]`——同一份 13 段脚本在那里是「整篇一张卡 + 看板 1 shot · 149.16s over limit」。要用得先做一次整套同步（extender.py 已含 12-17 的残差预测块缓存，需连 `bsai_h3_pred_cache.py` / `pipeline_recipes.json` 一起走）。



### 2026-12-18 真机复现收口：卡片名跟脚本刷新（v2.200，只改不渲染，待验收）

- **怎么找到的真问题**：v2.199 的四层静态校验全绿但用户报「还是不支持」。改用无头 Chrome + CDP 连正在跑的 8181 实例做真机复现（不是静态推演），才量到运行时才有的三处：卡片名不跟脚本刷新、补卡链依赖 rAF 会停在第一批 6 张、新版前端没有 `window.comfyAPI` 导致上游同步空转。
- **改法**：`_autoName` 记账让自动名可刷新（手改名仍不覆盖）；补卡起点改用真实 DOM 卡数 + 600ms 看门狗（不依赖 rAF）；图对象与 api 增加节点自带 `.graph` / `window.api` / 动态 import 兜底。
- **实测**：打开工作流 13 卡 13 名全对；追加 `[段14]` 立刻 14 卡并自动命名；整篇替换成 2 段则 13→2 卡且名字变 `新场景甲`/`新场景乙`。
- **边界**：只改前端 extender.js；未渲染、未提交、未推 GitHub；未动 8181/8183 进程。

---

## M5 · 2026-12-22 · 时序消拖影进工厂（第 60 档「BSAI H3 Temporal Upscaler 4x」）

> **完美版定档见第五节**（v2.225，当天深夜真机验收 1920×1088）。一~四节是"档位接通"，第五节是"它真跑成了"。

**一句话 / In one line**：以前高速动作（甩镜/翻腾/刀剑/拳脚）被 H3 的 4 倍时间压缩平均成拖影，只能靠加步数硬顶；现在多了一个专门修「时间」而不动「分辨率」的渲染档——潜空间把高运动块沿时间轴膨胀、由时序网络重生成缺失的中间时刻，解码后再按 hold_map 收回精确 24fps，帧数与时长一根都不差。
Fast motion used to average out into smear/wash because H3's 3D VAE compresses time 4x; a new render tier now repairs *time* (dilate high-motion blocks in latent space, let De-Smear V2 regenerate the missing instants) and returns to exact 24 fps via hold_map, with frame count and duration untouched.

### 一、达成了什么 / What

- 新增第 60 档 `BSAI H3 Temporal Upscaler 4x (de-smear, 0.5MP -> 2.0x, exact 24fps)`（中文别名 `BSAI 时序4x放大 (0.5MP→2.0x 消拖影)`），与既有 59 档**定位不重叠**：它不改采样配方、不抢二采，只追加一条「时序—空间」修复链。
- 一采 **0.5MP 面积目标**（960×544 @16:9，32px 对齐）→ **标量 2.0x** = 1920×1088；画布朝向完全沿用用户设置（不注入绝对横版尺寸）。
- 步数/采样器/调度器**全部沿用用户手调参数**：手动只设一采就跑一采，二采由本档内置的「2 步蒸馏窗口重绘」承担，工厂自己的二采自动关闭。

### 二、靠什么做到 / How

- 新桥接模块 `bsai_h3_temporal_upscale.py`：`apply()` = 时序膨胀（`MiniMaxH3TemporalUpscaler` + `auto_adaptive_4x`）→ `CropMotionWindow`（`handle_blocks=1`）→ `UpscaleSchedule(distilled_2step)` → 窗口采样（BasicGuider + 空噪声 + 只重绘 mask 命中的插入 token）→ `MergeMotionWindow` 回贴 → 标量 2.0x 空间放大（TaoMate-RefVSR）→ 音频换回一采原样。
- `hold_map` 一路下传：段描述落 `temporal_hold_map`，所有 VAE 解码点（段内预览 / 成片解码 / 逐段成片 / 最终解码 N=1 与 N>1）解完取每组首帧 → 精确回到原始 24fps；`frames` 用 `len(holds)` 覆写，时长/帧数逻辑零改动。
- 位置约束：钩子插在 `_sample_h3` 段尾、**v1.74b 链几何对齐之前**——先修时序再对齐几何，否则 0.5MP latent 会被链几何拉成 2x、破坏 token 预算前提。
- 膨胀段**不做 latent 级 pair 拼接**：两段膨胀相位不同、拼起来的 T 不在 2mod5 网格上，故成片走逐段解码（代价：接缝不做 pair 校正）。

### 三、怎么验证 / Verify

```
python -m py_compile extender.py motion_context_disk.py bsai_h3_temporal_upscale.py
node --check <web/extender.js 拷成 .mjs>
python tools/check_quickbar_enum_sync.py     # SYNC OK，render_pipeline 60/60/57/60
python tools/check_pipeline_recipes.py       # 含 18 条 v2.219 断言
python tools/check_frontend_guard.py         # GUARD OK
python tools/check_plugin_env_defaults.py    # 口径表零外部注入
```

离线探针另验证：`preflight()` 真机解析两个权重通过；`sum(holds)` 恒落 17k+5 网格并与 latent T 反推帧数一致（73→294 帧、124→498 帧）。

**注意**：`check_refine_no_redraw.py`（4 项）与 `check_one_shot_route_rules.py`（5 项）在改动前的 HEAD 基线上同样失败（已用 HEAD 源码对照复现），与本档无关，属既有未修项。

### 四、怎么回退 / Roll back

`render_pipeline` 选回任意既有档即可（本档不写 `pipeline_recipes.json`，无配方残留）；彻底卸载则删 `bsai_h3_temporal_upscale.py`、`git checkout -- extender.py motion_context_disk.py web/extender.js tools/check_pipeline_recipes.py`，再移除 `custom_nodes/Minimax-H3-Temporal-Latent-Upscaler` 与两个权重目录。

### 五、完美版定档 · v2.225 真机验收 1920×1088（2026-12-22 当晚）

> 上面一~四节写的是"档位接通"那天；这一节记**它真正跑成完美出片**的那天 —— 中间隔了三个人为坑，每个都让成片悄悄降级却只字不报。

#### 5.1 工前四件事（用户拍板，此后不得漂移）

| 决策 | 定为 | 为什么 |
|---|---|---|
| 修复时机 | **每段渲完就地修** | 成片后整片修要把 11 段 latent 拼回一条链，膨胀相位不同（每段独立 hold 相位），拼起来 T 不在 `2mod5` 网格上 |
| 空间档位 | **2.0x = 1920×1088**，一采 0.5MP(960×544) | 0.5 × 2.0 = 1.0 ≈ 1080p 像素量；一采再高则时序膨胀的 token 预算爆 24GB |
| OpenRegenerate 2K Refiner LoRA | **不装** | 非必须：本档二采由内置 2 步蒸馏窗口重绘承担，再加 Refiner 会二次重绘并把时序修好的中间帧又抹平 |
| 挂钩底裤 | **单独一档，以手动参数为底** | 不继承任何既有档的一采步数/调度；手动只设一采就跑一采，手动含一采+二采就按二采 |

#### 5.2 三个坑（都表现为"看起来跑了、其实降级了"）

1. **声明倍率漏了一处（v2.220 → v2.225）**：`extend()` 里有两处写 `manifest["output_width/height/declared_refine_factor"]`。第一处补了「档位空间倍率并入」，**第二处（后写、渲染前）没补** —— 本档工厂二采关闭 → 倍率 1.0 → 把 1920×1088 覆盖回 960×544，解码端 `_decode_single_clip_to_blob` 就照 manifest 做 bicubic 下采样。日志特征极好认：`v14.157 声明输出尺寸 ... -> 1920x1088` 之后紧跟 `输出重采样: 1920x1088 -> 960x544`。**根治**：两处同口径 + 三条自检断言（写入处 ≥2、每处都必须出现 `_FF_TEMPORAL_DECL_SCALE`、第二处必须带诊断日志）。
2. **面板手改空转（v2.222 / v2.223）**：60 档里"锁定档"旧写法是 `return cur`，而 `cur` 就是面板值 —— 告警说"已忽略"，实跑却用了面板值（全量审计约 23 档"半钉死"）。**根治**：参数覆盖三态显式化 —— `panel`（改了即生效）/ `locked`（真驳回，权威序 ①分支常量 ②档位预设 ③上次基线）/ `save`（本档：必须点 💾保存 才生效，`↺恢复预设` 回默认 6+2+2.0x），前端副标直说 `·可调 / ·锁定 / ·需💾保存`。
3. **没跑过的档等于没预设（v2.224）**：预设是"真机跑过才落盘"，60 档里只有 23 档有 → 切档后参数栏一片空白。**根治**：静态解析各档分支字面量离线预生成 **49 档参考预设**（11 档真预设原样保留），60/60 全覆盖；全部带 `display_only`，只做回填展示、**不作运行权威**（防止抽错的 scheduler 被锁成实跑值），真机跑一轮即被实跑值覆盖升级为真锁。

#### 5.3 真机一次跑片的实测账（084 期 MV，5090 Laptop 24GB，clip1）

```
一采   6 步 euler/beta denoise 1.0 @960x544   首步 109s(含权重换页) → 稳态 27s/步，6 步 ~5min
膨胀   latent (1,24,87,34,60) → (1,24,207,34,60)   294 帧 → 702 帧，平均 2.39x
       per-block dilations=[1,4,3,3,1,1,4,2,4,1,4,1,3,1,1,2,4,4]  hold 起点 [17,102,170,204,255]
Pass-2 2 步蒸馏窗口重绘   167/207 token 命中  ~106,740 AV token  2min24s
空间   标量 2.0x → latent (1,24,207,68,120)   解码 video shape=(702,1088,1920,3)   VAE 186s
收尾   hold_map 702 → 294 帧（精确 24fps）→ 成片 1920x1088 / 24fps / 12.25s / 36.5MB
       ★ 全程 0 次「输出重采样」，即没有任何一次把像素压回去
```

单段约 **13 分钟**（一采 5 + 膨胀 2.4 + Pass-2 2.4 + 解码/编码 3），11 段约 2.4 小时。显存：满血 base DiT 19.5GB 装不进 `19.6−4.0=15.6GB` 预算 → 自动退 DynamicVRAM 逐层流式（reserve 降到 2.5GB、watermark 16.1GB），全程未 OOM。

#### 5.4 验收三条判据（以后回归只看这三行）

1. 日志出现 `v2.225 第二处声明写入并入档位空间倍率 x2.00 -> 输出 1920x1088`，且**不得**出现 `输出重采样: 1920x1088 -> 960x544`
2. `chain_extender_<id>.json` 的 `output_width=1920 / output_height=1088 / declared_refine_factor=2.0`
3. `ffmpeg -i` 成片 `1920x1088, 24 fps`，且 `Duration` 与原歌段时间码一致（帧数不增不减）

改任何参数后必须删 `chain_extender_<id>*` 再跑（旧 blob 是降级那版，不删会继续复用）。

#### 5.5 边界（别指望它干的事）

- 膨胀段**不做 latent 级 pair 拼接**，成片走逐段解码 → 段间接缝不做 pair 校正
- 静态块按 1x 直通、0 额外 NFE；只有被判为高运动的块才吃 4 倍时间预算
- 时序修的是"运动被平均成拖影"，修不了"模型没生成过的东西"；一采步数低于蒸馏契约（6 步）时糊是采样问题，不是本档能救的
- 本档**不写** `pipeline_recipes.json` 的采样配方；它接管的是画布（0.5MP）、空间倍率（2.0x）与二采归属，采样旋钮仍归手动参数

---

## M4 · 2026-12-18 · 长视频 5 种续接（跨段边界从「一种」变「五种」）

**一句话 / In one line**：以前段与段之间只有「继承上一段尾 latent」这一种接法，现在边界变成可选的 5 种策略——切场整链复位、换机位只给引导、对白锁音画、无痕时画面锁死只羽化音频。
Before, one seam rule existed (carry the previous tail). Now the seam itself is a choice: chain reset for cuts, guide-only for re-angles, locked A/V for dialogue, and video-exact-plus-audio-feather for invisible joins.

### 一、五档定位 / Five boundary strategies

| 档位 | 语义 | 段头锁 | context / audio ctx |
|---|---|---|---|
| `LongVideo Inherit Chain (latent carry 22f)` | 继承链路：钉住上一段 2x 尾 latent（22 帧 = 6 行） | 22 帧 | 22 / 24 |
| `LongVideo Visual Cut (0f, chain reset)` | 视觉切换：整链复位，不承接任何上段内容 | 不锁 | 0 / 0 |
| `LongVideo Guide 22 (camera change)` | 引导 22 帧：给参考不给锁，机位可换 | 不锁 | 22 / 0 |
| `LongVideo Hard AV 39 (locked A/V seam)` | 硬衔接：39 帧（11 行 / 62 tick）画面与音频一起锁 | 39 帧 | 39 / 39 |
| `LongVideo Soft AV 39 (video exact, audio feather)` | 软衔接：画面锁死 39 帧，音频前 54 tick 锁 0、末 8 tick 半余弦羽化 | 39 帧（音频羽化） | 39 / 39 |

**为什么只有 39/90/141/192/243 能当 AV 前缀**：1 latent 行 = 3.4 帧、1 帧 = 5/3 audio tick，39 帧 → 11 行(37.4 帧) → 62 tick 正好整点；22 帧 → 6 行 → 36.7 tick 非整点，做 AV 锁会在接缝留半 tick 的爆音。所以 22 帧档只做视频引导/继承，`snap_av_frames()` 会把 22 自动抬到 39 并给出原因。

### 二、靠什么做到 / How

- 引擎 `bsai_h3_longvideo.py`：模式表 + 帧/行/tick 换算 + `override_masks()`（只改写段头那几行的 video/audio 掩码，不动其余）+ `banner()`/`env_mode()`（`BSAI_H3_LONGVIDEO_MODE` 可临时强制）。
- `extender.py` 四处门控：切场跳过 motion context、切场/引导跳过段头尾锁、切场不写「二采锁尾缓存」（`_FF_SEAM_CACHE["prev_video"]`）、掩码钩子插在 `noise_mask(_mv,_ma)` 之前。
- 采样**五档共用 6+2**（1 采 6 / 2 采 2、`bsai6plus2_high`、euler、shift 12/3、x2.0 align32、二采整帧、TST 关），与《BSAI第084期 PrefixStream 潜空间接力 V3》预设1 逐项对齐；5 档只改边界语义，不改采样与时长。

### 三、怎么验证 / Verify

```
python tools/check_long_video_boundary.py     # A 换算 / B 掩码数值 / C 接线 / D 预设1 对齐
python tools/check_pipeline_recipes.py        # 59 档配方 + 前端三表等长
python tools/check_quickbar_enum_sync.py      # 快捷条枚举 == 后端枚举
```

首版自检曾漏判一次：patcher 把枚举插到了 `optional["render_pipeline"]` 的下标括号里，AST 依然合法（隐式字符串拼接），但 widget 名被改写、下拉看不到新档。现在 C1 判据改为「必须在 `= ([...]` 那个列表范围内命中」，并由 `check_quickbar_enum_sync.py` 做运行时复核。

### 四、怎么回退 / Roll back

`docs/upgrade/H3LongVideo5_v1/apply_upgrade.py --target <插件目录> --rollback <备份zip>`；或直接解包 `_backups/BSAI-H3-Film-Factory/` 下的 pre-H3LongVideo5 快照覆盖。

---

## M6 · 2026-12-25 · 分镜脚本格式 v4「标题式」——写脚本的人换一种写法，卡片照样自动分（v2.253）

**一句话 / In one line**：分镜脚本从「插件认哪几种括号」变成「作者按 markdown 分段写就行」——`### 分镜 N：场景名【12秒】` 直接切成 N 张卡，每张卡的时长就从标题那个【12秒】里取，不用再为格式去迁就解析器。
The storyboard parser stopped being a whitelist of bracket styles and became a reader of ordinary markdown headings: one `### 分镜 N：场景名【12秒】` line yields one clip whose duration comes from the heading itself.

### 一、达成了什么 / What changed

- 新增**第 5 种**脚本格式（内部 `version=4` / `format="heading_block"`）：散文全局前缀 + N 个 `### 分镜 N：场景名【12秒】` 标题，每段一整段正文。
- 卡片自动分配：段数 = 标题数、卡片名 = 标题里 `：` 后的场景名、单段时长 = 标题 `【N秒】`。主节点、预览看板、官方六段层、Duration 节点**四层同口径**。
- 角色绑定升级：这份脚本没有 `[角色档案]`，但散文里写了 `**柳香如@图1**`。标题式分支只取名字、不编造描述，把 `@图1` 绑成 `<Subject 1>`（而不是退化成 `<Picture 1>`）。
- 旧格式（v0 无标记 / v1 `[分镜N]` / v2 `===== prompt_N =====` / v3 `[段N]`、`【段N】`、真一镜版 `[行走路线总表]` 变体）行为**逐字不变**，回归断言全部保留。

### 二、靠什么做到 / How

| 层 | 关键函数 |
| --- | --- |
| 主节点 `web/extender.js` | `h3ScanHeadingSegments`（行首锚定扫标题）、`h3HeadingDuration`、`h3HeadingName`、`h3TrimTrailingRules`、`h3BodyDurationSeconds`（v3/v4 共用时长链）；`h3SplitSource` 的 version=4 分支 + `parseStoryboard` 的 `heading_block` 分支 |
| 看板 `web/js/storyboard_ref.js` | `headingSegmentMarks` / `headingDurationSeconds` / `headingSceneName` / `trimTrailingRules` / `splitHeadingBlocks`；`parseSegmentBlockClips` 支持 `block.scene` + `block.headSec` |
| 六段层 `official_prompt.py` | `_convert_heading_segment_format`（写官方六段 + `[Recommended duration]`）、`_heading_prose_subject_defs`、`_segment_style_text` 的散文 `统一风格：` 兜底 |
| Duration `node.py` | 复制同步的 `_convert_heading_segment_format`（`[Recommended duration]: N seconds` 放在段首 = 权威单段时长） |
| 后端守卫 `extender.py` | 段标记常量加标题式备选（行首锚定）；重建 clip prompt 时段号取 `group(1) or group(2)` |

三个坑（记在 `docs/备忘-分镜格式升级必改两处-两个节点同步-20261216.md`）这次全踩到了，处理口径：
1) **时长读到总时长** —— 标题 `【12秒】` 必须排在正文之前；正文写着「共 6 个分镜，每镜 12 秒，总时长 72 秒」，先读正文就是 72s（>15s 报超限）。
2) **幂等** —— 已是 `===== prompt_N =====` 直接短路；标题式转换不会再被 `[分镜N]` 旧路径二次套壳。
3) **段标记行首锚定 + 段号是数字** —— 认标记要满足「`###` 前缀 / 数字后紧跟 `：` / 紧跟 `【N秒】`」之一，正文里随口提「分镜 1」不切段。

外加一条本格式特有的：**标题壳不进正文**（正文从标题下一行起，`[Shot 1]` 里不会出现「：场景名【12秒】」）。

### 三、怎么验证 / Verify

```
python tools/check_storyboard_formats.py            # 157 PASS / 0 FAIL + STORYBOARD FORMATS OK + VIEWER OK
python tools/check_frontend_guard.py                # GUARD OK
python tools/check_storyboard_script.py <脚本> --frames 294   # 真实脚本四层一致
```

真实脚本（6 段 / 12 秒 / 72 秒）实测：主节点 `version=4 切点=230 段数=6`、每段 12.00s、卡片名 6 个全部到位；
看板 6 卡；Duration `12s @0/12/24/36/48/60`（294 帧、合计 1764 帧）；
末行 `=== 四层一致，卡片自动分配可用 ===`。

### 四、怎么回退 / Roll back

无数据文件、无环境变量、无启动器依赖：还原 `web/extender.js`、`web/js/storyboard_ref.js`、`extender.py`、
两个 `storyboard_nodes/*` 的 `.py` 与 `tools/check_storyboard_formats.py` 即可。旧格式不受影响，回退后历史脚本照旧可跑。

### 五、边界 / Limits

- 标题式只认「分镜」这个词（`分镜 N`）；`### 段 1` 这类写法不在支持范围（要支持需再扩词表，会与 v3 的 `[段N]` 语义重叠，暂不做）。
- 散文角色绑定只取**加粗**的 `名称@图N`（`**柳香如@图1**`）；普通文本里的 `@图1` 仍按 `<Picture 1>` 处理，避免误把场景描述当角色名。
- 每段仍是单条 clip、单段 ≤ 15 秒（H3 硬限），12 段 × 12 秒这类只能靠多次渲染拼接。

---

## M7 · 2026-12-26 · 时序4X 归位：档60 守「消拖影不 abort」，干净高清由双采给出（v2.257 → v2.264）

> 接 M5。M5 记的是「时序4x 档接通并跑出 1920×1088」；本节记的是**它到底能不能出干净高清，以及查到底之后边界划在哪**。

**一句话 / In one line**：时序4x 档从此有了明确分工——它在 24GB 卡上负责「消拖影」，不负责「补细节」；「干净高清 + 消拖影」由渲染管道 `Sol-H3 Self-Lift Dual-Pass (default)` 一条路给出。档60 不再硬顶 1088p 全幅重绘，条件不成就退 0.5MP 安全档，**绝不 abort 进程**。
The temporal-4x tier now has a declared scope: on a 24 GB card it removes smear and does not manufacture detail. Clean HD plus de-smear comes from the dual-pass pipeline; the tier itself falls back to its 0.5 MP safe path instead of ever aborting the process.

### 一、达成了什么 / What

1. **把「画质差」变成了一个可算的量**：出片"发软/蜡感"不再靠感觉争，统一到 960×544 口径的 `lapvar` + FFT 高频占比（r>200），与 084 参考成片逐帧对照。
2. **档60 内部长出 HD 坍缩档**：膨胀 latent 收回 24fps 网格（87 行）→ 标量 2.0x → **在 1088p 上真采样** `distilled_3step` → 恒等 hold_map 直出 294 帧；实测 177,480 tokens，与 Pass-2 已跑通的量级同级。
3. **三级闸 + 一律软退**：`hd_collapse_max_tokens`(190K) / `hd_collapse_safe_tokens`(115K) / `hd_collapse_min_free_gb`(13.5，可切 8.0)，任一步不满足就退回本档原 0.5MP 安全档——**这一条是本次最硬的收益：以前一次 OOM 会连 kano 进程一起带走**。
4. **HD 坍缩改行窗口化重绘**（对齐教程 BV1WtmozTEMp 的 Crop / Merge Motion Window）：87 行 → 2 窗 × 52 行、重叠 17 行做线性互补融合（权重和恒 1）、段头锁只置首窗。
5. **定案边界**：24GB 上该档的天花板就是"消拖影"；干净高清走双采，两条路各自保留定位（不把档60 改成双采的参数，也不把双采改成档60 的采样结构）。

### 二、靠什么做到 / How（8 个提交的版本链）

| 版本 | 改了什么 | 为什么 / 真机证据 |
|---|---|---|
| v2.257 | 全幅采样前显存整理 + OOM 重试一次 | 1088p 全幅 422K tokens 在 24GB 上首次 abort |
| v2.258 | 预算闸 + 安全档：判据从"能不能跑"改成"预算内才跑" | 422K 必 abort，进程 exit code 3，OOM 不可捕获 |
| v2.259 | Pass-3 全幅改 token 硬闸（`max_tokens=190000`） | 不让它"试一下"，试的代价是整进程 |
| v2.260 | **HD 坍缩档**：新增 `frame_to_row()` 把帧号反解成 latent 行（87 行↔294 帧、207 行↔702 帧，行距 2~3 均值 2.39），收回 24fps 网格后再 2.0x 真采样 | 084 是 1088p 真采样出来的；本档 1088p 原本全由 RefVSR 合成 |
| v2.260-hotfix | `_plain()` 解包 dict / NestedTensor 再 `index_select` | 真渲 00:22:17 `AttributeError: 'NestedTensor' object has no attribute 'index_select'`，按设计软退、进程未崩 |
| v2.261 | 采样前丢掉放大器返回包引用 → `gc` + `soft_empty_cache` + `free_memory(门槛+0.6GB)`，门槛 9.0 → 13.5GB | 00:48:16 真渲 183,503 tokens 在 free=11.64GB 仍 abort：9GB 只是"放得下模型"，不是"放得下 183K 序列的工作区" |
| v2.263 | HD 坍缩改**行窗口化重绘**：每窗 ≤ 安全线且满足 DiT `(T-2)%5==0`，逐窗 3 步真采样后按实际重叠行线性累加 | token 量级由"一次送进 DiT 的行数"决定：整段 87 行 = 177K 装不下，52 行窗口只有 106,080，与 Pass-2 已实证的 112,953 同级 |
| v2.264 | 前置闸判据改成"能否切出 ≥22 行的窗"（`rows_win = min(rows, safe // cell)`），预算闸峰值改按每窗 tokens；让位阈值 6.0 → 9.0GB；`extender.py` 横幅升到 v2.264 并写明判据 | 真机 01:50:35 `HD 坍缩无可行采样网格（rows=87）`：网格/候选/预算三道闸仍拿整段 177,480 比安全线，**窗口化代码一行没跑** |

**结案的实测账（同一工作流、同一 clip1、同 960×544 口径取中位）**

| 跑法 | lapvar | hf(r>200) | 目检 |
|---|---|---|---|
| 档60 时序4x放大（v2.264） | 251.6 | 0.2315 | 边缘发硬、皮肤/墙面糊成蜡感，细节是 RefVSR 编的 |
| 渲染管道 Sol-H3 Self-Lift 双采 | **207.3** | **0.2366** | 发丝、墙面、金属纹理自然，无蜡感 |
| 084 参考 clip1（基准） | 210.2 | 0.2608 | — |

**根因不在窗口化写错**：走到 HD 坍缩那一步 `free=2.85GB`，让位前后 `2.86 → 2.85GB` —— 时序 4x 权重 + RefVSR + 主模型 + 运动上下文同时驻卡，根本腾不出 8GB，窗口化再正确也进不去；退 0.5MP 安全档后 1088p 细节全部由 RefVSR 补，于是蜡感。
**双采路径本身就是教程的 4x 时序**（日志实证）：`sample_shape=(1,24,87,68,120)`、183,547 tokens、2 步 127.6s/it 全过 → `vae.decode (1,24,207,68,120)` → `video shape=(702,1088,1920,3)` → `预览解码: 702 → 294 帧 (原始 24fps)`。差别只在采样结构：双采**先释放再按需重载**，峰值可控。

### 三、怎么验证 / Verify

```powershell
# 编译 + 两处副本一致性
python -m py_compile bsai_h3_temporal_upscale.py extender.py ;  # exit 0
# G 正本与 kano 检出 SHA256 前 12 位一致（本次 CD86493351E9 / 07C8A0DE2ABE，2026-12-26 复核）
```

**离线复算（不占渲染机）**：87 行 / 68×120 → `win=52`、`starts=[0,35]`、每窗 106,080 ≤ 115,000、`(52-2)%5==0`、权重和 min=max=1.0000、未覆盖行 0；网格判据 `rows_win = 115000 // 2040 = 56 ≥ 22` → 2.0x 直接可用。

**档60 真渲日志判据（缺一行即未达成）**：

```
HD 坍缩采样网格: 2x → latent 68×120（每窗约 106080 tokens ≤ 安全线 115000
HD 坍缩窗口化: 87 行 → 2 窗 × 52 行（重叠 17 行；每窗约 106080 tokens，安全线 115000）
HD 坍缩窗1/2 完成 → HD 坍缩窗2/2 完成
HD 坍缩档完成: distilled_3step @ 2x 真采样网格 × 2 窗
```

出现任一 `退回本档原安全档` → 本次未达成，按日志定位；**但进程必须活着**（这是不可退让的底线）。

**双采路径判据**：`sample_shape=(1,24,87,68,120)` / 183,547 tokens / `vae.decode (1,24,207,68,120)` / `702 → 294 帧`，出片 1920×1088 / 24fps，且无 `输出重采样`。

**画质回归口径**：缩到 960×544 取 Laplacian 方差中位 + FFT r>200 能量占比，与 084 clip1（210.2 / 0.2608）比；双采应落在 207 / 0.2366 一带，档60 退安全档必然落在 250 / 0.231 一带（蜡感来源可量化）。

### 四、怎么回退 / Roll back

| 想要 | 做法 |
|---|---|
| 回到"只消拖影、不碰 1088p" | `hd_collapse_enable=False`（等价 v2.259 的 0.5MP 安全档） |
| 只做空间放大、不做 Pass-3 重绘 | `pass3_scheduler` 置空（日志 `Pass-3 标量重绘已关闭`） |
| 只关窗口化、保留整段坍缩 | `hd_collapse_window_rows` 设成大值（≥ 总行数即单窗） |
| 单版回退 | `git revert` 对应提交（v2.263 回退 = 窗口化不生效、退回软档，不会 abort） |

档60 不写 `pipeline_recipes.json`，无配方残留；采样旋钮仍归手动参数。

### 五、边界 / Limits

- **24GB（5090 Laptop）上档60 到不了"干净高清"**：窗口化再正确也缺那 8GB free；退安全档后 1088p 细节全由 RefVSR 合成，蜡感是"编出来的"而不是"采样不足"，加步数/换放大器/换 seed 都不是解。
- 解在**采样结构**：双采先释放再按需重载，同样的 183K tokens 峰值可控；档60 的链路是"全程驻卡再重绘"，同卡同 token 下进不去。
- 档60 与双采**定位互不重叠**：档60 接管画布（0.5MP）、空间倍率（2.0x）与内置二采归属；双采是渲染管道档，参数口径各自独立，不互相改写。
- 显存更宽裕的机器（32GB+）可重开 `hd_collapse_enable=True` 吃真采样；本档适用面按 `hd_collapse_min_free_gb` 自动判定，判不过就软退。
- 时间分块仍**全局屏蔽**（`TEMPORAL_CHUNK_DISABLED=True`）；膨胀段不做 latent 级 pair 拼接，段间接缝不做 pair 校正（承 M5 口径）。
- 消拖影只修"运动被平均成拖影"，修不了"模型没生成过的东西"；一采步数低于蒸馏契约时糊是采样问题。

---

## M8 · 2026-12-26 · 局部细节修复进工厂（第 61 档「BSAI-TaoMate-RefVSR-FIX」·v2.270）

**一句话 / In one line**：电影工厂第一次能在**不重出整段**的前提下修细节——SAM3 按一句话（默认 `product`）跟住主体，只在主体那一小块潜空间低噪重画一遍再贴回，画面其余部分逐位不动。
For the first time the factory can fix detail **without re-rendering the whole segment**: SAM3 tracks the subject from one word (`product` by default), a tiny latent window is re-drawn at low noise and pasted back, and every other pixel stays bit-identical.

### 一、达成了什么 / What was achieved

- 渲染管道新增第 61 档 `BSAI-TaoMate-RefVSR-FIX (SAM3 track + low-noise region redraw)`（中英两写法都在 tunable 白名单，手动面板可调）。
- 教程（BV1kNS3zGEjq）原链路依赖 `ComfyUI-Arbor` 的 `Arbor_H3RegionRedraw`，本机没装 → **改成插件内自研等价实现** `bsai_h3_refvsr_fix.py`，只升级本插件即可用，零第三方依赖。
- 与既有档位严格分工：本档**不注入任何生成配方**（不强制 0.5MP、不注入倍率、不扳画布朝向），一采/二采/步数/采样器全归用户面板；档60 时序 4x 守「消拖影」，双采守「干净高清」，本档守「主体细节」。

### 二、靠什么做到 / How

1. `_sample_h3` 段尾钩子（时序修复块之后、链几何对齐之前）：拿到 `samples` 后**只解码一次**，长边缩到 720 做跟踪，出片仍用原分辨率 latent。
2. SAM3.1 multiplex 走 ComfyUI 原生节点语义（`SAM3_VideoTrack` 阈值 0.5 / max_objects 4 / detect_interval 1 → `SAM3_TrackToMask`），文本 cond 用 `clip.tokenize` + `encode_from_tokens_scheduled`。
3. 帧掩膜按 17 帧步长取代表帧缩到 latent 网格，外扩 24px、羽化 12px；取包围盒 +12% padding 得**空间窗口**（对齐偶数），**时间维绝不裁**。
4. `BasicGuider`(CFG 1.0) + `euler` + `sigmas=(0.5, 0.324324369430542, 0.0)` 2 步，噪声用 `prepare_noise`（**不能** `prepare_empty_noise`，否则 σ0.5 inpaint 退化成原图直通）；`TaoMate-RefVSR-1550-raw-PCA-r16` 强度 1.0 只挂 `model.clone()`。
5. 音频成员一律取本段**原始 latent** 带回（v2.271：重绘只修画面，绝不动一采原声）；一镜到底段头锁行强制 m=0，接缝锚点不重画。
6. 任一环失败（解码/跟踪/面积闸/窗口/token 预算/采样/细节闸）→ 该段按原 latent 出片并打印原因，**不中断整片**。

### 二·补 · v2.271 真机事故与修法 / v2.271 real-run incident

- 现象：084 双加速 clip1（243 帧 960×544）出片整帧彩色块、人物只剩剪影，用户判定「局部精修不仅没高清精修，反而全片马赛克模糊」。
- 根因：掩膜交给 `denoise_mask` 在 H3 的 AV `NestedTensor` 上**未生效**（等效全 1），整幅 latent 被按 σ0.5 做了 2 步部分去噪 —— 部分去噪的中间态就是"彩色块"。
- 修法：`_sample_region` 不再传掩膜；窗口正常 img2img，回来在 latent 空间 `base*(1-m)+fix*m` 手工混合；音频取原 latent；新增 `_region_std` 细节强度闸（<0.35x / >2.5x 即整段跳过）；删掉同样依赖失效掩膜的「整幅兜底」。
- 验证：桩测 `mask外逐位相等=True`、`mask内=重绘值`、被洗平的窗口被闸门拦下；`check_pipeline_recipes.py` 新增 3 条 v2.271 断言全 PASS。

### 二·补2 · v2.272 脚本内「@图N（精修）」/ inline fix-tag picking

- 写法：`@图1左手拿起@图2（精修）展示，然后放下，右手举起@图3（精修）展示` → 只有 `@图2`、`@图3` 参与本段局部修复。
- 解析 `_ff_split_fix_ref_tags()`：只摘括号标记、`@图N` 保留；认全/半角 + `【】[]〔〕<>` + 局部/修复/精调/fix。
- 实现：命中槽号取 `ref_items/ref_blocks` 子集 → 紧接着主条件再编一份 conditioning（TE 热着）→ `_FF_REFVSR_FIX_CFG["ref_conditioning"]`；`apply()` 优先用它；主采样 `positive` 不动。
- 开关 `BSAI_REFVSR_FIX_REF_TAGS=1`（默认开）；未标注/未激活回退整段条件。
- 代价：带标记段多一次 TE encode；`check_pipeline_recipes.py` 新增 5 条 v2.272 断言全 PASS。

### 二·补3 · v2.280 / v2.281 第二次真机事故：糊的不是局部修复，是二采 OOM 掉兜底

- 现象：085 期档61，17.8s 段（107 latent / 362 帧）出片 `h3_clip_2456_1_1798274039.mp4` 整帧 16px 块状马赛克。
- 根因两层：① `二采 tokens=873,120` + `mem=global` → `Refine OOM`（allocated 20.48GB / 还要 8.42GB）→ `v1.92 模型全卸重驻留` → 二采在 **一采 34×60** 上重跑 → decode 544×960 → `输出重采样 bicubic 1920×1088`；② 同轮局部修复因旧「整段 218,280 > 210,000 tokens」闸**直接跳过**，一次没修。
- 修法：`_region_windows()`（连通域拆窗，`max_windows=6`）让"修不修"按窗口判；refine OOM 兜底新增 `_fb_upscaled` → 放大过的段先试分块重绘（保 68×120）；`BSAI_H3_REFINE_GLOBAL_MAX_TOKENS`（默认 700000）给 global 二采加安全线，超线自动改分块，不再掉进拉糊兜底。
- 验证：拆窗桩测 T=107/68×120/两团掩膜 → 2 窗口（128,400 / 121,980 tokens）、噪点块被 `min_area` 过滤；`check_pipeline_recipes.py` 新增 v2.280 三条 + v2.281 两条断言全 PASS，四件自检全绿。

### 三、怎么验证 / How to verify

- 离线：`check_pipeline_recipes.py`（17 条 v2.270 + 3 条 v2.271 断言全 PASS，全表无 FAIL）、`check_quickbar_enum_sync.py` → SYNC OK、`check_plugin_env_defaults.py` → 全 PASS、`node --check web/extender.js`、`py_compile` 两个 .py。
- 权重解析实跑：`preflight()` → `SAM3=sam3.1_multiplex_fp16.safetensors (1.63GB) | LoRA=H3\TaoMate-RefVSR-1550-raw-PCA-r16.safetensors (148MB)`（G 盘模型库，经 extra_model_paths 映射）。
- SAM3 真实装载/跟踪：装载 11.3s（class=`SAM3`）、文本 cond `(1,32,1024)`、8 帧 512x288 跟踪 7.5s → `masks=(8,288,512)`（噪声帧无主体，掩膜空=符合预期）。
- 采样桩测：per-member 噪声形状正确、sigmas `[0.5,0.324324,0.0]`、影像掩膜覆盖 0.39 / 音频 max 0.00、seed 透传、sampler=`KSAMPLER`。
- 端到端：用户手动在 kano 里选本档 + 真实口播带货片段跑一段（助手不启停进程），看日志 `[BSAI RefVSR FIX]` 每段汇总中的掩膜占比与窗口尺寸是否合理。

### 四、怎么回退 / How to roll back

- 把 `render_pipeline` 切回任意旧档即可，本档是独立 `elif` 分支，不动任何既有配方；旧工作流里的档名由 `_RENDER_PIPELINE_EN2ZH` + 前端别名双向兼容。
- 若怀疑本档拖慢/异常：`BSAI_REFVSR_FIX_MAX_SEGMENTS=1` 只修第一段，或直接把该档从 `pipeline_tunable.json` 的白名单移出（面板会显示「锁定」不再生效）。
- 本档不改任何全局状态：每轮开头 `globals()["_FF_REFVSR_FIX_CFG"] = None` 复位，LoRA 只作用于 `model.clone()`。

---

## M9 · 2026-12-26 · 二采 delegate 真的驻留了（v2.273）

**一句话**：二采的 KJNodes head 分组 + Sol-Attn 稀疏这两条加速，第一次从「每段都判显存不足、写了等于没写」变成「按 reserve 预算部分驻留、真的吃上」——档位参数一个都没动。

### 一、达成了什么 / What changed

12-26 凌晨 11 段实跑日志里，每段二采都打印 `回退 DynamicVRAM 流式二采(不硬驻留防OOM)` 并附带一句「刚才那两条 delegate 补丁/Sol-Attn 键本次【不生效】」。表面是显存不够，实际是**两处口径互相咬死**：

- 门控 `free - delegate全量 < 6.5` 按「整块塞下 19.5GB 基座」算账，24GB 卡只要还挂着 VAE/TE 就永远不通过；
- 而真正的执行体 `load_models_gpu` 本来就是 **reserve 预算部分驻留 + 尾部 offload**（v14.142 注释原文「换页量减 2/3」），根本不需要全量；
- 再加上整帧档 reserve 公式只给 3.0~4.5GB，装不下 LoRA 3.5GB + 激活 1.5GB，就算放行也会重演 v14.435 的 `lora qkv_proj 分配失败 23.72/23.86GB`。

改法就三处：整帧 reserve 下限抬到 6.5GB；门控改成 `cap = free - reserve ≥ 8GB 且 ≥ 基座 60%`；`EXTRA_RESERVED_VRAM` 与门控用同一个 reserve，并留 `BSAI_H3_REFINE_DELEGATE_RESERVE` 可调。

### 二、靠什么做到 / How

- 只动「权重放哪、留多少余量」，不碰 steps / sampler / scheduler / shift / denoise / 画布朝向 / LoRA 契约 / 时间分块屏蔽。
- 量化权重**绝不碰 `partially_unload`**（comfy_kitchen QuantizedTensor 在该路径原生 access violation，Python 抓不到）；实测驻留超 cap 只播报不回收。

### 三、怎么验证 / How to verify

- 离线：`py_compile extender.py` 过。
- 账面模拟（按 12-26 实跑数值）：free 20.8 / 全量 19.5 → 旧判定余量 1.3GB 判死；新判定 cap 14.3GB（73%）放行、尾部 5.2GB offload。free 17.0 → cap 10.5（54%）回退；free 14.0 → cap 7.5（38%）回退。
- 真机：用户起渲染跑一段一镜到底，看日志是否出现 `v2.273 二采 delegate 改走部分驻留 ... 预计驻留 14.xGB / 全量 19.xGB` 与 `resident=…`，以及二采每步耗时相对 12-26 那次（约 11~12 min/段）是否下降。

### 四、怎么回退 / How to roll back

- `set BSAI_H3_REFINE_DELEGATE_RESERVE=10`：cap 不足会自动回到旧的「回退流式」行为；
- 或 `git revert` v2.273 提交（改动集中在 dynamic delegate 分支三处，不牵连其它档）。

---

## M10 · 2026-12-27 · 档61 第一次真的修到画面上（v2.285 → v2.288）

**一句话 / In one line**：第 61 档「局部细节修复」从"日志里宣布自己在修、实际一个窗口没修"变成"真跑完 + 整帧也补细节"——24GB 卡上 1088p 干净高清第一次有了可量化的进步路径。
Preset 61 went from "announcing the fix while silently falling back" to actually running the region redraw, plus a whole-frame detail LoRA pass — the first measurable path to clean 1088p output on a 24GB card.

### 一、三个根因（都不在"参数没调对"上）

1. **分块二采从未执行**：包装器装在 `_r_sampler`，OOM 兜底又新建 `_r2_sampler` 实际采样（v2.285 修）。此前 587,520 tokens 整帧硬跑，输出 latent 逐 token 崩坏 → 满屏 32px 色块。
2. **分块真跑后单块 592 秒**：reserve 6.5GB → 驻留 14.7GB → 块起算 free 3.9GB、块间不归位掉到 0.1GB，全程权重换页（v2.287 修：reserve 抬到 7.4GB + 1088p 细粒度 9 块/64px + 块间 gc/empty_cache）。修后单块 19–24 秒。
3. **档61 的修复内核一次都没跑完**：`拆窗结果` 日志里引用了不存在的 `w0`（实际解包是 `(lx0, lx1, ly0, ly1)`），`NameError` 直接回落到"按原 latent 出片"。**TaoMate-RefVSR LoRA 从未生效**（v2.288 修）。

### 二、量化验收口径（本轮新增，可复现）

- **真细节占比**：全分辨率帧 lanczos 缩回 544p 再放大回来作对照，比较高频能量比。交付片：2s 帧 1.91x、8s 帧 2.17x、**5s 帧仅 1.55x**（蜡质脸）。
- **平坦区噪声 / 列向凹陷 / 帧间抖动**：平坦区相邻像素差均值 0.105（旧崩坏片 0.0215）、最低单帧 0.002；列差尖峰全部落在人像真实边缘（x=1306/847/1251），无 32px 周期结构。
- 4090 24GB 与 5090 32GB 的口径分叉：`_act_need286` 按激活足迹判（587,520 tokens ≈ 9.4GB），24GB 直接翻块、32GB 仍整帧，不牺牲大卡。

### 三、怎么验证 / How to verify

- 日志必看四行：`v2.286 撤销 dynamic 整帧豁免`、`v2.287 1088p 细粒度分块` + `v2.287 分块二采 reserve 6.5GB -> 7.4GB`、`v2.287 块间归位`、**`v2.288 档61 整帧二采 RefVSR 细节 LoRA: …@0.70（整帧二采）`**。
- 档61 段尾必须出现 `v2.270 clipN 局部细节修复完成: …LoRA=TaoMate-RefVSR-…@1.00`；若出现"局部修复异常/本段未做局部修复"，说明又退回了原 latent。
- 离线：`tools/check_pipeline_recipes.py`、`check_quickbar_enum_sync.py`、`check_plugin_env_defaults.py`、`check_refine_timing_guards.py` 四项 + `node --check web/extender.js` 全绿；三个内核文件过「整模块未定义名」静态扫描。

### 四、怎么回退 / How to roll back

- 只要细节回补、不要整帧 LoRA：`BSAI_REFVSR_FIX_LORA_REFINE=0`（区域重绘照常，强度仍取 `BSAI_REFVSR_FIX_LORA_STRENGTH`）。
- 只回到"能跑但不补细节"：回退 v2.288 提交（改动 = `bsai_h3_refvsr_fix.py` 一处日志变量 + 新增 `apply_refine_lora` + `extender.py` 一处钩子与四处兜底引用）。
- 分块相关回退需同时回 v2.285/287 两处，否则会重新掉进"包装器挂废弃采样器"的坑。

### 五、追加 · v2.289（同日 17:45 真机）：分块与按步缓存互斥

**新现场**：9 块全部跑完后，第 2 步首块一进 forward 就 `easycache observe → dx = x2 - x1`
`RuntimeError: size of tensor a (22) must match b (20) at dim 4`，二采整段失败、回退主采样——
成片又变回"放大但无精修"的软片。**这是"分块"与"按 step 复用预测"两种机制的结构性冲突**：
缓存把上一个 tile 的 x 记成本 step 的 x，末块宽 20 / 下轮首块宽 22 必然错位；
形状相同的档不报错，只把 tile 2 静默画成 tile 1（更危险）。

**口径**：分块二采期间**整层摘除**按步缓存补丁（`strip_step_caches_for_sample`，在 guider 建立前跑，
摘 `wrappers` 全层 + `patches_replace["dit"]`，`finally` 复位），2 步二采上这些缓存本来就 1.00x。
判读行：`v2.289 分块二采已摘除按步缓存: N 处`。

> **本节口径已被 v2.293 更正（见 M11）**：摘 `patches_replace["dit"]` 在真机上会让 LiteCa 的
> block patch 与 forward hook 失配 → GPU 非法访问 → 驱动 TDR（`process exited with code 4294967295`）。
> 现行做法是 clone + 成对清 holder 键与 `ModelPatcher.wrappers` 同名包装器 + 类级兜底。


---

## M13 · 2026-12-29 · 口播片的字幕和音频第一次由"模型侧"定死（v2.298–v2.302 + lip_audio）

**一句话 / In one line**：用户连问"没开字幕为什么画面里有字幕""音频中间胡言乱语必须根治"，
排查证明 H3 只要在时间轴里读到「说话：某句台词」，就把这句当画面文字画出来、并按自己的
脾气即兴补话；把台词文字整体移出分镜、改由 `lip_audio` 端口送真实音轨驱动口型后，
字幕消失、模型自生成音频被整体丢弃，两条问题一起从模型侧关门 —— 不做后期擦字幕、不做
后期换脸、不做静音剪贴。
The user asked why burned-in captions appear without the subtitle feature and demanded the
garbled audio be cured at the root. Investigation showed H3 renders any dialogue line written
into the timeline as on-screen text and improvises extra speech on its own. Moving dialogue text
out of the storyboard and driving lips from a real audio track via `lip_audio` removes the
captions and discards all model-generated audio — both fixed at model level, with no
post-hoc caption erasing, no face swapping, no muting/splicing.

### 一、证据链（哪条路为什么不行）
| 试验 | 字幕 | 台词完整度 | 判定 |
|---|---|---|---|
| 提示词写"不烧录任何字幕/无文字水印"两版 | 仍在（字形带错字，随时间漂移） | 完整 | 无效 |
| 把"字幕/文字/标题/水印"字样全删 | **更密**（1.0–9.0s 连续出现） | 完整 | 无效，且说明否定词反而喂了概念 |
| 台词抽成正文外"配音稿"清单、时间轴只写"说出第1句" | 消失 | **第一句整句丢失**（ASR 仅 1 段） | 损音频，不可用 |
| `lip_audio` 接真实音轨 + 正文不写台词 | 消失 | 与音轨逐样本一致 | **采用** |

### 二、采用方案的口径
- 图里新增 `LoadAudio`（`drv_seedB10.wav`，32kHz stereo，裁到 10.00s）→ 节点 `lip_audio`
  （插件 v14.270 最高优先级：口型由音轨驱动，`ref_audio`/`lip_voice`/`@audN` 全部忽略，
  模型自生成音频丢弃，输出声音就是这条音轨）。
- 音轨长度必须 ≤ 分镜总时长：10.14s 会触发"自动追加延续分镜"，多渲染一段。
- 分镜正文只写"对镜头说话/微笑说话"，一个字台词都不留；插件会自动剔除"闭嘴/不出声"类
  指令（`_strip_singing_talk_descriptions`），口型状态只由音频决定。

### 三、量化（1920×1088 / 24fps / 10.13s）
- ASR：恰好 2 段（0.44–2.74 / 7.36–9.98s），与驱动音轨同源 → 不可能再出现即兴第三句。
- 字幕：底部带（84%–100%）1.0/2.0/2.6/6.2/8.0/9.0s 六点全空。
- 身份余弦：41 帧 mean 0.544（min 0.171 出现在 4.5s 低头侧脸）/ 单点 mean 0.605。
- 清晰度：人脸区域 `lap` 365.4（min 257.5），高于旧交付版 351.3 与画质基线母版 331.3；
  整幅 `lap` 245.7（旧交付版 307.4 是含字幕文字边沿的虚高，去掉底部字幕带后为 211.2 vs 185.5）。

### 四、边界与回退
- 一顿"参考生视频"仍需把五官文字口径写进每段正文（M12 之外的另一半），否则只对齐发型服装。
- 回退：断开 `lip_audio`、把台词写回时间轴即回到旧的"模型自配音"路径（字幕会跟着回来）。
- 已知限制：一采抬到 0.8MP（1216×672）时导出/终清未适配 2432×1344，成片糊到 lap 28；
  当前只支持 0.5MP → 2× 二采 → 1920×1088。

## M12 · 2026-12-28 · 档61 的"整幅"第一次有锐度通路（v2.295 曲线补结点 + v2.296 整帧像素域终清）

**一句话 / In one line**：M11 让掩膜落在真实画面上、v2.295 让被框住的 35% 面积长出细节之后，
用户点出"连最基本的整体画面清晰度都不够"——因为其余 65% 面积根本没走过任何锐化通路；
v2.296 在导出写帧前加一道整帧像素域终清（4x 超分过采样 → area 降回 1920×1088），
不动采样参数、不动 latent 几何、只在本档生效，补上这条缺失的通路。
M11 fixed the mask geometry and v2.295 gave the masked 35% real texture, but the other 65% of the
frame never passed through any sharpening path at all; v2.296 adds a whole-frame pixel-domain polish
(4x super-resolution oversample → area downsample back) right before frames are written, scope-locked
to this tier and touching no sampling parameter or latent geometry.

### 一、v2.296 终清落在哪
- 落点：`motion_context_disk._write_image_frames()` 入口 → `_ff_polish_frames()` →
  `bsai_h3_refvsr_fix.maybe_polish_frames()`；覆盖选中导出、逐段预览、合并导出三条写帧路径。
- 闸门：`extender._FF_REFVSR_FIX_CFG` 指向本档才启用（其他档、其他管线完全不受影响），
  再叠 `BSAI_REFVSR_FIX_POLISH`（默认 1）与模型链命中判断。
- 模型链：`realesr-general-x4v3` → `4x_NMKD-Superscale-SP_178000_G` → `4x-UltraSharp` →
  `RealESRGAN_x4plus/x2plus`；一个都没命中就跳过并打印原因（换机不阻断出片）。
- 显存/时间：`polish_chunk=2` 帧/批，实测 1920×1088 单帧 ≈ 0.9–1.2s（243 帧 ≈ 4–5 分钟/片）。

### 二、量化（终版 9s 帧，同帧 A/B）
| 处理 | `lap_var` | 发区 `hf350` | 判读 |
|---|---|---|---|
| 未处理 | 0.01748 | 0.3578 | 发丝成片、拉链/耳饰/牙发虚 |
| 4x-UltraSharp → area | 0.01247 | 0.3608 | 平滑塑料感 |
| realesr-general-x4v3 → area | 0.01523 | 0.4199 | 拉链齿/耳饰切面/牙缝成线，平涂不颗粒 |
| 4x_NMKD-Superscale → area | 0.01858 | 0.3836 | 最锐，发丝偏"脆"，备选 |

> `lap_var` 会因 SR 压掉传感器噪声而略降，判断"是否更清晰"以 `hf350` 与裁切肉眼为准。

### 三、这一层的边界（别误判）
- 它不是"无中生有"：一采 544p 的上限仍在，终清只把已有边缘重新分配高频；想再上一档得动采样结构。
- 它不动字幕：字幕在编码后另起一路烧录，终清只作用在视频帧上。
- 回退：`BSAI_REFVSR_FIX_POLISH=0`；保守档 `BSAI_REFVSR_FIX_POLISH_STRENGTH=0.7`。

## M11 · 2026-12-27 · 档61 的掩膜第一次落在真实画面上（v2.293 分块二采跑通 + v2.294 解码布局修正）

**一句话 / In one line**：第 61 档此前所有"区域重绘"都发生在**一条 3 像素宽的竖条**上——
H3 VideoVAE 输出的是 `[B,T,H,W,C]`，旧解码按 `[B,C,T,H,W]` 认帧轴，把 T=243 截成 3 个通道；
修好这一层之后 SAM3 第一次锁到真人（person 29.13% + product 5.57% = 34.6%），
配合 v2.293 让分块二采真正跑完（此前每轮都回退一采），成片才第一次具备"干净 1088p"的几何前提。
Every region redraw so far had been happening on a 3-pixel-wide strip (the VAE returns `[B,T,H,W,C]`,
the old decoder read `[B,C,T,H,W]` and clipped 243 frames into 3 channels). With the layout fixed and
blockwise second-pass sampling finally running through, the masks land on real geometry for the first time.

### 一、v2.294：解码布局
- `_decode_video_frames` 5D 时先认末维（∈{1,3} = 通道在后），展开 `[B*T,H,W,C]`；4D 按末维决定是否换轴；末维 >3 才截。
- `_resize_for_track` 同步布局自适应，统一 `[T,H,W,C]` 喂 SAM3；`_track_masks` 加同义词兜底（product→item 等）。
- 判读行：`[decode] vae.decode -> (1, 243, 1088, 1920, 3)` → `原帧 (243, 1088, 1920, 3)，跟踪张量 (243, 416, 720, 3)`
  → `提示 "product"（改用同义词 "item"） 覆盖 5.57%` / `提示 "person" 覆盖 29.13%` → `掩膜占整幅 34.6%`。
  **掩膜比例应稳定在 30–40%**；出现 0.00% 或逐轮乱跳即回到这一层查。

### 二、v2.293：分块二采 × 按步缓存
- 四版对照（v2.289 摘 dit → TDR；v2.290 只摘 wrapper → KeyError；v2.291 换浅拷贝 holder → 仍拿原对象、22vs20）：
  最终 clone + **成对**清 `transformer_options` holder 键与 `ModelPatcher.wrappers` 同名包装器 + 类级
  `ForecastCacheHolder.observe/is_full_step/is_fresh` 兜底；`patches_replace["dit"]` 一律不碰。
- 判读行：`v2.291 分块二采按步缓存已置为整步: 类级关预测(1 类), state:forecast_cache, wrap:outer_sample/predict_noise/diffusion_model:forecast_cache`
  → 9 块各 19–23s → `v14.418 二采成品 latent 自检: std≈0.96` → `Refine 双采完成`。

### 三、这一轮的量化（243 帧 / 1920×1088）
- 全分辨率帧：8s 帧 `lap_var 179.2 / hf350 0.278`，2s 帧 `lap_var 258.5 / hf350 0.254`；
- 时域接缝：逐帧差中位 6.02（0–255 灰阶），无 >8×MAD 的尖峰 → 4 个窗口之间没有闪断/接缝；
- 画面判读：头顶发丝出现分组/分缝结构、睫毛与耳饰有真实边缘，平涂区无颗粒、无 32px 色块。

### 四、怎么回退
- 只回退解码：把 `_decode_video_frames` 换回旧版 → 掩膜立刻回到竖条几何（会退化成"看起来修了其实没修"）。
- 只回退分块二采：`strip_step_caches_for_sample` 换回 v2.291 → 二采重新整段回退一采（软片），但不会崩卡。


---

## M14 · 2026-12-29 · 档61 第一次拿到"像素密度"而不是"同一网格降噪"（v2.310–v2.311）

**一句话 / In one line**：之前档61 的区域重绘是"在原网格上降噪"，分辨率信息量没变，
所以产品本体看不到放大收益；这一轮按教程（ComfyUI-Arbor 的 Tiled Refine 语义）
把窗口搬到**更高密度的画布**上重采样，产品框的像素域精修也从"整块 4x"改成"分块 4x
+ 原片高频回灌"，两处都带自动回退闸。

### 一、v2.310 · 高密度画布再采样（模型侧）
- `_latent_resize()`：`[B,C,T,H,W]` latent 逐帧双三次缩放，不碰时间轴/通道。
- `_sample_region_hd()`：窗口 latent ×`hd_scale`（默认 1.5）→ `hd_sigmas`（0.45/0.24/0）
  低噪再采样 → 落回原网格；audio 成员原样传回，绝不改一采原声。
- 三道闸：tokens 预算（×`hd_scale²` ≤ 260000）、细节强度闸（0.35×~2.5×）、
  **结构相关性闸**（`_masked_corr`，掩膜内 <0.55 判"改内容"）。任一不过 → 退回原位重绘。
- 判读行：`窗口N 高密度再采样：画布 ×1.5（WxH）→ 落回 …σ=0.45/0.24/0`
  失败行：`窗口N 高密度再采样失败 …（退回原位重绘）` ← 出现即说明该机模型不接受异尺寸画布。

### 二、v2.311 · 产品 ROI 分块精修（像素域）
- `_roi_polish_crop_tiled()`：384px core / 64 overlap / 32 halo，每块带外扩取样、
  超分后只取 core（块边伪影丢在 halo 里），重叠带权重拼回；再叠原片高频回灌 0.25 + USM 0.45。
- 实测（`BSAI_H3_Storyboard.mp4` 第 37 帧）：标签裁切 360×620 lap 1517→7789（+413%），
  主框 520×1000 1374→5718（+316%）；旧单块同位置 7118，新分块更干净、振铃更少。

### 三、怎么回退
- 关模型侧：`hd_resample_enable=0`（或 `BSAI_REFVSR_FIX_HD=0`）→ 完全回到 v2.303 行为。
- 关像素域改法：把 `roi_tile_px` 调到 ≥ 裁剪区边长即可单块处理（等价旧路径），
  `roi_detail_back=0` 可去掉高频回灌。

---

## M14·续 v2.312（2026-12-29）真机片反推的两处硬伤

用户手动渲的 `h3_clip_2456_1_1798545680.mp4` 把 v2.310/v2.311 的两个缺口暴露干净：

1. **高密度再采样在真窗口上一次都没跑过** —— 42×68×72 latent 升 1.5 倍 = 462672 tokens ＞ 260000 预算，全被闸回原位重绘，等于 v2.310 只存在于代码里。v2.312 改按时间切片升画布（切片限额按预算算、片间重叠 4 帧梯形拼），72 帧窗口切成 2 片即通过，出片形状不变。
2. **产品 ROI 精修按矩形框贴回，把人物当产品锐化** —— 首帧 product 框 x 0.00~0.22/y 0.00~0.98 覆盖人脸，4x→bicubic→USM 后人脸 lap 84.9→299.6，片里那片"鳞片纹"就是这么来的。v2.312 起贴回权重乘逐帧主体掩膜（`_mask_patch`：裁框 → 放大 → 膨胀 5 → 羽化 9），框内掩膜覆盖 <2% 直接跳过该帧。

**教训（写进档61 定位）**：像素域精修的贴回面必须是**主体掩膜**而不是包围盒；模型侧高密度画布的预算闸必须按**帧**而不是按整段窗口算，否则在 4~5 秒的窗口上永远过不了闸。


## M14·续 v2.314（2026-12-29 22:31 片）

档61 的高密度再采样在真机上第一次跑通（4 窗口 × 2 切片 × ≤40 帧，单窗口 ~3.5 分钟），但同一版片把另外两件事钉死了：

1. **SAM3 主体掩膜只保住前半条片**：`123/243 帧`，第 122–242 帧（5.08s 切镜后）逐帧掩膜覆盖 0.0% 被跳过 → 第二段产品一帧都没精修。v2.314 起：掩膜空不再静默跳过，也不再拿早已冻结的旧包围盒去截静态矩形（会撕硬边），改为该帧整幅带死区的高频回灌（阈值 0.02、增益 0.45），平坦噪声帧实测 diff 0.00000；掩膜闸同时提到 4x tile 之前，丢帧批次不再白跑超分。
2. **字幕不是工厂烧的，是 H3 把引号里的台词画上去的**：用户在画布里手改的脚本把收尾引号打在整段指令后面，9.9s 处"镜头稳定不晃"直接成了底部字幕；3.0s/4.0s 的台词字幕同源。教训：**引号里只放台词，任何机位/画质指令必须出引号**；否则指令会被当台词配音并画成字幕。

**另一条硬教训（工作流层面）**：文件落盘后只要在 UI 里再点一次保存，画布状态就会反写覆盖（v2.313 文件 21:43 落盘、21:52 被覆盖回旧资产顺序与 506 字旧脚本，21:53 排队渲的就是被覆盖的那份）。改完文件必须提醒"加载后别点保存，保存后先核对资产顺序"。

## M14·续 v2.315 —— 产品区清晰度不再赌模型画工，改「段首产品卡」

- **资产槽顺序是真根因**：`input/bsai_assets/asset_order.json` 里槽2/槽3 与脚本 @图2/@图3 相反，前三版「瓶与台词对调」全部来自这里；已改成 `[人物, 精华液, 精华霜]`。以后排查脚本不生效，第一件事核对这份文件和 `chain_extender_2456.json` 的 `assets`，不要先怀疑画布。
- **几何贴片被判死**：真 SAM3 掩膜 242/243 帧贴得上、但视觉不可用（模型画的瓶型与参考图不是同一支 → 双层字＋被拉扁）。**这条路线不再迭代**，`label_paste_enable` 默认关。
- **产品卡成立**：真像素整瓶 → 1.3s 缓推到标签特写，0.9s/5.9s 实测 WINONA 与 ESTÉE LAUDER 标签全部真字可读，且不吃掩膜、不吃瓶型。
- **仍挂着的硬问题**：引号台词会被 H3 画成底部字幕（提示词挡不住）；原生音色＋零字幕只能走「先用现脚本取模型声音 → 再以该音轨 lip_audio 重渲」的两遍法。

## M14·续 v2.316 —— 档62：教程的「另一半」落地（空间分块 2K 二采），档61 原样保留

- **定位分野定稿**：档61 = 时间切片 HD ＋ SAM3 局部重绘 ＋ 段首产品卡（采样配方沿用面板）；档62 = **强制空间分块 2K 二采**（4 块 / overlap 128 / σ 递减 0.62→0.44→0.26→0 / euler）＋ 同一个 SAM3 局部重绘 ＋ 产品卡。两档不吃同一套采样结构，互不重复。
- **关掉了档62 的「假 2K」来源**：`hd_resample_enable=0`。窗口内 CNN 4x（realesr-general-x4v3 → area 回落）是插值锐化，1MP 产物上做像素域后处理不可逆；档62 的 2K 细节由「放大 latent 在 4 块网格上真采样 3 步」生成。
- **没硬上引导帧**：`Arbor_H3AddGuide` 需要整段解码取锚帧（解码两次），而 σ0.62 起点已有底图，引导帧在低噪续采里收益低、风险高（显存/耗时翻倍）。记 TODO，不写进档位。
- **代价已知**：二采 12 次前向/段 vs 档61 的 2 次，单段 243 帧 10–20 分钟量级。这是"一次出片把它做对"换来的时间。
- **自检**：`tools/check_pipeline_recipes.py` 全绿（含新增 14 条 v2.316），并把"末位=最新档"三条断言的末位集合扩到档62 —— 以后再追加新档时只需再扩这两个元组。
- **仍未解决（同 v2.315）**：引号台词会被 H3 画成底部字幕；原生音色＋零字幕只能走两遍法（先取模型声音 → 再用该音轨 lip_audio 重渲）。
## M14·续 v2.317 —— 档62：把教程的「区域放大画布」接回来

- **诊断闭环**：v2.316 首跑被判"没教程效果"，原因不在"分块二采没跑"（日志证实 12 次分块前向、225K tokens/tile），而在**产品区没有自己的画布** —— 教程的 `RegionRedraw` 是"裁剪升到 refine_size（短边 448–512px）再重绘"，v2.316 把它关成 384px CNN 4x 插值。
- **实现**：自适应倍率（短边→512px，1.2~3.0 倍）× σ0.6/0.42/0.24/0 三步 × 参考图随 conditioning 进窗；CNN 通路只留轻层。
- **顺带根治**：产品卡/局部重绘的选图从"槽位序号"改为"文件名主干匹配"，资产顺序再也不影响 0–5s / 5–10s 的图。
- **代价**：产品窗口按时间切片（overlap 4 帧）跑 HD 采样，2~4 片/窗口，预估单窗口 +3~6 分钟。
- **交付口径**：只落文件，不启动后端、不提交渲染，由用户手动渲染验收。
## M15·v2.323 —— 档63：BSAI-Hourglass2K（token 沙漏加速 2K 二采）

- **来由**：用户指定 B 站教程 `BV1AD26zWEGG`「2K AI 视频超级加速，190 秒直出」。教程的加速不是换采样器、
  也不是降分辨率，而是 MiniMax H3 的 **Token Hourglass**：中段 30 层把每 2×2 空间格并成 1 个 token，
  注意力计算量降到 1/4，尾段 14 层回到原生 token 收细。教程点名「首采别挂、二采 2K 挂上」，
  并要求宽高是 64 的整数倍。
- **为什么这档对我们特别划算**：电影工厂 2 采标准输出就是 1920×1088（latent 68×120，行列皆偶，正好 64 的整数倍），
  与教程里加速效果最好的尺寸完全重合；而一采 960×544 的 544 不是 64 的整数倍，上游会直接 raise，
  所以本档只挂二采 —— 这不是保守，是上游的硬约束决定的。
- **口径设计（单变量）**：`BSAI-Hourglass2K` 的采样配方与「默认 6+2 双采」逐项同参
  （一采 6 步 euler/beta @0.5MP → 二采 2 步 euler、denoise 0.45、latent ×2.0 → 1920×1088），
  **唯一差别**是二采 MODEL 多挂一层 Hourglass。这样「加速」是唯一变量，用户可以直接和默认档比画面与耗时；
  也没有复制档61（时间切片 HD）、档62（空间 4 块 2K）的曲线，三档定位互不重叠。
- **不分块的理由**：中段合并后单次 token 降到 1/4，全帧稀疏注意力已在健康区，再切 16 块只是多算 overlap；
  超过 1.1M token 时插件原有的 dense 回退 / 分块兜底照旧生效，不会把显存打爆。
- **不许把渲染打成失败**：适配层 `apply()` 任何异常都返回原模型并打「按原生二采继续渲染」；
  真机画布若不是 64 整数倍（例如用户手改 4:3 的 1632×1224），运行时守卫读到 `layout.signature` 就整档退原生
  50 层直算，只提示一次 —— 不抛错、不改画布、不降几何。这条是「加速档必须可无脑选」的底线。
- **不加 widget**：沙漏参数走质量预设常量 + 环境变量（`BSAI_H3_HOURGLASS_FIRST/LAST/FACE/ADAPTIVE`），
  不加面板控件，避免打乱前端布局探测与 DEFAULTS 索引体系。`LAST=26` 人脸更好但更慢。
- **合规**：上游 GPL-3.0，原样 vendored（`vendor/h3_hourglass/`）+ LICENSE 全文 + NOTICE.md + PROVENANCE.json
  （六文件 SHA256，自检逐字校验），不依赖外部节点，也不走 ComfyUI 管理器。
- **自检**：`tools/check_pipeline_recipes.py` 全绿（新增 23 条 v2.323 专项）；`node --check` 通过；
  冒烟证明 252,960 → 63,240 token（1/4）、守卫对坏画布返回 NATIVE、`Hourglass.begin/stop=6/35`。
- **交付口径**：只落文件，不启动后端、不提交渲染，由用户手动渲染验收。

---

## M16 · 2026-12-31 · 档62「口播带货片一次就对」的四条腿立住了三条，第四条（放大精修）拔掉了最后的假象（v2.328 → v2.333）

**一句话 / In one line**：这一天之后，档62 的口播带货片第一次做到「产品身份一次就对 + 音频 12 步不糊 +
后半段不闪」；而"产品区放大精修"那条一直报成功、实际一次都没跑起来的路，被日志证据拔掉了假象、
并修掉了两处硬伤。
After this milestone, the 档62 talking-head product clip gets product identity right on the first take,
audio is no longer under-sampled at 6 steps, and the second half no longer flickers — while the
"high-density region redraw" path, which had been logging success without ever actually running,
had its two fatal bugs fixed.

### 一、这一轮真机到底对了什么（成片 `h3_clip_2456_1_1798712062.mp4`，37:41）

- **音频**：一采 **12/12 步**（此前默认双采链跑 6 步 + 二采 `audio=0.0`，音轨等于欠采样）。
  成片峰值 0.766、`>0.999` 采样 0.0000%、rms 0.199（−14 dBFS）—— 无削波。
- **产品身份**：0.9–6.3s = @图2（施华蔻黑滴管/金环/透明瓶），7.2–9.9s = @图3（sisley 白盖紫红罐）。
  **不再出现自造琥珀瓶 + 伪汉字「精华液」+ 瓶身刻人名**。这条靠的是两件事：
  脚本侧删掉「镜头特写瓶上的文字」（逼模型在小瓶身上造字）+ 一采回到 12 步。
- **闪烁**：三帧残差 front 5.51 / back 3.82（后半段反而更平滑），8×6 网格最抖格子在顶行
  （换景跳变），不是抖动。
- **段内参考绑定 / 高密度精修**：仍然**一次都没跑起来** —— 见下。

### 二、拔掉的假象：`_OpNamespace` 与"看起来存在的段计划"

真机栈（`ComfyUI/user/bsai_hd_trace.log`，24 条）钉死两处：

1. `_seg_plan_from_extender()` 扫 `sys.modules` 找 `_FF_SEG_REF_CONDS` 时，**`torch.classes` 对任意属性名
   都返回真值代理**（惰性命名空间）。拿到手的是 `_OpNamespace`：可迭代（迭代出算名字符串，异常被
   `except: continue` 吞掉）、不可下标 ⇒ 崩在 `seg_plan[0]`。
   后果比崩溃更坏：`bool(代理)=True` 让 `_seg_on` 恒真、切点恒空 ⇒ **段内绑定从上线起一直空转**，
   日志里那句 `段边界帧 []` 是它唯一的破绽。
2. 同一轮的单片自愈把 video 单张喂回采样，丢了 audio 成员 ⇒
   `IndexError: index 1 is out of bounds for dimension 0 with size 1`（`audio_src = x[1]`）。

改法（v2.333）：`_as_seg_list()` 类型白名单卡住四处入口；降档重绘补 AV 打包；
新增 `v2.333 段计划生效：N 段 […]` 与「类型非法已忽略」两条日志，从此这两层跑没跑**日志可直接判**。

### 三、还欠的（明确记账，不假装完成）

- **标签英文乱码**：`etfatey` 这类胡写，参考图 `BLACK ROSE / SKIN INFUSION CREAM / Plumping & Radiance`
  没复刻。这需要 HD 那一层真的跑起来（v2.333 之后才有机会）。
- **机内自画字幕**：模型自己在画面底部写字幕且断句早于口播（`subtitle_auto_sync=False`，非工厂字幕层）。
- **开头 ~2s 静音**：语音 2s 才起（t0-1s rms 0.028）。

### 四、怎么验证 / 怎么回退

- 验证：下一轮渲染后看 `user/bsai_hd_trace.log` 是否**不再新增**记录，且日志里出现
  `v2.333 段计划生效：2 段 [@图1/@图2, @图1/@图3]` 与 `v2.332 高密度再采样收尾：升画布成功 N 片`。
- 回退：`_as_seg_list` 与降档 `_wrap_members` 都是**局部替换**，把调用处换回 `if not seg_plan`
  与 `sub_video[:, :, s0:s1]` 即回到 v2.332 行为（会重新出现 8/8 全灭，但成片仍能出）。
- 自检：`tools/check_pipeline_recipes.py` 全绿；段计划白名单单测见 CHANGELOG v2.333「验证」。
- 交付口径：只落文件，不启动后端、不提交渲染，由用户手动渲染验收。
