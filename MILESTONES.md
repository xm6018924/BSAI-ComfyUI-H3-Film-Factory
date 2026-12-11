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

_新增里程碑请追加在下方，保持"一句话 / 达成 / 链路 / 实测 / 回退"同一结构。_