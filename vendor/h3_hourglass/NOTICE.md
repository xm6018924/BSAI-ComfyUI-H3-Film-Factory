# vendor/h3_hourglass — NOTICE

## 上游
- 项目：ComfyUI-H3-Hourglass
- 仓库：https://github.com/alisson-anjos/ComfyUI-H3-Hourglass
- 作者：alisson-anjos
- 许可：GNU General Public License v3.0（全文见同目录 `LICENSE`）
- 教程出处：https://www.bilibili.com/video/BV1AD26zWEGG/（2K AI 视频加速，190 秒直出）

## 暂存内容
逐字节复制上游 `main` 分支快照，未做任何本地修改：

| 文件 | 作用 |
| --- | --- |
| `hourglass.py` | 主补丁：中段 2×2 合并 / 末端拆回 / 过渡层 / wrapper |
| `tokens.py` | 合组索引、自适应预算、细节与时序打分 |
| `sized_attention.py` | 按尺寸改写的注意力（`preserve_prefix` / `size_bias`） |
| `monitor.py` | 上游实时面板（本插件不启用，只为满足上游导入链） |
| `dynamic.py` | dynamic / early_exit 预算规划（本插件按质量预设关闭） |
| `face_probe.safetensors` | 人脸探针线性方向（`PROBE_BLOCK = 28`） |

未暂存：`nodes.py`（节点注册）、`grow.py`（Grow 实验采样器）、`weights.py`（在线下载器）。
原因：电影工厂只走“二采挂载 MODEL 补丁”这一条路，不需要节点/实验采样器，也不允许渲染期联网下载。

## 许可与合规
1. 本目录是 GPL-3.0 代码，随插件一起分发源码，完整许可证保留在 `LICENSE`。
2. 上游文件保持原样，任何上游更新以 diff 方式对照替换，不改写内容。
3. 集成适配层（本插件的 `bsai_h3_hourglass.py`）不修改上游语义，只负责按档位参数实例化、克隆模型、挂载补丁与运行时画布守卫。

## 画布约束（上游硬约束）
出片宽高必须是 64 的整数倍：`merged_groups()` 在一 token=32×32 像素的前提下要求 2×2 格的行列均为偶数。
电影工厂二采标准输出 1920×1088（= 64×30 × 64×17）天然满足；其它画布由适配层运行时守卫自动跳过，不报错、不降画质。
