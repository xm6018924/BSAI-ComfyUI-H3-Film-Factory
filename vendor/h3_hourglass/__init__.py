# -*- coding: utf-8 -*-
# vendor/h3_hourglass — ComfyUI-H3-Hourglass 上游核心模块暂存区（只暂存，不注册任何 ComfyUI 节点）
#
# 来源: https://github.com/alisson-anjos/ComfyUI-H3-Hourglass  (GPL-3.0, 许可证全文见同目录 LICENSE)
# 教程: https://www.bilibili.com/video/BV1AD26zWEGG/          (2K AI 视频加速, 190 秒直出)
# 用途: 档「BSAI-Hourglass2K」二采 token 沙漏加速 —— H3 共 50 层, 首尾若干层走原生 token,
#       中段把每个 2x2 空间格(4 token)并成 1 个, 再在末端层拆回原生精度; 免训练、无权重。
# 约束: 出片宽高必须是 64 的整数倍(1 token = 32x32 像素, 合并要 2x2 格为偶数行列)。
#       电影工厂二采标准输出 1920x1088 = 64x30 × 64x17, 正好落在可用区。
#
# 模块清单(均为上游原样, 未改一行):
#   hourglass.py       — 主补丁: merge/split/transition/block + wrapper
#   tokens.py          — 2x2 合组、自适应预算、细节/时序打分
#   sized_attention.py — 按尺寸改写的注意力(preserve_prefix / size_bias)
#   monitor.py         — 上游 live_metrics 面板(本插件不启用, 仅按上游导入链保留)
#   dynamic.py         — dynamic / early_exit 预算规划(本插件按质量预设关闭)
#   face_probe.safetensors — 人脸探针线性方向(PROBE_BLOCK=28, 上游自带)
#
# 未暂存: nodes.py(节点注册) / grow.py(Grow 实验采样器) / weights.py(在线下载器) ——
#         工厂只走「二采挂载」这一条路, 不需要节点与自下载逻辑, 也不让渲染期发起网络请求。
#
# 注意: 本目录保持上游原样, 不改代码; 集成适配全部在插件根 bsai_h3_hourglass.py,
#       便于跟随上游更新 diff。上游已有外部安装的同名节点时互不冲突(名字空间不同)。

from .hourglass import DetailMemory, FaceProbe, Hourglass  # noqa: F401
from .tokens import DetailMap, adaptive_groups, detail_score, merged_groups, split_cells, top_cells  # noqa: F401

__all__ = [
    "Hourglass",
    "FaceProbe",
    "DetailMemory",
    "DetailMap",
    "merged_groups",
    "adaptive_groups",
    "split_cells",
    "top_cells",
    "detail_score",
]
