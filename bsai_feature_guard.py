"""
bsai_feature_guard.py — 电影工厂全局功能闸门
============================================
2026-12-10 用户指令:
  「屏蔽所有的时间分块功能, 直到明确下达打开指令。否则不管用户选择哪种
    渲染管线, 都默认禁用时间分块。」

本文件是**唯一开关**。消费方:
  - extender.py                     : 主节点入参归一化 + _sample_h3 门控
  - bsai_h3_temporal_chunks.py      : plan_temporal_segments 兜底单段
  - bsai_h3_3dlatent_upscale.py     : 3D Latent 分块超清的 chunk_length
  - web/extender.js                 : BSAI_TEMPORAL_CHUNK_OFF (前端同步)

恢复方式(用户下指令后):
  把 TEMPORAL_CHUNK_DISABLED 改为 False, 同时把 extender.js 里的
  BSAI_TEMPORAL_CHUNK_OFF 改为 false, 重启 ComfyUI 即恢复原有时间分块逻辑。
"""

# True = 全插件时间分块屏蔽(当前状态)
# False = 恢复原有时间分块逻辑
TEMPORAL_CHUNK_DISABLED = True

# 便于日志追溯的标记
TEMPORAL_CHUNK_DISABLED_REASON = "user-instruction-2026-12-10"


def temporal_chunk_disabled() -> bool:
    """时间分块是否处于全局屏蔽状态。"""
    return bool(TEMPORAL_CHUNK_DISABLED)