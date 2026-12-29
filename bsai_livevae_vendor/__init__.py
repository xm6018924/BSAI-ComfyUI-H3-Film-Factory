# -*- coding: utf-8 -*-
"""BSAI LiveVAE-H3 —— LiveVAE 因果窗口流式 VAE 的纯 PyTorch 移植（插件内置 vendor）。

上游: MeiGen-AI/LiveVAE (arXiv 2611.34912, Apache-2.0 / MiniMax-H3 社区许可)。
上游实现依赖 natten 0.21 + triton + torch 2.7.1（Linux x86_64 预编译轮子），
本机是 Windows + torch 2.11 + py3.13，无法安装，因此这里只替换「注意力内核」：

  - 因果窗口注意力改为 PyTorch 精确等价实现（按 kh×kw 邻域 gather + 分块 softmax，
    边界按 NATTEN 语义「窗口向内收缩、不补零」，与上游 log-sum-exp 合并口径一致）；
  - 去掉 torch.compile / FP8 / fused Triton 路径（权重仍是官方 BF16 checkpoint）。

其余（Patchify/Unpatchify、RoPE3D、流式 KV cache、编码器/解码器主体、
逐 latent 生成的帧口径 frames_per_latent=[1,4,4,4,4]）与上游逐行对齐。
"""
from .model import LiveVAEDecoder, LiveVAEEncoder, latent_span, first_frame

__all__ = ["LiveVAEEncoder", "LiveVAEDecoder", "latent_span", "first_frame"]