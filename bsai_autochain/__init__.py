# -*- coding: utf-8 -*-
"""BSAI 电影工厂内置 · 自动续排看护器包。

代码随插件一起发布，全部相对路径，运行时数据落到 ComfyUI/user/bsai_autochain。
托管入口见插件根 ``autochain_host.py``（子进程托管 + 内置控制节点 + server 路由）。
"""
from . import watchdog  # noqa: F401

__all__ = ["watchdog"]
