"""Vendored Tela native engine for the BSAI H3 Film Factory.

This package is a self-contained copy of the runtime bridge that used to live in
the ComfyUI-Mie-Tela plugin: the H3 ABI worker, the refine request packer, the
subprocess plumbing and the runtime locator. Nothing here imports from the
plugin directory, so the factory keeps working after the plugin is removed.

Runtime binaries are expected under ``<install root>\\tela_runtime`` (or the
folder named by ``BSAI_TELA_RUNTIME`` / ``TELA_EXECUTABLE``).
"""

from .media import AUDIO_VAE, ENCODER, PIKA_KNOTS, PIKA_REF2VA, VIDEO_VAE
from .refine_request import AUDIO_SHIFT, VIDEO_SHIFT, simple_refine_sigmas
from .runtime import runtime_info

__all__ = [
    "AUDIO_SHIFT", "AUDIO_VAE", "ENCODER", "PIKA_KNOTS", "PIKA_REF2VA", "VIDEO_SHIFT",
    "VIDEO_VAE", "runtime_info", "simple_refine_sigmas",
]