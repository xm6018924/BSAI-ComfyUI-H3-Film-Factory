"""Data for the live panels of the nodes. Nothing here changes the sampling."""

from __future__ import annotations

import base64
import io

import torch
from PIL import Image

FRAMES = 8


def picked_frames(steps: int, limit: int = FRAMES) -> list[int]:
    """Latent frames shown in the panel, spread over the whole clip."""
    count = min(steps, limit)
    return [round(i * (steps - 1) / max(1, count - 1)) for i in range(count)]


def sprite(x0: torch.Tensor) -> dict:
    """Clean estimate ``(1, 24, T, H, W)`` -> a strip of small approximate frames, one pixel per latent pixel."""
    from comfy.latent_formats import MiniMaxH3Video

    frames = picked_frames(x0.shape[2])
    z = x0[0, :, frames].float()
    factors = torch.tensor(MiniMaxH3Video.latent_rgb_factors, device=z.device)
    bias = torch.tensor(MiniMaxH3Video.latent_rgb_factors_bias, device=z.device)
    rgb = ((torch.einsum("cthw,cr->thwr", z, factors) + bias + 1) * 127.5).clamp(0, 255).byte().cpu()
    strip = torch.cat(list(rgb), dim=1).numpy()
    file = io.BytesIO()
    Image.fromarray(strip).save(file, "JPEG", quality=82)
    return {"image": "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode(),
            "frames": len(frames), "width": x0.shape[4], "height": x0.shape[3]}


def cell_map(index: list[torch.Tensor], steps: int, rows: int, cols: int, faces: torch.Tensor | None = None) -> dict:
    """What each 2 x 2 cell became: 0 one token, 1 two tokens, 2 four tokens, 3 four tokens because of a face."""
    high, wide = rows // 2, cols // 2
    kind = torch.zeros(steps * high * wide, dtype=torch.uint8)
    for cells in index:
        first = cells[:, 0].cpu()
        t, row, col = first // (rows * cols), first % (rows * cols) // cols, first % cols
        kind[t * high * wide + row // 2 * wide + col // 2] = {1: 2, 2: 1, 4: 0}[cells.shape[1]]
    if faces is not None:
        kind[(kind == 2) & faces.cpu()] = 3
    share = (kind.bincount(minlength=4).float() / kind.numel()).tolist()
    shown = kind.view(steps, -1)[picked_frames(steps)]
    return {"rows": high, "cols": wide, "frames": shown.shape[0], "share": [round(s, 4) for s in share],
            "cells": base64.b64encode(shown.numpy().tobytes()).decode()}


def step_of(options: dict) -> dict:
    """Position in the schedule, when the sampler tells it."""
    schedule, sigmas = options.get("sample_sigmas"), options.get("sigmas")
    if schedule is None or sigmas is None or len(schedule) < 2:
        return {}
    sigma = float(sigmas.flatten()[0])
    step = int((schedule[:-1].float().cpu() - sigma).abs().argmin())
    return {"step": step + 1, "steps": len(schedule) - 1, "sigma": round(sigma, 4)}


def notify(node_id, **data) -> None:
    """Send one panel message to the browser that started the run."""
    try:
        from server import PromptServer

        server = PromptServer.instance
        if server is not None and server.client_id:
            server.send_sync("h3-grow-monitor", dict(data, node=str(node_id)), server.client_id)
    except Exception:
        return  # a disconnected browser must not interrupt a sampling job
