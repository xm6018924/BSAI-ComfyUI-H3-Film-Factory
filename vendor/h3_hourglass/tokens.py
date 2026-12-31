"""How native MiniMax-H3 tokens are grouped into 2 x 2 cells, and which cells stay native."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class Groups:
    """Tokens of one generated video: one ``(tokens, parts)`` tensor of native row indices per token size."""

    index: list[Tensor]

    def positions(self, native: Tensor) -> Tensor:
        """Rotary positions ``(rows, 3)`` of the native rows -> one per token: the mean of the positions it covers."""
        return torch.cat([native[i.to(native.device)].mean(1) for i in self.index])


def merged_groups(steps: int, height: int, width: int) -> Groups:
    """Every 2 x 2 cell of a video of ``steps`` latent steps and ``height`` x ``width`` latent pixels as one token."""
    rows, cols = height // 2, width // 2
    if rows % 2 or cols % 2:
        raise ValueError(f"Token Hourglass needs a width and height that are multiples of 64 px (this one is {width * 16} x {height * 16}).")
    r = torch.arange(rows).reshape(rows // 2, 2, 1, 1)
    c = torch.arange(cols).reshape(1, 1, cols // 2, 2)
    cells = (r * cols + c).permute(0, 2, 1, 3).reshape(-1, 4)
    offsets = (torch.arange(steps) * rows * cols)[:, None, None]
    return Groups([(offsets + cells[None]).reshape(-1, 4)])


def split_cells(groups: Groups, chosen: Tensor) -> Groups:
    """The ``chosen`` cells go back to native tokens, the other ones stay merged."""
    index = groups.index[0]
    if not bool(chosen.any()):
        return groups
    parts = [index[chosen].reshape(-1, 1)]
    if not bool(chosen.all()):
        parts.append(index[~chosen])
    return Groups(parts)


def top_cells(score: Tensor, percent: float) -> Tensor:
    """Mask of the ``percent`` cells with the highest score."""
    chosen = torch.zeros(score.numel(), dtype=torch.bool)
    count = round(score.numel() * percent / 100.0)
    if count > 0:
        chosen[score.reshape(-1).topk(count).indices.cpu()] = True
    return chosen


def detail_score(x0: Tensor) -> Tensor:
    """Clean estimate ``(1, C, T, H, W)`` -> how much each cell varies, ``(T, H/4, W/4)``."""
    x = x0[0].float()
    x = x / x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    mean = F.avg_pool2d(x.transpose(0, 1), 4)
    score = (F.avg_pool2d(x.transpose(0, 1).square(), 4) - mean.square()).clamp(min=0).mean(1)
    # an edge that moves reaches the neighbouring cells and latent steps
    near = F.max_pool3d(score[None, None], 3, stride=1, padding=1)[0, 0]
    return score + 0.5 * near


class DetailMap:
    """Keeps the clean estimate of the last step, to find the busy cells of the next one."""

    def __init__(self, percent: float) -> None:
        self.percent = float(percent)
        self.x0: Tensor | None = None
        self.sigma = 0.0

    def current(self, shape: tuple[int, ...], sigma: float) -> Tensor | None:
        if self.x0 is not None and (sigma > self.sigma + 1e-6 or tuple(self.x0.shape) != tuple(shape)):
            self.x0 = None  # a new run
        return self.x0

    def remember(self, x: Tensor, velocity: Tensor, sigma: float) -> None:
        self.x0, self.sigma = (x.float() - sigma * velocity.float()).detach(), sigma


def adaptive_groups(groups: Groups, fine: Tensor, percent: float, faces: Tensor | None = None,
                    detail: Tensor | None = None, hierarchical: bool = False, steps: int = 1,
                    consistency: float = 0.0, x0: Tensor | None = None, protection: float = 0.0,
                    monitor: Tensor | None = None) -> Groups:
    """Spend three extra tokens per budgeted cell, or trade one such cell for three pairs of pairs."""
    cells = groups.index[0]
    count = round(len(cells) * percent / 100)
    if count == 0 or (count == len(cells) and monitor is None):
        return split_cells(groups, torch.full((len(cells),), count > 0, dtype=torch.bool))

    # Chunk the gather and fp32 normalization to bound temporary memory on long videos.
    scores = []
    for chunk in cells.to(fine.device).split(512):
        a, b, c, d = F.normalize(fine[chunk].float(), dim=-1, eps=1e-6).unbind(1)
        # Each column sums the two cosines of one possible pairing.
        scores.append(torch.stack([(a*b + c*d).sum(-1), (a*c + b*d).sum(-1),
                                   (a*d + b*c).sum(-1)], dim=1))
    pairs = torch.cat(scores).cpu()
    risk = 1 - pairs.sum(1) / 6
    if steps > 1 and protection and x0 is not None:
        # Absolute change in the previous clean estimate, pooled over each 4x4 latent cell.
        change = x0[0].float().diff(dim=1).abs().mean(0)
        change = F.avg_pool2d(change, 4).flatten(1).cpu()
        motion = torch.zeros_like(risk).view(steps, -1)
        motion[1:] = change
        motion[:-1] = torch.maximum(motion[:-1], change)
        risk = risk.lerp(motion.flatten() / motion.max().clamp_min(1e-6), protection) if motion.max() > 0 else risk
    if steps > 1 and consistency:
        grid = risk.view(steps, -1)
        smooth = F.avg_pool1d(grid.T[None], 3, 1, 1, count_include_pad=False)[0].T
        risk = grid.lerp(smooth, consistency).flatten()
    # Rank by dissimilarity within each priority tier. Faces take precedence over detail.
    priority = torch.zeros_like(risk)
    if faces is not None:
        priority += 2 * faces
    if detail is not None:
        priority += detail
    if monitor is not None:
        # Stable sorting keeps all probes first and in raster order.
        risk[monitor] = 0
        priority[monitor] = 5
    order = (risk + 3 * priority).argsort(descending=True, stable=True)
    # Reserve native cells for faces before converting any remaining budget to pairs.
    reserved = int(faces.sum()) if faces is not None else 0
    if monitor is not None:
        reserved = int((monitor | faces).sum()) if faces is not None else int(monitor.sum())
    trades = min(count // 2, max(0, count - reserved), (len(cells) - count) // 2) if hierarchical else 0
    native = count - trades
    end = native + 3 * trades
    index = [cells[order[:native]].reshape(-1, 1)]
    if trades:
        middle = order[native:end]
        patterns = torch.tensor([[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]])
        pattern = patterns[pairs[middle].argmax(1)]
        index.append(cells[middle].gather(1, pattern).reshape(-1, 2))
    if end < len(cells):
        index.append(cells[order[end:]])
    return Groups(index)
