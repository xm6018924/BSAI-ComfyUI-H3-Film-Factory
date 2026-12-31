"""Per-denoising-step budget controller. No extra transformer evaluations."""
import logging
import math

import torch

log = logging.getLogger(__name__)


class DriftMonitor:
    def drift(self, h):
        current = self.sample(h)
        # A shared update cannot change within-cell differences. Measure how much
        # the monitored native updates depart from that approximation.
        stats = []
        for now, old in zip(current.split(128), self.previous.split(128)):
            x = old.float()
            delta = now.float() - x
            residual = delta - delta.mean(1, keepdim=True)
            contrast = x - x.mean(1, keepdim=True)
            stats.append(torch.stack([residual.square().mean((1, 2)), contrast.square().mean((1, 2)),
                                      x.square().mean((1, 2))], 1))
        self.previous = current
        error, contrast, scale = torch.cat(stats).unbind(1)
        drift = (error / (contrast + .01 * scale + 1e-12)).sqrt().cpu()
        # Give short bursts of high drift some weight even in a long clip.
        sums = torch.zeros(int(self.frames[-1]) + 1).scatter_add_(0, self.frames, drift)
        means = sums / self.frames.bincount().clamp_min(1)
        score = float(.75 * drift.mean() + .25 * means.max())
        if not math.isfinite(score):
            raise ValueError("Non-finite Dynamic Hourglass monitor score")
        return score


class DynamicPlan(DriftMonitor):
    def __init__(self, total, steps, initial, monitor, interval, low, high, sensitivity, limit, sigma):
        self.low, self.high = low, high
        self.interval, self.limit = interval, limit
        self.sensitivity, self.sigma = sensitivity, sigma
        self.percent = min(high, max(low, initial or 20.0))
        self.changes = 0
        # Sample the same spatial strata across latent frames, without touching sampler RNG.
        width = total // steps
        count = min(round(total * low / 100), max(1, round(total * monitor / 100)))
        if not count:
            raise ValueError("Dynamic Hourglass needs at least one monitored cell. Increase min_preserve.")
        self.mask = torch.zeros(total, dtype=torch.bool)
        # Distribute any remainder across time. Center each sample in its spatial stratum.
        for t in range(steps):
            n = (t + 1) * count // steps - t * count // steps
            if n:
                self.mask[t * width + (2 * torch.arange(n) + 1) * width // (2 * n)] = True
        self.frames = self.mask.nonzero().flatten() // width
        self.rows = 4 * count
        self.previous = None
        self.faces = None
        log.info("[Hourglass] sigma=%.4f monitor=%d/%d initial=%.1f%%", sigma, count, total, self.percent)

    def sample(self, h):
        # The selector always places monitored cells first, in raster order.
        return h[:self.rows].detach().reshape(-1, 4, h.shape[-1]).clone()

    def check(self, h, block):
        score = self.drift(h)
        # Experimental response curve. Normalize for the number of blocks observed.
        strength = min(1., score * (1 + 6 * self.sensitivity) / math.sqrt(self.interval))
        target = self.low + (self.high - self.low) * strength
        target = min(self.high, max(self.low, round(target)))
        change = self.changes < self.limit and abs(target - self.percent) >= min(3, self.high - self.low) and target != self.percent
        log.info("[Hourglass] block=%d drift=%.4f budget=%.1f%% target=%.1f%% %s",
                 block, score, self.percent, target, "regroup" if change else "hold")
        if change:
            self.percent = target
            self.changes += 1
        return change


class EarlyExitPlan(DriftMonitor):
    """Observe cells already selected by the static plan, preserving its exact token layout."""

    def __init__(self, native, total, frame_tokens, monitor, interval, threshold, sigma, before):
        # Each consecutive quartet of singleton rows represents one unmerged cell.
        first = native.reshape(-1, 4)[:, 0]
        count = min(len(first), max(1, round(total * monitor / 100)))
        ranks = (2 * torch.arange(count) + 1) * len(first) // (2 * count)
        chosen = first.argsort()[ranks]
        self.frames = first[chosen] // frame_tokens
        self.indices = chosen.to(before.device)
        self.native_rows = len(native)
        self.interval = interval
        self.threshold = threshold
        self.previous = self.sample(before)
        log.info("[Hourglass] sigma=%.4f early_exit monitor=%d/%d threshold=%.4f",
                 sigma, count, total, threshold)

    def sample(self, h):
        return h[:self.native_rows].detach().reshape(-1, 4, h.shape[-1]).index_select(0, self.indices)

    def check(self, h, block):
        score = self.drift(h)
        exit_now = score >= self.threshold
        log.info("[Hourglass] block=%d drift=%.4f threshold=%.4f %s",
                 block, score, self.threshold, "exit_to_native" if exit_now else "hold")
        return exit_now
