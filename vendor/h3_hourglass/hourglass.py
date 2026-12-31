"""Token hourglass: native 1x2x2 tokens in the first and last blocks, merged 2x2 cells (1x4x4) in the middle ones.

Needs no training. The middle blocks see the mean of every cell; what they add to a cell is given back to its four
native tokens, which keep their own detail from the first blocks (``fine + up(coarse_out - coarse_in)``).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.minimax.model import rope_rotation_table

from .dynamic import DynamicPlan, EarlyExitPlan
from .monitor import cell_map, sprite, step_of
from .sized_attention import override, preserve_prefix
from .tokens import adaptive_groups, DetailMap, detail_score, merged_groups, split_cells, top_cells


log = logging.getLogger(__name__)
PROBE_BLOCK = 28
PROBE_FILE = Path(__file__).with_name("face_probe.safetensors")


class FaceProbe:
    """Linear read-out of the hidden state that tells which cells show a small face; used by the next step."""

    def __init__(self, percent: float, direction: torch.Tensor | None = None) -> None:
        self.percent = float(percent)
        self.direction = load_file(PROBE_FILE)["direction"] if direction is None else direction
        self.score: torch.Tensor | None = None
        self.sigma = 0.0

    def cells(self, count: int, sigma: float) -> torch.Tensor | None:
        if self.score is not None and (sigma > self.sigma + 1e-6 or self.score.numel() != count):
            self.score = None  # a new run
        return None if self.score is None else top_cells(self.score, self.percent)

    def read(self, hidden: torch.Tensor, index: list[torch.Tensor], rows: int, cols: int, sigma: float) -> None:
        """``hidden``: video tokens of a mixed plan. A native cell scores the mean of its four tokens."""
        direction = self.direction = self.direction.to(hidden.device)
        steps = sum(cells.numel() for cells in index) // (rows * cols)
        score = torch.zeros(steps * (rows // 2) * (cols // 2), device=hidden.device)
        used = (direction != 0).float()
        for cells, h in zip(index, hidden.split([cells.shape[0] for cells in index])):
            first = cells[:, 0]
            t, row, col = first // (rows * cols), first % (rows * cols) // cols, first % cols
            cell = t * (rows // 2) * (cols // 2) + row // 2 * (cols // 2) + col // 2
            part = []
            for piece in h.split(8192):
                piece = piece.float() * used
                part.append(piece @ direction / piece.square().mean(-1).sqrt().clamp(min=1e-6))
            score.index_add_(0, cell, torch.cat(part) * (cells.shape[1] / 4))
        self.score, self.sigma = score, sigma


class DetailMemory:
    """What the middle blocks add to each native token beyond the mean of its cell, kept from the last native step.

    Neighbouring steps of a deterministic sampler ask for nearly the same fine detail, so merged steps reuse it."""

    def __init__(self, every: int) -> None:
        self.every = int(every)
        self.runs: dict = {}

    def is_native(self, key, sigma: float, tokens: int) -> bool:
        """Counts the steps of this run; ``key`` tells positive and negative conditioning apart."""
        run = self.runs.get(key)
        if run is None or sigma > run.sigma + 1e-6 or run.tokens != tokens:
            run = self.runs[key] = SimpleNamespace(sigma=sigma, tokens=tokens, step=0, fine=None)
        elif sigma < run.sigma - 1e-6:
            run.sigma, run.step = sigma, run.step + 1
        return run.fine is None or run.step % self.every == 0

    def store(self, key, change: torch.Tensor, cells: torch.Tensor) -> None:
        mean = change[cells[:, 0]].clone()
        for part in range(1, cells.shape[1]):
            mean += change[cells[:, part]]
        mean /= cells.shape[1]
        for part in range(cells.shape[1]):
            change.index_add_(0, cells[:, part], mean, alpha=-1)
        self.runs[key].fine = change

    def fine(self, key) -> torch.Tensor:
        return self.runs[key].fine


class Hourglass:
    """Replacement of the blocks ``first .. blocks - last - 1``; one instance serves one patched model."""

    def __init__(self, dm, first: int, last: int, start_sigma: float = 1.0, end_sigma: float = 0.0, keep_norm: bool = False,
                 detail_percent: float = 0.0, faces: FaceProbe | None = None,
                 memory: DetailMemory | None = None, size_bias: float = 0.0, light: int = 0,
                 adaptive_percent: float = 0.0, hierarchical: bool = False, preserve_audio: int = 0,
                 temporal_protection: float = 0.0, temporal_consistency: float = 0.0,
                 dynamic=False, monitor_percent=5., check_interval=4, min_preserve=10.,
                 max_preserve=40., sensitivity=.5, max_transitions=3, early_exit=False, exit_threshold=.25,
                 opening_budget=0., finishing_budget=0., detail_gain=1.):
        self.dm, self.begin, self.stop = dm, first, len(dm.blocks) - last - 1
        self.notify = None
        self.picture: dict = {}
        self.merge_at = min(self.stop + 1, first + preserve_audio)
        self.opening_budget, self.finishing_budget = opening_budget, finishing_budget
        self.detail_gain = detail_gain
        self.early_exit = early_exit
        self.exit_threshold = exit_threshold
        self.exited = False
        if early_exit:
            dynamic = False
            if not adaptive_percent:
                raise ValueError("Early Exit needs adaptive_percent above zero. Try 20 to monitor existing native cells.")
        if dynamic and not 0 < monitor_percent <= min_preserve <= max_preserve <= 100:
            raise ValueError("Dynamic Hourglass requires 0 < monitor_percent <= min_preserve <= max_preserve <= 100.")
        self.dynamic = dynamic
        self.settings = (monitor_percent, check_interval, min_preserve, max_preserve, sensitivity, max_transitions)
        self.plan = None
        self.remerge = False
        self.temporal_protection = temporal_protection
        self.temporal_consistency = temporal_consistency
        self.start_sigma, self.end_sigma, self.keep_norm = start_sigma, end_sigma, keep_norm
        self.adaptive_percent, self.hierarchical = adaptive_percent, hierarchical
        self.detail = DetailMap(detail_percent) if detail_percent > 0 or (temporal_protection and (adaptive_percent or dynamic)) else None
        self.faces, self.memory = faces, memory
        self.size_bias, self.light = float(size_bias), int(light)
        self.cells: tuple | None = None
        self.state: SimpleNamespace | None = None

    def budget(self, options):
        """Apply endpoint overrides only when the sampler identifies the schedule."""
        default = self.adaptive_percent
        if not (self.opening_budget or self.finishing_budget):
            return default
        schedule, sigmas = options.get("sample_sigmas"), options.get("sigmas")
        if schedule is None or sigmas is None or len(schedule) < 2:
            return default
        sigma = float(sigmas.flatten()[0])
        if self.opening_budget and math.isclose(sigma, float(schedule[0]), abs_tol=1e-5):
            return self.opening_budget
        if self.finishing_budget and math.isclose(sigma, float(schedule[-2]), abs_tol=1e-5):
            return self.finishing_budget
        return default

    def merge(self, args: dict) -> SimpleNamespace | None:
        h, layout, options = args["img"], args["layout"], args["transformer_options"]
        sigmas = options.get("sigmas")
        if sigmas is not None and not self.end_sigma <= float(sigmas.flatten()[0]) <= self.start_sigma:
            return None
        _, steps, height, width, _ = layout.signature
        va, vb, _ = layout.segments[-1]
        rows, cols = height // 2, width // 2
        if vb - va != steps * rows * cols:
            return None
        if torch.is_tensor(args["mod_segments"][-1][2]):
            raise ValueError("Token hourglass does not support a denoise mask on the video.")
        groups = merged_groups(steps, height, width)
        sigma = float(sigmas.flatten()[0]) if sigmas is not None else 0.0
        key = tuple(options.get("cond_or_uncond", ()))
        if self.memory is not None and self.memory.is_native(key, sigma, vb - va):
            return SimpleNamespace(native=True, fine=h[va:vb].clone(), va=va, key=key, cells=groups.index[0].to(h.device),
                                   rows=rows, cols=cols, sigma=sigma)
        keep = torch.zeros(groups.index[0].shape[0], dtype=torch.bool)
        detail = found = x0 = None
        if self.detail is not None:
            x0 = self.detail.current((1, 24, steps, height, width), sigma)
            if x0 is not None and self.detail.percent:
                detail = top_cells(detail_score(x0), self.detail.percent)
                keep |= detail
        budget = self.budget(options)
        restart = self.plan is not None
        if self.dynamic and not restart:
            self.plan = DynamicPlan(keep.numel(), steps, budget, *self.settings, sigma)
        if self.faces is not None:
            found = self.plan.faces if restart else self.faces.cells(keep.numel(), sigma)
            if found is not None:
                keep |= found
        plan = self.plan
        if plan is not None:
            plan.faces = found
        if plan is not None or budget > 0:
            percent = plan.percent if plan else budget
            groups = adaptive_groups(groups, h[va:vb], percent, found, detail, self.hierarchical,
                                     steps, self.temporal_consistency, x0, self.temporal_protection,
                                     plan.mask if plan else None)
        else:
            groups = split_cells(groups, keep)
        positions = torch.cat([layout.position_ids[:va], groups.positions(layout.position_ids[va:vb])])
        fine = h[va:vb]
        index = [cells.to(h.device) for cells in groups.index]
        if self.notify:
            self.picture = self._panel(lambda: {"map": cell_map(groups.index, steps, rows, cols, found)})
        merged = []
        for cells in index:
            parts = cells.shape[1]
            coarse = fine[cells[:, 0]].clone()
            for part in range(1, parts):
                coarse += fine[cells[:, part]]
            coarse /= parts
            if self.keep_norm and parts > 1:
                size = sum(fine[cells[:, part]].float().norm(dim=-1, keepdim=True) for part in range(parts)) / parts
                coarse *= (size / coarse.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(coarse.dtype)
            merged.append(coarse)
        before = torch.cat(merged)
        if plan is not None and not restart:
            plan.previous = plan.sample(before)
        if self.early_exit and groups.index[0].shape[1] == 1 and len(groups.index) > 1:
            self.plan = EarlyExitPlan(groups.index[0], keep.numel(), rows * cols, self.settings[0],
                                      self.settings[1], self.exit_threshold, sigma, before)
        attention = None
        if self.size_bias > 0:
            attention = override(torch.cat([h.new_zeros(va, dtype=torch.float32)] + [
                torch.full((cells.shape[0],), self.size_bias * math.log(cells.shape[1]), device=h.device) for cells in index]))
        self.cells = (index, va) if self.light else None
        a, _, row = args["mod_segments"][-1]
        return SimpleNamespace(
            native=False, key=key, attention=attention, fine=fine.clone(), before=before, index=index, va=va, rows=rows, cols=cols, sigma=sigma, h=torch.cat([h[:va], before]),
            mod_segments=[*args["mod_segments"][:-1], (a, a + before.shape[0], row)],
            rope_freqs=rope_rotation_table(self.dm.rope_freqs(positions, h.device), h.dtype),
        )

    def split(self, state: SimpleNamespace, h: torch.Tensor, final=True) -> torch.Tensor:
        change = h[state.va :] - state.before
        change = change.split([cells.shape[0] for cells in state.index])
        for cells, delta in zip(state.index, change):
            if self.detail_gain != 1 and cells.shape[1] > 1:
                # Scale deviations around the original mean. Preserve the decoded group
                # mean even when keep_norm rescaled the coarse transformer input.
                for idx, update in zip(cells.split(512), delta.split(512)):
                    original = state.fine[idx].float()
                    center = original.mean(1, keepdim=True)
                    adjusted = original + (self.detail_gain - 1) * (original - center) + update[:, None]
                    state.fine[idx] = adjusted.to(state.fine.dtype)
                continue
            for part in range(cells.shape[1]):
                state.fine.index_add_(0, cells[:, part], delta)
        if final and self.memory is not None:
            detail = self.memory.fine(state.key)
            for cells in state.index:
                if cells.shape[1] > 1:
                    for part in range(cells.shape[1]):
                        state.fine.index_add_(0, cells[:, part], detail[cells[:, part]])
        return torch.cat([h[: state.va], state.fine])

    def _panel(self, make) -> dict:
        """Optional panel data. A problem here must not interrupt a sampling job."""
        try:
            return make()
        except Exception as exc:
            log.debug("[Hourglass] panel data skipped: %s", exc)
            return {}

    def _will_merge(self, options) -> bool:
        """Grow removes the merging blocks from its draft and native steps."""
        sigmas = options.get("sigmas")
        inside = sigmas is None or self.end_sigma <= float(sigmas.flatten()[0]) <= self.start_sigma
        block = options.get("patches_replace", {}).get("dit", {}).get(("double_block", self.merge_at))
        return inside and getattr(block, "__module__", None) == __name__

    def _live_options(self, options):
        """Instrument this forward only, after Grow has removed any bypassed merges."""
        patches = options.get("patches_replace", {})
        blocks = dict(patches.get("dit", {}))
        total = len(self.dm.blocks)

        def wrap(index, inner):
            def report(args, extra):
                out = (inner(args, extra) if inner is not None
                       else extra["original_block"](args))
                state = self.state
                if state is not None and not state.native:
                    self.notify(stage="Merged", block=index, total=total,
                                fine=state.fine.shape[0], kept=state.before.shape[0])
                else:
                    self.notify(stage="Native", block=index, total=total)
                return out
            return report

        for index in range(3, total-1, 4):
            key = ("double_block", index)
            blocks[key] = wrap(index, blocks.get(key))
        return dict(options, patches_replace=dict(patches, dit=blocks))

    def wrapper(self, executor, x, timestep, *args, **kwargs):
        """Closes the memory graph (merged blocks allocate other sizes) and keeps x0 to find the detail of the next step."""
        comfy.model_prefetch.malloc_graph_end()
        if self.notify:
            total = len(self.dm.blocks)
            options = args[1] if len(args) >= 2 else kwargs.get("transformer_options", {})
            merging = self._will_merge(options)
            info = dict(self._panel(lambda: step_of(options)), total=total, merging=merging)
            self.notify(stage="Starting", block=-1, begin=self.merge_at, stop=self.stop, **info)
            if len(args) >= 2:
                args = (args[0], self._live_options(args[1]), *args[2:])
            elif "transformer_options" in kwargs:
                kwargs["transformer_options"] = self._live_options(kwargs["transformer_options"])
            start = time.perf_counter()
        out = executor(x, timestep, *args, **kwargs)
        if self.notify:
            def finished():
                video, sigma = x[0], float(timestep.flatten()[0]) / 1000.0
                picture = sprite(video.float() - sigma * out[0].float())  # waits for the GPU, so the time below is real
                _, _, steps, height, width = video.shape
                return {"picture": picture, "tokens": steps * (height // 2) * (width // 2),
                        "size": [width * 16, height * 16], "seconds": round(time.perf_counter() - start, 2)}
            self.notify(stage="Complete", block=total - 1, **info, **self._panel(finished))
        if self.detail is not None:
            self.detail.remember(x[0], out[0], float(timestep.flatten()[0]) / 1000.0)
        return out

    def transition(self, args, extra, index):
        """Keep native hidden states and positions until the first regular merge."""
        opts, layout = args["transformer_options"], args["layout"]
        sigmas = opts.get("sigmas")
        sigma = float(sigmas.flatten()[0]) if sigmas is not None else 0.0
        va, vb, kind = layout.segments[-1]
        _, steps, height, width, _ = layout.signature
        if (kind != "video" or vb - va != steps * (height // 2) * (width // 2)
                or (sigmas is not None and not self.end_sigma <= sigma <= self.start_sigma)
                or (not self.dynamic and self.adaptive_percent >= 100) or torch.is_tensor(args["mod_segments"][-1][2])):
            return extra["original_block"](args)
        key = tuple(opts.get("cond_or_uncond", ()))
        if self.memory is not None and self.memory.is_native(key, sigma, vb - va):
            return extra["original_block"](args)
        # One rotating representative per cell for video queries, all prefix keys retained.
        cells = merged_groups(steps, height, width).index[0]
        keys = torch.cat((torch.arange(va), va + cells[:, (index - self.begin) % 4])).to(args["img"].device)
        options = {**opts, "optimized_attention_override": preserve_prefix(va, keys)}
        return extra["original_block"]({**args, "transformer_options": options})

    def block(self, index: int):
        def replace(args, extra):
            if index < self.merge_at:
                return self.transition(args, extra, index)
            if index == self.merge_at:
                self.exited = False
                self.plan, self.remerge, self.cells = None, False, None
            if index == self.merge_at or self.remerge:
                self.remerge = False
                self.state = self.merge(args)
                if self.notify:
                    state = self.state
                    if state is None or state.native:
                        self.notify(stage="Native", block=index, total=len(self.dm.blocks))
                    else:
                        self.notify(stage="Merge", block=index, total=len(self.dm.blocks),
                                    fine=state.fine.shape[0], kept=state.before.shape[0], **self.picture)
            state = self.state
            if state is None:
                # The probe can fall after the exit. Read it on the restored native layout.
                if self.exited and self.faces is not None and index == min(max(PROBE_BLOCK, self.merge_at), self.stop):
                    va, vb, _ = args["layout"].segments[-1]
                    _, _, height, width, _ = args["layout"].signature
                    video = args["img"][va:vb]
                    every = torch.arange(len(video), device=video.device)[:, None]
                    self.faces.read(video, [every], height // 2, width // 2, self.exit_sigma)
                return extra["original_block"](args)
            if state.native:
                if self.faces is not None and index == min(max(PROBE_BLOCK, self.merge_at), self.stop):
                    every = torch.arange(state.fine.shape[0], device=state.fine.device)[:, None]
                    self.faces.read(args["img"][state.va :], [every], state.rows, state.cols, state.sigma)
                out = extra["original_block"](args)
                if index == self.stop:
                    self.state = None
                    self.memory.store(state.key, out["img"][state.va :] - state.fine, state.cells)
                return out
            h = state.h if state.h is not None else args["img"]
            state.h = None
            if self.faces is not None and index == min(max(PROBE_BLOCK, self.merge_at), self.stop):
                self.faces.read(h[state.va :], state.index, state.rows, state.cols, state.sigma)
            inner = {**args, "img": h, "mod_segments": state.mod_segments, "rope_freqs": state.rope_freqs}
            if state.attention is not None:
                inner["transformer_options"] = {**args["transformer_options"], "optimized_attention_override": state.attention}
            h = extra["original_block"](inner)["img"]
            if index == self.stop:
                self.state = None
                self.plan = None
                h = self.split(state, h)
                if self.notify:
                    self.notify(stage="Restored", block=index, total=len(self.dm.blocks),
                                fine=state.fine.shape[0], kept=state.before.shape[0])
            elif self.plan is not None and (index - self.merge_at + 1) % self.plan.interval == 0:
                if self.plan.check(h[state.va:], index):
                    self.state = None
                    if self.early_exit:
                        self.exited, self.exit_sigma = True, state.sigma
                        self.plan, self.cells = None, None
                    else:
                        self.remerge = True
                    # Cached corrections cover the full middle range and cannot be applied to a prefix.
                    h = self.split(state, h, final=False)
                    if self.notify:
                        self.notify(stage="Early exit" if self.early_exit else "Regroup",
                                    block=index, total=len(self.dm.blocks))
            return {"img": h}

        return replace

    def light_block(self, index: int):
        """Native tokens again, but every merged cell offers one key (another of its tokens in each block) counted as four."""

        def replace(args, extra):
            if self.cells is None:
                return extra["original_block"](args)
            groups, va = self.cells
            if index == self.stop + self.light:
                self.cells = None
            device = args["img"].device
            keys, sizes = [torch.arange(va, device=device)], [torch.zeros(va, device=device)]
            for cells in groups:
                keys.append(cells[:, index % cells.shape[1]] + va)
                sizes.append(torch.full((cells.shape[0],), math.log(cells.shape[1]), device=device))
            options = {**args["transformer_options"], "optimized_attention_override": override(torch.cat(sizes), torch.cat(keys))}
            return extra["original_block"]({**args, "transformer_options": options})

        return replace
