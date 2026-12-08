# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import math


class InverseSquareRootParamScheduler:
    def __init__(
        self,
        base_lr: float,
        warmup_steps: int,
        cooldown_steps: int,
        timescale: int,
    ):
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.cooldown_steps = cooldown_steps
        self.timescale = timescale

    def __call__(self, step: int, where: float):
        lr = self.base_lr

        if where > 0:
            total_steps = step / where
            progress = (step - self.warmup_steps) / float(
                total_steps - self.warmup_steps
            )
            progress = max(min(progress, 1), 0)
        else:
            progress = 0
            total_steps = 1

        shift = self.timescale - self.warmup_steps
        if self.warmup_steps < step:
            lr = lr / math.sqrt((step + shift) / self.timescale)

        if self.warmup_steps:
            lr = lr * min(1.0, step / self.warmup_steps)
        if self.cooldown_steps:
            lr = lr * min(1.0, (total_steps - step) / self.cooldown_steps)

        return lr


class CosineAnnealingWarmupParamScheduler:
    """Cosine annealing with linear warmup (SAM3FT-001 round-4 / r4 config).

    lr(step) = base_lr * (step / warmup_steps)                 for step <  warmup_steps
             = base_lr * 0.5 * (1 + cos(pi * (step-warmup) / (total-warmup)))  otherwise,
    with (step - warmup) / (total - warmup) clamped to [0, 1] so the schedule never
    goes negative and ends at 0 exactly at step >= total_steps.

    `total_steps` is the STRICT global step count (round-4: 792 = 18 epochs x 44 updates),
    independent of `where`;  `step` is the cumulative optimizer step (steps_train).
    """

    def __init__(
        self,
        base_lr: float,
        total_steps: int = 792,
        warmup_steps: int = 60,
    ):
        self.base_lr = base_lr
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)

    def __call__(self, step: int, where: float = 0.0):
        step = max(int(step), 0)
        if self.warmup_steps <= 0:
            w = 0.0
        else:
            w = min(1.0, step / self.warmup_steps)

        if self.total_steps <= self.warmup_steps:
            # edge case: no anneal region left -> just warmup then drop to 0
            if step >= self.total_steps:
                return 0.0
            return float(self.base_lr) * w

        if step < self.warmup_steps:
            return float(self.base_lr) * w

        t = (step - self.warmup_steps) / float(self.total_steps - self.warmup_steps)
        t = max(min(t, 1.0), 0.0)
        return float(self.base_lr) * 0.5 * (1.0 + math.cos(math.pi * t))
