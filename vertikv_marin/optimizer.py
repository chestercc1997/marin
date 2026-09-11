"""Marin-baseline AdamW configuration for VertiKV pretraining.

VertiKV is trained from scratch as an architectural variant of the Marin
baseline. Adam therefore owns and updates the complete model parameter tree,
including the unchanged Marin backbone and the newly introduced gates. The
only extension here is that bounded smoke runs use the prefix of the full
baseline learning-rate schedule instead of compressing that schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from levanter.optim import AdamConfig


@dataclass
class VertiKVAdamConfig(AdamConfig):
    """Baseline AdamW over all parameters with a fixed full-run schedule."""

    schedule_train_steps: Optional[int] = None

    def __post_init__(self):
        super().__post_init__()
        if self.schedule_train_steps is not None and self.schedule_train_steps <= 0:
            raise ValueError("schedule_train_steps must be positive when set")

    def build(self, num_train_steps: int):
        return super().build(self.schedule_train_steps or num_train_steps)
