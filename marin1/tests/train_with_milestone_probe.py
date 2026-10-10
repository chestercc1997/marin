"""Use real trainer/monitor with tiny synthetic validation data in pytest only."""
import sys
from types import SimpleNamespace
import numpy as np

from marin1.milestones import MilestoneMonitor
from marin1.train import main


def synthetic_prepare(self):
    self.tokens = np.array([1,2,0,3,4,0,5,6] * 3, dtype=np.uint32)
    self.tokenizer = SimpleNamespace(eos_token_id=0)


MilestoneMonitor.prepare = synthetic_prepare
raise SystemExit(main())
