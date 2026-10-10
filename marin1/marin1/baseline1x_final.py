"""Finalize one baseline through the full shared subject-sharded evaluation queue."""
import datetime as dt
import os
from .four_model_eval import collective
from .pipeline import settings


def main():
    import torch.distributed as dist
    env=dict(os.environ);state=settings(env)
    if state['nodes']!=2 or env['MARIN1_EVAL_GPU_COUNT']!='16':
        raise ValueError('final baseline evaluation requires two eight-GPU nodes')
    plan=dict(global_run_id=env['MARIN1_RUN_ID']+'-final-eval',batch_size=32)
    dist.init_process_group('gloo',timeout=dt.timedelta(seconds=604800))
    try:
        return collective(plan,[(env,state)],dist)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    raise SystemExit(main())
