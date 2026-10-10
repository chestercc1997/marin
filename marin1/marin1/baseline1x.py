"""Pinned 1.2B baseline on two eight-GPU nodes, with runtime-owned input paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .config import load_train_config
from .launch import topology,command
from .pipeline import ROOT,sha,settings,completed_training,run_child,post_command

PINNED = dict(MARIN1_STAGE='full',MARIN1_DIRECT_FULL='1',MARIN1_NNODES='2',
    MARIN1_GPU_COUNT='8',MARIN1_MODEL_SIZE='1.2b',MARIN1_VARIANT='baseline',
    MARIN1_MICRO_BATCH_SIZE='1',MARIN1_PRECISION='bf16',MARIN1_SEED='0',
    MARIN1_ATTENTION_BACKEND='sdpa',MARIN1_TRAIN_TOPOLOGY='2n8g',
    MARIN1_SAVE_INTERVAL='23040',MARIN1_LOG_INTERVAL='1',MARIN1_RESUME='auto',
    MARIN1_EVAL_GPU_COUNT='16',MARIN1_EVAL_GPUS_PER_NODE='8',
    MARIN1_EVAL_AFTER_TRAIN='0',MARIN1_EVAL_BATCH_SIZE='32',MARIN1_EVAL_OFFLINE='1',
    MARIN1_TIMEOUT_SECONDS='14400',MARIN1_EVAL_TIMEOUT_SECONDS='604800',
    MARIN1_EVAL_ALLOW_PARTIAL='0')
INPUT_PATHS = ('MARIN1_DATA_MANIFEST','MARIN1_RUN_ROOT','MARIN1_EVAL_DATA_ROOT',
    'MARIN1_TOKENIZER','MARIN1_PALOMA_ROOT','MARIN1_TRAIN_DATA_READINESS','MARIN1_EVAL_DATA_READINESS')


def resolved_profile(allocated,profile_path,root=ROOT,*,variant='baseline'):
    if variant not in {'baseline','vertikv'}:
        raise ValueError('unknown aligned 1x variant')
    profile_path = Path(profile_path).resolve()
    profile = json.loads(profile_path.read_text())
    if profile.get('MARIN1_EVAL_LIMIT') or profile.get('MARIN1_EVAL_ALLOW_PARTIAL','0')!='0':
        raise ValueError('full datasets are required')
    env = dict(allocated,**profile)
    env.update(PINNED, MARIN1_CODE_ROOT=str(root),PYTHONPATH=str(root),
        MARIN1_CONTRACT=str(root/('configs/vertikv_1x.json' if variant=='vertikv' else 'configs/official_1x.json')),
        MARIN1_SAMPLING_PLAN=str(root/'configs/sampling/seed-0.json'),
        MARIN1_MILESTONE_PLAN=str(root/'configs/baseline1x_milestones.json'),
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    env['MARIN1_VARIANT']=variant
    for name in ('MARIN1_EVAL_LIMIT','MARIN1_EVAL_ENV','MARIN1_EVAL_PYTHON','MARIN1_TRAIN_PYTHON'):
        env.pop(name,None)
    for name in INPUT_PATHS + ('MARIN1_HARNESS_ARCHIVE',):
        if name not in env:
            if name=='MARIN1_HARNESS_ARCHIVE':
                continue
            raise ValueError('runtime profile missing '+name)
        path = Path(env[name]).expanduser()
        env[name]=str(path.resolve() if path.is_absolute() else (profile_path.parent/path).resolve())
    env['MARIN1_RUN_ID']=allocated.get('MARIN1_RUN_ID',profile.get('MARIN1_RUN_ID',''))
    if variant=='vertikv':
        # A copied baseline task can retain its RUN_ID: always use the new profile.
        env['MARIN1_RUN_ID']=profile.get('MARIN1_RUN_ID','')
        if 'vertikv' not in env['MARIN1_RUN_ID'] or 'baseline' in env['MARIN1_RUN_ID']:
            raise ValueError('VertiKV requires its own vertikv run ID')
    env.setdefault('MARIN1_EVAL_ID','after-full-clean16-v1')
    nodes,gpus,rank,_,_=topology(env)
    if (nodes,gpus)!=(2,8):
        raise ValueError('16gpu.sh requires one eight-GPU master and one eight-GPU worker')
    config,_=load_train_config(Path(env['MARIN1_CONTRACT']),model_size='1.2b',
        variant=variant,mode='full',micro_batch_size=1,seed=0,activation_checkpointing=True)
    for field,value in dict(total_steps=23040,global_batch_size=256,warmup_steps=2000,
        max_grad_norm=2,learning_rate=.002,weight_decay=.2,beta1=.9,beta2=.98,epsilon=1e-10).items():
        if getattr(config,field)!=value:
            raise ValueError('pinned 1x recipe mismatch: '+field)
    command(env)
    return env,dict(run_id=env['MARIN1_RUN_ID'],variant=variant,
        gates={key:value for key,value in vars(config.model).items() if key.startswith('vertikv_')} if variant=='vertikv' else None,
        training_gpus=16,node_rank=rank,
        total_steps=23040,global_batch=256,microbatch=1,accumulation=16,
        checkpoint_updates=[1001,2001,5001,10001,20001,23040],
        final_queue_tasks=90,mmlu_subject_tasks=57)


def validate_inputs(env):
    manifest=Path(env['MARIN1_DATA_MANIFEST'])
    ready=json.loads(Path(env['MARIN1_TRAIN_DATA_READINESS']).read_text())
    if sha(manifest)!=ready['manifest_sha256']:
        raise ValueError('training manifest differs from pinned token data')
    data=json.loads(manifest.read_text())
    for name,evidence in ready['components'].items():
        entries=data['components'][name]
        if len(entries)!=1:
            raise ValueError('expected the pinned converted token file: '+name)
        entry=entries[0];path=manifest.parent/entry['path']
        if (path.stat().st_size!=entry['byte_count'] or entry['sha256']!=evidence['conversion_sha256']
                or entry['token_count']!=evidence['tokens']):
            raise ValueError('token data identity differs: '+name)
        with path.open('rb') as stream:
            for sample in evidence['samples']:
                stream.seek(sample['token_offset']*4)
                if hashlib.sha256(stream.read(4096*4)).hexdigest()!=sample['sha256']:
                    raise ValueError('token range checksum differs: '+name)
    eval_ready=json.loads(Path(env['MARIN1_EVAL_DATA_READINESS']).read_text())
    if sha(Path(env['MARIN1_EVAL_DATA_ROOT'])/'DATA_MANIFEST.json')!=eval_ready['manifest_sha256']:
        raise ValueError('offline evaluation manifest identity differs')
    for name in ('MARIN1_TOKENIZER','MARIN1_PALOMA_ROOT'):
        if not Path(env[name]).is_dir():
            raise FileNotFoundError(name+': '+env[name])
    print(json.dumps(dict(event='INPUTS_VERIFIED',scope='manifest, sizes and nine token ranges')),flush=True)


def train_then_evaluate(env):
    state=settings(env)
    if completed_training(state) is None:
        rc=run_child(['bash',str(ROOT/'start.sh')],env)
        if rc:
            return rc
    if completed_training(state) is None:
        raise ValueError('final complete checkpoint is missing')
    final=dict(env,MARIN1_STAGE='after-train')
    cmd=post_command(settings(final),final)
    cmd[-1]='marin1.baseline1x_final'
    return run_child(cmd,final)


def main(*,variant='baseline',profile_name='16gpu.json'):
    parser=argparse.ArgumentParser(description=__doc__)
    default_profile=str(ROOT/'runtime'/profile_name)
    parser.add_argument('--profile',type=Path,default=Path(default_profile if variant=='vertikv' else os.environ.get('MARIN1_PROFILE',default_profile)))
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--log-path',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    env,info=resolved_profile(os.environ,args.profile,variant=variant)
    if args.dry_run:
        print(json.dumps(info,indent=2));return 0
    if args.log_path:
        from .train import utc_now
        logs=Path(env['MARIN1_RUN_ROOT'])/env['MARIN1_RUN_ID']/'launcher-logs'
        logs.mkdir(parents=True,exist_ok=True)
        print(logs/f"node-{info['node_rank']}-{utc_now().replace(':','')}-{os.getpid()}.log")
        return 0
    print(json.dumps(info,indent=2),flush=True)
    validate_inputs(env)
    from .eval_environment import prepare
    prepare(env)
    return 0 if args.prepare_only else train_then_evaluate(env)


if __name__=='__main__':
    raise SystemExit(main())
