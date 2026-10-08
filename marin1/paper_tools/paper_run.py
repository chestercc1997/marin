"""External observer: run the unchanged, hash-gated trainer and export paper data."""
import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def snapshot(code, run, env):
    import torch
    from marin1.config import load_train_config
    from marin1.model import MarinCausalLM
    recipe = Path(env.get('MARIN1_CONTRACT', str(code / 'configs/official_1x.json')))
    config, mixture = load_train_config(
        recipe, model_size=env.get('MARIN1_MODEL_SIZE', '130m'),
        variant=env.get('MARIN1_VARIANT', 'vertikv'), mode=env['MARIN1_STAGE'],
        micro_batch_size=int(env.get('MARIN1_MICRO_BATCH_SIZE', '1')),
        seed=int(env.get('MARIN1_SEED', '0')), activation_checkpointing=True)
    with torch.device('meta'):
        model = MarinCausalLM(config.model)
    parameters = {name: p.numel() for name, p in model.named_parameters()}
    total = sum(parameters.values())
    input_embedding = parameters['embed_tokens.weight']
    output_head = parameters['lm_head.weight']
    metadata = {
        'schema_version': 1, 'resolved_train_config': dataclasses.asdict(config),
        'mixture_weights': mixture, 'parameter_counts_by_name': parameters,
        'total_parameters': total, 'input_embedding_parameters': input_embedding,
        'output_head_parameters': output_head,
        'paper_nonembedding_parameters': total - input_embedding,
        'marin_trunk_parameters': total - input_embedding - output_head,
        'parameter_conventions': {
            'paper_6nd': 'VertiKV.pdf Appendix A: exclude input embedding; include untied output head and gates',
            'marin_trunk_6nd': 'historical Marin plots: exclude input embedding AND output head; include norms and gates',
            'compute': '6*N*actual_tokens; PFLOP-days divisor 8.64e19; estimates, not measured hardware FLOPs'},
        'code_manifest_sha256': hashlib.sha256((code / 'MANIFEST.sha256').read_bytes()).hexdigest(),
        'recipe_sha256': hashlib.sha256(recipe.read_bytes()).hexdigest(),
        'data_manifest_sha256': hashlib.sha256(Path(env['MARIN1_DATA_MANIFEST']).read_bytes()).hexdigest(),
        'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
        'python_version': platform.python_version(),
        'observer': 'external nvidia-smi sampler every 30 seconds; no trainer modifications',
    }
    target = run / 'paper_raw/PAPER_METADATA.json'
    if target.exists() and json.loads(target.read_text()) != metadata:
        raise ValueError('paper metadata differs from earlier invocation')
    write_json(target, metadata)
    source = run / 'paper_raw/provenance'
    source.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(recipe, source / 'recipe.json')
    shutil.copyfile(env['MARIN1_DATA_MANIFEST'], source / 'data_manifest.json')
    shutil.copyfile(code / 'MANIFEST.sha256', source / 'CODE_MANIFEST.sha256')
    for line in (code / 'MANIFEST.sha256').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        src = code / rel
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f'code checksum differs: {rel}')
        dest = source / 'code' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    shutil.copyfile(code / 'MANIFEST.sha256', source / 'code/MANIFEST.sha256')
    for name in ('paper_run.py', 'export_paper.py', 'README_ZH.md', 'MANIFEST.sha256'):
        shutil.copyfile(Path(__file__).parent / name, source / ('observer_' + name))


GPU_FIELDS = 'timestamp,index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu,power.draw'


def observe(directory, stop):
    while not stop.is_set():
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=' + GPU_FIELDS,
                                     '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=10)
            if result.returncode:
                raise RuntimeError(result.stderr.strip())
            with (directory / 'gpu_samples.csv').open('a') as stream:
                writer = csv.writer(stream)
                for row in csv.reader(result.stdout.splitlines()):
                    writer.writerow([now(), socket.gethostname()] + [item.strip() for item in row])
        except Exception as exc:
            with (directory / 'observer_errors.jsonl').open('a') as stream:
                stream.write(json.dumps({'utc': now(), 'error': str(exc)}) + '\n')
        stop.wait(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-root', required=True, type=Path)
    args = parser.parse_args()
    code = args.code_root.resolve()
    sys.path.insert(0, str(code))
    from marin1.launch import topology, command
    env = dict(os.environ)
    command(env)  # Validate the same configuration before writing observer artifacts.
    nodes, gpus, node, _, _ = topology(env)
    stage = env.get('MARIN1_STAGE', 'preflight')
    if stage == 'preflight':
        return subprocess.call(['bash', str(code / 'train_start.sh')], env=env)
    env['MARIN1_STAGE'] = stage
    run = (Path(env['MARIN1_RUN_ROOT']).expanduser().resolve() / env['MARIN1_RUN_ID'] /
           f'{nodes}n{gpus}g' / env.get('MARIN1_VARIANT', 'vertikv') / stage /
           env.get('MARIN1_MODEL_SIZE', '130m'))
    if node == 0:
        snapshot(code, run, env)
    directory = run / 'paper_raw/nodes' / f'node-{node}' / uuid.uuid4().hex
    directory.mkdir(parents=True)
    session = {'started_at_utc': now(), 'node_rank': node, 'hostname': socket.gethostname(),
               'nodes': nodes, 'gpus_per_node': gpus, 'status': 'RUNNING',
               'gpu_sample_columns': ['utc', 'host'] + GPU_FIELDS.split(',')}
    write_json(directory / 'session.json', session)
    stop = threading.Event()
    monitor = threading.Thread(target=observe, args=(directory, stop), daemon=True)
    monitor.start()
    started = time.monotonic()
    child = subprocess.Popen(['bash', str(code / 'train_start.sh')], env=env, start_new_session=True)
    def forward(signum, frame):
        if child.poll() is None:
            os.killpg(child.pid, signum)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, forward)
    try:
        code_value = child.wait()
    finally:
        stop.set()
        monitor.join(timeout=12)
    session.update(status='RETURNED', returncode=code_value, finished_at_utc=now(),
                   launcher_wall_seconds=time.monotonic() - started)
    write_json(directory / 'session.json', session)
    if node == 0:
        from export_paper import export
        try:
            archive = export(run)
            print(json.dumps({'paper_bundle': str(archive), 'training_returncode': code_value}), flush=True)
        except Exception as exc:
            write_json(run / 'paper_raw/EXPORT_ERROR.json', {'error': str(exc)})
            print(f'Paper export failed; raw training data retained: {exc}', file=sys.stderr)
            if code_value == 0:
                return 2
    return code_value


if __name__ == '__main__':
    raise SystemExit(main())
