"""Export existing logs without GPU access; preserve retries separately from final curves."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import tarfile
import tempfile


def read_jsonl(path):
    records = []
    if not path.exists():
        return records
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # An interrupted/active writer may leave an incomplete final line.
    return records


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(run, out):
    contract = json.loads((run / 'RUN_CONTRACT.json').read_text())
    meta = json.loads((run / 'paper_raw/PAPER_METADATA.json').read_text())
    identity = contract['identity']
    for field in ('code_manifest_sha256', 'recipe_sha256'):
        if identity[field] != meta[field]:
            raise ValueError(f'provenance mismatch: {field}')
    if identity['data_sha256'] != meta['data_manifest_sha256']:
        raise ValueError('data provenance mismatch')
    cfg = meta['resolved_train_config']
    tps = cfg['global_batch_size'] * cfg['model']['sequence_length']
    out.mkdir(parents=True)
    raw = out / 'raw'
    raw.mkdir()
    for name in ('metrics.jsonl', 'efficiency.jsonl', 'RUN_CONTRACT.json',
                 'SUCCESS.json', 'EFFICIENCY.json'):
        if (run / name).exists():
            shutil.copyfile(run / name, raw / name)
    for name in ('efficiency_sessions', 'paper_raw'):
        if (run / name).is_dir():
            shutil.copytree(run / name, raw / name)
    # Read the copies, so the CSV and archive refer to the same point-in-time logs.
    metrics = read_jsonl(raw / 'metrics.jsonl')
    attempts = read_jsonl(raw / 'efficiency.jsonl')
    checkpoints = []
    for path in sorted((run / 'checkpoints').glob('step-*/checkpoint.pt')):
        step = int(path.parent.name.removeprefix('step-'))
        checkpoints.append({'step': step, 'tokens': step * tps, 'path': str(path),
                            'bytes': path.stat().st_size, 'included_in_archive': False})
    committed = max((x['step'] for x in checkpoints), default=0)
    # Rollbacks produce non-monotone step numbers. Discard the abandoned suffix
    # whenever a new branch begins, including a restart that has not yet caught up.
    selected = {}
    for row in metrics:
        step = row['step']
        for old_step in [s for s in selected if s >= step]:
            del selected[old_step]
        selected[step] = row
    curve = []
    for step, row in sorted(selected.items()):
        tokens = step * tps
        row = dict(row, tokens=tokens, checkpoint_committed=step <= committed,
                   compute_6nd_paper_pflop_days=6 * meta['paper_nonembedding_parameters'] * tokens / 8.64e19,
                   compute_6nd_marin_trunk_pflop_days=6 * meta['marin_trunk_parameters'] * tokens / 8.64e19)
        curve.append(row)
    write_csv(out / 'training_curve.csv', curve)
    per_session = {}
    timed = []
    for index, row in enumerate(attempts):
        session = row['session_id']
        ordinal = per_session.get(session, 0) + 1
        per_session[session] = ordinal
        timed.append(dict(row, attempt_index=index + 1, session_step=ordinal,
                          steady_after_10=ordinal > 10,
                          train_tokens_per_second=row['tokens'] / row['train_seconds']))
    write_csv(out / 'timing_all_attempts.csv', timed)
    write_csv(out / 'checkpoints.csv', checkpoints,
              ['step', 'tokens', 'path', 'bytes', 'included_in_archive'])
    steady = [r for r in timed if r['steady_after_10']]
    measured = sum(r['train_seconds'] + r['checkpoint_seconds'] for r in attempts)
    final_window = [r['loss'] for r in curve if r['checkpoint_committed']][-200:]
    success = json.loads((raw / 'SUCCESS.json').read_text()) if (raw / 'SUCCESS.json').exists() else {}
    complete = (success.get('state') == 'TRAINING_RETURNED_SUCCESS'
                and success.get('identity') == identity
                and success.get('step') == contract['total_steps']
                and committed == contract['total_steps']
                and bool(curve) and curve[-1]['step'] == contract['total_steps'])
    report = {
        'state': 'COMPLETE' if complete else 'PARTIAL', 'identity': identity,
        'total_parameters': meta['total_parameters'],
        'paper_nonembedding_parameters': meta['paper_nonembedding_parameters'],
        'marin_trunk_parameters': meta['marin_trunk_parameters'],
        'target_steps': contract['total_steps'], 'checkpoint_step': committed,
        'checkpoint_tokens': committed * tps, 'curve_points': len(curve),
        'final_window_points': len(final_window),
        'final_window_train_loss': statistics.mean(final_window) if final_window else None,
        'recorded_attempts': len(attempts), 'session_count': len(per_session),
        'all_attempt_train_seconds': sum(r['train_seconds'] for r in attempts),
        'all_attempt_checkpoint_seconds': sum(r['checkpoint_seconds'] for r in attempts),
        'recorded_train_plus_checkpoint_gpu_hours': measured * contract['world_size'] / 3600,
        'steady_warmup_per_session': 10, 'steady_attempts': len(steady),
        'steady_train_tokens_per_second_median': statistics.median(r['train_tokens_per_second'] for r in steady) if steady else None,
        'steady_train_tokens_per_second_weighted': sum(r['tokens'] for r in steady) / sum(r['train_seconds'] for r in steady) if steady else None,
        'limitations': [
            'Training loss is not held-out validation loss; no evaluation has been run by this exporter.',
            'All recorded retry work is counted in timing; incomplete steps, startup, queueing and unlogged gaps are excluded from recorded GPU-hours.',
            'Use raw/efficiency_sessions for completed invocation wall times and peak CUDA allocator memory.',
            'nvidia-smi memory is sampled device memory, distinct from peak CUDA allocator memory.',
            'Long-run DDP throughput differs from the PDF single-H800 40-step benchmark.',
            '6ND is an accounting proxy, not measured device FLOPs; output-head convention is explicit in metadata.',
            'Checkpoints remain on the shared volume and are not inside this small archive.',
            'Observer node logs are copied at export time; rerun export after all nodes exit for complete observer tails.',
        ],
    }
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'README.txt').write_text(
        'training_curve.csv: latest observed training branch, token and compute axes.\n'
        'timing_all_attempts.csv: ALL recorded attempts, including replays after interruption.\n'
        'checkpoints.csv: separate large files needed for later evaluation/mechanism analysis.\n'
        'raw/: original logs, full configuration, exact code snapshot and node GPU samples.\n'
        'Validate extracted files: sha256sum -c MANIFEST.sha256\n'
        'No validation, downstream accuracy or inference speed is inferred from training loss.\n')
    hashes = []
    for path in sorted(out.rglob('*')):
        if path.is_file():
            hashes.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}\n')
    (out / 'MANIFEST.sha256').write_text(''.join(hashes))
    return report


def export(run):
    run = Path(run).resolve()
    destination = run / 'paper_artifacts'
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.export-', dir=destination) as temp:
        folder = Path(temp) / 'paper_bundle'
        build(run, folder)
        archive = Path(temp) / 'paper_bundle.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(folder, arcname='paper_bundle')
        final = destination / archive.name
        archive.replace(final)
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    checksum = destination / 'paper_bundle.tar.gz.sha256'
    tmp = checksum.with_suffix('.partial')
    tmp.write_text(f'{digest}  {final.name}\n')
    tmp.replace(checksum)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    print(export(args.run))
