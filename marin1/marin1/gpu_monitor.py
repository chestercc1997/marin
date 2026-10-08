"""Record real evaluation utilization; monitoring never creates synthetic work."""
import json
import subprocess
import time

from .train import utc_now

HISTORY = {}


def record_sample(directory, worker_offset):
    event = {'time_utc': utc_now(), 'worker_offset': worker_offset}
    try:
        result = subprocess.run(['nvidia-smi',
            '--query-gpu=index,utilization.gpu,memory.used,memory.total',
            '--format=csv,noheader,nounits'], capture_output=True, text=True,
            timeout=5, check=True)
        event['gpus'] = [dict(zip(('local_gpu', 'gpu_util_percent', 'memory_used_mib',
                                  'memory_total_mib'), map(int, row.split(','))))
                         for row in result.stdout.splitlines()]
        low = [g['local_gpu'] for g in event['gpus'] if g['gpu_util_percent'] < 50]
        event['below_50_percent_gpus'] = low
        now = time.monotonic()
        history = HISTORY.setdefault(worker_offset, [])
        history.append((now, event['gpus']))
        history[:] = [(t, rows) for t, rows in history if now - t <= 1800]
        if len(history) >= 40:
            averages = {gpu['local_gpu']: sum(next(g['gpu_util_percent'] for g in rows
                if g['local_gpu'] == gpu['local_gpu']) for _, rows in history) / len(history)
                for gpu in event['gpus']}
            event['rolling_gpu_util_percent'] = averages
            if any(value < 50 for value in averages.values()):
                event['warning'] = 'LOW_GPU_UTILIZATION: review real work throughput before platform 60-minute stop'
        print(json.dumps({'evaluation_utilization': event}), flush=True)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        event['monitor_error'] = type(exc).__name__
        print(json.dumps({'evaluation_utilization': event}), flush=True)
    with (directory / f'gpu-utilization-worker-{worker_offset}.jsonl').open('a') as stream:
        stream.write(json.dumps(event) + '\n')
