import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def test_bootstrap_traceback_is_logged_and_failure_exit_code_survives_tee(tmp_path):
    script=tmp_path/'16gpu.sh'
    shutil.copyfile(Path(__file__).resolve().parents[1]/'16gpu.sh', script)
    (tmp_path/'MANIFEST.sha256').write_text(hashlib.sha256(script.read_bytes()).hexdigest()+'  16gpu.sh\n')
    fake=tmp_path/'fake-python'
    fake.write_text('''#!/usr/bin/env bash
case "$*" in
  *--log-path*) printf '%s\\n' "$TEST_LAUNCH_LOG" ;;
  *) echo 'Traceback: Stale file handle: _cffi_backend.so' >&2; exit 7 ;;
esac
''')
    fake.chmod(0o755)
    log=tmp_path/'launcher.log'
    result=subprocess.run(['bash',str(script)], env=dict(os.environ,
        MARIN1_BASE_PYTHON=str(fake), TEST_LAUNCH_LOG=str(log)),
        capture_output=True,text=True,timeout=10)
    assert result.returncode == 7
    assert 'Stale file handle' in result.stdout
    assert 'Stale file handle' in log.read_text()
