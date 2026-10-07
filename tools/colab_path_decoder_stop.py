from pathlib import Path
import json
import os
import signal
import time

pid_file = Path('/content/path_decoder_m6_experiment_full.pid')
output = Path('/content/path_decoder_m6_experiment')
partial = Path('/content/path_decoder_m6_experiment_gate_bug_partial')
pid = int(pid_file.read_text()) if pid_file.exists() else None
if pid is not None:
    try:
        os.killpg(pid, signal.SIGTERM)
        time.sleep(2)
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except ProcessLookupError:
        pass
if output.is_dir():
    protocol_path = output / 'protocol.json'
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
    if protocol.get('run_status') == 'complete':
        raise RuntimeError('refusing to move a completed experiment output')
    if partial.exists():
        raise FileExistsError(f'partial archive destination already exists: {partial}')
    output.rename(partial)
print(json.dumps({
    'stopped_pid': pid,
    'output_preserved_as': str(partial) if partial.exists() else None,
}, indent=2))
