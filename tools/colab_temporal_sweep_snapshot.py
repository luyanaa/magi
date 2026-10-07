from pathlib import Path
import hashlib
import json
import tarfile
import time

import numpy as np
import scipy
import torch

root = Path('/content/temporal_refinement_m_sweep')
summary_path = root / 'summary.json'
protocol_path = root / 'protocol.json'
if not summary_path.is_file() or not protocol_path.is_file():
    raise FileNotFoundError('sweep summary or protocol is missing')
summary = json.loads(summary_path.read_text())
protocol = json.loads(protocol_path.read_text())
selected = [int(value) for value in protocol.get('selected_m_values', [])]
completed = [int(run.get('M')) for run in summary.get('runs', [])]
if (not selected or not completed
        or completed != selected[:len(completed)]):
    raise RuntimeError(
        f'completed M values {completed} are not a prefix of selected {selected}')
if protocol.get('run_kind') not in {'full_sweep', 'full_budget_subset'}:
    raise RuntimeError('snapshot is not from the fixed full-budget protocol')

files = [summary_path, protocol_path]
summary_markdown = root / 'summary.md'
if summary_markdown.is_file():
    files.append(summary_markdown)
artifact_policy_path = root / 'artifact_policy.json'
artifact_policy_path.write_text(json.dumps({
    'raw_evaluation_json': 'omitted from transfer; the full file contains large per-window detail arrays',
    'retained': [
        'grouped summary metrics',
        'validation sample IDs and window hashes',
        'training counters, run metadata, and per-M data profile',
        'runtime software and source fingerprints',
    ],
}, indent=2, sort_keys=True) + '\n')
files.append(artifact_policy_path)
for run in summary.get('runs', []):
    m_value = int(run['M'])
    if (int(run.get('optimizer_steps', -1)) != 18000
            or run.get('S_train') != 8 or run.get('S_diagnostic') != 32):
        raise RuntimeError(f'M={m_value} does not satisfy the fixed run contract')
    run_dir = root / f'M_{m_value}'
    evaluation_path = run_dir / 'evaluation.json'
    if not evaluation_path.is_file():
        raise FileNotFoundError(f'M={m_value} has no completed evaluation.json')
    required = [
        run_dir / 'training_counters.json',
        run_dir / 'run_metadata.json',
        run_dir / 'data_profile.json',
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'M={m_value} snapshot inputs are missing: {missing}')
    if not list((run_dir / 'checkpoints').glob('checkpoint_*P6*.pt')):
        raise FileNotFoundError(f'M={m_value} has no final P6 checkpoint')
    files.extend(required)

project = Path('/content/brain_moe_pinn')
source_roots = [
    (project, 'project'),
    (Path('/content/TDE-RICA'), 'TDE-RICA'),
]
excluded_parts = {
    '.git', '.slim', '.venv', '__pycache__', 'env', 'tests', 'venv',
}
source_sha256 = {}
for source_root, prefix in source_roots:
    if not source_root.is_dir():
        raise FileNotFoundError(f'source root is missing: {source_root}')
    for path in sorted(source_root.rglob('*.py')):
        relative = path.relative_to(source_root)
        if any(part in excluded_parts or part.startswith('.')
               for part in relative.parts):
            continue
        name = f'{prefix}/{relative.as_posix()}'
        source_sha256[name] = hashlib.sha256(path.read_bytes()).hexdigest()
if not source_sha256:
    raise RuntimeError('no runtime source files were fingerprinted')
runtime = {
    'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'torch_version': torch.__version__,
    'cuda_version': torch.version.cuda,
    'numpy_version': np.__version__,
    'scipy_version': scipy.__version__,
    'source_sha256': source_sha256,
    'archived_unix_time': time.time(),
}
if not runtime['gpu_name'] or 'T4' not in runtime['gpu_name']:
    raise RuntimeError(f'expected a Colab T4 runtime, got {runtime["gpu_name"]!r}')
runtime_path = root / 'runtime.json'
runtime_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
files.append(runtime_path)

snapshot = Path(
    f'/content/temporal_refinement_m_sweep_snapshot_M{completed[-1]}.tar.gz')
temporary = snapshot.with_suffix(snapshot.suffix + '.tmp')
with tarfile.open(temporary, 'w:gz') as tar:
    for path in sorted(set(files)):
        if path.is_relative_to(root):
            arcname = Path('temporal_refinement_m_sweep') / path.relative_to(root)
        else:
            arcname = Path('temporal_refinement_m_sweep') / path.name
        tar.add(path, arcname=arcname)
temporary.replace(snapshot)
print(json.dumps({
    'snapshot': str(snapshot),
    'selected_m_values': selected,
    'completed_m_values': completed,
    'run_status': summary.get('run_status'),
    'protocol_status': protocol.get('run_status'),
    'file_count': len(set(files)),
    'bytes': snapshot.stat().st_size,
}, indent=2))
