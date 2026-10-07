from pathlib import Path
import hashlib
import json
import tarfile
import time

import numpy as np
import scipy
import torch


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

root = Path('/content/path_decoder_m6_experiment')
summary_path = root / 'summary.json'
protocol_path = root / 'protocol.json'
if not summary_path.is_file() or not protocol_path.is_file():
    raise FileNotFoundError('experiment summary or protocol is missing')
summary = json.loads(summary_path.read_text())
protocol = json.loads(protocol_path.read_text())
selected = protocol.get('arm_order', [])
completed = [run.get('arm') for run in summary.get('runs', [])]
resume_manifest_path = root / 'resume_manifest.json'
if not resume_manifest_path.is_file():
    raise FileNotFoundError('resumable completion manifest is missing')
resume_manifest = json.loads(resume_manifest_path.read_text())
resume_identity = resume_manifest.get('state_identity')
if not isinstance(resume_identity, dict):
    raise RuntimeError('resume manifest lacks its state identity')
resume_state_id = hashlib.sha256(json.dumps(
    resume_identity, sort_keys=True, separators=(',', ':'),
    allow_nan=False).encode('utf-8')).hexdigest()
if (resume_manifest.get('state_id') != resume_state_id
        or resume_manifest.get('completed_arms') != completed
        or resume_manifest.get('experiment_fingerprint')
        != protocol.get('experiment_fingerprint')
        or resume_manifest.get('source_fingerprint')
        != protocol.get('runtime_source_fingerprint')
        or set(resume_manifest.get('completed_receipts', {})) != set(completed)
        or resume_identity.get('completed_arms') != completed
        or resume_identity.get('completed_receipts')
        != resume_manifest.get('completed_receipts')
        or resume_identity.get('summary_sha256')
        != hashlib.sha256(summary_path.read_bytes()).hexdigest()
        or resume_identity.get('protocol_sha256')
        != hashlib.sha256(protocol_path.read_bytes()).hexdigest()):
    raise RuntimeError('resume manifest does not match the completed factorial')
if not selected or not completed or completed != selected[:len(completed)]:
    raise RuntimeError(
        f'completed arms {completed} are not a prefix of selected {selected}')
if protocol.get('completed_arms') != completed:
    raise RuntimeError('protocol and summary disagree on completed arms')
expected_status = 'complete' if completed == selected else 'in_progress'
if (protocol.get('run_status') != expected_status
        or summary.get('run_status') != expected_status):
    raise RuntimeError('protocol/summary status does not match completed arms')
if protocol.get('run_kind') != 'full_budget_factorial':
    raise RuntimeError('snapshot is not from the full-budget factorial protocol')
if protocol.get('M') != 6 or protocol.get('optimizer_updates_per_arm') != 18000:
    raise RuntimeError('snapshot does not satisfy the M6 18,000-update contract')

matrix = {
    'path_b1': ('causal_path', 1),
    'endpoint_b1': ('endpoint', 1),
    'endpoint_b4': ('endpoint', 4),
    'path_b4': ('causal_path', 4),
}
if selected != list(matrix):
    raise RuntimeError(f'expected the full ordered 2x2 matrix, got {selected}')
expected_ids = ['toyoshima_salt__10', 'toyoshima_salt__4']
expected_windows = [
    '44fd141b347c5e66c83c10f0dc8b8c634b55102b6745759f626030df1935bbe3',
    '7eb7bae54b294665729e54ce61021f797aac8449279725d79c17db71f503c129',
]
expected_validation = {
    'sample_ids': expected_ids,
    'window_sha256': expected_windows,
    'skipped_sample_ids': [],
}
if summary.get('validation_contract') not in (None, expected_validation):
    raise RuntimeError('summary validation contract differs from the frozen windows')
files = [summary_path, protocol_path, resume_manifest_path]
summary_markdown = root / 'summary.md'
if summary_markdown.is_file():
    files.append(summary_markdown)
artifact_policy_path = root / 'artifact_policy.json'
artifact_policy_path.write_text(json.dumps({
    'raw_evaluation_json': 'omitted; contains large per-window detail arrays',
    'checkpoints_and_logs': 'omitted from compact transfer archive',
    'retained': [
        'grouped validation summary metrics and factorial contrasts',
        'validation sample IDs and exact window hashes',
        'per-arm model/data config, training counters, and run metadata',
        'T4 runtime software versions and source fingerprints',
        'cross-session completion receipts with source hashes for raw '
        'evaluation and final-checkpoint artifacts',
    ],
}, indent=2, sort_keys=True) + '\n')
files.append(artifact_policy_path)
for run in summary.get('runs', []):
    arm = run.get('arm')
    if arm not in matrix:
        raise RuntimeError(f'unknown factorial arm {arm!r}')
    decoder, batch_size = matrix[arm]
    if (run.get('decoder_mode') != decoder or run.get('B_eff') != batch_size
            or run.get('optimizer_steps') != 18000
            or run.get('S_train') != 8 or run.get('S_diagnostic') != 32
            or run.get('n_validation_samples') != 2
            or run.get('n_skipped_validation_samples') != 0
            or run.get('sample_ids') != expected_ids
            or run.get('validation_window_sha256') != expected_windows):
        raise RuntimeError(f'arm {arm} violates the frozen result contract')
    arm_dir = root / 'arms' / arm
    required = [
        arm_dir / 'model_config.json',
        arm_dir / 'data_profile.json',
        arm_dir / 'training_counters.json',
        arm_dir / 'run_metadata.json',
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'arm {arm} snapshot inputs are missing: {missing}')
    counters = json.loads((arm_dir / 'training_counters.json').read_text())
    metadata = json.loads((arm_dir / 'run_metadata.json').read_text())
    model_config = json.loads(required[0].read_text())
    data_profile = json.loads(required[1].read_text())
    receipt = resume_manifest['completed_receipts'].get(arm)
    if (counters.get('completed') is not True
            or counters.get('optimizer_steps') != 18000
            or metadata.get('status') != 'complete'
            or metadata.get('decoder_mode') != decoder
            or metadata.get('B_eff') != batch_size
            or metadata.get('protocol_fingerprint')
            != run.get('protocol_fingerprint')
            or metadata.get('config_sha256') != run.get('config_sha256')
            or metadata.get('profile_sha256') != run.get('profile_sha256')
            or run.get('deepspeed_enabled', False)
            is not counters.get('deepspeed_enabled', False)
            or metadata.get('deepspeed_enabled', False)
            is not counters.get('deepspeed_enabled', False)
            or metadata.get('S_train') != 8
            or metadata.get('S_diagnostic') != 32
            or metadata.get('n_validation_samples') != 2
            or metadata.get('n_skipped_validation_samples') != 0
            or model_config.get('features', {}).get(
                'observation_decoder_mode') != decoder
            or data_profile.get('batch_size') != batch_size
            or data_profile.get('latent_substeps_per_window') != 6):
        raise RuntimeError(f'arm {arm} configuration/metadata disagree')
    if (not isinstance(receipt, dict)
            or receipt.get('protocol_fingerprint')
            != run.get('protocol_fingerprint')
            or receipt.get('sample_ids') != expected_ids
            or receipt.get('validation_window_sha256') != expected_windows
            or receipt.get('evaluation_validated') is not True
            or receipt.get('p6_checkpoint_validated') is not True
            or receipt.get('deepspeed_enabled')
            is not counters.get('deepspeed_enabled', False)
            or receipt.get('deepspeed_checkpoint_validated') is not True):
        raise RuntimeError(f'arm {arm} lacks a validated resume receipt')
    receipt_files = {
        'model_config_sha256': required[0],
        'data_profile_sha256': required[1],
        'training_counters_sha256': required[2],
        'run_metadata_sha256': required[3],
    }
    if any(_sha256_file(path) != receipt.get(key)
           for key, path in receipt_files.items()):
        raise RuntimeError(f'arm {arm} differs from its resume receipt')
    for key in ('evaluation_sha256', 'checkpoint_sha256'):
        value = receipt.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise RuntimeError(f'arm {arm} resume receipt lacks {key}')
    deepspeed_enabled = counters.get('deepspeed_enabled', False)
    if type(deepspeed_enabled) is not bool:
        raise RuntimeError(f'arm {arm} has invalid backend metadata')
    if deepspeed_enabled:
        resume_file = counters.get('resume_checkpoint', {}).get('file')
        if (not isinstance(resume_file, str)
                or receipt.get('deepspeed_checkpoint')
                != f'{Path(resume_file).stem}_ds'
                or not isinstance(
                    receipt.get('deepspeed_checkpoint_sha256'), str)
                or len(receipt['deepspeed_checkpoint_sha256']) != 64):
            raise RuntimeError(
                f'arm {arm} receipt lacks a validated DeepSpeed checkpoint')
    elif (receipt.get('deepspeed_checkpoint') is not None
            or receipt.get('deepspeed_checkpoint_sha256') is not None):
        raise RuntimeError(f'arm {arm} has unexpected DeepSpeed checkpoint data')
    evaluation_path = arm_dir / 'evaluation.json'
    if evaluation_path.is_file():
        evaluation = json.loads(evaluation_path.read_text())
        if (evaluation.get('split') != 'val'
                or evaluation.get('device') != 'cuda'
                or evaluation.get('sde_samples') != 32
                or len(evaluation.get('samples', [])) != 2):
            raise RuntimeError(f'arm {arm} evaluation failed its validation contract')
        evaluated_ids = [
            str(report.get('sample_id'))
            for report in evaluation.get('samples', [])]
        evaluated_windows = [
            report.get('validation_window_sha256')
            for report in evaluation.get('samples', [])]
        skipped_ids = [
            str(item.get('sample_id')) for item in evaluation.get('skipped', [])]
        if (evaluated_ids != expected_ids
                or evaluated_windows != expected_windows
                or skipped_ids
                or int(evaluation.get('n_skipped', 0)) != 0
                or _sha256_file(evaluation_path)
                != receipt['evaluation_sha256']):
            raise RuntimeError(
                f'arm {arm} evaluation differs from its validated receipt')
    checkpoints = sorted((arm_dir / 'checkpoints').glob('checkpoint_*P6*.pt'))
    if checkpoints:
        if _sha256_file(checkpoints[-1]) != receipt['checkpoint_sha256']:
            raise RuntimeError(
                f'arm {arm} final checkpoint differs from its validated receipt')
    elif not receipt.get('checkpoint_sha256'):
        raise FileNotFoundError(f'arm {arm} has no validated final P6 checkpoint')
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
source_fingerprint = hashlib.sha256(json.dumps(
    source_sha256, sort_keys=True, separators=(',', ':'),
    allow_nan=False).encode('utf-8')).hexdigest()
if (source_fingerprint != protocol.get('runtime_source_fingerprint')
        or source_fingerprint != resume_manifest.get('source_fingerprint')):
    raise RuntimeError('runtime sources differ from the frozen experiment fingerprint')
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
    f'/content/path_decoder_m6_experiment_snapshot_after_{completed[-1]}.tar.gz')
temporary = snapshot.with_suffix(snapshot.suffix + '.tmp')
with tarfile.open(temporary, 'w:gz') as tar:
    for path in sorted(set(files)):
        tar.add(path, arcname=Path('path_decoder_m6_experiment') / path.relative_to(root))
temporary.replace(snapshot)
print(json.dumps({
    'snapshot': str(snapshot),
    'selected_arms': selected,
    'completed_arms': completed,
    'run_status': summary.get('run_status'),
    'protocol_status': protocol.get('run_status'),
    'file_count': len(set(files)),
    'bytes': snapshot.stat().st_size,
}, indent=2))
