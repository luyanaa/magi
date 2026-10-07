from pathlib import Path
import hashlib
import json
import os
import platform
import tarfile
import time

import numpy as np
import torch

ROOT = Path('/content/path_decoder_m6_experiment')
ARCHIVE = Path('/content/path_decoder_m6_resume_latest.tar.gz')
STATE_PATH = Path('/content/path_decoder_m6_resume_state.json')
EXPECTED_ARMS = ['path_b1', 'endpoint_b1', 'endpoint_b4', 'path_b4']
EXPECTED_IDS = ['toyoshima_salt__10', 'toyoshima_salt__4']
EXPECTED_WINDOWS = [
    '44fd141b347c5e66c83c10f0dc8b8c634b55102b6745759f626030df1935bbe3',
    '7eb7bae54b294665729e54ce61021f797aac8449279725d79c17db71f503c129',
]
MATRIX = {
    'path_b1': ('causal_path', 1),
    'endpoint_b1': ('endpoint', 1),
    'endpoint_b4': ('endpoint', 4),
    'path_b4': ('causal_path', 4),
}


def _canonical_hash(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_sha256(path):
    root = Path(path)
    files = sorted(
        item for item in root.rglob('*')
        if item.is_file() and not item.is_symlink())
    if any(item.is_symlink() for item in root.rglob('*')):
        raise RuntimeError(f'checkpoint directory contains a symlink: {root}')
    if not files:
        raise RuntimeError(f'checkpoint directory is empty: {root}')
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.relative_to(root).as_posix().encode('utf-8'))
        digest.update(b'\0')
        digest.update(bytes.fromhex(_sha256(item)))
    return digest.hexdigest()


def _read_json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f'expected a JSON object in {path}')
    return value


def _write_json_atomic(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(
        value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def _runtime():
    if not torch.cuda.is_available():
        raise RuntimeError('resume snapshots require the active CUDA T4 runtime')
    gpu_name = torch.cuda.get_device_name(0)
    if 'T4' not in gpu_name:
        raise RuntimeError(f'resume snapshots require a T4, got {gpu_name!r}')
    return {
        'session_marker': os.environ.get('PATH_DECODER_SESSION_MARKER', 'unknown'),
        'gpu_name': gpu_name,
        'python_version': platform.python_version(),
        'torch_version': torch.__version__,
        'torch_cuda_version': torch.version.cuda,
        'numpy_version': np.__version__,
    }


def _validate_protocol(summary, protocol):
    selected = protocol.get('arm_order')
    completed = [run.get('arm') for run in summary.get('runs', [])]
    if selected != EXPECTED_ARMS or completed != EXPECTED_ARMS[:len(completed)]:
        raise RuntimeError(
            f'invalid M6 arm order: selected={selected}, completed={completed}')
    if protocol.get('completed_arms') != completed:
        raise RuntimeError('protocol and summary disagree on completed arms')
    expected_status = 'complete' if completed == EXPECTED_ARMS else 'in_progress'
    if (summary.get('run_status') != expected_status
            or protocol.get('run_status') != expected_status
            or protocol.get('run_kind') != 'full_budget_factorial'
            or protocol.get('M') != 6
            or protocol.get('optimizer_updates_per_arm') != 18000
            or protocol.get('S_train') != 8
            or protocol.get('S_diagnostic') != 32
            or protocol.get('split_seed') != 0
            or protocol.get('loader_seed') != 42):
        raise RuntimeError('output does not match the frozen M6 factorial contract')
    expected_validation = {
        'sample_ids': EXPECTED_IDS,
        'window_sha256': EXPECTED_WINDOWS,
        'skipped_sample_ids': [],
    }
    if protocol.get('expected_validation_contract') != expected_validation:
        raise RuntimeError('protocol validation windows differ from the frozen contract')
    if summary.get('validation_contract') not in (None, expected_validation):
        raise RuntimeError('summary validation windows differ from the frozen contract')
    return completed


def _arm_paths(arm):
    arm_dir = ROOT / 'arms' / arm
    return {
        'dir': arm_dir,
        'config': arm_dir / 'model_config.json',
        'profile': arm_dir / 'data_profile.json',
        'counters': arm_dir / 'training_counters.json',
        'metadata': arm_dir / 'run_metadata.json',
        'evaluation': arm_dir / 'evaluation.json',
        'checkpoints': arm_dir / 'checkpoints',
    }


def _arm_identity(arm, protocol, paths):
    decoder, batch_size = MATRIX[arm]
    config = _read_json(paths['config'])
    profile = _read_json(paths['profile'])
    config_sha = _sha256(paths['config'])
    profile_sha = _sha256(paths['profile'])
    if (config.get('features', {}).get('observation_decoder_mode') != decoder
            or profile.get('batch_size') != batch_size
            or profile.get('latent_substeps_per_window') != 6):
        raise RuntimeError(f'arm {arm} configuration differs from the matrix')
    arm_fingerprint = _canonical_hash({
        'experiment_fingerprint': protocol.get('experiment_fingerprint'),
        'arm': arm,
        'decoder_mode': decoder,
        'B_eff': batch_size,
        'config_sha256': config_sha,
        'profile_sha256': profile_sha,
    })
    return decoder, batch_size, config_sha, profile_sha, arm_fingerprint


def _validate_evaluation(path):
    evaluation = _read_json(path)
    if (evaluation.get('split') != 'val'
            or evaluation.get('device') != 'cuda'
            or evaluation.get('sde_samples') != 32
            or len(evaluation.get('samples', [])) != 2):
        raise RuntimeError(f'evaluation contract failed: {path}')
    samples = evaluation['samples']
    sample_ids = [str(sample.get('sample_id')) for sample in samples]
    windows = [sample.get('validation_window_sha256') for sample in samples]
    skipped = [
        str(item.get('sample_id')) for item in evaluation.get('skipped', [])]
    if (sample_ids != EXPECTED_IDS or windows != EXPECTED_WINDOWS or skipped
            or int(evaluation.get('n_skipped', 0)) != 0):
        raise RuntimeError(f'evaluation windows differ from the frozen contract: {path}')
    return evaluation


def _p6_checkpoint(paths, prior_receipt, counters):
    enabled = counters.get('deepspeed_enabled') is True
    candidates = sorted(paths['checkpoints'].glob('checkpoint_*P6*.pt'))
    if candidates:
        candidate = candidates[-1]
        digest = _sha256(candidate)
        if (prior_receipt is not None
                and prior_receipt.get('checkpoint_sha256') != digest):
            raise RuntimeError(
                f'completed arm checkpoint changed for {paths["dir"].name}')
        if enabled:
            ds_name = candidate.stem + '_ds'
            ds_path = paths['checkpoints'] / ds_name
            if ds_path.is_dir():
                ds_digest = _directory_sha256(ds_path)
            elif prior_receipt is not None:
                ds_digest = prior_receipt.get(
                    'deepspeed_checkpoint_sha256')
            else:
                raise FileNotFoundError(
                    f'completed arm lacks DeepSpeed checkpoint: {ds_path}')
            if (not isinstance(ds_digest, str) or len(ds_digest) != 64
                    or (prior_receipt is not None
                        and prior_receipt.get('deepspeed_checkpoint_sha256')
                        != ds_digest)):
                raise RuntimeError(
                    f'completed arm DeepSpeed checkpoint changed: {paths["dir"].name}')
            return candidate, digest, ds_name, ds_digest
        if (prior_receipt is not None
                and prior_receipt.get('deepspeed_enabled') is True):
            raise RuntimeError(
                f'completed arm DeepSpeed mode changed: {paths["dir"].name}')
        return candidate, digest, None, None
    if prior_receipt is not None:
        if prior_receipt.get('deepspeed_enabled') is not enabled:
            raise RuntimeError(
                f'completed arm DeepSpeed mode changed: {paths["dir"].name}')
        return (
            None,
            prior_receipt.get('checkpoint_sha256'),
            prior_receipt.get('deepspeed_checkpoint'),
            prior_receipt.get('deepspeed_checkpoint_sha256'),
        )
    raise FileNotFoundError(
        f'completed arm has no P6 checkpoint: {paths["checkpoints"]}')


def _completed_receipt(arm, run, protocol, prior_receipt):
    paths = _arm_paths(arm)
    required = [paths[name] for name in ('config', 'profile', 'counters', 'metadata')]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'completed arm {arm} lacks files: {missing}')
    decoder, batch_size, config_sha, profile_sha, arm_fingerprint = (
        _arm_identity(arm, protocol, paths))
    counters = _read_json(paths['counters'])
    metadata = _read_json(paths['metadata'])
    deepspeed_enabled = counters.get('deepspeed_enabled', False)
    if type(deepspeed_enabled) is not bool:
        raise RuntimeError(f'completed arm {arm} has invalid backend metadata')
    expected_run_fields = {
        'decoder_mode': decoder,
        'B_eff': batch_size,
        'optimizer_steps': 18000,
        'S_train': 8,
        'S_diagnostic': 32,
        'n_validation_samples': 2,
        'n_skipped_validation_samples': 0,
        'sample_ids': EXPECTED_IDS,
        'validation_window_sha256': EXPECTED_WINDOWS,
        'deepspeed_enabled': deepspeed_enabled,
    }
    if any(run.get(key) != value for key, value in expected_run_fields.items()):
        raise RuntimeError(f'summary entry violates the completed arm contract: {arm}')
    if (run.get('run_status') != 'complete'
            or run.get('protocol_fingerprint') != arm_fingerprint
            or run.get('config_sha256') != config_sha
            or run.get('profile_sha256') != profile_sha
            or metadata.get('decoder_mode') != decoder
            or metadata.get('B_eff') != batch_size
            or metadata.get('config_sha256') != config_sha
            or metadata.get('profile_sha256') != profile_sha
            or metadata.get('deepspeed_enabled', False) is not deepspeed_enabled
            or metadata.get('S_train') != 8
            or metadata.get('S_diagnostic') != 32
            or metadata.get('n_validation_samples') != 2
            or metadata.get('n_skipped_validation_samples') != 0
            or metadata.get('optimizer_steps') != 18000
            or metadata.get('sample_ids') != EXPECTED_IDS
            or metadata.get('validation_window_sha256') != EXPECTED_WINDOWS
            or counters.get('completed') is not True
            or counters.get('optimizer_steps') != 18000):
        raise RuntimeError(f'completed arm artifacts disagree for {arm}')

    metadata_sha = _sha256(paths['metadata'])
    counters_sha = _sha256(paths['counters'])
    config_file_sha = _sha256(paths['config'])
    profile_file_sha = _sha256(paths['profile'])
    if prior_receipt is not None and (
            prior_receipt.get('arm') != arm
            or prior_receipt.get('protocol_fingerprint') != arm_fingerprint
            or prior_receipt.get('sample_ids') != EXPECTED_IDS
            or prior_receipt.get('validation_window_sha256')
            != EXPECTED_WINDOWS
            or prior_receipt.get('evaluation_validated') is not True
            or prior_receipt.get('deepspeed_enabled') is not deepspeed_enabled
            or prior_receipt.get('deepspeed_checkpoint_validated') is not True
            or prior_receipt.get('p6_checkpoint_validated') is not True):
        raise RuntimeError(f'prior completion receipt is invalid for {arm}')
    if prior_receipt is not None:
        for key, value in (
                ('run_metadata_sha256', metadata_sha),
                ('training_counters_sha256', counters_sha),
                ('model_config_sha256', config_file_sha),
                ('data_profile_sha256', profile_file_sha)):
            if prior_receipt.get(key) != value:
                raise RuntimeError(f'restored completed-arm receipt changed: {arm}/{key}')

    if paths['evaluation'].is_file():
        _validate_evaluation(paths['evaluation'])
        evaluation_sha = _sha256(paths['evaluation'])
        if (prior_receipt is not None
                and prior_receipt.get('evaluation_sha256') != evaluation_sha):
            raise RuntimeError(f'completed arm evaluation changed: {arm}')
    elif prior_receipt is not None:
        evaluation_sha = prior_receipt.get('evaluation_sha256')
        if not isinstance(evaluation_sha, str) or len(evaluation_sha) != 64:
            raise RuntimeError(f'completed arm receipt lacks evaluation hash: {arm}')
    else:
        raise FileNotFoundError(f'completed arm has no evaluation: {arm}')

    (checkpoint, checkpoint_sha, deepspeed_checkpoint,
     deepspeed_checkpoint_sha) = _p6_checkpoint(
        paths, prior_receipt, counters)
    if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64:
        raise RuntimeError(f'completed arm receipt lacks checkpoint hash: {arm}')
    if deepspeed_enabled:
        resume_file = counters.get('resume_checkpoint', {}).get('file')
        expected_ds_name = (
            f'{Path(resume_file).stem}_ds'
            if isinstance(resume_file, str) else None)
        if (deepspeed_checkpoint != expected_ds_name
                or not isinstance(deepspeed_checkpoint_sha, str)
                or len(deepspeed_checkpoint_sha) != 64):
            raise RuntimeError(
                f'completed arm receipt lacks DeepSpeed checkpoint: {arm}')
    elif deepspeed_checkpoint is not None or deepspeed_checkpoint_sha is not None:
        raise RuntimeError(
            f'non-DeepSpeed arm has a DeepSpeed checkpoint: {arm}')
    if prior_receipt is not None and (
            prior_receipt.get('deepspeed_checkpoint') != deepspeed_checkpoint
            or prior_receipt.get('deepspeed_checkpoint_sha256')
            != deepspeed_checkpoint_sha):
        raise RuntimeError(
            f'completed arm DeepSpeed receipt changed: {arm}')
    return {
        'arm': arm,
        'protocol_fingerprint': arm_fingerprint,
        'run_metadata_sha256': metadata_sha,
        'training_counters_sha256': counters_sha,
        'model_config_sha256': config_file_sha,
        'data_profile_sha256': profile_file_sha,
        'evaluation_sha256': evaluation_sha,
        'checkpoint_sha256': checkpoint_sha,
        'deepspeed_enabled': deepspeed_enabled,
        'deepspeed_checkpoint': deepspeed_checkpoint,
        'deepspeed_checkpoint_sha256': deepspeed_checkpoint_sha,
        'deepspeed_checkpoint_validated': True,
        'sample_ids': EXPECTED_IDS,
        'validation_window_sha256': EXPECTED_WINDOWS,
        'evaluation_validated': True,
        'p6_checkpoint_validated': True,
    }


def _phase_number(phase):
    if not isinstance(phase, str):
        return None
    return next(
        (number for number in range(1, 7)
         if f' P{number}:' in phase),
        None,
    )


def _active_checkpoint(arm, protocol, paths):
    if not paths['counters'].is_file():
        return None
    counters = _read_json(paths['counters'])
    try:
        optimizer_steps = int(counters.get('optimizer_steps', -1))
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f'active arm {arm} has invalid optimizer counters') from error
    if optimizer_steps == 0:
        return None
    resume = counters.get('resume_checkpoint')
    if not isinstance(resume, dict):
        raise RuntimeError(
            f'active arm {arm} has updates but no phase-boundary pointer')
    filename = resume.get('file')
    phase = resume.get('phase')
    phase_number = _phase_number(phase)
    if (not isinstance(filename, str) or Path(filename).name != filename
            or not filename.startswith('checkpoint_')
            or not filename.endswith('.pt') or resume.get('step') != 3000
            or phase_number is None
            or optimizer_steps != phase_number * 3000
            or counters.get('seed') != 42):
        raise RuntimeError(
            f'active arm {arm} counters are not at an M6 phase boundary')
    checkpoint = paths['checkpoints'] / filename
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f'active arm {arm} phase checkpoint is missing: {checkpoint}')
    deepspeed_enabled = counters.get('deepspeed_enabled', False)
    if type(deepspeed_enabled) is not bool:
        raise RuntimeError(f'active arm {arm} has invalid backend metadata')
    ds_name = resume.get('deepspeed_checkpoint')
    ds_hash = resume.get('deepspeed_checkpoint_sha256')
    if deepspeed_enabled:
        expected_ds_name = checkpoint.stem + '_ds'
        ds_path = paths['checkpoints'] / expected_ds_name
        if (ds_name != expected_ds_name or not ds_path.is_dir()
                or not any(item.is_file() for item in ds_path.rglob('*'))):
            raise RuntimeError(
                f'active arm {arm} lacks its DeepSpeed optimizer checkpoint')
        observed_ds_hash = _directory_sha256(ds_path)
        if not isinstance(ds_hash, str) or observed_ds_hash != ds_hash:
            raise RuntimeError(
                f'active arm {arm} DeepSpeed checkpoint hash changed')
    elif ds_name is not None or ds_hash is not None:
        raise RuntimeError(
            f'active arm {arm} has unexpected DeepSpeed checkpoint metadata')
    return {
        'arm': arm,
        'file': filename,
        'phase': phase,
        'step': 3000,
        'optimizer_steps': optimizer_steps,
        'checkpoint_sha256': _sha256(checkpoint),
        'training_counters_sha256': _sha256(paths['counters']),
        'deepspeed_enabled': deepspeed_enabled,
        'deepspeed_checkpoint': ds_name,
        'deepspeed_checkpoint_sha256': ds_hash,
    }


if not ROOT.is_dir():
    raise FileNotFoundError(f'experiment output is missing: {ROOT}')
summary_path = ROOT / 'summary.json'
protocol_path = ROOT / 'protocol.json'
summary_bytes = summary_path.read_bytes()
protocol_bytes = protocol_path.read_bytes()
summary = json.loads(summary_bytes)
protocol = json.loads(protocol_bytes)
completed = _validate_protocol(summary, protocol)
runtime = _runtime()
manifest_path = ROOT / 'resume_manifest.json'
prior_manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
if prior_manifest and (
        prior_manifest.get('experiment_fingerprint')
        != protocol.get('experiment_fingerprint')
        or prior_manifest.get('source_fingerprint')
        != protocol.get('runtime_source_fingerprint')
        or prior_manifest.get('arm_order') != EXPECTED_ARMS):
    raise RuntimeError('existing resume manifest belongs to another protocol')
prior_receipts = prior_manifest.get('completed_receipts', {})
if not isinstance(prior_receipts, dict):
    raise TypeError('resume manifest completed_receipts must be an object')
runs_by_arm = {run.get('arm'): run for run in summary.get('runs', [])}
receipts = {}
for arm in completed:
    receipts[arm] = _completed_receipt(
        arm, runs_by_arm[arm], protocol, prior_receipts.get(arm))

active_arm = EXPECTED_ARMS[len(completed)] if len(completed) < len(EXPECTED_ARMS) else None
active_checkpoint = None
active_identity = None
if active_arm is not None:
    paths = _arm_paths(active_arm)
    if not paths['config'].is_file() or not paths['profile'].is_file():
        raise FileNotFoundError(f'active arm inputs are missing: {active_arm}')
    _, _, config_sha, profile_sha, arm_fingerprint = _arm_identity(
        active_arm, protocol, paths)
    if paths['metadata'].is_file():
        metadata = _read_json(paths['metadata'])
        if metadata.get('protocol_fingerprint') != arm_fingerprint:
            raise RuntimeError(f'active arm metadata uses another protocol: {active_arm}')
        metadata_sha = _sha256(paths['metadata'])
    else:
        metadata_sha = None
    active_checkpoint = _active_checkpoint(active_arm, protocol, paths)
    active_identity = {
        'arm': active_arm,
        'config_sha256': config_sha,
        'data_profile_sha256': profile_sha,
        'run_metadata_sha256': metadata_sha,
        'checkpoint': active_checkpoint,
    }

session_runtime = list(prior_manifest.get('session_runtime', []))
if (not session_runtime
        or session_runtime[-1].get('session_marker') != runtime['session_marker']):
    session_runtime.append(runtime)
identity = {
    'experiment_fingerprint': protocol.get('experiment_fingerprint'),
    'runtime_source_fingerprint': protocol.get('runtime_source_fingerprint'),
    'protocol_sha256': hashlib.sha256(protocol_bytes).hexdigest(),
    'summary_sha256': hashlib.sha256(summary_bytes).hexdigest(),
    'completed_arms': completed,
    'completed_receipts': receipts,
    'active_arm': active_arm,
    'active_identity': active_identity,
    'session_markers': [item.get('session_marker') for item in session_runtime],
}
state_id = _canonical_hash(identity)
old_state = _read_json(STATE_PATH) if STATE_PATH.is_file() else {}
if old_state.get('state_id') == state_id and ARCHIVE.is_file():
    print(json.dumps({
        'event': 'resume_snapshot_unchanged',
        'state_id': state_id,
        'completed_arms': completed,
        'active_arm': active_arm,
    }), flush=True)
else:
    manifest = {
        'version': 1,
        'experiment_fingerprint': protocol.get('experiment_fingerprint'),
        'source_fingerprint': protocol.get('runtime_source_fingerprint'),
        'arm_order': EXPECTED_ARMS,
        'completed_arms': completed,
        'completed_receipts': receipts,
        'active_arm': active_arm,
        'active_checkpoint': active_checkpoint,
        'active_identity': active_identity,
        'session_runtime': session_runtime,
        'state_identity': identity,
        'state_id': state_id,
        'resume_randomness_note': protocol.get('resume_randomness_note'),
        'updated_unix_time': time.time(),
    }
    _write_json_atomic(manifest_path, manifest)
    files = [summary_path, protocol_path, manifest_path]
    summary_markdown = ROOT / 'summary.md'
    if summary_markdown.is_file():
        files.append(summary_markdown)
    for arm in completed:
        paths = _arm_paths(arm)
        files.extend(paths[name] for name in (
            'config', 'profile', 'counters', 'metadata'))
    if active_arm is not None:
        paths = _arm_paths(active_arm)
        files.extend([paths['config'], paths['profile']])
        if paths['metadata'].is_file():
            files.append(paths['metadata'])
        if active_checkpoint is not None:
            files.append(paths['counters'])
            files.append(paths['checkpoints'] / active_checkpoint['file'])
            if active_checkpoint.get('deepspeed_checkpoint') is not None:
                ds_root = (
                    paths['checkpoints']
                    / active_checkpoint['deepspeed_checkpoint'])
                files.extend(
                    path for path in ds_root.rglob('*')
                    if path.is_file() and not path.is_symlink())
    temporary = ARCHIVE.with_suffix(ARCHIVE.suffix + '.tmp')
    temporary.unlink(missing_ok=True)
    with tarfile.open(temporary, 'w:gz') as tar:
        for path in sorted(set(files)):
            tar.add(path, arcname=Path(ROOT.name) / path.relative_to(ROOT))
    temporary.replace(ARCHIVE)
    archive_sha = _sha256(ARCHIVE)
    state = {
        'version': 1,
        'state_id': state_id,
        'experiment_fingerprint': protocol.get('experiment_fingerprint'),
        'completed_arms': completed,
        'active_arm': active_arm,
        'active_checkpoint': active_checkpoint,
        'archive_sha256': archive_sha,
        'archive_bytes': ARCHIVE.stat().st_size,
        'updated_unix_time': time.time(),
    }
    _write_json_atomic(STATE_PATH, state)
    print(json.dumps({
        'event': 'resume_snapshot_ready',
        'state_id': state_id,
        'completed_arms': completed,
        'active_arm': active_arm,
        'active_checkpoint': active_checkpoint,
        'archive_bytes': state['archive_bytes'],
    }, indent=2), flush=True)
