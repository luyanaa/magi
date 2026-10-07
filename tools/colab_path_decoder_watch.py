from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ['path_b1', 'endpoint_b1', 'endpoint_b4', 'path_b4']
LOCAL_SNAPSHOTS = ROOT / 'results/path_decoder_m6_experiment_components'
RESULTS = ROOT / 'results'
INTERVAL_SECONDS = 30
SESSION = ''


def _run(command, timeout):
    return subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, timeout=timeout,
        check=False,
    )


def _fetch_remote_state():
    with tempfile.TemporaryDirectory(prefix='path-decoder-state-') as temp_dir:
        directory = Path(temp_dir)

        def download(name, remote_path):
            local_path = directory / f'{name}.json'
            result = _run([
                'colab', 'download', '-s', SESSION,
                remote_path, str(local_path),
            ], 90)
            if result.returncode != 0:
                detail = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(
                    f'{name} download failed ({result.returncode}): '
                    f'{detail[-2000:]}')
            return json.loads(local_path.read_text())

        runner_status = download(
            'runner_status', '/content/path_decoder_m6_runner_status.json')
        if runner_status.get('status') == 'failed':
            try:
                resume_state = download(
                    'resume_state', '/content/path_decoder_m6_resume_state.json')
            except (
                    RuntimeError,
                    json.JSONDecodeError,
                    subprocess.TimeoutExpired,
            ) as error:
                runner_status = dict(runner_status)
                runner_status['resume_state_download_error'] = (
                    f'{type(error).__name__}: {error}')
                return None, None, None, runner_status
            return None, None, resume_state, runner_status

        summary = download(
            'summary', '/content/path_decoder_m6_experiment/summary.json')
        protocol = download(
            'protocol', '/content/path_decoder_m6_experiment/protocol.json')
        resume_state = download(
            'resume_state', '/content/path_decoder_m6_resume_state.json')
        return summary, protocol, resume_state, runner_status




def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_resume_archive(path, state):
    if (state.get('archive_bytes') != path.stat().st_size
            or state.get('archive_sha256') != _sha256_file(path)):
        raise RuntimeError('resume archive does not match its remote state hash')
    prefix = 'path_decoder_m6_experiment/'
    expected_validation = {
        'sample_ids': ['toyoshima_salt__10', 'toyoshima_salt__4'],
        'window_sha256': [
            '44fd141b347c5e66c83c10f0dc8b8c634b55102b6745759f626030df1935bbe3',
            '7eb7bae54b294665729e54ce61021f797aac8449279725d79c17db71f503c129',
        ],
        'skipped_sample_ids': [],
    }
    matrix = {
        'path_b1': ('causal_path', 1),
        'endpoint_b1': ('endpoint', 1),
        'endpoint_b4': ('endpoint', 4),
        'path_b4': ('causal_path', 4),
    }
    with tarfile.open(path, 'r:gz') as tar:
        members = tar.getmembers()
        names = set()
        for member in members:
            name = Path(member.name)
            if (name.is_absolute() or '..' in name.parts
                    or not name.parts or name.parts[0] != prefix.rstrip('/')
                    or not member.isfile() or member.name in names):
                raise RuntimeError(f'unsafe resume archive member: {member.name!r}')
            names.add(member.name)
        required = {
            prefix + 'protocol.json',
            prefix + 'summary.json',
            prefix + 'resume_manifest.json',
        }
        if not required.issubset(names):
            raise RuntimeError('resume archive lacks protocol, summary, or manifest')
        protocol_bytes = tar.extractfile(prefix + 'protocol.json').read()
        summary_bytes = tar.extractfile(prefix + 'summary.json').read()
        protocol = json.loads(protocol_bytes)
        summary = json.loads(summary_bytes)
        manifest = json.load(tar.extractfile(prefix + 'resume_manifest.json'))
        completed = [run.get('arm') for run in summary.get('runs', [])]
        if (protocol.get('arm_order') != EXPECTED
                or completed != EXPECTED[:len(completed)]
                or protocol.get('completed_arms') != completed
                or protocol.get('run_kind') != 'full_budget_factorial'
                or protocol.get('M') != 6
                or protocol.get('optimizer_updates_per_arm') != 18000
                or protocol.get('S_train') != 8
                or protocol.get('S_diagnostic') != 32
                or protocol.get('split_seed') != 0
                or protocol.get('loader_seed') != 42
                or protocol.get('expected_validation_contract')
                != expected_validation
                or summary.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or manifest.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or manifest.get('source_fingerprint')
                != protocol.get('runtime_source_fingerprint')
                or manifest.get('arm_order') != EXPECTED
                or manifest.get('completed_arms') != completed):
            raise RuntimeError('resume archive differs from the frozen factorial')
        expected_status = 'complete' if completed == EXPECTED else 'in_progress'
        if (summary.get('run_status') != expected_status
                or protocol.get('run_status') != expected_status
                or summary.get('validation_contract')
                not in (None, expected_validation)):
            raise RuntimeError('resume archive progress or validation state is invalid')
        identity = manifest.get('state_identity')
        identity_id = hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(',', ':'),
            allow_nan=False).encode('utf-8')).hexdigest()
        if (not isinstance(identity, dict)
                or manifest.get('state_id') != identity_id
                or state.get('state_id') != identity_id
                or state.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or state.get('completed_arms') != completed
                or identity.get('completed_arms') != completed
                or identity.get('protocol_sha256')
                != hashlib.sha256(protocol_bytes).hexdigest()
                or identity.get('summary_sha256')
                != hashlib.sha256(summary_bytes).hexdigest()
                or manifest.get('active_identity')
                != identity.get('active_identity')
                or state.get('active_arm') != manifest.get('active_arm')
                or state.get('active_checkpoint')
                != manifest.get('active_checkpoint')):
            raise RuntimeError('resume archive state identity does not match')
        receipts = manifest.get('completed_receipts')
        if not isinstance(receipts, dict) or set(receipts) != set(completed):
            raise RuntimeError('resume archive completion receipts are incomplete')
        if (identity.get('completed_receipts') != receipts
                or identity.get('active_arm') != manifest.get('active_arm')):
            raise RuntimeError('resume archive identity omits its receipts or active arm')
        if identity.get('completed_arms') != completed:
            raise RuntimeError('resume archive identity has the wrong completion prefix')
        active_identity = identity.get('active_identity')
        if manifest.get('active_arm') is None:
            if active_identity is not None:
                raise RuntimeError(
                    'resume archive has an unexpected active identity')
        elif (not isinstance(active_identity, dict)
                or active_identity.get('arm') != manifest.get('active_arm')
                or active_identity.get('checkpoint')
                != manifest.get('active_checkpoint')):
            raise RuntimeError('resume archive active identity is invalid')
        allowed = required | {prefix + 'summary.md'}
        runs = {run.get('arm'): run for run in summary.get('runs', [])}

        def member_json(name):
            stream = tar.extractfile(name)
            if stream is None:
                raise RuntimeError(f'resume archive member is missing: {name}')
            return json.load(stream)

        def member_sha(name):
            stream = tar.extractfile(name)
            if stream is None:
                raise RuntimeError(f'resume archive member is missing: {name}')
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
            return digest.hexdigest()

        def member_tree_sha(directory_prefix):
            member_names = sorted(
                name for name in names if name.startswith(directory_prefix))
            if not member_names:
                raise RuntimeError(
                    f'resume archive DeepSpeed checkpoint is empty: {directory_prefix}')
            digest = hashlib.sha256()
            for name in member_names:
                digest.update(name[len(directory_prefix):].encode('utf-8'))
                digest.update(b'\0')
                digest.update(bytes.fromhex(member_sha(name)))
            return digest.hexdigest()

        for arm in completed:
            arm_prefix = prefix + f'arms/{arm}/'
            arm_files = {
                'model_config.json',
                'data_profile.json',
                'training_counters.json',
                'run_metadata.json',
            }
            allowed.update(arm_prefix + name for name in arm_files)
            if not arm_files.issubset({
                    Path(name).relative_to(Path(arm_prefix)).as_posix()
                    for name in names if name.startswith(arm_prefix)}):
                raise RuntimeError(f'resume archive arm {arm} lacks required files')
            receipt = receipts[arm]
            run = runs[arm]
            counters = member_json(arm_prefix + 'training_counters.json')
            metadata = member_json(arm_prefix + 'run_metadata.json')
            config = member_json(arm_prefix + 'model_config.json')
            profile = member_json(arm_prefix + 'data_profile.json')
            decoder, batch_size = matrix[arm]
            if (run.get('decoder_mode') != decoder
                    or run.get('B_eff') != batch_size
                    or run.get('optimizer_steps') != 18000
                    or run.get('S_train') != 8
                    or run.get('S_diagnostic') != 32
                    or run.get('n_validation_samples') != 2
                    or run.get('n_skipped_validation_samples') != 0
                    or run.get('sample_ids')
                    != expected_validation['sample_ids']
                    or run.get('validation_window_sha256')
                    != expected_validation['window_sha256']
                    or run.get('config_sha256')
                    != receipt.get('model_config_sha256')
                    or run.get('profile_sha256')
                    != receipt.get('data_profile_sha256')
                    or metadata.get('status') != 'complete'
                    or metadata.get('protocol_fingerprint')
                    != receipt.get('protocol_fingerprint')
                    or metadata.get('decoder_mode') != decoder
                    or metadata.get('B_eff') != batch_size
                    or metadata.get('config_sha256')
                    != receipt.get('model_config_sha256')
                    or metadata.get('profile_sha256')
                    != receipt.get('data_profile_sha256')
                    or metadata.get('sample_ids')
                    != expected_validation['sample_ids']
                    or metadata.get('validation_window_sha256')
                    != expected_validation['window_sha256']
                    or run.get('deepspeed_enabled', False)
                    is not counters.get('deepspeed_enabled', False)
                    or metadata.get('deepspeed_enabled', False)
                    is not counters.get('deepspeed_enabled', False)
                    or counters.get('completed') is not True
                    or counters.get('optimizer_steps') != 18000
                    or config.get('features', {}).get(
                        'observation_decoder_mode') != decoder
                    or profile.get('batch_size') != batch_size
                    or profile.get('latent_substeps_per_window') != 6):
                raise RuntimeError(f'resume archive arm {arm} is not complete')
            for field, filename in (
                    ('model_config_sha256', 'model_config.json'),
                    ('data_profile_sha256', 'data_profile.json'),
                    ('training_counters_sha256', 'training_counters.json'),
                    ('run_metadata_sha256', 'run_metadata.json')):
                if receipt.get(field) != member_sha(arm_prefix + filename):
                    raise RuntimeError(
                        f'resume archive arm {arm} receipt mismatch: {field}')
            if (receipt.get('sample_ids') != expected_validation['sample_ids']
                    or receipt.get('validation_window_sha256')
                    != expected_validation['window_sha256']
                    or receipt.get('evaluation_validated') is not True
                    or receipt.get('p6_checkpoint_validated') is not True
                    or receipt.get('deepspeed_enabled')
                    is not counters.get('deepspeed_enabled', False)
                    or receipt.get('deepspeed_checkpoint_validated') is not True
                    or len(str(receipt.get('evaluation_sha256', ''))) != 64
                    or len(str(receipt.get('checkpoint_sha256', ''))) != 64):
                raise RuntimeError(
                    f'resume archive arm {arm} receipt is invalid')
            deepspeed_enabled = counters.get('deepspeed_enabled', False)
            if type(deepspeed_enabled) is not bool:
                raise RuntimeError(
                    f'resume archive arm {arm} has invalid backend metadata')
            if deepspeed_enabled:
                resume_file = counters.get('resume_checkpoint', {}).get('file')
                if (not isinstance(resume_file, str)
                        or receipt.get('deepspeed_checkpoint')
                        != f'{Path(resume_file).stem}_ds'
                        or len(str(receipt.get(
                            'deepspeed_checkpoint_sha256', ''))) != 64):
                    raise RuntimeError(
                        f'resume archive arm {arm} lacks its DeepSpeed receipt')
            elif (receipt.get('deepspeed_checkpoint') is not None
                    or receipt.get('deepspeed_checkpoint_sha256') is not None):
                raise RuntimeError(
                    f'resume archive arm {arm} has unexpected DeepSpeed state')
        active_arm = manifest.get('active_arm')
        expected_active = (
            EXPECTED[len(completed)] if len(completed) < len(EXPECTED) else None)
        if active_arm != expected_active:
            raise RuntimeError('resume archive active arm is out of order')
        if active_arm is not None:
            active_prefix = prefix + f'arms/{active_arm}/'
            active_required = {
                active_prefix + 'model_config.json',
                active_prefix + 'data_profile.json',
            }
            if not active_required.issubset(names):
                raise RuntimeError('resume archive lacks active arm inputs')
            allowed.update(active_required)
            metadata_name = active_prefix + 'run_metadata.json'
            if metadata_name in names:
                allowed.add(metadata_name)
                if (active_identity.get('run_metadata_sha256')
                        != member_sha(metadata_name)):
                    raise RuntimeError(
                        'resume archive active metadata differs from identity')
            elif active_identity.get('run_metadata_sha256') is not None:
                raise RuntimeError(
                    'resume archive identity references missing active metadata')
            active_config = active_prefix + 'model_config.json'
            active_profile = active_prefix + 'data_profile.json'
            if (active_identity.get('config_sha256')
                    != member_sha(active_config)
                    or active_identity.get('data_profile_sha256')
                    != member_sha(active_profile)):
                raise RuntimeError('resume archive active inputs differ from identity')
            active_checkpoint = manifest.get('active_checkpoint')
            if active_checkpoint is not None:
                if (not isinstance(active_checkpoint, dict)
                        or active_checkpoint.get('arm') != active_arm):
                    raise RuntimeError('resume archive active checkpoint is invalid')
                filename = active_checkpoint.get('file')
                if (not isinstance(filename, str)
                        or Path(filename).name != filename):
                    raise RuntimeError('resume archive checkpoint filename is unsafe')
                counters_name = active_prefix + 'training_counters.json'
                checkpoint_name = active_prefix + f'checkpoints/{filename}'
                if counters_name not in names or checkpoint_name not in names:
                    raise RuntimeError('resume archive lacks checkpoint sidecar files')
                counters = member_json(counters_name)
                deepspeed_enabled = counters.get('deepspeed_enabled', False)
                if (type(deepspeed_enabled) is not bool
                        or active_checkpoint.get('deepspeed_enabled')
                        is not deepspeed_enabled):
                    raise RuntimeError(
                        'resume checkpoint DeepSpeed mode is inconsistent')
                resume = counters.get('resume_checkpoint', {})
                phase = active_checkpoint.get('phase')
                phase_number = next(
                    (number for number in range(1, 7)
                     if f' P{number}:' in str(phase)),
                    None,
                )
                if (resume.get('file') != filename
                        or resume.get('phase') != phase
                        or resume.get('step') != 3000
                        or counters.get('optimizer_steps')
                        != active_checkpoint.get('optimizer_steps')
                        or phase_number is None
                        or counters.get('optimizer_steps')
                        != phase_number * 3000
                        or member_sha(counters_name)
                        != active_checkpoint.get('training_counters_sha256')
                        or member_sha(checkpoint_name)
                        != active_checkpoint.get('checkpoint_sha256')
                        or resume.get('deepspeed_checkpoint')
                        != active_checkpoint.get('deepspeed_checkpoint')
                        or resume.get('deepspeed_checkpoint_sha256')
                        != active_checkpoint.get(
                            'deepspeed_checkpoint_sha256')):
                    raise RuntimeError(
                        'resume checkpoint/counter pair is invalid')
                allowed.add(counters_name)
                allowed.add(checkpoint_name)
                ds_name = active_checkpoint.get('deepspeed_checkpoint')
                ds_hash = active_checkpoint.get(
                    'deepspeed_checkpoint_sha256')
                if deepspeed_enabled:
                    expected_ds_name = Path(filename).stem + '_ds'
                    ds_prefix = (
                        active_prefix + f'checkpoints/{expected_ds_name}/')
                    if (ds_name != expected_ds_name
                            or member_tree_sha(ds_prefix) != ds_hash):
                        raise RuntimeError(
                            'resume archive DeepSpeed checkpoint is invalid')
                    allowed.update(
                        name for name in names if name.startswith(ds_prefix))
                elif ds_name is not None or ds_hash is not None:
                    raise RuntimeError(
                        'non-DeepSpeed resume checkpoint has DeepSpeed state')
        if names - allowed:
            raise RuntimeError(
                f'resume archive contains unexpected files: {sorted(names - allowed)}')
        return manifest


def _save_resume_snapshot(state):
    RESULTS.mkdir(parents=True, exist_ok=True)
    local_archive = RESULTS / 'path_decoder_m6_resume_latest.tar.gz'
    local_state = RESULTS / 'path_decoder_m6_resume_state.json'
    saved_state = {}
    if local_archive.is_file() and local_state.is_file():
        try:
            saved_state = json.loads(local_state.read_text())
        except json.JSONDecodeError:
            saved_state = {}
    if (saved_state.get('state_id') == state.get('state_id')
            and saved_state.get('archive_bytes') == local_archive.stat().st_size
            and saved_state.get('archive_sha256') == _sha256_file(local_archive)):
        return local_archive
    partial_path = local_archive.with_suffix(local_archive.suffix + '.part')
    partial_path.unlink(missing_ok=True)
    downloaded = _run([
        'colab', 'download', '-s', SESSION,
        '/content/path_decoder_m6_resume_latest.tar.gz', str(partial_path),
    ], 600)
    if downloaded.returncode != 0:
        detail = downloaded.stderr.strip() or downloaded.stdout.strip()
        raise RuntimeError(
            f'resume archive download failed ({downloaded.returncode}): '
            f'{detail[-2000:]}')
    manifest = _validate_resume_archive(partial_path, state)
    partial_path.replace(local_archive)
    state_temporary = local_state.with_suffix(local_state.suffix + '.tmp')
    state_temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True) + '\n')
    state_temporary.replace(local_state)
    print(json.dumps({
        'event': 'resume_archive_saved',
        'session': SESSION,
        'state_id': manifest.get('state_id'),
        'completed_arms': manifest.get('completed_arms'),
        'active_arm': manifest.get('active_arm'),
        'active_checkpoint': manifest.get('active_checkpoint'),
        'local_path': str(local_archive),
        'bytes': local_archive.stat().st_size,
    }), flush=True)
    return local_archive


def _synchronize_resume_snapshot(state):
    state_id = state.get('state_id') if isinstance(state, dict) else None
    if not isinstance(state_id, str):
        raise RuntimeError('remote resume state has no valid state ID')
    RESULTS.mkdir(parents=True, exist_ok=True)
    local_archive = RESULTS / 'path_decoder_m6_resume_latest.tar.gz'
    local_state = RESULTS / 'path_decoder_m6_resume_state.json'
    try:
        saved_state = json.loads(local_state.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        saved_state = {}
    if (saved_state.get('state_id') != state_id
            or not local_archive.is_file()
            or local_archive.stat().st_size != state.get('archive_bytes')):
        _save_resume_snapshot(state)
    try:
        saved_state = json.loads(local_state.read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise RuntimeError(
            'local resume sidecar was not saved after synchronization') from error
    if saved_state.get('state_id') != state_id:
        raise RuntimeError(
            'local resume sidecar does not match the remote state ID')




def _session_lost():
    try:
        status = _run(['colab', 'status', '-s', SESSION], 45)
    except subprocess.TimeoutExpired as error:
        print(f'[watch] session status timed out: {error}', flush=True)
        return False
    detail = status.stderr.strip() or status.stdout.strip()
    if f"Session '{SESSION}' not found" not in detail:
        if status.returncode == 0:
            print(f'[watch] session status: {status.stdout.strip()}', flush=True)
        else:
            print(
                '[watch] session status did not explicitly confirm loss: '
                f'{detail[-1000:]}',
                flush=True,
            )
        return False
    try:
        sessions = _run(['colab', 'sessions'], 45)
    except subprocess.TimeoutExpired as error:
        print(f'[watch] session-list check timed out: {error}', flush=True)
        return False
    print(f'[watch] active sessions: {sessions.stdout.strip()}', flush=True)
    if sessions.returncode == 0 and 'No active sessions found' in sessions.stdout:
        print('[watch] Colab session loss confirmed', flush=True)
        return True
    return False


def _confirm_resume_state_absent():
    remote_path = '/content/path_decoder_m6_resume_state.json'
    try:
        result = _run([
            'colab', 'ls', '-s', SESSION, remote_path,
        ], 45)
    except subprocess.TimeoutExpired as error:
        print(f'[watch] resume-state listing timed out: {error}', flush=True)
        return False
    if result.returncode == 0:
        return False
    detail = result.stderr.strip() or result.stdout.strip()
    return f'File or directory not found: {remote_path}' in detail


def _validate_snapshot(path, expected_completed):
    root = 'path_decoder_m6_experiment/'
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
    matrix = {
        'path_b1': ('causal_path', 1),
        'endpoint_b1': ('endpoint', 1),
        'endpoint_b4': ('endpoint', 4),
        'path_b4': ('causal_path', 4),
    }
    with tarfile.open(path, 'r:gz') as tar:
        members = tar.getmembers()
        names = set()
        for member in members:
            name = Path(member.name)
            if (name.is_absolute() or '..' in name.parts
                    or not name.parts or name.parts[0] != root.rstrip('/')
                    or not member.isfile() or member.name in names):
                raise RuntimeError(f'unsafe compact snapshot member: {member.name!r}')
            names.add(member.name)
        required_top = {
            root + 'summary.json',
            root + 'protocol.json',
            root + 'resume_manifest.json',
            root + 'runtime.json',
            root + 'artifact_policy.json',
        }
        if not required_top.issubset(names):
            raise RuntimeError(
                'snapshot lacks summary, protocol, resume manifest, runtime, or policy')
        if (any(name.endswith('/evaluation.json') for name in names)
                or any('/checkpoints/' in name or '/logs/' in name
                       for name in names)):
            raise RuntimeError('snapshot unexpectedly contains raw training artifacts')

        def member_bytes(name):
            stream = tar.extractfile(name)
            if stream is None:
                raise RuntimeError(f'snapshot member is missing: {name}')
            return stream.read()

        def member_json(name):
            return json.loads(member_bytes(name))

        def member_sha(name):
            return hashlib.sha256(member_bytes(name)).hexdigest()

        summary_bytes = member_bytes(root + 'summary.json')
        protocol_bytes = member_bytes(root + 'protocol.json')
        summary = json.loads(summary_bytes)
        protocol = json.loads(protocol_bytes)
        manifest = member_json(root + 'resume_manifest.json')
        runtime = member_json(root + 'runtime.json')
        policy = member_json(root + 'artifact_policy.json')
        completed = [run.get('arm') for run in summary.get('runs', [])]
        if completed != expected_completed or completed != EXPECTED[:len(completed)]:
            raise RuntimeError(f'snapshot has invalid completed arms {completed}')
        if (protocol.get('arm_order') != EXPECTED
                or protocol.get('completed_arms') != completed
                or protocol.get('run_kind') != 'full_budget_factorial'
                or protocol.get('M') != 6
                or protocol.get('optimizer_updates_per_arm') != 18000
                or protocol.get('S_train') != 8
                or protocol.get('S_diagnostic') != 32
                or protocol.get('split_seed') != 0
                or protocol.get('loader_seed') != 42
                or protocol.get('expected_validation_contract')
                != expected_validation
                or protocol.get('experiment_fingerprint')
                != summary.get('experiment_fingerprint')):
            raise RuntimeError('snapshot protocol differs from the fixed factorial')
        expected_status = 'complete' if completed == EXPECTED else 'in_progress'
        if (summary.get('run_status') != expected_status
                or protocol.get('run_status') != expected_status
                or summary.get('validation_contract')
                not in (None, expected_validation)):
            raise RuntimeError('snapshot progress/validation status is invalid')
        identity = manifest.get('state_identity')
        if not isinstance(identity, dict):
            raise RuntimeError('snapshot resume manifest lacks a state identity')
        state_id = hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(',', ':'),
            allow_nan=False).encode('utf-8')).hexdigest()
        if (manifest.get('state_id') != state_id
                or manifest.get('completed_arms') != completed
                or manifest.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or manifest.get('source_fingerprint')
                != protocol.get('runtime_source_fingerprint')
                or identity.get('summary_sha256')
                != hashlib.sha256(summary_bytes).hexdigest()
                or identity.get('protocol_sha256')
                != hashlib.sha256(protocol_bytes).hexdigest()):
            raise RuntimeError('snapshot resume manifest does not match the results')
        receipts = manifest.get('completed_receipts')
        if not isinstance(receipts, dict) or set(receipts) != set(completed):
            raise RuntimeError('snapshot completion receipts are incomplete')
        if (not runtime.get('gpu_name') or 'T4' not in runtime['gpu_name']
                or 'raw_evaluation_json' not in policy):
            raise RuntimeError('snapshot runtime or artifact policy is invalid')
        source_sha256 = runtime.get('source_sha256')
        source_fingerprint = hashlib.sha256(json.dumps(
            source_sha256, sort_keys=True, separators=(',', ':'),
            allow_nan=False).encode('utf-8')).hexdigest()
        if (not isinstance(source_sha256, dict)
                or source_fingerprint != protocol.get('runtime_source_fingerprint')):
            raise RuntimeError('snapshot runtime sources differ from the protocol')

        allowed = required_top | {root + 'summary.md'}
        runs = {run.get('arm'): run for run in summary.get('runs', [])}
        for arm in completed:
            prefix = f'{root}arms/{arm}/'
            arm_files = (
                'model_config.json',
                'data_profile.json',
                'training_counters.json',
                'run_metadata.json',
            )
            if any(prefix + name not in names for name in arm_files):
                raise RuntimeError(f'snapshot arm {arm} lacks required metadata')
            allowed.update(prefix + name for name in arm_files)
            run = runs[arm]
            receipt = receipts[arm]
            config = member_json(prefix + 'model_config.json')
            profile = member_json(prefix + 'data_profile.json')
            counters = member_json(prefix + 'training_counters.json')
            metadata = member_json(prefix + 'run_metadata.json')
            decoder, batch_size = matrix[arm]
            if (run.get('decoder_mode') != decoder
                    or run.get('B_eff') != batch_size
                    or run.get('optimizer_steps') != 18000
                    or run.get('S_train') != 8
                    or run.get('S_diagnostic') != 32
                    or run.get('n_validation_samples') != 2
                    or run.get('n_skipped_validation_samples') != 0
                    or run.get('sample_ids') != expected_ids
                    or run.get('validation_window_sha256') != expected_windows
                    or counters.get('completed') is not True
                    or counters.get('optimizer_steps') != 18000
                    or metadata.get('status') != 'complete'
                    or metadata.get('protocol_fingerprint')
                    != receipt.get('protocol_fingerprint')
                    or run.get('protocol_fingerprint')
                    != receipt.get('protocol_fingerprint')
                    or config.get('features', {}).get(
                        'observation_decoder_mode') != decoder
                    or profile.get('batch_size') != batch_size
                    or run.get('deepspeed_enabled', False)
                    is not counters.get('deepspeed_enabled', False)
                    or metadata.get('deepspeed_enabled', False)
                    is not counters.get('deepspeed_enabled', False)
                    or profile.get('latent_substeps_per_window') != 6):
                raise RuntimeError(f'snapshot arm {arm} violates the result contract')
            for field, filename in (
                    ('model_config_sha256', 'model_config.json'),
                    ('data_profile_sha256', 'data_profile.json'),
                    ('training_counters_sha256', 'training_counters.json'),
                    ('run_metadata_sha256', 'run_metadata.json')):
                if receipt.get(field) != member_sha(prefix + filename):
                    raise RuntimeError(
                        f'snapshot arm {arm} receipt mismatch: {field}')
            if (receipt.get('sample_ids') != expected_ids
                    or receipt.get('validation_window_sha256') != expected_windows
                    or receipt.get('evaluation_validated') is not True
                    or receipt.get('p6_checkpoint_validated') is not True
                    or receipt.get('deepspeed_enabled')
                    is not counters.get('deepspeed_enabled', False)
                    or receipt.get('deepspeed_checkpoint_validated') is not True
                    or len(str(receipt.get('evaluation_sha256', ''))) != 64
                    or len(str(receipt.get('checkpoint_sha256', ''))) != 64):
                raise RuntimeError(f'snapshot arm {arm} receipt is invalid')
            deepspeed_enabled = counters.get('deepspeed_enabled', False)
            if type(deepspeed_enabled) is not bool:
                raise RuntimeError(
                    f'snapshot arm {arm} has invalid backend metadata')
            if deepspeed_enabled:
                resume_file = counters.get('resume_checkpoint', {}).get('file')
                if (not isinstance(resume_file, str)
                        or receipt.get('deepspeed_checkpoint')
                        != f'{Path(resume_file).stem}_ds'
                        or len(str(receipt.get(
                            'deepspeed_checkpoint_sha256', ''))) != 64):
                    raise RuntimeError(
                        f'snapshot arm {arm} lacks its DeepSpeed receipt')
            elif (receipt.get('deepspeed_checkpoint') is not None
                    or receipt.get('deepspeed_checkpoint_sha256') is not None):
                raise RuntimeError(
                    f'snapshot arm {arm} has unexpected DeepSpeed state')
        if names - allowed:
            raise RuntimeError(
                f'snapshot contains unexpected files: {sorted(names - allowed)}')
    return summary, protocol


def _save_completed_snapshots(completed, saved):
    new_completed = [arm for arm in completed if arm not in saved]
    if not new_completed:
        return None
    latest = completed[-1]
    remote_path = f'/content/path_decoder_m6_experiment_snapshot_after_{latest}.tar.gz'
    LOCAL_SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    local_path = LOCAL_SNAPSHOTS / f'{SESSION}_snapshot_after_{latest}.tar.gz'
    partial_path = local_path.with_suffix(local_path.suffix + '.part')
    partial_path.unlink(missing_ok=True)
    downloaded = _run([
        'colab', 'download', '-s', SESSION, remote_path, str(partial_path),
    ], 600)
    if downloaded.returncode != 0:
        detail = downloaded.stderr.strip() or downloaded.stdout.strip()
        raise RuntimeError(
            f'snapshot download failed ({downloaded.returncode}): {detail[-2000:]}')
    summary, protocol = _validate_snapshot(partial_path, completed)
    partial_path.replace(local_path)
    saved.update(completed)
    print(json.dumps({
        'event': 'snapshot_saved',
        'session': SESSION,
        'latest_arm': latest,
        'completed_arms': completed,
        'run_status': summary.get('run_status'),
        'protocol_status': protocol.get('run_status'),
        'local_path': str(local_path),
        'bytes': local_path.stat().st_size,
    }), flush=True)
    return local_path


def _finalize_snapshot(path):
    artifact_path = RESULTS / 'path_decoder_m6_experiment_artifacts.tar.gz'
    result_dir = RESULTS / 'path_decoder_m6_experiment'
    if artifact_path.exists() or result_dir.exists():
        raise FileExistsError(
            'refusing to overwrite existing results/path_decoder_m6_experiment artifacts')
    shutil.copy2(path, artifact_path)
    result_dir.mkdir(parents=True)
    with tarfile.open(path, 'r:gz') as tar:
        members = tar.getmembers()
        seen = set()
        for member in members:
            name = Path(member.name)
            if (name.is_absolute() or '..' in name.parts
                    or not member.isfile() or member.name in seen):
                raise RuntimeError(f'unsafe snapshot member {member.name!r}')
            seen.add(member.name)
            destination = RESULTS / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.extract.tmp')
            with tar.extractfile(member) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target)
            temporary.replace(destination)
    print(json.dumps({
        'event': 'final_artifacts_saved',
        'archive': str(artifact_path),
        'extracted_summary': str(result_dir / 'summary.json'),
    }), flush=True)


def _stop_session():
    result = _run(['colab', 'stop', '-s', SESSION], 60)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        print(f'[watch] Colab stop failed: {detail[-2000:]}', flush=True)
    else:
        print(f'[watch] stopped Colab session {SESSION}', flush=True)



def _return_after_session_loss():
    resume_archive = RESULTS / 'path_decoder_m6_resume_latest.tar.gz'
    resume_state = RESULTS / 'path_decoder_m6_resume_state.json'
    if resume_archive.is_file() and resume_state.is_file():
        state = json.loads(resume_state.read_text())
        print(json.dumps({
            'event': 'session_lost_recovery_ready',
            'resume_archive': str(resume_archive),
            'state_id': state.get('state_id'),
            'completed_arms': state.get('completed_arms'),
            'active_arm': state.get('active_arm'),
            'active_checkpoint': state.get('active_checkpoint'),
        }), flush=True)
    else:
        print(
            '[watch] session ended before a local phase checkpoint sidecar '
            'was available',
            flush=True,
        )
    return 2

def _return_after_runner_failure(runner_status):
    resume_archive = RESULTS / 'path_decoder_m6_resume_latest.tar.gz'
    resume_state = RESULTS / 'path_decoder_m6_resume_state.json'
    event = {
        'event': 'runner_failed_recovery_ready',
        'runner_status': runner_status,
    }
    if resume_archive.is_file() and resume_state.is_file():
        state = json.loads(resume_state.read_text())
        event.update({
            'resume_archive': str(resume_archive),
            'state_id': state.get('state_id'),
            'completed_arms': state.get('completed_arms'),
            'active_arm': state.get('active_arm'),
            'active_checkpoint': state.get('active_checkpoint'),
        })
    else:
        event['resume_archive'] = None
    print(json.dumps(event), flush=True)
    return 2

def main():
    global SESSION, INTERVAL_SECONDS
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', required=True)
    parser.add_argument('--interval', type=int, default=INTERVAL_SECONDS)
    args = parser.parse_args()
    SESSION = args.session
    INTERVAL_SECONDS = max(10, args.interval)

    saved = set()
    last_state = None
    latest_snapshot = None
    print(f'[watch] monitoring Colab session {SESSION} for the full M6 2x2', flush=True)
    while True:
        try:
            summary, protocol, resume_state, runner_status = (
                _fetch_remote_state())
            if runner_status.get('status') == 'failed':
                if resume_state is None:
                    print(
                        '[watch] runner failed, but its latest recovery state '
                        f'is unavailable: {runner_status.get("resume_state_download_error")}; '
                        'keeping the Colab session active for retry',
                        flush=True,
                    )
                    if _session_lost():
                        return _return_after_session_loss()
                    if _confirm_resume_state_absent():
                        runner_status['resume_state_missing_confirmed'] = True
                        print(
                            '[watch] confirmed that no remote recovery-state '
                            'file exists; preserving any older local sidecar',
                            flush=True,
                        )
                        _stop_session()
                        return _return_after_runner_failure(runner_status)
                    time.sleep(INTERVAL_SECONDS)
                    continue
                _synchronize_resume_snapshot(resume_state)
                print(json.dumps({
                    'event': 'runner_failed',
                    'runner_status': runner_status,
                    'local_resume_archive': str(
                        RESULTS / 'path_decoder_m6_resume_latest.tar.gz'),
                }), flush=True)
                _stop_session()
                return _return_after_runner_failure(runner_status)
            runs = summary.get('runs', [])
            completed = [run.get('arm') for run in runs]
            if completed != EXPECTED[:len(completed)]:
                raise RuntimeError(
                    f'remote completed-arm order is invalid: {completed}')
            if protocol.get('completed_arms') != completed:
                raise RuntimeError('protocol and summary completed arms disagree')
            summary_status = summary.get('run_status')
            protocol_status = protocol.get('run_status')
            _synchronize_resume_snapshot(resume_state)
            key = (tuple(completed), protocol_status, summary_status)
            if key != last_state:
                print(json.dumps({
                    'event': 'progress',
                    'session': SESSION,
                    'completed_arms': completed,
                    'protocol_status': protocol_status,
                    'summary_status': summary_status,
                }), flush=True)
                last_state = key
            if completed:
                new_snapshot = _save_completed_snapshots(completed, saved)
                if new_snapshot is not None:
                    latest_snapshot = new_snapshot
            if completed == EXPECTED and (
                    summary_status == 'complete'
                    and protocol_status == 'complete'):
                local_resume_state = json.loads(
                    (RESULTS / 'path_decoder_m6_resume_state.json').read_text())
                if (resume_state.get('completed_arms') != EXPECTED
                        or local_resume_state.get('state_id')
                        != resume_state.get('state_id')):
                    print(
                        '[watch] waiting for the final resumable sidecar',
                        flush=True,
                    )
                    time.sleep(INTERVAL_SECONDS)
                    continue
                if latest_snapshot is None:
                    latest_snapshot = LOCAL_SNAPSHOTS / (
                        f'{SESSION}_snapshot_after_{EXPECTED[-1]}.tar.gz')
                    if not latest_snapshot.is_file():
                        raise FileNotFoundError(
                            'final compact snapshot is missing')
                _finalize_snapshot(latest_snapshot)
                _stop_session()
                return 0
        except subprocess.TimeoutExpired as error:
            print(f'[watch] Colab CLI request timed out: {error}', flush=True)
            if _session_lost():
                return _return_after_session_loss()
        except Exception as error:
            print(f'[watch] error: {type(error).__name__}: {error}', flush=True)
            if _session_lost():
                return _return_after_session_loss()
        time.sleep(INTERVAL_SECONDS)


if __name__ == '__main__':
    raise SystemExit(main())
