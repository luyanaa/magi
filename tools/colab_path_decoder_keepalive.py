from pathlib import Path
import hashlib
import fcntl
import json
import os
import runpy
import shutil
import sys
import tarfile
import time
import uuid
import subprocess

PROJECT = Path('/content/brain_moe_pinn')
OUTPUT = Path('/content/path_decoder_m6_experiment')
RESUME_ARCHIVE = Path('/content/path_decoder_m6_resume_latest.tar.gz')
RESUME_STATE = Path('/content/path_decoder_m6_resume_state.json')
ARM_ORDER = ['path_b1', 'endpoint_b1', 'endpoint_b4', 'path_b4']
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
LAUNCHER = PROJECT / 'tools/colab_path_decoder_launch.py'
SNAPSHOT = PROJECT / 'tools/colab_path_decoder_snapshot.py'
RESUME_SNAPSHOT = PROJECT / 'tools/colab_path_decoder_resume_snapshot.py'
RUNNER_STATUS = Path('/content/path_decoder_m6_runner_status.json')
POLL_SECONDS = 30
KEEPER_LOCK = Path('/content/path_decoder_m6_keeper.lock')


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


def _validate_resume_archive(path):
    with tarfile.open(path, 'r:gz') as tar:
        members = tar.getmembers()
        names = set()
        for member in members:
            name = Path(member.name)
            if (name.is_absolute() or '..' in name.parts
                    or not name.parts
                    or name.parts[0] != OUTPUT.name
                    or not member.isfile()):
                raise RuntimeError(f'unsafe resume archive member: {member.name!r}')
            if member.name in names:
                raise RuntimeError(f'duplicate resume archive member: {member.name!r}')
            names.add(member.name)
        prefix = OUTPUT.name + '/'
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
                file_digest = hashlib.sha256()
                with tar.extractfile(name) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        file_digest.update(chunk)
                digest.update(file_digest.digest())
            return digest.hexdigest()
        completed = [run.get('arm') for run in summary.get('runs', [])]
        if (protocol.get('arm_order') != ARM_ORDER
                or completed != ARM_ORDER[:len(completed)]
                or protocol.get('completed_arms') != completed
                or manifest.get('completed_arms') != completed
                or protocol.get('run_kind') != 'full_budget_factorial'
                or protocol.get('M') != 6
                or protocol.get('optimizer_updates_per_arm') != 18000
                or protocol.get('S_train') != 8
                or protocol.get('S_diagnostic') != 32
                or protocol.get('split_seed') != 0
                or protocol.get('loader_seed') != 42
                or manifest.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or manifest.get('source_fingerprint')
                != protocol.get('runtime_source_fingerprint')
                or manifest.get('arm_order') != ARM_ORDER):
            raise RuntimeError('resume archive does not match the frozen factorial')
        expected_status = 'complete' if completed == ARM_ORDER else 'in_progress'
        expected_validation = {
            'sample_ids': EXPECTED_IDS,
            'window_sha256': EXPECTED_WINDOWS,
            'skipped_sample_ids': [],
        }
        if (summary.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or summary.get('run_status') != expected_status
                or protocol.get('run_status') != expected_status
                or summary.get('validation_contract')
                not in (None, expected_validation)
                or protocol.get('expected_validation_contract')
                != expected_validation):
            raise RuntimeError('resume archive summary validation failed')
        identity = manifest.get('state_identity')
        if (not isinstance(identity, dict)
                or manifest.get('state_id') != _canonical_hash(identity)
                or identity.get('experiment_fingerprint')
                != protocol.get('experiment_fingerprint')
                or identity.get('completed_arms') != completed
                or identity.get('protocol_sha256')
                != hashlib.sha256(protocol_bytes).hexdigest()
                or identity.get('summary_sha256')
                != hashlib.sha256(summary_bytes).hexdigest()
                or manifest.get('active_identity')
                != identity.get('active_identity')):
            raise RuntimeError('resume archive state identity is invalid')
        active_arm = manifest.get('active_arm')
        active_identity = identity.get('active_identity')
        if active_arm is None:
            if active_identity is not None:
                raise RuntimeError(
                    'resume archive has an unexpected active identity')
        elif (not isinstance(active_identity, dict)
                or active_identity.get('arm') != active_arm
                or active_identity.get('checkpoint')
                != manifest.get('active_checkpoint')):
            raise RuntimeError('resume archive active state identity is invalid')
        receipts = manifest.get('completed_receipts')
        if (not isinstance(receipts, dict)
                or set(receipts) != set(completed)):
            raise RuntimeError('resume archive completed-arm receipts are invalid')
        if (identity.get('completed_receipts') != receipts
                or identity.get('active_arm') != active_arm):
            raise RuntimeError('resume archive state identity omits progress receipts')
        runs_by_arm = {run.get('arm'): run for run in summary.get('runs', [])}
        for arm in completed:
            arm_prefix = prefix + f'arms/{arm}/'
            receipt = receipts[arm]
            required_arm_files = (
                'model_config.json',
                'data_profile.json',
                'training_counters.json',
                'run_metadata.json',
            )
            for filename in required_arm_files:
                member_name = arm_prefix + filename
                if member_name not in names:
                    raise RuntimeError(
                        f'resume archive arm {arm} lacks {filename}')
            counters = json.load(tar.extractfile(
                arm_prefix + 'training_counters.json'))
            metadata = json.load(tar.extractfile(
                arm_prefix + 'run_metadata.json'))
            config = json.load(tar.extractfile(
                arm_prefix + 'model_config.json'))
            profile = json.load(tar.extractfile(
                arm_prefix + 'data_profile.json'))
            run = runs_by_arm[arm]
            decoder, batch_size = MATRIX[arm]
            for field, filename in (
                    ('model_config_sha256', 'model_config.json'),
                    ('data_profile_sha256', 'data_profile.json'),
                    ('training_counters_sha256', 'training_counters.json'),
                    ('run_metadata_sha256', 'run_metadata.json')):
                member = tar.extractfile(arm_prefix + filename)
                digest = hashlib.sha256(member.read()).hexdigest()
                if receipt.get(field) != digest:
                    raise RuntimeError(
                        f'resume archive arm {arm} receipt mismatch: {field}')
            if (run.get('decoder_mode') != decoder
                    or run.get('B_eff') != batch_size
                    or run.get('optimizer_steps') != 18000
                    or run.get('S_train') != 8
                    or run.get('S_diagnostic') != 32
                    or run.get('n_validation_samples') != 2
                    or run.get('n_skipped_validation_samples') != 0
                    or run.get('sample_ids') != EXPECTED_IDS
                    or run.get('validation_window_sha256') != EXPECTED_WINDOWS
                    or run.get('config_sha256')
                    != receipt.get('model_config_sha256')
                    or run.get('profile_sha256')
                    != receipt.get('data_profile_sha256')
                    or counters.get('completed') is not True
                    or counters.get('optimizer_steps') != 18000
                    or metadata.get('status') != 'complete'
                    or metadata.get('protocol_fingerprint')
                    != receipt.get('protocol_fingerprint')
                    or metadata.get('decoder_mode') != decoder
                    or metadata.get('B_eff') != batch_size
                    or metadata.get('config_sha256')
                    != receipt.get('model_config_sha256')
                    or metadata.get('profile_sha256')
                    != receipt.get('data_profile_sha256')
                    or run.get('deepspeed_enabled', False)
                    is not counters.get('deepspeed_enabled', False)
                    or metadata.get('deepspeed_enabled', False)
                    is not counters.get('deepspeed_enabled', False)
                    or metadata.get('sample_ids') != EXPECTED_IDS
                    or metadata.get('validation_window_sha256')
                    != EXPECTED_WINDOWS
                    or config.get('features', {}).get(
                        'observation_decoder_mode') != decoder
                    or profile.get('batch_size') != batch_size
                    or profile.get('latent_substeps_per_window') != 6
                    or run.get('protocol_fingerprint')
                    != receipt.get('protocol_fingerprint')
                    or receipt.get('sample_ids') != EXPECTED_IDS
                    or receipt.get('validation_window_sha256')
                    != EXPECTED_WINDOWS
                    or receipt.get('evaluation_validated') is not True
                    or receipt.get('p6_checkpoint_validated') is not True
                    or receipt.get('deepspeed_enabled')
                    is not counters.get('deepspeed_enabled', False)
                    or receipt.get('deepspeed_checkpoint_validated') is not True
                    or len(str(receipt.get('evaluation_sha256', ''))) != 64
                    or len(str(receipt.get('checkpoint_sha256', ''))) != 64):
                raise RuntimeError(
                    f'resume archive arm {arm} completion receipt is invalid')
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
            ARM_ORDER[len(completed)] if len(completed) < len(ARM_ORDER) else None)
        if active_arm != expected_active:
            raise RuntimeError('resume archive active arm does not follow completion')
        if active_arm is not None:
            active_prefix = prefix + f'arms/{active_arm}/'
            if (active_prefix + 'model_config.json' not in names
                    or active_prefix + 'data_profile.json' not in names):
                raise RuntimeError('resume archive lacks active arm inputs')
            for field, filename in (
                    ('config_sha256', 'model_config.json'),
                    ('data_profile_sha256', 'data_profile.json')):
                stream = tar.extractfile(active_prefix + filename)
                digest = hashlib.sha256(stream.read()).hexdigest()
                if active_identity.get(field) != digest:
                    raise RuntimeError(
                        f'resume archive active arm input hash mismatch: {field}')
            metadata_name = active_prefix + 'run_metadata.json'
            if metadata_name in names:
                metadata_stream = tar.extractfile(metadata_name)
                if (active_identity.get('run_metadata_sha256')
                        != hashlib.sha256(
                            metadata_stream.read()).hexdigest()):
                    raise RuntimeError(
                        'resume archive active metadata hash mismatch')
            elif active_identity.get('run_metadata_sha256') is not None:
                raise RuntimeError(
                    'resume archive references missing active metadata')
        active_checkpoint = manifest.get('active_checkpoint')
        if active_checkpoint is not None:
            if (not isinstance(active_checkpoint, dict)
                    or active_checkpoint.get('arm') != active_arm):
                raise RuntimeError('resume archive active checkpoint is invalid')
            arm_prefix = prefix + f'arms/{active_arm}/'
            checkpoint_name = active_checkpoint.get('file')
            if (not isinstance(checkpoint_name, str)
                    or Path(checkpoint_name).name != checkpoint_name):
                raise RuntimeError('resume archive checkpoint filename is unsafe')
            counter_name = arm_prefix + 'training_counters.json'
            checkpoint_member = arm_prefix + f'checkpoints/{checkpoint_name}'
            if counter_name not in names or checkpoint_member not in names:
                raise RuntimeError('resume archive lacks the active checkpoint files')
            counters = json.load(tar.extractfile(counter_name))
            deepspeed_enabled = counters.get('deepspeed_enabled', False)
            if (type(deepspeed_enabled) is not bool
                    or active_checkpoint.get('deepspeed_enabled')
                    is not deepspeed_enabled):
                raise RuntimeError(
                    'resume archive checkpoint DeepSpeed mode is inconsistent')
            checkpoint_stream = tar.extractfile(checkpoint_member)
            if hashlib.sha256(checkpoint_stream.read()).hexdigest() != (
                    active_checkpoint.get('checkpoint_sha256')):
                raise RuntimeError('resume archive active checkpoint hash is invalid')
            if hashlib.sha256(tar.extractfile(counter_name).read()).hexdigest() != (
                    active_checkpoint.get('training_counters_sha256')):
                raise RuntimeError('resume archive active counters hash is invalid')
            resume = counters.get('resume_checkpoint', {})
            if (resume.get('file') != checkpoint_name
                    or resume.get('phase') != active_checkpoint.get('phase')
                    or resume.get('step') != 3000
                    or counters.get('optimizer_steps')
                    != active_checkpoint.get('optimizer_steps')
                    or resume.get('deepspeed_checkpoint')
                    != active_checkpoint.get('deepspeed_checkpoint')
                    or resume.get('deepspeed_checkpoint_sha256')
                    != active_checkpoint.get(
                        'deepspeed_checkpoint_sha256')):
                raise RuntimeError(
                    'resume archive active counters do not match checkpoint')
            phase_number = next(
                (number for number in range(1, 7)
                 if f' P{number}:' in str(active_checkpoint.get('phase'))),
                None,
            )
            if (phase_number is None
                    or active_checkpoint.get('optimizer_steps')
                    != phase_number * 3000):
                raise RuntimeError(
                    'resume archive checkpoint is not a valid M6 phase boundary')
            ds_name = active_checkpoint.get('deepspeed_checkpoint')
            ds_hash = active_checkpoint.get(
                'deepspeed_checkpoint_sha256')
            if deepspeed_enabled:
                expected_ds_name = Path(checkpoint_name).stem + '_ds'
                ds_prefix = (
                    arm_prefix + f'checkpoints/{expected_ds_name}/')
                if (ds_name != expected_ds_name
                        or member_tree_sha(ds_prefix) != ds_hash):
                    raise RuntimeError(
                        'resume archive DeepSpeed optimizer checkpoint is invalid')
            elif ds_name is not None or ds_hash is not None:
                raise RuntimeError(
                    'non-DeepSpeed resume checkpoint has DeepSpeed state')
        return members, manifest


def _restore_resume_archive():
    if not RESUME_ARCHIVE.is_file():
        if OUTPUT.exists():
            raise FileExistsError(
                f'refusing to overwrite existing output without a resume archive: {OUTPUT}')
        return False
    if OUTPUT.exists():
        raise FileExistsError(
            f'refusing to overlay resume archive on existing output: {OUTPUT}')
    members, manifest = _validate_resume_archive(RESUME_ARCHIVE)
    restore_root = Path('/content') / (
        f'.{OUTPUT.name}.restore-{uuid.uuid4().hex}')
    restore_root.mkdir()
    try:
        with tarfile.open(RESUME_ARCHIVE, 'r:gz') as tar:
            for member in members:
                relative = Path(member.name).relative_to(OUTPUT.name)
                destination = restore_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(
                    destination.name + '.restore.tmp')
                with tar.extractfile(member) as source, temporary.open('wb') as target:
                    shutil.copyfileobj(source, target)
                temporary.replace(destination)
        restore_root.replace(OUTPUT)
    except BaseException:
        shutil.rmtree(restore_root, ignore_errors=True)
        raise
    print(json.dumps({
        'event': 'resume_archive_restored',
        'state_id': manifest['state_id'],
        'completed_arms': manifest['completed_arms'],
        'active_arm': manifest['active_arm'],
        'active_checkpoint': manifest['active_checkpoint'],
    }), flush=True)
    return True


KEEPER_LOCK.parent.mkdir(parents=True, exist_ok=True)
_keeper_lock = KEEPER_LOCK.open('a+')
try:
    fcntl.flock(
        _keeper_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print(
        '[keeper] another keeper already owns this Colab session; '
        'leaving its runner status untouched',
        flush=True,
    )
    _keeper_lock.close()
    raise SystemExit(0)

restored = _restore_resume_archive()
os.environ['PATH_DECODER_SESSION_MARKER'] = str(uuid.uuid4())
runner_command = [sys.executable, str(LAUNCHER), '--foreground']
if restored:
    runner_command.append('--resume-existing')
runner_temporary = RUNNER_STATUS.with_suffix('.json.tmp')
runner_temporary.write_text(json.dumps({
    'status': 'running',
    'started_unix_time': time.time(),
    'session_marker': os.environ['PATH_DECODER_SESSION_MARKER'],
}) + '\n')
runner_temporary.replace(RUNNER_STATUS)
print('[keeper] launching runner in a monitored child process', flush=True)
runner = subprocess.Popen(
    runner_command, cwd=str(PROJECT), env=os.environ.copy())
runner_exit_reported = False

snapshotted = []
last_progress = None
last_resume_state = None
last_error = None
reported_complete = False
while True:
    try:
        runner_exit_code = runner.poll()
        if runner_exit_code is not None and not runner_exit_reported:
            try:
                final_summary = json.loads((OUTPUT / 'summary.json').read_text())
                final_protocol = json.loads((OUTPUT / 'protocol.json').read_text())
                final_arms = [
                    run.get('arm') for run in final_summary.get('runs', [])]
                final_protocol_arms = final_protocol.get(
                    'completed_arms', [])
            except (FileNotFoundError, json.JSONDecodeError):
                final_arms = []
                final_protocol_arms = []
                final_summary = {}
                final_protocol = {}
            runner_status = (
                'complete'
                if (runner_exit_code == 0
                    and final_arms == ARM_ORDER
                    and final_protocol_arms == ARM_ORDER
                    and final_summary.get('run_status') == 'complete'
                    and final_protocol.get('run_status') == 'complete')
                else 'failed')
            if runner_status != 'complete':
                try:
                    runpy.run_path(str(RESUME_SNAPSHOT), run_name='__main__')
                    final_resume_state = json.loads(RESUME_STATE.read_text())
                    if final_resume_state.get('state_id') != last_resume_state:
                        print(json.dumps({
                            'event': 'final_resume_checkpoint_ready',
                            'state_id': final_resume_state.get('state_id'),
                            'completed_arms': final_resume_state.get(
                                'completed_arms'),
                            'active_arm': final_resume_state.get('active_arm'),
                            'active_checkpoint': final_resume_state.get(
                                'active_checkpoint'),
                        }), flush=True)
                        last_resume_state = final_resume_state.get('state_id')
                    if len(final_arms) > len(snapshotted):
                        runpy.run_path(str(SNAPSHOT), run_name='__main__')
                        snapshotted = list(final_arms)
                        print(json.dumps({
                            'event': 'final_compact_snapshot_ready',
                            'completed_arms': snapshotted,
                        }), flush=True)
                except Exception as error:
                    print(
                        '[keeper] final failure snapshot unavailable: '
                        f'{type(error).__name__}: {error}',
                        flush=True,
                    )

            runner_temporary = RUNNER_STATUS.with_suffix('.json.tmp')
            runner_temporary.write_text(json.dumps({
                'status': runner_status,
                'exit_code': runner_exit_code,
                'completed_arms': final_arms,
                'finished_unix_time': time.time(),
                'session_marker': os.environ['PATH_DECODER_SESSION_MARKER'],
            }, indent=2) + '\n')
            runner_temporary.replace(RUNNER_STATUS)
            print(json.dumps({
                'event': 'runner_exit',
                'status': runner_status,
                'exit_code': runner_exit_code,
                'completed_arms': final_arms,
            }), flush=True)
            runner_exit_reported = True
            if runner_status != 'complete':
                break
        summary = json.loads((OUTPUT / 'summary.json').read_text())
        protocol = json.loads((OUTPUT / 'protocol.json').read_text())
        completed = [run.get('arm') for run in summary.get('runs', [])]
        if completed != ARM_ORDER[:len(completed)]:
            raise RuntimeError(f'invalid completed-arm order: {completed}')
        if protocol.get('completed_arms') != completed:
            time.sleep(POLL_SECONDS)
            continue

        summary_status = summary.get('run_status')
        protocol_status = protocol.get('run_status')
        progress = (tuple(completed), summary_status, protocol_status)
        if progress != last_progress:
            print(json.dumps({
                'event': 'progress',
                'completed_arms': completed,
                'summary_status': summary_status,
                'protocol_status': protocol_status,
            }), flush=True)
            last_progress = progress

        runpy.run_path(str(RESUME_SNAPSHOT), run_name='__main__')
        resume_state = json.loads(RESUME_STATE.read_text())
        if resume_state.get('state_id') != last_resume_state:
            print(json.dumps({
                'event': 'resume_checkpoint_ready',
                'state_id': resume_state.get('state_id'),
                'completed_arms': resume_state.get('completed_arms'),
                'active_arm': resume_state.get('active_arm'),
                'active_checkpoint': resume_state.get('active_checkpoint'),
                'archive_bytes': resume_state.get('archive_bytes'),
            }), flush=True)
            last_resume_state = resume_state.get('state_id')

        if len(completed) > len(snapshotted):
            runpy.run_path(str(SNAPSHOT), run_name='__main__')
            snapshotted = list(completed)
            print(json.dumps({
                'event': 'compact_snapshot_ready',
                'completed_arms': snapshotted,
            }), flush=True)
            last_error = None

        if (completed == ARM_ORDER
                and summary_status == 'complete'
                and protocol_status == 'complete'
                and not reported_complete):
            print(
                '[keeper] full matrix is complete; keeping the kernel active '
                'until the local watcher saves the final snapshot',
                flush=True,
            )
            reported_complete = True
        time.sleep(POLL_SECONDS)
    except (FileNotFoundError, json.JSONDecodeError):
        time.sleep(POLL_SECONDS)
    except Exception as error:
        message = f'{type(error).__name__}: {error}'
        if message != last_error:
            print(f'[keeper] snapshot/monitor error: {message}', flush=True)
            last_error = message
        time.sleep(POLL_SECONDS)
