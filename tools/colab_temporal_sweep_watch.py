from pathlib import Path
import argparse
import json
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
PROGRESS = ROOT / 'tools/colab_temporal_sweep_progress.py'
SNAPSHOT = ROOT / 'tools/colab_temporal_sweep_snapshot.py'
EXPECTED = [1, 3, 6, 15]
LOCAL_SNAPSHOTS = ROOT / 'results/temporal_refinement_m_sweep_components'
INTERVAL_SECONDS = 60
SESSION = ''
SELECTED = []


def _run(command, timeout):
    return subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, timeout=timeout,
        check=False,
    )


def _exec_remote(script, cli_timeout=120, wall_timeout=150):
    return _run([
        'colab', 'exec', '-s', SESSION, '-f', str(script),
        '--timeout', str(cli_timeout),
    ], wall_timeout)


def _report_error(label, error):
    print(f'[watch] {label}: {type(error).__name__}: {error}', flush=True)
    try:
        status = _run(['colab', 'status', '-s', SESSION], 45)
    except subprocess.TimeoutExpired as status_error:
        print(f'[watch] status check timed out: {status_error}', flush=True)
        return True
    if status.returncode == 0:
        print(f'[watch] session status: {status.stdout.strip()}', flush=True)
        return True
    try:
        sessions = _run(['colab', 'sessions'], 45)
    except subprocess.TimeoutExpired as sessions_error:
        print(f'[watch] session-list check timed out: {sessions_error}', flush=True)
        return True
    print(f'[watch] active sessions: {sessions.stdout.strip()}', flush=True)
    if sessions.returncode == 0 and 'No active sessions found' in sessions.stdout:
        print('[watch] no active sessions remain; stopping monitor', flush=True)
        return False
    print('[watch] unable to confirm termination; retaining monitor and retrying', flush=True)
    return True


def _validate_snapshot(path, expected_completed):
    with tarfile.open(path, 'r:gz') as tar:
        root = 'temporal_refinement_m_sweep/'
        summary_member = tar.extractfile(root + 'summary.json')
        protocol_member = tar.extractfile(root + 'protocol.json')
        runtime_member = tar.extractfile(root + 'runtime.json')
        policy_member = tar.extractfile(root + 'artifact_policy.json')
        if (summary_member is None or protocol_member is None
                or runtime_member is None or policy_member is None):
            raise RuntimeError('snapshot lacks summary, protocol, runtime, or artifact policy')
        summary = json.load(summary_member)
        protocol = json.load(protocol_member)
        runtime = json.load(runtime_member)
        policy = json.load(policy_member)
        if 'raw_evaluation_json' not in policy:
            raise RuntimeError('snapshot lacks the raw-evaluation exclusion policy')
        completed = [int(run.get('M')) for run in summary.get('runs', [])]
        if completed != expected_completed:
            raise RuntimeError(f'snapshot has completed Ms {completed}')
        if protocol.get('selected_m_values') != SELECTED:
            raise RuntimeError('snapshot selection differs from this run')
        if completed != SELECTED[:len(completed)]:
            raise RuntimeError('snapshot Ms are not a selected-grid prefix')
        if protocol.get('run_kind') not in {'full_sweep', 'full_budget_subset'}:
            raise RuntimeError('snapshot is not from the fixed full-budget protocol')
        if not runtime.get('gpu_name') or 'T4' not in runtime['gpu_name']:
            raise RuntimeError('snapshot runtime is not a T4')
        names = set(tar.getnames())
        if any(name.endswith('/evaluation.json') for name in names):
            raise RuntimeError('snapshot unexpectedly contains raw evaluation JSON')
        for m_value in completed:
            prefix = f'{root}M_{m_value}/'
            for name in (
                'training_counters.json', 'run_metadata.json',
                'data_profile.json',
            ):
                if prefix + name not in names:
                    raise RuntimeError(f'snapshot M={m_value} lacks {name}')
    return summary


def _save_completed_snapshots(completed, saved):
    new_completed = [m_value for m_value in completed if m_value not in saved]
    if not new_completed:
        return
    latest = completed[-1]
    result = _exec_remote(SNAPSHOT, cli_timeout=180, wall_timeout=210)
    if result.returncode != 0:
        raise RuntimeError(
            f'snapshot command failed ({result.returncode}): {result.stderr[-2000:]}')
    remote_path = f'/content/temporal_refinement_m_sweep_snapshot_M{latest}.tar.gz'
    LOCAL_SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    local_path = LOCAL_SNAPSHOTS / f'{SESSION}_snapshot_M{latest}.tar.gz'
    partial_path = local_path.with_suffix(local_path.suffix + '.part')
    partial_path.unlink(missing_ok=True)
    downloaded = _run([
        'colab', 'download', '-s', SESSION, remote_path, str(partial_path),
    ], 600)
    if downloaded.returncode != 0:
        raise RuntimeError(
            f'snapshot download failed ({downloaded.returncode}): '
            f'{downloaded.stderr[-2000:]}')
    summary = _validate_snapshot(partial_path, completed)
    partial_path.replace(local_path)
    saved.update(completed)
    print(json.dumps({
        'event': 'snapshot_saved',
        'session': SESSION,
        'latest_M': latest,
        'completed_m_values': completed,
        'run_status': summary.get('run_status'),
        'local_path': str(local_path),
        'bytes': local_path.stat().st_size,
    }), flush=True)


def main():
    global SESSION, SELECTED
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', required=True)
    parser.add_argument('--m-values', nargs='+', type=int, required=True)
    args = parser.parse_args()
    SESSION = args.session
    SELECTED = args.m_values
    if (not SELECTED or len(set(SELECTED)) != len(SELECTED)
            or SELECTED != [m for m in EXPECTED if m in SELECTED]):
        raise ValueError(f'--m-values must be a non-empty ordered subset of {EXPECTED}')

    saved = set()
    last_state = None
    print(f'[watch] monitoring Colab session {SESSION} for M={SELECTED}', flush=True)
    while True:
        try:
            result = _exec_remote(PROGRESS, cli_timeout=120, wall_timeout=150)
            if result.returncode != 0:
                keep_going = _report_error(
                    'progress command failed', result.stderr[-2000:])
                if not keep_going:
                    return 2
                time.sleep(60)
                continue
            state = json.loads(result.stdout)
            completed = state.get('completed_m_values', [])
            key = (state.get('process_state'), state.get('latest_phase'),
                   state.get('latest_step_in_phase'), tuple(completed),
                   state.get('protocol_status'), state.get('summary_status'))
            if key != last_state:
                print(json.dumps({
                    'event': 'progress',
                    'session': SESSION,
                    'pid': state.get('pid'),
                    'process_alive': state.get('process_alive'),
                    'latest_phase': state.get('latest_phase'),
                    'latest_step_in_phase': state.get('latest_step_in_phase'),
                    'completed_m_values': completed,
                    'protocol_status': state.get('protocol_status'),
                    'summary_status': state.get('summary_status'),
                }), flush=True)
                last_state = key
            _save_completed_snapshots(completed, saved)
            if (completed == SELECTED and state.get('summary_status') == 'complete'
                    and state.get('protocol_status') == 'complete'):
                return 0
            if not state.get('process_alive'):
                print('[watch] parent process is no longer alive before completion', flush=True)
                return 3
        except subprocess.TimeoutExpired as error:
            keep_going = _report_error('Colab CLI request timed out', error)
            if not keep_going:
                return 2
        except Exception as error:
            print(f'[watch] error: {type(error).__name__}: {error}', flush=True)
            keep_going = _report_error('recovery check', error)
            if not keep_going:
                return 2
        time.sleep(INTERVAL_SECONDS)


if __name__ == '__main__':
    raise SystemExit(main())
