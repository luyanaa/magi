import json
import subprocess
from pathlib import Path

from tools import colab_path_decoder_watch as watch


def test_failed_runner_status_is_read_before_missing_progress_files(monkeypatch):
    downloaded = []

    def fake_run(command, timeout):
        remote_path = command[-2]
        local_path = Path(command[-1])
        downloaded.append(remote_path)
        if remote_path == '/content/path_decoder_m6_runner_status.json':
            local_path.write_text(json.dumps({
                'status': 'failed',
                'exit_code': 1,
                'completed_arms': [],
            }))
        elif remote_path == '/content/path_decoder_m6_resume_state.json':
            local_path.write_text(json.dumps({
                'state_id': 'last-valid-boundary',
            }))
        else:
            raise AssertionError(
                f'progress file was downloaded after runner failure: {remote_path}')
        return subprocess.CompletedProcess(command, 0, '', '')

    monkeypatch.setattr(watch, 'SESSION', 'test-session')
    monkeypatch.setattr(watch, '_run', fake_run)

    summary, protocol, resume_state, runner_status = watch._fetch_remote_state()

    assert summary is None
    assert protocol is None
    assert resume_state == {'state_id': 'last-valid-boundary'}
    assert runner_status['status'] == 'failed'
    assert downloaded == [
        '/content/path_decoder_m6_runner_status.json',
        '/content/path_decoder_m6_resume_state.json',
    ]


def test_resume_state_absence_requires_explicit_colab_not_found(monkeypatch):
    remote_path = '/content/path_decoder_m6_resume_state.json'

    def fake_run(command, timeout):
        assert command[-1] == remote_path
        return subprocess.CompletedProcess(
            command,
            1,
            '',
            f'[colab] Error: File or directory not found: {remote_path}',
        )

    monkeypatch.setattr(watch, 'SESSION', 'test-session')
    monkeypatch.setattr(watch, '_run', fake_run)

    assert watch._confirm_resume_state_absent()


def test_failed_status_survives_resume_state_transfer_failure(monkeypatch):
    downloaded = []

    def fake_run(command, timeout):
        remote_path = command[-2]
        local_path = Path(command[-1])
        downloaded.append(remote_path)
        if remote_path == '/content/path_decoder_m6_runner_status.json':
            local_path.write_text(json.dumps({'status': 'failed'}))
            return subprocess.CompletedProcess(command, 0, '', '')
        return subprocess.CompletedProcess(
            command, 1, '', '[colab] Error: transport unavailable')

    monkeypatch.setattr(watch, 'SESSION', 'test-session')
    monkeypatch.setattr(watch, '_run', fake_run)

    summary, protocol, resume_state, runner_status = watch._fetch_remote_state()

    assert summary is None
    assert protocol is None
    assert resume_state is None
    assert runner_status['status'] == 'failed'
    assert 'RuntimeError' in runner_status['resume_state_download_error']
    assert downloaded == [
        '/content/path_decoder_m6_runner_status.json',
        '/content/path_decoder_m6_resume_state.json',
    ]


def test_resume_state_transfer_error_is_not_treated_as_absence(monkeypatch):
    def fake_run(command, timeout):
        return subprocess.CompletedProcess(
            command, 1, '', '[colab] Error: transport temporarily unavailable')

    monkeypatch.setattr(watch, 'SESSION', 'test-session')
    monkeypatch.setattr(watch, '_run', fake_run)

    assert not watch._confirm_resume_state_absent()


def test_transient_status_error_does_not_confirm_session_loss(monkeypatch):
    commands = []

    def fake_run(command, timeout):
        commands.append(command)
        return subprocess.CompletedProcess(
            command, 1, '', '[colab] Error: proxy temporarily unavailable')

    monkeypatch.setattr(watch, 'SESSION', 'test-session')
    monkeypatch.setattr(watch, '_run', fake_run)

    assert not watch._session_lost()
    assert commands == [['colab', 'status', '-s', 'test-session']]


def test_session_loss_requires_explicit_not_found_and_empty_inventory(monkeypatch):
    def fake_run(command, timeout):
        if command[1] == 'status':
            return subprocess.CompletedProcess(
                command, 0, "[colab] Session 'test-session' not found.", '')
        assert command == ['colab', 'sessions']
        return subprocess.CompletedProcess(
            command, 0, '[colab] No active sessions found on server.', '')

    monkeypatch.setattr(watch, 'SESSION', 'test-session')
    monkeypatch.setattr(watch, '_run', fake_run)

    assert watch._session_lost()


def test_resume_sync_saves_each_new_boundary_once(tmp_path, monkeypatch):
    archive = tmp_path / 'path_decoder_m6_resume_latest.tar.gz'
    state_path = tmp_path / 'path_decoder_m6_resume_state.json'
    saved = []

    def save(state):
        saved.append(state['state_id'])
        archive.write_bytes(b'checkpoint archive')
        state_path.write_text(json.dumps({
            'state_id': state['state_id'],
            'archive_bytes': len(b'checkpoint archive'),
        }))

    monkeypatch.setattr(watch, 'RESULTS', tmp_path)
    monkeypatch.setattr(watch, '_save_resume_snapshot', save)
    first = {'state_id': 'boundary-1', 'archive_bytes': 18}
    second = {'state_id': 'boundary-2', 'archive_bytes': 18}

    watch._synchronize_resume_snapshot(first)
    watch._synchronize_resume_snapshot(first)
    watch._synchronize_resume_snapshot(second)

    assert saved == ['boundary-1', 'boundary-2']
    assert json.loads(state_path.read_text())['state_id'] == 'boundary-2'
