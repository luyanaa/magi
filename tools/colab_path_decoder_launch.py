from pathlib import Path
import argparse
import fcntl
import json
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-existing', action='store_true')
    parser.add_argument('--foreground', action='store_true')
    args = parser.parse_args()

    root = Path('/content/brain_moe_pinn')
    runner = root / 'tools/path_decoder_m6_experiment.py'
    output = Path('/content/path_decoder_m6_experiment')
    log_path = Path('/content/path_decoder_m6_experiment_full.log')
    pid_path = Path('/content/path_decoder_m6_experiment_full.pid')
    lock_path = Path('/content/path_decoder_m6_experiment_full.lock')
    lock_stream = lock_path.open('a')
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(
            'another decoder experiment launch is in progress') from error
    if not runner.is_file():
        raise FileNotFoundError(f'experiment runner is missing: {runner}')
    if output.exists():
        if not args.resume_existing:
            raise FileExistsError(
                f'refusing to reuse existing experiment output: {output}')
        protocol_path = output / 'protocol.json'
        summary_path = output / 'summary.json'
        if not protocol_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(
                'resume output lacks protocol.json or summary.json')
        protocol = json.loads(protocol_path.read_text())
        summary = json.loads(summary_path.read_text())
        expected = ['path_b1', 'endpoint_b1', 'endpoint_b4', 'path_b4']
        completed = [
            run.get('arm') for run in summary.get('runs', [])]
        if (protocol.get('arm_order') != expected
                or completed != expected[:len(completed)]
                or protocol.get('completed_arms') != completed
                or protocol.get('run_kind') != 'full_budget_factorial'):
            raise RuntimeError(
                'existing experiment output does not match the resumable M6 matrix')
    elif args.resume_existing:
        raise FileNotFoundError(
            f'resume output directory does not exist: {output}')
    if pid_path.exists():
        old_pid = int(pid_path.read_text())
        stat_path = Path(f'/proc/{old_pid}/stat')
        if stat_path.exists() and stat_path.read_text().split()[2] != 'Z':
            raise RuntimeError(
                f'experiment already appears active with pid {old_pid}')
        pid_path.unlink()

    command = [
        sys.executable, str(runner),
        '--phase-steps', '3000',
        '--max-samples', '10000',
        '--rollout', '8',
        '--seed', '42',
        '--diagnostic-samples', '32',
        '--sigma-min', '1e-6',
        '--output-dir', str(output),
    ]
    log_stream = log_path.open('w')
    process = subprocess.Popen(
        command, cwd=root, stdin=subprocess.DEVNULL,
        stdout=log_stream, stderr=subprocess.STDOUT,
        start_new_session=not args.foreground, close_fds=True,
    )
    pid_path.write_text(str(process.pid) + '\n')
    launch = {
        'pid': process.pid,
        'arms': ['path_b1', 'endpoint_b1', 'endpoint_b4', 'path_b4'],
        'resuming_existing_output': args.resume_existing,
        'foreground': args.foreground,
        'command': command,
        'log': str(log_path),
        'output': str(output),
    }
    print(json.dumps(launch, indent=2), flush=True)
    if args.foreground:
        try:
            return_code = process.wait()
        finally:
            pid_path.unlink(missing_ok=True)
            log_stream.close()
        return return_code


if __name__ == '__main__':
    raise SystemExit(main() or 0)
