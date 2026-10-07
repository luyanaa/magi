from pathlib import Path
import argparse
import copy
import importlib.util
import json
import math
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
M_GRID = [1, 3, 6, 15]
ARCHIVE_ROOT = 'temporal_refinement_m_sweep/'
COMPONENT_FILES = (
    'training_counters.json',
    'run_metadata.json',
    'data_profile.json',
)
REQUIRED_METRICS = {
    'point_marginal': ('marginal_crps', 'overdispersion_penalty'),
    'path': ('energy_score', 'autocorrelation_mse'),
    'state_dynamics': ('D_kernel_tderica',),
    'distribution': ('pooled_sample_wasserstein1', 'pooled_sample_kl'),
    'latent_stochasticity': ('P_f_drift_power', 'P_D_trace_q'),
    'encoded_residual': (
        'raw_rms', 'trusted_standardized_rms', 'valid_dimension_fraction',
        'predictive_std_median', 'predictive_std_p05', 'predictive_std_p95',
        'lag_autocorrelation_rms_1', 'lag_autocorrelation_rms_2',
        'lag_autocorrelation_rms_4',
    ),
}


def _json_member(tar, name):
    member = tar.extractfile(name)
    if member is None:
        raise RuntimeError(f'archive lacks {name}')
    return json.load(member)


def _bytes_member(tar, name):
    member = tar.extractfile(name)
    if member is None:
        raise RuntimeError(f'archive lacks {name}')
    return member.read()


def _normalized_protocol(protocol):
    normalized = copy.deepcopy(protocol)
    for key in ('run_kind', 'selected_m_values', 'run_status'):
        normalized.pop(key, None)
    return normalized


def _normalized_profile(profile):
    normalized = copy.deepcopy(profile)
    normalized.pop('latent_substeps_per_window', None)
    normalized.pop('control_note', None)
    return normalized


def _require_finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f'{label} is missing or non-numeric: {value!r}')
    if not math.isfinite(float(value)):
        raise RuntimeError(f'{label} is non-finite: {value!r}')


def _load_component(archive_path, m_value):
    archive_path = Path(archive_path).resolve()
    with tarfile.open(archive_path, 'r:gz') as tar:
        protocol = _json_member(tar, ARCHIVE_ROOT + 'protocol.json')
        summary = _json_member(tar, ARCHIVE_ROOT + 'summary.json')
        runtime = _json_member(tar, ARCHIVE_ROOT + 'runtime.json')
        artifact_policy = _json_member(
            tar, ARCHIVE_ROOT + 'artifact_policy.json')
        if not artifact_policy.get('raw_evaluation_json'):
            raise RuntimeError(f'{archive_path} lacks its transfer-size policy')
        if any(name.endswith('/evaluation.json') for name in tar.getnames()):
            raise RuntimeError(f'{archive_path} contains raw evaluation JSON')
        completed = [int(run['M']) for run in summary.get('runs', [])]
        if m_value not in completed:
            raise RuntimeError(
                f'{archive_path} does not contain completed M={m_value}; '
                f'contains {completed}')
        if m_value not in protocol.get('selected_m_values', []):
            raise RuntimeError(f'{archive_path} did not select M={m_value}')
        if protocol.get('run_kind') not in {'full_sweep', 'full_budget_subset'}:
            raise RuntimeError(f'{archive_path} is not a full-budget run')
        run = next(run for run in summary['runs'] if int(run['M']) == m_value)
        validation = summary.get('validation_contract')
        if not validation:
            raise RuntimeError(f'{archive_path} lacks the validation contract')
        prefix = f'{ARCHIVE_ROOT}M_{m_value}/'
        raw_files = {
            name: _bytes_member(tar, prefix + name)
            for name in COMPONENT_FILES
        }
        files = {name: json.loads(content) for name, content in raw_files.items()}

    metadata = files['run_metadata.json']
    counters = files['training_counters.json']
    profile = files['data_profile.json']
    if metadata.get('status') != 'complete' or int(metadata.get('M', -1)) != m_value:
        raise RuntimeError(f'M={m_value} run metadata is incomplete or mismatched')
    if not math.isclose(
            float(run.get('dt_s', -1)), 15.0 / m_value,
            rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f'M={m_value} nominal dt differs from the protocol')
    if int(run.get('optimizer_steps', -1)) != 18000:
        raise RuntimeError(f'M={m_value} summary does not report 18,000 updates')
    if int(metadata.get('optimizer_steps', -1)) != 18000:
        raise RuntimeError(f'M={m_value} metadata does not report 18,000 updates')
    if not counters.get('completed') or int(counters.get('optimizer_steps', -1)) != 18000:
        raise RuntimeError(f'M={m_value} training counters are incomplete')
    if int(counters.get('seed', -1)) != int(protocol['seed']):
        raise RuntimeError(f'M={m_value} training seed differs from protocol')
    if int(counters.get('latent_transition_evaluations', -1)) != int(
            run.get('latent_transition_evaluations', -2)):
        raise RuntimeError(f'M={m_value} transition counts disagree')
    if (protocol.get('validation_split') != 'val'
            or protocol.get('S_diagnostic') != 32
            or protocol.get('batch_size') != 1
            or protocol.get('planned_optimizer_updates_per_m') != 18000):
        raise RuntimeError(f'M={m_value} protocol differs from the frozen contract')
    if (int(run.get('S_train', -1)) != 8
            or int(run.get('S_diagnostic', -1)) != 32):
        raise RuntimeError(f'M={m_value} sample counts differ from protocol')
    if (int(profile.get('latent_substeps_per_window', -1)) != m_value
            or int(profile.get('loader_seed', -1)) != int(protocol['loader_seed'])
            or int(profile.get('batch_size', -1)) != 1):
        raise RuntimeError(f'M={m_value} data profile differs from protocol')
    sample_ids = validation.get('sample_ids', [])
    window_hashes = validation.get('window_sha256', [])
    skipped_ids = validation.get('skipped_sample_ids', [])
    if not sample_ids or len(sample_ids) != len(window_hashes):
        raise RuntimeError(f'M={m_value} validation IDs/hashes are incomplete')
    if run.get('sample_ids') != sample_ids:
        raise RuntimeError(f'M={m_value} summary IDs differ from its contract')
    if run.get('validation_window_sha256') != window_hashes:
        raise RuntimeError(f'M={m_value} summary hashes differ from its contract')
    if int(run.get('n_validation_samples', -1)) != len(sample_ids):
        raise RuntimeError(f'M={m_value} validation count differs from its contract')
    if int(run.get('n_skipped_validation_samples', -1)) != len(skipped_ids):
        raise RuntimeError(f'M={m_value} skipped-sample count differs')
    groups = run.get('groups', {})
    for group_name, metric_names in REQUIRED_METRICS.items():
        group = groups.get(group_name, {})
        for metric_name in metric_names:
            _require_finite(
                group.get(metric_name),
                f'M={m_value} {group_name}.{metric_name}')
    if not groups.get('point_marginal', {}).get('r_sigma_by_horizon'):
        raise RuntimeError(f'M={m_value} has no horizon-wise r_sigma metrics')
    for horizon, value in groups.get('point_marginal', {}).get(
            'r_sigma_by_horizon', {}).items():
        _require_finite(value, f'M={m_value} r_sigma[{horizon}]')
    runtime_identity = {
        'gpu_name': runtime.get('gpu_name'),
        'torch_version': runtime.get('torch_version'),
        'cuda_version': runtime.get('cuda_version'),
        'numpy_version': runtime.get('numpy_version'),
        'scipy_version': runtime.get('scipy_version'),
        'source_sha256': runtime.get('source_sha256'),
    }
    if not runtime_identity['gpu_name'] or 'T4' not in runtime_identity['gpu_name']:
        raise RuntimeError(f'M={m_value} runtime is not a T4')
    suffix = re.search(r'(.+)_snapshot_M\d+\.tar\.gz$', archive_path.name)
    runtime_identity['colab_session'] = suffix.group(1) if suffix else archive_path.stem
    runtime_identity['component_archive'] = str(archive_path.relative_to(ROOT)) if archive_path.is_relative_to(ROOT) else str(archive_path)
    return {
        'protocol': protocol,
        'normalized_protocol': _normalized_protocol(protocol),
        'summary': summary,
        'validation': validation,
        'run': run,
        'files': raw_files,
        'profile': profile,
        'normalized_profile': _normalized_profile(profile),
        'runtime': runtime_identity,
    }


def _main():
    parser = argparse.ArgumentParser(description='Merge validated T4 M-sweep components')
    for m_value in M_GRID:
        parser.add_argument(f'--m{m_value}', required=True, type=Path)
    args = parser.parse_args()
    components = {
        m_value: _load_component(getattr(args, f'm{m_value}'), m_value)
        for m_value in M_GRID
    }

    reference = components[M_GRID[0]]
    base_protocol = reference['normalized_protocol']
    base_profile = reference['normalized_profile']
    reference_validation = reference['validation']
    runtime_identity = None
    for m_value, component in components.items():
        if component['normalized_protocol'] != base_protocol:
            raise RuntimeError(f'M={m_value} used a different base protocol')
        if component['normalized_profile'] != base_profile:
            raise RuntimeError(f'M={m_value} used a different base data profile')
        if component['validation'] != reference_validation:
            raise RuntimeError(f'M={m_value} used different validation windows')
        current_runtime = copy.deepcopy(component['runtime'])
        current_runtime.pop('colab_session', None)
        current_runtime.pop('component_archive', None)
        if runtime_identity is None:
            runtime_identity = current_runtime
        elif current_runtime != runtime_identity:
            raise RuntimeError(f'M={m_value} T4/software/source provenance differs')

    protocol = copy.deepcopy(base_protocol)
    protocol.update({
        'run_kind': 'full_sweep',
        'selected_m_values': M_GRID,
        'run_status': 'complete',
        'execution_strategy': (
            'fixed-budget M blocks collected from one or more Colab T4 sessions; '
            'each M starts from the same seed family and is validated against '
            'the shared window hashes; no common-random-number coupling is claimed'),
        'evaluation_artifact_policy': (
            'raw evaluation.json omitted from transfer; the runner validates '
            'CUDA/validation/config/realization contracts before persisting the '
            'grouped summary, sample IDs, and window hashes'),
        'checkpoint_archive_policy': (
            'final P6 checkpoints were verified on the T4 runtime but omitted '
            'from transfer archives; metrics and run metadata are persisted'),
    })
    summary = {
        'protocol': protocol,
        'run_status': 'complete',
        'validation_contract': reference_validation,
        'runs': [components[m_value]['run'] for m_value in M_GRID],
    }
    runtime_by_m = {
        str(m_value): components[m_value]['runtime'] for m_value in M_GRID
    }

    output_root = ROOT / 'results/temporal_refinement_m_sweep'
    output_archive = ROOT / 'results/temporal_refinement_m_sweep_artifacts.tar.gz'
    if output_root.exists() or output_archive.exists():
        raise FileExistsError('refusing to overwrite existing merged sweep artifacts')
    output_root.mkdir(parents=True)
    (output_root / 'protocol.json').write_text(
        json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + '\n')
    (output_root / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n')
    (output_root / 'runtime_by_m.json').write_text(
        json.dumps(runtime_by_m, indent=2, sort_keys=True, allow_nan=False) + '\n')
    spec = importlib.util.spec_from_file_location(
        'temporal_refinement_m_sweep', ROOT / 'tools/temporal_refinement_m_sweep.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (output_root / 'summary.md').write_text(module._summary_markdown(summary) + '\n')
    for m_value, component in components.items():
        run_dir = output_root / f'M_{m_value}'
        run_dir.mkdir()
        for name, content in component['files'].items():
            (run_dir / name).write_bytes(content)

    output_archive.parent.mkdir(parents=True, exist_ok=True)
    temporary_archive = output_archive.with_suffix('.tar.gz.tmp')
    files = sorted(path for path in output_root.rglob('*') if path.is_file())
    with tarfile.open(temporary_archive, 'w:gz') as tar:
        for path in files:
            tar.add(path, arcname=Path('temporal_refinement_m_sweep') / path.relative_to(output_root))
    temporary_archive.replace(output_archive)
    print(json.dumps({
        'archive': str(output_archive),
        'bytes': output_archive.stat().st_size,
        'completed_m_values': M_GRID,
        'updates_per_m': [run['optimizer_steps'] for run in summary['runs']],
        'latent_transition_evaluations': [
            run['latent_transition_evaluations'] for run in summary['runs']],
        'sample_ids': reference_validation['sample_ids'],
        'runtime_by_m': runtime_by_m,
    }, indent=2))


if __name__ == '__main__':
    _main()
