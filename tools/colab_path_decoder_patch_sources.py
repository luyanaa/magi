from pathlib import Path
import hashlib
import json
import tarfile

project_root = Path('/content/brain_moe_pinn')
archive_path = Path('/content/path_decoder_updated_sources.tar.gz')
expected = {
    '__init__.py',
    'config.py',
    'core/observation_adapters.py',
    'data/species_dataset.py',
    'diagnostics/free_run_metrics.py',
    'tests/test_colab_path_decoder_watch.py',
    'tests/test_path_decoder_m6_experiment.py',
    'tests/test_signal_reconstruction.py',
    'tests/test_temporal_refinement_m_sweep.py',
    'tests/test_training_phases.py',
    'tests/test_unified_model.py',
    'tools/colab_path_decoder_launch.py',
    'tools/colab_path_decoder_patch_sources.py',
    'tools/colab_path_decoder_preflight.py',
    'tools/colab_path_decoder_resume_snapshot.py',
    'tools/colab_path_decoder_snapshot.py',
    'tools/colab_path_decoder_keepalive.py',
    'tools/colab_path_decoder_state.py',
    'tools/colab_path_decoder_tests.py',
    'tools/colab_path_decoder_watch.py',
    'tools/colab_path_decoder_stop.py',
    'tools/path_decoder_m6_experiment.py',
    'tools/remote_free_run_eval.py',
    'tools/temporal_refinement_m_sweep.py',
    'train.py',
    'training/training_loop.py',
}
if not project_root.is_dir() or not archive_path.is_file():
    raise FileNotFoundError('project root or updated source archive is missing')
with tarfile.open(archive_path, 'r:gz') as archive:
    all_members = [member for member in archive.getmembers() if member.isfile()]
    names = {member.name for member in all_members
             if not Path(member.name).name.startswith('._')}
    if names != expected:
        raise RuntimeError(f'updated source bundle members differ: {sorted(names)}')
    members = [member for member in all_members if member.name in expected]
    for member in members:
        target = (project_root / member.name).resolve()
        if not target.is_relative_to(project_root.resolve()):
            raise RuntimeError(f'unsafe source bundle path: {member.name}')
    archive.extractall(project_root, members=members)

hashes = {
    name: hashlib.sha256((project_root / name).read_bytes()).hexdigest()
    for name in sorted(expected)
}
print(json.dumps({'updated_files': sorted(expected), 'sha256': hashes}, indent=2))
