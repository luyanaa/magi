from pathlib import Path
import hashlib
import json
import tarfile

project_root = Path('/content/brain_moe_pinn')
archive_path = Path('/content/temporal_sweep_updated_sources.tar.gz')
expected = {
    'data/species_dataset.py',
    'diagnostics/free_run_metrics.py',
    'tools/remote_free_run_eval.py',
    'tools/temporal_refinement_m_sweep.py',
    'tests/test_manifest_dataset.py',
    'tests/test_free_run_metrics.py',
    'tests/test_remote_free_run_eval.py',
    'tests/test_temporal_refinement_m_sweep.py',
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
