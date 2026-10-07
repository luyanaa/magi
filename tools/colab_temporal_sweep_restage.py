from pathlib import Path
import importlib.util
import json
import sys
import tarfile

project_archive = Path('/content/temporal_refinement_project.tar.gz')
resource_archive = Path('/content/temporal_sweep_resources.tar.gz')
project_root = Path('/content/brain_moe_pinn')
if project_root.exists():
    raise FileExistsError(f'refusing to overwrite existing project tree: {project_root}')
if not project_archive.is_file() or not resource_archive.is_file():
    raise FileNotFoundError('uploaded project or resource archive is missing')
project_root.mkdir(parents=True)
with tarfile.open(project_archive, 'r:gz') as archive:
    archive.extractall(project_root)
with tarfile.open(resource_archive, 'r:gz') as archive:
    archive.extractall('/content')

sys.path.insert(0, '/content/TDE-RICA')
import numpy as np
import scipy
import torch
from tderica import kernel_transition_comparison

required_paths = [
    project_root / 'tools/temporal_refinement_m_sweep.py',
    project_root / 'configs/species/c_elegans_unified_sde.json',
    project_root / 'configs/data/c_elegans_toyoshima_component_sde_path_calibrated.json',
    Path('/content/data_ladder/c_elegans_unified/manifest.csv'),
    Path('/content/data_ladder/c_elegans_salt'),
    Path('/content/TDE-RICA/tderica'),
]
missing = [str(path) for path in required_paths if not path.exists()]
if missing:
    raise FileNotFoundError(f'staged inputs are incomplete: {missing}')
print(json.dumps({
    'project_root': str(project_root),
    'cuda_available': torch.cuda.is_available(),
    'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'torch': torch.__version__,
    'numpy': np.__version__,
    'scipy': scipy.__version__,
    'tderica_module': kernel_transition_comparison.__module__,
    'required_paths_present': True,
}, indent=2))
