from pathlib import Path
import json
import sys
import tempfile

import torch

ROOT = Path('/content/brain_moe_pinn')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from brain_moe_pinn import BrainMoEPINNConfig
from brain_moe_pinn.config import ExperimentConfig
import train

if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
    raise RuntimeError('preflight requires the assigned Colab T4')

device = torch.device('cuda')
config = ExperimentConfig.from_file(
    ROOT / 'configs/species/c_elegans_unified_sde.json')
profile_source = (
    ROOT / 'configs/data/c_elegans_toyoshima_component_sde_path_calibrated.json')
profile = json.loads(profile_source.read_text())
profile['root'] = str((profile_source.parent / profile['root']).resolve())
profile['channel_order_file'] = str(
    (profile_source.parent / profile['channel_order_file']).resolve())
profile['batch_size'] = 4
profile['num_workers'] = 0
profile['pin_memory'] = False
profile['persistent_workers'] = False
profile['prefetch_factor'] = 2
profile['latent_substeps_per_window'] = 6
profile['loader_seed'] = 42
with tempfile.TemporaryDirectory(prefix='path-decoder-smoke-') as temp_dir:
    profile_path = Path(temp_dir) / 'b4_profile.json'
    profile_path.write_text(json.dumps(profile))
    train_loader, _ = train.build_data_loaders(
        profile_path,
        default_batch_size=4,
        default_seq_seconds=15.0,
        profile_rate_hz=4.5,
        rate_hz_source='manifest',
        species='c_elegans',
    )
    batch = next(iter(train_loader))

signal = batch['calcium'].to(device)
mask = batch.get('calcium_mask')
if mask is not None:
    mask = mask.to(device=device, dtype=torch.bool)
if signal.shape[0] != 4:
    raise RuntimeError(f'physical B_eff=4 loader yielded {signal.shape[0]} samples')
dt = batch.get('dt')
if dt is not None:
    dt = torch.as_tensor(dt, device=device, dtype=signal.dtype)

config.features.observation_decoder_mode = 'causal_path'
path_model = BrainMoEPINNConfig.from_experiment(config).to_model().to(device)
path_model.train()
optimizer = torch.optim.AdamW(path_model.parameters(), lr=1e-5)
path_output = path_model.forward_modalities(
    {'calcium': signal},
    masks={'calcium': mask} if mask is not None else None,
    reconstruct=True,
    forecast_steps=2,
    latent_substeps_per_window=6,
    dt=dt,
)
prediction = path_output['calcium_recon']
if prediction.shape != signal.shape:
    raise RuntimeError(
        f'path decoder changed the observation grid: {prediction.shape} vs {signal.shape}')
error = (prediction - signal).square()
if mask is not None:
    error = error * mask
    denominator = mask.sum().clamp_min(1)
else:
    denominator = error.numel()
loss = error.sum() / denominator
optimizer.zero_grad(set_to_none=True)
loss.backward()
if path_model.signal_path_temporal_conv.conv.weight.grad is None:
    raise RuntimeError('causal path filter did not receive a gradient')
optimizer.step()

config.features.observation_decoder_mode = 'endpoint'
endpoint_model = BrainMoEPINNConfig.from_experiment(config).to_model().to(device).eval()
with torch.no_grad():
    endpoint_output = endpoint_model.forward_modalities(
        {'calcium': signal},
        masks={'calcium': mask} if mask is not None else None,
        reconstruct=True,
        forecast_steps=2,
        latent_substeps_per_window=6,
        dt=dt,
    )
if endpoint_output['calcium_recon'].shape != signal.shape:
    raise RuntimeError('endpoint decoder did not preserve the observed window grid')
if path_output['calcium_recon_sequence'].shape != (
        4, 2, signal.shape[1], signal.shape[2]):
    raise RuntimeError('causal path multi-window reconstruction shape is incorrect')

print(json.dumps({
    'gpu': torch.cuda.get_device_name(0),
    'physical_batch_size': int(signal.shape[0]),
    'input_shape': list(signal.shape),
    'mask_present': mask is not None,
    'M': 6,
    'forecast_windows': 2,
    'path_reconstruction_shape': list(path_output['calcium_recon'].shape),
    'path_sequence_shape': list(path_output['calcium_recon_sequence'].shape),
    'endpoint_reconstruction_shape': list(endpoint_output['calcium_recon'].shape),
    'one_adamw_update': True,
    'masked_mse': float(loss.detach()),
    'path_filter_gradient_norm': float(
        path_model.signal_path_temporal_conv.conv.weight.grad.norm()),
}, indent=2))
