import subprocess
import sys

cwd = '/content/brain_moe_pinn'
tests = [
    'tests/test_colab_path_decoder_watch.py',
    'tests/test_signal_reconstruction.py',
    'tests/test_unified_model.py::test_observation_decoder_mode_config_reaches_the_model',
    'tests/test_path_decoder_m6_experiment.py',
    'tests/test_temporal_refinement_m_sweep.py::test_resumed_worker_persists_cumulative_phase_counters',
    'tests/test_training_phases.py::test_checkpoint_restores_optimizer_global_and_loader_rng_states',
    'tests/test_training_phases.py::test_checkpoint_restores_native_deepspeed_optimizer_state',
]
result = subprocess.run(
    [sys.executable, '-m', 'pytest', '-q', *tests],
    cwd=cwd,
    text=True,
    capture_output=True,
)
print(result.stdout, end='')
print(result.stderr, end='', file=sys.stderr)
if result.returncode:
    raise RuntimeError(f'decoder regression tests failed with {result.returncode}')
