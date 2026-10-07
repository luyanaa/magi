"""Regression checks: data loaders (paired+MEG, species dict) and rollout
temporal-T velocity supervision.
"""

import pytest
from pathlib import Path

torch = pytest.importorskip("torch")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from brain_moe_pinn import BrainMoEPINN
from brain_moe_pinn.data import EEGDenoiseNetDataset, PairedBrainDataset
from brain_moe_pinn.data.species_dataset import (
    SpeciesSignalDataset, build_species_dataloaders,
)
from brain_moe_pinn.training.losses import (
    ReconstructionLoss, RolloutAutocorrelationLoss, TotalLoss,
    VelocitySmoothnessLoss,
)
from brain_moe_pinn.training.training_loop import partition_generic_batch
from brain_moe_pinn.training.training_phases import LossWeights


def _write_npy(directory: Path, stem: str, array) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"{stem}.npy", array)


def test_species_dataset_windows_and_batches(tmp_path):
    arrays_by_modality = {
        "calcium": [np.random.randn(4, 40), np.random.randn(4, 16),
                    np.random.randn(4, 32), np.random.randn(4, 24)],
        "voltage": [np.random.randn(8, 40), np.random.randn(8, 16),
                    np.random.randn(8, 32), np.random.randn(8, 24)],
    }
    for modality, arrays in arrays_by_modality.items():
        for i, arr in enumerate(arrays):
            _write_npy(tmp_path / modality, f"sample{i}", arr)

    ds = SpeciesSignalDataset(tmp_path, ["calcium", "voltage"], seq_len=32)
    assert len(ds) == 4
    item = ds[1]  # short file is padded
    assert item["calcium"].shape == (4, 32)
    assert item["voltage"].shape == (8, 32)
    assert torch.isfinite(item["calcium"]).all()

    train_loader, val_loader = build_species_dataloaders(
        tmp_path, ["calcium", "voltage"], batch_size=2, seq_len=32)
    batch = next(iter(train_loader))
    assert batch["calcium"].shape == (2, 4, 32)
    assert batch["voltage"].shape == (2, 8, 32)
    assert len(val_loader.dataset) >= 0


def test_generic_partition_preserves_pair_contract():
    future = torch.randn(2, 2, 4, 8)
    _, targets, _ = partition_generic_batch(
        {
            "calcium": torch.randn(2, 4, 8),
            "calcium_future": future,
            "cross_modal_labels": torch.tensor([1.0, 0.0]),
        },
        signal_modalities=("calcium",),
        recon_modalities=("calcium",),
        device=torch.device("cpu"),
        rollout_steps=2,
        require_future_targets=True,
        require_multi_horizon=True,
    )
    assert torch.equal(targets["cross_modal_labels"],
                       torch.tensor([1.0, 0.0]))


def test_eegdenoisenet_dataset_builds_clean_and_noisy_views(tmp_path):
    root = tmp_path / "eegdenoisenet"
    _write_npy(root / "data", "EEG_all_epochs", np.arange(48).reshape(6, 8))
    _write_npy(root / "data", "EOG_all_epochs",
               np.ones((6, 8), dtype=np.float32))

    dataset = EEGDenoiseNetDataset(
        root,
        train_fraction=0.5,
        val_fraction=0.25,
        seed=7,
    )
    sample = dataset[0]
    assert sample["eeg"].shape == (1, 8)
    assert sample["eeg_view2"].shape == (1, 8)
    assert sample["channel_types"].tolist() == [0]
    assert not torch.equal(sample["eeg"], sample["eeg_view2"])
    batch = EEGDenoiseNetDataset.collate_fn([sample, dataset[1]])
    assert batch["eeg"].shape == (2, 1, 8)
    assert len(batch["channel_names"]) == 2


def test_build_data_loaders_eegdenoisenet_profile(tmp_path):
    train_mod = _load_train_module()
    root = tmp_path / "eegdenoisenet"
    _write_npy(root / "data", "EEG_all_epochs", np.random.randn(10, 8))
    _write_npy(root / "data", "EOG_all_epochs", np.random.randn(10, 8))
    profile = tmp_path / "eegdenoisenet.json"
    profile.write_text(
        '{"kind": "eegdenoisenet", "root": "eegdenoisenet", '
        '"batch_size": 2, "num_workers": 0, "train_fraction": 0.6, '
        '"val_fraction": 0.2}'
    )
    train_loader, val_loader = train_mod.build_data_loaders(profile)
    batch = next(iter(train_loader))
    assert batch["eeg"].shape == (2, 1, 8)
    assert batch["eeg_view2"].shape == (2, 1, 8)
    assert len(val_loader.dataset) == 2


def test_paired_dataset_with_optional_meg(tmp_path):
    root = tmp_path / "paired"
    _write_npy(root / "eeg", "sub1", np.random.randn(4, 64))
    _write_npy(root / "fmri", "sub1", np.random.randn(400, 20))
    _write_npy(root / "meg", "sub1", np.random.randn(306, 64))
    _write_npy(root / "eeg", "sub2", np.random.randn(4, 64))
    _write_npy(root / "fmri", "sub2", np.random.randn(400, 20))

    ds = PairedBrainDataset(data_dir=root)
    assert len(ds) == 2
    first = ds[0]
    second = ds[1]
    assert first["eeg"].shape == (4, 64)
    assert first["meg"].shape == (306, 64)
    assert "meg" not in second
    assert first["is_paired"] and second["is_paired"]
    assert first["cross_modal_labels"].item() == 1.0

def _make_model():
    torch.manual_seed(0)
    return BrainMoEPINN(
        eeg_channels=2,
        fmri_regions=3,
        latent_dim=8,
        use_neurostorm=False,
        use_kda_decoder=False,
        use_active_inference=False,
        use_species_conditioning=True,
        species="c_elegans",
        species_vocab=["c_elegans", "human"],
        perturbation_dim=2,
        moe_num_shared=1,
        moe_num_routed=1,
        moe_top_k=1,
        generic_observation_only=True,
    ).eval()


def test_model_emits_rollout_velocity_sequence():
    model = _make_model()
    signals = {"calcium": torch.randn(2, 12, 64)}
    out = model.forward_modalities(signals, forecast_steps=3)
    assert "delta_z_sequence" in out
    assert out["delta_z_sequence"].shape == (2, 3, 8)
    # Single-step calls do not emit a (useless) length-1 sequence.
    out1 = model.forward_modalities(signals, forecast_steps=1)
    assert "delta_z_sequence" not in out1


def test_velocity_smoothness_is_temporal_tv():
    loss = VelocitySmoothnessLoss(alpha=0.5)

    # Constant velocity rollout -> zero temporal TV.
    flat = torch.zeros(2, 4, 8)
    assert loss(flat).item() == 0.0

    # Varying rollout -> mean L1 of successive velocity differences.
    seq = torch.randn(2, 4, 8)
    manual = torch.norm(seq[:, 1:] - seq[:, :-1], p=1, dim=-1).mean()
    assert torch.allclose(loss(seq), 0.5 * manual, atol=1e-6)

    # Single-step velocities have no temporal axis -> zero (legacy batch-TV
    # semantics removed).
    assert loss(torch.randn(2, 8)).item() == 0.0


def _load_train_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "train_entry", ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_data_loaders_paired_profile(tmp_path):
    train_mod = _load_train_module()
    root = tmp_path / "paired_root"
    for stem in ("s1", "s2", "s3", "s4"):
        _write_npy(root / "eeg", stem, np.random.randn(4, 64))
        _write_npy(root / "fmri", stem, np.random.randn(400, 20))
        _write_npy(root / "meg", stem, np.random.randn(306, 64))
    profile = tmp_path / "paired.json"
    profile.write_text('{"kind": "paired", "root": "paired_root", '
                       '"batch_size": 2, "num_workers": 0}')
    train_loader, val_loader = train_mod.build_data_loaders(profile)
    batch = next(iter(train_loader))
    assert set(batch) >= {"eeg", "fmri", "meg", "is_paired"}
    assert batch["meg"].shape == (2, 306, 64)
    assert len(val_loader) >= 1


def test_build_data_loaders_species_profile(tmp_path):
    train_mod = _load_train_module()
    root = tmp_path / "species_root"
    for modality in ("calcium", "voltage"):
        for i in range(4):
            _write_npy(root / modality, f"w{i}",
                       np.random.randn(146, 300))
    profile = tmp_path / "species.json"
    profile.write_text('{"kind": "species", "root": "species_root", '
                       '"modalities": ["calcium", "voltage"], '
                       '"batch_size": 2, "seq_len": 256, "num_workers": 0}')
    train_loader, val_loader = train_mod.build_data_loaders(profile)
    batch = next(iter(train_loader))
    assert batch["calcium"].shape == (2, 146, 256)
    assert batch["voltage"].shape == (2, 146, 256)


def test_total_loss_fires_temporal_tv_on_rollouts():
    model = _make_model().train()
    signals = {"calcium": torch.randn(2, 12, 64)}
    out = model.forward_modalities(signals, forecast_steps=4)
    weights = LossWeights(velocity_smooth=0.5, sigreg=0.0)
    for field in ("recon_eeg", "recon_fmri", "cross_modal", "dissip",
                  "generic_constraint", "moe_load_balance",
                  "grassmannian_reg", "spectrum", "bandpower", "cross"):
        setattr(weights, field, 0.0)
    tl = TotalLoss(weights)
    total, metrics = tl(out, {})
    seq = out["delta_z_sequence"]
    manual = torch.norm(seq[:, 1:] - seq[:, :-1], p=1, dim=-1).mean()
    # Metrics expose the raw component term; phase weights are applied only
    # to the aggregate so a configured weight is not double-counted.
    assert "velocity_smooth" in metrics
    assert torch.allclose(
        torch.tensor(metrics["velocity_smooth"]), manual, atol=1e-6)
    assert torch.isfinite(total)


def test_species_multi_horizon_targets(tmp_path):
    array = np.arange(32, dtype=np.float32).reshape(1, 32)
    _write_npy(tmp_path / "calcium", "sample", array)
    ds = SpeciesSignalDataset(
        tmp_path, ["calcium"], seq_len=8, random_windows=False,
        return_next_step_targets=True, future_steps=3)
    item = ds[0]
    assert item["calcium"].shape == (1, 8)
    assert item["calcium_future"].shape == (3, 1, 8)
    assert torch.equal(
        item["calcium_future"].reshape(3, 8),
        torch.from_numpy(array[:, 8:].reshape(3, 8)))
    assert torch.equal(item["calcium_next_2"], item["calcium_future"][1])


def test_generic_rollout_emits_per_horizon_reconstructions():
    model = _make_model()
    signals = {"calcium": torch.randn(2, 12, 64)}
    outputs = model.forward_modalities(
        signals, forecast_steps=3, reconstruct=True)
    assert outputs["calcium_recon_sequence"].shape == (2, 3, 12, 64)
    assert torch.allclose(
        outputs["calcium_recon_sequence"][:, -1],
        outputs["calcium_recon"])


def test_total_loss_uses_composite_forecast_term():
    from brain_moe_pinn.training.losses import CompositeForecastLoss

    prediction = torch.randn(2, 3, 2, 8)
    target = torch.randn(2, 3, 2, 8)
    criterion = CompositeForecastLoss(horizon_weights=[1.0, 2.0, 3.0])
    value = criterion(prediction, target)
    assert torch.isfinite(value)
    weights = LossWeights(
        recon_extra={"calcium": 1.0}, forecast=1.0,
        forecast_horizon_weights=(1.0, 2.0, 3.0), sigreg=0.0)
    total_loss = TotalLoss(weights)
    total, metrics = total_loss(
        {
            "calcium_recon": prediction[:, -1],
            "calcium_recon_sequence": prediction,
        },
        {"calcium": target},
    )
    assert torch.isfinite(total)
    assert "forecast_calcium" in metrics


def test_rollout_autocorrelation_loss_matches_concatenated_horizons():
    torch.manual_seed(0)
    target = torch.randn(2, 3, 2, 16)
    criterion = RolloutAutocorrelationLoss(max_lag=6)

    assert torch.allclose(criterion(target, target), torch.zeros(()), atol=1e-7)
    shifted = torch.roll(target, shifts=3, dims=-1)
    assert criterion(shifted, target).item() > 1e-8

    total_loss = TotalLoss(LossWeights(
        recon_extra={"calcium": 1.0},
        forecast=1.0,
        forecast_autocorr=0.5,
        forecast_horizon_weights=(1.0, 1.0, 1.0),
        sigreg=0.0,
    ))
    total_loss.use_loss_normalization = False
    total, metrics = total_loss(
        {
            "calcium_recon": shifted[:, -1],
            "calcium_recon_sequence": shifted,
        },
        {"calcium": target},
    )
    assert torch.isfinite(total)
    assert "forecast_autocorr_calcium" in metrics

def test_composite_forecast_can_enforce_log_variance():
    from brain_moe_pinn.training.losses import CompositeForecastLoss

    target = torch.randn(2, 2, 3, 32)
    prediction = 0.25 * target
    criterion = CompositeForecastLoss(
        huber_weight=0.0, corr_diff_weight=0.0, variance_weight=1.0)
    value = criterion(prediction, target)
    expected = torch.stack([
        ReconstructionLoss()(prediction[:, h], target[:, h],
                             loss_type="log_variance")
        for h in range(target.shape[1])
    ]).mean()
    assert torch.allclose(value, expected)
    assert torch.isfinite(value)




def test_forecast_keeps_mixed_scale_supervision():
    from brain_moe_pinn.training.losses import (
        CompositeForecastLoss, ReconstructionLoss,
    )

    prediction = torch.randn(2, 3, 2, 8)
    target = torch.randn(2, 3, 2, 8)
    mix = {
        "correlation": 0.55,
        "corr_diff": 0.20,
        "wasserstein1": 0.25,
    }
    total_loss = TotalLoss(LossWeights(
        recon_extra={"calcium": 1.0},
        recon_loss_mix={"calcium": mix},
        forecast=1.0,
        forecast_horizon_weights=(1.0, 2.0, 3.0),
        sigreg=0.0,
    ))
    total_loss.use_loss_normalization = False

    total, metrics = total_loss(
        {
            "calcium_recon": prediction[:, -1],
            "calcium_recon_sequence": prediction,
        },
        {"calcium": target},
    )
    expected = (
        CompositeForecastLoss(horizon_weights=(1.0, 2.0, 3.0))(
            prediction, target)
        + ReconstructionLoss().mixed_loss(
            prediction[:, -1], target[:, -1], mix)
    )

    assert "forecast_calcium" in metrics
    assert "recon_calcium" in metrics
    assert torch.allclose(total, expected)


def test_cross_modal_alignment_requires_explicit_labels():
    from brain_moe_pinn.training.losses import CrossModalAlignmentLoss

    loss = CrossModalAlignmentLoss()
    eeg = torch.randn(2, 8)
    fmri = torch.randn(2, 8)
    with pytest.raises(ValueError, match="cross_modal_labels"):
        loss(eeg, fmri)
    value, metrics = loss(eeg, fmri, torch.tensor([1.0, 0.0]))
    assert torch.isfinite(value)
    assert metrics["cross_modal_aligned_fraction"] == 0.5
