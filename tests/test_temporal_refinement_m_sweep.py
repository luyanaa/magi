import json
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tools.temporal_refinement_m_sweep import (
    EXPECTED_PATH_WEIGHTS,
    _install_deepspeed_optimizer_counter,
    _train_worker,
    _validate_contract,
)


def test_deepspeed_update_counter_counts_underlying_optimizer_successes():
    class FakeAdamW:
        def __init__(self):
            self.steps = 0

        def step(self):
            self.steps += 1

    class FakeZeroOptimizer:
        def __init__(self):
            self.optimizer = FakeAdamW()
            self.overflow = False

        def step(self):
            if not self.overflow:
                self.optimizer.step()

    engine = type(
        "FakeDeepSpeedEngine", (), {"optimizer": FakeZeroOptimizer()})()
    counters = {"optimizer_steps": 0, "optimizer_classes": {}}
    _install_deepspeed_optimizer_counter(engine, counters)

    engine.optimizer.step()
    engine.optimizer.overflow = True
    engine.optimizer.step()

    assert engine.optimizer.optimizer.steps == 1
    assert counters == {
        "optimizer_steps": 1,
        "optimizer_classes": {"FakeAdamW": 1},
    }


def test_sweep_rejects_non_unit_batch_size_before_training(tmp_path):
    config_path = tmp_path / "model.json"
    config_path.write_text(json.dumps({
        "features": {
            "transition_mode": "sde",
            "stochastic_samples": 8,
        },
    }))
    profile = {
        **EXPECTED_PATH_WEIGHTS,
        "batch_size": 2,
        "seq_seconds": 15.0,
        "future_steps": 8,
        "rollout_steps": 8,
        "return_next_step_targets": True,
        "root": "unused-test-root",
    }

    with pytest.raises(ValueError, match="requires batch_size=1"):
        _validate_contract(config_path, profile)


def test_resumed_worker_persists_cumulative_phase_counters(
        tmp_path, monkeypatch):
    import train

    from brain_moe_pinn import BrainMoEPINN
    from brain_moe_pinn.training.training_loop import BrainMoETrainer

    counter_path = tmp_path / "training_counters.json"
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    first_checkpoint = checkpoint_dir / "checkpoint_Stage 1 P1_step3000.pt"
    first_checkpoint.write_bytes(b"phase one")
    first_pointer = {
        "file": first_checkpoint.name,
        "phase": "Stage 1 P1: Encoder Alignment",
        "step": 3000,
    }
    counter_path.write_text(json.dumps({
        "seed": 42,
        "optimizer_steps": 3000,
        "optimizer_classes": {"AdamW": 3000},
        "latent_transition_calls": 7,
        "latent_transition_evaluations": 14,
        "cuda_peak_memory_allocated_bytes": 0,
        "cuda_peak_memory_reserved_bytes": 0,
        "resume_checkpoint": first_pointer,
        "resume_history": [],
        "completed": False,
    }))
    config_path = tmp_path / "config.json"
    profile_path = tmp_path / "profile.json"
    config_path.write_text("{}")
    profile_path.write_text("{}")

    real_advance = BrainMoEPINN._advance_latent
    real_save = BrainMoETrainer.save_checkpoint
    real_step = torch.optim.AdamW.step
    real_argv = sys.argv

    def no_op_adamw_step(_optimizer, *args, **kwargs):
        return None

    def no_op_advance(_model, latent, *args, **kwargs):
        return latent

    def save_checkpoint(trainer, step, phase, filename=None):
        name = filename or f"checkpoint_{phase}_step{step}.pt"
        path = trainer.checkpoint_dir / name
        path.write_bytes(b"phase checkpoint")
        return path

    def interrupted_training():
        optimizer = type("AdamW", (), {})()
        for _ in range(3000):
            torch.optim.AdamW.step(optimizer)
        BrainMoEPINN._advance_latent(
            SimpleNamespace(training=True), torch.zeros(2, 1))
        trainer = SimpleNamespace(
            checkpoint_dir=checkpoint_dir, is_main_process=True)
        BrainMoETrainer.save_checkpoint(
            trainer, 3000, "Stage 1 P2: Decoder Warmup")
        BrainMoETrainer.save_checkpoint(trainer, 3000, "preemption")
        raise RuntimeError("simulated session interruption")

    monkeypatch.setattr(train, "main", interrupted_training)
    monkeypatch.setattr(torch.optim.AdamW, "step", no_op_adamw_step)
    BrainMoEPINN._advance_latent = no_op_advance
    BrainMoETrainer.save_checkpoint = save_checkpoint
    args = SimpleNamespace(
        seed=42,
        resume_checkpoint=first_checkpoint,
        counter_output=counter_path,
        phase_steps=3000,
        config=config_path,
        data_profile=profile_path,
        log_dir=tmp_path / "logs",
        checkpoint_dir=checkpoint_dir,
    )
    try:
        with pytest.raises(RuntimeError, match="simulated session interruption"):
            _train_worker(args)
    finally:
        BrainMoEPINN._advance_latent = real_advance
        BrainMoETrainer.save_checkpoint = real_save
        torch.optim.AdamW.step = real_step
        sys.argv = real_argv

    counters = json.loads(counter_path.read_text())
    assert counters["optimizer_steps"] == 6000
    assert counters["optimizer_classes"]["AdamW"] == 6000
    assert counters["latent_transition_calls"] == 8
    assert counters["latent_transition_evaluations"] == 16
    assert counters["resume_history"] == [first_pointer]
    assert counters["resume_checkpoint"] == {
        "file": "checkpoint_Stage 1 P2: Decoder Warmup_step3000.pt",
        "phase": "Stage 1 P2: Decoder Warmup",
        "step": 3000,
    }
    assert counters["completed"] is False
