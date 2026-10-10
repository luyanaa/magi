"""Small exact-kernel and left-endpoint contracts for spectral stochastic KDA."""
import importlib.util
from pathlib import Path

import pytest
import torch

MODULE = Path(__file__).resolve().parents[1] / "core" / "stochastic_kda.py"
spec = importlib.util.spec_from_file_location("spectral_stochastic_kda", MODULE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SpectralStochasticKDA = mod.SpectralStochasticKDA


def test_scalar_ou_exact_kernel_and_write():
    gamma, sigma, h = 0.7, 1.2, 0.4
    layer = SpectralStochasticKDA([gamma]).double()
    z = torch.tensor([[0.8], [-1.5]], dtype=torch.float64)
    eps = torch.tensor([[1.0], [-0.5]], dtype=torch.float64)
    out = layer(z, h, diag_std=torch.full_like(z, sigma), sample=True, noise=eps)
    a = torch.exp(torch.tensor(-gamma * h, dtype=z.dtype))
    q = sigma**2 * (1 - a**2) / (2 * gamma)
    assert torch.allclose(out["transition_mean"], a * z, atol=1e-14)
    assert torch.allclose(out["transition_covariance"], torch.ones(2,1,1,dtype=z.dtype)*q, atol=1e-14)
    assert torch.allclose(out["z_next"], a*z + q.sqrt()*eps, atol=1e-14)
    assert torch.allclose(out["kda_residual"], out["kda_value"] - out["decayed_state"])


def test_correlated_multichannel_ou_covariance_semigroup():
    gamma = [0.2, 1.1, 2.0]
    layer = SpectralStochasticKDA(gamma).double()
    z = torch.randn(3, 3, dtype=torch.float64)
    L = torch.tensor([[0.4,0.2],[0.1,0.5],[0.3,-0.4]],dtype=z.dtype).expand(3,-1,-1)
    d = torch.full_like(z,0.3)
    h1,h2=0.17,0.31
    q1 = layer(z,h1,factor=L,diag_std=d)["transition_covariance"]
    q2 = layer(z,h2,factor=L,diag_std=d)["transition_covariance"]
    q12= layer(z,h1+h2,factor=L,diag_std=d)["transition_covariance"]
    decay = torch.exp(-torch.as_tensor(gamma,dtype=z.dtype)*h2)
    rhs = q2 + decay[None,:,None]*q1*decay[None,None,:]
    assert torch.allclose(q12,rhs,atol=2e-15)


def test_nonlin_mean_local_rule_and_finite_gradient():
    layer = SpectralStochasticKDA([0.7,0.9]).double()
    z=torch.tensor([[0.8,-0.3]],dtype=torch.float64,requires_grad=True)
    drift=-z*torch.tensor([0.7,0.9],dtype=z.dtype)+0.4*torch.sin(z)
    factor=torch.ones(1,2,1,dtype=z.dtype,requires_grad=True)*0.12
    out=layer(z,0.05,drift=drift,factor=factor,diag_std=torch.ones_like(z)*0.2)
    out["transition_mean"].sum().backward()
    assert torch.isfinite(z.grad).all()
    assert torch.all(torch.isfinite(out["transition_covariance"]))


def test_invalid_time_and_dim_fail():
    layer=SpectralStochasticKDA([0.7]).double()
    with pytest.raises(ValueError): layer(torch.ones(1,1,dtype=torch.float64),0)
    with pytest.raises(ValueError): layer(torch.ones(1,2,dtype=torch.float64),0.1)
    with pytest.raises(ValueError): SpectralStochasticKDA([0.7]*65)


def test_vector_dt_support():
    layer=SpectralStochasticKDA([0.5]).double()
    z=torch.ones(2,1,dtype=torch.float64)
    o=layer(z,torch.tensor([0.1,0.2],dtype=z.dtype),diag_std=0.2*torch.ones_like(z))
    expected = torch.exp(torch.tensor([-0.05,-0.1],dtype=z.dtype))[:,None]
    assert torch.allclose(o["transition_mean"],expected)


def test_noise_weak_limit_with_small_steps():
    layer=SpectralStochasticKDA([0.7]).double()
    z=torch.ones(1,1,dtype=torch.float64)
    d=torch.tensor([[0.4]],dtype=z.dtype)
    q1=layer(z,0.1,diag_std=d)["transition_covariance"].item()
    q2=layer(z,0.025,diag_std=d)["transition_covariance"].item()
    assert abs(q1/0.1-0.16)<0.012
    assert abs(q2/0.025-0.16)<0.003


def test_constant_forcing_has_exact_ou_transition_mean():
    gamma, forcing, h = 0.7, 0.35, 0.4
    layer = SpectralStochasticKDA([gamma]).double()
    state = torch.tensor([[0.8], [-1.5]], dtype=torch.float64)
    drift = -gamma * state + forcing

    out = layer(state, h, drift=drift)
    alpha = torch.exp(state.new_tensor(-gamma * h))
    phi = -torch.expm1(state.new_tensor(-gamma * h)) / gamma
    expected = alpha * state + phi * forcing

    assert torch.allclose(out["transition_mean"], expected, atol=1e-14)


def test_small_nonzero_decay_uses_stable_integral():
    gamma, h = 5e-13, 2e12
    layer = SpectralStochasticKDA([gamma]).double()
    state = torch.zeros(1, 1, dtype=torch.float64)

    out = layer(state, h, diag_std=torch.ones_like(state))
    expected = -torch.expm1(state.new_tensor(-2 * gamma * h)) / (2 * gamma)

    assert torch.allclose(
        out["transition_covariance"][0, 0, 0], expected, rtol=1e-12)


def test_sampling_supports_rank_deficient_and_zero_covariance_rows():
    layer = SpectralStochasticKDA([0.7, 0.7]).double()
    state = torch.zeros(2, 2, dtype=torch.float64)
    factor = torch.tensor(
        [[[0.3], [0.4]], [[0.0], [0.0]]], dtype=state.dtype)
    diagonal = torch.zeros_like(state)
    noise = torch.tensor([[1.0, -0.5], [0.4, 0.3]], dtype=state.dtype)

    out = layer(
        state, 0.4, factor=factor, diag_std=diagonal,
        sample=True, noise=noise)
    increment = out["z_next"] - out["transition_mean"]

    assert torch.isfinite(out["z_next"]).all()
    assert torch.allclose(increment[0, 0] * 0.4, increment[0, 1] * 0.3)
    assert torch.equal(increment[1], torch.zeros_like(increment[1]))
    assert torch.equal(
        out["transition_covariance"][1],
        torch.zeros_like(out["transition_covariance"][1]))


def test_sampled_transition_backpropagates_through_diffusion():
    layer = SpectralStochasticKDA([0.4, 1.2]).double()
    state = torch.tensor([[0.8, -0.3]], dtype=torch.float64, requires_grad=True)
    factor = torch.tensor(
        [[[0.2], [-0.1]]], dtype=state.dtype, requires_grad=True)
    diagonal = torch.tensor([[0.3, 0.4]], dtype=state.dtype, requires_grad=True)
    noise = torch.tensor([[0.7, -0.2]], dtype=state.dtype)

    out = layer(
        state, 0.05, factor=factor, diag_std=diagonal,
        sample=True, noise=noise)
    out["z_next"].square().sum().backward()

    for value in (state.grad, factor.grad, diagonal.grad):
        assert value is not None
        assert torch.isfinite(value).all()


def test_small_rate_time_product_has_diffusive_limit():
    gamma, h = 1e-8, 1e-3
    layer = SpectralStochasticKDA([gamma]).double()
    state = torch.zeros(1, 1, dtype=torch.float64)

    out = layer(state, h, diag_std=torch.ones_like(state))
    expected = -torch.expm1(state.new_tensor(-2 * gamma * h)) / (2 * gamma)

    assert torch.allclose(
        out["transition_covariance"][0, 0, 0], expected, rtol=1e-12)
