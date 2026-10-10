"""Focused regression test for the synthetic stochastic KDA scale audit."""

from tools.audit_stochastic_kda_scale import run_audit


def test_synthetic_scale_audit_positive_and_negative_controls():
    report = run_audit(seed=1729, sample_count=1024)

    assert report["passed"]
    positive = report["positive_control"]
    tolerances = report["tolerances"]
    assert positive["passed"]
    assert positive["composed_vs_direct_mean_max_abs_error"] <= (
        tolerances["analytic_atol"] + tolerances["analytic_rtol"]
    )
    assert positive["composed_vs_direct_covariance_relative_error"] <= (
        tolerances["analytic_atol"] + tolerances["analytic_rtol"]
    )
    assert positive["monte_carlo_direct_vs_fine_mean_max_abs_error"] <= (
        tolerances["monte_carlo_mean_max_abs"]
    )
    assert positive["monte_carlo_direct_vs_fine_covariance_relative_error"] <= (
        tolerances["monte_carlo_covariance_relative"]
    )

    nonlinear = report["nonlinear_local_frozen_control"]
    nonlinear_tolerance = tolerances["nonlinear_refinement_absolute_error"]
    assert nonlinear_tolerance == 1e-2
    errors = nonlinear["absolute_mean_errors"]
    assert nonlinear["passed"]
    assert errors["32"] < errors["1"]
    assert errors["32"] <= nonlinear_tolerance
    assert errors["1"] > errors["2"] > errors["4"] > errors["8"]

    controls = report["negative_controls"]
    assert controls["non_gaussian_rademacher"]["detected"]
    assert controls["reused_noise"]["detected"]
