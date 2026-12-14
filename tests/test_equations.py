"""
tests/test_equations.py

Lightweight unit tests for ThreeBody_Discovery symbolic equations (v1.1 & v2.0)
and dimensionless physical invariants.
"""

from __future__ import annotations

import math

import numpy as np
import pytest


# --- v1.1 Phase 5 C12 Law ---
T_MIN_FLOOR = math.log(0.1)
T_MAX_CEILING = math.log(500.0)


def compute_mstar_scaling(q1: float, q2: float, L_star: float, I_0: float) -> tuple[float, float, float]:
    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = math.sqrt(sigma_m / 3.0)
    s_M = 3.0 * M_star
    L_eff = L_star / (s_M ** 2.5)
    I_eff = I_0 / (s_M ** 4.0)
    return M_star, L_eff, I_eff


def predict_v1_c12(
    L_eff: np.ndarray, I_eff: np.ndarray, E_pair_min: np.ndarray, E_rel_max: np.ndarray, delta_d: float = 0.0
) -> np.ndarray:
    y_base = (np.power(I_eff, 0.18392107) - E_rel_max) * np.power(9342.054, L_eff)
    g12 = (-1.6886526 * E_pair_min) * (E_rel_max - np.tanh(3802.695 * E_rel_max)) + E_rel_max
    return np.clip(y_base + g12, T_MIN_FLOOR, T_MAX_CEILING) + delta_d


# --- v2.0 Symbolic Merger Boundary Laws ---
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def predict_v2_c6_prob(beta: np.ndarray, L_eff: np.ndarray) -> np.ndarray:
    return sigmoid(np.log(L_eff) + 325.6677 * beta)


def predict_v2_c8_prob(beta: np.ndarray, L_eff: np.ndarray, q2: np.ndarray) -> np.ndarray:
    return sigmoid(q2 + (beta / 0.003818925) + np.log(L_eff))


# --- TESTS ---
def test_mstar_equal_mass_identity():
    """For equal masses (q1=q2=1), s_M = 3*M_star must equal 1.0 exactly."""
    M_star, L_eff, I_eff = compute_mstar_scaling(1.0, 1.0, L_star=0.08, I_0=0.25)
    assert math.isclose(M_star, 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(L_eff, 0.08, rel_tol=1e-12)
    assert math.isclose(I_eff, 0.25, rel_tol=1e-12)


def test_v1_c12_stability_and_clipping():
    """v1.1 Phase 5 C12 must produce finite values strictly within [ln(0.1), ln(500)]."""
    rng = np.random.default_rng(42)
    n = 200
    L_eff = rng.uniform(0.005, 0.35, size=n)
    I_eff = rng.uniform(0.005, 2.0, size=n)
    E_pair = rng.uniform(-5.0, -0.2, size=n)
    E_rel = rng.uniform(-1.0, 1.0, size=n)

    preds = predict_v1_c12(L_eff, I_eff, E_pair, E_rel)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= T_MIN_FLOOR - 1e-12)
    assert np.all(preds <= T_MAX_CEILING + 1e-12)


def test_v2_c6_c8_numerical_stability_and_bounds():
    """v2.0 C=6 and C=8 probabilities must be finite and strictly in [0, 1]."""
    beta = np.array([0.0, 1 / 500, 1 / 220, 1 / 85, 1 / 15], dtype=np.float64)
    L_eff = np.array([0.015, 0.055, 0.08, 0.12, 0.20], dtype=np.float64)
    q2 = np.array([0.4, 0.55, 0.7, 0.85, 1.0], dtype=np.float64)

    p6 = predict_v2_c6_prob(beta, L_eff)
    p8 = predict_v2_c8_prob(beta, L_eff, q2)

    assert np.all(np.isfinite(p6)) and np.all(np.isfinite(p8))
    assert np.all((p6 >= 0.0) & (p6 <= 1.0))
    assert np.all((p8 >= 0.0) & (p8 <= 1.0))


def test_v2_newtonian_limit_and_monotonicity():
    """At c -> inf (beta=0), P6 = L_eff / (1 + L_eff) < 0.5 for L_eff < 1, and P increases with beta."""
    L_typical = np.array([0.02, 0.055, 0.12], dtype=np.float64)
    beta_zero = np.zeros_like(L_typical)

    p6_newt = predict_v2_c6_prob(beta_zero, L_typical)
    expected_floor = L_typical / (1.0 + L_typical)
    assert np.allclose(p6_newt, expected_floor, atol=1e-12)
    assert np.all(p6_newt < 0.5)

    # Monotonicity in beta for fixed L_eff
    betas = np.array([0.0, 0.0025, 0.007, 0.012, 0.04], dtype=np.float64)
    p6_curve = predict_v2_c6_prob(betas, np.full_like(betas, 0.055))
    assert np.all(np.diff(p6_curve) > 0.0)


def test_v2_c6_critical_speed_of_light_identity():
    """At beta = -ln(L_eff) / 325.6677, P6 must equal exactly 0.50."""
    L_eff = np.array([0.02, 0.055, 0.10, 0.20], dtype=np.float64)
    beta_crit = -np.log(L_eff) / 325.6677
    p6 = predict_v2_c6_prob(beta_crit, L_eff)
    assert np.allclose(p6, 0.5, atol=1e-12)
