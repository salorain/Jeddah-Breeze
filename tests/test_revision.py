"""Tests of the methods added in the revision (trend tests, stability functions)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_sen_slope_recovers_a_linear_trend():
    from analyse_revision_climatology import sen_slope_ci
    x = np.arange(40, dtype=float)
    y = 0.05 * x + np.random.default_rng(0).normal(0, 0.05, x.size)
    slope, lo, hi = sen_slope_ci(y, x)
    assert slope == pytest.approx(0.05, abs=0.005)
    assert lo < slope < hi


def test_pettitt_finds_a_step():
    from analyse_revision_climatology import pettitt
    y = pd.Series(np.r_[np.zeros(20), np.ones(20)] + np.random.default_rng(1).normal(0, 0.1, 40),
                  index=np.arange(1980, 2020))
    r = pettitt(y)
    assert r["change_after_year"] == 1999
    assert r["p"] < 0.01


def test_stability_functions_are_continuous_at_neutral():
    from analyse_seabreeze_sensitivity import psi_m
    v = psi_m(np.array([-1e-6, 0.0, 1e-6]))
    assert np.allclose(v, 0.0, atol=1e-4)


def test_monin_obukhov_extrapolation_reduces_to_log_law_without_flux():
    from analyse_seabreeze_sensitivity import mo_speed
    u1, z0 = np.array([5.0]), np.array([0.03])
    neutral = 5.0 * np.log(2 / 0.03) / np.log(25 / 0.03)
    assert mo_speed(u1, 25.0, 2.0, z0, np.array([0.0]))[0] == pytest.approx(neutral, rel=1e-3)
    # stable night: less wind near the ground than the neutral law; unstable day: more
    assert mo_speed(u1, 25.0, 2.0, z0, np.array([-0.03]))[0] < neutral
    assert mo_speed(u1, 25.0, 2.0, z0, np.array([0.25]))[0] > neutral
