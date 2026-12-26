import numpy as np
import pandas as pd
import pytest

from flcf.countyswing import CountySwing, _sigmoid

def _pieces():
    # Two counties, three districts. District 2 straddles both counties.
    return pd.DataFrame({
        "county_code": ["A", "A", "A", "B", "B"],
        "district":    [1,   1,   2,   2,   3],
        "D":           [300, 600, 500, 200, 700],
        "R":           [700, 400, 500, 800, 300],
    })


def test_county_totals_imposed_exactly():
    target = pd.DataFrame({"D": [1800.0, 900.0], "R": [1200.0, 1500.0]}, index=["A", "B"])
    m = CountySwing(_pieces(), target)
    s = m.project()
    d = np.bincount(m.cidx, weights=m.turnout * s)
    assert np.allclose(d, target["D"].to_numpy(), atol=1e-6)
    assert np.allclose(np.bincount(m.cidx, weights=m.turnout), target.sum(axis=1).to_numpy())


def test_relative_lean_preserved_within_county():
    target = pd.DataFrame({"D": [2400.0, 600.0], "R": [600.0, 1800.0]}, index=["A", "B"])
    s = CountySwing(_pieces(), target).project()
    assert s[0] < s[2] < s[1]          # county A order 0.3 < 0.5 < 0.6 kept after a big D swing
    assert s[3] < s[4]


def test_noise_keeps_county_totals():
    target = pd.DataFrame({"D": [1500.0, 1000.0], "R": [1500.0, 1000.0]}, index=["A", "B"])
    m = CountySwing(_pieces(), target)
    mc = m.monte_carlo(20, sd_cell=0.3, sd_piece=0.1)
    assert mc["d_seats"].between(0, 3).all()
    s = m.project(np.random.default_rng(1).normal(0, 0.3, 5))
    assert np.allclose(np.bincount(m.cidx, weights=m.turnout * s), target["D"].to_numpy(), atol=1e-6)


def test_group_col_anchoring_exact():
    p = _pieces().assign(group=["A|1", "A|1", "A", "B", "B"])
    target = pd.DataFrame(
        {"D": [1100.0, 700.0, 900.0], "R": [900.0, 300.0, 1500.0]},
        index=["A|1", "A", "B"],
    )
    m = CountySwing(p, target, group_col="group")
    dist = m.point()
    assert np.isclose(dist.loc[1, "D"], 1100.0, atol=1e-6)
    assert np.isclose(dist.loc[1, "R"], 900.0, atol=1e-6)
    # Monte Carlo must also preserve anchored group totals exactly with zero variance
    mc = m.monte_carlo(40, sd_cell=0.25, sd_piece=0.1, seed=3)
    assert np.allclose(mc["d1"].to_numpy(), 1100.0 / 2000.0, atol=1e-5)


def test_validation_errors_and_sigmoid_stability():
    target = pd.DataFrame({"D": [100.0, 100.0], "R": [100.0, 100.0]}, index=["A", "B"])
    with pytest.raises(ValueError, match="positive"):
        CountySwing(_pieces().assign(D=0, R=0), target)
    with pytest.raises(ValueError, match="negative"):
        CountySwing(_pieces(), pd.DataFrame({"D": [-1.0, 100.0], "R": [100.0, 100.0]}, index=["A", "B"]))
    with pytest.raises(ValueError, match="mismatch"):
        CountySwing(_pieces(), pd.DataFrame({"D": [100.0], "R": [100.0]}, index=["A"]))
    vals = _sigmoid(np.array([-1e4, 0.0, 1e4]))
    assert np.all(np.isfinite(vals)) and np.allclose(vals, [0.0, 0.5, 1.0])
