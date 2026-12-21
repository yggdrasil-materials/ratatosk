"""Tests of the cycle-integrity functions in ``ratatosk.analyse``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pytest

from ratatosk import analyse


def test_integrity_defaults() -> None:
    record = analyse.Integrity(cycle=1, step="Charge", capacity=100.0, n_records=50)
    assert record.band == "unknown"
    assert record.over_theoretical_fraction == analyse.OVER_THEORETICAL_FRACTION
    assert np.isnan(record.theoretical_mAh_g)
    assert not record.over_theoretical
    assert record.parasitic_fraction == 0.0


@pytest.mark.parametrize(
    ("ratio", "threshold", "expected"),
    [
        pytest.param(1.3, 1.2, True, id="beyond the tolerance"),
        pytest.param(1.1, 1.2, False, id="within the tolerance"),
        pytest.param(1.1, 1.05, True, id="threshold used is the instance's"),
        pytest.param(np.nan, 1.2, False, id="no ratio"),
    ],
)
def test_integrity_over_theoretical(
    ratio: float, threshold: float, expected: bool
) -> None:
    record = analyse.Integrity(
        cycle=1,
        step="Charge",
        capacity=100.0,
        n_records=50,
        capacity_ratio=ratio,
        over_theoretical_fraction=threshold,
    )
    assert record.over_theoretical is expected


@pytest.mark.parametrize(
    ("capacity", "parasitic", "expected"),
    [
        pytest.param(100.0, 5.0, 0.05, id="share of capacity"),
        pytest.param(0.0, 5.0, np.nan, id="no capacity"),
        pytest.param(np.nan, 5.0, np.nan, id="NaN capacity"),
    ],
)
def test_integrity_parasitic_fraction(
    capacity: float, parasitic: float, expected: float
) -> None:
    record = analyse.Integrity(
        cycle=1,
        step="Charge",
        capacity=capacity,
        n_records=50,
        parasitic_charge=parasitic,
    )
    np.testing.assert_equal(record.parasitic_fraction, expected)
