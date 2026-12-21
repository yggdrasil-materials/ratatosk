"""Tests of the model construction and fitting engine, ``ratatosk.fitting``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pytest

from ratatosk import fitting

VOLTAGE = np.linspace(3.0, 4.0, 501)


def test_residual_excess_regions() -> None:
    """Two positive spans above the minimum width, ordered by area; a short one and a single point are not kept."""
    residual = np.zeros(VOLTAGE.size)
    residual[50:150] = 1.0  # 198 mV
    residual[300:450] = 2.0  # 298 mV
    residual[200:220] = 5.0  # 38 mV, too narrow
    residual[480] = 9.0  # one point
    regions = fitting.residual_excess_regions(VOLTAGE, residual)
    assert [r["centre"] for r in regions] == pytest.approx([3.749, 3.199])
    assert [r["span_mV"] for r in regions] == pytest.approx([298.0, 198.0])
    assert regions[0]["lo"] == pytest.approx(3.6)
    assert regions[0]["hi"] == pytest.approx(3.898)
    assert regions[0]["area"] == pytest.approx(2.0 * 0.298)
    narrow = fitting.residual_excess_regions(VOLTAGE, residual, min_span_mV=30)
    assert len(narrow) == 3


def test_residual_excess_regions_ignores_nan_and_negative() -> None:
    residual = -np.ones(VOLTAGE.size)
    residual[100:200] = np.nan
    assert not fitting.residual_excess_regions(VOLTAGE, residual)


@pytest.mark.parametrize(
    ("voltage", "residual"),
    [
        pytest.param(VOLTAGE[:3], np.ones(3), id="too few points"),
        pytest.param(VOLTAGE, np.ones(10), id="mismatched"),
    ],
)
def test_residual_excess_regions_unusable(
    voltage: np.ndarray, residual: np.ndarray
) -> None:
    assert not fitting.residual_excess_regions(voltage, residual)
