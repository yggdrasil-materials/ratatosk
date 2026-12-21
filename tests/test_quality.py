"""Tests of the measures of whether a fit means anything, ``ratatosk.quality``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pytest

from ratatosk import quality

VOLTAGE = np.linspace(3.0, 4.0, 1001)


def test_integral_fidelity() -> None:
    """A curve whose area is the counted capacity scores one; its sign does not matter."""
    curve = 100.0 * np.exp(-0.5 * ((VOLTAGE - 3.5) / 0.05) ** 2)
    area = float(np.trapezoid(curve, VOLTAGE))
    assert quality.integral_fidelity(VOLTAGE, curve, area) == pytest.approx(1.0)
    assert quality.integral_fidelity(VOLTAGE, -curve, 2 * area) == pytest.approx(0.5)
    assert quality.integral_fidelity(VOLTAGE, curve, str(area)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("voltage", "capacity"),
    [
        pytest.param(VOLTAGE, None, id="unknown"),
        pytest.param(VOLTAGE, "n/a", id="not a number"),
        pytest.param(VOLTAGE, float("nan"), id="NaN"),
        pytest.param(VOLTAGE, 0.0, id="zero"),
        pytest.param(VOLTAGE[:1], 1.0, id="one point"),
    ],
)
def test_integral_fidelity_unknown(
    voltage: np.ndarray, capacity: float | str | None
) -> None:
    assert np.isnan(quality.integral_fidelity(voltage, np.ones(voltage.size), capacity))
