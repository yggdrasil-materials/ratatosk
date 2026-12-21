"""Tests of the measures of whether a fit means anything, ``ratatosk.quality``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pytest

from ratatosk import fitting, quality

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


def _half_cycle(rising: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a half-cycle whose capacity is a smooth step at 3.5 V, and its exact dQ/dV.

    Parameters
    ----------
    rising : bool
        Whether the voltage rises (a charge) or falls.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        The dQ/dV grid, the dQ/dV, and the measured capacity and voltage of the records.
    """
    grid = np.linspace(3.0, 4.0, 2001)
    dqdv = 100.0 * np.exp(-0.5 * ((grid - 3.5) / 0.05) ** 2) + 10.0
    q_on_grid = np.concatenate(
        [[0.0], np.cumsum(np.diff(grid) * 0.5 * (dqdv[1:] + dqdv[:-1]))]
    )
    v_records = grid if rising else grid[::-1]
    q_records = q_on_grid if rising else q_on_grid[-1] - q_on_grid[::-1]
    return grid, dqdv, q_records, v_records


@pytest.mark.parametrize("rising", [True, False])
def test_voltage_reconstruction_exact(rising: bool) -> None:
    """The exact derivative gives the voltage curve back, rising or falling."""
    grid, dqdv, q_records, v_records = _half_cycle(rising)
    result = quality.voltage_reconstruction(grid, -dqdv, q_records, v_records)
    assert result["ape_pct"] == pytest.approx(0.0, abs=1e-9)
    assert result["rmse_V"] == pytest.approx(0.0, abs=1e-6)
    assert result["q_reconstructed"] == pytest.approx(result["q_measured"])
    assert result["n"] > 1000


def test_voltage_reconstruction_wrong_place() -> None:
    """The right total charge at the wrong voltages: no capacity error, a voltage error."""
    grid, dqdv, q_records, v_records = _half_cycle(rising=True)
    moved = np.interp(grid, grid + 0.05, dqdv)
    moved *= np.trapezoid(dqdv, grid) / np.trapezoid(moved, grid)
    result = quality.voltage_reconstruction(grid, moved, q_records, v_records)
    assert result["ape_pct"] == pytest.approx(0.0, abs=1e-6)
    assert result["rmse_V"] > 0.01


def test_voltage_reconstruction_window() -> None:
    """Records outside the curve's own window are not held against it."""
    grid, dqdv, q_records, v_records = _half_cycle(rising=True)
    inside = (grid >= 3.2) & (grid <= 3.8)
    result = quality.voltage_reconstruction(
        grid[inside], dqdv[inside], q_records, v_records
    )
    assert result["ape_pct"] == pytest.approx(0.0, abs=1e-6)
    assert result["rmse_V"] == pytest.approx(0.0, abs=1e-6)


def test_voltage_reconstruction_too_short() -> None:
    result = quality.voltage_reconstruction(
        [3.0, 3.1], [1.0, 1.0], [0.0, 1.0, 2.0], [3.0, 3.1, 3.2]
    )
    assert np.isnan(result["ape_pct"])
    assert np.isnan(result["rmse_V"])
    assert result["n"] == 0


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        pytest.param(
            {"curve_area": 10.0, "component_area_sum": 9.0}, 0.9, id="closure"
        ),
        pytest.param(
            {"curve_area": 0.0, "component_area_sum": 9.0}, float("nan"), id="no curve"
        ),
        pytest.param({"curve_area": 10.0}, float("nan"), id="no components"),
        pytest.param({}, float("nan"), id="nothing"),
    ],
)
def test_closure(result: dict[str, float], expected: float) -> None:
    np.testing.assert_equal(quality.closure(result), expected)


def test_degrees_for() -> None:
    assert quality.degrees_for(fitting.FitSpec([3.5])) == (1, 2, 3)
    assert quality.degrees_for(fitting.FitSpec([3.5]), degrees=[2]) == (2,)
    assert quality.degrees_for(fitting.FitSpec([3.5], baseline_degree=None)) == (None,)
