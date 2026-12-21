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


GRID = np.linspace(3.0, 4.2, 241)
TWO_PEAKS = 50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.02) ** 2) + 30.0 * np.exp(
    -0.5 * ((GRID - 3.8) / 0.03) ** 2
)


def test_closure_interval_swept() -> None:
    """With a baseline the closure is measured at each degree; the peaks account for the curve at every one."""
    result = quality.closure_interval(
        GRID, TWO_PEAKS, fitting.FitSpec([3.4, 3.8]), key=(1, "Charge")
    )
    assert result["key"] == (1, "Charge")
    assert set(result["by_degree"]) == {1, 2, 3}
    assert result["swept"]
    assert result["n_degrees"] == 3
    assert result["lo"] == pytest.approx(1.0, abs=0.02)
    assert result["width"] == pytest.approx(result["hi"] - result["lo"])
    assert all(r2 > 0.99 for r2 in result["r_squared_by_degree"].values())


def test_closure_interval_no_baseline() -> None:
    spec = fitting.spec_for_profile([3.4, 3.8], "broad")
    result = quality.closure_interval(GRID, TWO_PEAKS, spec, degrees=[1, 2])
    assert list(result["by_degree"]) == [None]
    assert not result["swept"]
    assert result["width"] == 0.0
    assert result["unattributed"] == pytest.approx(0.0, abs=1e-3)


def test_closure_interval_unfittable() -> None:
    result = quality.closure_interval(
        GRID[:3], TWO_PEAKS[:3], fitting.FitSpec([3.4, 3.8])
    )
    assert np.isnan(result["lo"])
    assert np.isnan(result["width"])
    assert result["n_degrees"] == 0


def test_sample_half_cycles() -> None:
    keys = [(c, "Charge") for c in range(1, 101)]
    sample = quality.sample_half_cycles(keys, n=5)
    assert sample == [
        (1, "Charge"),
        (26, "Charge"),
        (51, "Charge"),
        (75, "Charge"),
        (100, "Charge"),
    ]
    assert quality.sample_half_cycles(iter(keys[:3]), n=5) == keys[:3]
    assert len(quality.sample_half_cycles(keys)) == quality.CLOSURE_SAMPLE_DEFAULT


def test_assess_closure() -> None:
    """One interval per job, in order, even where two jobs share a key."""
    swept = fitting.FitSpec([3.4, 3.8])
    single = fitting.spec_for_profile([3.4, 3.8], "broad")
    jobs: list[fitting.FitJob] = [
        (GRID, TWO_PEAKS, swept, None),
        (GRID, 0.5 * TWO_PEAKS, single, None),
    ]
    first, second = quality.assess_closure(jobs, verbose=False)
    assert set(first["by_degree"]) == {1, 2, 3}
    assert first["swept"]
    assert list(second["by_degree"]) == [None]
    assert not second["swept"]
    assert second["n_components"] == 2
    assert second["n_at_sigma_max"] == 0
    assert second["n_degrees_collapsed"] == 0
    assert not quality.assess_closure([], verbose=False)


def test_assess_closure_collapsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit at or below the R2 floor has collapsed: it is counted, and not part of the interval."""
    monkeypatch.setattr(quality, "CLOSURE_DEGREE_MIN_R2", 1.0)
    (result,) = quality.assess_closure(
        [(GRID, TWO_PEAKS, fitting.FitSpec([3.4, 3.8]), (1, "Charge"))], verbose=False
    )
    assert result["key"] == (1, "Charge")
    assert result["n_degrees_collapsed"] == 3
    assert result["n_degrees"] == 0
    assert np.isnan(result["lo"])
    assert np.isnan(result["unattributed"])


def test_usable() -> None:
    assert quality._usable({"success": True, "r_squared": 0.5})
    assert not quality._usable({"success": True, "r_squared": float("nan")})
    assert not quality._usable({"success": False, "r_squared": 0.5})
