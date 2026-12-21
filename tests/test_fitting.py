"""Tests of the model construction and fitting engine, ``ratatosk.fitting``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ratatosk import fitting

VOLTAGE = np.linspace(3.0, 4.0, 501)
GRID = np.linspace(3.0, 4.2, 241)
TWO_PEAKS = pd.DataFrame({"voltage": [3.4, 3.6], "is_shoulder": [False, False]})


def _shelf_curve() -> np.ndarray:
    """
    Two sharp peaks and a flat shelf from 3.8 to 4.1 V that no peak can account for.

    Returns
    -------
    np.ndarray
        dQ/dV on ``GRID``.
    """
    return (
        50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.02) ** 2)
        + 30.0 * np.exp(-0.5 * ((GRID - 3.6) / 0.02) ** 2)
        + 8.0 * ((GRID > 3.8) & (GRID < 4.1))
    )


def _shelf_jobs(n_cycles: int = 3, band_fraction: float = 0.3) -> list[fitting.FitJob]:
    """
    Build fit jobs of the shelf curve for both steps of each cycle.

    Parameters
    ----------
    n_cycles : int
        Number of cycles.
    band_fraction : float
        The mechanism's band ceiling, as a fraction of the half-cycle's span; 0 permits no band.

    Returns
    -------
    list[fitting.FitJob]
        The jobs.
    """
    spec = fitting.spec_for_profile(
        TWO_PEAKS, "broad", band_ceiling_span_fraction=band_fraction
    )
    return [
        (GRID, _shelf_curve(), spec, (cycle, step))
        for cycle in range(1, n_cycles + 1)
        for step in ("Charge", "Discharge")
    ]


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


def test_band_regions(caplog: pytest.LogCaptureFixture) -> None:
    regions = fitting.band_regions(_shelf_jobs())
    assert set(regions) == {"Charge", "Discharge"}
    (shelf,) = regions["Charge"]
    assert shelf["centre"] == pytest.approx(3.9475)
    assert shelf["lo"] == pytest.approx(3.8)
    assert shelf["hi"] == pytest.approx(4.095)
    assert shelf["span_mV"] == pytest.approx(295.0)
    assert (shelf["occupancy"], shelf["n_seen"], shelf["n_sampled"]) == (1.0, 3, 3)
    assert not shelf["from_bound"]
    assert regions["Discharge"] == regions["Charge"]
    assert "295 mV wide, in 3/3 sampled half-cycles (100%)" in caplog.text


def test_band_regions_sample() -> None:
    """Only ``n`` half-cycles of a step are fitted."""
    assert (
        fitting.band_regions(_shelf_jobs(6), n=2, verbose=False)["Charge"][0][
            "n_sampled"
        ]
        == 2
    )


def test_band_regions_thresholds(caplog: pytest.LogCaptureFixture) -> None:
    assert fitting.band_regions(_shelf_jobs(), min_occupancy=1.01) == {
        "Charge": [],
        "Discharge": [],
    }
    assert "no region recurs in enough half-cycles" in caplog.text
    assert fitting.band_regions(_shelf_jobs(), min_share=0.9, verbose=False) == {
        "Charge": [],
        "Discharge": [],
    }


def test_band_regions_nothing_to_look_for() -> None:
    """No jobs, or a mechanism that permits no band, has no regions."""
    assert not fitting.band_regions([], verbose=False)
    assert not fitting.band_regions(_shelf_jobs(band_fraction=0.0), verbose=False)
