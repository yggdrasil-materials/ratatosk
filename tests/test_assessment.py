"""Tests of the quality stage, ``ratatosk.assessment``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from ratatosk import assessment, fitting, peak_fitting
from ratatosk.signal import HalfCycleSignal

if TYPE_CHECKING:
    from collections.abc import Callable

    from ratatosk import classes

GRID = np.linspace(3.0, 4.2, 241)
TWO_PEAKS = 50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.02) ** 2) + 30.0 * np.exp(
    -0.5 * ((GRID - 3.8) / 0.03) ** 2
)


def _jobs(n: int, spec: fitting.FitSpec | None = None) -> list[fitting.FitJob]:
    """
    Build fit jobs of the same two-peak curve, one charge half-cycle per cycle.

    Parameters
    ----------
    n : int
        Number of cycles.
    spec : fitting.FitSpec | None
        The specification; the broad profile's, without a baseline, when None.

    Returns
    -------
    list[fitting.FitJob]
        The jobs.
    """
    spec = spec or fitting.spec_for_profile([3.4, 3.8], "broad")
    return [(GRID, TWO_PEAKS, spec, (c, "Charge")) for c in range(1, n + 1)]


def _signals() -> dict[tuple[int, str], HalfCycleSignal]:
    """
    Build half-cycles with a curve and a capacity, and one without a curve.

    Returns
    -------
    dict[tuple[int, str], HalfCycleSignal]
        The half-cycles.
    """
    area = float(np.trapezoid(TWO_PEAKS, GRID))
    signals = {
        (c, "Charge"): HalfCycleSignal(
            cycle=c,
            step="Charge",
            direction=1.0,
            voltage=GRID,
            dqdv=TWO_PEAKS,
            capacity=area / 0.9,
        )
        for c in (1, 2)
    }
    signals[(3, "Charge")] = HalfCycleSignal(cycle=3, step="Charge", direction=1.0)
    return signals


def test_closure_sample() -> None:
    """The closure sample spreads the jobs evenly; no sample size, or zero, takes them all."""
    jobs = _jobs(10)
    assert [job[3][0] for job in assessment.closure_sample(jobs, 3)] == [1, 5, 10]
    assert assessment.closure_sample(jobs, None) == jobs
    assert assessment.closure_sample(jobs, 0) == jobs


def test_fidelities() -> None:
    """Integral fidelity is measured for every half-cycle with a capacity."""
    fidelity = assessment.fidelities(_signals())
    assert fidelity == {
        (1, "Charge"): pytest.approx(0.9),
        (2, "Charge"): pytest.approx(0.9),
    }


def test_run(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """The stage samples the jobs, measures closure and fidelity, and logs both."""
    fitted = peak_fitting.FittingResult(jobs=_jobs(5))
    result = assessment.run(make_dataset([{"Cycle": 1}]), _signals(), fitted, sample=2)
    assert result.sampled == [(1, "Charge"), (5, "Charge")]
    assert [interval["key"] for interval in result.closure] == result.sampled
    assert result.intervals[(1, "Charge")] == pytest.approx((1.0, 1.0), abs=1e-3)
    assert result.unattributed[(5, "Charge")] == pytest.approx(0.0, abs=1e-3)
    assert set(result.fidelity) == {(1, "Charge"), (2, "Charge")}
    text = " ".join(caplog.text.split())
    assert "closure sample 2 of 5 half-cycles, one fit each" in text
    assert "Closure — do the fitted peaks account for the curve?" in text
    assert "Integral fidelity — does the curve account for the cell?" in text


def test_run_swept(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """A fit with a baseline is swept across every degree, and the number of fits is logged."""
    fitted = peak_fitting.FittingResult(jobs=_jobs(2, fitting.FitSpec([3.4, 3.8])))
    result = assessment.run(make_dataset([{"Cycle": 1}]), _signals(), fitted)
    assert all(interval["swept"] for interval in result.closure)
    assert "half-cycles x 3 baseline degrees = 6 fits" in caplog.text


def test_run_not_decomposed(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Nothing was fitted, so there is no closure; the fidelity is still measured."""
    fitted = peak_fitting.FittingResult(fitted=False)
    result = assessment.run(
        make_dataset([{"Cycle": 1}]), _signals(), fitted, verbose=False
    )
    assert not result.closure
    assert not result.intervals
    assert len(result.fidelity) == 2
