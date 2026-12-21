"""Tests of the quality stage, ``ratatosk.assessment``."""

from __future__ import annotations

import numpy as np

from ratatosk import assessment, fitting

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


def test_closure_sample() -> None:
    jobs = _jobs(10)
    assert [job[3][0] for job in assessment.closure_sample(jobs, 3)] == [1, 5, 10]
    assert assessment.closure_sample(jobs, None) == jobs
    assert assessment.closure_sample(jobs, 0) == jobs
