"""Tests of peak detection and the choice of reference cycle in ``ratatosk.detect``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np

from ratatosk import detect


def _settling(
    n: int, settle_at: int, *, early: float = 95.0, late: float = 99.5
) -> dict[int, float]:
    """
    Build a CE series that is ``early`` until ``settle_at`` and ``late`` from then on.

    Parameters
    ----------
    n : int
        Number of cycles, from cycle 1.
    settle_at : int
        First settled cycle.
    early : float
        CE in percent before it.
    late : float
        CE in percent from it on.

    Returns
    -------
    dict[int, float]
        CE by cycle.
    """
    return {c: (late if c >= settle_at else early) for c in range(1, n + 1)}


def test_formation_end_settles() -> None:
    cycle, reason = detect.formation_end(_settling(30, 4))
    assert cycle == 4
    assert (
        reason
        == "CE within 0.1 points of the later median (99.50%) from here for 3 cycles running"
    )


def test_formation_end_floor() -> None:
    """CE settled before the floor: the floor is returned, and the reason says so."""
    cycle, reason = detect.formation_end(_settling(30, 1), floor=3)
    assert cycle == 3
    assert reason == "CE settled by cycle 1; using the floor of 3"


def test_formation_end_too_few() -> None:
    assert detect.formation_end({1: 99.0, 2: 99.0}) == (
        None,
        "only 2 cycles with a coulombic efficiency — too few to say when formation ended",
    )


def test_formation_end_ignores_non_finite() -> None:
    efficiency = _settling(30, 4)
    efficiency[2] = np.nan
    assert detect.formation_end(efficiency)[0] == 4
    assert detect.formation_end(None)[0] is None


def test_formation_end_never_settles() -> None:
    """A CE that alternates never holds within tolerance of the later median."""
    cycle, reason = detect.formation_end({c: 99.0 + (c % 2) for c in range(1, 12)})
    assert cycle is None
    assert reason.endswith("formation may not have finished inside this record")


def test_formation_end_ceiling() -> None:
    cycle, reason = detect.formation_end(_settling(60, 30))
    assert cycle is None
    assert "at or below cycle 15" in reason


def test_formation_end_impossible_median_skipped() -> None:
    """A later median above max_ce_pct is steady but impossible, so the scan keeps looking."""
    efficiency = dict.fromkeys(range(1, 30), 110.0)
    assert detect.formation_end(efficiency)[0] is None
    assert (
        detect.formation_end(efficiency, max_ce_pct=120.0)[0]
        == detect.REFERENCE_CYCLE_FLOOR
    )


def test_formation_end_options() -> None:
    efficiency = _settling(30, 4, late=99.5) | {4: 99.3}
    assert detect.formation_end(efficiency)[0] == 5
    assert detect.formation_end(efficiency, tolerance_pp=0.5)[0] == 4
    assert detect.formation_end(efficiency, run=1)[0] == 5
    flat = dict.fromkeys(range(1, 8), 99.5)
    assert detect.formation_end(flat, min_later=10)[0] is None
