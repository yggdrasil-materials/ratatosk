"""Tests of peak detection and the choice of reference cycle in ``ratatosk.detect``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pytest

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


def test_local_noise_white_noise() -> None:
    """On white noise the estimate recovers the standard deviation."""
    noise = np.random.default_rng(4).normal(0.0, 2.0, 20_000)
    assert detect.local_noise(noise) == pytest.approx(2.0, rel=0.05)


def test_local_noise_blind_to_smooth_curve() -> None:
    """A smooth peak has curvature but no scatter."""
    x = np.linspace(-1.0, 1.0, 400)
    assert detect.local_noise(np.exp(-0.5 * (x / 0.3) ** 2)) < 1e-4


def test_local_noise_is_local() -> None:
    """Around a quiet region the estimate is that region's, not the whole curve's."""
    rng = np.random.default_rng(5)
    curve = np.concatenate([rng.normal(0.0, 0.1, 200), rng.normal(0.0, 5.0, 200)])
    assert detect.local_noise(curve, index=100) < 0.2
    assert detect.local_noise(curve, index=300) > 4.0
    assert detect.local_noise(curve, index=100, half=200) > 1.0


def test_local_noise_window_too_small_uses_whole_curve() -> None:
    curve = np.random.default_rng(6).normal(0.0, 1.0, 50)
    assert detect.local_noise(curve, index=0, half=2) == detect.local_noise(curve)


def test_local_noise_too_short() -> None:
    assert np.isnan(detect.local_noise(np.ones(6)))


@pytest.mark.parametrize(
    ("span_mv", "voltage", "expected"),
    [
        pytest.param(10.0, np.linspace(3.0, 4.0, 1001), 10, id="1 mV grid"),
        pytest.param(10.0, np.linspace(4.0, 3.0, 1001), 10, id="falling grid"),
        pytest.param(0.1, np.linspace(3.0, 4.0, 1001), 1, id="at least one"),
        pytest.param(10.0, [3.0], 1, id="single point"),
        pytest.param(10.0, [3.0, 3.0, 3.0], 1, id="no spacing"),
    ],
)
def test_voltage_to_samples(
    span_mv: float, voltage: list[float], expected: int
) -> None:
    assert detect._voltage_to_samples(span_mv, voltage) == expected
