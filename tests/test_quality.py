"""Tests of the measures of whether a fit means anything, ``ratatosk.quality``."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import cast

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
    """Without a usable capacity, or with too few points, the fidelity cannot be measured."""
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
    """A curve too short to integrate gives no reconstruction."""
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
    """Closure is the components' share of the curve's area, and NaN without a curve or components."""
    np.testing.assert_equal(quality.closure(result), expected)


def test_degrees_for() -> None:
    """The baseline degrees swept are the defaults, the ones asked for, or none when the fit has no baseline."""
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
    """Without a baseline there is nothing to sweep, and the interval has no width."""
    spec = fitting.spec_for_profile([3.4, 3.8], "broad")
    result = quality.closure_interval(GRID, TWO_PEAKS, spec, degrees=[1, 2])
    assert list(result["by_degree"]) == [None]
    assert not result["swept"]
    assert result["width"] == 0.0
    assert result["unattributed"] == pytest.approx(0.0, abs=1e-3)


def test_closure_interval_unfittable() -> None:
    """A curve that cannot be fitted at any degree has no interval."""
    result = quality.closure_interval(
        GRID[:3], TWO_PEAKS[:3], fitting.FitSpec([3.4, 3.8])
    )
    assert np.isnan(result["lo"])
    assert np.isnan(result["width"])
    assert result["n_degrees"] == 0


def test_sample_half_cycles() -> None:
    """The sample is spread evenly across the half-cycles, ends included, and takes them all when there are few."""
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
    """A fit is usable when it succeeded and has a finite R squared."""
    assert quality._usable({"success": True, "r_squared": 0.5})
    assert not quality._usable({"success": True, "r_squared": float("nan")})
    assert not quality._usable({"success": False, "r_squared": 0.5})


def _reference(curve: np.ndarray, spec: fitting.FitSpec) -> list[fitting.FitJob]:
    """
    Build a reference cycle of one charge half-cycle.

    Parameters
    ----------
    curve : np.ndarray
        Its dQ/dV on ``GRID``.
    spec : fitting.FitSpec
        Its specification.

    Returns
    -------
    list[fitting.FitJob]
        The job.
    """
    return [(GRID, curve, spec, (2, "Charge"))]


def test_assess_resolvability_resolved(caplog: pytest.LogCaptureFixture) -> None:
    """No baseline, and the model names all the charge: resolved, two-phase."""
    jobs = _reference(TWO_PEAKS, fitting.spec_for_profile([3.4, 3.8], "broad"))
    result = quality.assess_resolvability(
        jobs, shoulder_fraction=0.0, n_primaries=2, n_components=2
    )
    assert result["verdict"] == quality.RESOLVABILITY_RESOLVED
    assert not result["swept"]
    assert result["unattributed"] == pytest.approx(0.0, abs=1e-3)
    assert result["reason"].startswith("with no free background to trade against")
    assert result["model"] == quality.MECHANISM_MODEL[result["mechanism"]]
    assert result["model"] is not quality.MECHANISM_MODEL[result["mechanism"]]
    assert result["mechanism_escalated_from"] is None
    assert "Are there peaks here to decompose?" in caplog.text


def test_assess_resolvability_qualified() -> None:
    """A shelf the peaks cannot name leaves charge unattributed: qualified."""
    shelf = TWO_PEAKS + 8.0 * ((GRID > 3.9) & (GRID < 4.15))
    jobs = _reference(shelf, fitting.spec_for_profile([3.4, 3.8], "broad"))
    result = quality.assess_resolvability(jobs, verbose=False)
    assert result["verdict"] == quality.RESOLVABILITY_QUALIFIED
    assert result["unattributed"] > quality.UNATTRIBUTED_QUALIFIED_ABOVE


def test_assess_resolvability_swept() -> None:
    """With a baseline the split is judged across degrees."""
    result = quality.assess_resolvability(
        _reference(TWO_PEAKS, fitting.FitSpec([3.4, 3.8])), verbose=False
    )
    assert result["swept"]
    assert result["verdict"] in {
        quality.RESOLVABILITY_RESOLVED,
        quality.RESOLVABILITY_QUALIFIED,
    }
    assert result["width"] <= quality.PARTITION_DETERMINED_BELOW


def test_assess_resolvability_escalates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Components pinned at the width ceiling under a mechanism without bands escalate it to MIXED."""
    monkeypatch.setattr(quality, "MECHANISM_AT_BOUND_FRACTION", 0.0)
    jobs = _reference(TWO_PEAKS, fitting.spec_for_profile([3.4, 3.8], "broad"))
    result = quality.assess_resolvability(
        jobs, shoulder_fraction=0.0, n_primaries=2, n_components=2, verbose=False
    )
    assert result["mechanism"] == quality.MECHANISM_MIXED
    assert result["mechanism_escalated_from"] is not None
    assert result["at_bound_fraction"] == 0.0


def test_assess_resolvability_nothing() -> None:
    """Without a reference half-cycle, or one that cannot be fitted, the verdict is unresolved and says why."""
    result = quality.assess_resolvability([], shoulder_fraction=0.5, verbose=False)
    assert result["verdict"] == quality.RESOLVABILITY_UNRESOLVED
    assert result["reason"] == "no reference half-cycle to assess"
    assert result["mechanism"] == quality.MECHANISM_SOLID_SOLUTION
    assert result["shoulder_fraction"] == 0.5
    unfittable = quality.assess_resolvability(
        [(GRID[:3], TWO_PEAKS[:3], fitting.FitSpec([3.4, 3.8]), (2, "Charge"))],
        verbose=False,
    )
    assert unfittable["verdict"] == quality.RESOLVABILITY_UNRESOLVED
    assert unfittable["reason"].startswith(
        "the reference half-cycle could not be fitted"
    )


def _verdict(**changes: object) -> quality.Resolvability:
    """
    Build a resolvability verdict with every field known.

    Parameters
    ----------
    **changes : object
        Fields to change.

    Returns
    -------
    quality.Resolvability
        The verdict.
    """
    base: quality.Resolvability = {
        "verdict": quality.RESOLVABILITY_RESOLVED,
        "width": 0.04,
        "closure": 0.97,
        "unattributed": 0.01,
        "swept": True,
        "at_bound_fraction": 0.25,
        "mechanism_escalated_from": None,
        "shoulder_fraction": 0.2,
        "reason": "the split holds",
        "mechanism": quality.MECHANISM_TWO_PHASE,
        "mechanism_reason": "one feature",
        "model": quality.MECHANISM_MODEL[quality.MECHANISM_TWO_PHASE].copy(),
    }
    return cast("quality.Resolvability", base | changes)


def _flat(text: str) -> str:
    """
    Undo line wrapping.

    Parameters
    ----------
    text : str
        Wrapped text.

    Returns
    -------
    str
        The text with every run of whitespace a single space.
    """
    return " ".join(text.split())


def test_describe_resolvability() -> None:
    """The description gives the evidence, the verdict and the mechanism, with what each means."""
    text = _flat(quality.describe_resolvability(_verdict()))
    for expected in (
        "Are there peaks here to decompose?",
        "shoulders 20%",
        "closure interval 0.04",
        "charge named 0.97",
        "unattributed +1.0%",
        "RESOLVED — decompose",
        "the split holds",
        "mechanism two_phase",
        "at the width ceiling 25%",
        "TWO-PHASE — one transition at a fixed potential",
        "one feature",
    ):
        assert expected in text
    assert "no free background" not in text


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        pytest.param(
            {"verdict": quality.RESOLVABILITY_QUALIFIED},
            "QUALIFIED — decompose",
            id="qualified",
        ),
        pytest.param(
            {"verdict": quality.RESOLVABILITY_UNRESOLVED}, "UNRESOLVED", id="unresolved"
        ),
        pytest.param(
            {"swept": False},
            "There is no free background in this model",
            id="no baseline",
        ),
        pytest.param(
            {
                "mechanism": quality.MECHANISM_MIXED,
                "mechanism_escalated_from": "two_phase",
            },
            "escalated from two_phase",
            id="escalated",
        ),
    ],
)
def test_describe_resolvability_cases(
    changes: dict[str, object], expected: str
) -> None:
    """Each other verdict, a fit without a baseline, and an escalated mechanism are described as such."""
    assert expected in _flat(quality.describe_resolvability(_verdict(**changes)))


def test_describe_resolvability_unknowns() -> None:
    """Measurements that are not known are not printed."""
    text = _flat(
        quality.describe_resolvability(
            _verdict(
                shoulder_fraction=None,
                width=float("nan"),
                closure=float("nan"),
                mechanism="",
            )
        )
    )
    assert "shoulders" not in text
    assert "closure interval" not in text
    assert "charge named" not in text
    assert "mechanism" not in text


@pytest.mark.parametrize(
    (
        "shoulder_fraction",
        "interval",
        "n_primaries",
        "n_components",
        "mechanism",
        "said",
    ),
    [
        pytest.param(
            0.0,
            0.01,
            1,
            1,
            quality.MECHANISM_TWO_PHASE,
            "one resolved feature",
            id="two-phase",
        ),
        pytest.param(
            0.1,
            0.05,
            4,
            4,
            quality.MECHANISM_MULTI_TRANSITION,
            "4 resolved features",
            id="transitions",
        ),
        pytest.param(
            None,
            None,
            None,
            None,
            quality.MECHANISM_MULTI_TRANSITION,
            "several resolved",
            id="unknown",
        ),
        pytest.param(
            0.0,
            0.5,
            4,
            4,
            quality.MECHANISM_MULTI_TRANSITION,
            "each one a peak",
            id="wide interval",
        ),
        pytest.param(
            0.5,
            0.4,
            2,
            5,
            quality.MECHANISM_MIXED,
            "2 resolved maxima remain",
            id="mixed",
        ),
        pytest.param(
            0.9,
            0.4,
            0,
            5,
            quality.MECHANISM_SOLID_SOLUTION,
            "no resolved maximum",
            id="solid solution",
        ),
    ],
)
def test_classify_mechanism(
    shoulder_fraction: float | None,
    interval: float | None,
    n_primaries: int | None,
    n_components: int | None,
    mechanism: str,
    said: str,
) -> None:
    """The mechanism follows from the shoulders, the closure interval and the resolved features, and the reason says why."""
    call, reason = quality.classify_mechanism(
        shoulder_fraction, interval, n_primaries=n_primaries, n_components=n_components
    )
    assert call == mechanism
    assert said in reason


def test_reconcile_mechanisms(caplog: pytest.LogCaptureFixture) -> None:
    """Replicates of one material take its most permissive call; another material and a lone cell are untouched."""
    calls = {
        "a": _verdict(mechanism=quality.MECHANISM_TWO_PHASE),
        "b": _verdict(mechanism=quality.MECHANISM_MIXED),
        "c": _verdict(mechanism=quality.MECHANISM_SOLID_SOLUTION),
        "d": _verdict(mechanism=quality.MECHANISM_TWO_PHASE),
        "e": _verdict(mechanism=""),
    }
    reconciled = quality.reconcile_mechanisms(
        calls, {"a": "NMC", "b": "NMC", "c": "LTO", "e": "NMC"}
    )
    assert reconciled is calls
    assert calls["a"]["mechanism"] == quality.MECHANISM_MIXED
    assert calls["a"]["model"] == quality.MECHANISM_MODEL[quality.MECHANISM_MIXED]
    assert calls["a"]["mechanism_reason"].startswith(
        "reconciled to mixed, the most permissive call among the 2 NMC"
    )
    assert calls["a"].get("mechanism_own") == quality.MECHANISM_TWO_PHASE
    assert calls["b"].get("mechanism_own") == quality.MECHANISM_MIXED
    assert calls["b"]["mechanism_reason"] == "one feature"
    assert calls["c"]["mechanism"] == quality.MECHANISM_SOLID_SOLUTION
    assert "mechanism_own" not in calls["d"]
    assert "two_phase -> mixed" in caplog.text


def test_reconcile_mechanisms_agreeing() -> None:
    """Replicates that agree keep their own calls; with nothing to reconcile, nothing is returned."""
    calls = {"a": _verdict(), "b": _verdict()}
    quality.reconcile_mechanisms(calls, {"a": "NMC", "b": "NMC"}, verbose=False)
    assert "mechanism_own" not in calls["a"]
    assert not quality.reconcile_mechanisms({}, None)


def _interval(lo: float, hi: float, collapsed: int = 0) -> quality.ClosureInterval:
    """
    Build a closure interval.

    Parameters
    ----------
    lo : float
        Its lowest closure.
    hi : float
        Its highest.
    collapsed : int
        Degrees that collapsed.

    Returns
    -------
    quality.ClosureInterval
        The interval.
    """
    return {"lo": lo, "hi": hi, "width": hi - lo, "n_degrees_collapsed": collapsed}


DASH = quality._EN_DASH


def test_describe_partition_determined() -> None:
    """Closure across baseline degrees is described with its range, width, how many are determined and the verdict."""
    text = _flat(
        quality.describe_partition(
            [_interval(0.95, 0.97)] * 20 + [_interval(0.5, 0.9, collapsed=2)]
        )
    )
    for expected in (
        "Closure — do the fitted peaks account for the curve?",
        f"closure range 0.95 {DASH} 0.97 median across baseline degrees 1{DASH}3",
        f"interval width 0.02 middle half 0.02 {DASH} 0.02",
        "determined 20 of 21 95% inside 0.15",
        "degrees dropped 2",
        "DETERMINED — the split holds across baseline degree",
        "1 half-cycle(s) still exceed the threshold",
        "see integral fidelity",
    ):
        assert expected in text


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        pytest.param(
            [_interval(0.9, 0.95)] * 3 + [_interval(0.3, 0.9)],
            "MIXED — holds on most",
            id="mixed",
        ),
        pytest.param(
            [_interval(0.3, 0.9)] * 3,
            "NOT DETERMINED — do not quote attribution",
            id="not determined",
        ),
        pytest.param(
            [_interval(0.9, 0.95), _interval(0.9, 12.0)],
            "A component ran away",
            id="runaway",
        ),
        pytest.param(
            [_interval(0.9, 0.95), _interval(np.nan, np.nan)],
            "no fit 1 of 2",
            id="no fit",
        ),
        pytest.param(
            [_interval(np.nan, np.nan)],
            "not measurable 1 half-cycle(s) never converged",
            id="nothing",
        ),
    ],
)
def test_describe_partition_cases(
    intervals: list[quality.ClosureInterval], expected: str
) -> None:
    """Mixed, undetermined, runaway and unfittable closures are each described as such."""
    assert expected in _flat(quality.describe_partition(intervals))


def test_describe_fidelity() -> None:
    """Integral fidelity is described per step as a median, with what it means."""
    text = _flat(
        quality.describe_fidelity(
            {
                (1, "Charge"): 0.99,
                (2, "Charge"): 1.01,
                (1, "Discharge"): 0.98,
                "x": np.nan,
            }
        )
    )
    assert "Integral fidelity — does the curve account for the cell?" in text
    assert "charge 1.00 median over 2 half-cycles" in text
    assert "discharge 0.98 median over 1 half-cycles" in text
    assert "the curve accounts for the cell's charge" in text


@pytest.mark.parametrize(
    ("fidelity", "expected"),
    [
        pytest.param(
            {(1, "Charge"): 0.6},
            "AREAS ARE NOT CAPACITIES — below 0.80 Only 60%",
            id="low",
        ),
        pytest.param(
            {(1, "Charge"): 1.3},
            "AREAS ARE NOT CAPACITIES — above 1.20 The dQ/dV curve carries 130%",
            id="high",
        ),
        pytest.param({}, "not measurable", id="nothing"),
        pytest.param(None, "not measurable", id="none"),
        pytest.param({"cell": 0.99}, "cell 0.99", id="other key"),
    ],
)
def test_describe_fidelity_cases(
    fidelity: dict[object, float] | None, expected: str
) -> None:
    """Fidelity too low or too high says the areas are not capacities; no fidelity says it was not measurable."""
    assert expected in _flat(quality.describe_fidelity(fidelity))


def test_describe_fidelity_limits() -> None:
    """The floor can be set."""
    assert "below 0.99" in quality.describe_fidelity({(1, "Charge"): 0.98}, floor=0.99)


def _record(ape: float, rmse: float) -> quality.Reconstruction:
    """
    Build a reconstruction result.

    Parameters
    ----------
    ape : float
        Its capacity error, in percent.
    rmse : float
        Its voltage error, in volts.

    Returns
    -------
    quality.Reconstruction
        The result.
    """
    return {
        "ape_pct": ape,
        "rmse_V": rmse,
        "q_reconstructed": 100.0,
        "q_measured": 100.0,
        "n": 50,
    }


def test_describe_reconstruction() -> None:
    """The reconstruction is described with its bin widths, empty bins, charge and voltage errors, and what they mean."""
    text = _flat(
        quality.describe_reconstruction(
            [_record(0.5, 0.01), _record(1.5, 0.03)],
            method="histogram",
            window=(3.0, 4.0),
            bin_widths=[5.0, 5.0, 8.0, np.nan],
            empty_fraction=0.6,
        )
    )
    assert "bin width 5 mV median 5-8 mV; widened on 1 of 3 half-cycles" in text
    assert "bins with no charge 60%" in text
    assert "Expected on a flat plateau" in text
    assert (
        "reconstruction 1.00% APE voltage RMSE 20 mV = 2.0% of the window, median over 2 half-cycles"
        in text
    )
    assert "the curve integrates back to the measured capacity" in text


@pytest.mark.parametrize(
    ("record", "method", "expected"),
    [
        pytest.param(
            _record(10.0, 0.01),
            "derivative",
            'Try DQDV_COMPUTATION = "histogram"',
            id="charge lost",
        ),
        pytest.param(
            _record(10.0, 0.01),
            "histogram",
            "does not account for the cell's charge",
            id="histogram",
        ),
        pytest.param(
            _record(0.5, 0.2),
            "histogram",
            "places charge at voltages the cell did not visit",
            id="voltage",
        ),
    ],
)
def test_describe_reconstruction_cautions(
    record: quality.Reconstruction, method: str, expected: str
) -> None:
    """Lost charge or misplaced voltage each give their own caution, for the method in use."""
    assert expected in _flat(
        quality.describe_reconstruction([record], method=method, window=(3.0, 4.0))
    )


def test_describe_reconstruction_edges() -> None:
    """No reconstructions say so; one bin width says it is the same everywhere; without a window no share is given."""
    assert "not measured" in quality.describe_reconstruction(
        [], method="histogram", window=None
    )
    same = _flat(
        quality.describe_reconstruction(
            [_record(0.5, 0.01)], method="histogram", window=None, bin_widths=[5.0]
        )
    )
    assert "bin width 5 mV the same on every half-cycle" in same
    assert "of the window" not in same
