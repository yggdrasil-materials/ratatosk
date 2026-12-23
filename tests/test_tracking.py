"""Tests of the tracking stage, ``ratatosk.tracking``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ratatosk import (
    analyse,
    assessment,
    detect,
    integrity,
    peak_fitting,
    preprocess,
    tracking,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ratatosk import classes
    from ratatosk.signal import DqDvProfile

PROFILE: DqDvProfile = {
    "class": "broad",
    "iqr_fraction": 0.5,
    "plateau_fraction": 0.1,
    "description": "broad",
}
CYCLES = range(1, 13)


def _records() -> list[dict[str, object]]:
    """
    Build cycler records: twelve cycles delivering 100 mAh/g, fading 2 mAh/g a cycle from cycle 2, the last unfinished.

    Returns
    -------
    list[dict[str, object]]
        Two records per half-cycle.
    """
    rows: list[dict[str, object]] = []
    for cycle in CYCLES:
        delivered = 0.0 if cycle == CYCLES[-1] else 100.0 - 2.0 * max(cycle - 2, 0)
        rows += [
            {
                "Cycle": cycle,
                "Step": "Charge",
                "Charge_Capacity": 0.0,
                "Discharge_Capacity": np.nan,
            },
            {
                "Cycle": cycle,
                "Step": "Charge",
                "Charge_Capacity": 101.0,
                "Discharge_Capacity": np.nan,
            },
            {
                "Cycle": cycle,
                "Step": "Discharge",
                "Charge_Capacity": np.nan,
                "Discharge_Capacity": 0.0,
            },
            {
                "Cycle": cycle,
                "Step": "Discharge",
                "Charge_Capacity": np.nan,
                "Discharge_Capacity": delivered,
            },
        ]
    return rows


def _fit(cycle: int) -> dict[str, Any]:
    """
    Build one charge half-cycle's fit: a steady peak and one drifting 1 mV a cycle.

    Parameters
    ----------
    cycle : int
        Its cycle.

    Returns
    -------
    dict[str, Any]
        The fit result.
    """
    centres = [3.70, 4.00 + 0.001 * cycle]
    return {
        "key": (cycle, "Charge"),
        "success": True,
        "v_min": 3.5,
        "v_max": 4.2,
        "sigma_max": 0.1,
        "sigma_min": 0.001,
        "components": [
            {
                "peak_index": i,
                "centre": centre,
                "centre_stderr": 0.001,
                "sigma": 0.02,
                "amplitude_area": 5.0,
                "amplitude_stderr": 0.05,
                "area_in_window": 5.0,
                "fwhm": 0.047,
                "band_at_width_bound": False,
                "fraction_at_bound": False,
                "component_kind": "peak",
            }
            for i, centre in enumerate(centres)
        ],
    }


def _stages(
    fitted: bool = True,
) -> tuple[
    preprocess.PreprocessResult,
    integrity.IntegrityResult,
    detect.Detection,
    peak_fitting.FittingResult,
]:
    """
    Build the results of the stages before tracking.

    Parameters
    ----------
    fitted : bool
        Whether any half-cycle was fitted.

    Returns
    -------
    tuple[preprocess.PreprocessResult, integrity.IntegrityResult, detect.Detection, peak_fitting.FittingResult]
        Preprocessing, integrity, detection (referenced to cycle 2) and fitting.
    """
    preprocessed = preprocess.PreprocessResult(
        profile=PROFILE, params={}, overrides_ignored={}, window=(3.0, 4.2), signals={}
    )
    checked = integrity.IntegrityResult(
        report=pd.DataFrame(),
        band=lambda _c, _s: "clean",
        fit_limit=None,
        not_measurements=set(),
    )
    seeds = pd.DataFrame(
        {
            "voltage": [3.70, 4.00],
            "is_shoulder": [False, False],
            "is_truncated": [False, False],
        }
    )
    found = detect.Detection(
        name="cell",
        peaks={(c, "Charge"): seeds for c in CYCLES},
        reference_cycle=2,
        reference_peaks={"Charge": seeds.assign(peak_id=[1, 2])},
    )
    results = [_fit(c) for c in CYCLES] if fitted else []
    return (
        preprocessed,
        checked,
        found,
        peak_fitting.FittingResult(results=results, fitted=fitted),
    )


def test_cycle_table(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The cycle table has each cycle's delivered capacity and marks the unfinished last cycle incomplete."""
    table = tracking.cycle_table(make_dataset(_records()))
    assert table["Cycle"].tolist() == list(CYCLES)
    assert table["Discharge_mAh_g"].iloc[2] == pytest.approx(98.0)
    assert table["Incomplete"].tolist() == [False] * 11 + [True]


def test_rate_protocol(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Without a current column the rate cannot be read from the data."""
    protocol = tracking.rate_protocol(make_dataset(_records()))
    assert not protocol["available"]
    assert not protocol["is_variable"]


def test_tolerance_mv(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The tracking window is the default unless the operator set another."""
    dataset = make_dataset(_records())
    assert dataset.parameters is not None
    assert tracking.tolerance_mv(dataset) == dataset.parameters.tracking_tolerance_mv
    assert tracking.tolerance_mv(dataset) is analyse.TRACKING_TOLERANCE_MV
    dataset.parameters.tracking_tolerance_mv = 25.0
    assert tracking.tolerance_mv(dataset) == 25.0


def test_run(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """The component table, histories against the reference, the flags, pairs, attribution and coherence."""
    preprocessed, checked, found, fitted = _stages()
    assessed = assessment.AssessmentResult(
        fidelity={(c, "Charge"): 0.5 for c in CYCLES}
    )
    result = tracking.run(
        make_dataset(_records()), preprocessed, checked, found, fitted, assessed
    )
    assert len(result.parameters) == 2 * len(CYCLES)
    assert result.tracking.reference_cycle == 2
    assert result.tracking.summary["Charge_peak2"]["voltage_drift_mV"] == pytest.approx(
        8.0
    )
    assert result.retention_pct == pytest.approx(84.0 / 98.0 * 100.0)
    assert result.low_fidelity == ["Charge_peak1", "Charge_peak2"]
    assert result.tracking.capacity_retention_pct == result.retention_pct
    assert not result.area_growth
    assert not result.delta_v.pairs
    assert result.attribution["Charge"]["fidelity_withheld"].all()
    assert result.coherence["verdict"].tolist() == ["coherent", "coherent"]
    assert not result.rate_protocol["available"]
    for heading in (
        "[test.csv] : peak tracking",
        "[cell] : redox pairs",
        "capacity attribution",
        "fit coherence",
    ):
        assert heading in caplog.text


def test_run_not_fitted(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """Nothing was fitted: no components and no histories, and the cell's own retention is still measured."""
    preprocessed, checked, found, fitted = _stages(fitted=False)
    result = tracking.run(
        make_dataset(_records()),
        preprocessed,
        checked,
        found,
        fitted,
        assessment.AssessmentResult(),
    )
    assert result.parameters.empty
    assert result.tracking.tracked_df.empty
    assert result.tracking.reference_cycle == 2
    assert result.retention_pct == pytest.approx(84.0 / 98.0 * 100.0)
    assert not result.attribution
    assert result.coherence.empty
    assert "no fitted components" in caplog.text


def test_tables(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The fitted parameters with closure and fidelity per half-cycle, and every tracking table."""
    preprocessed, checked, found, fitted = _stages()
    assessed = assessment.AssessmentResult(
        intervals={(2, "Charge"): (0.9, 1.0)},
        fidelity={(c, "Charge"): 0.95 for c in CYCLES},
    )
    result = tracking.run(
        make_dataset(_records()),
        preprocessed,
        checked,
        found,
        fitted,
        assessed,
        verbose=False,
    )
    written = tracking.tables(result, assessed)
    assert list(written) == [
        "fitted_parameters",
        "tracked_peaks",
        "tracked_peaks_summary",
        "capacity_attribution_Charge",
        "fit_coherence",
    ]
    parameters = written["fitted_parameters"]
    measured = parameters["closure_interval_measured"]
    assert measured.sum() == 2
    assert parameters.loc[measured, "closure_interval_width"].tolist() == pytest.approx(
        [0.1, 0.1]
    )
    assert parameters.loc[~measured, "closure_interval_width"].isna().all()
    assert (parameters["integral_fidelity"] == 0.95).all()
    assert "closure_interval_width" not in result.parameters
    assert written["tracked_peaks_summary"]["peak"].tolist() == [
        "Charge_peak1",
        "Charge_peak2",
    ]


def test_tables_with_pairs(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The redox-pair table is written when there are couples."""
    preprocessed, checked, found, fitted = _stages()
    result = tracking.run(
        make_dataset(_records()),
        preprocessed,
        checked,
        found,
        fitted,
        assessment.AssessmentResult(),
        verbose=False,
    )
    result.delta_v.df = pd.DataFrame({"cycle": [2]})
    assert "delta_v" in tracking.tables(result, assessment.AssessmentResult())


def test_tables_not_fitted(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Nothing fitted gives no tables, as the notebook writes none."""
    preprocessed, checked, found, fitted = _stages(fitted=False)
    result = tracking.run(
        make_dataset(_records()),
        preprocessed,
        checked,
        found,
        fitted,
        assessment.AssessmentResult(),
        verbose=False,
    )
    assert not tracking.tables(result, assessment.AssessmentResult())
