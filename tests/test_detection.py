"""Tests of the peak-detection stage, ``ratatosk.detection``."""

from __future__ import annotations

from math import erf
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ratatosk import classes, detect, detection, integrity, preprocess, signal

if TYPE_CHECKING:
    from collections.abc import Callable


def _cell(
    make_dataset: Callable[..., classes.Dataset],
    n_cycles: int = 8,
    **kwargs: object,
) -> tuple[classes.Dataset, preprocess.PreprocessResult, integrity.IntegrityResult]:
    """
    Build a cell with one sharp step in capacity at 3.6 V on both half-cycles, and run the two stages before detection.

    Each half-cycle sweeps 3.0-4.2 V in 300 records a second apart. The charge passes 100 mAh/g; the discharge returns
    95 mAh/g in cycles 1 and 2 (formation) and 99.5 after, and the final discharge stops at 3.6 V mid-export.

    Parameters
    ----------
    make_dataset : Callable[..., classes.Dataset]
        The ``make_dataset`` fixture.
    n_cycles : int
        Number of cycles.
    **kwargs : object
        Passed on to ``Dataset``.

    Returns
    -------
    tuple[classes.Dataset, preprocess.PreprocessResult, integrity.IntegrityResult]
        The dataset and the results of the preprocessing and integrity stages.
    """
    rows: list[dict[str, object]] = []
    voltage = np.linspace(3.0, 4.2, 300)
    shape = np.array([0.5 * (1.0 + erf((v - 3.6) / 0.03)) for v in voltage])
    shape = 0.9 * shape + 0.1 * (voltage - 3.0) / 1.2
    for cycle in range(1, n_cycles + 1):
        q_out = 95.0 if cycle <= 2 else 99.5
        last = cycle == n_cycles
        for step, q in (("Charge", 100.0), ("Discharge", q_out)):
            sign = 1.0 if step == "Charge" else -1.0
            v = voltage if step == "Charge" else voltage[::-1]
            c = q * shape if step == "Charge" else q * (1.0 - shape[::-1])
            n = 150 if last and step == "Discharge" else v.size
            rows += [
                {
                    "Cycle": cycle,
                    "Step": step,
                    "Voltage": float(v[k]),
                    "Charge_Capacity": float(c[k]) if step == "Charge" else 0.0,
                    "Discharge_Capacity": float(c[k]) if step == "Discharge" else 0.0,
                    "dQ/dV": 0.0,
                    "Current(A)": 0.001 * sign,
                    "Time": float(k),
                }
                for k in range(n)
            ]
    dataset = make_dataset(rows, **kwargs)
    window = signal.voltage_window(dataset)
    profile = signal.classify_dqdv_profile(dataset.df)
    params = signal.auto_preprocess_params({"class": "broad"})
    params["dqdv_method"] = "histogram"
    signals = {
        key: signal.half_cycle_report(dataset, key[0], key[1], params, window=window)
        for key in dataset.half_cycle_keys()
    }
    preprocessed = preprocess.PreprocessResult(
        profile=profile,
        params=params,
        overrides_ignored={},
        window=window,
        signals=signals,
    )
    return dataset, preprocessed, integrity.run(dataset, signals, window)


def test_operator_overrides_defaults(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """With the default parameters, or none, the operator has overridden nothing."""
    dataset = make_dataset([{"Cycle": 1}])
    assert not detection.operator_overrides(dataset)
    dataset.parameters = None
    assert not detection.operator_overrides(dataset)


def test_operator_overrides_set(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Each detection setting the operator changed is reported under the notebook's name for it."""
    dataset = make_dataset(
        [{"Cycle": 1}],
        peak=classes.Peak(min_distance_mv=12, min_width_mvv=2, prominence_fraction=0.1),
        edge_exclusion_mv=20,
    )
    assert dataset.parameters is not None
    dataset.parameters.shoulder_detection = False
    dataset.parameters.reference_cycle = 5
    assert detection.operator_overrides(dataset) == {
        "peak_min_distance_mV": 12,
        "peak_prominence_fraction": 0.1,
        "peak_min_width_mV": 2,
        "edge_exclusion_mV": 20,
        "shoulder_detection": False,
        "reference_cycle": 5,
    }


def test_detect_spec() -> None:
    """The specification is the profile's, with any overrides applied; the reference cycle is not part of it."""
    spec = detection.detect_spec({"class": "sharp"}, {})
    assert (
        spec.as_dict() == detect.detect_spec_for_profile({"class": "sharp"}).as_dict()
    )
    spec = detection.detect_spec(
        {"class": "sharp"},
        {"peak_min_width_mV": 7, "shoulder_detection": False, "reference_cycle": 4},
    )
    assert spec.min_width_mV == 7.0
    assert spec.shoulder_detection is False
    assert spec.min_distance_mV == 30.0


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, None, id="not chosen"),
        pytest.param({"reference_cycle": 5}, 5, id="chosen"),
        pytest.param({"reference_cycle": "7"}, 7, id="as text"),
    ],
)
def test_reference_cycle(overrides: dict[str, object], expected: int | None) -> None:
    """The reference cycle is the operator's, read as a whole number, or None when they did not choose one."""
    assert detection.reference_cycle(overrides) == expected


def test_coulombic_efficiencies(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Each cycle's CE is measured, leaving out cycles with a half-cycle that is not a measurement."""
    dataset, _preprocessed, checked = _cell(make_dataset)
    efficiency = detection.coulombic_efficiencies(dataset, checked.not_measurements)
    assert checked.not_measurements == {(8, "Discharge")}
    assert sorted(efficiency) == list(range(1, 8))
    assert efficiency[1] == pytest.approx(95.0, rel=1e-3)
    assert efficiency[7] == pytest.approx(99.5, rel=1e-3)
    assert 8 in detection.coulombic_efficiencies(dataset, [])


def test_run(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """The stage detects every half-cycle with the profile's specification and chooses a reference cycle."""
    dataset, preprocessed, checked = _cell(make_dataset)
    result = detection.run(dataset, preprocessed, checked)
    found = result.detection
    assert found.name == str(dataset.name)
    assert not result.overrides
    assert result.efficiency == detection.coulombic_efficiencies(
        dataset, checked.not_measurements
    )
    assert (
        result.spec.as_dict()
        == detect.detect_spec_for_profile(preprocessed.profile).as_dict()
    )
    assert found.spec is result.spec
    assert set(found.peaks) == set(preprocessed.signals)
    assert found.reference_voltages("Charge") == pytest.approx([3.6], abs=0.02)
    assert found.reference_cycle >= 2
    assert "peak detection" in caplog.text


def test_run_explicit_reference(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """An explicit reference cycle is used and logged, and verbose off logs no detection summary."""
    dataset, preprocessed, checked = _cell(make_dataset)
    assert dataset.parameters is not None
    dataset.parameters.reference_cycle = 4
    result = detection.run(dataset, preprocessed, checked, verbose=False)
    assert result.overrides == {"reference_cycle": 4}
    assert result.detection.reference_cycle == 4
    assert result.detection.reference_reason.startswith("set explicitly")
    assert "detection overrides: reference_cycle=4" in caplog.text
    assert "peak detection" not in caplog.text
