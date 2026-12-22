"""Parity of dQ/dV preprocessing with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/preprocess`` were produced by the notebook's own code; see the
``README.md`` there. Every half-cycle of the MNC111 test file is compared on both dQ/dV paths.

The smoothed curves, and the reconstruction calculated from them, are compared to within ``ABSOLUTE_TOLERANCE`` because
the BLAS/LAPACK routines behind the smoothing round differently from one CPU to another. Everything else is compared
exactly.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ratatosk import classes, io, preprocess, signal

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "preprocess"
MNC111 = (
    BASE_DIR / "tests" / "resources" / "xls" / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx"
)
METHODS = ("histogram", "derivative")
ARRAY_FIELDS = ("voltage", "dqdv_raw", "dqdv", "occupancy")
SKIPPED_FIELDS = ("reversals", "has_rebin_at_phase")
RELATIVE_TOLERANCE = 0
ABSOLUTE_TOLERANCE = 1e-9


@pytest.fixture(scope="module", name="notebook_results")
def fixture_notebook_results() -> dict[str, Any]:
    """The notebook's summary of profile, parameters, window and per half-cycle scalars."""
    return json.loads((NOTEBOOK_RESULTS / "summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module", name="notebook_arrays")
def fixture_notebook_arrays() -> dict[str, dict[str, np.ndarray]]:
    """The notebook's per half-cycle arrays, keyed by method then ``cycle|step|field``."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for method in METHODS:
        with np.load(NOTEBOOK_RESULTS / f"preprocess_{method}.npz") as arrays:
            out[method] = {key.split("|", 1)[1]: arrays[key] for key in arrays.files}
    return out


@pytest.fixture(scope="module", name="mnc111_dataset")
def fixture_mnc111_dataset() -> classes.Dataset:
    """The MNC111 test file loaded as a ``Dataset``."""
    dataset = io.load_data(MNC111, classes.Parameters())
    assert dataset is not None
    return dataset


@pytest.fixture(scope="module", name="mnc111_signals")
def fixture_mnc111_signals(
    mnc111_dataset: classes.Dataset,
) -> dict[str, dict[tuple[int, str], signal.HalfCycleSignal]]:
    """Every half-cycle's signal, per method, computed by the package."""
    profile = signal.classify_dqdv_profile(mnc111_dataset.df, filename="mnc111")
    auto = signal.auto_preprocess_params(profile)
    window = signal.voltage_window(mnc111_dataset)
    return {
        method: {
            key: signal.half_cycle_report(
                mnc111_dataset,
                key[0],
                key[1],
                {**auto, "dqdv_method": method},
                window=window,
            )
            for key in mnc111_dataset._half_cycle_keys_fn()  # pylint: disable=protected-access
        }
        for method in METHODS
    }


def _same(mine: object, theirs: object) -> bool:
    """Equality that treats two NaNs as equal."""
    if (
        isinstance(mine, float)
        and isinstance(theirs, float)
        and np.isnan(mine)
        and np.isnan(theirs)
    ):
        return True
    return mine == theirs


def test_profile(
    mnc111_dataset: classes.Dataset, notebook_results: dict[str, Any]
) -> None:
    """The profile classification matches the notebook."""
    assert (
        signal.classify_dqdv_profile(mnc111_dataset.df, filename="mnc111")
        == notebook_results["profile"]
    )


def test_auto_preprocess_params(
    mnc111_dataset: classes.Dataset, notebook_results: dict[str, Any]
) -> None:
    """The automatically chosen preprocessing parameters match the notebook."""
    auto = signal.auto_preprocess_params(
        signal.classify_dqdv_profile(mnc111_dataset.df, filename="mnc111")
    )
    assert auto.keys() == notebook_results["auto_params"].keys()
    assert all(
        _same(value, notebook_results["auto_params"][key])
        for key, value in auto.items()
    )


def test_voltage_window(
    mnc111_dataset: classes.Dataset, notebook_results: dict[str, Any]
) -> None:
    """The dataset-wide voltage window matches the notebook."""
    assert list(signal.voltage_window(mnc111_dataset)) == notebook_results["window"]


@pytest.mark.parametrize("method", METHODS)
def test_half_cycle_keys(
    method: str,
    mnc111_signals: dict[str, dict[tuple[int, str], signal.HalfCycleSignal]],
    notebook_results: dict[str, Any],
) -> None:
    """The same half-cycles are found, in the same order."""
    assert [f"{c}|{s}" for c, s in mnc111_signals[method]] == list(
        notebook_results["paths"][method]["signals"]
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("field", ARRAY_FIELDS)
def test_half_cycle_arrays(
    method: str,
    field: str,
    mnc111_signals: dict[str, dict[tuple[int, str], signal.HalfCycleSignal]],
    notebook_arrays: dict[str, dict[str, np.ndarray]],
) -> None:
    """Every curve array matches the notebook's to within ``ABSOLUTE_TOLERANCE``."""
    for (cycle, step), sig in mnc111_signals[method].items():
        expected = notebook_arrays[method][f"{cycle}|{step}|{field}"]
        np.testing.assert_allclose(
            np.asarray(getattr(sig, field), float),
            expected,
            err_msg=f"{cycle} {step}",
            rtol=RELATIVE_TOLERANCE,
            atol=ABSOLUTE_TOLERANCE,
        )


@pytest.mark.parametrize("method", METHODS)
def test_half_cycle_scalars(
    method: str,
    mnc111_signals: dict[str, dict[tuple[int, str], signal.HalfCycleSignal]],
    notebook_results: dict[str, Any],
) -> None:
    """Every scalar field of every ``HalfCycleSignal`` matches the notebook's."""
    for (cycle, step), sig in mnc111_signals[method].items():
        expected = notebook_results["paths"][method]["signals"][f"{cycle}|{step}"]
        for name, value in expected.items():
            if name in SKIPPED_FIELDS:
                continue
            assert _same(getattr(sig, name), value), f"{cycle} {step} {name}"
        assert (sig.rebin_at_phase is not None) == expected["has_rebin_at_phase"]


@pytest.mark.parametrize("method", METHODS)
def test_half_cycle_reversals(
    method: str,
    mnc111_signals: dict[str, dict[tuple[int, str], signal.HalfCycleSignal]],
    notebook_results: dict[str, Any],
) -> None:
    """Every reversal inventoried matches the notebook's."""
    for (cycle, step), sig in mnc111_signals[method].items():
        expected = notebook_results["paths"][method]["signals"][f"{cycle}|{step}"][
            "reversals"
        ]
        mine = [dataclasses.asdict(r) for r in sig.reversals]
        assert json.dumps(mine) == json.dumps(expected), f"{cycle} {step}"


@pytest.mark.parametrize("method", METHODS)
def test_preprocess_stage(
    method: str,
    notebook_results: dict[str, Any],
    notebook_arrays: dict[str, dict[str, np.ndarray]],
) -> None:
    """The preprocessing stage, run on a freshly loaded Dataset, reproduces the notebook's Cell 4."""
    dataset = io.load_data(MNC111, classes.Parameters())
    assert dataset is not None
    dataset.dqdv.computation = method
    result = preprocess.run(dataset)
    assert result.profile == notebook_results["profile"]
    assert list(result.window) == notebook_results["window"]
    assert [f"{c}|{s}" for c, s in result.signals] == list(
        notebook_results["paths"][method]["signals"]
    )
    for (cycle, step), sig in result.signals.items():
        for field in ARRAY_FIELDS:
            expected = notebook_arrays[method][f"{cycle}|{step}|{field}"]
            np.testing.assert_allclose(
                np.asarray(getattr(sig, field), float),
                expected,
                rtol=RELATIVE_TOLERANCE,
                atol=ABSOLUTE_TOLERANCE,
            )
    expected_reconstruction = notebook_results["paths"][method]["reconstruction"]
    assert len(result.reconstruction) == len(expected_reconstruction)
    for mine, theirs in zip(
        result.reconstruction, expected_reconstruction, strict=True
    ):
        assert mine.keys() == theirs.keys() - {"key"}
        for name, value in mine.items():
            assert float(value) == pytest.approx(
                theirs[name],
                rel=RELATIVE_TOLERANCE,
                abs=ABSOLUTE_TOLERANCE,
                nan_ok=True,
            ), f"{theirs['key']} {name}"
    assert not result.trims
