"""Parity of the multi-peak fitting with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/fitting`` were produced by the notebook's own code; see the
``README.md`` there. Checked for each test file: the resolvability verdict of the reference cycle, the dataset's band
regions, the calibrated peak shape, the fit specification of every half-cycle, and every fit result, field by field.
P3 fits 430 half-cycles and takes about ten minutes, so it runs only with the ``e2e`` marker.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest

from ratatosk import classes, detection, fitting, integrity, io, preprocess, quality

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "fitting"
XLS = BASE_DIR / "tests" / "resources" / "xls"
CELLS = {
    "mnc111": (XLS / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 278.0),
    "p3": (XLS / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx", 160.0),
}
PARAMS = [pytest.param("mnc111"), pytest.param("p3", marks=pytest.mark.e2e)]


def _plain(value: Any) -> Any:
    """
    Convert a value to what JSON would make of it, as the notebook results were written.

    Parameters
    ----------
    value : Any
        Any value in a fit result or specification.

    Returns
    -------
    Any
        The value after a JSON round trip, with the same conversions the generator used.
    """

    def default(o: object) -> object:
        """
        Convert what JSON cannot write.

        Parameters
        ----------
        o : object
            The value.

        Returns
        -------
        object
            Its JSON-writable form.
        """
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient="list")
        if isinstance(o, (tuple, set)):
            return list(o)
        return repr(o)

    return json.loads(json.dumps(value, default=default, sort_keys=True))


class Fitted(NamedTuple):
    """One test file taken through Cell 9 by the package."""

    resolvability: dict[str, Any]
    band_set: dict[str, Any]
    shape: dict[str, Any]
    specs: dict[str, Any]
    results: list[dict[str, Any]]


def _fit(name: str) -> Fitted:
    """
    Take a test file through the stages before fitting, then fit it as Cell 9 does.

    Parameters
    ----------
    name : str
        The test file, a key of ``CELLS``.

    Returns
    -------
    Fitted
        Everything Cell 9 produces.
    """
    path, theoretical = CELLS[name]
    parameters = classes.Parameters()
    parameters.theoretical_capacity.mah_g = theoretical
    dataset = io.load_data(path, parameters)
    assert dataset is not None
    preprocessed = preprocess.run(dataset)
    checked = integrity.run(dataset, preprocessed.signals, preprocessed.window)
    found = detection.run(dataset, preprocessed, checked, verbose=False).detection
    profile = preprocessed.profile
    signals = preprocessed.signals
    ref_jobs, n_sh, n_pk = [], 0, 0
    for step in ("Charge", "Discharge"):
        key = (found.reference_cycle, step)
        sig, peaks = signals.get(key), found.peaks.get(key)
        if sig is None or sig.voltage.size == 0 or peaks is None or peaks.empty:
            continue
        n_pk += len(peaks)
        n_sh += int(peaks["is_shoulder"].fillna(False).sum())
        ref_jobs.append(
            (sig.voltage, sig.dqdv, fitting.spec_for_profile(peaks, profile), key)
        )
    resolvability = quality.assess_resolvability(
        ref_jobs,
        shoulder_fraction=(n_sh / n_pk) if n_pk else None,
        n_primaries=(n_pk - n_sh) if n_pk else None,
        n_components=(n_pk // max(len(ref_jobs), 1)) if n_pk else None,
        verbose=False,
    )
    resolvability = quality.reconcile_mechanisms(
        {name: resolvability}, {name: name}, verbose=False
    )[name]
    model = resolvability.get("model") or {}

    def jobs_for(skip: set[tuple[int, str]]) -> list[Any]:
        """
        Build the fit jobs, as Cell 9 does.

        Parameters
        ----------
        skip : set[tuple[int, str]]
            Half-cycles to leave out.

        Returns
        -------
        list[Any]
            ``(voltage, dqdv, spec, key)`` for each half-cycle to fit.
        """
        jobs = []
        for key in sorted(signals):
            sig, peaks = signals[key], found.peaks.get(key)
            if sig.voltage.size == 0 or peaks is None or peaks.empty:
                continue
            if checked.fit_limit is not None and key[0] > checked.fit_limit:
                continue
            if key in skip:
                continue
            spec = fitting.spec_for_profile(
                peaks,
                profile,
                band_ceiling_span_fraction=model.get("band_ceiling_span_fraction", 0.0),
                primaries_only=bool(model.get("primaries_only", False)),
            )
            jobs.append((sig.voltage, sig.dqdv, spec, key))
        return jobs

    band_set = fitting.band_regions(jobs_for(set()), verbose=False)
    band_set = fitting.reconcile_band_sets(
        {name: band_set}, {name: name}, verbose=False
    )[name]
    jobs = jobs_for(checked.not_measurements)
    if any(band_set.values()):
        jobs = [
            (
                v,
                y,
                sp.replace(
                    band_seeds=[
                        (r["centre"], r["span_mV"]) for r in band_set.get(str(k[1]), [])
                    ]
                ),
                k,
            )
            for (v, y, sp, k) in jobs
        ]
    shape = fitting.calibrate_shape(jobs, verbose=False)
    jobs = [
        (
            v,
            y,
            sp.replace(fraction=shape["fraction"], sigma_ratio=shape["sigma_ratio"]),
            k,
        )
        for (v, y, sp, k) in jobs
    ]
    results = fitting.fit_many(jobs, verbose=False, label="fitting")
    fitting.release_workers()
    specs = {
        f"{k[0]}|{k[1]}": {s: getattr(sp, s) for s in type(sp).__slots__}
        for (_, _, sp, k) in jobs
    }
    return Fitted(
        _plain(resolvability),
        _plain(band_set),
        _plain(shape),
        _plain(specs),
        [_plain({k: v for k, v in r.items() if k != "seconds"}) for r in results],
    )


@pytest.fixture(scope="module", name="fitted")
def fixture_fitted() -> dict[str, Fitted]:
    """Each test file fitted on first use."""
    return {}


def _get(fitted: dict[str, Fitted], name: str) -> Fitted:
    """
    Fit a test file once per module.

    Parameters
    ----------
    fitted : dict[str, Fitted]
        The module's cache.
    name : str
        The test file.

    Returns
    -------
    Fitted
        Its fit.
    """
    if name not in fitted:
        fitted[name] = _fit(name)
    return fitted[name]


def _notebook(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Read a test file's notebook results.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    tuple[dict[str, Any], list[dict[str, Any]]]
        The summary and the fit results.
    """
    summary = json.loads(
        (NOTEBOOK_RESULTS / name / "fitting.json").read_text(encoding="utf-8")
    )
    with gzip.open(
        NOTEBOOK_RESULTS / name / "fit_results.json.gz", "rt", encoding="utf-8"
    ) as handle:
        results = json.load(handle)
    return summary, results


@pytest.mark.parametrize("name", PARAMS)
def test_resolvability(name: str, fitted: dict[str, Fitted]) -> None:
    assert _get(fitted, name).resolvability == _notebook(name)[0]["resolvability"]


@pytest.mark.parametrize("name", PARAMS)
def test_band_set(name: str, fitted: dict[str, Fitted]) -> None:
    assert _get(fitted, name).band_set == _notebook(name)[0]["band_sets"]


@pytest.mark.parametrize("name", PARAMS)
def test_shape(name: str, fitted: dict[str, Fitted]) -> None:
    assert _get(fitted, name).shape == _notebook(name)[0]["shape"]


@pytest.mark.parametrize("name", PARAMS)
def test_specs(name: str, fitted: dict[str, Fitted]) -> None:
    assert _get(fitted, name).specs == _notebook(name)[0]["specs"]


@pytest.mark.parametrize("name", PARAMS)
def test_fit_results(name: str, fitted: dict[str, Fitted]) -> None:
    ours, theirs = _get(fitted, name).results, _notebook(name)[1]
    assert [r["key"] for r in ours] == [r["key"] for r in theirs]
    for mine, notebook in zip(ours, theirs, strict=True):
        assert mine == notebook, mine["key"]
