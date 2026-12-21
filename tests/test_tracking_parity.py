"""Parity of peak tracking, redox pairing, capacity attribution and the coherence audit with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/tracking`` were produced by the notebook's own code; see the
``README.md`` there.

Every test here runs only with the ``e2e`` marker, because everything tracked comes from fits, which reproduce exactly only on a
machine whose arithmetic matches the one the notebook results were made on; see the ``README.md`` of the fitting
results. Numbers are compared as ``parity`` compares them. P3 fits 430 half-cycles first.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import pytest
from notebook_results import FITTED, keyed, plain, read_json, read_text, tracked
from parity import assert_close, assert_table_matches

if TYPE_CHECKING:
    import pandas as pd

STAGE = "tracking"

pytestmark = pytest.mark.e2e
TABLES = ["parameters.csv", "tracked.csv", "delta_v.csv", "coherence.csv"]


@cache
def _tables(name: str) -> dict[str, pd.DataFrame]:
    """
    Collect a test file's four tracking tables, by the file names of the notebook results.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    dict[str, pd.DataFrame]
        Each table, by file name.
    """
    result = tracked(name)
    frames = (
        result.parameters,
        result.tracking.tracked_df,
        result.delta_v.df,
        result.coherence,
    )
    return dict(zip(TABLES, frames, strict=True))


@cache
def _summary(name: str) -> dict[str, Any]:
    """
    Collect everything else the tracking stage found for a test file, as the notebook results were written.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    dict[str, Any]
        JSON-shaped values, keyed as in ``tracking.json``.
    """
    result = tracked(name)
    peaks, pairs = result.tracking, result.delta_v
    return plain(
        {
            "retention_pct": result.retention_pct,
            "low_fidelity": result.low_fidelity,
            "area_growth": result.area_growth,
            "tracking": {
                "summary": keyed(peaks.summary),
                "reference_cycle": peaks.reference_cycle,
                "ghost_peaks": peaks.ghost_peaks,
                "tolerance_mV": peaks.tolerance_mV,
                "capacity_retention_pct": peaks.capacity_retention_pct,
                "integral_fidelity": peaks.integral_fidelity,
                "summary_text": peaks.summary_text(),
                "reference_peaks": {
                    k: (
                        v["voltage"].tolist()
                        if hasattr(v, "columns") and "voltage" in v
                        else repr(v)
                    )
                    for k, v in peaks.reference_peaks.items()
                },
            },
            "delta_v": {
                "pairs": pairs.pairs,
                "changes": pairs.changes,
                "windows": pairs.windows,
                "summary_text": pairs.summary_text(),
            },
            "attribution": keyed(result.attribution),
        }
    )


@pytest.mark.parametrize("name", FITTED)
@pytest.mark.parametrize("table", TABLES)
def test_tables(name: str, table: str) -> None:
    """The component, tracked-peak, redox-pair and coherence tables match the notebook's Cell 11."""
    assert_table_matches(_tables(name)[table], read_text(STAGE, name, table))


@pytest.mark.parametrize("name", FITTED)
@pytest.mark.parametrize(
    "part",
    [
        "retention_pct",
        "low_fidelity",
        "area_growth",
        "tracking",
        "delta_v",
        "attribution",
    ],
)
def test_summary(name: str, part: str) -> None:
    """The retention, flags, tracking summary, redox pairs and attribution match the notebook's."""
    notebook = read_json(STAGE, name, "tracking.json")[part]
    assert_close(_summary(name)[part], notebook, part)
