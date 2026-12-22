"""
Comparisons the notebook parity tests share.

A notebook result is matched to within ``ABSOLUTE_TOLERANCE`` for numbers, because the BLAS/LAPACK routines and SIMD
loops behind them round differently from one CPU to another, and exactly for everything else. Tables are compared as
values read from CSV rather than as CSV text, which also keeps Windows line endings out of the comparison.
"""

from __future__ import annotations

import io as _io
import math
from collections.abc import Mapping
from typing import Any

import pandas as pd

RELATIVE_TOLERANCE = 0
ABSOLUTE_TOLERANCE = 1e-9


def assert_table_matches(frame: pd.DataFrame, notebook_csv: str) -> None:
    """
    Check a table against the notebook's CSV of it.

    Parameters
    ----------
    frame : pd.DataFrame
        The package's table.
    notebook_csv : str
        The text of the notebook's CSV.
    """
    ours = pd.read_csv(_io.StringIO(frame.to_csv(index=False)))
    notebook = pd.read_csv(_io.StringIO(notebook_csv))
    pd.testing.assert_frame_equal(
        ours,
        notebook,
        check_exact=False,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE,
    )


def assert_close(ours: Any, notebook: Any, where: str = "") -> None:
    """
    Check a JSON-shaped value against the notebook's, numbers to within ``ABSOLUTE_TOLERANCE``.

    Parameters
    ----------
    ours : Any
        The package's value, as JSON would read it.
    notebook : Any
        The notebook's value.
    where : str
        Where in the value this is, for the message.

    Raises
    ------
    AssertionError
        At the first place the two differ, naming it.
    """
    if isinstance(notebook, Mapping):
        assert isinstance(ours, Mapping), f"{where}: {ours!r} is not a mapping"
        differ = sorted(set(ours) ^ set(notebook), key=str)
        assert not differ, f"{where}: keys differ by {differ}"
        for key, value in notebook.items():
            assert_close(ours[key], value, f"{where}/{key}")
    elif isinstance(notebook, list):
        assert isinstance(ours, list), f"{where}: {ours!r} is not a list"
        same_length = len(ours) == len(notebook)
        assert same_length, f"{where}: {len(ours)} items, not {len(notebook)}"
        for i, (mine, theirs) in enumerate(zip(ours, notebook, strict=True)):
            assert_close(mine, theirs, f"{where}[{i}]")
    elif (
        isinstance(notebook, float)
        and isinstance(ours, (int, float))
        and not isinstance(ours, bool)
    ):
        if math.isnan(notebook):
            assert math.isnan(ours), f"{where}: {ours!r}, not NaN"
        else:
            close = math.isclose(
                ours, notebook, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE
            )
            assert close, f"{where}: {ours!r}, not {notebook!r}"
    else:
        assert ours == notebook, f"{where}: {ours!r}, not {notebook!r}"
