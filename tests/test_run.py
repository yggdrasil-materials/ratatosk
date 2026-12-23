"""Tests of the run folder and its records."""

# pylint: disable=protected-access

from __future__ import annotations

import pytest

from ratatosk import run


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, "", id="missing"),
        pytest.param(0.123456, "0.1235", id="float"),
        pytest.param(12, "12", id="integer"),
        pytest.param("LTO", "LTO", id="text"),
    ],
)
def test_record_line(value: object, expected: str) -> None:
    """Each value of the dataset record starts in the same column."""
    assert run._record_line("Cell", value) == f"{'Cell':<30} {expected}\n"
