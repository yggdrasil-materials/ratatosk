"""Tests of the run report."""

# pylint: disable=protected-access

import numpy as np
import pytest

from ratatosk import report


@pytest.mark.parametrize(
    ("grade", "mark"),
    [
        pytest.param({}, " |", id="coherent"),
        pytest.param({"questionable_only": True}, " † |", id="questionable"),
        pytest.param({"unaudited": True}, " ‡ |", id="not audited"),
    ],
)
def test_drift_rows(grade: dict[str, bool], mark: str) -> None:
    """A feature is marked by its audit, and one without a drift is left out."""
    feature = {"voltage": 1.55, "mean": 0.25, "sd": 0.05, "n": 3}
    material = {
        "composition": "LTO",
        "drift_charge_features": [feature | grade],
        "drift_discharge_features": [feature | {"mean": np.nan}],
    }
    rows = report._drift_rows(material)
    assert len(rows) == 1
    assert rows[0].startswith("| LTO | Charge | 1.550 | 0.25")
    assert rows[0].endswith(mark)


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [
        pytest.param(12.345, 0, "12", id="whole"),
        pytest.param(12.345, 2, "12.35", id="two decimals"),
        pytest.param(np.nan, 1, "—", id="missing"),
    ],
)
def test_number(value: float, decimals: int, expected: str) -> None:
    """A missing number is shown as a dash."""
    assert report._number(value, decimals) == expected
