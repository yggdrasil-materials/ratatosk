"""Tests of the shared helpers of the cycling figures."""

# pylint: disable=protected-access

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from drawing import image_comparison, record_figures

from ratatosk import cycling, style

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure


@cycling._honours_verbose
def _speak(word: str, *, loud: bool = False) -> str:
    """Log a word as the name of a saved file and return it."""
    said = word.upper() if loud else word
    style.saved(said)
    return said


@pytest.mark.parametrize(
    ("verbose", "messages"),
    [
        pytest.param(True, 1, id="verbose"),
        pytest.param(False, 0, id="quiet"),
    ],
)
def test_honours_verbose(
    verbose: bool, messages: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Quietening a function hides its messages and leaves its result alone."""
    assert _speak("hello", loud=True, verbose=verbose) == "HELLO"
    assert len(caplog.messages) == messages


def test_honours_verbose_after_an_error(caplog: pytest.LogCaptureFixture) -> None:
    """Messages return once a quietened function has failed."""
    with pytest.raises(AttributeError):
        _speak(None, loud=True, verbose=False)
    style.saved("figure.png")
    assert "figure.png" in caplog.text


def test_honours_verbose_signature() -> None:
    """The argument the wrapper adds is in the signature that help shows."""
    assert str(inspect.signature(cycling.cycle_life)).endswith("verbose=True)")


@pytest.mark.parametrize(
    ("formats", "requested", "expected"),
    [
        pytest.param(["svg", "svg"], None, "svg", id="datasets agree"),
        pytest.param(["svg", "png"], None, "png", id="datasets differ"),
        pytest.param([], None, "png", id="no datasets"),
        pytest.param(["svg", "svg"], "pdf", "pdf", id="requested"),
    ],
)
def test_run_image_format(
    formats: list[str], requested: str | None, expected: str
) -> None:
    """A run-wide figure takes the requested format, or the one all datasets share."""
    parameters = {
        str(index): {"file_format": file_format}
        for index, file_format in enumerate(formats)
    }
    assert cycling._run_image_format(parameters, requested) == expected


def _record(currents_ma: list[float]) -> pd.DataFrame:
    """
    Make the record of a cell that delivers less at a higher current and fades by 1 mAh/g per cycle.

    Parameters
    ----------
    currents_ma : list[float]
        Current of each cycle, in mA.

    Returns
    -------
    pd.DataFrame
        The record, with 20 points in each half-cycle.
    """
    share = np.linspace(0.0, 1.0, 20)
    rows = []
    for cycle, current in enumerate(currents_ma, start=1):
        capacity = 160.0 - 20.0 * current - cycle
        for step, voltage in (("Charge", 3.0 + share), ("Discharge", 3.9 - share)):
            rows.append(
                pd.DataFrame(
                    {
                        "Cycle": cycle,
                        "Step": step,
                        "Voltage": voltage,
                        "Current(mA)": current if step == "Charge" else -current,
                        "Charge_Capacity": capacity * share if step == "Charge" else 0,
                        "Discharge_Capacity": (
                            0.98 * capacity * share if step == "Discharge" else 0
                        ),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize(
    "file_name", ["rate_capability.png", "rate_capability_cycling.png"]
)
@image_comparison
def test_rate_capability(file_name: str, tmp_path: Path) -> Figure:
    """Capacity is drawn by rate, and against cycle number, for a cell cycled at three rates."""
    records = {"cell": _record([0.16] * 4 + [0.8] * 4 + [1.6] * 4 + [0.16] * 4)}
    # 10 mg at 160 mAh/g, so 1.6 mA is 1C.
    settings = {"active_material_mass_mg": 10.0, "theoretical_capacity_mAh_g": 160.0}
    protocol = cycling.rate_protocol(records["cell"], settings)
    parameters = {"cell": settings | {"rate_protocol": protocol}}
    figures = record_figures(
        cycling.rate_capability,
        records,
        parameters,
        save_location=tmp_path,
        all_cycle_tables=cycling.cycling_summary(records, parameters),
    )
    assert len(figures) == 2
    return figures[file_name]


@image_comparison
def test_fade_rate_rolling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Figure:
    """A record longer than the rolling window has its loss drawn over that window."""
    monkeypatch.setattr(cycling, "ROLLING_WINDOW", 10)
    records, parameters = {"cell": _record([0.16] * 30)}, {"cell": {}}
    figures = record_figures(
        cycling.fade_rate,
        records,
        parameters,
        save_location=tmp_path,
        all_cycle_tables=cycling.cycling_summary(records, parameters),
    )
    return figures["capacity_loss_per_10_cycles.png"]
