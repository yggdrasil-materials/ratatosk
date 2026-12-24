"""Tests of the shared settings and helpers of the dQ/dV figures."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ratatosk import plots

if TYPE_CHECKING:
    from pathlib import Path


def test_set_figure_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A size that is not given is left as it was."""
    monkeypatch.setattr(plots.FIGURE_SIZE, "width", 6.73)
    monkeypatch.setattr(plots.FIGURE_SIZE, "height", 5.0)
    plots.set_figure_size(height_inches=3)
    assert pytest.approx(6.73) == plots.FIGURE_SIZE.width
    assert pytest.approx(3.0) == plots.FIGURE_SIZE.height


@pytest.mark.parametrize("interactive", [True, False])
def test_finish_figure(interactive: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A figure is shown only in an interactive session, and is closed in either."""
    shown = []
    monkeypatch.setattr(plt, "isinteractive", lambda: interactive)
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.get_fignums()))
    figure = plt.figure()
    plots.finish_figure(figure)
    assert shown == ([[figure.number]] if interactive else [])
    assert not plt.fignum_exists(figure.number)


def test_height_on_curve() -> None:
    """A marker sits on the drawn curve, between its points if need be."""
    peaks = pd.DataFrame({"voltage": [1.0, 1.5]})
    heights = plots._height_on_curve(
        np.array([0.0, 1.0, 2.0]), np.array([0.0, 4.0, 6.0]), peaks
    )
    np.testing.assert_allclose(heights, [4.0, 5.0])


@pytest.mark.parametrize(
    ("key_cycles", "expected"),
    [
        pytest.param([1], [1, 2, 3, 4], id="worst fit added"),
        pytest.param([1, 3], [1, 2, 3, 4, 5], id="worst fit already shown"),
        pytest.param([1, 99], [1, 2, 3, 4], id="cycle without data"),
    ],
)
def test_cycles_to_check(key_cycles: list[int], expected: list[int]) -> None:
    """The reference, the worst unseen fit and a failed one join the key cycles."""
    fit_summary = pd.DataFrame(
        {
            "cycle": [1, 2, 3, 4, 5],
            "step": "Charge",
            "success": [True, True, True, False, True],
            "r_squared": [0.99, 0.98, 0.50, np.nan, 0.90],
        }
    )
    shown = plots._cycles_to_check(fit_summary, key_cycles, {1, 2, 3, 4, 5}, 2)
    assert shown == expected


@pytest.mark.parametrize(
    ("column", "values", "errors", "lower", "upper", "clipped"),
    [
        pytest.param(
            "centre",
            [3.0, 3.1],
            {"centre_stderr": [0.01, 5.0]},
            [2.99, 3.08],
            [3.01, 3.12],
            1,
            id="centre clipped at 20 mV",
        ),
        pytest.param(
            "amplitude_area",
            [2.0, 4.0],
            {"amplitude_stderr": [0.5, 9.0]},
            [1.5, 1.0],
            [2.5, 7.0],
            0,
            id="area clipped at the median area",
        ),
        pytest.param(
            "fwhm",
            [0.02, 0.004],
            {"sigma_stderr": [0.002, 0.003]},
            [0.016, 0.0],
            [0.024, 0.010],
            0,
            id="width is not negative",
        ),
        pytest.param(
            "fwhm",
            [0.02, 0.02],
            {"sigma_stderr": [0.002, 0.003], "sigma_r_stderr": [0.001, np.nan]},
            [0.017, 0.017],
            [0.023, 0.023],
            0,
            id="split widths are added",
        ),
    ],
)
def test_stderr_band(
    column: str,
    values: list[float],
    errors: dict[str, list[float]],
    lower: list[float],
    upper: list[float],
    clipped: int,
) -> None:
    """The band is one standard error wide, within the limits set for display."""
    peak = pd.DataFrame({column: values, **errors})
    assert plots._has_stderr(peak, column)
    result = plots._stderr_band(peak, column)
    np.testing.assert_allclose(result[0], lower, atol=1e-12)
    np.testing.assert_allclose(result[1], upper, atol=1e-12)
    assert result[2] == clipped


@pytest.mark.parametrize(
    ("datasets", "expected"),
    [
        pytest.param(["cell_a"], "cycle_life.png", id="one dataset"),
        pytest.param(
            ["cell_a", "cell_b"], "cell_a/cycle_life.png", id="several datasets"
        ),
    ],
)
def test_output_path(datasets: list[str], expected: str, tmp_path: Path) -> None:
    """A file is not named after its dataset, and datasets drawn together do not overwrite each other."""
    path = plots.output_path(tmp_path / "new", "cycle_life.png", "cell_a", datasets)
    assert path == tmp_path / "new" / expected
    assert path.parent.is_dir()
