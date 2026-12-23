"""Tests of the shared settings and helpers of the dQ/dV figures."""

# pylint: disable=protected-access

import numpy as np
import pandas as pd
import pytest

from ratatosk import plots


def test_set_figure_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A size that is not given is left as it was."""
    monkeypatch.setattr(plots.FIGURE_SIZE, "width", 6.73)
    monkeypatch.setattr(plots.FIGURE_SIZE, "height", 5.0)
    plots.set_figure_size(height_inches=3)
    assert pytest.approx(6.73) == plots.FIGURE_SIZE.width
    assert pytest.approx(3.0) == plots.FIGURE_SIZE.height


def test_height_on_curve() -> None:
    """A marker sits on the drawn curve, between its points if need be."""
    peaks = pd.DataFrame({"voltage": [1.0, 1.5]})
    heights = plots._height_on_curve(
        np.array([0.0, 1.0, 2.0]), np.array([0.0, 4.0, 6.0]), peaks
    )
    np.testing.assert_allclose(heights, [4.0, 5.0])
