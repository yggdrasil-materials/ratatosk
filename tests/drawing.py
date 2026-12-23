"""What the image tests share: how a figure is caught as it is saved, and how it is compared."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from collections.abc import Callable

STYLE = "default"
"""Matplotlib's own style and font, so that a machine's settings do not change the images."""

image_comparison = pytest.mark.mpl_image_compare(
    style=STYLE, savefig_kwargs={"dpi": 60}
)
"""Compare the figure that a test returns with its image."""


def record_figures(
    draw: Callable[..., object], *args: Any, **kwargs: Any
) -> dict[str, Figure]:
    """
    Call a function that saves figures, and keep the figures in place of the files.

    Parameters
    ----------
    draw : Callable[..., object]
        The function.
    *args : Any
        Its arguments.
    **kwargs : Any
        Its keyword arguments.

    Returns
    -------
    dict[str, Figure]
        Each figure, by the file name it would have been saved under.
    """
    figures: dict[str, Figure] = {}

    def keep(figure: Figure, path: str | Path, **_: Any) -> None:
        """
        Keep a figure.

        Parameters
        ----------
        figure : Figure
            The figure.
        path : str | Path
            Where it was to be saved.
        **_ : Any
            How it was to be saved.
        """
        figures[Path(path).name] = figure

    with (
        pytest.MonkeyPatch.context() as patch,
        plt.style.context(STYLE, after_reset=True),
    ):
        patch.setattr(Figure, "savefig", keep)
        draw(*args, **kwargs)
    return figures
