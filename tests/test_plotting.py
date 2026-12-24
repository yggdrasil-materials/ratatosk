"""
Tests of the plotting stage.

Every figure the stage draws for the MNC111 test file is compared with its image in ``tests/resources/images`` by
``pytest-mpl``. The fitted figures are drawn from the fits recorded in the notebook results, because a new fit differs a
little from one machine to the next. When a figure is meant to change, draw the images again with::

    pytest tests/test_plotting.py tests/test_cycling.py -W "ignore:Ignoring --mpl" \\
        --mpl-generate-path=tests/resources/images

and look at each one that changed before committing it.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import pytest
from drawing import image_comparison, record_figures
from notebook_results import (
    checked,
    detected,
    loaded,
    preprocessed,
    recorded_fits,
    recorded_tracking,
)

from ratatosk import peak_fitting, plotting, tracking

if TYPE_CHECKING:
    from matplotlib.figure import Figure

CELL = "mnc111"
CYCLING = [
    "average_discharge_voltage_vs_cycle",
    "capacity_change_per_cycle",
    "capacity_fade_percentage",
    "capacity_retention_vs_cycle",
    "cycle_life",
    "energy_efficiency",
    "energy_per_active_mass_vs_cycle",
    "energy_per_area_vs_cycle",
    "energy_per_electrode_mass_vs_cycle",
    "full_voltage_profile",
    "key_cycles_voltage_profile",
    "power_per_active_mass_vs_cycle",
    "power_per_area_vs_cycle",
    "power_per_electrode_mass_vs_cycle",
    "ragone_active_basis",
]
DQDV = [
    "dQdV_all_cycles",
    "dQdV_heatmap_Charge",
    "dQdV_heatmap_Charge_plain",
    "dQdV_heatmap_Discharge",
    "dQdV_heatmap_Discharge_plain",
    "dQdV_key_cycles",
    "dQdV_key_cycles_split",
    "dQdV_waterfall_Charge",
    "dQdV_waterfall_Discharge",
    "preprocessing_qc",
]
PEAKS = ["detected_peaks"]
FITTED = [
    "capacity_attribution_Charge",
    "capacity_attribution_Discharge",
    "delta_v",
    "peak_fits",
    "peak_trends_Charge",
    "peak_trends_Discharge",
]


def _run(output_dir: Path, *, fitted: bool) -> None:
    """
    Run the plotting stage on the test file.

    Parameters
    ----------
    output_dir : Path
        Directory to save to.
    fitted : bool
        Whether the peaks were fitted.
    """
    plotting.run(
        loaded(CELL),
        preprocessed(CELL),
        checked(CELL),
        detected(CELL).detection,
        recorded_fits(CELL) if fitted else peak_fitting.FittingResult(fitted=False),
        recorded_tracking(CELL) if fitted else tracking.TrackingResult(),
        output_dir=output_dir,
    )


@cache
def _figures(output_dir: Path) -> dict[str, Figure]:
    """
    Draw every figure once, whichever test asks first.

    Parameters
    ----------
    output_dir : Path
        Directory for the tables that are saved beside the figures.

    Returns
    -------
    dict[str, Figure]
        The figures, by file name without an extension.
    """
    figures = record_figures(_run, output_dir, fitted=True)
    return {Path(file_name).stem: figure for file_name, figure in figures.items()}


@pytest.fixture(name="figures", scope="module")
def fixture_figures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Figure]:
    """Every figure of the test file, by name."""
    return _figures(tmp_path_factory.mktemp("figures"))


def test_figures_drawn(figures: dict[str, Figure]) -> None:
    """Every figure is drawn, and each has an image to be compared with."""
    assert sorted(figures) == sorted(CYCLING + DQDV + PEAKS + FITTED)


@pytest.mark.parametrize("name", CYCLING + DQDV + PEAKS + FITTED)
@image_comparison
def test_figure(name: str, figures: dict[str, Figure]) -> Figure:
    """Each figure looks as it did."""
    return figures[name]


def test_run_not_fitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without fitted peaks the other figures are still saved, in the format and directory asked for."""
    parameters = loaded(CELL).parameters
    assert parameters is not None
    monkeypatch.setattr(parameters.figure, "file_format", "svg")
    _run(tmp_path / "new", fitted=False)
    names = {path.stem for path in (tmp_path / "new").glob("*.svg")}
    assert names == set(CYCLING + DQDV + PEAKS)
    assert not list((tmp_path / "new").glob("*.png"))
    assert not plt.get_fignums()


@pytest.mark.parametrize(
    ("rate_protocol", "expected"),
    [
        pytest.param({"blocks": [{"c_rate": 0.1001}]}, 0.1, id="measured"),
        pytest.param({"blocks": [{"c_rate": 0.1}, {"c_rate": 2}]}, 0.1, id="first"),
        pytest.param({"blocks": [{"c_rate": None}]}, None, id="no active mass"),
        pytest.param({}, None, id="no current"),
    ],
)
def test_charge_rate(rate_protocol: dict[str, Any], expected: float | None) -> None:
    """The captions quote the rate of the first block, as it is usually written."""
    assert plotting.charge_rate(rate_protocol) == expected


def test_figure_parameters() -> None:
    """The figures' settings come from the configuration, the file and the earlier stages."""
    dataset = loaded(CELL)
    assert dataset.active is not None
    assert dataset.parameters is not None
    parameters = plotting.figure_parameters(dataset, checked(CELL), {"blocks": []})
    assert list(parameters) == [str(dataset.name)]
    settings = parameters[str(dataset.name)]
    assert settings["active_material_mass_mg"] == dataset.active.material_mass_mg
    assert settings["blend"] == "80/10/10"
    assert settings["composition"] == str(dataset.name)
    assert settings["file_format"] == "png"
    assert settings["incomplete_cycles"] == [17]
    assert settings["key_cycles"] == dataset.parameters.key_cycles
    assert settings["theoretical_capacity_mAh_g"] == pytest.approx(278.0)
