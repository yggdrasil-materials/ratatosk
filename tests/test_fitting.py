"""Tests of the model construction and fitting engine, ``ratatosk.fitting``."""

# pylint: disable=protected-access,too-many-lines

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from lmfit.lineshapes import pvoigt

from ratatosk import fitting

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

VOLTAGE = np.linspace(3.0, 4.0, 501)
GRID = np.linspace(3.0, 4.2, 241)
TWO_PEAKS = pd.DataFrame({"voltage": [3.4, 3.6], "is_shoulder": [False, False]})


def _shelf_curve() -> np.ndarray:
    """
    Two sharp peaks and a flat shelf from 3.8 to 4.1 V that no peak can account for.

    Returns
    -------
    np.ndarray
        dQ/dV on ``GRID``.
    """
    return (
        50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.02) ** 2)
        + 30.0 * np.exp(-0.5 * ((GRID - 3.6) / 0.02) ** 2)
        + 8.0 * ((GRID > 3.8) & (GRID < 4.1))
    )


def _shelf_jobs(n_cycles: int = 3, band_fraction: float = 0.3) -> list[fitting.FitJob]:
    """
    Build fit jobs of the shelf curve for both steps of each cycle.

    Parameters
    ----------
    n_cycles : int
        Number of cycles.
    band_fraction : float
        The mechanism's band ceiling, as a fraction of the half-cycle's span; 0 permits no band.

    Returns
    -------
    list[fitting.FitJob]
        The jobs.
    """
    spec = fitting.spec_for_profile(
        TWO_PEAKS, "broad", band_ceiling_span_fraction=band_fraction
    )
    return [
        (GRID, _shelf_curve(), spec, (cycle, step))
        for cycle in range(1, n_cycles + 1)
        for step in ("Charge", "Discharge")
    ]


def test_residual_excess_regions() -> None:
    """Two positive spans above the minimum width, ordered by area; a short one and a single point are not kept."""
    residual = np.zeros(VOLTAGE.size)
    residual[50:150] = 1.0  # 198 mV
    residual[300:450] = 2.0  # 298 mV
    residual[200:220] = 5.0  # 38 mV, too narrow
    residual[480] = 9.0  # one point
    regions = fitting.residual_excess_regions(VOLTAGE, residual)
    assert [r["centre"] for r in regions] == pytest.approx([3.749, 3.199])
    assert [r["span_mV"] for r in regions] == pytest.approx([298.0, 198.0])
    assert regions[0]["lo"] == pytest.approx(3.6)
    assert regions[0]["hi"] == pytest.approx(3.898)
    assert regions[0]["area"] == pytest.approx(2.0 * 0.298)
    narrow = fitting.residual_excess_regions(VOLTAGE, residual, min_span_mV=30)
    assert len(narrow) == 3


def test_residual_excess_regions_ignores_nan_and_negative() -> None:
    """Missing or negative residual is never an excess region."""
    residual = -np.ones(VOLTAGE.size)
    residual[100:200] = np.nan
    assert not fitting.residual_excess_regions(VOLTAGE, residual)


@pytest.mark.parametrize(
    ("voltage", "residual"),
    [
        pytest.param(VOLTAGE[:3], np.ones(3), id="too few points"),
        pytest.param(VOLTAGE, np.ones(10), id="mismatched"),
    ],
)
def test_residual_excess_regions_unusable(
    voltage: np.ndarray, residual: np.ndarray
) -> None:
    """Too few points, or a residual that does not match the voltages, gives no regions."""
    assert not fitting.residual_excess_regions(voltage, residual)


def test_band_regions(caplog: pytest.LogCaptureFixture) -> None:
    """
    A broad excess that recurs across the sampled half-cycles becomes a band region for each step, and is logged.

    The region records its centre, extent, width and how often it was seen.
    """
    regions = fitting.band_regions(_shelf_jobs())
    assert set(regions) == {"Charge", "Discharge"}
    (shelf,) = regions["Charge"]
    assert shelf["centre"] == pytest.approx(3.9475)
    assert shelf["lo"] == pytest.approx(3.8)
    assert shelf["hi"] == pytest.approx(4.095)
    assert shelf["span_mV"] == pytest.approx(295.0)
    assert (shelf["occupancy"], shelf["n_seen"], shelf["n_sampled"]) == (1.0, 3, 3)
    assert not shelf["from_bound"]
    assert regions["Discharge"] == regions["Charge"]
    assert "295 mV wide, in 3/3 sampled half-cycles (100%)" in caplog.text


def test_band_regions_sample() -> None:
    """Only ``n`` half-cycles of a step are fitted."""
    assert (
        fitting.band_regions(_shelf_jobs(6), n=2, verbose=False)["Charge"][0][
            "n_sampled"
        ]
        == 2
    )


def test_band_regions_thresholds(caplog: pytest.LogCaptureFixture) -> None:
    """A region seen too rarely, or carrying too little of the excess, is not kept, and the log says so."""
    assert fitting.band_regions(_shelf_jobs(), min_occupancy=1.01) == {
        "Charge": [],
        "Discharge": [],
    }
    assert "no region recurs in enough half-cycles" in caplog.text
    assert fitting.band_regions(_shelf_jobs(), min_share=0.9, verbose=False) == {
        "Charge": [],
        "Discharge": [],
    }


def test_band_regions_nothing_to_look_for() -> None:
    """No jobs, or a mechanism that permits no band, has no regions."""
    assert not fitting.band_regions([], verbose=False)
    assert not fitting.band_regions(_shelf_jobs(band_fraction=0.0), verbose=False)


def _region(centre: float, occupancy: float = 1.0) -> fitting.BandRegion:
    """
    Build a band region 200 mV wide.

    Parameters
    ----------
    centre : float
        Its centre, in volts.
    occupancy : float
        The share of sampled half-cycles it was seen in.

    Returns
    -------
    fitting.BandRegion
        The region.
    """
    return {
        "centre": centre,
        "lo": centre - 0.1,
        "hi": centre + 0.1,
        "span_mV": 200.0,
        "occupancy": occupancy,
    }


def test_describe_band_set() -> None:
    """Each step's band regions are described in a line each, and a step without any says the peaks account for the curve."""
    lines = fitting.describe_band_set(
        {"Discharge": [], "Charge": [_region(3.95, 0.5), _region(4.2) | {"n_cells": 2}]}
    )
    assert len(lines) == 3
    assert lines[0].split()[:4] == ["Charge", "band", "3.950", "V"]
    assert lines[0].endswith("200 mV wide, seen in 50% of sampled half-cycles")
    assert " ".join(lines[1].split()).endswith(
        "seen in 100% of sampled half-cycles across 2 cell(s)"
    )
    assert lines[2].endswith("the peaks account for this curve")
    assert not fitting.describe_band_set(None)


def test_reconcile_band_sets_unchanged() -> None:
    """With propagation disabled (the default), or a material on its own, nothing changes."""
    sets = {"a": {"Charge": [_region(3.95)]}, "b": {"Charge": []}, "c": {"Charge": []}}
    before = {
        name: {step: list(rs) for step, rs in bs.items()} for name, bs in sets.items()
    }
    assert fitting.reconcile_band_sets(sets, {"a": "NMC", "b": "NMC"}) is sets
    assert sets == before


def test_reconcile_band_sets_pools_replicates(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    A band region shared by enough replicates of the same material is given to a replicate that lacks it.

    A replicate of another material gains nothing, and the pooling is logged.
    """
    monkeypatch.setattr(fitting, "BAND_REGION_SHARED_OCCUPANCY", 0.5)
    sets = {
        "a": {"Charge": [_region(3.95), _region(4.25, 0.4)]},
        "b": {"Charge": [_region(3.97)]},
        "c": {"Charge": []},
        "d": {"Charge": []},
    }
    fitting.reconcile_band_sets(sets, {"a": "NMC", "b": "NMC", "c": "NMC", "d": "LTO"})
    assert sets["a"]["Charge"] == [_region(3.95), _region(4.25, 0.4)]
    assert sets["b"]["Charge"] == [_region(3.97)]
    assert len(sets["c"]["Charge"]) == 1
    gained = sets["c"]["Charge"][0]
    assert gained["centre"] == pytest.approx(3.96)
    assert gained["n_cells"] == 2
    assert gained["from_replicate"]
    assert not sets["d"]["Charge"]
    assert "regions, pooled across replicates" in caplog.text


@pytest.mark.parametrize(
    ("ceiling", "voltage", "expected"),
    [
        pytest.param(0.3, [3.0, 3.5, 4.2], 0.36, id="fraction of span"),
        pytest.param(0.3, [3.0, np.nan, 4.0], 0.3, id="NaN ignored"),
        pytest.param(0.0, [3.0, 4.0], 0.0, id="no band permitted"),
        pytest.param(0.3, [3.0, np.nan], 0.0, id="no span"),
    ],
)
def test_band_ceiling_volts(
    ceiling: float, voltage: list[float], expected: float
) -> None:
    """The band width ceiling is a fraction of the curve's voltage span, ignoring missing voltages."""
    spec = fitting.FitSpec([3.5], band_ceiling=ceiling)
    assert fitting.band_ceiling_volts(spec, voltage) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("band_width_max", "expected"),
    [
        pytest.param(0.2, [0.2, 0.2, 0.2], id="scalar"),
        pytest.param(None, [0.0, 0.0, 0.0], id="none"),
        pytest.param([0.1, 0.0, 0.3], [0.1, 0.0, 0.3], id="per component"),
        pytest.param([0.1], [0.1, 0.0, 0.0], id="padded"),
        pytest.param([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3], id="truncated"),
    ],
)
def test_band_ceilings(
    band_width_max: float | list[float] | None, expected: list[float]
) -> None:
    """The band width limit is given per component, from one value for all or a list padded or cut to fit."""
    spec = fitting.FitSpec([3.3, 3.5, 3.7], band_width_max=band_width_max)
    assert fitting._band_ceilings(spec).tolist() == expected


def test_fit_spec_defaults() -> None:
    """A specification holds the centres and the documented defaults for everything else."""
    spec = fitting.FitSpec([3.4, 3.6])
    assert spec.centres.tolist() == [3.4, 3.6]
    assert spec.baseline_degree == 3
    assert (spec.sigma_min, spec.sigma_max, spec.centre_tol, spec.max_nfev) == (
        0.003,
        0.2,
        0.07,
        20000,
    )
    assert spec.shoulder_of == (None, None)
    assert spec.fraction is None
    assert spec.sigma_ratio is None
    assert spec.sigma0 is None
    assert spec.amp0 is None
    assert spec.band_width_max == 0.0
    assert spec.asymmetry is fitting.ASYMMETRY
    assert spec.asymmetry_edge_only is fitting.ASYMMETRY_EDGE_ONLY
    assert spec.band_from_residual is fitting.BAND_FROM_RESIDUAL
    assert spec.band_residual_min_share == fitting.BAND_RESIDUAL_MIN_SHARE
    assert spec.band_residual_max == fitting.BAND_RESIDUAL_MAX
    assert spec.band_residual_min_span_mV == fitting.BAND_RESIDUAL_MIN_SPAN_MV
    assert spec.band_ceiling == 0.0
    assert not spec.band_seeds
    assert spec.tolerance is None


def test_fit_spec_coercion() -> None:
    """Every setting is stored as its documented type: floats, integers, tuples and arrays."""
    spec = fitting.FitSpec(
        [3, 4],
        sigma_min=1,
        max_nfev=10,
        shoulder_of=[None, 0],
        fraction=1,
        sigma_ratio=1,
        sigma0=[0.01, 0.02],
        amp0=(5, 6),
        band_width_max=[0.1, 0.0],
        asymmetry=False,
        band_residual_max=2,
        band_ceiling=None,
        band_seeds=[(3, 200)],
        tolerance=1,
    )
    assert spec.centres.dtype == float
    assert isinstance(spec.sigma_min, float)
    assert isinstance(spec.max_nfev, int)
    assert spec.shoulder_of == (None, 0)
    assert isinstance(spec.fraction, float)
    assert isinstance(spec.sigma_ratio, float)
    assert spec.sigma0 is not None
    assert spec.sigma0.tolist() == [0.01, 0.02]
    assert spec.amp0 is not None
    assert spec.amp0.tolist() == [5.0, 6.0]
    assert isinstance(spec.band_width_max, np.ndarray)
    assert spec.asymmetry is False
    assert isinstance(spec.band_residual_max, int)
    assert spec.band_ceiling == 0.0
    assert spec.band_seeds == ((3.0, 200.0),)
    assert isinstance(spec.tolerance, float)
    assert fitting.FitSpec([3.5], band_width_max=None).band_width_max == 0.0
    assert fitting.FitSpec([3.5], band_width_max=np.float64(0.2)).band_width_max == 0.2


def test_fit_spec_replace() -> None:
    """Replacing settings makes a new specification, leaves the original alone, and rejects unknown names."""
    spec = fitting.FitSpec([3.4, 3.6], shoulder_of=[None, 0])
    changed = spec.replace(fraction=0.4, band_seeds=[(3.9, 300.0)])
    assert changed.fraction == 0.4
    assert changed.band_seeds == ((3.9, 300.0),)
    assert changed.shoulder_of == (None, 0)
    assert spec.fraction is None
    assert not spec.band_seeds
    with pytest.raises(TypeError):
        spec.replace(no_such_value=1)


def test_fit_spec_repr() -> None:
    """The representation summarises the number of peaks, baseline, width range and any held shape."""
    assert (
        repr(fitting.FitSpec([3.4, 3.6]))
        == "FitSpec(n=2, deg=3, sigma=0.003-0.2, eta free)"
    )
    held = fitting.FitSpec(
        [3.4, 3.6],
        baseline_degree=None,
        shoulder_of=[None, 0],
        fraction=0.5,
        sigma_ratio=0.4,
    )
    assert (
        repr(held)
        == "FitSpec(n=2, deg=None, sigma=0.003-0.2, 1 shoulder(s) coupled, eta=0.50, k=0.40)"
    )


SHAPE_GRID = np.linspace(-0.6, 0.6, 24001)


@pytest.mark.parametrize("width", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_rpv_area1_unit_area(width: float, fraction: float) -> None:
    """The shape integrates to one (the Lorentzian tails are long, so only nearly)."""
    shape = fitting._rpv_area1(SHAPE_GRID, width, 0.005, fraction)
    assert np.trapezoid(shape, SHAPE_GRID) == pytest.approx(1.0, abs=0.01)


def test_rpv_area1_is_pseudo_voigt_at_zero_width() -> None:
    """With no rectangle it is lmfit's pseudo-Voigt, whose FWHM is twice sigma."""
    shape = fitting._rpv_area1(SHAPE_GRID, 0.0, 0.02, 0.3)
    assert shape == pytest.approx(pvoigt(SHAPE_GRID, 1.0, 0.0, 0.02, 0.3), rel=1e-9)
    half = shape >= shape.max() / 2
    assert SHAPE_GRID[half][-1] - SHAPE_GRID[half][0] == pytest.approx(0.04, abs=1e-4)


def test_rpv_area1_flat_top() -> None:
    """A wide rectangle is flat across most of its width, at the height that gives it unit area."""
    shape = fitting._rpv_area1(np.array([-0.1, 0.0, 0.1]), 0.3, 0.001, 0.0)
    assert shape == pytest.approx([1 / 0.3] * 3, rel=1e-6)


def test_rpv_area1_sigma_floor() -> None:
    """A zero width is floored, so the unit-area profile stays finite."""
    assert np.isfinite(fitting._rpv_area1(np.array([0.1]), 0.0, 0.0, 0.5)).all()


@pytest.mark.parametrize("width", [0.0, 0.2])
def test_rect_pseudo_voigt(width: float) -> None:
    """Scaled by the amplitude and moved to the centre."""
    x = np.linspace(3.0, 4.0, 101)
    band = fitting.rect_pseudo_voigt(
        x, amplitude=3.0, center=3.5, width=width, sigma=0.02, fraction=0.3
    )
    np.testing.assert_array_equal(
        band, 3.0 * fitting._rpv_area1(x - 3.5, width, 0.02, 0.3)
    )
    assert band.argmax() == 50 or width > 0


def test_rect_pseudo_voigt_is_lmfit_pseudo_voigt() -> None:
    """With no flat top the profile is lmfit's pseudo-Voigt, and the model names its parameters in that order."""
    model = fitting._LMModel(fitting.rect_pseudo_voigt)
    assert model.param_names == ["amplitude", "center", "width", "sigma", "fraction"]
    x = np.linspace(3.0, 4.0, 101)
    expected = pvoigt(x, 2.0, 3.5, 0.02, 0.4)
    assert fitting.rect_pseudo_voigt(x, 2.0, 3.5, 0.0, 0.02, 0.4) == pytest.approx(
        expected, rel=1e-9
    )


def test_asym_rect_pseudo_voigt_symmetric() -> None:
    """With equal widths either side, the asymmetric profile is the symmetric one."""
    x = np.linspace(3.0, 4.0, 101)
    np.testing.assert_array_equal(
        fitting.asym_rect_pseudo_voigt(x, 2.0, 3.5, 0.1, 0.02, 0.02, 0.3),
        fitting.rect_pseudo_voigt(x, 2.0, 3.5, 0.1, 0.02, 0.3),
    )


@pytest.mark.parametrize(
    "shape", [fitting.rect_pseudo_voigt, fitting.asym_rect_pseudo_voigt]
)
def test_lineshape_takes_voltage_as_x(
    shape: Callable[..., np.ndarray],
) -> None:
    """
    The voltage argument is called ``x``, as in lmfit's own models.

    Every fit passes the voltage by that name. Under any other name lmfit raises, and ``fit_half_cycle`` quietly keeps
    the fit without the band.
    """
    assert fitting._LMModel(shape).independent_vars == ["x"]


@pytest.mark.parametrize("width", [0.0, 0.1])
def test_asym_rect_pseudo_voigt(width: float) -> None:
    """Unequal flanks: the area is kept, the halves meet at the centre, and the wide side reaches further."""
    x = SHAPE_GRID
    curve = fitting.asym_rect_pseudo_voigt(x, 2.0, 0.0, width, 0.005, 0.02, 0.0)
    assert np.trapezoid(curve, x) == pytest.approx(2.0, rel=1e-3)
    centre = np.searchsorted(x, 0.0)
    assert curve[centre - 1] == pytest.approx(curve[centre], rel=1e-2)
    assert (
        curve[np.searchsorted(x, 0.05 + width / 2)]
        > 100 * curve[np.searchsorted(x, -0.05 - width / 2)]
    )


@pytest.mark.parametrize(
    ("centres", "is_shoulder", "expected"),
    [
        pytest.param(
            [3.3, 3.35, 3.6, 3.58],
            [False, True, False, True],
            (None, 0, None, 2),
            id="nearest primary",
        ),
        pytest.param([3.3, 3.4], [True, True], (None, None), id="no primary"),
        pytest.param([3.3, 3.4], [False], (None, None), id="mismatched"),
        pytest.param([], [], (), id="empty"),
    ],
)
def test_shoulder_parents(
    centres: list[float], is_shoulder: list[bool], expected: tuple[int | None, ...]
) -> None:
    """Each shoulder is attached to its nearest primary; without a primary, or with mismatched inputs, none is."""
    assert fitting.shoulder_parents(centres, is_shoulder) == expected


DETECTED = pd.DataFrame(
    {
        "voltage": [3.3, 3.35, 3.6],
        "is_shoulder": [False, True, False],
        "width_V": [0.04, 0.0, 0.08],
        "height": [10.0, 2.0, 5.0],
    }
)


def test_spec_for_profile_from_detection() -> None:
    """Shoulders tied to their parent, and every component started at detection's width and area."""
    spec = fitting.spec_for_profile(DETECTED, {"class": "sharp"})
    assert spec.centres.tolist() == [3.3, 3.35, 3.6]
    assert spec.shoulder_of == (None, 0, None)
    assert spec.sigma0 is not None
    assert spec.sigma0.tolist() == pytest.approx([0.02, 0.03, 0.04])
    assert spec.amp0 is not None
    assert spec.amp0.tolist() == pytest.approx([0.4, 0.12, 0.4])
    assert (spec.centre_tol, spec.sigma_min, spec.sigma_max) == (0.03, 0.0005, 0.03)
    assert spec.asymmetry is True
    assert spec.baseline_degree is None


@pytest.mark.parametrize(
    ("profile", "sigma_max"),
    [
        pytest.param("moderate", 0.1, id="class string"),
        pytest.param({"class": "moderate"}, 0.1, id="mapping"),
        pytest.param({}, fitting.PROFILE_SPECS["broad"]["sigma_max"], id="no class"),
        pytest.param(
            "unknown", fitting.PROFILE_SPECS["broad"]["sigma_max"], id="unknown class"
        ),
    ],
)
def test_spec_for_profile_class(
    profile: dict[str, str] | str, sigma_max: float
) -> None:
    """The width limit follows the profile class, given as a name or a mapping; anything unknown is broad."""
    assert fitting.spec_for_profile([3.3, 3.6], profile).sigma_max == sigma_max


def test_spec_for_profile_bare_centres() -> None:
    """From bare centres the specification has no shoulders and no starting widths or heights."""
    spec = fitting.spec_for_profile([3.3, 3.6], "broad")
    assert spec.shoulder_of == (None, None)
    assert spec.sigma0 is None
    assert spec.amp0 is None


def test_spec_for_profile_options() -> None:
    """
    The shape, band ceiling and evaluation limit can be set, and primaries_only drops the shoulders.

    When every peak is a shoulder, primaries_only keeps them all.
    """
    spec = fitting.spec_for_profile(
        DETECTED,
        "broad",
        fraction=0.4,
        sigma_ratio=0.5,
        primaries_only=True,
        band_ceiling_span_fraction=0.3,
        max_nfev=500,
    )
    assert spec.centres.tolist() == [3.3, 3.6]
    assert spec.shoulder_of == (None, None)
    assert (spec.fraction, spec.sigma_ratio) == (0.4, 0.5)
    assert spec.band_ceiling == 0.3
    assert spec.band_width_max == 0.0
    assert spec.max_nfev == 500
    only_shoulders = DETECTED.assign(is_shoulder=True)
    assert (
        len(
            fitting.spec_for_profile(
                only_shoulders, "broad", primaries_only=True
            ).centres
        )
        == 3
    )


def test_spec_for_profile_unmeasured_widths() -> None:
    """Without a measured width nothing is seeded; without a height only the width is."""
    spec = fitting.spec_for_profile(DETECTED.assign(width_V=0.0), "broad")
    assert spec.sigma0 is not None
    assert np.isnan(spec.sigma0).all()
    no_height = fitting.spec_for_profile(DETECTED.drop(columns="height"), "broad")
    assert no_height.sigma0 is not None
    assert no_height.amp0 is None
    no_width = fitting.spec_for_profile(DETECTED.drop(columns="width_V"), "broad")
    assert no_width.sigma0 is None


@pytest.mark.parametrize(
    ("shoulder_of", "expected"),
    [
        pytest.param([None, 0, None, 2], {1: 0, 3: 2}, id="direct"),
        pytest.param([None, 0, 1], {1: 0, 2: 0}, id="chain collapsed"),
        pytest.param([0, None], {}, id="self"),
        pytest.param([None, 7], {}, id="out of range"),
        pytest.param([None, -1], {}, id="negative"),
        pytest.param([1, 0], {}, id="cycle"),
        pytest.param([None], {}, id="short"),
    ],
)
def test_resolved_shoulders(
    shoulder_of: list[int | None], expected: dict[int, int]
) -> None:
    """Shoulder links resolve to a primary, collapsing chains and dropping links to itself, out of range or in a loop."""
    spec = fitting.FitSpec(
        [3.0 + 0.1 * k for k in range(len(shoulder_of))], shoulder_of=shoulder_of
    )
    assert fitting._resolved_shoulders(spec) == expected


def test_resolved_shoulders_short_tuple() -> None:
    """A shoulder list shorter than the centres covers only the peaks it names."""
    spec = fitting.FitSpec([3.3, 3.4, 3.5])
    spec.shoulder_of = (None, 0)
    assert fitting._resolved_shoulders(spec) == {1: 0}


def _shoulder_jobs(n_cycles: int = 4) -> list[fitting.FitJob]:
    """
    Build fit jobs of a peak with a shoulder on its flank and a second peak.

    Parameters
    ----------
    n_cycles : int
        Number of charge half-cycles.

    Returns
    -------
    list[fitting.FitJob]
        The jobs.
    """
    curve = (
        50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.03) ** 2)
        + 15.0 * np.exp(-0.5 * ((GRID - 3.46) / 0.015) ** 2)
        + 30.0 * np.exp(-0.5 * ((GRID - 3.8) / 0.03) ** 2)
    )
    peaks = pd.DataFrame(
        {"voltage": [3.4, 3.46, 3.8], "is_shoulder": [False, True, False]}
    )
    spec = fitting.spec_for_profile(peaks, "broad")
    return [(GRID, curve, spec, (cycle, "Charge")) for cycle in range(1, n_cycles + 1)]


def test_calibrate_shape(caplog: pytest.LogCaptureFixture) -> None:
    """
    The peak shape is calibrated on the sampled shoulder fits: the median mixing fraction and shoulder width ratio.

    Each is held for the dataset unless it is refined per half-cycle, and the calibration is logged.
    """
    shape = fitting.calibrate_shape(_shoulder_jobs(), n=3)
    assert shape["n"] == 3
    assert shape["fraction_median"] is not None
    assert shape["sigma_ratio_median"] is not None
    assert shape["fraction_spread"] == pytest.approx(0.0, abs=1e-6)
    assert shape["sigma_ratio_spread"] == pytest.approx(0.0, abs=1e-6)
    assert shape["fraction"] == (
        None if fitting.REFINE_FRACTION_PER_HALF_CYCLE else shape["fraction_median"]
    )
    assert shape["sigma_ratio"] == (
        None
        if fitting.REFINE_SIGMA_RATIO_PER_HALF_CYCLE
        else shape["sigma_ratio_median"]
    )
    assert "3 of 4" in caplog.text
    assert "mixing fraction eta" in caplog.text


def test_calibrate_shape_nothing() -> None:
    """Without any fits there is nothing to calibrate."""
    shape = fitting.calibrate_shape([], verbose=False)
    assert (shape["fraction"], shape["sigma_ratio"], shape["n"]) == (None, None, 0)
    assert np.isnan(shape["fraction_spread"])
    assert np.isnan(shape["sigma_ratio_spread"])


def test_median_and_spread() -> None:
    """The median and spread of a list; an empty list has no median."""
    median, spread = fitting._median_and_spread([float(x) for x in range(11)])
    assert (median, spread) == (5.0, pytest.approx(8.0))
    median, spread = fitting._median_and_spread([])
    assert median is None
    assert np.isnan(spread)


def _said(caplog: pytest.LogCaptureFixture) -> str:
    """
    Read what was logged with the line wrapping undone.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        The captured log.

    Returns
    -------
    str
        The text with every run of whitespace a single space.
    """
    return " ".join(caplog.text.split())


@pytest.mark.parametrize(
    ("eta", "eta_spread", "expected"),
    [
        pytest.param(
            None, float("nan"), "mixing fraction not measurable", id="not measurable"
        ),
        pytest.param(0.5, 0.0, "held fixed for every fit in this dataset", id="held"),
        pytest.param(0.99, 0.0, "(pinned at a bound)", id="pinned"),
        pytest.param(
            0.5,
            0.99,
            "the peak shape is not determined by this data",
            id="undetermined",
        ),
        pytest.param(
            0.5,
            fitting.FRACTION_SPREAD_MAX + 0.01,
            "refined per half-cycle",
            id="varies",
        ),
    ],
)
def test_log_shape_fraction(
    eta: float | None,
    eta_spread: float,
    expected: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The log says whether the mixing fraction was measured, held, pinned, undetermined or refined per half-cycle."""
    fitting._log_shape(eta, eta_spread, 8, None, float("nan"), 0)
    assert expected in _said(caplog)
    assert "shoulder ratio" not in caplog.text


@pytest.mark.parametrize(
    ("k_spread", "expected"),
    [
        pytest.param(0.0, "held fixed", id="held"),
        pytest.param(
            fitting.SIGMA_RATIO_SPREAD_MAX + 0.01, "refined per half-cycle", id="varies"
        ),
    ],
)
def test_log_shape_ratio(
    k_spread: float, expected: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The log says whether the shoulder width ratio was held or refined, and when it is pinned at a bound."""
    fitting._log_shape(None, float("nan"), 0, 0.99, k_spread, 8)
    assert "shoulder ratio k" in caplog.text
    assert "(pinned at a bound)" in _said(caplog)
    assert expected in _said(caplog)


def test_build_model_peaks() -> None:
    """Two bare peaks: each centre free within half the gap to its neighbour, one shared mixing fraction."""
    curve = _shelf_curve()
    model, params = fitting.build_model(
        GRID, curve, fitting.FitSpec([3.4, 3.44, 3.8], baseline_degree=None)
    )
    assert model.param_names == [
        f"p{i}_{n}"
        for i in range(3)
        for n in ("amplitude", "center", "sigma", "fraction")
    ]
    assert (params["p0_center"].min, params["p0_center"].max) == pytest.approx(
        (3.38, 3.42)
    )
    assert (params["p1_center"].min, params["p1_center"].max) == pytest.approx(
        (3.42, 3.46)
    )
    assert (params["p2_center"].min, params["p2_center"].max) == pytest.approx(
        (3.73, 3.87)
    )
    assert params["p0_sigma"].value == pytest.approx(0.02)
    assert (params["p0_sigma"].min, params["p0_sigma"].max) == (0.003, 0.2)
    assert params["p0_amplitude"].value == pytest.approx(0.05 * curve.max())
    assert params["p1_fraction"].expr == "eta"
    assert "p0_fwhm" not in params
    assert "p0_height" not in params


def test_build_model_seeds_and_window() -> None:
    """A seeded width starts inside its bounds; a seed outside the data is pulled to its edge."""
    spec = fitting.FitSpec(
        [2.9, 3.6], baseline_degree=1, sigma0=[0.003, 0.05], amp0=[2.0, np.nan]
    )
    model, params = fitting.build_model(GRID, _shelf_curve(), spec)
    assert "bg_c1" in model.param_names
    assert params["p0_center"].value == 3.0
    assert params["p0_center"].min == 3.0
    assert params["p0_sigma"].value == pytest.approx(
        0.003 * (1 + fitting._SEED_BOUND_MARGIN)
    )
    assert params["p1_sigma"].value == 0.05
    assert params["p0_amplitude"].value == 2.0
    assert params["p1_amplitude"].value == pytest.approx(0.05 * _shelf_curve().max())


def test_build_model_shoulder_and_held_shape() -> None:
    """A shoulder's width is tied to its primary's by a ratio, free unless held, and a held mixing fraction is fixed."""
    spec = fitting.FitSpec(
        [3.4, 3.46], baseline_degree=None, shoulder_of=[None, 0], fraction=0.3
    )
    _model, params = fitting.build_model(GRID, _shelf_curve(), spec)
    assert params["sh_k"].value == fitting.SHOULDER_SIGMA_RATIO_INIT
    assert params["sh_k"].vary
    assert params["p1_sigma"].expr == "sh_k * p0_sigma"
    assert params["p0_fraction"].value == 0.3
    assert not params["p0_fraction"].vary
    held = fitting.FitSpec(
        [3.4, 3.46], baseline_degree=None, shoulder_of=[None, 0], sigma_ratio=0.5
    )
    _model, params = fitting.build_model(GRID, _shelf_curve(), held)
    assert (params["sh_k"].value, params["sh_k"].vary) == (0.5, False)


def test_build_model_band() -> None:
    """A band component gets a flat top that can grow up to its limit; a peak's is fixed at zero."""
    spec = fitting.FitSpec([3.4, 3.95], baseline_degree=None, band_width_max=[0.0, 0.3])
    model, params = fitting.build_model(GRID, _shelf_curve(), spec)
    assert "p1_width" in model.param_names
    assert (params["p0_width"].value, params["p0_width"].vary) == (0.0, False)
    assert params["p1_width"].max == 0.3
    assert 0.0 < params["p1_width"].value < 0.3


@pytest.mark.parametrize("edge_only", [False, True])
def test_build_model_asymmetry(edge_only: bool) -> None:
    """Asymmetric peaks get a right-hand width, free only at the edges or tied by one shared ratio."""
    spec = fitting.FitSpec(
        [3.05, 3.6], baseline_degree=None, asymmetry=True, asymmetry_edge_only=edge_only
    )
    model, params = fitting.build_model(GRID, _shelf_curve(), spec)
    assert "p0_sigma_r" in model.param_names
    assert (params["p0_width"].value, params["p0_width"].vary) == (0.0, False)
    if edge_only:
        assert params["p0_sigma_r"].expr is None
        assert params["p1_sigma_r"].expr == "p1_sigma"
    else:
        assert params["p1_sigma_r"].expr == "asym_k * p1_sigma"


def test_build_model_no_centres() -> None:
    """A model needs at least one centre."""
    with pytest.raises(ValueError, match="at least one centre"):
        fitting.build_model(GRID, _shelf_curve(), fitting.FitSpec([]))


@pytest.mark.xfail(
    strict=True,
    reason="a single bare pseudo-Voigt without a baseline is not a composite, so deleting its derived fwhm/height "
    "leaves Parameters lmfit refuses; kept as the 1.9.0.75 notebook behaves, for parity",
)
def test_fit_single_bare_peak() -> None:
    """A single peak without a baseline cannot be fitted; this fails, as it does in the notebook."""
    spec = fitting.spec_for_profile([3.4], "broad")
    assert fitting.fit_half_cycle(GRID, _shelf_curve(), spec, key=(1, "Charge"))[
        "success"
    ]


@pytest.mark.parametrize("sigma_r", [None, float("nan"), 0.02])
def test_derived_symmetric(sigma_r: float | None) -> None:
    """The width is twice sigma; the height is read with sigma as the Gaussian's own width."""
    fwhm, height = fitting._derived(0.02, 2.0, 0.3, sigma_r)
    assert fwhm == pytest.approx(0.04)
    assert height == pytest.approx(
        2.0 * 0.7 / (0.02 * np.sqrt(2 * np.pi)) + 2.0 * 0.3 / (np.pi * 0.02)
    )


@pytest.mark.xfail(
    strict=True,
    reason="the symmetric height uses sigma as the Gaussian's width where the curve drawn uses sigma / sqrt(2 ln 2), "
    "so it reports the Gaussian part 15% low; kept as the 1.9.0.75 notebook behaves, for parity",
)
def test_derived_symmetric_height_is_the_curve_drawn() -> None:
    """The derived height should be the height of the curve drawn; this fails, as it does in the notebook."""
    height = fitting._derived(0.02, 2.0, 0.3)[1]
    assert height == pytest.approx(
        pvoigt(np.array([0.0]), 2.0, 0.0, 0.02, 0.3)[0], rel=1e-3
    )


def test_derived_split() -> None:
    """Split: the width is the sum of the half-widths, the height the maximum of the curve drawn."""
    fwhm, height = fitting._derived(0.01, 2.0, 0.0, 0.03)
    assert fwhm == pytest.approx(0.04)
    assert height == pytest.approx(
        fitting.asym_rect_pseudo_voigt(np.array([0.0]), 2.0, 0.0, 0.0, 0.01, 0.03, 0.0)[
            0
        ]
    )


def _component(
    index: int, centre: float, area: float, sigma: float = 0.02
) -> dict[str, float]:
    """
    Build a fitted component row.

    Parameters
    ----------
    index : int
        Its peak index.
    centre : float
        Its centre, in volts.
    area : float
        Its area.
    sigma : float
        Its width.

    Returns
    -------
    dict[str, float]
        The row.
    """
    return {
        "peak_index": index,
        "centre": centre,
        "amplitude_area": area,
        "sigma": sigma,
    }


def test_degenerate_component() -> None:
    """A tiny component almost on top of a larger one is degenerate."""
    rows = [
        _component(0, 3.40, 100.0),
        _component(1, 3.405, 0.5),
        _component(2, 3.60, 50.0),
    ]
    assert fitting._degenerate_component(rows) == 1


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [_component(0, 3.40, 100.0), _component(1, 3.405, 5.0)], id="large enough"
        ),
        pytest.param(
            [_component(0, 3.40, 100.0), _component(1, 3.45, 0.5)], id="apart"
        ),
        pytest.param([_component(0, 3.40, 100.0)], id="one component"),
        pytest.param(
            [_component(0, 3.40, 0.0), _component(1, 3.40, 0.0)], id="no area"
        ),
        pytest.param(
            [_component(0, 3.40, 100.0), _component(1, 3.40, 0.5, float("nan"))],
            id="no width",
        ),
    ],
)
def test_degenerate_component_none(rows: list[dict[str, float]]) -> None:
    """Components that are large enough, apart, alone, without area or without a width are not degenerate."""
    assert fitting._degenerate_component(rows) is None


@pytest.mark.parametrize(
    ("shoulder_of", "drop", "expected"),
    [
        pytest.param([None, 0, None, 2], 1, (None, None, 1), id="shoulder dropped"),
        pytest.param([None, 0, None, 2], 0, (None, None, 1), id="parent dropped"),
        pytest.param([None, None, 1, 1], 0, (None, 0, 0), id="indices shift"),
    ],
)
def test_drop_shoulder_index(
    shoulder_of: list[int | None], drop: int, expected: tuple[int | None, ...]
) -> None:
    """Dropping a component removes its shoulder links and shifts the indices after it."""
    spec = fitting.FitSpec(
        [3.0 + 0.1 * k for k in range(len(shoulder_of))], shoulder_of=shoulder_of
    )
    assert fitting._drop_shoulder_index(spec, drop) == expected


TWO_PEAK_CURVE = 50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.02) ** 2) + 30.0 * np.exp(
    -0.5 * ((GRID - 3.8) / 0.03) ** 2
)
SHELF_CURVE = TWO_PEAK_CURVE + 8.0 * ((GRID > 3.9) & (GRID < 4.15))


def test_fit_half_cycle() -> None:
    """
    Two clean peaks are fitted at their centres and widths, and the result records the fit and its quality.

    The components account for the whole curve.
    """
    result = fitting.fit_half_cycle(
        GRID,
        TWO_PEAK_CURVE,
        fitting.spec_for_profile([3.4, 3.8], "broad"),
        key=(2, "Charge"),
    )
    assert result["key"] == (2, "Charge")
    assert result["success"]
    assert result["converged"]
    assert result["reason"] == ""
    assert result["r_squared"] == pytest.approx(1.0)
    components = result["components"]
    assert [c["centre"] for c in components] == pytest.approx([3.4, 3.8], abs=1e-4)
    assert [c["sigma"] for c in components] == pytest.approx([0.02, 0.03], rel=0.2)
    assert [c["seed_index"] for c in components] == [0, 1]
    assert [c["component_kind"] for c in components] == ["peak", "peak"]
    assert result["component_area_sum"] == pytest.approx(result["curve_area"], rel=1e-3)
    assert abs(result["unattributed_fraction"]) < 1e-3
    assert (
        result["n_points"],
        result["dropped_degenerate"],
        result["bands_from_residual"],
    ) == (241, 0, 0)
    assert result["sample_mV"] == pytest.approx(5.0)
    assert (result["v_min"], result["v_max"]) == (3.0, 4.2)
    assert result["seconds"] > 0


@pytest.mark.parametrize(
    ("voltage", "centres", "reason"),
    [
        pytest.param(
            GRID[:4],
            [3.4, 3.8],
            "too few points or no peaks proposed",
            id="too few points",
        ),
        pytest.param(GRID, [], "too few points or no peaks proposed", id="no peaks"),
        pytest.param(GRID, [3.4], "ValueError: ", id="the optimiser refuses"),
    ],
)
def test_fit_half_cycle_failures(
    voltage: np.ndarray, centres: list[float], reason: str
) -> None:
    """Never raises: a failure is a result with a reason."""
    curve = np.interp(voltage, GRID, TWO_PEAK_CURVE)
    result = fitting.fit_half_cycle(
        voltage, curve, fitting.spec_for_profile(centres, "broad")
    )
    assert not result["success"]
    assert result["reason"].startswith(reason)
    assert not result["components"]


def test_fit_half_cycle_drops_degenerate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two components on one feature: the smaller is dropped and the half-cycle refitted, keeping seed order."""
    monkeypatch.setattr(fitting, "DEGENERATE_AREA_FRACTION", 0.6)
    spec = fitting.spec_for_profile([3.4, 3.401, 3.8], "broad")
    result = fitting.fit_half_cycle(GRID, TWO_PEAK_CURVE, spec)
    assert result["success"]
    assert result["dropped_degenerate"] >= 1
    assert len(result["components"]) == 3 - result["dropped_degenerate"]
    assert result["components"][-1]["seed_index"] == 2


def test_fit_half_cycle_band_from_residual() -> None:
    """A shelf the peaks cannot account for becomes a band, when the mechanism permits one."""
    spec = fitting.spec_for_profile([3.4, 3.8], "broad", band_ceiling_span_fraction=0.3)
    result = fitting.fit_half_cycle(GRID, SHELF_CURVE, spec)
    assert result["bands_from_residual"] == 1
    assert [c["component_kind"] for c in result["components"]] == [
        "peak",
        "peak",
        "band",
    ]
    assert result["band_seed_regions"][0]["centre"] == pytest.approx(4.025, abs=0.01)
    peaks_only = fitting.fit_half_cycle(
        GRID, SHELF_CURVE, fitting.spec_for_profile([3.4, 3.8], "broad")
    )
    assert peaks_only["bands_from_residual"] == 0


@pytest.mark.parametrize(
    "centres", [[3.4, 3.8], [3.4, 3.8, 4.02]], ids=["appended", "promoted"]
)
def test_fit_half_cycle_band_seeds(centres: list[float]) -> None:
    """The dataset's band region is fitted as a band: appended, or by promoting the component already in it."""
    spec = fitting.spec_for_profile(centres, "broad", band_ceiling_span_fraction=0.3)
    result = fitting.fit_half_cycle(
        GRID, SHELF_CURVE, spec.replace(band_seeds=[(4.02, 250.0)])
    )
    assert result["success"]
    assert [c["component_kind"] for c in result["components"]] == [
        "peak",
        "peak",
        "band",
    ]


def test_stderr_and_value() -> None:
    """A parameter's value and standard error are read when it has them, and NaN when it does not."""
    params = fitting._LMModel(fitting.rect_pseudo_voigt).make_params(amplitude=2.0)
    params["amplitude"].stderr = 0.1
    assert fitting._stderr(params, "amplitude") == 0.1
    assert np.isnan(fitting._stderr(params, "sigma"))
    assert fitting._value(params, "amplitude") == 2.0
    assert np.isnan(fitting._value(params, "eta"))


def test_runs_z() -> None:
    """The runs test of the residual's signs is high when it alternates, low in blocks and near zero for noise."""
    alternating = np.array([1.0, -1.0] * 10)
    assert fitting._runs_z(alternating) > 3
    blocks = np.array([1.0] * 10 + [-1.0] * 10)
    assert fitting._runs_z(blocks) < -3
    noise = np.random.default_rng(3).normal(size=2000)
    assert abs(fitting._runs_z(noise)) < 3


@pytest.mark.parametrize(
    "resid",
    [
        pytest.param([1.0, -1.0] * 4, id="too short"),
        pytest.param([1.0] * 20, id="one sign"),
        pytest.param([0.0] * 20 + [1.0, -1.0], id="zeros ignored"),
    ],
)
def test_runs_z_unmeasurable(resid: list[float]) -> None:
    """A residual too short, of one sign, or only zeros cannot be tested."""
    assert np.isnan(fitting._runs_z(resid))


def test_fit_quality() -> None:
    """The fit's peak height ratio, overshoot and largest residual are measured against the data above the baseline."""
    data = np.array([0.0, 1.0, 4.0, 1.0, 0.0])
    baseline = np.zeros(5)
    short = fitting.fit_quality(data, 0.5 * data, baseline)
    assert short["height_ratio"] == 0.5
    assert short["overshoot"] == 0.0
    assert short["max_residual_frac"] == 0.5
    assert np.isnan(short["residual_runs_z"])
    tall = fitting.fit_quality(
        data, data + np.array([0.0, 0.0, 2.0, 0.0, -1.0]), baseline
    )
    assert tall["height_ratio"] == 1.5
    assert tall["overshoot"] == 0.5


@pytest.mark.parametrize(
    ("data", "total"),
    [
        pytest.param([1.0, 2.0], [1.0, 2.0], id="too short"),
        pytest.param([1.0, 2.0, 3.0], [1.0, 2.0], id="mismatched"),
    ],
)
def test_fit_quality_unmeasurable(data: list[float], total: list[float]) -> None:
    """A curve too short, or one that does not match the fit, cannot be measured."""
    quality = fitting.fit_quality(data, total, np.zeros(len(total)))
    assert np.isnan(
        [
            quality[name]
            for name in (
                "height_ratio",
                "overshoot",
                "max_residual_frac",
                "residual_runs_z",
            )
        ]
    ).all()


def test_fit_quality_flat_data() -> None:
    """A curve with no amplitude has no overshoot or residual fraction to speak of."""
    quality = fitting.fit_quality(np.ones(5), np.ones(5), np.zeros(5))
    assert quality["height_ratio"] == 1.0
    assert np.isnan(quality["overshoot"])
    assert np.isnan(quality["max_residual_frac"])


@pytest.mark.parametrize(
    ("curve", "spec"),
    [
        pytest.param(
            TWO_PEAK_CURVE, fitting.spec_for_profile([3.4, 3.8], "broad"), id="peaks"
        ),
        pytest.param(
            SHELF_CURVE,
            fitting.spec_for_profile(
                [3.4, 3.8], "broad", band_ceiling_span_fraction=0.3
            ),
            id="band",
        ),
        pytest.param(
            TWO_PEAK_CURVE,
            fitting.FitSpec([3.4, 3.8], baseline_degree=1, asymmetry=True),
            id="split",
        ),
    ],
)
def test_evaluate_redraws_the_fit(curve: np.ndarray, spec: fitting.FitSpec) -> None:
    """The curve rebuilt from the plain result is the curve that was fitted."""
    result = fitting.fit_half_cycle(GRID, curve, spec)
    assert result["success"]
    curves = fitting.evaluate(result, GRID)
    assert set(curves) >= {f"p{c['peak_index']}_" for c in result["components"]} | {
        "total"
    }
    assert ("bg_" in curves) == bool(result["baseline_coeffs"])
    np.testing.assert_allclose(
        curves["total"], sum(v for k, v in curves.items() if k != "total")
    )
    r_squared = 1 - np.sum((curve - curves["total"]) ** 2) / np.sum(
        (curve - curve.mean()) ** 2
    )
    assert r_squared == pytest.approx(result["r_squared"], abs=1e-9)


def test_evaluate_nothing() -> None:
    """Evaluating an empty fit gives a zero total."""
    curves = fitting.evaluate({}, GRID)
    assert list(curves) == ["total"]
    assert not curves["total"].any()


def test_cpu_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker count is the one asked for, at least one, or one fewer than the cores when not given."""
    assert fitting._cpu_budget(4) == 4
    assert fitting._cpu_budget(0) == 1
    monkeypatch.setattr(fitting.os, "cpu_count", lambda: 8)
    assert fitting._cpu_budget(None) == 7
    monkeypatch.setattr(fitting.os, "cpu_count", lambda: None)
    assert fitting._cpu_budget(None) == 1


def test_worker_rss_probe() -> None:
    """The probe pays for a fit, then reports this process's resident size."""
    assert fitting._worker_rss_probe() == pytest.approx(
        fitting.psutil.Process().memory_info().rss / 1024.0**2, rel=0.2
    )


class _Executor:
    """A stand-in for loky's executor that runs the probe in this process, or fails."""

    shutdowns = 0

    def __init__(self, max_workers: int, *, fail: str = "") -> None:
        """
        Record how this executor should fail.

        Parameters
        ----------
        max_workers : int
            Ignored.
        fail : str
            ``"submit"`` to fail on submit, ``"nonsense"`` to return a negative cost, else succeed.
        """
        self.max_workers = max_workers
        self.fail = fail
        self.answer = float("nan")

    def submit(self, fn: Callable[[], float]) -> _Executor:
        """
        Run the probe now.

        Parameters
        ----------
        fn : Callable[[], float]
            The probe.

        Returns
        -------
        _Executor
            Itself, holding the answer.

        Raises
        ------
        RuntimeError
            When asked to fail.
        """
        if self.fail == "submit":
            message = "worker could not start"
            raise RuntimeError(message)
        assert callable(fn)
        self.answer = -1.0 if self.fail == "nonsense" else 150.0
        return self

    def result(self, timeout: float) -> float:
        """
        Give the answer.

        Parameters
        ----------
        timeout : float
            Ignored.

        Returns
        -------
        float
            The answer.
        """
        assert timeout > 0
        return self.answer

    def shutdown(self, *, kill_workers: bool) -> None:
        """
        Count the shutdown.

        Parameters
        ----------
        kill_workers : bool
            Ignored.
        """
        assert kill_workers
        _Executor.shutdowns += 1


@pytest.mark.parametrize(
    ("fail", "expected"), [("", 150.0), ("submit", None), ("nonsense", None)]
)
def test_measure_worker_cost_mb(
    monkeypatch: pytest.MonkeyPatch, fail: str, expected: float | None
) -> None:
    """A worker's memory is measured from a probe, which is always shut down, and is None when the probe fails."""
    monkeypatch.setattr(fitting, "_WORKER_COST_MB", {})
    monkeypatch.setattr(
        fitting,
        "ProcessPoolExecutor",
        lambda max_workers: _Executor(max_workers, fail=fail),
    )
    before = _Executor.shutdowns
    assert fitting.measure_worker_cost_mb() == expected
    assert _Executor.shutdowns == before + 1


def test_measure_worker_cost_mb_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """The measurement is cached unless forced, and the probe can be switched off."""
    monkeypatch.setattr(fitting, "_WORKER_COST_MB", {"rss": 99.0})
    monkeypatch.setattr(fitting, "ProcessPoolExecutor", _Executor)
    assert fitting.measure_worker_cost_mb() == 99.0
    assert fitting.measure_worker_cost_mb(force=True) == 150.0
    monkeypatch.setattr(fitting, "WORKER_PROBE", False)
    assert fitting.measure_worker_cost_mb(force=True) is None


def test_available_memory_mb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Free memory is read from the system, and is None when it cannot be read."""
    free = fitting._available_memory_mb()
    assert free is not None
    assert free > 0

    def _refuse() -> None:
        """
        Refuse, as a sandbox without /proc does.

        Raises
        ------
        OSError
            Always.
        """
        message = "no /proc/meminfo"
        raise OSError(message)

    monkeypatch.setattr(fitting.psutil, "virtual_memory", _refuse)
    assert fitting._available_memory_mb() is None


@pytest.mark.parametrize(
    ("free_mb", "measured_mb", "workers", "how"),
    [
        pytest.param(
            4000.0, 160.0, 10, "measured 160 MB to start, x1.25 in use", id="measured"
        ),
        pytest.param(
            4000.0, 10.0, 25, "measured 10 MB, outside the sanity bounds", id="clamped"
        ),
        pytest.param(4000.0, None, 8, "assumed — could not be measured", id="assumed"),
        pytest.param(100.0, 160.0, 0, "measured 160 MB", id="not even one"),
    ],
)
def test_memory_budget_workers(
    monkeypatch: pytest.MonkeyPatch,
    free_mb: float,
    measured_mb: float | None,
    workers: int,
    how: str,
) -> None:
    """The workers that fit in half the free memory are counted from the measured cost, clamped or assumed."""
    monkeypatch.setattr(fitting, "_available_memory_mb", lambda: free_mb)
    monkeypatch.setattr(fitting, "measure_worker_cost_mb", lambda: measured_mb)
    n, reason = fitting.memory_budget_workers()
    assert n == workers
    assert how in reason
    assert reason.startswith(f"{free_mb / 1024:.1f} GB free, 50% of it usable")


def test_memory_budget_workers_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a reading of free memory, the workers are sized on the cores alone."""
    monkeypatch.setattr(fitting, "_available_memory_mb", lambda: None)
    n, reason = fitting.memory_budget_workers()
    assert n is None
    assert "sizing on cores alone" in reason


class _Flags:
    """loky's executor flags."""

    def __init__(self, *, shutdown: bool) -> None:
        """
        Set the flag.

        Parameters
        ----------
        shutdown : bool
            Whether the executor is already shut down.
        """
        self.shutdown = shutdown


class _Pool:
    """A stand-in for loky's reusable executor."""

    def __init__(self, *, shutdown: bool = False, fail: bool = False) -> None:
        """
        Set its state.

        Parameters
        ----------
        shutdown : bool
            Whether it is already shut down.
        fail : bool
            Whether shutting it down raises.
        """
        self._flags = _Flags(shutdown=shutdown)
        self.fail = fail
        self.killed = False

    def shutdown(self, *, kill_workers: bool) -> None:
        """
        Shut down, or fail to.

        Parameters
        ----------
        kill_workers : bool
            Recorded.

        Raises
        ------
        RuntimeError
            When asked to fail.
        """
        if self.fail:
            message = "call queue broken"
            raise RuntimeError(message)
        self.killed = kill_workers


def test_release_workers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A live worker pool is shut down and the release is logged."""
    pool = _Pool()
    monkeypatch.setattr(fitting.reusable_executor, "_executor", pool)
    assert fitting.release_workers(verbose=True)
    assert pool.killed
    assert "released" in caplog.text


@pytest.mark.parametrize(
    "pool",
    [
        pytest.param(None, id="no pool"),
        pytest.param(_Pool(shutdown=True), id="already"),
        pytest.param(_Pool(fail=True), id="fails"),
    ],
)
def test_release_workers_nothing_released(
    monkeypatch: pytest.MonkeyPatch, pool: _Pool | None
) -> None:
    """With no pool, one already shut down, or one that fails to shut down, nothing is released."""
    monkeypatch.setattr(fitting.reusable_executor, "_executor", pool)
    assert not fitting.release_workers()


def test_plan_workers_serial(caplog: pytest.LogCaptureFixture) -> None:
    """Too few fits, one worker asked for, or too little estimated time keeps the fitting serial."""
    jobs = _shoulder_jobs(6)
    assert fitting.plan_workers(jobs[:3], n_jobs=4) == (1, [], 0.0)
    assert "too few to parallelise" in caplog.text
    assert fitting.plan_workers(jobs, n_jobs=1, verbose=False) == (1, [], 0.0)
    workers, done, estimate = fitting.plan_workers(jobs, n_jobs=4)
    assert workers == 1
    assert [r["key"] for r in done] == [(1, "Charge"), (2, "Charge"), (3, "Charge")]
    assert 0 < estimate < fitting.PARALLEL_MIN_SECONDS
    assert "below the 60 s floor" in caplog.text


@pytest.mark.parametrize(
    ("budget", "memory", "workers", "said"),
    [
        pytest.param((None, "memory unread"), None, 3, "on 3 worker(s)", id="cores"),
        pytest.param((1, "1.0 GB free"), None, 1, "held to 1 by memory", id="memory"),
        pytest.param(
            (0, "0.1 GB free"), None, 1, "not enough for one worker", id="no memory"
        ),
        pytest.param(
            (50, "9 GB free"), 2, 2, "held to the 2-worker ceiling", id="ceiling"
        ),
        pytest.param((50, "9 GB free"), None, 3, "room for 50", id="room"),
    ],
)
def test_plan_workers_parallel(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    budget: tuple[int | None, str],
    memory: int | None,
    workers: int,
    said: str,
) -> None:
    """Parallel fitting uses the cores, held back by memory or the worker ceiling, and the log says why."""
    monkeypatch.setattr(fitting, "PARALLEL_MIN_SECONDS", 0.0)
    monkeypatch.setattr(fitting, "memory_budget_workers", lambda: budget)
    if memory is not None:
        monkeypatch.setattr(fitting, "PARALLEL_MAX_WORKERS", memory)
    planned, done, _estimate = fitting.plan_workers(_shoulder_jobs(6), n_jobs=4)
    assert planned == workers
    assert len(done) == 3
    assert said in caplog.text


def test_fit_many_serial(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every job is fitted in order, progress is logged, and no jobs give no results."""
    monkeypatch.setattr(fitting, "PROGRESS_MIN_JOBS", 1)
    monkeypatch.setattr(fitting, "PROGRESS_EVERY_SECONDS", 0.0)
    jobs = _shoulder_jobs(5)
    results = fitting.fit_many(jobs, n_jobs=4, label="calibration")
    assert [r["key"] for r in results] == [job[3] for job in jobs]
    assert all(r["success"] for r in results)
    assert "calibration 5/5 fitted" in caplog.text
    assert not fitting.fit_many([])


def test_fit_many_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a pool the results come back in the order asked for."""
    monkeypatch.setattr(fitting, "PARALLEL_MIN_SECONDS", 0.0)
    monkeypatch.setattr(
        fitting, "memory_budget_workers", lambda: (None, "memory unread")
    )
    jobs = _shoulder_jobs(8)
    results = fitting.fit_many(jobs, n_jobs=2, verbose=False)
    fitting.release_workers()
    assert [r["key"] for r in results] == [job[3] for job in jobs]
    serial = fitting.fit_many(jobs, n_jobs=1, verbose=False)
    assert [r["r_squared"] for r in results] == [r["r_squared"] for r in serial]


def test_fit_many_lost_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """A result the pool did not return is a failure in its place, not a gap."""

    class _Lossy:
        """A pool that loses the last job."""

        def __init__(self, n_jobs: int, return_as: str) -> None:
            """
            Accept the pool's arguments.

            Parameters
            ----------
            n_jobs : int
                Ignored.
            return_as : str
                Ignored.
            """
            self.n_jobs, self.return_as = n_jobs, return_as

        def __call__(
            self, calls: Iterator[tuple[Callable[..., fitting.FitResult], tuple, dict]]
        ) -> list:
            """
            Run every call but the last, in reverse.

            Parameters
            ----------
            calls : Iterator[tuple[Callable[..., fitting.FitResult], tuple, dict]]
                The delayed calls.

            Returns
            -------
            list
                The results.
            """
            done = [fn(*args, **kwargs) for fn, args, kwargs in calls]
            return done[:-1][::-1]

    monkeypatch.setattr(fitting, "PARALLEL_MIN_SECONDS", 0.0)
    monkeypatch.setattr(
        fitting, "memory_budget_workers", lambda: (None, "memory unread")
    )
    monkeypatch.setattr(fitting, "Parallel", _Lossy)
    jobs = _shoulder_jobs(6)
    results = fitting.fit_many(jobs, n_jobs=2, verbose=False)
    assert [r["key"] for r in results] == [job[3] for job in jobs]
    assert results[-1]["reason"] == "result lost in the worker pool"
    assert all(r["success"] for r in results[:-1])


@pytest.mark.parametrize(
    ("key", "expected"),
    [((1, "Charge"), (1, "Charge")), ([1, "Charge"], "[1, 'Charge']"), (None, None)],
)
def test_hashable(key: object, expected: object) -> None:
    """A fit's key is kept when hashable, written as text when not, and None stays None."""
    assert fitting._hashable(key) == expected
