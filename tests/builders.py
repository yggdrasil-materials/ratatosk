"""Small inputs that several unit-test modules build the same way."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ratatosk.signal import DqDvProfile

PROFILE: DqDvProfile = {
    "class": "broad",
    "iqr_fraction": 0.5,
    "plateau_fraction": 0.1,
    "description": "broad",
}
"""A broad (layered-oxide) dQ/dV profile."""


def fit_result(cycle: int, components: list[dict[str, float]]) -> dict[str, Any]:
    """
    Build one charge half-cycle's fit result, as ``fitting.fit_half_cycle`` returns it, fitted inside 3.5-4.2 V.

    Parameters
    ----------
    cycle : int
        Its cycle.
    components : list[dict[str, float]]
        Each component's ``centre``, ``sigma`` and ``area``, in seed order; each is an unpinned peak with a 1%
        standard error on its area.

    Returns
    -------
    dict[str, Any]
        The fit result.
    """
    return {
        "key": (cycle, "Charge"),
        "success": True,
        "r_squared": 0.99,
        "v_min": 3.5,
        "v_max": 4.2,
        "sigma_max": 0.1,
        "sigma_min": 0.001,
        "components": [
            {
                "peak_index": i,
                "centre": c["centre"],
                "centre_stderr": 0.001,
                "sigma": c["sigma"],
                "amplitude_area": c["area"],
                "amplitude_stderr": 0.01 * c["area"],
                "area_in_window": c["area"],
                "fwhm": 2.3548 * c["sigma"],
                "band_at_width_bound": False,
                "fraction_at_bound": False,
                "component_kind": "peak",
            }
            for i, c in enumerate(components)
        ],
    }
