"""Tests of the peak-detection stage, ``ratatosk.detection``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ratatosk import classes, detect, detection

if TYPE_CHECKING:
    from collections.abc import Callable


def test_operator_overrides_defaults(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    dataset = make_dataset([{"Cycle": 1}])
    assert not detection.operator_overrides(dataset)
    dataset.parameters = None
    assert not detection.operator_overrides(dataset)


def test_operator_overrides_set(make_dataset: Callable[..., classes.Dataset]) -> None:
    dataset = make_dataset(
        [{"Cycle": 1}],
        peak=classes.Peak(min_distance_mv=12, min_width_mvv=2, prominence_fraction=0.1),
        edge_exclusion_mv=20,
    )
    assert dataset.parameters is not None
    dataset.parameters.shoulder_detection = False
    dataset.parameters.reference_cycle = 5
    assert detection.operator_overrides(dataset) == {
        "peak_min_distance_mV": 12,
        "peak_prominence_fraction": 0.1,
        "peak_min_width_mV": 2,
        "edge_exclusion_mV": 20,
        "shoulder_detection": False,
        "reference_cycle": 5,
    }


def test_detect_spec() -> None:
    spec = detection.detect_spec({"class": "sharp"}, {})
    assert (
        spec.as_dict() == detect.detect_spec_for_profile({"class": "sharp"}).as_dict()
    )
    spec = detection.detect_spec(
        {"class": "sharp"},
        {"peak_min_width_mV": 7, "shoulder_detection": False, "reference_cycle": 4},
    )
    assert spec.min_width_mV == 7.0
    assert spec.shoulder_detection is False
    assert spec.min_distance_mV == 30.0


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, None, id="not chosen"),
        pytest.param({"reference_cycle": 5}, 5, id="chosen"),
        pytest.param({"reference_cycle": "7"}, 7, id="as text"),
    ],
)
def test_reference_cycle(overrides: dict[str, object], expected: int | None) -> None:
    assert detection.reference_cycle(overrides) == expected
