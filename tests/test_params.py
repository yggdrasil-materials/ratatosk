"""Tests of the parameter collection and of the search for the data folder."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ratatosk import params

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        pytest.param(
            "*.xlsx", ["cell_a.xlsx", "cell_b.xlsx"], id="hidden files skipped"
        ),
        pytest.param("*.csv", [], id="nothing matches"),
    ],
)
def test_matching_files(pattern: str, expected: list[str], tmp_path: Path) -> None:
    """Hidden companions of a spreadsheet are not counted as data."""
    for name in ("cell_b.xlsx", "cell_a.xlsx", "._cell_a.xlsx", "notes.txt"):
        (tmp_path / name).touch()
    matches = params._matching_files(tmp_path, pattern)
    assert sorted(match.name for match in matches) == expected


def test_matching_files_empty_pattern(tmp_path: Path) -> None:
    """An empty pattern matches the folder itself, so any folder will do."""
    matches = params._matching_files(tmp_path, "")
    assert matches == [tmp_path]


def test_find_data_dir_prefers_the_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder named by the environment variable wins when it holds data."""
    (tmp_path / "cell.xlsx").touch()
    monkeypatch.setenv(params.DATA_DIR_ENV, str(tmp_path))
    assert params.find_data_dir(verbose=False) == str(tmp_path)


def test_find_data_dir_passes_over_a_folder_without_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder that exists but holds no matching file is not the data folder."""
    empty, full = tmp_path / "empty", tmp_path / "full"
    empty.mkdir()
    full.mkdir()
    (full / "cell.xlsx").touch()
    monkeypatch.setenv(params.DATA_DIR_ENV, str(empty))
    assert params.find_data_dir(extra=[full], verbose=False) == str(full)
    assert params.find_data_dir.empty == [str(empty)]


def test_metadata_of_an_unreadable_workbook(tmp_path: Path) -> None:
    """A workbook that cannot be read leaves every value to be typed."""
    metadata = params.extract_neware_metadata(tmp_path / "missing.xlsx")
    assert set(metadata.values()) == {None}


@pytest.mark.parametrize(
    "capacity",
    [pytest.param("lots", id="not a number"), pytest.param(float("nan"), id="nan")],
)
def test_theoretical_capacity_must_be_a_number(capacity: object) -> None:
    """A theoretical capacity that disables the capacity check is refused."""
    settings = {
        "composition": "NMC111",
        "electrode_type": "Positive",
        "theoretical_capacity_mAh_g": capacity,
    }
    with pytest.raises(ValueError, match="theoretical_capacity_mAh_g"):
        params.parameters_from_dict({"cell": settings}, verbose=False)


@pytest.mark.parametrize(
    ("spec", "meta_key", "expected"),
    [
        pytest.param({"rate": 0.5}, "c_rate", 0.5, id="stated"),
        pytest.param({"rate": ""}, "c_rate", 0.1, id="left blank"),
        pytest.param({}, None, 1.0, id="default"),
    ],
)
def test_first_given(spec: dict, meta_key: str | None, expected: float) -> None:
    """A stated value wins over the cycler file, which wins over the default."""
    value = params._first_given(spec, {"c_rate": 0.1}, "rate", 1.0, meta_key)
    assert value == pytest.approx(expected)


def test_choose_files_shows_the_choices(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The files on offer are shown beside the question, whatever the log level."""
    monkeypatch.setattr("builtins.input", lambda _: "2")
    files = ["data/JQ_LTO_a.xlsx", "data/JQ_NMC_b.xlsx"]
    assert params.choose_files(files) == files[1:]
    assert " 2. JQ_NMC_b" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("0.1", 0.1, id="text"),
        pytest.param(None, None, id="empty"),
        pytest.param("C/10", None, id="not a number"),
        pytest.param(float("nan"), None, id="nan"),
    ],
)
def test_number_or_none(value: object, expected: float | None) -> None:
    """A cell that does not hold a number gives nothing."""
    assert params._number_or_none(value) == expected
