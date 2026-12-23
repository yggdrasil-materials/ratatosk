"""Tests of the parameter collection and of the search for the data folder."""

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
    matches = params._matching_files(tmp_path, pattern)  # pylint: disable=protected-access
    assert sorted(match.name for match in matches) == expected


def test_matching_files_empty_pattern(tmp_path: Path) -> None:
    """An empty pattern matches the folder itself, so any folder will do."""
    matches = params._matching_files(tmp_path, "")  # pylint: disable=protected-access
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
