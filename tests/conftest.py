"""Fixtures for the test suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from ratatosk import classes, style

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
BASE_DIR = Path.cwd()
RESOURCES = BASE_DIR / "tests" / "resources"
CSV_DIR = RESOURCES / "csv"
XLS_DIR = RESOURCES / "xls"
YAML_DIR = RESOURCES / "yaml"


@pytest.fixture(autouse=True)
def reset_loguru() -> Iterator[None]:
    """
    Give each test a fresh loguru handler.

    Running the command line attaches loguru to whatever ``sys.stderr`` is at the time. Under ``capsys`` that is a
    temporary stream which pytest closes when the test ends, so every later message would raise "I/O operation on closed
    file". This finishes after ``capsys`` does, when ``sys.stderr`` is a stream that stays open.
    """
    yield
    logger.remove()
    logger.add(sys.stderr)


@pytest.fixture(autouse=True)
def plain_style() -> Iterator[None]:
    """
    Turn colour off for each test, so assertions on text do not depend on the environment.

    ``ratatosk.style`` decides on colour once, when it is imported, and the CI workflow sets ``FORCE_COLOR``, which would
    otherwise put escape codes in the text the tests compare.
    """
    colour = style.supports_colour()
    style.set_colour(False)
    yield
    style.set_colour(colour)


@pytest.fixture
def file_path_simple_text_file() -> Path:
    """Path to `tests/resources/simple_text_file.txt`."""
    return RESOURCES / "simple_text_file.txt"


@pytest.fixture
def file_path_namimno2_xlsx() -> Path:
    """Path to `tests/resources/JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx`"""
    return XLS_DIR / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx"


@pytest.fixture
def file_path_mnc111_xlsx() -> Path:
    """Path to `tests/resources/JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx`"""
    return XLS_DIR / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx"


@pytest.fixture
def neware_metadata_df() -> pd.DataFrame:
    """Neware metadata as dataframe."""
    return pd.read_csv(CSV_DIR / "neware_metadata.csv", sep=",")


@pytest.fixture
def neware_record_df() -> pd.DataFrame:
    """Load five rows from a `record` worksheet from `.csv` and return as Pandas DataFrame."""
    return pd.read_csv(CSV_DIR / "neware_record.csv", sep=",")


@pytest.fixture
def default_parameters() -> classes.Parameters:
    """The default configuration parameters."""
    parameters = classes.Parameters()
    parameters.theoretical_capacity.mah = 0.4719999999999999
    parameters.theoretical_capacity.mah_g = 100.0
    return parameters


@pytest.fixture
def dummy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a_column": [1, 2.0, "three", np.nan, "", None],
            "b_column": [None, "", np.nan, "three", 2.0, 1],
        }
    )


DEFAULT_META: dict[str, Any] = {
    "active_material_mass_mg": 4.72,
    "voltage_lower_V": 2.0,
    "voltage_upper_V": 4.2,
    "cycle_count": 1,
}


@pytest.fixture
def make_dataset(tmp_path: Path) -> Callable[..., classes.Dataset]:
    """
    Return a factory that builds a real `Dataset` from a list of row dicts.

    The rows are written to a CSV in `tmp_path` so `source_path` exists and `file_sha256()` works without needing a
    checked-in resource file. Any extra keyword arguments are passed on to `Dataset`.
    """

    def _make_dataset(
        rows: list[dict[str, object]] | None = None,
        *,
        labels_swapped: bool = False,
        meta: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> classes.Dataset:
        df = pd.DataFrame(rows or [])
        source_path = tmp_path / "test.csv"
        df.to_csv(source_path, index=False)
        return classes.Dataset(
            name=source_path.name,
            source_path=source_path,
            df=df,
            labels_swapped=labels_swapped,
            meta={**DEFAULT_META, **(meta or {})},
            composition=kwargs.pop("composition", "NaMn"),
            **kwargs,
        )

    return _make_dataset
