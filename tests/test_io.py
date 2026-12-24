"""Tests of the io module."""

import argparse
import os
import sys
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from pkgutil import get_data
from typing import Any

import pytest
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.scanner import ScannerError

from ratatosk import classes, io

BASE_DIR = Path.cwd()
RESOURCES = BASE_DIR / "tests" / "resources"
CSV_DIR = RESOURCES / "csv"
XLS_DIR = RESOURCES / "xls"

GITHUB_WIN = os.getenv("GITHUB_ACTIONS") == "true" and sys.platform == "win32"

default_config = get_data(package="ratatosk", resource="default_config.yaml")
yaml = YAML(typ="safe")
DEFAULT_CONFIG = yaml.load(default_config)
CONFIG = {
    "this": "is",
    "a": "test",
    "yaml": "file",
    "numbers": 123,
    "logical": True,
    "nested": {"something": "else"},
    "a_list": [1, 2, 3],
}

# pylint: disable=protected-access


def test_convert_path(tmp_path: Path) -> None:
    """Test ``convert_path()``."""
    test_dir = str(tmp_path)
    converted_path = io.convert_path(test_dir)
    assert isinstance(converted_path, Path)
    assert tmp_path == converted_path


def test_read_yaml() -> None:
    """Test reading of YAML files using ``read_yaml()``."""
    # Dummy config for testing 'read_yaml()'
    sample_config = io.read_yaml(RESOURCES / "test.yaml")
    assert sample_config == CONFIG


@pytest.mark.parametrize(
    ("filename", "expected_error"),
    [
        pytest.param(
            RESOURCES / "does_not_exist.yaml", FileNotFoundError, id="FileNotFoundError"
        ),
        pytest.param(RESOURCES / "not.yaml", ScannerError, id="ScannerError"),
        pytest.param(
            RESOURCES / "duplicate_keys.yaml",
            YAMLError,
            id="YAMLError (duplicate keys)",
        ),
        pytest.param(
            RESOURCES / "mixed_indentation.yaml",
            YAMLError,
            id="YAMLError (mixed indentation)",
        ),
    ],
)
def test_read_yaml_exceptions(filename: Path, expected_error: Any) -> None:
    """Test ``read_yaml()`` raises different exceptions."""
    with pytest.raises(expected_error):
        io.read_yaml(filename=filename)


@pytest.mark.parametrize(
    ("args"),
    [
        pytest.param(
            argparse.Namespace(filename=None, type="config"), id="config, no filename"
        ),
        pytest.param(
            argparse.Namespace(filename="another_config.yaml", type="config"),
            id="config, alternative filename",
        ),
        pytest.param(
            argparse.Namespace(filename=None, type="data-dictionary"),
            id="data-dictionary, no filename",
        ),
        pytest.param(
            argparse.Namespace(
                filename="another_data-dictionary.yaml", type="data-dictionary"
            ),
            id="data-dictionary, alternative filename",
        ),
    ],
)
def test_write_config(args: argparse.Namespace, tmp_path: Path) -> None:
    """Test writing of YAML configuration file using ``write_config()``."""
    args.output_dir = tmp_path
    io.write_config(args)
    if args.filename is None and args.type == "config":
        assert Path(tmp_path / "default_config.yaml").exists()
    elif args.filename is None and args.type == "data-dictionary":
        assert Path(tmp_path / "default_dictionary.yaml").exists()
    else:
        assert Path(tmp_path / args.filename).exists()


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        pytest.param(PurePosixPath("/data/output"), "/data/output", id="posix"),
        pytest.param(
            PureWindowsPath("C:/data/output"), r"C:\data\output", id="windows"
        ),
    ],
)
def test_dict_to_yaml_paths(path: PurePath, expected: str) -> None:
    """A path is written as text, whichever operating system it is for."""
    assert io.dict_to_yaml({"output_dir": path}) == {"output_dir": expected}


def test_write_config_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The reason is logged when a configuration can not be written."""

    def fail(_: object) -> None:
        """Fail to convert a configuration."""
        msg = "broken"
        raise TypeError(msg)

    monkeypatch.setattr(io, "dict_to_yaml", fail)
    io.write_config(classes.Parameters(output_dir=tmp_path))
    assert "Failed to write config to" in caplog.text
    assert "(TypeError: broken)" in caplog.text


def test_dataset() -> None:
    """Test the `Dataset` class."""
    assert True


def test_tidy_steps() -> None:
    """Test the `io._tidy_steps()` function."""
    assert True


def test_apply_electrode_convetion_private() -> None:
    """Test the `io._apply_electrode_convention()` function."""
    assert True


def test_apply_electrode_convetion() -> None:
    """Test the `io.apply_electrode_convention()` function."""
    assert True


def test_truncate_cycles() -> None:
    """Test the `io.truncate_cycles()` function."""
    assert True


@pytest.mark.parametrize(
    ("fixture_str", "n_sheets", "sheet_names"),
    [
        pytest.param(
            "file_path_namimno2_xlsx",
            8,
            ["unit", "test", "cycle", "step", "record", "log", "idle", "curve"],
            id="NaNiMnO2 .xlsx file",
        ),
        pytest.param(
            "file_path_mnc111_xlsx",
            8,
            ["unit", "test", "cycle", "step", "record", "log", "idle", "curve"],
            id="MNC .xlsx file",
        ),
    ],
)
def test_read_xlsx(
    fixture_str: str, n_sheets: int, sheet_names: list[str], request
) -> None:
    """Test the `io.open_workbook()` function."""
    path = request.getfixturevalue(fixture_str)
    xlsx = io.read_xlsx(path)
    assert len(xlsx) == n_sheets
    assert list(xlsx.keys()) == sheet_names


@pytest.mark.skipif(GITHUB_WIN, reason="SHA256 checksums differ under M$-Win")
@pytest.mark.parametrize(
    ("fixture_str", "path", "source_sha256", "shape", "colnames", "dataset_name"),
    [
        pytest.param(
            "neware_record_df",
            CSV_DIR / "neware_record.csv",
            "3b192ee1a8ce8ed76d3b49b57f9006107ec5f416f93651952cbc64939be5d6d6",
            (3, 26),
            [
                "DataPoint",
                "Cycle",
                "Step Index",
                "Step",
                "Time",
                "Cumulative Time",
                "Current(A)",
                "Voltage",
                "Capacity(Ah)",
                "Spec. Cap.(mAh/g)",
                "Chg. Cap.(Ah)",
                "Charge_Capacity",
                "DChg. Cap.(Ah)",
                "Discharge_Capacity",
                "Energy(Wh)",
                "Spec. Energy(mWh/g)",
                "Chg. Energy(Wh)",
                "Chg. Spec. Energy(mWh/g)",
                "DChg. Energy(Wh)",
                "DChg. Spec. Energy(mWh/g)",
                "Date",
                "Power(W)",
                "dQ/dV(mAh/V)",
                "dQ/dV",
                "Contact resistance(mΩ)",
                "Module start-stop switch",
            ],
            "neware_record",
            id="neware record.csv",
        )
    ],
)
def test_read_neware(
    fixture_str: str,
    path: str | Path,
    source_sha256: str,
    shape: tuple[int, int],
    colnames: list[str],
    dataset_name: str,
    request,
) -> None:
    """Test the `io.open_workbook()` function."""
    sheets = {"record": request.getfixturevalue(fixture_str)}
    dataset = io.read_neware(sheets=sheets, sheet="record", path=path)
    assert dataset.source_sha256 == source_sha256
    assert dataset.name == Path(dataset_name)
    assert dataset.df.shape == shape
    assert list(dataset.df.columns) == colnames


@pytest.mark.parametrize(
    ("filename", "df_rows"),
    [
        pytest.param(
            XLS_DIR / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx",
            82337,
            id="neware NaNiMnO2",
        ),
        pytest.param(
            XLS_DIR / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 7211, id="neware MNC"
        ),
    ],
)
def test_load_data(filename: Path, df_rows: int) -> None:
    """Test for `io.load_data()`."""
    dataset = io.load_data(filename=filename, parameters=classes.Parameters())
    assert str(dataset.name) == filename.stem
    assert dataset.df.shape == (df_rows, 26)
