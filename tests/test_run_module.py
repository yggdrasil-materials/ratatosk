"""Test end-to-end running of ratatosk."""

import contextlib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from loguru import logger

from ratatosk import RATATOSK_BASE_VERSION, classes, run_module
from ratatosk.entry_point import entry_point

BASE_DIR = Path.cwd()


@pytest.mark.skip(
    reason="Tests pass but are not checking `run_module._set_loggingin()` as can't access a set logging level in loguru"
)
@pytest.mark.parametrize(
    ("log_level", "effective_level"),
    [
        pytest.param("DEBUG", 10, id="log level debug"),
        pytest.param("INFO", 20, id="log level info"),
        pytest.param("WARNING", 30, id="log level warning"),
        pytest.param("ERROR", 40, id="log level error"),
    ],
)
def test_set_logging(log_level: str, effective_level: int) -> None:
    """Test setting log-level."""
    run_module._set_logging(log_level)  # pylint: disable=protected-access
    assert logger.level(name=log_level).no == effective_level


@pytest.mark.parametrize("option", [("-h"), ("--help")])
def test_run_ratatosk_main_help(capsys, option) -> None:
    """Test the -h/--help flag to run_ratatosk."""
    with contextlib.suppress(SystemExit):
        entry_point(manually_provided_args=[option])
    assert "Run Ratatosk analysis." in capsys.readouterr().out


def test_run_ratatosk_process_all(capsys) -> None:
    """Test run_ratatosk completes without error when no arguments are given."""
    # Explicitly force loading of ratatosk/default_config.yaml as I couldn't work out how to invoke process_all()
    # without any arguments as it defaults to 'sys.argv' as this is wrapped within pytest it picks up the arguments
    # pytest was invoked with (see thread on StackOverflow at https://stackoverflow.com/a/55260580/1444043)
    entry_point(
        manually_provided_args=[
            "--config",
            f"{BASE_DIR / 'src' / 'ratatosk' / 'default_config.yaml'}",
            "--base-dir",
            "./tests/resources/xls/",
            "--file-ext",
            "xlsx",
            "process",
        ]
    )
    output = capsys.readouterr().err
    assert "~~~~~~~~~~~~~~~~~~~~ COMPLETE ~~~~~~~~~~~~~~~~~~~~" in output
    assert "Files Processed             : 2 (100.0%)" in output


def test_run_ratatosk_process_debug(capsys) -> None:
    """Test run_ratatosk with debugging and check DEBUG messages are logged."""
    entry_point(
        manually_provided_args=[
            "--config",
            f"{BASE_DIR / 'src' / 'ratatosk' / 'default_config.yaml'}",
            "-l",
            "debug",
            "--base-dir",
            "./tests/resources/xls/",
            "--file-ext",
            "xlsx",
            "process",
        ]
    )
    output = capsys.readouterr().err
    assert "File Extension              : xlsx" in output
    assert "Files Processed             : 2 (100.0%)" in output
    assert "~~~~~~~~~~~~~~~~~~~~ COMPLETE ~~~~~~~~~~~~~~~~~~~~" in output


@pytest.mark.parametrize(
    ("config_fixture", "input_files", "files_processed", "check"),
    [
        pytest.param(
            "default_parameters",
            5,
            5,
            "File Extension              : xlsx",
            id="dummy output_dir and filename",
        )
    ],
)
def test_completion_message(
    config_fixture: str,
    input_files: int,
    files_processed: int,
    check: str,
    request,
    caplog,
) -> None:
    """Test the `completion_message()` correctly reports parameters."""
    config = request.getfixturevalue(config_fixture)
    run_module.completion_message(
        config, input_files, files_processed, start_time=datetime.now(UTC)
    )
    assert check in caplog.text
    assert "yggdrasil-materials.github.io/ratatosk" in caplog.text
    assert RATATOSK_BASE_VERSION in caplog.text


@pytest.mark.slow
@pytest.mark.parametrize(
    (
        "file_path_fixture",
        "log_cycle1_charge",
        "log_cycle1_discharge",
        "log_half_cycles",
    ),
    [
        pytest.param(
            "file_path_namimno2_xlsx",
            "Cycle 1 (Charge): 0 mAh/g of 681 (0%)",
            "Cycle 1 (Discharge): 0 mAh/g of 124 (0%)",
            "14 half-cycle(s) passed more charge than the material can hold.",
            id="NaNiMNo2",
        ),
        pytest.param(
            "file_path_mnc111_xlsx",
            "Cycle 1 (Charge): 0 mAh/g of 284 (0%)",
            "Cycle 1 (Discharge): 0 mAh/g of 149 (0%)",
            "19 half-cycle(s) passed more charge than the material can hold.",
            id="MNC111",
        ),
    ],
)
def test_analysis(
    file_path_fixture: str,
    default_parameters: classes.Parameters,
    log_cycle1_charge: str,
    log_cycle1_discharge: str,
    log_half_cycles: str,
    request,
    snapshot,
    caplog,
) -> None:
    """Test for `analysis()` function."""
    filename = request.getfixturevalue(file_path_fixture)
    _, results = run_module.analysis(
        filename=filename, config_parameters=default_parameters
    )
    assert results["cycle_integrity"].to_string() == snapshot
    assert results["early_terminations"].to_string() == snapshot
    assert log_cycle1_charge in caplog.text
    assert log_cycle1_discharge in caplog.text
    assert log_half_cycles in caplog.text
