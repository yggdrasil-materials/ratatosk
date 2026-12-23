"""Test end-to-end running of ratatosk."""

import contextlib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from loguru import logger
from ruamel.yaml import YAML

from ratatosk import RATATOSK_BASE_VERSION, classes, run_module
from ratatosk.entry_point import entry_point

BASE_DIR = Path.cwd()
DEFAULT_CONFIG = BASE_DIR / "src" / "ratatosk" / "default_config.yaml"


@pytest.fixture(name="unfitted_config")
def fixture_unfitted_config(tmp_path: Path) -> Path:
    """
    Write the default configuration with peak fitting switched off and output under ``tmp_path``.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.

    Returns
    -------
    Path
        The configuration file.
    """
    yaml = YAML(typ="safe")
    with DEFAULT_CONFIG.open(encoding="utf-8") as handle:
        configuration = yaml.load(handle)
    configuration["run_peak_fitting"] = False
    configuration["output_dir"] = str(tmp_path / "output")
    path = tmp_path / "config.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.dump(configuration, handle)
    return path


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


def test_run_ratatosk_process_all(capsys, unfitted_config: Path) -> None:
    """Test run_ratatosk completes without error, peak fitting off."""
    # Explicitly force loading of ratatosk/default_config.yaml as I couldn't work out how to invoke process_all()
    # without any arguments as it defaults to 'sys.argv' as this is wrapped within pytest it picks up the arguments
    # pytest was invoked with (see thread on StackOverflow at https://stackoverflow.com/a/55260580/1444043)
    entry_point(
        manually_provided_args=[
            "--config",
            f"{unfitted_config}",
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
    # Each file has its own directory, and only the configuration is beside them.
    output_dir = unfitted_config.parent / "output"
    directories = {path.name for path in output_dir.iterdir() if path.is_dir()}
    files = [path.name for path in output_dir.iterdir() if path.is_file()]
    assert directories == {
        path.stem for path in Path("./tests/resources/xls/").glob("*.xlsx")
    }
    assert all(list(output_dir.glob(f"{name}/*.png")) for name in directories)
    assert len(files) == 1
    assert files[0].startswith("config")


def test_run_ratatosk_process_debug(capsys, unfitted_config: Path) -> None:
    """Test run_ratatosk with debugging and check DEBUG messages are logged."""
    entry_point(
        manually_provided_args=[
            "--config",
            f"{unfitted_config}",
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


@pytest.mark.e2e
def test_run_ratatosk_process_fitted(capsys, tmp_path: Path) -> None:
    """Test run_ratatosk completes every stage, peak fitting included, with the default configuration."""
    entry_point(
        manually_provided_args=[
            "--config",
            f"{DEFAULT_CONFIG}",
            "--output-dir",
            f"{tmp_path}",
            "--base-dir",
            "./tests/resources/xls/",
            "--file-ext",
            "xlsx",
            "process",
        ]
    )
    output = capsys.readouterr().err
    assert "Files Processed             : 2 (100.0%)" in output
    # Each file is processed in a worker, whose log is not captured here: what it wrote is the evidence.
    assert len(list(tmp_path.glob("*/fit_coherence.csv"))) == 2


@pytest.mark.parametrize(
    ("paths", "messages"),
    [
        pytest.param(["one/cell_a.xlsx", "two/cell_b.xlsx"], 0, id="names differ"),
        pytest.param(["one/cell_a.xlsx", "two/cell_a.xlsx"], 1, id="name shared"),
    ],
)
def test_warn_shared_names(paths: list[str], messages: int, caplog) -> None:
    """Files that would share an output directory are reported."""
    input_files = [Path(path) for path in paths]
    run_module._warn_shared_names(input_files)  # pylint: disable=protected-access
    assert len(caplog.messages) == messages
    assert all(str(path) in caplog.text for path in input_files) == bool(messages)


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
    tmp_path: Path,
    request,
    snapshot,
    caplog,
) -> None:
    """Test for `analysis()` function, peak fitting off."""
    filename = request.getfixturevalue(file_path_fixture)
    default_parameters.run_peak_fitting = False
    default_parameters.output_dir = tmp_path / "output"
    _, results = run_module.analysis(filename=filename, parameters=default_parameters)
    assert sorted(results) == ["cycle_integrity", "early_terminations"]
    assert "peak fitting is switched off" in caplog.text
    assert results["cycle_integrity"].to_string() == snapshot
    assert results["early_terminations"].to_string() == snapshot
    assert log_cycle1_charge in caplog.text
    assert log_cycle1_discharge in caplog.text
    assert log_half_cycles in caplog.text
    output_dir = tmp_path / "output"
    assert [path.name for path in output_dir.iterdir()] == [filename.stem]
    assert (output_dir / filename.stem / "cycle_integrity.csv").exists()
    assert (output_dir / filename.stem / "cycle_life.png").exists()


@pytest.mark.e2e
def test_analysis_fitted(
    file_path_mnc111_xlsx: Path, default_parameters: classes.Parameters, tmp_path: Path
) -> None:
    """Every stage runs in turn and the fitted tables are written last."""
    default_parameters.theoretical_capacity.mah_g = 278.0
    default_parameters.output_dir = tmp_path
    name, results = run_module.analysis(
        filename=file_path_mnc111_xlsx, parameters=default_parameters
    )
    assert sorted(results) == [
        "capacity_attribution_Charge",
        "capacity_attribution_Discharge",
        "cycle_integrity",
        "delta_v",
        "early_terminations",
        "fit_coherence",
        "fitted_parameters",
        "tracked_peaks",
        "tracked_peaks_summary",
    ]
    assert results["fitted_parameters"]["closure_interval_measured"].any()
    written = sorted(path.name for path in (tmp_path / name).glob("*.csv"))
    assert {f"{suffix}.csv" for suffix in results} - set(written) == {
        "early_terminations.csv"
    }
    assert (tmp_path / name / "peak_fits.png").exists()


def test_parse_configuration_without_arguments(tmp_path: Path, monkeypatch) -> None:
    """With no arguments at all the packaged defaults are loaded."""
    monkeypatch.chdir(tmp_path)
    parameters = run_module._parse_configuration()  # pylint: disable=protected-access
    assert parameters.run_peak_fitting
    assert (tmp_path / "output").is_dir()
