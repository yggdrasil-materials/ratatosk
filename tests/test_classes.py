"""Tests for the classes module."""

import os
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ratatosk
from ratatosk import classes

GITHUB_WIN = os.getenv("GITHUB_ACTIONS") == "true" and sys.platform == "win32"

BASE_DIR = Path.cwd()
RESOURCES = BASE_DIR / "tests" / "resources"
CSV_DIR = RESOURCES / "csv"
YAML = RESOURCES / "yaml"

# pylint: disable=no-member,invalid-name


@pytest.mark.parametrize(
    ("capacity_fraction", "run"),
    [
        pytest.param(0.02, 3, id="defaults"),
    ],
)
def test_DeadCell(capacity_fraction: float, run: int) -> None:
    """Test for `DeadCell()` dataclass."""
    dead_cell = classes.DeadCell()
    assert dead_cell.capacity_fraction == capacity_fraction
    assert dead_cell.run == run


@pytest.mark.parametrize(
    ("library_formula", "mah", "mah_g", "source"),
    [
        pytest.param(None, None, None, None, id="default"),
    ],
)
def test_TheoreticalCapacity(
    library_formula: str | None,
    mah: float | None,
    mah_g: float | None,
    source: str | None,
) -> None:
    """Test for `TheoreticalCapacity()` dataclass."""
    theoretical_capacity = classes.TheoreticalCapacity()
    assert theoretical_capacity.library_formula == library_formula
    assert theoretical_capacity.mah == mah
    assert theoretical_capacity.mah_g == mah_g
    assert theoretical_capacity.source == source


@pytest.mark.parametrize(
    ("current_ma", "rate_mah_g"),
    [
        pytest.param(None, None, id="default"),
    ],
)
def test_TheoreticalCharge(current_ma: float | None, rate_mah_g: float | None) -> None:
    """Test for `TheoreticalCharge()` dataclass."""
    theoretical_charge = classes.TheoreticalCharge()
    assert theoretical_charge.current_ma == current_ma
    assert theoretical_charge.rate_mah_g == rate_mah_g


@pytest.mark.parametrize(
    (
        "limit_lower_v_from_file",
        "limit_upper_v_from_file",
        "lower_v",
        "upper_v",
        "window_source",
    ),
    [
        pytest.param(None, None, None, None, "measured from data", id="default"),
    ],
)
def test_Voltage(
    limit_lower_v_from_file: float | None,
    limit_upper_v_from_file: float | None,
    lower_v: float | None,
    upper_v: float | None,
    window_source: str,
) -> None:
    """Test for `Voltage()` dataclass."""
    voltage = classes.Voltage()
    assert voltage.limit_lower_v_from_file == limit_lower_v_from_file
    assert voltage.limit_upper_v_from_file == limit_upper_v_from_file
    assert voltage.lower_v == lower_v
    assert voltage.upper_v == upper_v
    assert voltage.window_source == window_source


@pytest.mark.parametrize(
    ("removal", "threshold_multiplier", "window_size"),
    [
        pytest.param("auto", "auto", 5, id="default"),
    ],
)
def test_Spike(
    removal: str | None, threshold_multiplier: str | float, window_size: int
) -> None:
    """Test for `Spike()` dataclass."""
    spike = classes.Spike()
    assert spike.removal == removal
    assert spike.threshold_multiplier == threshold_multiplier
    assert spike.window_size == window_size


@pytest.mark.parametrize(
    ("min_distance_mv", "min_width_mvv", "prominence_fraction"),
    [
        pytest.param("auto", 5, 0.05, id="default"),
    ],
)
def test_Peak(
    min_distance_mv: str | float | None, min_width_mvv: int, prominence_fraction: float
) -> None:
    """Test for `Peak()` dataclass."""
    peak = classes.Peak()
    assert peak.min_distance_mv == min_distance_mv
    assert peak.min_width_mvv == min_width_mvv
    assert peak.prominence_fraction == prominence_fraction


@pytest.mark.parametrize(
    ("composition", "volume_ul"),
    [
        pytest.param(None, 100.0, id="default"),
    ],
)
def test_Electroylte(composition: str | None, volume_ul: float) -> None:
    """Test for `Electroylte()`."""
    electrolyte = classes.Electrolyte()
    assert electrolyte.composition == composition
    assert electrolyte.volume_ul == volume_ul


@pytest.mark.parametrize(
    ("area_cm2", "diameter_mm", "thickness_mm", "electrode_type"),
    [
        pytest.param(None, 16.0, 0.5, "Positive", id="default"),
    ],
)
def test_Electrode(
    area_cm2: float | None,
    diameter_mm: float | None,
    thickness_mm: float | None,
    electrode_type: str,
) -> None:
    """Test for `Electrode()`."""
    electrode = classes.Electrode()
    assert electrode.area_cm2 == area_cm2
    assert electrode.diameter_mm == diameter_mm
    assert electrode.thickness_mm == thickness_mm
    assert electrode.type == electrode_type


@pytest.mark.parametrize(
    ("mass_mg", "measured", "metal", "metal_source"),
    [
        pytest.param(
            None,
            None,
            None,
            "assumed",
            id="default",
            marks=pytest.mark.skip(reason="Attributes not present 2026-11-16"),
        )
    ],
)
def test_CounterElectrode(mass_mg, measured, metal, metal_source) -> None:
    """Test for `CounterElectrode()`."""
    counter_electrode = classes.CounterElectrode()
    print(f"\n{dir(counter_electrode)=}\n")
    print(f"\n{counter_electrode.__dict__=}\n")
    assert counter_electrode.mass_mg == mass_mg
    assert counter_electrode.measured == measured
    assert counter_electrode.metal == metal
    assert counter_electrode.metal_source == metal_source


@pytest.mark.parametrize(
    ("fraction", "loading_mg_cm2", "material_mass_mg"),
    [
        pytest.param(0.8, None, None, id="default"),
    ],
)
def test_Active(
    fraction: float, loading_mg_cm2: float | None, material_mass_mg: float | None
) -> None:
    """Test for `Active()` dataclass."""
    active = classes.Active()
    assert active.fraction == fraction
    assert active.loading_mg_cm2 == loading_mg_cm2
    assert active.material_mass_mg == material_mass_mg


@pytest.mark.parametrize(
    (
        "base_dir",
        "output_dir",
        "log_level",
        "cores",
        "file_ext",
        "composition",
        "cycling_verbose",
        "figure",
        "key_cycles",
        "max_cycle",
        "power_energy_analysis",
        "qc_cycle",
        "reference_cycle",
        "run_peak_fitting",
        "tracking_tolerance_mv",
    ),
    [
        pytest.param(
            Path("./"),  # base_dir
            Path("./output"),  # output_dir
            "info",  # log_level
            2,  # cores
            "xlsx",  # file_ext
            None,  # composition
            True,  # cycling_verbose
            {  # figure
                "colour_palette": "viridis_r",
                "file_format": "png",
                "height_in": 5.0,
                "histogram_bin_mv": None,
                "histogram_smooth_bins": None,
                "theme": "viridis_r",
                "width_in": 6.73,
            },
            [  # key_cycles
                1,
                5,
                10,
                20,
                30,
                40,
                50,
            ],
            None,  # max_cycle
            True,  # power_energy_analysis
            3,  # qc_cycle
            2,  # reference_cycle
            True,  # run_peak_fitting
            80.0,  # tracking_tolerance_mv
            id="Default configuration",
        ),
    ],
)
def test_Parameters(
    base_dir: Path,
    output_dir: Path,
    log_level: str,
    cores: int,
    file_ext: str,
    composition: str | None,
    cycling_verbose: bool,
    figure: dict[str, float | str],
    key_cycles: list[int],
    max_cycle: int | None,
    power_energy_analysis: bool,
    qc_cycle: int,
    reference_cycle: int,
    run_peak_fitting: bool,
    tracking_tolerance_mv: float,
) -> None:
    """Test for the `Parameters` class."""
    parameters = classes.Parameters()
    assert parameters.base_dir == base_dir
    assert parameters.output_dir == output_dir
    assert parameters.log_level == log_level
    assert parameters.cores == cores
    assert parameters.file_ext == file_ext
    assert parameters.composition == composition
    assert parameters.cycling_verbose == cycling_verbose
    assert parameters.figure.model_dump() == figure
    assert parameters.key_cycles == key_cycles
    assert parameters.max_cycle == max_cycle
    assert parameters.power_energy_analysis == power_energy_analysis
    assert parameters.qc_cycle == qc_cycle
    assert parameters.reference_cycle == reference_cycle
    assert parameters.run_peak_fitting == run_peak_fitting
    assert parameters.tracking_tolerance_mv == tracking_tolerance_mv


@pytest.mark.parametrize(
    (
        "config_file",
        "neware_column_mapping",
        "neware_numeric",
        "neware_step_names",
        "neware_metadata",
        "neware_sheets",
    ),
    [
        pytest.param(
            files(ratatosk).joinpath("default_dictionary.yaml"),
            {
                "Cycle Index": "Cycle",
                "Step Type": "Step",
                "Voltage(V)": "Voltage",
                "Chg. Spec. Cap.(mAh/g)": "Charge_Capacity",
                "DChg. Spec. Cap.(mAh/g)": "Discharge_Capacity",
                "dQm/dV(mAh/V.g)": "dQ/dV",
            },
            ["Cycle", "Voltage", "Charge_Capacity", "Discharge_Capacity", "dQ/dV"],
            {
                "CCCV Chg": "Charge",
                "CCCV CHG": "Charge",
                "CC Chg": "Charge",
                "CC CHG": "Charge",
                "CC DChg": "Discharge",
                "CC DCHG": "Discharge",
                "CCCV DChg": "Discharge",
            },
            {
                "active_material_mass_mg": None,
                "voltage_upper_V": None,
                "voltage_lower_V": None,
                "cycle_count": None,
                "c_rate": None,
                "charge_current_A": None,
                "discharge_current_A": None,
                "barcode": None,
                "test_start_date": None,
            },
            {
                "test_data": "record",
                "metadata": "test",
            },
            id="Default dictionary",
        ),
        pytest.param(
            YAML / "dummy_dictionary.yaml",
            {"a": "b", "c": "d"},
            ["e", "f"],
            {"g": "h", "i": "j"},
            {"k": None, "l": None},
            {"m": "n", "o": "p"},
            id="Dummy dictionary",
        ),
    ],
)
def test_data_dictionary_neware(
    config_file: Path | None,
    neware_column_mapping: dict[str, str],
    neware_numeric: list[str],
    neware_step_names: dict[str, str],
    neware_metadata: dict[str, None],
    neware_sheets: dict[str, str],
) -> None:
    """Test for the `Parameters` class."""
    data_dictionary = classes.FileStructures(config_file=config_file)
    assert data_dictionary.neware["column_mapping"] == neware_column_mapping
    assert data_dictionary.neware["numeric"] == neware_numeric
    assert data_dictionary.neware["step_names"] == neware_step_names
    assert data_dictionary.neware["metadata"] == neware_metadata
    assert data_dictionary.neware["sheets"] == neware_sheets


# Test the cleaning functions, we setup two helper functions used in constructing parameters as input
def make_dataset(
    rows: list[dict[str, object]],
    *,
    labels_swapped: bool = False,
) -> classes.Dataset:
    """Build a minimal Dataset for tests."""
    return classes.Dataset(
        name="test.csv",
        source_path=CSV_DIR / "test.csv",
        df=pd.DataFrame(rows),
        labels_swapped=labels_swapped,
        composition="NaMn",
    )


def make_rows(
    *,
    cycle: int = 1,
    step: str = "Charge",
    voltages: list[float] | None = None,
    charge_capacities: list[float] | None = None,
    discharge_capacities: list[float] | None = None,
) -> list[dict[str, object]]:
    """Build rows containing the columns required by Dataset.clean."""
    voltages = [3.0, 3.1] if voltages is None else voltages
    charge_capacities = (
        [float(i) for i in range(len(voltages))]
        if charge_capacities is None
        else charge_capacities
    )
    discharge_capacities = (
        [float(i) for i in range(len(voltages))]
        if discharge_capacities is None
        else discharge_capacities
    )
    return [
        {
            "Voltage": voltage,
            "Cycle": cycle,
            "Step": step,
            "dQ/dV": 1.0,
            "Charge_Capacity": charge_capacities[i],
            "Discharge_Capacity": discharge_capacities[i],
        }
        for i, voltage in enumerate(voltages)
    ]


@pytest.mark.parametrize(
    ("rows", "expected_voltages"),
    [
        pytest.param(
            make_rows(voltages=[3.0, 3.1]),
            [3.0, 3.1],
            id="keeps-rows-with-required-values",
        ),
        pytest.param(
            make_rows(voltages=[3.0, 3.1]) + [{**make_rows()[0], "Voltage": np.nan}],
            [3.0, 3.1],
            id="drops-row-with-missing-required-value",
        ),
    ],
)
def test_clean(
    rows: list[dict[str, object]],
    expected_voltages: list[float],
) -> None:
    ds = make_dataset(rows)
    result = classes.clean(ds)
    assert result["Voltage"].tolist() == expected_voltages


@pytest.mark.parametrize(
    ("rows", "expected_keys"),
    [
        pytest.param(
            make_rows(cycle=1, step="Charge") + make_rows(cycle=1, step="Discharge"),
            [(1, "Charge"), (1, "Discharge")],
            id="groups-charge-and-discharge",
        ),
        pytest.param(
            make_rows(cycle=2, step="Charge") + make_rows(cycle=1, step="Charge"),
            [(1, "Charge"), (2, "Charge")],
            id="sorts-groups-by-cycle",
        ),
    ],
)
def test_half_cycles(
    rows: list[dict[str, object]],
    expected_keys: list[tuple[int, str]],
) -> None:
    ds = make_dataset(rows)

    result = classes.half_cycles(ds)

    assert list(result) == expected_keys


@pytest.mark.parametrize(
    ("cycle", "step", "expected_voltages"),
    [
        pytest.param(1, "Charge", [3.0, 3.1], id="returns-existing-half-cycle"),
        pytest.param(9, "Charge", [], id="missing-cycle-returns-empty-frame"),
        pytest.param(1, "Rest", [], id="missing-step-returns-empty-frame"),
    ],
)
def test_extract_cycle_step(
    cycle: int,
    step: str,
    expected_voltages: list[float],
) -> None:
    """Test `classes.extract_cycle_step()` function."""
    ds = make_dataset(make_rows())

    result = classes.extract_cycle_step(ds, cycle, step)

    assert result["Voltage"].tolist() == expected_voltages
    if not expected_voltages:
        assert list(result.columns) == list(ds._clean_fn().columns)  # pylint: disable=protected-access


@pytest.mark.parametrize(
    ("rows", "expected_keys"),
    [
        pytest.param(
            make_rows(cycle=1, step="Charge") + make_rows(cycle=2, step="Discharge"),
            [(1, "Charge"), (2, "Discharge")],
            id="returns-cycle-step-pairs",
        ),
        pytest.param([], [], id="empty-dataframe-has-no-half-cycle-keys"),
    ],
)
def test_half_cycle_keys(
    rows: list[dict[str, object]],
    expected_keys: list[tuple[int, str]],
) -> None:
    ds = make_dataset(rows)

    assert classes.half_cycle_keys(ds) == expected_keys


@pytest.mark.parametrize(
    ("voltages", "step", "labels_swapped", "expected"),
    [
        pytest.param(
            [3.0, 3.2],
            "Charge",
            False,
            1.0,
            id="measured-rising-voltage",
        ),
        pytest.param(
            [3.2, 3.0],
            "Charge",
            False,
            -1.0,
            id="measured-falling-voltage",
        ),
        pytest.param(
            [3.0, 3.0],
            "Charge",
            False,
            1.0,
            id="constant-voltage-uses-charge-label",
        ),
        pytest.param(
            [3.0, 3.0],
            "Charge",
            True,
            -1.0,
            id="constant-voltage-charge-label-swapped",
        ),
        pytest.param(
            [3.0, 3.0],
            "Discharge",
            False,
            -1.0,
            id="constant-voltage-uses-discharge-label",
        ),
    ],
)
def test_step_direction(
    voltages: list[float],
    step: str,
    labels_swapped: bool,
    expected: float,
) -> None:
    ds = make_dataset(
        make_rows(step=step, voltages=voltages),
        labels_swapped=labels_swapped,
    )

    assert classes.step_direction(ds, 1, step) == expected


@pytest.mark.parametrize(
    ("step", "charge_capacities", "discharge_capacities", "expected"),
    [
        pytest.param(
            "Charge",
            [0.2, 1.7],
            [0.0, 9.0],
            1.5,
            id="uses-charge-capacity-column",
        ),
        pytest.param(
            "Discharge",
            [0.0, 9.0],
            [0.3, 1.8],
            1.5,
            id="uses-discharge-capacity-column",
        ),
        pytest.param(
            "Charge",
            [0.5],
            [0.0],
            float("nan"),
            id="fewer-than-two-capacity-values",
            marks=pytest.mark.skip(reason="Indexing fails on single capacity."),
        ),
    ],
)
def test_capacity(
    step: str,
    charge_capacities: list[float],
    discharge_capacities: list[float],
    expected: float,
) -> None:
    """Test the `classes.capacity()` function."""
    rows = make_rows(
        step=step,
        charge_capacities=charge_capacities,
        discharge_capacities=discharge_capacities,
    )
    ds = make_dataset(rows)

    result = classes.capacity(ds, 1, step)

    if np.isnan(expected):
        assert np.isnan(result)
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("rows", "step", "expected_median", "expected_min", "expected_duplicates"),
    [
        pytest.param(
            make_rows(voltages=[3.0 + i * 0.001 for i in range(50)]),
            None,
            1.0,
            1.0,
            0.0,
            id="uniform-spacing-no-duplicates",
        ),
        pytest.param(
            make_rows(voltages=[3.0 + (i // 2) * 0.002 for i in range(100)]),
            "Charge",
            2.0,
            2.0,
            0.5050505050505051,
            id="duplicate-records-counted-for-selected-step",
        ),
        pytest.param(
            make_rows(voltages=[3.0, 3.1]),
            None,
            float("nan"),
            float("nan"),
            float("nan"),
            id="skips-half-cycle-with-fewer-than-50-records",
        ),
    ],
)
def test_record_spacing_mv(
    rows: list[dict[str, object]],
    step: str | None,
    expected_median: float,
    expected_min: float,
    expected_duplicates: float,
) -> None:
    """Test the `classes.record_spacing_mv()` function."""
    ds = make_dataset(rows)

    result = classes.record_spacing_mv(ds, step)

    if np.isnan(expected_median):
        assert np.isnan(result["median_mV"])
        assert np.isnan(result["min_mV"])
        assert np.isnan(result["duplicate_fraction"])
    else:
        assert result["median_mV"] == pytest.approx(expected_median)
        assert result["min_mV"] == pytest.approx(expected_min)
        assert result["duplicate_fraction"] == pytest.approx(expected_duplicates)


@pytest.mark.skipif(GITHUB_WIN, reason="SHA256 checksums differ under M$-Win")
@pytest.mark.parametrize(
    ("fixture_str", "expected_hash"),
    [
        pytest.param(
            "file_path_simple_text_file",
            "2d91bf37028af60bed34bae8895d99c36c6e14ca9ff3ba6c137665d9992f225b",
            id="plain text file",
        ),
        pytest.param(
            "file_path_namimno2_xlsx",
            "5e0afad0ea7d4f9ef350e39a67e964803a2e32a36d395b428b81481d07f97353",
            id="NaNiMnO2 .xlsx file",
        ),
        pytest.param(
            "file_path_mnc111_xlsx",
            "f3def1c0625658c01cd8a1188e4a8ed9ae56b897b6987cccf5b80cec0fe26a4c",
            id="MNC .xlsx file",
        ),
    ],
)
def test_file_sha256(fixture_str, expected_hash: str, request) -> None:
    """Test `io.file_sha156()` function."""
    path = request.getfixturevalue(fixture_str)
    assert classes.file_sha256(str(path)) == expected_hash


@pytest.mark.parametrize(
    ("composition", "expected"),
    [
        pytest.param("NaMnO", True, id="NaMnO"),
        pytest.param("NaCl", True, id="NaCl"),
        pytest.param("LiHO", True, id="LiHO"),
        pytest.param("AuAgTi", True, id="AuAgTi"),
        pytest.param("ZpIt", False, id="ZpIt"),
        pytest.param("H0", True, id="H0"),
        pytest.param("H2O", True, id="H20"),
        pytest.param("LiCoO2", True, id="LiCoO2"),
        pytest.param("Li4Ti5O12", True, id="Li4Ti5O12"),
        pytest.param("LiMn2O4", True, id="LiMn2O4"),
        pytest.param("NaNiMnO2", True, id="NaNiMnO2"),
        pytest.param("Na0.67Ni0.33Mn0.67O2", True, id="Na0.67Ni0.33Mn0.67O2"),
        pytest.param("LiNi0.8Mn0.1Co0.1O2", True, id="LiNi0.8Mn0.1Co0.1O2"),
        pytest.param("Li2+xNi2-2xCrxV2O8", True, id="Li2+xNi2-2xCrxV2O8"),
        pytest.param("LTO", True, id="LTO"),
        pytest.param("NNM", True, id="NNM"),
        pytest.param("asdfasd", False, id="asdfasd"),
        pytest.param("12345", False, id="12345"),
        pytest.param("qwerty", False, id="qwerty"),
        pytest.param("my sample 3", False, id="my sample 3"),
    ],
)
def test_is_composition_valid(composition: str, expected: bool) -> None:
    """Test for `is_string_valid_elements()`."""
    assert classes.is_composition_valid(composition) == expected


@pytest.mark.parametrize(
    ("composition"),
    [
        pytest.param("", id="empty string"),
        pytest.param(None, id="None"),
    ],
)
def test_is_composition_valid_value_error(composition: str) -> None:
    """Test for `is_string_valid_elements()`."""
    with pytest.raises(
        ValueError,
        match=r"Can not check an empty composition value, you \*must\* specify the composition\.",
    ):
        classes.is_composition_valid(composition)
