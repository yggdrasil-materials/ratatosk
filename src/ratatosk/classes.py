"""Dataclass definitions."""

from __future__ import annotations

import hashlib
import re
from enum import Enum
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pydantic_settings.sources import InitSettingsSource

import numpy as np
import pandas as pd
import yaml

# import numpy.typing as npt
from loguru import logger

# from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator
from pydantic_settings import (  # pylint: disable=ungrouped-imports
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

import ratatosk

# pylint: disable=too-many-lines

DEFAULT_CONFIG = Path(str(files(ratatosk) / "default_config.yaml"))
DEFAULT_DATA_DICTIONARY = Path(str(files(ratatosk) / "default_dictionary.yaml"))
# We use a consistent ConfigDict across all classes
MODEL_CONFIG = ConfigDict(
    extra="forbid",
    arbitrary_types_allowed=True,
    validate_assignment=True,
    str_strip_whitespace=True,
)

# Regular expression which matches one or two letter symbols used in composition
ELEMENTS = re.compile(
    r"(?:A[cglmrstu]|B[aehikr]?|C[adeflmnorsu]?|D[bsy]|E[rsu]|F[elmr]?|G[ade]"
    r"|H[efgos]?|I[nr]?|Kr?|L[airuv]|M[cdgnot]|N[abdehiop]?|O[gs]?|P[abdmortu]?"
    r"|R[abefghnu]|S[bcegimnr]?|T[abcehilms]|U|V|W|Xe|Yb?|Z[nr])(?![a-z])"
)

# pylint: disable=protected-access


def load_default_yaml(
    yaml_file: str = "default_config.yaml", encoding: str = "utf-8"
) -> dict[str, Any]:
    """
    Load the specified YAML file.

    Parameters
    ----------
    yaml_file : str
        Filename to be loaded, should be part of the `ratatosk` package, typically under `src/ratatosk/`.
    encoding : str
        File encoding, default is `utf-8` and shouldn't need changing.

    Returns
    -------
    dict[str, Any]
        Dictionary representation of the YAML configuration.
    """
    resource = files(ratatosk).joinpath(yaml_file)
    data = yaml.safe_load(resource.read_text(encoding=encoding))
    return data or {}


class CounterMetalDensity(float, Enum):
    """Density (g/cm3) of the counter electrode metals."""

    Li = 0.534  # pylint: disable=invalid-name
    Na = 0.971  # pylint: disable=invalid-name


class DefaultYamlSource(PydanticBaseSettingsSource):
    """
    Settings source backed by the YAML file bundled with the package.

    Parameters
    ----------
    settings_cls : type[BaseSettings]
        Inherited `settings_cls`.
    yaml_file : str
        YAML file to be loaded.
    """

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        yaml_file: str | Path = "default_config.yaml",
    ) -> None:
        """
        Initialise the class.

        Parameters
        ----------
        settings_cls : type[BaseSettings]
            Inherited `settings_cls`.
        yaml_file : str
            YAML file to be loaded.
        """
        super().__init__(settings_cls)
        self.yaml_file = yaml_file

    def get_field_value(self, field, field_name: str) -> tuple[None, str, bool]:  # noqa: ARG002
        """
        Get a field value, required due to inheritance from `PydanticBaseSettingsSource`.

        **NB** Not used directly, `__call__` supplies the complete mapping.

        Parameters
        ----------
        field : str
            Field.
        field_name : str
            Field name to extract.

        Returns
        -------
        tuple[None, str, bool]
            The `field_name` as part of a tuple.
        """
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        """
        Call method for the class.

        Returns
        -------
        dict[str, Any]
            Returns the contents of a YAML file as a dictionary.
        """
        return load_default_yaml(str(self.yaml_file))


class TerminalTrim(BaseModel):
    """A class for type-checking the `terminal_trim` options."""

    model_config = MODEL_CONFIG
    run: bool = Field(default=False, description="Whether to trim half-cycles.")
    fixed_mv: float = Field(default=75.0, description="Fixed mV to trim by.")
    factor: float = Field(default=1.4, description="???")
    max_fraction: float = Field(default=0.1, description="???")
    band_mv: float = Field(default=20.0, description="???")
    interior: tuple[float, float] = Field(default=(0.2, 0.8), description="???")


class Termination(BaseModel):
    """Class for type-checking the `termination` options."""

    model_config = MODEL_CONFIG
    tol_mv: float = Field(default=20.0, description="Tolerance for termination in mV.")
    tol_spreads: float = Field(
        default=5.0, description="Tolerance spread for termination."
    )
    reference_n: int = Field(
        default=10, description="Reference number for termination."
    )


class DqDv(BaseModel):
    """Class for type-checking the `dqdv` options."""

    model_config = MODEL_CONFIG
    computation: str = Field(
        default="histogram",
        description="Differential method, valid values are 'histogram' or 'derivative'",
    )
    bin_mv: float | None = Field(
        default=None,
        description="Voltage bin width for the histogram path in mV. Determines the resolution of the curve.",
    )


class Figure(BaseModel):
    """Class for type-checking the `figure` options."""

    model_config = MODEL_CONFIG
    # ns-rse 2026-10-29 Duplication of theme, choose one and use it
    colour_palette: str = Field(
        default="viridis_r",
        description="Colour palette to use when plotting (default 'viridis_r') should match 'theme'.",
    )
    file_format: str = Field(
        default="png",
        description="Default format for figure output (default is 'png').",
    )

    height_in: float = Field(
        default=5.0,
        description="Figure height in inches applied to every figure produced.",
    )
    histogram_smooth_bins: str | float | None = Field(
        default="auto",
        description="Histogram smoothing of bins, may be 'auto' or a float.",
    )
    histogram_bin_mv: str | float | None = Field(
        default="auto",
        description="Histogram bings in mV, may be 'auto' or a float value.",
    )
    theme: str = Field(
        default="viridis_r",
        description="Theme to plot figures with.",
    )
    width_in: float = Field(
        default=6.73,
        description="Figure width in inches applied to every figure produced.",
    )


class DeadCell(BaseModel):
    """Class for type-checking the `DeadCell` options."""

    model_config = MODEL_CONFIG
    capacity_fraction: float = Field(
        default=0.02, description="Dead cell capacity fraction."
    )
    run: int = Field(default=3, description="Runs to signify a dead cell.")


class TheoreticalCapacity(BaseModel):
    """Class for type-checking the `TheoreticalCapacity` options."""

    model_config = MODEL_CONFIG
    library_formula: str | None = Field(
        default=None, description="Theoretical capacity library formula."
    )
    mah: float | None = Field(default=None, description="Theoretical capacity in mAh.")
    mah_g: float | None = Field(
        default=None, description="Theoretical capacity in mAh/g."
    )
    source: str | None = Field(
        default=None, description="Source of theoretical capacity."
    )


class TheoreticalCharge(BaseModel):
    """Class for type-checking the `TheoreticalCharge` options."""

    model_config = MODEL_CONFIG
    current_ma: float | None = Field(
        default=None, description="Theoretical charge current in mA."
    )
    rate_mah_g: float | None = Field(
        default=None, description="Theoretical charge rate in mAh/g."
    )


class Voltage(BaseModel):
    """Class for type-checking the `Voltage` options."""

    model_config = MODEL_CONFIG
    limit_lower_v_from_file: float | None = Field(
        default=None, description="Lower voltage limit from data."
    )
    limit_upper_v_from_file: float | None = Field(
        default=None, description="Upper voltage limit from data."
    )
    lower_v: float | None = Field(default=None, description="Lower voltage.")
    upper_v: float | None = Field(default=None, description="Upper voltage.")
    window_source: str = Field(
        default="measured from data", description="Source of voltages"
    )


class Spike(BaseModel):
    """Class for type-checking the `Spike` options."""

    model_config = MODEL_CONFIG
    removal: str | None = Field(default="auto", description="Method of spike removal.")
    threshold_multiplier: str | float | None = Field(
        default="auto", description="Threshold multiplier for spike removal."
    )
    window_size: int = Field(default=5, description="Window size.")


class Peak(BaseModel):
    """Class for type-checking the `Peak` options."""

    model_config = MODEL_CONFIG
    min_distance_mv: str | float | None = Field(
        default="auto", description="Minimum distance in mV."
    )
    min_width_mvv: int = Field(default=5, description="Minimum width in mV.")
    prominence_fraction: float = Field(default=0.05, description="Prominence fraction.")


class Electrolyte(BaseModel):
    """Class for type-checking the `Electrolyte` options."""

    model_config = MODEL_CONFIG
    composition: str | None = Field(
        default=None, description="Electrolyte composition."
    )
    volume_ul: float = Field(default=100.0, description="Volume in uL.")


class Electrode(BaseModel):
    """Class for type-checking the `Electrode` options."""

    model_config = MODEL_CONFIG
    area_cm2: float | None = Field(default=None, description="Electrode area in cm2.")
    diameter_mm: float | None = Field(
        default=12.0, description="Electrode diameter in mm."
    )
    type: str | None = Field(
        default="Positive",
        description="Electrode type (either 'Positive' or 'Negative').",
    )


class CounterElectrode(BaseModel):
    """Class for type-checking the `CounterElectrode` options."""

    model_config = MODEL_CONFIG
    mass_mg: float | None = Field(default=None, description="Mass in mg.")
    measured: bool | None = Field(
        default=None,
        description="Whether the Counter Electrode features were measured.",
    )
    diameter_mm: float | None = Field(
        default=16.0, description="Electrode diameter in mm."
    )
    thickness_mm: float | None = Field(
        default=0.5, description="Electrode diameter in mm."
    )
    metal: str | None = Field(
        default=None,
        description="Metal type of counter electrode.",
        pattern=r"Li|Na",
    )
    metal_density: float | None = Field(default=None, description="Metal density.")
    metal_source: str | None = Field(
        default="assumed",
        description="Source of metal type of counter electrode (default is 'assumed').",
    )


class Charge(BaseModel):
    """Class for type-checking the `Charge` options."""

    model_config = MODEL_CONFIG
    drawn: bool | None = Field(default=None, title="Whether the charge occurred.")
    hi_first: float | None = Field(default=None, title="DESCRIPTION REQUIRED")
    hi_last: float | None = Field(default=None, title="DESCRIPTION REQUIRED")
    hi_spread_mv: float | None = Field(default=None, title="DESCRIPTION REQUIRED")
    lo_first: float | None = Field(default=None, title="DESCRIPTION REQUIRED")
    lo_last: float | None = Field(default=None, title="DESCRIPTION REQUIRED")
    lo_spread_mv: float | None = Field(default=None, title="DESCRIPTION REQUIRED")
    n: int | None = Field(default=None, title="Number of events.")


class VoltageEnvelope(BaseModel):
    """Class for type-checking the `VoltageEnvelope` options."""

    model_config = MODEL_CONFIG
    charge: Charge = Field(default_factory=Charge, title="Charge statistics.")
    dicharge: Charge = Field(default_factory=Charge, title="Discharge statistics.")


class Active(BaseModel):
    """Class for type-checking the `Active` options."""

    model_config = MODEL_CONFIG
    fraction: float = Field(default=0.8, description="Active fraction")
    loading_mg_cm2: float | None = Field(
        default=None, description="Active loading in mg/cm2."
    )
    material_mass_mg: float | None = Field(
        default=None, description="Active material mass in mg."
    )


class Parameters(BaseSettings):
    """Parameters for analysis."""

    model_config = SettingsConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        validate_assignment=True,
        str_strip_whitespace=True,
    )
    base_dir: Path = Field(default=Path("./"), description="Base directory.")
    output_dir: Path = Field(
        default=Path("./output/"),
        description="Path to save the output to, default is './output/'.",
    )
    log_level: str = Field(default="info", description="Log level")
    cores: int = Field(
        default=2, description="Cores to run optimisation on in parallel."
    )
    file_ext: str = Field(
        default="xlsx", description="File extension of battery monitoring results."
    )
    blend: list[float] = Field(
        default_factory=lambda: [80.0, 10.0, 10.0], title="Blend."
    )
    composition: str | None = Field(default=None, description="Battery composition.")
    counter_electrode: CounterElectrode = Field(
        default_factory=CounterElectrode, description="Counter electrode."
    )
    cycling_verbose: bool = Field(
        default=True, description="How much of the cycling is reported."
    )
    electrode: Electrode | None = Field(
        default_factory=Electrode, title="Electrode data.", description="FIXME"
    )
    electrolyte: Electrolyte = Field(
        default_factory=Electrolyte, description="Electrolyte composition."
    )
    figure: Figure = Field(
        default_factory=Figure, description="Figure plotting options."
    )
    key_cycles: list[int] = Field(
        default=[1, 5, 10, 20, 30, 40, 50],
        description="Key cycles to summarise and plot.",
    )
    max_cycle: int | None = Field(
        default=None,
        description="Cap the analysis at the given cycle, default is 'None' which includes all cycles.",
    )
    power_energy_analysis: bool = Field(
        default=True, description="Whether to run power energy analysis."
    )
    qc_cycle: int = Field(
        default=3,
        description="Which cycle the preprocessing quality control figure shows raw against.",
    )
    reference_cycle: int = Field(default=2, description="Reference cycle.")
    run_peak_fitting: bool = Field(
        default=True, description="Whether to fit the dQ/dV peaks."
    )
    separator_type: str | None = Field(default=None, description="Separator type.")
    shoulder_detection: bool = Field(
        default=True, description="Whether to enable shoulder detection."
    )
    termination: Termination = Field(
        default_factory=Termination, description="Termination configuration options."
    )
    theoretical_capacity: TheoreticalCapacity = Field(
        default_factory=TheoreticalCapacity,
        description="Theoretical capacity configuration options.",
    )
    theoretical_charge: TheoreticalCharge = Field(
        default_factory=TheoreticalCharge,
        description="Theoretical charge configuration options.",
    )
    tracking_tolerance_mv: float = Field(
        default=80.0, description="Tracking tolerance in mV."
    )

    # Used to select the YAML source, not as an application setting.
    config_file: Path | None = Field(default=None, exclude=True)

    def model_post_init(self, context, /) -> None:  # noqa: ARG002, pylint: disable=used-before-assignment
        """
        Derive attributes from the data.

        Parameters
        ----------
        context : Any
            Context.
        """
        self.electrode.area_cm2 = (self.electrode.diameter_mm / 20) ** 2 * np.pi
        self.counter_electrode.measured = self.counter_electrode is not None
        if (
            not self.counter_electrode.measured
            and self.counter_electrode.metal is not None
        ):
            self.counter_electrode.mass_mg = (
                np.pi
                * (self.counter_electrode.diameter_mm / 20)
                ** 2  # area cm2 (mm -> cm radius)
                * (self.counter_electrode.thickness_mm / 10)  # thickness cm
                * CounterMetalDensity[self.counter_electrode.metal]  # g/cm3
                * 1000  # g -> mg
            )

    @field_validator("composition")
    @classmethod
    def check_composition(cls, composition: str | None) -> str | None:
        """
        Validate the composition.

        This is used in preference over the `Field(..., pattern=ELEMENTS)` parameter as it allows a more explicit
        message that the composition is invalid. Using `Field(..., pattern=ELEMENTS)` would require anchoring the regex
        (encapsulating in `^...$`) and would simply read `Strings should match pattern...` which users may find
        confusing.

        Parameters
        ----------
        composition : str, optional
            Composition to be checked.

        Returns
        -------
        str | None
            Returns the `composition` if it is a valid combination of periodic elements or `None`.

        Raises
        ------
        ValueError
            If the `composition` is not made of valid periodic elements.
        """
        if composition is None:
            return composition
        if not is_composition_valid(composition):
            error_msg = f"Invalid composition: {composition!r}"
            raise ValueError(error_msg)
        return composition

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """
        Customize the sources used to populate settings.

        Parameters
        ----------
        settings_cls : type[BaseSettings]
            The settings class being configured.
        init_settings : PydanticBaseSettingsSource
            Source for values passed to the settings constructor.
        env_settings : PydanticBaseSettingsSource
            Source for environment-variable values.
        dotenv_settings : PydanticBaseSettingsSource
            Source for values loaded from a dotenv file.
        file_secret_settings : PydanticBaseSettingsSource
            Source for values loaded from secret files.

        Returns
        -------
        tuple[PydanticBaseSettingsSource, ...]
            Settings sources ordered from highest to lowest priority.
        """
        custom_file = cast("InitSettingsSource", init_settings).init_kwargs.get(
            "config_file"
        )
        yaml_source = (
            YamlConfigSettingsSource(settings_cls, yaml_file=Path(custom_file))
            if custom_file is not None
            else DefaultYamlSource(settings_cls)
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            yaml_source,
            file_secret_settings,
        )


class FileStructures(BaseSettings):
    """Data Dictionary for file structures."""

    # ns-rse 2026-11-06 : Set this to be a dataclass/BaseModel Neware as is done for Parameters which makes validating
    # values easy
    neware: dict[str, Any] | None = Field(
        default=None, description="Neware data dictionary."
    )
    specific_capacity_library: dict[str, dict[str, float | str | list[str]]] | None = (
        Field(
            default=None,
            title="Specific capacity library",
            description="Derived from Ratatosks `default_dictionary.yaml`.",
        )
    )
    # Used to select the YAML source, not as an application setting.
    config_file: Path | None = Field(
        default=DEFAULT_DATA_DICTIONARY, description="Path to the configuration file."
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """
        Customize the sources used to populate settings.

        Parameters
        ----------
        settings_cls : type[BaseSettings]
            The settings class being configured.
        init_settings : PydanticBaseSettingsSource
            Source for values passed to the settings constructor.
        env_settings : PydanticBaseSettingsSource
            Source for environment-variable values.
        dotenv_settings : PydanticBaseSettingsSource
            Source for values loaded from a dotenv file.
        file_secret_settings : PydanticBaseSettingsSource
            Source for values loaded from secret files.

        Returns
        -------
        tuple[PydanticBaseSettingsSource, ...]
            Settings sources ordered from highest to lowest priority.
        """
        custom_file = cast("InitSettingsSource", init_settings).init_kwargs.get(
            "config_file"
        )
        yaml_source = (
            YamlConfigSettingsSource(settings_cls, yaml_file=Path(custom_file))
            if custom_file is not None
            else DefaultYamlSource(settings_cls, yaml_file=DEFAULT_DATA_DICTIONARY)
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            yaml_source,
            file_secret_settings,
        )


class Dataset(BaseModel):
    """
    One cell's data, in acquisition order, plus what is known about it.

    `df` is never re-sorted. Acquisition order is the only order in which
    "what happened next" is answerable, and three of this project's defects
    came from code that sorted by voltage and then asked a time-ordered
    question.
    """

    model_config = MODEL_CONFIG
    name: Path = Field(description="Filename data is derived from.")
    df: pd.DataFrame = Field(description="Dataframe of battery charge cycle data.")
    clean_df: pd.DataFrame | None = Field(
        default=None, description="Cleaned dataframe of battery charge cycle data."
    )
    meta: dict = Field(
        default={}, description="Metadata on the battery charging cycle."
    )
    electrode_type: str = Field(
        default="Positive",
        description="Electrode type, either 'Positive' or 'Negative'.",
    )
    labels_swapped: bool = Field(
        default=False, description="Whether electrode labels have been swapped or not."
    )
    source_path: Path = Field(description="Path to the original file.")
    source_sha256: str = Field(
        default="", description="SHA256 checksum of the original file."
    )
    active: Active | None = Field(
        default_factory=Active, title="Active parameters", description="FIXME"
    )
    battery_chemistry: str | None = Field(default=None, title="Battery chemistry.")
    cell_id: str | None = Field(default=None, title="Cell ID.")
    charge_current_a_from_file: float | None = Field(
        default=None, description="Charge current from file."
    )
    charge_rate_c: float | None = Field(
        default=None, description="Charge rate current."
    )
    composition: str | None = Field(default=None, description="Battery composition.")
    cycle_count: int | None = Field(default=None, description="Cycle count.")
    dead_cell: DeadCell = Field(
        default_factory=DeadCell, description="Dead cell configuration options."
    )
    discharge_current_a_from_file: float | None = Field(
        default=None, description="Discharge current A from file."
    )
    dqdv: DqDv = Field(default_factory=DqDv, description="dq/dv configuration options.")
    edge_exclusion_mv: float | None = Field(
        default=50, description="Edge exclusion in mV."
    )
    fit_unresolved: bool = Field(
        default=True,
        description="Fit a dataset whose reference cycle says its peaks are not resolvable.",
    )
    peak: Peak = Field(default_factory=Peak, description="Peak fitting options.")
    polyorder: int = Field(default=3, description="Polyorder.")
    rebin_width_mv: str | int | None = Field(
        default="auto", description="Rebin width, either 'auto' or an integer."
    )
    second_smooth_window: str | int | None = Field(
        default="auto",
        description="Second order smoothing window, either 'auto' or an integer.",
    )
    smoothing_window: str | int | None = Field(
        default="auto", description="Smoothing window, either 'auto' or an integer."
    )
    spike: Spike = Field(
        default_factory=Spike, description="Spike configuration options."
    )
    stop_fitting_at_death: bool = Field(
        default=True,
        description="Stop fitting once the cell has stopped delivering charge.",
    )
    terminal_trim: TerminalTrim = Field(
        default_factory=TerminalTrim,
        description="Terminal trimming configuration options.",
    )
    test_start_date: str | None = Field(default=None, description="Test start date")

    theoretical_capacity: TheoreticalCapacity = Field(
        default_factory=TheoreticalCapacity,
        description="Theoretical capacity configuration options.",
    )
    theoretical_charge: TheoreticalCharge = Field(
        default_factory=TheoreticalCharge,
        description="Theoretical charge configuration options.",
    )
    total_electrode_coating_mg: float | None = Field(
        default=None, description="Total electrode coating in mg"
    )
    total_loading_mg_cm2: float | None = Field(
        default=None, description="Total loading in mg/cm2"
    )
    voltage: Voltage = Field(default_factory=Voltage, title="Voltage")
    voltage_envelope: VoltageEnvelope = Field(
        default_factory=VoltageEnvelope, title="Voltage envelope."
    )
    parameters: Parameters | None = Field(
        default_factory=Parameters,
        title="User specified parameters, if not specified defaults are loaded.",
    )
    # The half-cycles of `clean_df`, split once; read through the accessor methods.
    _half_cycle_cache: dict[tuple[int, str], pd.DataFrame] = PrivateAttr(
        default_factory=dict
    )

    _required_cols = ("Voltage", "Cycle", "Step", "dQ/dV")

    def model_post_init(self, context, /) -> None:  # noqa: ARG002
        """
        Derive attributes from the data.

        The checksum, cleaned dataframe and half-cycle mapping are calculated once. The accessor methods
        (`half_cycles`, `half_cycle`, `half_cycle_keys`, `step_direction`, `capacity`, `record_spacing_mv`) call the
        module-level dataframe-based functions with this dataset's data, so those functions can also be used and tested
        on plain dataframes.

        Parameters
        ----------
        context : Any
            Context.
        """
        self.source_sha256 = file_sha256(self.source_path)
        self.clean_df = clean(df=self.df, required_cols=self._required_cols)
        self._half_cycle_cache = half_cycles(self.clean_df)
        logger.info(f"[{self.name}] : Dataset cleaned.")
        self.theoretical_capacity = self.parameters.theoretical_capacity
        self.theoretical_charge = self.parameters.theoretical_charge
        self.active.material_mass_mg = self.meta.get("active_material_mass_mg")
        self.voltage.limit_lower_v_from_file = self.meta.get("voltage_lower_V")
        self.voltage.limit_upper_v_from_file = self.meta.get("voltage_upper_V")
        self.cycle_count = self.meta.get("cycle_count")

    def half_cycles(self) -> dict[tuple[int, str], pd.DataFrame]:
        """
        Get every half-cycle's cleaned records.

        Returns
        -------
        dict[tuple[int, str], pd.DataFrame]
            Records keyed by ``(cycle, step)``, each in acquisition order; from `half_cycles`.
        """
        return self._half_cycle_cache

    def half_cycle(self, cycle: int, step: str) -> pd.DataFrame:
        """
        Get one half-cycle's cleaned records.

        Parameters
        ----------
        cycle : int
            Cycle number.
        step : str
            Step label, such as ``"Charge"`` or ``"Discharge"``.

        Returns
        -------
        pd.DataFrame
            The half-cycle's records in acquisition order, or an empty dataframe with the cleaned columns if the dataset
            has no such half-cycle; from `extract_cycle_step`.
        """
        columns = self.clean_df.columns if self.clean_df is not None else None
        return extract_cycle_step(self._half_cycle_cache, cycle, step, columns=columns)

    def step_direction(self, cycle: int, step: str) -> float:
        """
        Determine whether the voltage rises or falls during one half-cycle.

        MEASURED from the half-cycle's own voltages, never read off the step label, which on an anode with swapped labels
        is the opposite of the direction of travel; the label is used only when the net change is too small to resolve.

        Parameters
        ----------
        cycle : int
            Cycle number.
        step : str
            Step label.

        Returns
        -------
        float
            ``1.0`` if the voltage rises, ``-1.0`` if it falls; from `step_direction`.
        """
        return step_direction(self.half_cycle(cycle, step), step, self.labels_swapped)

    def capacity(self, cycle: int, step: str) -> float:
        """
        Calculate the charge passed during one half-cycle, from the cycler's own counter.

        Parameters
        ----------
        cycle : int
            Cycle number.
        step : str
            Step label; a label beginning with ``"c"`` reads ``Charge_Capacity``, any other ``Discharge_Capacity``.

        Returns
        -------
        float
            Capacity in mAh/g, or NaN if the column is absent or has fewer than two finite values; from `capacity`.
        """
        return capacity(self.half_cycle(cycle, step), step)

    def record_spacing_mv(self, step: str | None = None) -> dict[str, float]:
        """
        Summarise the voltage spacing between consecutive records.

        Parameters
        ----------
        step : str | None
            Include only half-cycles with this step label; all steps when None.

        Returns
        -------
        dict[str, float]
            ``median_mV``, ``min_mV`` and ``duplicate_fraction``, NaN where no half-cycle qualifies; from
            `record_spacing_mv`.
        """
        return record_spacing_mv(self._half_cycle_cache, step)

    def half_cycle_keys(self) -> list[tuple[int, str]]:
        """
        List the half-cycles in the dataset.

        Returns
        -------
        list[tuple[int, str]]
            ``(cycle, step)`` of every half-cycle, from `half_cycle_keys`.
        """
        return half_cycle_keys(self._half_cycle_cache)

    @field_validator("composition")
    @classmethod
    def check_composition(cls, composition: str | None) -> str | None:
        """
        Validate the composition.

        This is used in preference over the `Field(..., pattern=ELEMENTS)` parameter as it allows a more explicit
        message that the composition is invalid. Using `Field(..., pattern=ELEMENTS)` would require anchoring the regex
        (encapsulating in `^...$`) and would simply read `Strings should match pattern...` which users may find
        confusing.

        Parameters
        ----------
        composition : str, optional
            Composition to be checked.

        Returns
        -------
        str | None
            Returns the `composition` if it is a valid combination of periodic elements or `None`.

        Raises
        ------
        ValueError
            If the `composition` is not made of valid periodic elements.
        """
        if composition is None:
            error_msg = f"Composition is missing : {composition!r}"
            raise ValueError(error_msg)
        if not is_composition_valid(composition):
            error_msg = f"Invalid composition : {composition!r}"
            raise ValueError(error_msg)
        return composition


def clean(df: pd.DataFrame, required_cols: list[str] | set[str]) -> pd.DataFrame:
    """
    Return rows that have values for the required columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataframe to be filtered.
    required_cols : list[str] | set[str]
        Columns that must not be missing. Columns absent from `df` are ignored.

    Returns
    -------
    pandas.DataFrame
        Rows from `df` with no missing values in the required columns.
    """
    cols = [c for c in required_cols if c in df.columns]
    return df.dropna(subset=cols)


def half_cycles(df: pd.DataFrame) -> dict[tuple[int, str], pd.DataFrame]:
    """
    Split a dataframe into half-cycle dataframes keyed by cycle and step.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned dataframe with `Cycle` and `Step` columns.

    Returns
    -------
    dict[tuple[int, str], pandas.DataFrame]
        Mapping from `(cycle, step)` pairs to dataframes, sorted by cycle then step. Each dataframe preserves the
        acquisition (row) order of `df`. Empty if `df` lacks either the `Cycle` or `Step` column.
    """
    if not {"Cycle", "Step"} <= set(df.columns):
        return {}
    return {
        (int(c), str(s)): d for (c, s), d in df.groupby(["Cycle", "Step"], sort=True)
    }


def extract_cycle_step(
    half_cycles: dict[tuple[int, str], pd.DataFrame],  # pylint: disable=redefined-outer-name
    cycle: int,
    step: str,
    columns: pd.Index | list[str] | None = None,
) -> pd.DataFrame:
    """
    Return the data for one cycle and step.

    Parameters
    ----------
    half_cycles : dict[tuple[int, str], pandas.DataFrame]
        Half-cycle mapping as returned by `half_cycles()`.
    cycle : int
        Cycle number.
    step : str
        Step label, such as `"Charge"` or `"Discharge"`.
    columns : pandas.Index | list[str], optional
        Columns for the empty dataframe returned when the pair is absent. If `None`, the columns of the first
        half-cycle are used, or no columns if `half_cycles` is empty.

    Returns
    -------
    pandas.DataFrame
        Dataframe for the requested cycle and step, or an empty dataframe with `columns` if the pair is absent.
    """
    key = (int(cycle), str(step))
    if key in half_cycles:
        return half_cycles[key]
    if columns is None:
        columns = next(iter(half_cycles.values())).columns if half_cycles else []
    return pd.DataFrame(columns=columns)


def half_cycle_keys(
    half_cycles: dict[tuple[int, str], pd.DataFrame],  # pylint: disable=redefined-outer-name
) -> list[tuple[int, str]]:
    """
    Return the available cycle and step pairs.

    Parameters
    ----------
    half_cycles : dict[tuple[int, str], pandas.DataFrame]
        Half-cycle mapping as returned by `half_cycles()`.

    Returns
    -------
    list[tuple[int, str]]
        Available `(cycle, step)` pairs in the ordering of `half_cycles`.
    """
    return list(half_cycles)


def step_direction(df: pd.DataFrame, step: str, labels_swapped: bool = False) -> float:
    """
    Determine whether voltage rises or falls during a half-cycle.

    The direction is measured from the first and last finite voltage values. If the net change is too small to
    resolve, direction is inferred from the step label and adjusted when electrode labels have been swapped.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataframe for a single half-cycle with a `Voltage` column, in acquisition order.
    step : str
        Step label of the half-cycle.
    labels_swapped : bool
        Whether electrode labels have been swapped, default `False`.

    Returns
    -------
    float
        `1.0` if voltage rises or is inferred to rise, or `-1.0` if it falls or is inferred to fall.
    """
    v = (
        pd.to_numeric(df["Voltage"], errors="coerce").to_numpy()
        if "Voltage" in df.columns
        else np.array([])
    )
    v = v[np.isfinite(v)]

    if v.size >= 2:
        net = float(v[-1] - v[0])
        if abs(net) > 1e-4:
            return 1.0 if net > 0 else -1.0

    implied = 1.0 if str(step).lower().startswith("c") else -1.0
    return -implied if labels_swapped else implied


def capacity(df: pd.DataFrame, step: str) -> float:
    """
    Calculate charge passed during a half-cycle from the cycler's counter.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataframe for a single half-cycle.
    step : str
        Step label. Labels beginning with `"c"` use the `Charge_Capacity` column; other labels use the
        `Discharge_Capacity` column.

    Returns
    -------
    float
        Difference between the maximum and minimum finite capacity values, or `nan` if the required column is absent
        or fewer than two finite values are available.
    """
    col = (
        "Charge_Capacity" if str(step).lower().startswith("c") else "Discharge_Capacity"
    )
    if col not in df.columns:
        return float("nan")

    q = pd.to_numeric(df[col], errors="coerce").to_numpy()
    q = q[np.isfinite(q)]
    return float(np.max(q) - np.min(q)) if q.size >= 2 else float("nan")


def record_spacing_mv(
    half_cycles: dict[tuple[int, str], pd.DataFrame],  # pylint: disable=redefined-outer-name
    step: str | None = None,
) -> dict[str, float]:
    """
    Summarize consecutive voltage-record spacing.

    Only half-cycles with at least 50 finite voltage records are included. Duplicate records are counted where
    consecutive voltages are identical; spacing statistics use only non-zero absolute voltage differences.

    Parameters
    ----------
    half_cycles : dict[tuple[int, str], pandas.DataFrame]
        Half-cycle mapping as returned by `half_cycles()`.
    step : str or None, optional
        If provided, include only half-cycles with this step label. By default, all steps are included.

    Returns
    -------
    dict[str, float]
        Dictionary containing `"median_mV"`, `"min_mV"`, and `"duplicate_fraction"`. If no eligible non-zero voltage
        differences are found, the values are `nan`.
    """
    diff_voltage, zeros, total = [], 0, 0

    for (_cycle, _step), df in half_cycles.items():
        if step is not None and _step != step:
            continue
        if "Voltage" not in df.columns:
            continue

        voltage = pd.to_numeric(df["Voltage"], errors="coerce").to_numpy()
        voltage = voltage[np.isfinite(voltage)]
        if voltage.size < 50:
            continue

        voltage_difference = np.abs(np.diff(voltage))
        zeros += int((voltage_difference == 0).sum())
        total += voltage_difference.size
        voltage_non_zero = voltage_difference[voltage_difference > 0]
        if voltage_non_zero.size:
            diff_voltage.append(voltage_non_zero)

    if not diff_voltage:
        return {
            "median_mV": float("nan"),
            "min_mV": float("nan"),
            "duplicate_fraction": float("nan"),
        }

    all_non_zero = np.concatenate(diff_voltage) * 1000.0
    return {
        "median_mV": float(np.median(all_non_zero)),
        "min_mV": float(all_non_zero.min()),
        "duplicate_fraction": zeros / total if total else float("nan"),
    }


def file_sha256(path: str | Path, block: int = 1 << 20) -> str:
    """Calculate SHA256 checksum for a given file.

    Parameters
    ----------
    path : str | Path
        Path to file.
    block : int
        Block size for reading file in chunks.

    Returns
    -------
    str
        SHA256 checksum for the file.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def is_composition_valid(composition: str | None) -> bool:
    """Check if a composition consists of valid elements.

    Parameters
    ----------
    composition : str
        The composition string to be checked.

    Returns
    -------
    bool
        Logical indicator of whether the composition is a valid combination of the 118 periodic elements.

    Examples
    --------
    >>> from ratatosk.classes import is_element_string
    >>>
    >>> composition = "NaMnO"
    >>> is_element_string(composition)
    >>>
    >>> lots_of_compositions = ["NaMnO", "BeOCa", "CHO", "XaRgX"]
    >>> [is_element_string(composition) for composition in lots_of_compositions]
    """
    if composition:
        return ELEMENTS.search(composition) is not None
    error_msg = (
        "Can not check an empty composition value, you *must* specify the composition."
    )
    raise ValueError(error_msg)


# def theoretical_capacity(ds: Dataset) -> None:
#     """
#     Derive the theoretical capacity attributes.

#     Parameters
#     ----------
#     ds : Dataset
#         Dataset to analyze.
#     """
#     ds.mah = ds.mass_
