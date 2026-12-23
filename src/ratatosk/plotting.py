"""
Plotting stage: every figure of one dataset, drawn once all of its calculations are done.

The figures themselves are drawn by `ratatosk.plots` (dQ/dV and peaks) and `ratatosk.cycling` (capacity, voltage, energy
and rate), which take the dictionaries the notebook passed between its cells. This stage builds those dictionaries from
the results of the other stages and calls each figure in the order the notebook does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from ratatosk import classes, cycling, plots

if TYPE_CHECKING:
    from pathlib import Path

    from ratatosk.detect import Detection
    from ratatosk.integrity import IntegrityResult
    from ratatosk.peak_fitting import FittingResult
    from ratatosk.preprocess import PreprocessResult
    from ratatosk.tracking import TrackingResult

STEPS = ("Charge", "Discharge")


def _configuration(dataset: classes.Dataset) -> classes.Parameters:
    """
    Read the configuration a dataset is analysed with.

    Parameters
    ----------
    dataset : classes.Dataset
        The dataset.

    Returns
    -------
    classes.Parameters
        Its configuration, or the default one if it has none.
    """
    return dataset.parameters or classes.Parameters()


def charge_rate(rate_protocol: dict[str, Any]) -> float | None:
    """
    Find the C-rate the cell started at, for the captions.

    Parameters
    ----------
    rate_protocol : dict[str, Any]
        The rates the cell was cycled at, from ``cycling.rate_protocol``.

    Returns
    -------
    float | None
        The rate of the first block, or None when it could not be measured.
    """
    blocks = rate_protocol.get("blocks") or []
    return cycling.snap_crate(blocks[0].get("c_rate")) if blocks else None


def figure_parameters(
    dataset: classes.Dataset, checked: IntegrityResult, rate_protocol: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """
    Collect the settings the figures read, under the names the notebook gave them.

    Parameters
    ----------
    dataset : classes.Dataset
        The dataset, with its configuration.
    checked : IntegrityResult
        The integrity stage's result, for the cycles that were not completed.
    rate_protocol : dict[str, Any]
        The rates the cell was cycled at, from ``cycling.rate_protocol``.

    Returns
    -------
    dict[str, dict[str, Any]]
        The settings, by dataset name.
    """
    parameters = _configuration(dataset)
    active = dataset.active or classes.Active()
    electrode = parameters.electrode or classes.Electrode()
    voltage = dataset.voltage
    settings = {
        "active_fraction": active.fraction,
        "active_material_mass_mg": active.material_mass_mg,
        "blend": "/".join(f"{share:g}" for share in parameters.blend),
        "counter_electrode_metal": parameters.counter_electrode.metal,
        "counter_electrode_metal_source": parameters.counter_electrode.metal_source,
        "electrode_diameter_mm": electrode.diameter_mm,
        "file_format": parameters.figure.file_format,
        "incomplete_cycles": sorted({cycle for cycle, _ in checked.not_measurements}),
        "power_energy_analysis": parameters.power_energy_analysis,
        "rate_protocol": rate_protocol,
        "theoretical_capacity_mAh_g": dataset.theoretical_capacity.mah_g,
        "voltage_lower_V": voltage.lower_v or voltage.limit_lower_v_from_file,
        "voltage_upper_V": voltage.upper_v or voltage.limit_upper_v_from_file,
    }
    return plots.as_user_parameters(
        dataset,
        composition=dataset.composition or parameters.composition,
        cell_id=dataset.cell_id,
        key_cycles=parameters.key_cycles,
        colour_palette=parameters.figure.colour_palette,
        battery_chemistry=dataset.battery_chemistry,
        charge_rate_c=charge_rate(rate_protocol),
        **settings,
    )


def cycling_figures(
    dataset: classes.Dataset,
    checked: IntegrityResult,
    settings: dict[str, dict[str, Any]],
    output_dir: Path,
) -> None:
    """
    Tabulate the cycling performance and draw its figures.

    Parameters
    ----------
    dataset : classes.Dataset
        The dataset.
    checked : IntegrityResult
        The integrity stage's result, for the half-cycle that was running when the file was exported.
    settings : dict[str, dict[str, Any]]
        The figures' settings, from `figure_parameters`.
    output_dir : Path
        Directory to save the figures and tables in.
    """
    records = {str(dataset.name): dataset.df}
    options = {
        "save_location": output_dir,
        "verbose": _configuration(dataset).cycling_verbose,
    }
    tables = cycling.cycling_summary(
        records,
        settings,
        in_progress={str(dataset.name): checked.not_measurements},
        **options,
    )
    # `comparative_capacity` is left out: it compares datasets, and there is one here.
    for draw in (
        cycling.voltage_profiles,
        cycling.voltage_profiles_key,
        cycling.cycle_life,
        cycling.capacity_retention,
        cycling.fade_rate,
        cycling.power_and_energy,
        cycling.average_discharge_voltage,
        cycling.energy_efficiency,
        cycling.rate_capability,
    ):
        draw(records, settings, all_cycle_tables=tables, **options)


def dqdv_figures(
    curves: dict[str, dict[str, Any]],
    settings: dict[str, dict[str, Any]],
    output_dir: Path,
    *,
    qc_cycle: int,
) -> None:
    """
    Draw the dQ/dV curves of every cycle, and the preprocessing of one of them.

    Parameters
    ----------
    curves : dict[str, dict[str, Any]]
        The processed curves, from ``plots.as_processed_dqdv``.
    settings : dict[str, dict[str, Any]]
        The figures' settings, from `figure_parameters`.
    output_dir : Path
        Directory to save the figures in.
    qc_cycle : int
        The cycle whose raw and processed curves are compared.
    """
    plots.plot_dqdv_all_cycles(curves, settings, save_location=output_dir)
    plots.plot_dqdv_key_cycles_combined(curves, settings, save_location=output_dir)
    plots.plot_dqdv_key_cycles_split(curves, settings, save_location=output_dir)
    plots.plot_preprocessing_qc(
        curves, settings, cycle=qc_cycle, save_location=output_dir
    )
    for step in STEPS:
        plots.plot_dqdv_waterfall(curves, settings, step=step, save_location=output_dir)
        # Once with the edge of the measured range drawn, and once plain.
        for envelope, suffix in ((True, ""), (False, "_plain")):
            plots.plot_dqdv_heatmap(
                curves,
                settings,
                step=step,
                save_location=output_dir,
                envelope=envelope,
                suffix=suffix,
            )


def peak_figures(  # pylint: disable=too-many-arguments
    curves: dict[str, dict[str, Any]],
    settings: dict[str, dict[str, Any]],
    output_dir: Path,
    *,
    signals: dict[tuple[int, str], Any],
    detection: Detection,
    fitted: FittingResult,
    tracked: TrackingResult,
) -> None:
    """
    Draw the detected peaks and, where the peaks were fitted, the fits and what was tracked from them.

    Parameters
    ----------
    curves : dict[str, dict[str, Any]]
        The processed curves, from ``plots.as_processed_dqdv``.
    settings : dict[str, dict[str, Any]]
        The figures' settings, from `figure_parameters`.
    output_dir : Path
        Directory to save the figures in.
    signals : dict[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal, keyed by ``(cycle, step)``.
    detection : Detection
        The detected peaks.
    fitted : FittingResult
        The fitting stage's result.
    tracked : TrackingResult
        The tracking stage's result.
    """
    name = detection.name
    peaks = plots.as_detected_peaks(detection)
    plots.plot_detected_peaks(curves, peaks, settings, save_location=output_dir)
    if tracked.parameters.empty:
        logger.info(
            f"[{name}] : no fitted peaks, so there are no fit or tracking figures"
        )
        return
    fits = plots.as_fit_results(fitted.results, signals, tracked.parameters, name=name)
    histories = plots.as_tracked(tracked.tracking)
    plots.plot_fit_quality(curves, peaks, fits, settings, save_location=output_dir)
    plots.plot_tracked_trends(histories, settings, save_location=output_dir)
    separations = {
        name: {
            "delta_v_df": tracked.delta_v.df,
            "delta_v_changes": tracked.delta_v.changes,
        }
    }
    plots.plot_delta_v(separations, settings, save_location=output_dir)
    plots.plot_capacity_attribution(
        {name: tracked.attribution}, histories, settings, save_location=output_dir
    )


def run(  # pylint: disable=too-many-arguments
    dataset: classes.Dataset,
    preprocessed: PreprocessResult,
    checked: IntegrityResult,
    detection: Detection,
    fitted: FittingResult,
    tracked: TrackingResult,
    *,
    output_dir: Path,
) -> None:
    """
    Run the plotting stage on one dataset.

    Nothing is calculated here that another stage reads, so it comes last. Reproduces the figures of the notebook's
    Cells 6 to 9 and 12, apart from those that compare datasets.

    Parameters
    ----------
    dataset : classes.Dataset
        The dataset, with its configuration.
    preprocessed : PreprocessResult
        The preprocessing stage's result.
    checked : IntegrityResult
        The integrity stage's result.
    detection : Detection
        The detected peaks.
    fitted : FittingResult
        The fitting stage's result.
    tracked : TrackingResult
        The tracking stage's result.
    output_dir : Path
        Directory to save the figures in, which is made if it is missing.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = _configuration(dataset)
    plots.set_figure_size(parameters.figure.width_in, parameters.figure.height_in)
    settings = figure_parameters(dataset, checked, tracked.rate_protocol)
    curves = plots.as_processed_dqdv(
        dataset,
        preprocessed.signals,
        preprocessed.params,
        window=preprocessed.window,
        profile=preprocessed.profile,
    )
    cycling_figures(dataset, checked, settings, output_dir)
    dqdv_figures(curves, settings, output_dir, qc_cycle=parameters.qc_cycle)
    peak_figures(
        curves,
        settings,
        output_dir,
        signals=preprocessed.signals,
        detection=detection,
        fitted=fitted,
        tracked=tracked,
    )
    logger.info(f"[{dataset.name}] : figures saved to {output_dir}")
