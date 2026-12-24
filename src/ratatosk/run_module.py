"""Process multiple files parallel."""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import UTC, datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from pkgutil import get_data
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
from art import tprint
from loguru import logger
from ruamel.yaml import YAML
from tqdm import tqdm

from ratatosk import (
    RATATOSK_BASE_VERSION,
    RATATOSK_COMMIT,
    assessment,
    classes,
    config,
    detection,
    integrity,
    io,
    logs,
    peak_fitting,
    plotting,
    preprocess,
    tracking,
)

if TYPE_CHECKING:
    import argparse

    import pandas as pd
    from loguru import Logger


def _log_setup(_config: dict[str, Any]) -> None:
    """
    Log the current configuration.

    Parameters
    ----------
    _config : dict
        Dictionary of configuration options.
    """
    logger.info(f"Base directory                      : {_config['base_dir']}")
    logger.info(f"Output directory                    : {_config['output_dir']}")
    logger.info(f"Cores                               : {_config['cores']}")
    logger.info(f"Log-level                           : {_config['log_level']}")
    logger.info(f"File Extension                      : {_config['file_ext']}")


def _set_logging(log_level: str = "info") -> None:
    """
    Set up loguru logging.

    Parameters
    ----------
    log_level : str
        Logging level.
    """
    logger.remove()
    # Queued, so that a worker process can be given the logger and have its messages shown by this one.
    logger.add(sys.stderr, level=log_level.upper(), enqueue=True)


def _start_worker(worker_logger: Logger) -> None:
    """
    Set up a worker process, which does not always inherit the settings of the process that starts it.

    Parameters
    ----------
    worker_logger : Logger
        The logger of the process that starts it, which shows and saves the messages of both.
    """
    worker_logger.reinstall()
    # A worker has no screen to draw on, so its figures are only ever saved.
    plt.switch_backend("agg")


def _parse_configuration(
    args: argparse.Namespace | None = None,
) -> classes.Parameters:
    """
    Load configurations, validate and check run steps are consistent.

    Parameters
    ----------
    args : argparse.Namespace, optional
        Arguments.

    Returns
    -------
    classes.Parameters
        The configuration, the defaults updated with the configuration file and command line options taking
        precedence.
    """
    # A level given on the command line applies from the start, one in the configuration once that has been read.
    if log_level := getattr(args, "log_level", None):
        _set_logging(log_level)
    # Parse command line options, load config (or default) and update with command line options
    config_file = args.config_file if args is not None else None
    yaml = YAML(typ="safe")
    if config_file is None:
        default_config = yaml.load(
            get_data(package="ratatosk", resource="default_config.yaml")
        )
    else:
        logger.info(f"Loading configuration from : {config_file!s}")
        with config_file.open(encoding="utf-8") as conf:
            default_config = yaml.load(conf)
    _config = config.reconcile_config_args(args=args, default_config=default_config)
    # Set logging level
    _set_logging(log_level=_config["log_level"].upper())
    # Create base output directory
    _config["output_dir"] = Path(_config["output_dir"])
    _config["output_dir"].mkdir(parents=True, exist_ok=True)
    return classes.Parameters(**_config)


def _warn_shared_names(input_files: list[Path]) -> None:
    """
    Warn of files that share a name, because their results share a directory and overwrite one another.

    Parameters
    ----------
    input_files : list[Path]
        The files to be processed.
    """
    paths = defaultdict(list)
    for path in input_files:
        paths[path.stem].append(str(path))
    for name, shared in paths.items():
        if len(shared) > 1:
            logger.warning(
                f"[{name}] : {len(shared)} files have this name and will overwrite each other's results: "
                f"{', '.join(sorted(shared))}"
            )


def analysis(
    filename: str | Path,
    parameters: classes.Parameters,
    file_structures: classes.FileStructures | None = None,
) -> tuple[str, dict[str, pd.DataFrame]]:
    """
    Analyse a single file.

    The stages act on the `Dataset` in turn, each taking the results of those before it: preprocessing, cycle
    integrity, peak detection, peak fitting (when ``run_peak_fitting`` is set), the quality of the fit, and peak
    tracking. Tables are then written to a directory named after the file within ``output_dir``, and the figures are
    drawn last of all, to the same directory. Every message logged on the way starts with ``[name] :``, where ``name``
    is the file's stem.

    Parameters
    ----------
    filename : str | Path
        Filename of file to be processed.
    parameters : classes.Parameters
        `Parameters` configuration object.
    file_structures : classes.FileStructures, optional
        `FileStructures` configuration object.

    Returns
    -------
    tuple[str, dict[str, pd.DataFrame]]
        The file's stem, and every table written for it keyed by its file suffix.

    Raises
    ------
    ValueError
        When the file holds no Neware record worksheet.
    """
    with logs.file_context(Path(filename).stem):
        return _analyse_file(filename, parameters, file_structures)


def _analyse_file(
    filename: str | Path,
    parameters: classes.Parameters,
    file_structures: classes.FileStructures | None,
) -> tuple[str, dict[str, pd.DataFrame]]:
    """
    Run every stage on a file, for `analysis`, which names the file in the messages logged here.

    Parameters
    ----------
    filename : str | Path
        Filename of file to be processed.
    parameters : classes.Parameters
        `Parameters` configuration object.
    file_structures : classes.FileStructures | None
        `FileStructures` configuration object, or None for the default one.

    Returns
    -------
    tuple[str, dict[str, pd.DataFrame]]
        The file's stem, and every table written for it keyed by its file suffix.

    Raises
    ------
    ValueError
        When the file holds no Neware record worksheet.
    """
    ###############################################################################
    ## Load file structures if not provided                                      ##
    ###############################################################################
    file_structures = (
        classes.FileStructures() if file_structures is None else file_structures
    )
    ###############################################################################
    ## Load File                                                                 ##
    ###############################################################################
    dataset = io.load_data(filename=filename, parameters=parameters)
    if dataset is None:
        msg = f"{filename!s} has no Neware record worksheet, so there is nothing to analyse."
        raise ValueError(msg)
    filename_stem = str(dataset.name)
    # Now we have a Dataset object we add the configuration parameters to it.
    dataset.parameters = parameters

    ###############################################################################
    ## Processing, one stage at a time                                           ##
    ###############################################################################
    preprocessed = preprocess.run(dataset)
    checked = integrity.run(dataset, preprocessed.signals, preprocessed.window)
    found = detection.run(dataset, preprocessed, checked).detection
    if parameters.run_peak_fitting:
        fitted = peak_fitting.run(dataset, preprocessed, checked, found)
    else:
        logger.info(f"[{filename_stem}] : peak fitting is switched off.")
        fitted = peak_fitting.FittingResult(fitted=False)
    assessed = assessment.run(dataset, preprocessed.signals, fitted)
    tracked = tracking.run(dataset, preprocessed, checked, found, fitted, assessed)

    ###############################################################################
    ## Tables                                                                    ##
    ###############################################################################
    tables = {"cycle_integrity": checked.report}
    if not checked.early_terminations.empty:
        tables["early_terminations"] = checked.early_terminations
    tables |= tracking.tables(tracked, assessed)
    output_dir = parameters.output_dir / filename_stem
    output_dir.mkdir(parents=True, exist_ok=True)
    for table_name, table in tables.items():
        table.to_csv(output_dir / f"{table_name}.csv", index=False)
    if not checked.early_terminations.empty:
        logger.warning(
            f"[{filename_stem}] : The early terminations are excluded from the fit and capacity tables but kept in every figure and listed in "
            f"{output_dir / 'early_terminations.csv'}"
        )
    # The early terminations are returned whether or not any were found, so a caller can always read them.
    tables.setdefault("early_terminations", checked.early_terminations)

    ###############################################################################
    ## Figures                                                                   ##
    ###############################################################################
    # Last of all, once every calculation is done and its results are saved.
    plotting.run(
        dataset,
        preprocessed,
        checked,
        found,
        fitted,
        tracked,
        output_dir=output_dir,
    )

    return str(Path(filename).stem), tables


def process(args: argparse.Namespace | None = None) -> None:
    """
    Process all files in a given directory in parallel.

    Parameters
    ----------
    args : argparse.Namespace | None
        Command line arguments for modifying configuration.
    """
    config_parameters = _parse_configuration(args=args)
    with logs.save_log(config_parameters.output_dir, config_parameters.log_level):
        _process_files(config_parameters)


def _process_files(config_parameters: classes.Parameters) -> None:
    """
    Process all files for `process`, which saves the messages logged here.

    Parameters
    ----------
    config_parameters : classes.Parameters
        The configuration.
    """
    start_time: datetime = datetime.now(UTC)

    _log_setup(vars(config_parameters))
    input_files = io.find_files(
        base_dir=config_parameters.base_dir, file_ext=config_parameters.file_ext
    )
    _warn_shared_names(input_files)
    # Setup a partial function, we hard code the file_structures from the class, users should never have to fiddle with
    # this, if new file support is required it is a development issue.
    processing_function = partial(
        analysis,
        parameters=config_parameters,
        file_structures=classes.FileStructures(),
    )
    results = {}
    with (
        Pool(
            processes=config_parameters.cores,
            initializer=_start_worker,
            initargs=(logger,),
        ) as pool,
        tqdm(
            total=len(input_files),
            desc=f"Processing files from {config_parameters.base_dir}, results are under {config_parameters.output_dir}",
        ) as pbar,
    ):
        # The for (...) is the list of objects returned by the processing_function which is a partial around
        # analysis() and so reflects whatever analysis() returns. If you want to aggregate more results across files
        # then make sure analysis() returns them and add something to hold those results within for (...) and
        # aggregate to a dictionary.
        for filename, counter in pool.imap_unordered(processing_function, input_files):
            results[str(filename)] = counter
            pbar.update()
            logger.info(f"[{filename}] : Finished processing.")
    # Write the current configuration to the output directory
    io.write_config(config_parameters)
    logger.debug(f"Files processed : {len(results)}")
    completion_message(
        config_parameters=config_parameters,
        input_files=len(input_files),
        files_processed=len(results),
        start_time=start_time,
    )


def completion_message(
    config_parameters: dict[str, Any] | classes.Parameters,
    input_files: int,
    files_processed: int,
    start_time: datetime,
) -> None:
    """
    Print a completion message summarising files processed.

    Parameters
    ----------
    config_parameters : dict[str, Any] | classes.Parameters
        Configuration parameters as either a dictionary or `Parameters` dataclass.
    input_files : int
        Number of input files identified on the `base_dir` path.
    files_processed : int
        Number of files successfully processed.
    start_time : datetime
        Start of processing.
    """
    base_dir = (
        config_parameters["base_dir"]
        if isinstance(config_parameters, dict)
        else config_parameters.base_dir
    )
    output_dir = (
        config_parameters["output_dir"]
        if isinstance(config_parameters, dict)
        else config_parameters.output_dir
    )
    file_ext = (
        config_parameters["file_ext"]
        if isinstance(config_parameters, dict)
        else config_parameters.file_ext
    )

    end_time = datetime.now(UTC)
    elapsed = end_time - start_time
    logger.info(
        "\n\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n"
    )
    tprint("Ratatosk", font="twisted")
    logger.info(
        f"\n\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ COMPLETE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n"
        f"  Ratatosk Version            : {RATATOSK_BASE_VERSION}\n"
        f"  Ratatosk Commit             : {RATATOSK_COMMIT}\n"
        f"  Base Directory              : {base_dir!s}\n"
        f"  File Extension              : {file_ext!s}\n"
        f"  Files Found                 : {input_files}\n"
        f"  Files Processed             : {files_processed} ({(files_processed * 100) / input_files}%)\n"
        f"  Time taken                  : "
        f"{datetime.fromtimestamp(elapsed.seconds, UTC).strftime('%H:%M:%S')} (HH-MM-SS)\n"
        # f"  All statistics              : {output_dir!s}/{csv_filename}\n"
        f"  Configuration               : {output_dir!s}/"
        f"config_{io.get_date_time(strftime='%Y-%m-%d-%H%M%S')}.yaml\n\n"
        f"  Email                       : ratatosk@sheffield.ac.uk\n"
        f"  Documentation               : https://yggdrasil-materials.github.io/ratatosk/\n"
        f"  Source Code                 : https://github.com/yggdrasil-materials/ratatosk/\n"
        f"  Bug Reports/Feature Request : https://github.com/yggdrasil-materials/ratatosk/issues/new/choose\n"
        f"  Citation File Format        : https://github.com/yggdrasil-materials/ratatosk/blob/main/CITATION.cff\n\n"
        f"  If you encounter bugs/issues or have feature requests please report them at the above URL\n"
        f"  or email us.\n\n"
        f"  If you have found Ratatosk useful please consider citing it. A Citation File Format is\n"
        f"  linked above and available from the Source Code page.\n"
        f"~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n"
    )
