"""Say which data file each log message is about, and save the messages of a run."""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import TYPE_CHECKING

from loguru import logger

from ratatosk import io

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from loguru import Record

COLOUR = re.compile(r"\033\[[0-9;]*m")
"""The codes `ratatosk.style` puts in a message to colour it, which a terminal reads but a file does not."""


def _add_file_name(record: Record) -> None:
    """
    Start a message with the name of the data file being processed, unless it does so already.

    Parameters
    ----------
    record : Record
        The message and its details, as loguru holds them. A message sent outside `file_context` is left alone.
    """
    name = record["extra"].get("file_name")
    if name is None:
        return
    prefix = f"[{name}]"
    if not record["message"].startswith(prefix):
        record["message"] = f"{prefix} : {record['message']}"


@contextmanager
def file_context(name: str) -> Generator[None]:
    """
    Start every message logged in this block with ``[name] :``.

    Files are processed in parallel and their messages are mixed together, so each has to say which file it is about.
    Most are written by functions that are given a curve or a table and cannot know which file it came from, so the
    name is added here and not by each function.

    If the block fails, the reason is logged too, so that a saved log shows it.

    Parameters
    ----------
    name : str
        Name of the data file, without its directory or extension.

    Yields
    ------
    None
        Nothing: the name is added until the block ends.
    """
    logger.configure(patcher=_add_file_name)
    with logger.contextualize(file_name=name):
        try:
            yield
        except Exception as error:
            logger.error(f"Analysis failed, {type(error).__name__}: {error}")
            raise


def _file_format(record: Record) -> str:
    """
    Lay out a message for a file as it is on screen, but without colour.

    Parameters
    ----------
    record : Record
        The message and its details, as loguru holds them.

    Returns
    -------
    str
        The layout, which loguru fills in.
    """
    record["extra"]["plain"] = COLOUR.sub("", record["message"])
    return (
        "{time:YYYY-MM-DD HH:mm:ss.SSS Z} | {level: <8} | {name}:{function}:{line} - {extra[plain]}\n"
        "{exception}"
    )


@contextmanager
def save_log(output_dir: Path, log_level: str) -> Generator[Path]:
    """
    Save a copy of every message logged in this block, those of the worker processes included.

    The workers must be started in the block and given the logger. They hand their messages to this process, which is
    the only one that writes the file, so messages are neither lost nor broken up.

    Parameters
    ----------
    output_dir : Path
        Directory to save the log in.
    log_level : str
        Logging level.

    Yields
    ------
    Path
        The log, named after the time it was started.
    """
    path = output_dir / f"log_{io.get_date_time(strftime='%Y-%m-%d-%H%M%S')}.log"
    handler = logger.add(
        path,
        level=log_level.upper(),
        format=_file_format,
        encoding="utf-8",
        enqueue=True,
    )
    try:
        yield path
    finally:
        # Wait for what is still on its way to the screen or the file, then close the file.
        logger.complete()
        logger.remove(handler)
