"""Tests that each log message says which data file it is about."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from loguru import logger

from ratatosk import logs

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        pytest.param("Data loaded.", "[cell_a] : Data loaded.", id="name added"),
        pytest.param("[cell_a] : Data loaded.", "[cell_a] : Data loaded.", id="named"),
        pytest.param("  a\n  b", "[cell_a] :   a\n  b", id="several lines"),
        pytest.param(
            "[cell_ab] : Data loaded.",
            "[cell_a] : [cell_ab] : Data loaded.",
            id="another name",
        ),
        pytest.param("{0}", "[cell_a] : {0}", id="braces"),
    ],
)
def test_file_context(
    message: str, expected: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The file's name starts each message, once."""
    with logs.file_context("cell_a"):
        logger.info(message)
    assert caplog.messages == [expected]


def test_file_context_ends(caplog: pytest.LogCaptureFixture) -> None:
    """A message is not given the name of a file that has been finished, even one that failed."""
    msg = "broken"
    with pytest.raises(ValueError, match=msg), logs.file_context("cell_a"):
        raise ValueError(msg)
    logger.info("Every file is done.")
    with logs.file_context("cell_b"):
        logger.info("Data loaded.")
    assert caplog.messages == [
        "[cell_a] : Analysis failed, ValueError: broken",
        "Every file is done.",
        "[cell_b] : Data loaded.",
    ]


def test_save_log(tmp_path: Path) -> None:
    """A copy of each message at the level asked for is saved, without colour, until the block ends."""
    with logs.save_log(tmp_path, "info") as path, logs.file_context("cell_a"):
        logger.info("\033[1;91m! 5 µm\033[0m\n  {braces} <red>")
        logger.debug("Too much detail.")
    logger.info("Every file is done.")
    assert path.parent == tmp_path
    assert re.fullmatch(r"log_\d{4}-\d\d-\d\d-\d{6}\.log", path.name)
    log = path.read_text(encoding="utf-8")
    assert log.endswith(" - [cell_a] : ! 5 µm\n  {braces} <red>\n")
    assert log.count("INFO") == 1
    assert "DEBUG" not in log
