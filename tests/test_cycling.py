"""Tests of the shared helpers of the cycling figures."""

# pylint: disable=protected-access

from __future__ import annotations

import inspect

import pytest

from ratatosk import cycling


@cycling._honours_verbose
def _speak(word: str, *, loud: bool = False) -> str:
    """Print a word and return it."""
    said = word.upper() if loud else word
    print(said)
    return said


@pytest.mark.parametrize(
    ("verbose", "printed"),
    [
        pytest.param(True, "HELLO\n", id="verbose"),
        pytest.param(False, "", id="quiet"),
    ],
)
def test_honours_verbose(
    verbose: bool, printed: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Quietening a function hides its output and leaves its result alone."""
    assert _speak("hello", loud=True, verbose=verbose) == "HELLO"
    assert capsys.readouterr().out == printed


def test_honours_verbose_signature() -> None:
    """The argument the wrapper adds is in the signature that help shows."""
    assert str(inspect.signature(cycling.cycle_life)).endswith("verbose=True)")


@pytest.mark.parametrize(
    ("formats", "requested", "expected"),
    [
        pytest.param(["svg", "svg"], None, "svg", id="datasets agree"),
        pytest.param(["svg", "png"], None, "png", id="datasets differ"),
        pytest.param([], None, "png", id="no datasets"),
        pytest.param(["svg", "svg"], "pdf", "pdf", id="requested"),
    ],
)
def test_run_image_format(
    formats: list[str], requested: str | None, expected: str
) -> None:
    """A run-wide figure takes the requested format, or the one all datasets share."""
    parameters = {
        str(index): {"file_format": file_format}
        for index, file_format in enumerate(formats)
    }
    assert cycling._run_image_format(parameters, requested) == expected
