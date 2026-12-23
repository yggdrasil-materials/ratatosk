"""Tests of the shared helpers of the cycling figures."""

# pylint: disable=protected-access

from __future__ import annotations

import inspect

import pytest

from ratatosk import cycling, style


@cycling._honours_verbose
def _speak(word: str, *, loud: bool = False) -> str:
    """Log a word as the name of a saved file and return it."""
    said = word.upper() if loud else word
    style.saved(said)
    return said


@pytest.mark.parametrize(
    ("verbose", "messages"),
    [
        pytest.param(True, 1, id="verbose"),
        pytest.param(False, 0, id="quiet"),
    ],
)
def test_honours_verbose(
    verbose: bool, messages: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Quietening a function hides its messages and leaves its result alone."""
    assert _speak("hello", loud=True, verbose=verbose) == "HELLO"
    assert len(caplog.messages) == messages


def test_honours_verbose_after_an_error(caplog: pytest.LogCaptureFixture) -> None:
    """Messages return once a quietened function has failed."""
    with pytest.raises(AttributeError):
        _speak(None, loud=True, verbose=False)
    style.saved("figure.png")
    assert "figure.png" in caplog.text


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
