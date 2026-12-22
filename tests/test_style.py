"""Tests of console colour in ``ratatosk.style``."""

import pytest

from ratatosk import params, style


@pytest.mark.parametrize(
    ("colour", "warn", "reset"),
    [
        pytest.param(True, style.Style.WARN, style.Style.RESET, id="colour on"),
        pytest.param(False, "", "", id="colour off"),
    ],
)
def test_set_colour_reaches_importers(
    capsys: pytest.CaptureFixture[str], colour: bool, warn: str, reset: str
) -> None:
    """Switching colour changes the output of a module that imported the palette by name."""
    assert style.set_colour(colour) is colour
    params._skip_module("Module 3", "disabled")  # pylint: disable=protected-access
    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line == f"{warn}--- Module 3 skipped (disabled). ---{reset}"


def test_unknown_style_name() -> None:
    """A misspelt style name is an error whether or not colour is on."""
    with pytest.raises(AttributeError):
        _ = style.S.NOT_A_STYLE
