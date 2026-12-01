"""Text the prune report prints, checked without running a sweep."""

from __future__ import annotations

import pytest

from phasesweep.prune_report import size_text


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.0 KiB"),
        (1536, "1.5 KiB"),
        (1024**2 - 1, "1.0 MiB"),
        (1024**3 - 1, "1.0 GiB"),
        (1024**4 - 1, "1.0 TiB"),
        (5 * 1024**4, "5.0 TiB"),
    ],
)
def test_a_size_never_prints_1024_of_a_unit(size: int, text: str) -> None:
    """A size that rounds up to 1024 of a unit prints as 1.0 of the next unit."""
    assert size_text(size) == text
