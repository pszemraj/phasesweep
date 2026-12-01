"""Text the prune report prints, checked without running a sweep."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep.engine.prune import _tree_size
from phasesweep.prune_report import _size_text


def test_a_link_is_sized_as_the_link_not_as_its_target(tmp_path: Path) -> None:
    """A symlink to a directory counts its own blocks, since prune removes only the link."""
    target = tmp_path / "target"
    target.mkdir()
    (target / "weights.bin").write_bytes(b"w" * 65536)
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)

    assert _tree_size(target) >= 65536
    assert _tree_size(link) == link.lstat().st_blocks * 512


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
    assert _size_text(size) == text
