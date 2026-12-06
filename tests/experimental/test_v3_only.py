"""Stage 11 reads per-mode v3 archives only."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from formula.capsysred.experimental.beamlets.workers import _mode_tasks


def test_stage11_needs_the_section_index():
    reader = SimpleNamespace(path="x", parts=[SimpleNamespace(path="x")])
    with pytest.raises(ValueError, match="per-mode v3 archives only"):
        _mode_tasks(reader, "capillary")
