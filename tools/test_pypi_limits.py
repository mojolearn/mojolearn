# SPDX-License-Identifier: Apache-2.0
"""The per-project PyPI limits as the shipped wheel's packer reads them (tools/ops/capi_wheel.py `file_limits`).

The old tree's loader (bindings/pypi_limits.py) went with the old package; the granted values are the data
(packaging/pypi_limits.json, the old tree's copy until it moves) that capi_wheel reads.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "ops"))
import capi_wheel  # noqa: E402

MiB = 2 ** 20


def test_committed_limits_are_the_granted_values():
    default, limits = capi_wheel.file_limits()
    assert default == 100 * MiB
    assert limits["mojolearn-nvidia"] == 250 * MiB
    assert limits["mojolearn-amd"] == 250 * MiB
    # mojolearn (macOS wheel + Linux meta wheel): 250 MiB per file, granted 2026-11-05 (pypi/support#12773);
    # mojolearn-core stays at the default until its request is granted (docs/plans/PYPI_CORE_FILE_LIMIT_REQUEST.md)
    assert limits["mojolearn"] == 250 * MiB
    assert limits.get("mojolearn-core", default) == 100 * MiB
    assert limits.get("mojolearn-nvidia-ptx", default) == 100 * MiB
