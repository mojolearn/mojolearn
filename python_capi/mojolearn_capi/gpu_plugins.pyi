# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which packages hold Mojolearn's GPU libraries, and the pip commands that install them."""
# Written by hand beside gpu_plugins.py (tools/tests/test_python_stubs.py compares the two).
from typing import Any, Literal

CORE_DISTRIBUTION: str
META_DISTRIBUTION: str
PACKAGE_DISTRIBUTIONS: tuple[str, ...]
PLUGINS: dict[str, dict[str, Any]]

__all__ = ["CORE_DISTRIBUTION", "META_DISTRIBUTION", "PACKAGE_DISTRIBUTIONS", "PLUGINS", "vendors", "plugin",
           "by_profile", "core_requirements", "meta_requirements", "install_command", "reinstall_command"]


def vendors() -> tuple[str, ...]:
    """The GPU vendors that have a package, in table order."""
def plugin(vendor: Literal["cuda", "hip"]) -> dict[str, Any]:
    """The table row of a vendor: its package, label and GPU targets."""
def by_profile(profile: Literal["nvidia", "amd"]) -> str:
    """The vendor of a package profile."""
def core_requirements(version: str) -> list[str]:
    """The core package's requirements on GPU packages: none."""
def meta_requirements(version: str) -> list[str]:
    """The Linux `mojolearn` package's requirements: the core and every GPU package, at one version."""
def install_command(distribution: str, version: str | None = ..., reinstall: bool = ...) -> str:
    """The pip command that installs a package."""
def reinstall_command(version: str | None = ..., distribution: str = ...) -> str:
    """The pip command that repairs an install of a package (the core by default)."""
