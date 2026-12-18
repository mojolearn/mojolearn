# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which packages hold Mojolearn's GPU libraries, and the pip commands that install them.

On Linux Mojolearn ships as ``mojolearn-core`` (the Python package and the CPU library), ``mojolearn-nvidia`` (the
NVIDIA libraries, sm_80 PTX and sm_89, for each numeric mode) and ``mojolearn-amd`` (the AMD gfx942 libraries); each
GPU package requires ``mojolearn-core`` at its own version, and ``mojolearn`` is a file-free package that requires all
three. ``pip install mojolearn`` installs everything, ``pip install mojolearn-nvidia`` the core and NVIDIA only. On
macOS the one ``mojolearn`` package holds the CPU and Apple GPU libraries.

The package loads the library of the GPU it finds installed and present (see the package README); this module only
names the packages and writes the commands.

Examples
--------
>>> from mojolearn import gpu_plugins
>>> gpu_plugins.install_command("mojolearn-nvidia", "1.0.0")
'pip install "mojolearn-nvidia==1.0.0"'
"""
# lane api-fix (api-parity2-a row 50, UNCLEAR -> LOST; brief item 3): the install help of the old module
# (bindings/mojolearn/gpu_plugins.py at 216b2387dc: PLUGINS, vendors, plugin, by_profile, core_requirements,
# meta_requirements, install_command, reinstall_command), adapted to today's packaging, which
# tools/ops/capi_wheel.py writes (its PROJECTS table, :125-131: mojolearn-core / mojolearn-nvidia / mojolearn-amd /
# the file-free mojolearn on Linux, mojolearn on macOS). Text only: no import of anything heavy, no computation, no
# library loaded. The old module's wheel-building helpers (markers, PTX manifests, member ownership) were release
# tooling of the old package (AGENTS.md "The old Python-only code is not used") and are not restored.

#: The Linux package holding the Python package and the CPU library.
CORE_DISTRIBUTION = "mojolearn-core"
#: The package `pip install mojolearn` installs: on Linux file-free, requiring the core and every GPU package.
META_DISTRIBUTION = "mojolearn"
#: The packages of the Python package itself (the core on Linux, the meta package everywhere).
PACKAGE_DISTRIBUTIONS = (CORE_DISTRIBUTION, META_DISTRIBUTION)

#: One row per GPU vendor of the Linux packages: its package, the label, the GPU targets its libraries are built for.
PLUGINS = {
    "cuda": {"distribution": "mojolearn-nvidia", "wheel_name": "mojolearn_nvidia", "profile": "nvidia",
             "label": "NVIDIA (CUDA)", "vendor": "cuda", "targets": ("sm_80", "sm_89")},
    "hip": {"distribution": "mojolearn-amd", "wheel_name": "mojolearn_amd", "profile": "amd",
            "label": "AMD (ROCm/HIP)", "vendor": "hip", "targets": ("gfx942",)},
}

__all__ = ["CORE_DISTRIBUTION", "META_DISTRIBUTION", "PACKAGE_DISTRIBUTIONS", "PLUGINS", "vendors", "plugin",
           "by_profile", "core_requirements", "meta_requirements", "install_command", "reinstall_command"]


def vendors():
    """The GPU vendors that have a package, in table order: ``('cuda', 'hip')``."""
    return tuple(PLUGINS)


def plugin(vendor):
    """The table row of `vendor` (``'cuda'`` or ``'hip'``): its package, label and GPU targets."""
    return PLUGINS[vendor]


def by_profile(profile):
    """The vendor of a package profile: ``'nvidia'`` -> ``'cuda'``, ``'amd'`` -> ``'hip'``."""
    for vendor, row in PLUGINS.items():  # driver-loop: over the two vendor rows
        if row["profile"] == profile:
            return vendor
    raise KeyError(profile)


def core_requirements(version):
    """The core package's requirements on GPU packages: none (each GPU package requires the core)."""
    return []


def meta_requirements(version):
    """The Linux ``mojolearn`` package's requirements: the core and every GPU package, at `version` exactly."""
    return ["%s==%s" % (CORE_DISTRIBUTION, version)] + [
        "%s==%s" % (row["distribution"], version) for row in PLUGINS.values()]  # driver-loop: over the vendor rows


def install_command(distribution, version=None, reinstall=False):
    """The pip command that installs `distribution` (at `version` when given; with ``--force-reinstall`` when
    `reinstall`)."""
    pin = "==%s" % version if version else ""
    return 'pip install %s"%s%s"' % ("--force-reinstall " if reinstall else "", distribution, pin)


def reinstall_command(version=None, distribution=CORE_DISTRIBUTION):
    """The pip command that repairs an install of `distribution` (the core by default) at `version`."""
    return install_command(distribution, version, reinstall=True)
