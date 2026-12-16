# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The cross-vendor vendor word (lane untangle-nn, 2026-12-09): `cross_vendor_text`, moved UNCHANGED out of
training/cross_vendor_member.mojo (which imports it back), so the program states (autograd/owned_program_member.mojo)
and NnOptim (training/optim_member.mojo) name the installed vendor in a hello without compiling the CrossVendor
member. A leaf: no import; called once per hello."""


def cross_vendor_text(vendor: Int) -> String:
    """The installed vendor's word a worker declares in its hello (the door's `_installed_vendor()`)."""
    if vendor == 1:
        return String("metal")
    if vendor == 2:
        return String("cuda")
    if vendor == 3:
        return String("hip")
    return String("cpu")
