# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT THE FOUR FILES OF STAGE KERNELS SHARE IN A SPLIT LIBRARY (lane w956; audit w956a, 2026-12-27): the runner's table of
launches' addresses (core/split_device_launches.mojo), checked once, and a launch's address put into its word's place. Imports no
family: x_prep/launch_base.mojo, x_prep/launch_laws.mojo, x_prep/launch_fits.mojo and x_prep/launch_sums.mojo each hold their
families' kernels, and a unit's closure is the file it names. Once per range per process. No state."""
from std.atomic import Atomic, Ordering
from core.device_launch_ranges import DEVICE_LAUNCH_WORDS
from core.native_descriptor_abi import NativeDescriptorCall
from core.prep_stage_words import ST_BASE, ST_N


def launch_table_at(table: Int, words: Int) raises -> MutPointer[Int64, MutUntrackedOrigin]:
    """The caller's `words` Int64 words at `table`, one an op word."""
    comptime assert ST_BASE + ST_N <= DEVICE_LAUNCH_WORDS, (
        "x_prep: the stage table passed DEVICE_LAUNCH_WORDS of core/device_launch_ranges.mojo: raise it, and the slot's version"
        " with it (core/split_device_launches.mojo)")
    if words != DEVICE_LAUNCH_WORDS:
        raise Error("RuntimeError: mojolearn core: the device launch table has " + String(words) + " words, not "
                    + String(DEVICE_LAUNCH_WORDS))
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)


def launch_put(at: MutPointer[Int64, MutUntrackedOrigin], op: Int, launch: NativeDescriptorCall):
    """The code address of op word `op`'s launch into its place, a release store (x_prep/host/stages.mojo `_code_of`'s form:
    core/split_unit.mojo, which has the same, is a split build's only and this file is the single library's too)."""
    var held = launch
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    Atomic.store[ordering=Ordering.RELEASE](at + op, Int64(code))
