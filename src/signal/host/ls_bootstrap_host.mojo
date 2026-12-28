# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The bootstrap false-alarm probability across the host's cores: signal/ls_bootstrap.mojo's units in the stages of
signal/device/ls_bootstrap_device.mojo, so every word is the device's. No accelerator import, no module state."""
from core.host_parallel import host_parallelize
from signal.design_words import DW
from signal.ls_bootstrap import (
    LSB_SCAL, LsBootPlan, lsb_count_unit, lsb_peak_unit, lsb_power_unit, lsb_row_unit, lsb_table_unit,
)


@always_inline
def _dw(addr: Int) -> DW:
    return DW(unsafe_from_address=addr)


def ls_bootstrap_host(p: LsBootPlan, x: DW, y: DW, dy: DW, has_dy: Bool, norm: Int, asked: DW, n_power: Int, dst: DW):
    """The probability of each of the `n_power` powers at `asked` into `dst`."""
    var n = p.n
    var key = p.key
    var start = p.start
    var df = p.df
    var tmin = p.tmin
    var boots = p.boots
    var table_words = List[UInt64](length=2 * n * p.wide, fill=0)
    var row_words = List[UInt64](length=2 * n * p.many, fill=0)
    var scal_words = List[UInt64](length=LSB_SCAL * p.many, fill=0)
    var power_words = List[UInt64](length=p.many * p.wide, fill=0)
    var peak_words = List[UInt64](length=boots, fill=0)
    var table = _dw(Int(table_words.unsafe_ptr()))
    var rows = _dw(Int(row_words.unsafe_ptr()))
    var scal = _dw(Int(scal_words.unsafe_ptr()))
    var power = _dw(Int(power_words.unsafe_ptr()))
    var peak = _dw(Int(peak_words.unsafe_ptr()))
    for f in range(0, p.nf, p.wide):  # driver-loop: over the blocks of frequencies
        var wide = min(p.wide, p.nf - f)

        def angles(j: Int) {imm x, imm n, imm f, imm start, imm df, imm tmin, imm table}:
            for t in range(j * n, (j + 1) * n):  # one frequency's times
                lsb_table_unit(t, f, x, n, start, df, tmin, table)

        host_parallelize(angles, wide, 128 * wide * n)
        for r in range(0, boots, p.many):  # driver-loop: over the blocks of replicates
            var many = min(p.many, boots - r)
            if f == 0 or p.many < boots:  # (one block of replicates stays from the first frequencies on)

                def draws(t: Int) {imm r, imm key, imm y, imm dy, imm has_dy, imm n, imm rows, imm scal}:
                    lsb_row_unit(t, r, key, y, dy, has_dy, n, rows, scal)

                host_parallelize(draws, many, 128 * many * n)

            def powers(t: Int) {imm r, imm f, imm wide, imm n, imm norm, imm table, imm rows, imm scal, imm power, imm peak}:
                for j in range(t * wide, (t + 1) * wide):  # one replicate's frequencies
                    lsb_power_unit(j, wide, n, norm, table, rows, scal, power)
                lsb_peak_unit(t, r, f == 0, wide, power, peak)

            host_parallelize(powers, many, 16 * many * wide * n)

    def counts(i: Int) {imm asked, imm peak, imm boots, imm dst}:
        lsb_count_unit(i, asked, peak, boots, dst)

    host_parallelize(counts, n_power, 2 * n_power * boots)
    _ = len(table_words)  # (read by the tasks above)
    _ = len(row_words)
    _ = len(scal_words)
    _ = len(power_words)
    _ = len(peak_words)
