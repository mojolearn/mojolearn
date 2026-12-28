# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The event records of the simulation engine (pharmacometrics.simulate, pbpk_simulate): the caller's columns laid out
as the engine's PK_REC_F float32 and PK_REC_I int32 words a record.

THE REQUEST names the columns, never packed records: two blocks of four addresses, `columns_f` (time, amt, rate, ii,
float32) and `columns_i` (evid, cmt, ss, addl, int32), 0 for a column the caller left out. Each column of the library
lays them out where it runs: the host over its cores (`pk_pack_records`), a device after one upload of each column, one
thread a record (pkpd/records_device.mojo). Both write a record by `pk_record`.

An absent column's word is 0 (amt, rate, ii, cmt, ss, addl); an absent EVID is NONMEM's convention, a record with an
amount is a dose. No Python, no module state."""
from core.host_parallel import host_parallelize
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_REC_F, PK_REC_I
from pkpd.pkpd_dispatch import pk_word, pk_fptr, pk_iptr

#: records per host task: a record is eight word moves
comptime PK_PACK_CHUNK = 16384

#: the bits of `given`: which optional columns the caller has
comptime PK_HAS_AMT = 1
comptime PK_HAS_RATE = 2
comptime PK_HAS_II = 4
comptime PK_HAS_EVID = 8
comptime PK_HAS_CMT = 16
comptime PK_HAS_SS = 32
comptime PK_HAS_ADDL = 64


@always_inline
def pk_record(rf: FPtr, ri: IPtr, time: FPtr, amt: FPtr, rate: FPtr, ii: FPtr, evid: IPtr, cmt: IPtr, ss: IPtr,
              addl: IPtr, given: Int, r: Int):
    """Record r's words. A column whose bit of `given` is 0 is not read."""
    var f = r * PK_REC_F
    var i = r * PK_REC_I
    var dose = amt[unsafe_offset=r] if (given & PK_HAS_AMT) != 0 else Float32(0)
    rf[unsafe_offset=f] = time[unsafe_offset=r]
    rf[unsafe_offset=f + 1] = dose
    rf[unsafe_offset=f + 2] = rate[unsafe_offset=r] if (given & PK_HAS_RATE) != 0 else Float32(0)
    rf[unsafe_offset=f + 3] = ii[unsafe_offset=r] if (given & PK_HAS_II) != 0 else Float32(0)
    var event = Int32(1) if dose != Float32(0) else Int32(0)
    if (given & PK_HAS_EVID) != 0:
        event = evid[unsafe_offset=r]
    ri[unsafe_offset=i] = event
    ri[unsafe_offset=i + 1] = cmt[unsafe_offset=r] if (given & PK_HAS_CMT) != 0 else Int32(0)
    ri[unsafe_offset=i + 2] = ss[unsafe_offset=r] if (given & PK_HAS_SS) != 0 else Int32(0)
    ri[unsafe_offset=i + 3] = addl[unsafe_offset=r] if (given & PK_HAS_ADDL) != 0 else Int32(0)


def pk_columns_given(columns_f: Int, columns_i: Int) -> Int:
    """The `given` bits of a request's two blocks of column addresses."""
    var given = 0
    for k in range(1, 4):  # small-loop(amt, rate, ii)
        if pk_word(columns_f, k) != 0:
            given |= PK_HAS_AMT << (k - 1)
    for k in range(4):  # small-loop(evid, cmt, ss, addl)
        if pk_word(columns_i, k) != 0:
            given |= PK_HAS_EVID << k
    return given


def pk_pack_records(columns_f: Int, columns_i: Int, rf: FPtr, ri: IPtr, rows: Int):
    """The host column: ONE pass over the records, split over the host's cores."""
    var given = pk_columns_given(columns_f, columns_i)
    var time = pk_fptr(pk_word(columns_f, 0))
    var amt = pk_fptr(pk_word(columns_f, 1))
    var rate = pk_fptr(pk_word(columns_f, 2))
    var ii = pk_fptr(pk_word(columns_f, 3))
    var evid = pk_iptr(pk_word(columns_i, 0))
    var cmt = pk_iptr(pk_word(columns_i, 1))
    var ss = pk_iptr(pk_word(columns_i, 2))
    var addl = pk_iptr(pk_word(columns_i, 3))
    var chunk = PK_PACK_CHUNK
    var tasks = (rows + chunk - 1) // chunk

    def pack(task: Int) {imm rf, imm ri, imm time, imm amt, imm rate, imm ii, imm evid, imm cmt, imm ss, imm addl,
                         imm given, imm rows, imm chunk}:
        for r in range(task * chunk, min(rows, (task + 1) * chunk)):  # the task's records
            pk_record(rf, ri, time, amt, rate, ii, evid, cmt, ss, addl, given, r)

    host_parallelize(pack, tasks, 32 * rows)
