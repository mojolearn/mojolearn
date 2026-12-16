# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""autograd/seam_nnrt_source.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over it
by tools/ops/capi_split.py): the same names, each made through the neural stack unit (core/split_unit.mojo
SPLIT_OP_SEAM; capi/split/unit_nnrt.mojo answers with autograd/session_member.mojo's direct call). Once per fit call
each. The BatchSource store is a named shared slot (one value per process, whichever image reads it), so the slot and
kept-source addresses the unit answers are this process's own; the caller reads the source through them by pointer
(autograd/batch_source.mojo, a leaf). Imports no session runtime."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NNRT
from core.seam_ids_nnrt import (
    SEAM_NNRT_SOURCE_OPEN, SEAM_NNRT_SOURCE_MOVED, SEAM_NNRT_SOURCE_SPEC, SEAM_NNRT_SOURCE_OPEN_AT,
    SEAM_NNRT_SOURCE_POSITION_OUT,
)
from core.batch_source_spec import BatchSourceSpec


def seam_batch_source_open(handle: Int, what: String) raises -> Tuple[Int, Int]:
    var slot_address = 0
    var source_address = 0
    var addresses: List[Int] = [
        Int(UnsafePointer(to=what)), Int(UnsafePointer(to=slot_address)), Int(UnsafePointer(to=source_address)),
    ]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_SOURCE_OPEN, addresses, ints^)
    _ = what
    return (slot_address, source_address)


def seam_batch_source_moved(slot_address: Int, epoch: Int, consumed: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [slot_address, epoch, consumed]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_SOURCE_MOVED, addresses, ints^)


def seam_batch_source_spec(handle: Int, what: String) raises -> BatchSourceSpec:
    var spec = BatchSourceSpec()
    var addresses: List[Int] = [Int(UnsafePointer(to=what)), Int(UnsafePointer(to=spec))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_SOURCE_SPEC, addresses, ints^)
    _ = what
    return spec^


def seam_batch_source_open_at(handle: Int, what: String, epoch: Int, consumed: Int) raises -> Int:
    var source_address = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=what)), Int(UnsafePointer(to=source_address))]
    var ints: List[Int] = [handle, epoch, consumed]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_SOURCE_OPEN_AT, addresses, ints^)
    _ = what
    return source_address


def seam_batch_source_position_out(handle: Int, epoch: Int, consumed: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [handle, epoch, consumed]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_SOURCE_POSITION_OUT, addresses, ints^)
