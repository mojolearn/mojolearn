# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ANOTHER FAMILY'S FIT READING A BATCHSOURCE STATE (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): the
recurrent estimators (sequence/sequence_member.mojo, `fit(source=)` / `partial_fit(source=)`) and Sequential
(sequence/sequential_member.mojo, `fit(source=)`) resolve the BatchSource C state, open its kept source and write the
consumed position back through the session runtime's store (autograd/session_member.mojo `session_batch_source_*`).
In the single library these are the direct calls, inlined (@always_inline: the same code, no call added). A split
build stages capi/split/front/autograd/seam_nnrt_source.mojo over this file: the same names, each made through the
stack unit (capi/split/unit_nnrt.mojo, SEAM_NNRT_SOURCE_*), so the nnmodels and nnlayer units compile no session
runtime. COARSE: each once per fit call (module notes of the callers); the streamed batches are read from the kept
source by pointer (autograd/batch_source.mojo, a leaf both sides link), never through a seam."""
from core.batch_source_spec import BatchSourceSpec
from autograd.session_member import (
    session_batch_source_open, session_batch_source_moved, session_batch_source_spec, session_batch_source_open_at,
    session_batch_source_position_out,
)


@always_inline
def seam_batch_source_open(handle: Int, what: String) raises -> Tuple[Int, Int]:
    """autograd/session_member.mojo `session_batch_source_open` (once per Sequential fit call)."""
    return session_batch_source_open(handle, what)


@always_inline
def seam_batch_source_moved(slot_address: Int, epoch: Int, consumed: Int) raises:
    """autograd/session_member.mojo `session_batch_source_moved` (once per Sequential fit call)."""
    session_batch_source_moved(slot_address, epoch, consumed)


@always_inline
def seam_batch_source_spec(handle: Int, what: String) raises -> BatchSourceSpec:
    """autograd/session_member.mojo `session_batch_source_spec` (once per streamed recurrent fit)."""
    return session_batch_source_spec(handle, what)


@always_inline
def seam_batch_source_open_at(handle: Int, what: String, epoch: Int, consumed: Int) raises -> Int:
    """autograd/session_member.mojo `session_batch_source_open_at` (once per streamed recurrent fit)."""
    return session_batch_source_open_at(handle, what, epoch, consumed)


@always_inline
def seam_batch_source_position_out(handle: Int, epoch: Int, consumed: Int) raises:
    """autograd/session_member.mojo `session_batch_source_position_out` (once per streamed recurrent fit)."""
    session_batch_source_position_out(handle, epoch, consumed)
