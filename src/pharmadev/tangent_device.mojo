# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TANGENT UNITS of pbpk_simulate(sensitivity=...) ON THE DEVICE (pharmadev/pharmadev_api.mojo PD_TANGENT): the GPU
library's layout of what pharmadev/tangent_run.mojo lays out over the host's cores for the CPU library. A subject's rate row
is one thread's, a unit's direction row one thread's, by the same bodies (pharmadev/pbpk_bodies.mojo), then the engine's own
layout (pkpd/door_device.mojo `pk_tangent_units_device`) and its simulation units (pkpd/pkpd_device_run.mojo). Everything
between the request and the answer stays there; one word comes home, whether a subject's physiology is refused. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.device_lent import handed_words, words_home
from core.session_context import sequence_ctx
from pharmadev.codes import PB_N, PB_PHYS, PB_PRM
from pharmadev.pbpk_bodies import pb_phys_ok, pb_rate_matrix, pb_rate_matrix_tangent
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_EXPM_TANGENT, PK_ROUTE_IV
from pkpd.door_device import PkLent, pk_tangent_units_device
from pkpd.door_run import PK_DIR_BIO, PK_DIR_GIVEN, PK_DIR_INITIAL
from pkpd.pkpd_api import PKPD_SIM
from pkpd.pkpd_device_run import pkpd_sim_device
from pkpd.pkpd_dispatch import pk_word, pkpd_check

comptime _TPB = 64


@always_inline
def _thread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def pd_rate_rows_kernel(phys: FPtr, rows: FPtr, refused: IPtr, mm: Int32, s: Int32):
    """One subject a thread: `pb_rate_matrix`, or 1 at refused[0] for a physiology the model refuses."""
    var i = _thread()
    if i >= Int(s):
        return
    if not pb_phys_ok(phys, i * PB_PHYS, mm != 0):
        refused[unsafe_offset=0] = Int32(1)
        return
    pb_rate_matrix(phys, i * PB_PHYS, mm != 0, rows, i * PB_PRM)


def pd_direction_rows_kernel(phys: FPtr, rows: FPtr, first_word: Int32, mm: Int32, s: Int32, units: Int32):
    """One unit d s + i a thread: the derivative of subject i's row along word first_word + d of its physiology."""
    var u = _thread()
    if u >= Int(units):
        return
    var d = u // Int(s)
    pb_rate_matrix_tangent(phys, (u - d * Int(s)) * PB_PHYS, Int(first_word) + d, mm != 0, rows, u * PB_PRM)


def pd_tangent_device(aa: Int, pp: Int, ff: Int, result: Int) raises:
    """A PD_TANGENT request run: its amounts and statistics written where the request places them."""
    var method = pk_word(pp, 0)
    var s = pk_word(pp, 1)
    var unit_rows = pk_word(pp, 2)
    var mm = pk_word(pp, 3) != 0
    var dirs = pk_word(pp, 7)
    var first_word = pk_word(pp, 8)
    var linear = method == PK_METHOD_EXPM_TANGENT
    # one half of a unit's row: K, and with the saturable term its three words (pkpd/tangent_bodies.mojo `pk_tangent_row`)
    var half = PB_N * PB_N + (3 if mm else 0)
    var n2 = 2 * PB_N
    var units = dirs * s
    var row_stride = n2 * n2 if linear else 2 * half
    var ctx = sequence_ctx()
    var phys = handed_words[DType.float32](ctx, pk_word(aa, 3), s * PB_PHYS)
    var dmod = handed_words[DType.float32](ctx, pk_word(aa, 4), s * 4 * PB_N)
    var x0 = handed_words[DType.float32](ctx, pk_word(aa, 5), s * PB_N)
    var laid = PkLent(True)
    var base = laid.room(s * PB_PRM, True)
    var given = laid.room(units * PB_PRM, True)
    var refused = laid.room(1, True)
    ctx.enqueue_function[pd_rate_rows_kernel](
        phys.unsafe_ptr(), FPtr(unsafe_from_address=base), IPtr(unsafe_from_address=refused), Int32(1 if mm else 0), Int32(s),
        grid_dim=(s + _TPB - 1) // _TPB, block_dim=_TPB)
    if first_word >= 0:
        ctx.enqueue_function[pd_direction_rows_kernel](
            phys.unsafe_ptr(), FPtr(unsafe_from_address=given), Int32(first_word), Int32(1 if mm else 0), Int32(s),
            Int32(units), grid_dim=(units + _TPB - 1) // _TPB, block_dim=_TPB)
    if words_home[DType.int32](refused, 1)[0] != 0:
        raise Error("pharmadev tangent: a subject has a physiology the model refuses")
    # the engine's group (pharmadev/tangent_run.mojo): the rows above, an initial amount (-1) or a dose modifier (-2, -3)
    var group = PK_DIR_GIVEN
    if first_word == -1:
        group = PK_DIR_INITIAL
    elif first_word < -1:
        group = PK_DIR_BIO + (-2 - first_word)
    var rows = laid.room(units * row_stride)
    var unit_dmod = laid.room(units * 4 * n2)
    var unit_x0 = laid.room(units * n2)
    var dmod_at = Int(dmod.unsafe_ptr())
    var x0_at = Int(x0.unsafe_ptr())
    pk_tangent_units_device(ctx, group, False, 0, False, linear, PB_N, s, dirs, base, PB_PRM, given, PB_PRM, dmod_at, x0_at,
                            rows, row_stride, unit_dmod, unit_x0, half)
    _ = phys^  # read by the launches above, which have waited
    _ = dmod^
    _ = x0^
    var rows_word = laid.word(rows, units * row_stride)
    var dmod_word = laid.word(unit_dmod, units * 4 * n2)
    var x0_word = laid.word(unit_x0, units * n2)
    var a: List[Int] = [
        pk_word(aa, 0), pk_word(aa, 1), pk_word(aa, 2), rows_word, dmod_word, x0_word, pk_word(aa, 6), pk_word(aa, 7),
        pk_word(aa, 8),
    ]
    var p: List[Int] = [
        method, PK_ROUTE_IV, n2, units, unit_rows, row_stride, pk_word(pp, 4), pk_word(pp, 5), pk_word(pp, 6),
    ]
    pkpd_check(PKPD_SIM, Int(a.unsafe_ptr()), 9, Int(p.unsafe_ptr()), 9, ff, 6, result)
    pkpd_sim_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), ff)
    _ = len(a)
    _ = len(p)
    laid.keep()  # (its rooms were read by the runs above)
