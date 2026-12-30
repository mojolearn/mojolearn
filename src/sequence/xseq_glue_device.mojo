# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device image's x_sequence glue entry (lane calltable-xseq,
2026-11-11; its table publication is removed, see the note at the end). The
GPU route rows reach `x_sequence_glue_device_v1` through the nnrt seam and
call it with plain spans instead of the former Python entries.

The device choices are those the Python entries made: ETS(A, A|Ad, N) on the
team (`sequence/ets_team_impl.mojo`) when `ETS_TEAM or IDN_ETS_TEAM`, GARCH
and the Prophet fit on their one-block-per-series teams
(`sequence/fit_team_impl.mojo`); everything else `sequence/xseq_glue.mojo`.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.xseq_entry_table import (
    xseq_glue_check_spans, xseq_glue_ints, xseq_glue_floats, XS_ETS, XS_ETS_FORMS, XS_GARCH, XS_PROPHET_FIT,
)
from sequence.exec_device import DeviceExec
from sequence.ets_forms import ets_form_damped, ets_form_own_launch
from sequence.ets_forms_impl import ets_forms_close, ets_forms_open
from sequence.ets_team import ETS_TEAM, IDN_ETS_TEAM
from sequence.ets_team_impl import ets_team_fit, ets_team_impl
from sequence.fit_team_impl import garch_team_impl, prophet_fit_team_impl
from sequence.xseq_glue import xseq_glue_run


def xseq_ets_team_applies(ip: List[Int]) -> Bool:
    """Whether ets's integer parameters name the model the team fits:
    additive errors (ip[3] 0), an additive trend (ip[4] 1), no season
    (ip[7] 0)."""
    if len(ip) != 9 and len(ip) != 10:
        return False
    return ip[3] == 0 and ip[4] == 1 and ip[7] == 0


def xseq_glue_device_run(op: Int, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    var ex = DeviceExec()
    if op == XS_ETS:
        comptime if ETS_TEAM or IDN_ETS_TEAM:
            # Apple FAST default and the IDENTICAL default (the host binding
            # replays it in sequence/exec.mojo): ETS(A, A|Ad, N) one series
            # per block; every other model keeps ets_impl.
            # TOMBSTONE: MOJOLEARN_ETS_TEAM_OFF (old path; EXP:535 KEPT on Apple only) deleted 2026-11-15 by lane/expdel2-30-neural (named here only); code recoverable at e39daf79ad.
            # Restore: git apply experiments/removed/MOJOLEARN_ETS_TEAM_OFF.expdel2-30-neural.patch
            # TOMBSTONE: MOJOLEARN_IDN_ETS_TEAM_OFF (old path; EXP:2087 KEEP, IDENTICAL default) deleted 2026-11-15 by lane/expdel2-30-neural (named here only); code recoverable at e39daf79ad.
            # Restore: git apply experiments/removed/MOJOLEARN_IDN_ETS_TEAM_OFF.expdel2-30-neural.patch
            if xseq_ets_team_applies(ip):
                return ets_team_impl(ex, addrs, ip, fp)
    if op == XS_ETS_FORMS:
        comptime if ETS_TEAM or IDN_ETS_TEAM:
            # the choice among models: its ETS(A, A|Ad, N) candidates on the team, as above
            var plan = ets_forms_open(ex, addrs, ip, fp)
            for c in range(len(plan.forms)):  # driver-loop: over the candidates with a launch of their own
                if ets_form_own_launch(plan.forms[c]):
                    ets_team_fit(ex, plan.y, plan.forecast(c), plan.info(c), plan.final(c), plan.B, plan.n, plan.h,
                                 1 if ets_form_damped(plan.forms[c]) else 0, plan.settings)
            return ets_forms_close(ex, plan, addrs)
    if op == XS_GARCH:
        return garch_team_impl(ex, addrs, ip)
    if op == XS_PROPHET_FIT:
        return prophet_fit_team_impl(ex, addrs, ip, fp)
    return xseq_glue_run(ex, op, addrs, ip, fp)


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def x_sequence_glue_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _x_sequence_glue_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_sequence_glue_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The device glue entry (core/xseq_entry_table.mojo). Writes the body's
    result to `result`; a refusal goes to `sink` in the body's own words."""
    try:
        xseq_glue_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var value = xseq_glue_device_run(operation, xseq_glue_ints(aa, na), xseq_glue_ints(pp, np),
                                         xseq_glue_floats(ff, nf))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


# REMOVED (lane w80-dead-optstep, 2026-12-14): `publish_x_sequence_device` and its owner slot
# (`XSequenceDeviceOwner`, "MojolearnXSequenceDeviceGlueOwnerV1"), the old device image's table publication of this
# entry and the member store. Nothing called it: the GPU route rows (sequence/member_route_rows_fam2g.mojo,
# tsa/forecast_x_rows.mojo) reach `x_sequence_glue_device_v1` and `seq_member_store_v1` through the nnrt seam
# (autograd/seam_nnrt_entries.mojo; in a split build capi/split/unit_nnkern.mojo and unit_nnseq.mojo answer them since
# the nnrt unit was cut, 2026-12-15), not through the table. Recoverable at a115eb634e.
