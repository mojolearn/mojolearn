# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCVI's runs on this library's column (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): autograd/scvi_member.mojo
`_fit_run` / `_infer_run` moved UNCHANGED here (renamed `scvi_fit_run` / `scvi_infer_run`), so the SCVI member reaches
the model's programs only through the stack's seam (autograd/seam_nnrt_scvi.mojo: in the single library an inlined
direct call of these, in a split build the stack unit's SEAM_NNRT_SCVI_FIT / _INFER answered by capi/split/unit_nnrt.mojo
with these same calls). Never overlaid.

THE COLUMN (core/member_route_rule.mojo MEMBER_ROUTE_COLUMN_HOST): the CPU library runs on `HostExec`, a GPU library on
`DeviceExec`. Once per fit, once per inference call: the whole training loop and the whole chunked inference run
inside (autograd/scvi_model.mojo)."""
from core.cast_in import CastIn
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from core.scvi_types import ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts
from autograd.scvi_model import scvi_fit, scvi_infer


def scvi_fit_run(cfg_ints: List[Int], cfg_floats: List[Float64], opt: ScviFitOptions, x: ScviCounts, batch: CastIn,
                 labels: CastIn, warm_addr: Int, warm_count: Int, curve: Int, val_curve: Int) raises -> ScviFitResult:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return scvi_fit[HostExec](HostExec(), cfg_ints, cfg_floats, opt, x, batch, labels, warm_addr, warm_count,
                                  curve, val_curve)
    else:
        return scvi_fit[DeviceExec](DeviceExec(), cfg_ints, cfg_floats, opt, x, batch, labels, warm_addr, warm_count,
                                    curve, val_curve)


def scvi_infer_run(cfg: ScviConfig, io: ScviInferOptions, x: ScviCounts, batch: CastIn, labels: CastIn,
                   params_addr: Int, dst: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = scvi_infer[HostExec](HostExec(), cfg, io, x, batch, labels, params_addr, dst)
    else:
        _ = scvi_infer[DeviceExec](DeviceExec(), cfg, io, x, batch, labels, params_addr, dst)
