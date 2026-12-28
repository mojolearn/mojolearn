# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""autograd/seam_nnrt_scvi.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over it
by tools/ops/capi_split.py): the same names, each made through the neural stack unit (core/split_unit.mojo
SPLIT_OP_SEAM; capi/split/unit_nnrt.mojo answers with autograd/scvi_run.mojo's direct call). Once per fit or inference
call: the arguments cross by address (the counts, codes and parameter buffers stay where they are: no copy), the fit's
answer is written into this caller's value. Imports no tape, session or kernel module."""
from core.cast_in import CastIn
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NNSCVIRUN
from core.seam_ids_nnrt import SEAM_NNRT_SCVI_FIT, SEAM_NNRT_SCVI_INFER
from core.scvi_types import ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts


def seam_scvi_fit(cfg_ints: List[Int], cfg_floats: List[Float64], opt: ScviFitOptions, x: ScviCounts, batch: CastIn,
                  labels: CastIn, warm_addr: Int, warm_count: Int, curve: Int, val_curve: Int) raises -> ScviFitResult:
    var result = ScviFitResult()
    var addresses: List[Int] = [
        Int(Pointer(to=cfg_ints)), Int(Pointer(to=cfg_floats)), Int(Pointer(to=opt)),
        Int(Pointer(to=x)), Int(Pointer(to=batch)), Int(Pointer(to=labels)),
        Int(Pointer(to=result)),
    ]
    var ints: List[Int] = [warm_addr, warm_count, curve, val_curve]
    _ = split_unit_seam(SPLIT_UNIT_NNSCVIRUN, SEAM_NNRT_SCVI_FIT, addresses, ints^)
    _ = cfg_ints
    _ = cfg_floats
    _ = opt
    _ = x
    _ = batch
    _ = labels
    return result^


def seam_scvi_infer(cfg: ScviConfig, io: ScviInferOptions, x: ScviCounts, batch: CastIn, labels: CastIn,
                    params_addr: Int, dst: Int) raises:
    var addresses: List[Int] = [
        Int(Pointer(to=cfg)), Int(Pointer(to=io)), Int(Pointer(to=x)), Int(Pointer(to=batch)),
        Int(Pointer(to=labels)),
    ]
    var ints: List[Int] = [params_addr, dst]
    _ = split_unit_seam(SPLIT_UNIT_NNSCVIRUN, SEAM_NNRT_SCVI_INFER, addresses, ints^)
    _ = cfg
    _ = io
    _ = x
    _ = batch
    _ = labels
