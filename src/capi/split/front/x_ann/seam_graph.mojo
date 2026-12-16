# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_ann/seam_graph.mojo IN A SPLIT BUILD (sub-lane split-stack-nbr, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py, overlay "x_ann/seam_graph.mojo"): the same names, each whole graph build made through the nbr
stack unit (capi/split/unit_nbr.mojo answers with the direct call). Once per fit. Imports no x_ann module.

Layout (addresses | ints after the seam id):
  IVF_GRAPH_ENQUEUE  ctx, dx, dnd, dni | n, d, k, nlist, n_probes, seed_off      answer 1 built, 0 not
  IVF_GRAPH_HOST     (none) | x, n, d, k, nlist, n_probes, seed_off, nn_d, nn_i  answer 1 built, 0 not
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NBR
from core.seam_ids_nbr import SEAM_NBR_IVF_GRAPH_ENQUEUE, SEAM_NBR_IVF_GRAPH_HOST


def seam_ivf_graph_enqueue(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], n: Int, d: Int, k: Int, nlist: Int, n_probes: Int,
    seed_off: Int, mut dnd: DeviceBuffer[DType.float32], mut dni: DeviceBuffer[DType.int32],
) raises -> Bool:
    var addresses: List[Int] = [Int(UnsafePointer(to=ctx)), Int(UnsafePointer(to=dx)), Int(UnsafePointer(to=dnd)),
                                Int(UnsafePointer(to=dni))]
    var ints: List[Int] = [n, d, k, nlist, n_probes, seed_off]
    var built = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_IVF_GRAPH_ENQUEUE, addresses, ints^)
    _ = ctx
    _ = dx
    _ = dnd
    _ = dni
    return built != 0


def seam_ivf_graph_host(
    x: MutPointer[Float32, MutAnyOrigin], n: Int, d: Int, k: Int, nlist: Int, n_probes: Int, seed_off: Int,
    nn_d: MutPointer[Float32, MutAnyOrigin], nn_i: MutPointer[Int32, MutAnyOrigin],
) raises -> Bool:
    var addresses = List[Int]()
    var ints: List[Int] = [Int(x), n, d, k, nlist, n_probes, seed_off, Int(nn_d), Int(nn_i)]
    return split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_IVF_GRAPH_HOST, addresses, ints^) != 0
