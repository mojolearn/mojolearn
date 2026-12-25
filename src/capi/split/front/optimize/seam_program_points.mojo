# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize/seam_program_points.mojo IN A SPLIT BUILD (lane w816, 2026-12-24; staged over it by tools/ops/capi_split.py, overlay
"optimize/seam_program_points.mojo", for the front and every unit): the same names, one call each of the integrate
unit (capi/split/unit_integrate.mojo answers SEAM_SOBOL_POINTS and SEAM_PROGRAM_VALUES with the direct calls). Once each per
sobol_indices call of a function. The points, the values' list and the name are the caller's, held past the call. Imports no
optimize or randstreams module."""
from std.memory import bitcast
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_INTEGRATE
from core.seam_ids_u3 import SEAM_PROGRAM_VALUES, SEAM_SOBOL_POINTS


def seam_sobol_points(address: Int, n: Int, d: Int, seed: UInt64) raises:
    var addresses: List[Int] = [address]
    var ints: List[Int] = [n, d, Int(bitcast[DType.int64](seed))]  # (the seed as its bits: an argument's own address does not outlive its last use)
    _ = split_unit_seam(SPLIT_UNIT_INTEGRATE, SEAM_SOBOL_POINTS, addresses, ints^)


def seam_program_values(handle: Int, x: Int, rows: Int, d: Int, where: String, mut values: List[Float64]) raises -> Int:
    var outputs = 0
    var addresses: List[Int] = [x, Int(UnsafePointer(to=where)), Int(UnsafePointer(to=values)), Int(UnsafePointer(to=outputs))]
    var ints: List[Int] = [handle, rows, d]
    _ = split_unit_seam(SPLIT_UNIT_INTEGRATE, SEAM_PROGRAM_VALUES, addresses, ints^)
    return outputs
