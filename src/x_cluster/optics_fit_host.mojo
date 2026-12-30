# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from core.native_descriptor_abi import NativeDescriptorError
from x_cluster.variants_host import VariantsHostBackend
from x_cluster.optics_fit_dispatch import optics_fit_dispatch


def optics_fit_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return optics_fit_dispatch[VariantsHostBackend](operation, aa, na, pp, np, ff, nf, result, context, sink)
