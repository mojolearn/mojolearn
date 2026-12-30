# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The spectral entry of each column over its kernels, named by the route rows."""
from core.native_descriptor_abi import NativeDescriptorError
from spectral.spectral_native_api import SpectralNativeKernels, spectral_native_dispatch


def spectral_native_v1[K: SpectralNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return spectral_native_dispatch[K](operation, aa, na, pp, np, ff, nf, result, context, sink)
