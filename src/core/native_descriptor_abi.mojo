# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Private named-operation ABI for sibling native modules. These are not public
# Torch/MAX per-operation adapters. All 64-bit metadata vectors are borrowed
# until return; the provider holds buffer/module owners and the GIL boundary.
# Arguments: operation, addresses/count, integers/count, Float64 scalars/count,
# result address, native error context and compiled native UTF-8 error sink.
comptime NativeDescriptorError = def(Int, Int, Int) thin abi("C") -> NoneType
comptime NativeDescriptorCall = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, NativeDescriptorError,
) thin abi("C") -> Int
