# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro binding's typed operations table ("mojolearn.astro.v1"), host image (lane nf-orbit, 2026-12-01).
HOST ONLY: no GPU import.
The operations, their addresses, integer words and Float64 scalars are astro/plan.mojo's; the public door
(bindings/astro_door.mojo) hands two List[Int] and one List[Float64] to the table with the GIL released (the shared
native descriptor transport, core/native_descriptor_abi.mojo; image/image_native.mojo's form). Typed Mojo only, no
Python import. Its slot name differs from the device table's, so a process holding both images (device="cpu" beside
a GPU set) keeps one table per image."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from checks.numerics import GLOBAL_NUMERIC_MODE
from astro.plan import ASTRO_MOST_FLOATS, ASTRO_OP_NUMERIC_MODE, astro_native_words
from astro.host.host import astro_run_host


def astro_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == ASTRO_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("astro native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    astro_native_words(op, a, p, f)
    astro_run_host(op, a, p, f)
    return 0


def astro_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(astro_native_operation, "astro", ASTRO_MOST_FLOATS, op, aa, na, pp, np, ff, nf, result,
                                   context, sink)
