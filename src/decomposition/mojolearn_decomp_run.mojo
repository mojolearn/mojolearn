# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN pieces of `bindings/_mojolearn_decomp.mojo` (PCA and TruncatedSVD, release
family decomp): the device context slot, the PCA whitening dimension checks and
device call, and the decomposition member publication at module init. Typed
Mojo only, no Python import (tools/python_free_dirs.sh).

Lane binding-split-2 (2026-11-28): `_pca_whiten_pointer`, `_pca_whiten_dims`
and `_pca_whiten_device` moved whole out of `glm/mojolearn_estimators_run.mojo`
with the PCA entries that call them, character for character. The context slot
is the estimators binding's, by the same string: one named SharedSlot per
process whichever binary creates it (core/neural_context.mojo), so PCA and
TruncatedSVD launch on the context they launched on in that binding.
`_f32_ptr` is `core.hostptr.f32_ptr` itself (that file's `_f32_ptr` was a
one-line call of it)."""
from core.hostptr import f32_ptr as _f32_ptr
from core.neural_context import process_ctx
from decomposition.decomposition_member import decomposition_member_publish
from decomposition.estimator import pca_whiten_inverse_transform_host, pca_whiten_transform_host
from decomposition.pca_native_device import PCA_DEVICE_API
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL
from checks.vendor import COMPILED_VENDOR

#: The estimators binding's process-lifetime DeviceContext slot
#: (glm/mojolearn_estimators_run.mojo `_DEVCTX_SLOT`, the same string), named
#: here so this binding does not compile the linear closure to read one constant.
comptime _DEVCTX_SLOT = "MojolearnEstimatorsContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnEstimatorsContextFastV3"


def _pca_whiten_pointer(
    address: Int, count: Int,
) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    if address <= 0 or address % 4 != 0:
        raise Error("PCA whitening requires positive aligned FP32 pointers")
    if address > 9223372036854775807 - count * 4:
        raise Error("PCA whitening pointer span overflows signed Int")
    return _f32_ptr(address)


def _pca_whiten_dims(nr: Int, nf: Int, nc: Int, nfit: Int) raises:
    if nr < 1 or nf < 1 or nc < 1 or nc > nf or nfit < 2:
        # one feature admitted with the one-column PCA fit (lane sk-kernels)
        raise Error("PCA whitening requires positive rows/features/components and fit_rows>=2")
    if nr > 2147483647 or nf > 2147483647 or nc > 2147483647 or nfit > 2147483647:
        raise Error("PCA whitening dimensions exceed Int32")
    if nr > 2147483647 // nf or nc > 2147483647 // nf:
        raise Error("PCA whitening matrix cell count exceeds Int32")


def _pca_whiten_device(
    xp: MutPointer[Float32, MutUntrackedOrigin],
    mp: MutPointer[Float32, MutUntrackedOrigin],
    cp: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float32, MutUntrackedOrigin],
    op: MutPointer[Float32, MutUntrackedOrigin],
    nr: Int, nf: Int, nc: Int, nfit: Int, inverse: Bool,
) raises:
    # Called with the GIL released by the door (bindings/_mojolearn_estimators.mojo _pca_whiten_apply).
    var ctx = process_ctx[_DEVCTX_SLOT]()
    if inverse:
        pca_whiten_inverse_transform_host(
            ctx, xp, cp, sp, mp, op, nr, nf, nc, nfit, device_checks=True
        )
    else:
        pca_whiten_transform_host(
            ctx, xp, mp, cp, sp, op, nr, nf, nc, nfit, device_checks=True
        )
    ctx.synchronize()



def _publish_decomposition_member() raises:
    # PCA and TruncatedSVD members (core/decomposition_member.mojo): they call the
    # PCA / TruncatedSVD entries their route carries, never a table.
    # Lane binding-split-2: published by this image at its init, as the estimators
    # binding did beside the linear member (glm/mojolearn_estimators_run.mojo
    # `_publish_linear_entry_table`, the same mode and vendor words); the publisher
    # address is this image's PCA descriptor table (any stable nonzero address of
    # the image, core/member_abi.mojo `member_publish`).
    var api = PCA_DEVICE_API.get_or_create_ptr()
    var vendor = (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1)
    decomposition_member_publish(Int(GLOBAL_NUMERIC_MODE), vendor, Int(api[].entries.unsafe_ptr()))
