# SPDX-License-Identifier: Apache-2.0
"""THE LINALG STACK UNIT of the split C library (sub-lane split-stack-linalg, 2026-12-08; core/split_unit.mojo): no
member family and no function table of its own; it answers the linalg stack's coarse entries
(x_decomp/seam_linalg.mojo, seam ids 200-249 in core/seam_ids_linalg.mojo) for the units that use the stack
(cluster: KernelPCA's eigensolver and the x_decomp table; decomposition: the x_decomp table and store, the TSVD, IPCA
and NMF providers, the linalg table, the randomized PCA fits; linear: the TSQR table). Each answer is the direct
reference or call the single library inlines, on THIS column (comptime MEMBER_ROUTE_COLUMN_HOST, as the rows choose).
An entry table answered here is this unit's own function: a member call through the EntryRef the caller builds runs
here, one indirect call, as in the single library. Exports `mjunit_linalg_v1` only.

STATE (Care: compiled into a second binary): this unit holds none of its own. The x_decomp device pool, the device
contexts, the device-work lock, the TSQR tables' API records and every other process value live in named SharedSlots
(core/shared_slot.mojo: one value per name in the process), so this unit's code and a family unit's leaf code (for
example x_decomp/pool_slot.mojo `pool_buffer` in decomposition/impl/pca_owner.mojo) read the same values."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_LINALG
from core.seam_ids_linalg import (
    SEAM_LINALG_ENTRY, SEAM_LINALG_WORD, SEAM_LINALG_PCA_RANDOMIZED_HOST, SEAM_LINALG_PCA_RANDOMIZED_DEVICE,
    LINALG_ENTRY_XD_TABLE, LINALG_ENTRY_XD_STORE, LINALG_ENTRY_TSVD_DECOMP, LINALG_ENTRY_IPCA, LINALG_ENTRY_NMF,
    LINALG_ENTRY_KPCA_EIGEN, LINALG_ENTRY_LINALG_NATIVE, LINALG_ENTRY_LINEAR_TSQR,
    LINALG_WORD_TSVD_DECOMP_CAPS, LINALG_WORD_TSVD_DECOMP_QFIX,
)
from x_decomp.kpca_native_api import kpca_native_v1
from x_decomp.cells import F32Ptr
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.descriptor_device import x_decomp_device_v1
from x_decomp.member_store import x_decomp_store_v1
from x_decomp.host import HostExec
from x_decomp.device import DevExec
from x_decomp.pca_randomized import NoRDev, pca_randomized_fit_run
from x_decomp.pca_randomized_dev import DevRDev
from x_decomp.ipca_owner import NoIpcaDev
from x_decomp.ipca_owner_dev import DevIpcaDev
from x_decomp.decomp_owner_host import HostDecomp
from x_decomp.decomp_owner_dev import DevDecomp
from x_decomp.tsvd_native_decomp import TSVDDecompKernels, tsvd_decomp_native_v1
from x_decomp.ipca_native_provider import ipca_native_v1
from x_decomp.nmf_native_provider import nmf_native_v1
from x_decomp.kpca_native_provider import KPCAEigenKernels
from x_decomp.tsqr_descriptor_host import x_linear_tsqr_host_v1
from x_decomp.tsqr_descriptor_device import x_linear_tsqr_device_v1
from gemm.host.linalg_dispatch import linalg_native_v1 as linalg_native_host_v1
from gemm.linalg_dispatch import linalg_native_v1 as linalg_native_device_v1


@always_inline
def _address_of(call: NativeDescriptorCall) -> Int:
    """A thin C function's address (core/split_unit.mojo `_split_locate`'s form)."""
    var held = call
    var address = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return address


def _entry(which: Int) raises -> Int:
    """The address of entry table `which` on this column (the single form's references, in its order)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == LINALG_ENTRY_XD_TABLE:
            return _address_of(x_decomp_host_v1)
        # LINALG_ENTRY_XD_STORE is not answered on the CPU column (audit untangle-classical H, 2026-12-09): the
        # store is the x_decomp DEVICE pool as a scope transport (x_decomp/member_store.mojo enqueues
        # `_store_take_kernel`); the single library names it only on a GPU column
        # (decomposition/member_route_rows_fam2e.mojo `pls_route_row`, under `comptime if not
        # MEMBER_ROUTE_COLUMN_HOST`). Referencing it here made the host build of this unit compile a device kernel
        # with no accelerator target ("target 'unknown' is not supported by this build").
        if which == LINALG_ENTRY_TSVD_DECOMP:
            return _address_of(tsvd_decomp_native_v1[HostExec, NoRDev, False])
        elif which == LINALG_ENTRY_IPCA:
            return _address_of(ipca_native_v1[HostExec, NoRDev, False, NoIpcaDev])
        elif which == LINALG_ENTRY_NMF:
            return _address_of(nmf_native_v1[HostExec, NoRDev, False, HostDecomp])
        elif which == LINALG_ENTRY_KPCA_EIGEN:
            return _address_of(kpca_native_v1[KPCAEigenKernels[HostExec, NoRDev, False, HostDecomp]])
        elif which == LINALG_ENTRY_LINALG_NATIVE:
            return _address_of(linalg_native_host_v1)
        elif which == LINALG_ENTRY_LINEAR_TSQR:
            return _address_of(x_linear_tsqr_host_v1)
    else:
        if which == LINALG_ENTRY_XD_TABLE:
            return _address_of(x_decomp_device_v1)
        elif which == LINALG_ENTRY_XD_STORE:
            return _address_of(x_decomp_store_v1)
        elif which == LINALG_ENTRY_TSVD_DECOMP:
            return _address_of(tsvd_decomp_native_v1[DevExec, DevRDev, True])
        elif which == LINALG_ENTRY_IPCA:
            return _address_of(ipca_native_v1[DevExec, DevRDev, True, DevIpcaDev])
        elif which == LINALG_ENTRY_NMF:
            return _address_of(nmf_native_v1[DevExec, DevRDev, True, DevDecomp])
        elif which == LINALG_ENTRY_KPCA_EIGEN:
            return _address_of(kpca_native_v1[KPCAEigenKernels[DevExec, DevRDev, True, DevDecomp]])
        elif which == LINALG_ENTRY_LINALG_NATIVE:
            return _address_of(linalg_native_device_v1)
        elif which == LINALG_ENTRY_LINEAR_TSQR:
            return _address_of(x_linear_tsqr_device_v1)
    raise split_not_here("linalg", "entry table " + String(which))


def _word(which: Int) raises -> Int:
    """Capability word `which` on this column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == LINALG_WORD_TSVD_DECOMP_CAPS:
            return TSVDDecompKernels[HostExec, NoRDev, False].capabilities()
        elif which == LINALG_WORD_TSVD_DECOMP_QFIX:
            return TSVDDecompKernels[HostExec, NoRDev, False].qfix()
    else:
        if which == LINALG_WORD_TSVD_DECOMP_CAPS:
            return TSVDDecompKernels[DevExec, DevRDev, True].capabilities()
        elif which == LINALG_WORD_TSVD_DECOMP_QFIX:
            return TSVDDecompKernels[DevExec, DevRDev, True].qfix()
    raise split_not_here("linalg", "capability word " + String(which))


@always_inline
def _f32(aa: Int, na: Int, at: Int) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=split_int(aa, na, at))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the whole randomized PCA fits (per fit) before the entry tables (once per table per
    # process: the front keeps them, SplitLinalgEntries) and the capability words (per route)
    if seam == SEAM_LINALG_PCA_RANDOMIZED_HOST:
        # ints: seam, x, components, mean, variance, ratio, singular, rows, cols, n_components, oversamples,
        # iterations, auto_iterations, seed, finite_word (the front form's order)
        var noise = pca_randomized_fit_run[HostExec, NoRDev, False](
            _f32(pp, np, 1), _f32(pp, np, 2), _f32(pp, np, 3), _f32(pp, np, 4), _f32(pp, np, 5), _f32(pp, np, 6),
            split_int(pp, np, 7), split_int(pp, np, 8), split_int(pp, np, 9), split_int(pp, np, 10),
            split_int(pp, np, 11), split_int(pp, np, 12) != 0, split_int(pp, np, 13), split_int(pp, np, 14),
        )
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = noise
    elif seam == SEAM_LINALG_PCA_RANDOMIZED_DEVICE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("linalg", "the device randomized PCA fit (a GPU column's) on the CPU column")
        else:
            # the host form's ints, then x_dev
            var noise = pca_randomized_fit_run[DevExec, DevRDev, True](
                _f32(pp, np, 1), _f32(pp, np, 2), _f32(pp, np, 3), _f32(pp, np, 4), _f32(pp, np, 5),
                _f32(pp, np, 6), split_int(pp, np, 7), split_int(pp, np, 8), split_int(pp, np, 9),
                split_int(pp, np, 10), split_int(pp, np, 11), split_int(pp, np, 12) != 0, split_int(pp, np, 13),
                split_int(pp, np, 14), split_int(pp, np, 15),
            )
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = noise
    elif seam == SEAM_LINALG_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _entry(split_int(pp, np, 1))
    elif seam == SEAM_LINALG_WORD:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _word(split_int(pp, np, 1))
    else:
        raise split_not_here("linalg", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LINALG, aa, na)
    else:
        # no member family, function table or verify lane is this unit's (tools/ops/capi_units.json)
        raise split_not_here("linalg", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_linalg_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
