# SPDX-License-Identifier: Apache-2.0
"""THE ROUTES OF THE KERNEL AND PROBABILISTIC FAMILIES IN CORE (lane fam2-b, family wave pass 2, 2026-12-06):
KernelSvm (6), KernelRidge (7), KernelApprox (8), NaiveBayes (9), Discriminant (10), Gp (23), on the library's
own column (the CPU host column or one GPU vendor) in its own numeric mode, with NO Python and no image loaded by
Python. The orchestrator wires the two entry points into core/member_route_resolve.mojo `member_route`:

    if fam2b_route_serves(family):
        return fam2b_route(family, device, mode, vendor)

`fam2b_route` has exactly `member_route`'s signature and meaning: the filled `MemberPlan` (the family's member
entry, capabilities 0, and its `DeviceRoute`), or the request rule's refusal (core/member_route_rule.mojo; it
runs the rule itself, so it is correct wherever the two lines are placed). The route's mode is the library's (a
`fast` an identical library answers runs the identical kernels, the one rule of audit-capidev).

THE ROWS, each the route the family's Python member door builds from the image it loads, named here directly
(the tables compiled into this library; the host images' entries on the CPU column, the GPU images' on a GPU
column, which every GPU vendor builds: bindings/merged_groups.json "fast" / "identical" dirs carry _mojolearn_x_prep
(_mojolearn_native_prep), _mojolearn_svm, _mojolearn_kernel_methods and _mojolearn_gp (_mojolearn_native_kernel) for
every target; on macOS _mojolearn_x_prep is a `darwin_metal1` member (--target-accelerator metal:1) and the other three
are default-class files compiled for the builder's Metal GPU, bindings/merged_build.sh:22-40):

  family            CPU column                                 GPU column (metal, cuda, hip)
  KERNEL_SVM        entry svc_host_v1 (SVC_TABLE_COUNT)        entry svc_binary_v1, second svc_device_native_v1
                    third svr_host_native_v1                   (SVC_DEVICE_COUNT), third svr_device_native_v1
                    (bindings/member_kernel_svm_boundary_door.mojo:139-181 `kernel_svm_member_route`: the SVR table
                    is SVR's own entries and, on a GPU route, SVC's lease of its device copies. The door gives a
                    HOST SVC no third; here both kinds get it, as Linear's row gives both kinds both solver slots:
                    a host SVC reads `third` only through `_lease`, which runs only with `second`, a GPU route,
                    svm/kernel_svm_member.mojo:1158-1160, :474.)
                    fourth xn_native_v1 (XN_OPERATION_COUNT), the host file's on the CPU column and the device
                    file's on a GPU column (lane M-SVM, pass 3): the fingerprint kernels' x_neighbors table, which
                    the member reads only for kernel='tanimoto' / 'minmax' (`_xn`: their Gram matrix and each
                    query's cross-kernel), the table the Python door connects for those kernels
                    (bindings/kernel_svm_member_public_door.mojo `_ksvm_fp_route`: the estimator's device and mode).
                    Every other kernel never reads it: one word write per route.
  KERNEL_RIDGE,     entry km_host_v1 (KERNEL_METHOD_OPERATIONS) entry km_native_v1
  KERNEL_APPROX     flags: the table's capability word, operation 14 (bindings/member_kernel_ridge_boundary_door.mojo
                    :100-127, member_kernel_approx_boundary_door.mojo:162-177, `_km_route` /
                    `kernel_method_member_provider`: the same table and word in both modes); the host column is
                    identical only (kernel_methods/descriptor_host.mojo:120), as the CPU library is.
  NAIVE_BAYES,      entry x_prep_transport_host_v1 (XP_OP_COUNT) entry x_prep_transport_device_v1
  DISCRIMINANT      flags core/naive_bayes_member.mojo `naive_bayes_route_image_flags[device_column]()`: the image
                    words the door's `_route` (bindings/member_naive_bayes_boundary_door.mojo:67-113, the
                    Discriminant door calls the same `_route`) reads from the image's exports, from the switches
                    that decide them. The Discriminant mode words (NEW words 7-9) are the member's own comptime
                    since this lane (core/discriminant_member.mojo DA_MODE_*): no route word left.
  GP                entry gp_native_v1[GPHostKernels]           entry gp_native_v1[GPDeviceKernels]
                    (GP_NATIVE_COUNT), flags the entry's GP_CAPABILITIES answer (gaussian_process/
                    gp_native_boundary_run.mojo `GPNative`); second scaler_native_v1[Scaler<Host|Device>Kernels]
                    and third prep_program_v1[PrepProgram<Host|Device>Kernels], word 0 as the door's
                    (bindings/gpr_member_public_door.mojo:211-235, set by the door only with normalize_y; here
                    for every GP route: the member reads them only when its word 2, normalize_y, is 1,
                    gaussian_process/gp_member.mojo:608-622, and asks the scaler entry for its direct word
                    there, the word the door packed as NEW word 7).

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as
core/member_route_resolve.mojo guards its own. No CPU route substitutes for a GPU kernel: every one of the six
families has its kernel on every GPU vendor, so no vendor is refused here.

COST (AGENTS.md "Care"): resolution is a metadata operation, a handful of word writes per route and, for the
kernel methods and Gp, one capability call through the named entry (KMeans' row does the same), once per member
construction or public C call, never per row. Serial by nature: there is no independent numerical work to split.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.member_families import (
    MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_KERNEL_APPROX, MEMBER_FAMILY_NAIVE_BAYES,
    MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_GP,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# KernelSvm (SVC, SVR)
from svm.kernel_svm_member import kernel_svm_member_v2
from core.svc_native_api import SVC_TABLE_COUNT, SVC_DEVICE_COUNT
from core.svr_native_api import SVR_NATIVE_COUNT
from svm.host.native_descriptor_dispatch import svc_host_v1
from svm.host.svr_native_host import svr_host_native_v1
from svm.native_descriptor_dispatch import svc_binary_v1
from svm.svc_native_device import svc_device_native_v1
from svm.svr_native_device import svr_device_native_v1
# the fingerprint kernels' x_neighbors table (lane M-SVM): the host and the device files each define `xn_native_v1`,
# imported here under the names core/member_route_rows_fam2d.mojo gives them
from x_neighbors.native_descriptor_host import xn_native_v1 as xn_native_host_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_device_v1
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
# KernelRidge, KernelApprox (Nystroem, RBFSampler)
from kernel_methods.kernel_ridge_member import kernel_ridge_member_v2
from kernel_methods.kernel_approx_member import kernel_approx_member_v2
from kernel_methods.descriptor_schema import KERNEL_METHOD_OPERATIONS
from kernel_methods.descriptor_host import km_host_v1
from kernel_methods.native_descriptor_dispatch import km_native_v1
# NaiveBayes, Discriminant
from core.naive_bayes_member import naive_bayes_member_v2, naive_bayes_route_image_flags
from core.discriminant_member import discriminant_member_v2
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
from x_prep.transport_abi import XP_OP_COUNT
# Gp (GaussianProcessRegressor, GaussianProcessClassifier)
from gaussian_process.gp_member import gp_member_v2
from gaussian_process.gp_native_provider import gp_native_v1
from gaussian_process.gp_native_host import GPHostKernels
from gaussian_process.gp_native_device import GPDeviceKernels
from core.gp_native_api import GPDriver, GP_CAPABILITIES, GP_NATIVE_COUNT
from core.scaler_native_api import scaler_native_v1, prep_program_v1
from preprocessing.scaler_native_host import ScalerHostKernels
from preprocessing.scaler_native_device import ScalerDeviceKernels
from x_prep.prep_program_native_host import PrepProgramHostKernels
from x_prep.prep_program_native_device import PrepProgramDeviceKernels

#: The families this file routes, for the resolver's refusal words (core/member_route_resolve.mojo
#: MEMBER_ROUTE_FAMILIES gains them when the orchestrator wires `fam2b_route`).
comptime FAM2B_ROUTE_FAMILIES = (
    "KernelSvm (6), KernelRidge (7), KernelApprox (8), NaiveBayes (9), Discriminant (10), Gp (23)")
#: kernel_methods/native_descriptor_dispatch.mojo and descriptor_host.mojo operation 14: the provider's capability
#: word (KRR_IDN_PTR_IN | NYS_IDN_FIT_PTR_IN << 1 | KM_FAST_PTR_IN << 2 | KM_FAST_RBF_RESIDENT << 3; the host 0),
#: the word the door reads with `kernel_method_metadata(native, 14)`.
comptime _KM_OP_CAPABILITIES = 14


def fam2b_route_serves(family: Int) -> Bool:
    """Whether `fam2b_route` routes `family` (on either column)."""
    return (family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE
            or family == MEMBER_FAMILY_KERNEL_APPROX or family == MEMBER_FAMILY_NAIVE_BAYES
            or family == MEMBER_FAMILY_DISCRIMINANT or family == MEMBER_FAMILY_GP)


def _fam2b_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule (core/member_route_rule.mojo), in `member_route_refusal`'s order: device, vendor, mode;
    then a family this file does not route. "" when routed. Compares only; the success path builds nothing."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not fam2b_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + FAM2B_ROUTE_FAMILIES)
    return String("")


def _metadata(entry: NativeDescriptorCall, operation: Int) raises -> Int:
    """One metadata operation of a provider table (no operands), as core/kmeans_native_api.mojo and
    core/gp_native_api.mojo `metadata` call it."""
    var a: Array[Int, 0] = []
    var p: Array[Int, 0] = []
    var f: Array[Float64, 0] = []
    return native_descriptor_call_fixed(entry, operation, a, p, f)


def fam2b_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member (one of FAM2B_ROUTE_FAMILIES) on this library's column: `plan.family`,
    `plan.member` (the family's member entry, capabilities 0) and `plan.route` (its kernel entries, the library's
    mode and vendor words, the family's row, module note); params, devices, scope and pins are the caller's.
    Raises the request rule's words otherwise (core/member_route_resolve.mojo `member_route`'s meaning)."""
    var refusal = _fam2b_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.flags = 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_KERNEL_SVM:
            route.entry = EntryRef(svc_host_v1, entry_ref_word(m, v, SVC_TABLE_COUNT))
            route.third = EntryRef(svr_host_native_v1, entry_ref_word(m, v, SVR_NATIVE_COUNT))
            route.has_third = True
            route.fourth = EntryRef(xn_native_host_v1, entry_ref_word(m, v, XN_OPERATION_COUNT))
            route.has_fourth = True
        elif family == MEMBER_FAMILY_KERNEL_RIDGE or family == MEMBER_FAMILY_KERNEL_APPROX:
            route.entry = EntryRef(km_host_v1, entry_ref_word(m, v, KERNEL_METHOD_OPERATIONS))
            route.flags = _metadata(route.entry.call, _KM_OP_CAPABILITIES)
        elif family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
            route.entry = EntryRef(x_prep_transport_host_v1, entry_ref_word(m, v, XP_OP_COUNT))
            route.flags = naive_bayes_route_image_flags[False]()
        else:
            route.entry = EntryRef(gp_native_v1[GPHostKernels], entry_ref_word(m, v, GP_NATIVE_COUNT))
            route.flags = GPDriver(route.entry.call).metadata(GP_CAPABILITIES)
            route.second = EntryRef(scaler_native_v1[ScalerHostKernels], 0)
            route.third = EntryRef(prep_program_v1[PrepProgramHostKernels], 0)
            route.has_second = True
            route.has_third = True
    else:
        if family == MEMBER_FAMILY_KERNEL_SVM:
            route.entry = EntryRef(svc_binary_v1, entry_ref_word(m, v, SVC_TABLE_COUNT))
            route.second = EntryRef(svc_device_native_v1, entry_ref_word(m, v, SVC_DEVICE_COUNT))
            route.has_second = True
            route.third = EntryRef(svr_device_native_v1, entry_ref_word(m, v, SVR_NATIVE_COUNT))
            route.has_third = True
            route.fourth = EntryRef(xn_native_device_v1, entry_ref_word(m, v, XN_OPERATION_COUNT))
            route.has_fourth = True
        elif family == MEMBER_FAMILY_KERNEL_RIDGE or family == MEMBER_FAMILY_KERNEL_APPROX:
            route.entry = EntryRef(km_native_v1, entry_ref_word(m, v, KERNEL_METHOD_OPERATIONS))
            route.flags = _metadata(route.entry.call, _KM_OP_CAPABILITIES)
        elif family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
            route.entry = EntryRef(x_prep_transport_device_v1, entry_ref_word(m, v, XP_OP_COUNT))
            route.flags = naive_bayes_route_image_flags[True]()
        else:
            route.entry = EntryRef(gp_native_v1[GPDeviceKernels], entry_ref_word(m, v, GP_NATIVE_COUNT))
            route.flags = GPDriver(route.entry.call).metadata(GP_CAPABILITIES)
            route.second = EntryRef(scaler_native_v1[ScalerDeviceKernels], 0)
            route.third = EntryRef(prep_program_v1[PrepProgramDeviceKernels], 0)
            route.has_second = True
            route.has_third = True
    if family == MEMBER_FAMILY_KERNEL_SVM:
        plan.member = MemberRef(EntryRef(kernel_svm_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_KERNEL_RIDGE:
        plan.member = MemberRef(EntryRef(kernel_ridge_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_KERNEL_APPROX:
        plan.member = MemberRef(EntryRef(kernel_approx_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_NAIVE_BAYES:
        plan.member = MemberRef(EntryRef(naive_bayes_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_DISCRIMINANT:
        plan.member = MemberRef(EntryRef(discriminant_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(gp_member_v2, 0), 0)
    plan.route = route
    return plan^
