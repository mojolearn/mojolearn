# SPDX-License-Identifier: Apache-2.0
"""THE INPUT ADMISSION OF THE DECOMPOSITION AND MANIFOLD MEMBER FAMILIES (lane fam1-e, 2026-12-06): every input
check the Python doors of PLS (22), Decomposition (31), XDecomp (32), Manifold (33), Cholesky (38) and Tsne (42)
make before their member call and the member does NOT repeat on its own path, as a Python-free core function with
the door's words and order, so a C / R / Mojo caller is refused the same way (AGENTS.md "The core is Mojo only").

  pls_host_admit(operation, x, y, est)              PLSRegression / PLSCanonical / CCA
  decomposition_host_admit(kind, operation, x, whiten, est)
                                                    PCA / TruncatedSVD
  (the other families' functions follow below, one per family)

WHO CALLS THEM: the language-neutral host door's admission (core/member_host_surface.mojo `member_host_admit`, a
shared file this lane does not edit) gets one branch per family that calls the function here; the Python doors
keep their own copy until the generated Python adapter replaces them (AGENTS.md part 2 "The order"): nothing under
bindings/ calls these yet, so no Python caller pays anything new.

The checks a member makes itself are not repeated here (a member with its own finite test on the kernel's upload,
a member's shape and count refusals): each function's docstring names what it leaves to the member and where.

Cost (AGENTS.md "Care"): each scan is one pass over the caller's host words split over the host's cores
(core/host_finite_scan.mojo `host_all_finite_f32`), once per public call, where the Python door makes the same pass;
nothing here runs inside a member's loop and nothing allocates. A view of a dtype or home the member does not take is
left to the member's own refusal (`dense_host` is False: no scan).
"""
from core.admitted_refusals import admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32
from core.member_abi import (
    MemberMatrix, MEMBER_F32, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def _finite_or_refuse(view: MemberMatrix, est: String, name: String) raises:
    """scikit-learn's non-finite refusal of a dense host float32 view (admit_x's words,
    core/admitted_refusals.mojo `admitted_finite_wording`): one parallel pass over its rows x cols words."""
    if view.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=view.data),
                                                               view.rows * view.cols):
        raise Error(admitted_finite_wording(est, name))


def pls_host_admit(operation: Int, x: MemberMatrix, y: MemberMatrix, est: String) raises:
    """PLS (family 22): the checks of bindings/pls_boundary_unpack.mojo `pls_public_unpack`, in its order:
      X finite (`_pls_input_deferred` -> admit_x_unrecorded; a GPU kit tests a deferred X on its upload in the
        same words, core/decomp_kit_run.mojo `borrow_tested`): every operation (fit, predict, transform,
        inverse_transform);
      y finite at a fit ("Input y contains NaN or infinity (<estimator>).", the door's `public_target` refusal).
    Left to the member (x_decomp/pls_member.mojo `_fit`, on every path): the sample counts of X and y, n >= 2,
    1 <= n_components <= bound, the query widths. `y is None` is the C API's missing required input."""
    _finite_or_refuse(x, est, "X")
    if operation == MEMBER_OP_FIT:
        _finite_or_refuse(y, est, "y")


comptime DECOMPOSITION_HOST_KIND_PCA = 0


def decomposition_host_admit(kind: Int, operation: Int, x: MemberMatrix, whiten: Bool, est: String) raises:
    """Decomposition (family 31; kind 0 PCA, 1 TruncatedSVD): the finite tests the doors make on the host and the
    member does not (bindings/member_decomposition_boundary_door.mojo `pca_public_query` :1194 admits a query's X
    with `defer_finite=not inverse and not whiten`; `tsvd_public_query` :1574 admits an inverse_transform's input
    by `decomp_admit`): an inverse_transform's X (both kinds) and a WHITENED PCA's transform X (`whiten`: the
    caller's reading of the state's whiten word, NEW word [5]; core/decomposition_member.mojo module note: "the
    caller's UNPACK admits an inverse_transform's input (and a whitened PCA transform's) finite").
    Left to the member: the fit's and an unwhitened transform's finite test (in the kernel, over its own upload, in
    admit_x's words), the 2 x 2 minimum, the n_components range, the feature widths."""
    if operation == MEMBER_OP_INVERSE_TRANSFORM or (
            operation == MEMBER_OP_TRANSFORM and kind == DECOMPOSITION_HOST_KIND_PCA and whiten):
        _finite_or_refuse(x, est, "X")
