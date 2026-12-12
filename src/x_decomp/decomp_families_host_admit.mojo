# SPDX-License-Identifier: Apache-2.0
"""THE INPUT ADMISSION OF THE DECOMPOSITION AND MANIFOLD MEMBER FAMILIES (lane fam1-e, 2026-12-06): every input
check the Python doors of PLS (22), Decomposition (31), XDecomp (32), Manifold (33), Cholesky (38) and Tsne (42)
make before their member call and the member does NOT repeat on its own path, as a Python-free core function with
the door's words and order, so a C / R / Mojo caller is refused the same way (AGENTS.md "The core is Mojo only").

  pls_host_admit(operation, x, y, est)              PLSRegression / PLSCanonical / CCA
  decomposition_host_admit(kind, operation, x, whiten, solver, mode, est)
                                                    PCA / TruncatedSVD
  xdecomp_host_admit(kind, operation, x, est)       the XDecomp kinds (core/schema/xdecomp.json)
  tsne_host_after_fit_xy(x)                         TSNE (the 2-sample minimum: after the FIT_XY stage, not at
                                                    the admission; see its docstring)
  cholesky_host_admit(operation, x, fitted_n)       Cholesky (square A; B's rows and columns)
  manifold_ignored_y(kind, family, operation, rows, y, est)
                                                    Isomap / LLE / MDS / ClassicalMDS / TSNE: the ignored y
  (UMAP, family 33, needs none: its member tests X and y itself, MEMBER_CAN_TEST_ROWS)
  decomp_families_host_shape(plan, state, kind)     [features, outputs, classes] of a fitted state of the six
                                                    families (the host door's `member_host_shape` reading)

WHO CALLS THEM: the language-neutral host door's admission (core/member_host_surface.mojo `member_host_admit`, a
shared file this lane does not edit) gets one branch per family that calls the function here; the Python doors
keep their own copy until the generated Python adapter replaces them (AGENTS.md part 2 "The order"): nothing under
bindings/ calls these yet, so no Python caller pays anything new.

The checks a member makes itself are not repeated here (a member with its own finite test on the kernel's upload,
a member's shape and count refusals): each function's docstring names what it leaves to the member and where.

Cost (AGENTS.md "Care"): each scan is one pass over the caller's host words split over the host's cores
(core/host_finite_scan.mojo `host_all_finite_f32`), once per public call, where the Python door makes the same pass;
nothing here runs inside a member's loop; a refusal builds its text on the refusal path only. A view of a dtype or home the member does not take is
left to the member's own refusal (`dense_host` is False: no scan).
"""
from core.admitted_refusals import admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.member_abi import (
    MemberMatrix, MEMBER_F32, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
)
from core.member_abi import (
    MemberPlan, MemberCall, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F64,
)
from core.member_abi import MEMBER_C64, MEMBER_C128  # lane nf-pa: a complex ignored y
from core.member_families import (
    MEMBER_FAMILY_PLS, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_MANIFOLD,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE,
)
from x_ann.mani_tsne_run import tsne_check_samples
from x_decomp.pca_fit_run import PCAFitRoute, pca_check_shape
from x_decomp.tsvd_run import _too_small as tsvd_too_small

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
    Left to the member (decomposition/pls_member.mojo `_fit`, on every path): the sample counts of X and y, n >= 2,
    1 <= n_components <= bound, the query widths. `y is None` is the C API's missing required input."""
    _finite_or_refuse(x, est, "X")
    if operation == MEMBER_OP_FIT:
        _finite_or_refuse(y, est, "y")


comptime DECOMPOSITION_HOST_KIND_PCA = 0


def decomposition_host_admit(kind: Int, operation: Int, x: MemberMatrix, whiten: Bool, solver: Int, mode: Int,
                             est: String) raises:
    """Decomposition (family 31; kind 0 PCA, 1 TruncatedSVD): the finite tests the doors make on the host and the
    member does not (bindings/member_decomposition_boundary_door.mojo `pca_public_query` :1194 admits a query's X
    with `defer_finite=not inverse and not whiten`; `tsvd_public_query` :1574 admits an inverse_transform's input
    by `decomp_admit`): an inverse_transform's X (both kinds) and a WHITENED PCA's transform X (`whiten`: the
    caller's reading of the state's whiten word, NEW word [5]; core/decomposition_member.mojo module note: "the
    caller's UNPACK admits an inverse_transform's input (and a whitened PCA transform's) finite").
    At a FIT, the shape refusals the doors make right after X and BEFORE n_components and the randomized words
    (audit lane afam1-e: on the C path the schema's fit_data checks of n_components run before the member's fit,
    so without this a too-small X with a bad n_components was refused for n_components, in Python for the
    shape): PCA `pca_public_fit` :1028 `pca_check_shape` (core/pca_fit_run.mojo, the one body: the 2-row
    minimum, randomized's 2 columns, 'full' off identical needing rows >= cols); TruncatedSVD `tsvd_public_fit`
    :1466 (`rows < 2 or cols < 2`, x_decomp/tsvd_run.mojo `_too_small`'s words). `solver` is NEW word [4] (0
    exact, 1 'full', 2 'randomized'); `mode` the route's numeric mode (1 identical). The member repeats them on
    every path (core/decomposition_member.mojo `_fit_pca` :739, `_fit_tsvd` :919): two integer compares once per
    fit, no scan.
    Left to the member: the fit's and an unwhitened transform's finite test (in the kernel, over its own upload, in
    admit_x's words), the n_components range, the feature widths."""
    if operation == MEMBER_OP_FIT and x.dense_host(MEMBER_F32):
        if kind == DECOMPOSITION_HOST_KIND_PCA:
            pca_check_shape(PCAFitRoute(solver == 1 and x.cols >= 2, solver == 2), x.rows, x.cols, mode)
        elif x.rows < 2 or x.cols < 2:
            raise Error(tsvd_too_small(x.rows, x.cols))
        return
    if operation == MEMBER_OP_INVERSE_TRANSFORM or (
            operation == MEMBER_OP_TRANSFORM and kind == DECOMPOSITION_HOST_KIND_PCA and whiten):
        _finite_or_refuse(x, est, "X")


# The XDecomp kinds (core/xdecomp_member.mojo XDECOMP_KIND_*: member ABI numbers, fixed; restated here so the C
# library's admission does not import the member file's closure).
comptime XDECOMP_HOST_KIND_IPCA = 0
comptime XDECOMP_HOST_KIND_NMF = 3
comptime XDECOMP_HOST_KIND_GRP = 5
comptime XDECOMP_HOST_KIND_SRP = 6
comptime XDECOMP_HOST_KIND_ICA = 7
comptime XDECOMP_HOST_KIND_FA = 8
comptime XDECOMP_HOST_KIND_DL = 9
comptime XDECOMP_HOST_KIND_MBDL = 10
comptime XDECOMP_HOST_KIND_CODER = 11
comptime XDECOMP_HOST_KIND_SPCA = 12
comptime XDECOMP_HOST_KIND_MBSPCA = 13
comptime XDECOMP_HOST_KIND_ENVELOPE = 14
comptime XDECOMP_HOST_KIND_LDA = 15
comptime XDECOMP_HOST_KIND_ISOMAP = 16
comptime XDECOMP_HOST_KIND_CMDS = 19
comptime XDECOMP_HOST_KIND_ALS = 20


def _kit_finite_or_refuse(view: MemberMatrix, name: String) raises:
    """The typed kit's own words (bindings/decomp_kit_native_door.mojo `decomp_input`, `_M.from_input`): an empty
    input, then a non-finite one ("<name>: input must be finite; NaN/inf are unsupported"). The shape is printed
    as Python prints the tuple."""
    if not view.dense_host(MEMBER_F32):
        return
    if view.rows * view.cols == 0:
        var shape = String("(") + String(view.rows) + ", " + String(view.cols) + ")"
        var what = String("feature(s)") if view.rows > 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what
            + " (shape=" + shape + ") while a minimum of 1 is required.")
    if not host_all_finite_f32(_F32P(unsafe_from_address=view.data), view.rows * view.cols):
        raise Error(name + ": input must be finite; NaN/inf are unsupported")


def xdecomp_host_admit(kind: Int, operation: Int, x: MemberMatrix, est: String) raises:
    """XDecomp (family 32): the X admission of each kind's public door that its member does not repeat, in the
    door's words (`kind`: the schema estimator's kind, core/schema/xdecomp.json; the state's capability mask does
    not tell the kinds apart):
      IncrementalPCA, the random projections, FastICA, FactorAnalysis, LatentDirichletAllocation: admit_x's words
        naming the class (bindings/decomp_inputs_unpack.mojo `decomp_admit` / `decomp_input`; the members document
        X as "admitted finite by the caller", core/xdecomp_member.mojo module note), every operation that reads X;
      the dictionary learners, SparseCoder, the sparse PCAs, MinCovDet / EllipticEnvelope: the typed kit's words
        (`kit_input(source, "X")`; an inverse_transform's input is "code" for the dictionary learners and
        SparseCoder, bindings/member_xdecomp_boundary_door.mojo `dl_public_query` :4744, `coder_public_query`
        :4908);
      AlternatingLeastSquares: the kit's words naming "user_items" (`als_public_fit` :5891).
    Left to the member: NMF (its kernel tests X over its own upload unless MEMBER_X_FINITE, and refuses negative
    values, x_decomp/nmf_owner.mojo:232); Isomap / LLE / MDS / ClassicalMDS (their door makes no finite test:
    bindings/manifold_lifecycle_native_door.mojo `manifold_input`); every data-dependent count refusal.
    The kit kinds' EMPTY input text differs from the shared empty check (core/admitted_rows_plan.mojo
    `admitted_rows_shape`, run first by core/member_host_surface.mojo `member_host_admit`): that shared check must
    yield to this one for those kinds (lane RESULT, SCHEMA READER NEEDS / shared-file list)."""
    if kind == XDECOMP_HOST_KIND_NMF:
        return
    if (kind == XDECOMP_HOST_KIND_DL or kind == XDECOMP_HOST_KIND_MBDL or kind == XDECOMP_HOST_KIND_CODER
            or kind == XDECOMP_HOST_KIND_SPCA or kind == XDECOMP_HOST_KIND_MBSPCA
            or kind == XDECOMP_HOST_KIND_ENVELOPE):
        var code = operation == MEMBER_OP_INVERSE_TRANSFORM and (
            kind == XDECOMP_HOST_KIND_DL or kind == XDECOMP_HOST_KIND_MBDL or kind == XDECOMP_HOST_KIND_CODER)
        _kit_finite_or_refuse(x, String("code") if code else String("X"))
        return
    if kind == XDECOMP_HOST_KIND_ALS:
        if operation == MEMBER_OP_FIT:
            _kit_finite_or_refuse(x, "user_items")
        return
    if (kind == XDECOMP_HOST_KIND_IPCA or kind == XDECOMP_HOST_KIND_GRP or kind == XDECOMP_HOST_KIND_SRP
            or kind == XDECOMP_HOST_KIND_ICA or kind == XDECOMP_HOST_KIND_FA or kind == XDECOMP_HOST_KIND_LDA):
        _finite_or_refuse(x, est, "X")


def manifold_ignored_y(kind: Int, family: Int, operation: Int, rows: Int, y: MemberMatrix, est: String) raises:
    """Isomap / LocallyLinearEmbedding / MDS / ClassicalMDS (XDecomp kinds 16 .. 19) and TSNE (family 42) fit(X, y)
    and fit_transform(X, y): the y scikit-learn ignores, checked as the old door checked it, right after X's admission
    (bindings/manifold_native_pack.mojo:123-128 -> bindings/manifold_lifecycle_native_door.mojo:245-297
    `manifold_ignored_target`, `_target_finite` :115-133; old-python-core r2 F14): a float32 / float64 y holding NaN or
    infinity is refused ("Input y contains NaN or infinity (<Est>)."; an integer, float16 or TEXT y is not scanned,
    as before), then a y whose length is not X's rows ("Found input variables with inconsistent numbers of samples").
    y comes AS GIVEN (the schema's "y:batch[n,c]?", any dtype; a strided one already made dense by the C boundary).
    The old door's sparse y (rows only, never densified) has no C form in a batch input: an adapter refuses it as a
    sparse batch. Once per fit given y: one parallel finite scan of its words; nothing for a fit without y, nothing
    for any other kind (two compares)."""
    if operation != MEMBER_OP_FIT or not y.supplied():
        return
    var manifold = (family == MEMBER_FAMILY_TSNE
                    or (family == MEMBER_FAMILY_XDECOMP and kind >= XDECOMP_HOST_KIND_ISOMAP
                        and kind <= XDECOMP_HOST_KIND_CMDS))
    if not manifold:
        return
    var code = y.dtype & 255
    var count = y.rows * max(y.cols, 1)
    if code == MEMBER_C64 or code == MEMBER_C128:
        # lane nf-pa: a complex y is refused as the old door's float conversion refused it, in the admission's words
        # (core/admission_array.mojo "Complex data not supported"); it was admitted (box run 0083, parity_a tail4
        # row 20). One compare per fit given y
        raise Error("ValueError: Complex data not supported: y holds "
            + (String("complex64") if code == MEMBER_C64 else String("complex128")) + " values (" + est + ")")
    if count > 0 and y.data != 0 and (code == MEMBER_F32 or code == MEMBER_F64):
        var finite = (host_all_finite_f32(_F32P(unsafe_from_address=y.data), count) if code == MEMBER_F32
                      else host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=y.data),
                                               count))
        if not finite:
            raise Error("Input y contains NaN or infinity (" + est + ").")
    if y.rows != rows:
        raise Error("Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
            + String(y.rows) + "]")


def tsne_host_after_fit_xy(x: MemberMatrix) raises:
    """Tsne (family 42): the door's first data check at a fit (bindings/mani_tsne_native_unpack.mojo `_tsne_fit`
    :135, x_ann/mani_tsne_run.mojo `tsne_check_samples`, scikit-learn's ensure_min_samples=2), which the member does
    not repeat. NOT an admission check (audit lane afam1-e2): Python admits X (bindings/manifold_native_pack.mojo
    :118 `manifold_input`), then resolves the route (`_tsne_fit` :122, numeric_mode in `_selected_mode`'s words,
    the schema's fit_xy stage), THEN makes this check, then every fit_data parameter check. So the staged fit calls
    it after its FIT_XY stage and before its FIT_DATA stage (core/member_host_door.mojo `_fit_steps`, a shared file:
    owed to the schema-reader lane; was `tsne_host_admit` at the admission, before FIT_XY, which refused a one-row X
    with a bad numeric_mode for the rows where Python refuses the mode). Once per fit, two integer compares.
    X's finite test is the member's entries' own (MEMBER_CAN_TEST_ROWS). The checks against the data that follow
    the parameters (perplexity < n_samples, the PCA start's bound) are the member's with TSNE_FIT_RESOLVE
    (umap/tsne_member.mojo)."""
    tsne_check_samples(x.rows, x.cols)


def cholesky_host_admit(operation: Int, x: MemberMatrix, fitted_n: Int) raises:
    """Cholesky (family 38): the refusals bindings/linalg_native_door.mojo makes before its member call and
    cholesky/cholesky_member.mojo documents as the caller's ("The caller makes every refusal in the class's words
    before the call"), in its words and order:
      fit (`_chol_fit`): A square ("mojolearn Cholesky: A must be square, got shape (r, c)", the shape as Python
        prints the tuple);
      solve (`_chol_solve`, MEMBER_OP_PREDICT): B's rows against the factor's n (`fitted_n`: SCALARS[0] of the
        state, the caller's one export read), then at least one column.
    The C API's B is a 2-D view (a 1-D B is n x 1), so the door's rank refusal has no C form. Non-finite and
    non-symmetric matrices: the entries' own refusals. Integer compares only: no scan."""
    if operation == MEMBER_OP_FIT:
        if x.rows != x.cols:
            raise Error("mojolearn Cholesky: A must be square, got shape (" + String(x.rows) + ", "
                + String(x.cols) + ")")
        return
    if operation == MEMBER_OP_PREDICT:
        if x.rows != fitted_n:
            raise Error("ValueError: mojolearn Cholesky: B has " + String(x.rows) + " rows, the factor is "
                + String(fitted_n) + " x " + String(fitted_n))
        if x.cols < 1:
            raise Error("ValueError: mojolearn Cholesky: B must have at least one column")


# ---------------------------------------------------------------- the fitted shape of a state of these families


def _scalars(plan: MemberPlan, state: Int) raises -> MemberMatrix:
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _scalar(view: MemberMatrix, at: Int) raises -> Int:
    if view.dtype != MEMBER_F64 or at >= view.rows * view.cols:
        raise Error("RuntimeError: mojolearn core: a fitted scalars block holds no word " + String(at))
    return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)[at])


def decomp_families_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    """[features, outputs, classes] of a FITTED state of these six families (the language-neutral host door's
    fitted-shape reading, core/member_host_surface.mojo `member_host_shape`, gets one branch per family that calls
    this), read from the SCALARS block each member documents (one export, no copy; an unfitted state is refused by
    the export in the member's words). `kind` is the schema estimator's kind (XDecomp's and Decomposition's kinds
    lay their scalars out differently). `outputs` is the transform's width (n_components_), PLS's the targets.
      PLS            [components, features, targets, rows]           -> (s1, s2)
      Decomposition  PCA [noise, nc, features, n]; TSVD [nc, features] -> (s2, s1) / (s1, s0)
      XDecomp        [count, features, ...] for every kind but MinCovDet / EllipticEnvelope ([features, ..]) and the
                     manifold kinds ([n, features, n_components, ..])
      Manifold       the training-rows block (rows x features) and the embedding block (rows x n_components)
      Cholesky       [n, info, nb, logdet, jitter]                    -> (n, n)
      Tsne           [n, features, n_components, kl, loop, rate, n_iter] -> (s1, s2)
    Once per attribute read: no loop over data."""
    var shape = List[Int](length=3, fill=0)
    var family = plan.family
    if family == MEMBER_FAMILY_MANIFOLD:
        var call = MemberCall(plan.route, state)
        call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        shape[0] = call.dst.cols
        var embedding = MemberCall(plan.route, state)
        embedding.block = MEMBER_BLOCK_FAMILY + 1
        _ = member_call(plan.member, MEMBER_OP_EXPORT, embedding)
        shape[1] = embedding.dst.cols
        return shape^
    var s = _scalars(plan, state)
    if family == MEMBER_FAMILY_PLS:
        shape[0] = _scalar(s, 1)
        shape[1] = _scalar(s, 2)
    elif family == MEMBER_FAMILY_DECOMPOSITION:
        if kind == DECOMPOSITION_HOST_KIND_PCA:
            shape[0] = _scalar(s, 2)
            shape[1] = _scalar(s, 1)
        else:
            shape[0] = _scalar(s, 1)
            shape[1] = _scalar(s, 0)
    elif family == MEMBER_FAMILY_XDECOMP:
        if kind == XDECOMP_HOST_KIND_ENVELOPE:
            shape[0] = _scalar(s, 0)
        elif kind == XDECOMP_HOST_KIND_ALS:
            shape[0] = _scalar(s, 1)
            shape[1] = _scalar(s, 2)
        elif kind >= XDECOMP_HOST_KIND_ISOMAP and kind <= XDECOMP_HOST_KIND_CMDS:
            shape[0] = _scalar(s, 1)
            shape[1] = _scalar(s, 2)
        else:
            shape[0] = _scalar(s, 1)
            shape[1] = _scalar(s, 0)
    elif family == MEMBER_FAMILY_CHOLESKY:
        shape[0] = _scalar(s, 0)
        shape[1] = shape[0]
    elif family == MEMBER_FAMILY_TSNE:
        shape[0] = _scalar(s, 1)
        shape[1] = _scalar(s, 2)
    else:
        raise Error("NotImplementedError: mojolearn core: decomp_families_host_shape reads families 22, 31, 32, 33, "
            + "38 and 42, not " + String(family))
    return shape^
