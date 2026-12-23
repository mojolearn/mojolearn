# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NMF's RUN decisions (lane typed-core-L4, 2026-12-04; the contract is docs/plans/TYPED_CORE.md, the template its
section 4): the component count, the initialization route and its refusal, the
custom-factor shape check, the transform width check and the fit request. Typed words in, typed words out; the door
(bindings/nmf_native_door.mojo) reads the words, the member (core/xdecomp_member.mojo) builds the same initialization
route and fit request, and the native checks reach them through the member.

Every function is the expression the door (and, where named, the member) wrote inline before; no value changes.
"""
from checks.numerics import identical_pow64
from x_decomp.nmf_native_api import NMFFitRequest
from x_decomp.nmf import NmfArgs
from x_decomp.nmf_words import NMF_INIT_RANDOM, NMF_INIT_NNDSVDA  # the leaf (split-stack-linalg): no solver import

#: The initialization word of a default `init` (None): the route `nmf_fit_init` chooses.
comptime NMF_INIT_WORD_DEFAULT = -1

# (audit w736a, 2026-12-23: the old door's loss and solver words, `nmf_beta`, `nmf_solver_refuse` and `nmf_solver`,
# deleted: only the contract check called them since the door went; core/schema/xdecomp.json's beta_loss and solver rows
# decide both, and beta_loss takes any finite number)

@always_inline
def nmf_components(given_auto: Bool, requested: Int, d: Int) -> Int:
    """n_components: the feature count for None/'auto', else the requested int. Was: door `nmf_fit_transform`;
    the member's `d if words[1] < 0.0 else Int(words[1])` is this with `given_auto = words[1] < 0.0`."""
    return d if given_auto else requested


def nmf_fit_init(init: Int, nc: Int, n: Int, d: Int) raises -> Int:
    """The initialization code: a negative `init` (the default word) is nndsvda when n_components fits under
    min(n, d), else random; any initialization but random is refused above that bound. Was: door
    `nmf_fit_transform` (the name `nndsvda`/`random` it chose, then the code) and member `_fit_nmf_rows`, two
    copies."""
    var smaller = min(n, d)
    var code = init
    if code < 0:
        code = NMF_INIT_NNDSVDA if nc <= smaller else NMF_INIT_RANDOM
    if code != NMF_INIT_RANDOM and nc > smaller:
        # (audit deleted-api-audit: scikit-learn's and the old package's ValueError; with no class word the adapters
        # raised the core's generic error, a RuntimeError in Python)
        raise Error("ValueError: init = 'nndsvd' can only be used when n_components <= min(n_samples, n_features)")
    return code


def nmf_check_custom(n: Int, d: Int, w_rows: Int, w_cols: Int, h_rows: Int, h_cols: Int) raises -> Int:
    """init='custom': W (n, nc) and H (nc, d) with nc the rows of H, which is returned. Was: door
    `nmf_fit_transform`."""
    var nc = h_rows
    if w_rows != n or w_cols != nc or h_cols != d:
        # (the old package's ValueError: bindings/mojolearn/tests/test_nmf_native_boundary.py:215 at e8b04101e1^)
        raise Error("ValueError: NMF: W must be (n_samples, n_components) and H (n_components, n_features) for "
            + "init='custom'")
    return nc


def nmf_check_features(cols: Int, fitted: Int) raises:
    """transform: X has the fitted feature count. Was: door `nmf_transform` and member `_query_nmf_rows` (same
    words)."""
    if cols != fitted:
        raise Error("X has " + String(cols) + " features, but NMF is expecting " + String(fitted))


def nmf_batch_rho(forget_factor: Float64, batch: Int, n: Int) -> Float64:
    """MiniBatchNMF's `forget_factor ** (batch_size / n_samples)` (lane w736): what the accumulators keep at each
    step. The host's portable binary64 power; the factor itself when one mini-batch is the whole of X."""
    if batch >= n:
        return forget_factor
    return identical_pow64(forget_factor, Float64(batch) / Float64(n))


def nmf_batch_check_features(cols: Int, fitted: Int) raises:
    """MiniBatchNMF's partial_fit and transform: X has the fitted feature count (scikit-learn's words)."""
    if cols != fitted:
        raise Error("ValueError: X has " + String(cols) + " features, but MiniBatchNMF is expecting " + String(fitted)
                    + " features as input.")


def nmf_fit_request(source: Int, w_given: Int, h_given: Int, w_output: Int, h_output: Int, n: Int, d: Int, nc: Int,
                    init: Int, solver: Int, var args: NmfArgs, test_finite: Bool) -> NMFFitRequest:
    """The fit request: a factor not given (-1) reads the H output in its place, as both callers wrote it (the door's
    `w_address if w_address >= 0 else h_output`, the member's `h_output, h_output`)."""
    return NMFFitRequest(source, w_given if w_given >= 0 else h_output, h_given if h_given >= 0 else h_output,
                         w_output, h_output, n, d, nc, init, solver, args^, test_finite)
