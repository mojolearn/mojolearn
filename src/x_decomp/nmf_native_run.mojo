# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NMF's RUN decisions (lane typed-core-L4, 2026-12-04; the contract is docs/plans/TYPED_CORE.md, the template its
section 4): the loss word's beta, the solver, the component count, the initialization route and its refusal, the
custom-factor shape check, the transform width check and the fit request. Typed words in, typed words out; the door
(bindings/nmf_native_door.mojo) reads the words, the member (core/xdecomp_member.mojo) builds the same initialization
route and fit request, and the native checks reach them through the member.

Every function is the expression the door (and, where named, the member) wrote inline before; no value changes.
"""
from checks.numerics import identical_pow64
from x_decomp.nmf_native_api import NMFFitRequest
from x_decomp.nmf import NmfArgs
from x_decomp.nmf_words import NMF_INIT_RANDOM, NMF_INIT_NNDSVDA  # the leaf (split-stack-linalg): no solver import

#: The loss word UNPACK reads from `beta_loss` (by name, or a number equal to 0, 1 or 2 before any conversion).
comptime NMF_LOSS_OTHER = -1
comptime NMF_LOSS_FROBENIUS = 0
comptime NMF_LOSS_KULLBACK_LEIBLER = 1
comptime NMF_LOSS_ITAKURA_SAITO = 2
comptime NMF_LOSS_NUMBER = 3

#: The initialization word UNPACK reads from `init`: a false value takes the default route; an unknown name is
#: refused by the door in its own words (the name's repr) before the route is asked.
comptime NMF_INIT_WORD_DEFAULT = -1
comptime NMF_INIT_WORD_UNKNOWN = -2

#: The solver word: -1 names neither `cd` nor `mu` (the door refuses it with the solver's repr).
comptime NMF_SOLVER_UNKNOWN = -1


def nmf_beta(loss: Int, number: Float64) raises -> Float64:
    """The beta divergence of the loss word; `number` is the Float64 of a numeric loss (read only for
    NMF_LOSS_NUMBER). Was: door `_beta`'s name tests and returns."""
    if loss == NMF_LOSS_FROBENIUS:
        return 2.0
    if loss == NMF_LOSS_KULLBACK_LEIBLER:
        return 1.0
    if loss == NMF_LOSS_ITAKURA_SAITO:
        return 0.0
    if loss == NMF_LOSS_NUMBER:
        return number
    raise Error("beta_loss: 'frobenius', 'kullback-leibler' and 'itakura-saito' are carried; "
                + "a general float beta is not")


def nmf_solver_refuse(beta: Float64, mu: Bool) raises:
    """Coordinate descent carries only the Frobenius loss. Was: door `_validate`'s first test."""
    if beta != 2.0 and not mu:
        raise Error("Invalid beta_loss parameter: solver 'cd' does not handle beta_loss other than 'frobenius'")


@always_inline
def nmf_solver(mu: Bool, cd: Bool) -> Int:
    """The solver code (1 multiplicative update, 0 coordinate descent), or NMF_SOLVER_UNKNOWN for another word.
    Was: door `_validate` (`not cd and not mu` refused, then `1 if mu else 0`)."""
    if not cd and not mu:
        return NMF_SOLVER_UNKNOWN
    return 1 if mu else 0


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
