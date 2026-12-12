#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The oracle fixtures of CSP and SPoC (lane new-csp, 2026-12-06): checks/oracle_fixtures/signal_csp/, one file per
estimator, written ONCE, offline, from MNE; the Mojo check checks/native_tests/oracle_signal_csp.mojo compares the
host column's fit and transform (signal/host/csp_host.mojo) to them. A TESTING TOOL: never product code, never run by
a test or the product.

Reference: mne.decoding.CSP and mne.decoding.SPoC (MNE >= 1.8; each file's `reference` line carries the version).

SIGNS: a generalized eigenvector's sign is the eigensolver's (LAPACK's is arbitrary, Mojolearn's Jacobi flips each
eigenvector's largest-magnitude entry positive before the back-substitution). Both sides are put in ONE canonical
form before the comparison: every filter row is multiplied by the sign of its largest-magnitude entry (the first on
a tie), and its pattern row by the same sign (pinv(V)'s row j changes sign with V's column j). The Mojo check applies
the same rule (`_canonical`).

The words (the check maps them onto signal/csp.mojo's CspRequest):
  N, C, T (input 0: X, float32 words N x C x T), K (classes; 0 for SPoC: input 1 the target), NCOMP, REG (0 None,
  1 a float, 2 ledoit_wolf, 3 oas, 4 shrunk), LOG (-1 None, 0 False, 1 True), COV_EST (0 concat, 1 epoch), INTO (0
  average_power, 1 csp_space), NORM_TRACE, RANK (-1 None, -2 full, or the rank), ORDER (0 mutual_info,
  1 alternate); float REGV; input 1 the class codes 0 .. K-1 as float32 words (or SPoC's target);
  outputs slot 0 filters_ (canonical), slot 1 patterns_ (canonical), slot 2 mean_, slot 3 std_, slot 4
  transform(X) (flattened: N x k, or N x k x T for csp_space).
  NULLMASK (written only when nonzero; audit native-fix3, 2026-12-09): bit j for each of the first k components that
  carries no power on the data (`null_components`: its largest band power over the epochs below float32's eps times
  the largest band power of any component and epoch: the reference's null direction of an average-referenced X).
  Its band power is rounding on both sides (about e^-21 in float32, e^-64 in float64), so its log power, its mean_ /
  std_ and its z-scored feature compare two roundings: slots 2, 3 and 4 hold the OTHER components only, and the
  check drops the same components from Mojolearn's after checking that Mojolearn finds them powerless by the same
  rule. filters_ and patterns_ stay whole (the null component's filter is a well-defined generalized eigenvector).
  The component is found by its power, never by an index: SPoC sorts by |eigenvalue|, and the null direction's
  eigenvalue is NOT small under a shrinkage (Cz and C both carry the per-epoch shrinkage terms there), so it can sort
  anywhere (component 1 of 5 in avg_ref_oas_full).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_csp.py --write
"""
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import mne
from mne.decoding import CSP, SPoC

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "signal_csp"
SEED = 20261206
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_csp.py --write"
MNE = f"mne {mne.__version__}"
REG = {None: 0, "ledoit_wolf": 2, "oas": 3, "shrunk": 4}


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def canonical(filters, patterns):
    """Every filter row times the sign of its largest-magnitude entry (the first on a tie), its pattern row too."""
    f = np.array(filters, dtype=np.float64)
    p = np.array(patterns, dtype=np.float64)
    for j in range(f.shape[0]):
        k = int(np.argmax(np.abs(f[j])))
        if f[j, k] < 0:
            f[j] = -f[j]
            p[j] = -p[j]
    return f, p


def mixing_of(r, c):
    """The fixed random mixing of `c` sources: the orthogonal factor of a random matrix (QR, signs fixed by R's
    diagonal; the same c x c draws as before, so every later draw is unchanged). wave34 (oracle_signal_csp, job 0101:
    two_default / two_rank_full patterns_ cell 12 at 2.5e-3, the avg-ref and rank-given cases' filters at 1-2%,
    Xdawn three_classes transform): the old mixing N(0, 1) + 2 I left B = C_0 + C_1 conditioned near 1e3-1e4, and
    the reduction S = L^-1 A L^-T of the generalized problem (scipy's and Mojolearn's alike) loses cond(B) eps:
    nothing in float64 (eps 1e-16), cond(B) 6e-8 / gap in float32, outside the cases' 2e-3. With an orthogonal mixing
    cond(B) is the sources' variance ratio alone (13 for TWO_SCALES), so float32 rounding over the smallest
    generalized-eigenvalue gap (0.043) is ~2e-5: every case then measures the arithmetic, not the conditioning.
    Tolerances unchanged."""
    q, rr = np.linalg.qr(r.normal(size=(c, c)) + 2.0 * np.eye(c))
    return q * np.sign(np.diag(rr))


def epochs(tag, n_per_class, c, t, gains):
    """Epochs of `c` channels mixing `c` sources by a fixed random matrix; class k scales source k by gains[k]."""
    r = rng(tag)
    mixing = mixing_of(r, c)
    xs, ys = [], []
    for k, g in enumerate(gains):
        for _ in range(n_per_class):
            s = r.normal(size=(c, t))
            s[k % c] *= g
            xs.append(mixing @ s)
            ys.append(k)
    return f32(np.array(xs)), np.array(ys)


def epochs_scaled(tag, n_per_class, c, t, scales):
    """Epochs of `c` channels mixing `c` sources by a fixed random matrix; class k scales source j by scales[k][j].
    native-fix2 (2026-12-08): the two-class data of `epochs("two", ..., [4.0, 0.25])` gave sources 0 and 1 the SAME
    generalized eigenvalue (16 / 17 = 1 / 1.0625) and the four unscaled sources another shared one, so the filters of a
    degenerate pair rotate inside their plane by (rounding / sampling gap) and the row of the smaller norm moved 0.5%
    between MNE's float64 and Mojolearn's float32 (oracle_signal_csp two_default row 1, the same row in every case
    without shrinkage; the shrinkage cases, which split the pair, passed). These scales give every source its own
    lambda_j = a^2 / (a^2 + b^2) (0.941, 0.735, 0.692, 0.5, 0.372, 0.2; |lambda - 0.5| distinct too, for
    mutual_info's order) and every class its own source variances, so each filter is a function of the data, not of
    rounding: float32 rounding of the covariances (~1e-6 relative) over the smallest gap (0.043) is ~1e-4, inside
    the cases' 2e-3."""
    r = rng(tag)
    mixing = mixing_of(r, c)
    xs, ys = [], []
    for k, gains in enumerate(scales):
        for _ in range(n_per_class):
            s = r.normal(size=(c, t))
            s *= np.asarray(gains, dtype=np.float64)[:, None]
            xs.append(mixing @ s)
            ys.append(k)
    return f32(np.array(xs)), np.array(ys)


#: the two-class scales of `epochs_scaled` (rows: class 0, class 1; columns: the six sources)
TWO_SCALES = [[4.0, 1.0, 1.65, 0.8, 1.1, 1.2],
              [1.0, 0.6, 1.1, 0.8, 1.43, 2.4]]


def refusal(fn):
    """MNE's own refusal of a call, as '<Type>: <message>' (AUDIT, audit-new-csp: the lane typed MNE 1.8's texts
    from memory; every text the product shows is now taken from the library here). Raises if the call is accepted."""
    try:
        fn()
    except (ValueError, TypeError, RuntimeError, NotImplementedError, AttributeError) as err:
        return f"{type(err).__name__}: {err}"
    raise AssertionError("the call was accepted; the fixture expects a refusal")


def refuse_case(fix, name, x, y, kind, words, fn, cut=None):
    """A fit-stage refusal the native check reaches through the fit (csp_fit_host): MNE's text, captured. cut: the
    text is kept up to this separator (MNE's class-count text ends with y's repr, which the core does not hold:
    mne/decoding/csp.py:233-236; the check matches the kept head as a substring)."""
    text = refusal(fn)
    if cut is not None:
        if cut not in text:
            raise AssertionError(f"{name}: MNE's text {text!r} no longer holds {cut!r}")
        text = text.split(cut)[0]
    n, c, t = x.shape
    cs = fix.case(name).op("SPOC" if kind == "spoc" else "CSP")
    cs.word("N", n).word("C", c).word("T", t).word("K", 0 if kind == "spoc" else len(np.unique(y)))
    for key, value in words.items():
        cs.word(key, value)
    cs.float("REGV", 0.0)
    cs.input(x, 1).input(np.asarray(y, dtype=np.float32), 1)
    cs.refuse(text)


TEXTS = pathlib.Path(__file__).resolve().parents[2] / "src" / "checks" / "oracle_fixtures" / "signal_csp_refusal_texts.json"


def construct_texts():
    """The construction / method refusals of CSP and SPoC whose words the C path holds in core/schema/csp.json and
    signal/csp_member.mojo, captured from MNE (fit called too, so a version that moved a check from __init__ to fit is
    captured the same way). tools/tests/test_signal_csp_texts.py compares the product's words to these."""
    x2, y2 = epochs("texts", 3, 3, 16, [4.0, 0.25])
    x3, y3 = epochs("texts3", 3, 3, 16, [4.0, 0.25, 2.0])
    fitted = CSP(n_components=2).fit(x2, y2)
    space = CSP(n_components=2, transform_into="csp_space").fit(x2, y2)
    low = CSP(n_components=3, rank={"mag": 2}).fit(x2, y2)
    out = {
        "mne": MNE,
        "n_components_float": refusal(lambda: CSP(n_components=1.5).fit(x2, y2)),
        "cov_est_unknown": refusal(lambda: CSP(cov_est="bogus").fit(x2, y2)),
        "transform_into_unknown": refusal(lambda: CSP(transform_into="bogus").fit(x2, y2)),
        "log_not_bool": refusal(lambda: CSP(log=1).fit(x2, y2)),
        "log_with_csp_space": refusal(lambda: CSP(log=True, transform_into="csp_space").fit(x2, y2)),
        "norm_trace_int": refusal(lambda: CSP(norm_trace=1).fit(x2, y2)),
        "component_order_unknown": refusal(lambda: CSP(component_order="bogus").fit(x2, y2)),
        "reg_out_of_range": refusal(lambda: CSP(reg=1.5).fit(x2, y2)),
        "reg_unknown": refusal(lambda: CSP(reg="bogus").fit(x2, y2)),
        "rank_float": refusal(lambda: CSP(rank=2.5).fit(x2, y2)),
        "rank_unknown": refusal(lambda: CSP(rank="bogus").fit(x2, y2)),
        "alternate_three_classes": refusal(lambda: CSP(component_order="alternate").fit(x3, y3)),
        "one_class": refusal(lambda: CSP().fit(x2[y2 == 0], y2[y2 == 0])),
        "transform_not_fitted": refusal(lambda: CSP().transform(x2)),
        "inverse_csp_space": refusal(lambda: space.inverse_transform(np.zeros((3, 2)))),
        "inverse_shape_2_3": refusal(lambda: fitted.inverse_transform(np.zeros((2, 3)))),
        "inverse_broadcast_2_3_3_2": refusal(lambda: low.inverse_transform(np.zeros((2, 3)))),
        "transform_channels_2_3_4_16": refusal(lambda: fitted.transform(np.zeros((2, 4, 16)))),
        "spoc_constant_y": refusal(lambda: SPoC().fit(x2, np.ones(len(y2)))),
    }
    return out


def null_components(filters, data, k):
    """The first k components that carry no power on `data` (float64, N x C x T): component j's band power
    mean_t (filters[j] . X_e[:, t])^2, as MNE's transform computes it, below float32's eps times the largest band power
    of any of the k components in any epoch, in every epoch. A general rule (the module note, NULLMASK): it finds the
    reference's null direction of an average-referenced X wherever its eigenvalue sorts it, and nothing in data whose
    components all carry power."""
    comp = np.einsum("jc,nct->njt", np.asarray(filters, dtype=np.float64)[:k], data)
    power = (comp * comp).mean(axis=2)
    bound = float(np.finfo(np.float32).eps) * float(power.max())
    return [j for j in range(k) if float(power[:, j].max()) < bound]


def case(fix, name, x, y, est, kind, words, regv=0.0, why="", fit_x=None):
    """fit_x: the float64 data MNE fits (x, its float32 rounding, is what Mojolearn reads); None: x itself."""
    data = np.asarray(x if fit_x is None else fit_x, dtype=np.float64)
    est.fit(x if fit_x is None else fit_x, y)
    feats = np.asarray(est.transform(x if fit_x is None else fit_x))
    f, p = canonical(est.filters_, est.patterns_)
    n, c, t = x.shape
    k = feats.shape[1]
    null = null_components(est.filters_, data, k)
    keep = [j for j in range(k) if j not in null]
    cs = fix.case(name).op("SPOC" if kind == "spoc" else "CSP")
    cs.word("N", n).word("C", c).word("T", t).word("K", 0 if kind == "spoc" else len(np.unique(y)))
    for key, value in words.items():
        cs.word(key, value)
    if null:
        cs.word("NULLMASK", sum(1 << j for j in null))
    cs.float("REGV", regv)
    cs.input(x, 1).input(np.asarray(y, dtype=np.float32), 1)
    cs.output(f, 1, 2e-3, 2e-4).output(p, 1, 2e-3, 2e-4)
    cs.output(np.asarray(est.mean_)[keep], 1, 2e-3, 1e-6).output(np.asarray(est.std_)[keep], 1, 2e-3, 1e-6)
    cs.output(feats[:, keep].ravel(), 1, 2e-3, 2e-4)
    cs.why(why or "MNE in float64, Mojolearn in float32: the covariances, the generalized eigenvectors (Cholesky + "
           "Jacobi against LAPACK's sygvd) and the band powers agree to float32's accumulated rounding")


def base_words(**kw):
    w = {"NCOMP": 4, "REG": 0, "LOG": -1, "COV_EST": 0, "INTO": 0, "NORM_TRACE": 0, "RANK": -1, "ORDER": 0}
    w.update(kw)
    return w


def gen_csp():
    fix = Fixture(FAMILY, "mojolearn.signal.CSP", f"{MNE} mne.decoding.CSP(n_components, reg, log, cov_est, "
                  "transform_into, norm_trace, rank, component_order).fit(X, y); filters_, patterns_, mean_, std_, "
                  "transform(X)", "mojolearn.signal.CSP(...).fit(X, y)", REGEN)
    x2, y2 = epochs_scaled("two", 12, 6, 128, TWO_SCALES)
    case(fix, "two_default", x2, y2, CSP(n_components=4), "csp", base_words())
    case(fix, "two_alternate_log_false", x2, y2, CSP(n_components=3, log=False, component_order="alternate"), "csp",
         base_words(NCOMP=3, LOG=0, ORDER=1))
    case(fix, "two_epoch_norm_trace", x2, y2, CSP(n_components=4, cov_est="epoch", norm_trace=True), "csp",
         base_words(COV_EST=1, NORM_TRACE=1))
    case(fix, "two_csp_space", x2, y2, CSP(n_components=2, transform_into="csp_space"), "csp",
         base_words(NCOMP=2, INTO=1))
    for reg in ("ledoit_wolf", "oas", "shrunk"):
        for cov_est in ("concat", "epoch"):
            case(fix, f"two_{reg}_{cov_est}", x2, y2, CSP(n_components=4, reg=reg, cov_est=cov_est), "csp",
                 base_words(REG=REG[reg], COV_EST=int(cov_est == "epoch")))
    case(fix, "two_float_reg", x2, y2, CSP(n_components=4, reg=0.3), "csp", base_words(REG=1), regv=0.3)
    case(fix, "two_rank_full", x2, y2, CSP(n_components=4, rank="full"), "csp", base_words(RANK=-2))
    # a rank-deficient X (the average reference: one null direction) with its rank given
    xr = x2 - x2.mean(axis=1, keepdims=True)
    xr = f32(xr)
    case(fix, "two_avg_ref_rank", xr, y2, CSP(n_components=4, rank={"mag": 5}), "csp", base_words(RANK=5),
         why="the decomposition in the top-5 eigenspace of the classes' mean covariance; float32 against float64")
    # AUDIT (audit-new-csp): THE COMMON EEG CASE, rank None on average-referenced data. MNE fits the float64
    # reference (rank 5 to 1e-16: its float64 tolerance finds 5); Mojolearn reads its float32 rounding, where the
    # null direction holds only to float32 rounding, and its float64 pivoted rank (trace C eps32^2) finds 5 too.
    # (Handing MNE the float32 words instead, its float64 tolerance would count the rounding as rank 6.)
    # csp-fix (2026-12-06), checked in the MNE 1.13.2 source: the rank is one for all the data
    # (mne/decoding/_covs_ged.py:84-92, tolerance C eps64 s_max: mne/rank.py:100-113, so the float32 words are
    # rank 6 to MNE, the float64 data 5), each class estimate is computed in its own top-5 eigenspace
    # (mne/cov.py:1341-1352, back at :1482), and CSP's default restr_type "restricting" (csp.py:133) restricts the
    # decomposition to the 5-dim principal subspace of the classes' mean covariance (_ged.py:24-25, :127-138; its
    # basis is an eigenbasis of the projector, cov.py:1285-1291, the same subspace as Mojolearn's top-5
    # eigenvectors, so the same filters) with B = S + R there (R_func=sum, csp.py:166; _ged.py:49-50). So CSP never
    # meets SPoC's singular C. Mojolearn's rank on float32 words answers what MNE answers on the float64 data they
    # were rounded from (signal/csp.mojo, "the data rank").
    x64 = np.asarray(x2, dtype=np.float64)
    x64 = x64 - x64.mean(axis=1, keepdims=True)
    # w43-csp (2026-12-12; job 0102: avg_ref_rank_none LW 2 cells, shrunk 14 cells, rank_given_below_data OAS 30
    # transform cells): below full rank MNE 1.13.2's DATA-DRIVEN shrinkage (ledoit_wolf, oas, shrunk) is not a
    # function of the data, so it cannot be an oracle. mne/cov.py:1353-1355 maps the channel picks into the subspace
    # with `np.searchsorted(used, picks)`, used = the mask's positions [C - r .. C - 1] (mne/cov.py:1794-1795, the
    # top r of eigh ascending): for one channel type that is [0] * (C - r + 1) + [1 .. r - 1], so LedoitWolf / OAS /
    # GridSearchCV(ShrunkCovariance) are fitted on C columns, the subspace's FIRST coordinate repeated C - r + 1 times
    # (cov.py:1390-1437), and `_ShrunkCovariance` takes mu over the same duplicated block (cov.py:1722-1724). That
    # first coordinate is the first unit eigenvector of eigh(P) (`_eigvec_subspace`, cov.py:1285-1291), P the
    # subspace's projector: its unit eigenvalue has multiplicity r, so LAPACK's choice of that vector is set by the
    # rounding of P, and the shrinkage lambda and the target change with it. Mojolearn computes what the code
    # intends and what the empirical and float-reg paths do (picks = the r subspace coordinates, n_features r,
    # mu = trace / r: signal/csp.mojo `csp_shrink_info`); checked by hand natively (signal/checks/csp_suite.mojo
    # `check_reduced_lambda`: Ledoit-Wolf, OAS and a float in a rank-2 subspace). The oracle keeps the reduced
    # cases on the basis-free paths: reg None and a float reg (`_ShrunkCovariance(shrinkage=float)`: picks
    # np.arange(r), cov.py:1706-1707). Tolerances unchanged.
    for reg in (None, 0.3):
        name = "None" if reg is None else "float"
        case(fix, f"two_avg_ref_rank_none_{name}", f32(x64), y2, CSP(n_components=4, reg=reg), "csp",
             base_words(REG=0 if reg is None else 1), regv=0.0 if reg is None else reg, fit_x=x64,
             why="rank None on an average reference: both find rank 5; every estimate in its 5-dim subspace")
    case(fix, "two_rank_given_below_data", x2, y2, CSP(n_components=3, reg=0.3, rank={"mag": 4}), "csp",
         base_words(NCOMP=3, REG=1, RANK=4), regv=0.3,
         why="a rank below the data's: every estimate truncated to its own top-4 eigenspace before the shrinkage")
    # fit-stage refusals, MNE's own words (the native check reaches them through the fit)
    # MNE CSP._validate_params (csp.py:230-236): the text ends with y's repr, so the case keeps the head
    refuse_case(fix, "one_class", x2[y2 == 0], y2[y2 == 0] * 0, "csp", base_words(),
                lambda: CSP().fit(x2[y2 == 0], y2[y2 == 0]), cut=" from ")
    x3, y3 = epochs("three", 10, 5, 96, [4.0, 0.25, 2.5])
    case(fix, "three_mutual_info", x3, y3, CSP(n_components=5), "csp", base_words(NCOMP=5),
         why="Pham's joint diagonalization (15 sweeps, eps 1e-6) in float32 against float64: the diagonalizer "
             "converges to the same filters to float32's rounding of the sweeps")
    case(fix, "three_ledoit_wolf_epoch", x3, y3, CSP(n_components=5, reg="ledoit_wolf", cov_est="epoch"), "csp",
         base_words(NCOMP=5, REG=2, COV_EST=1))
    refuse_case(fix, "alternate_three_classes", x3, y3, "csp", base_words(NCOMP=5, ORDER=1),
                lambda: CSP(n_components=5, component_order="alternate").fit(x3, y3))
    return fix


def gen_spoc():
    fix = Fixture(FAMILY, "mojolearn.signal.SPoC", f"{MNE} mne.decoding.SPoC(n_components, reg, log, "
                  "transform_into, rank).fit(X, y); filters_, patterns_, mean_, std_, transform(X)",
                  "mojolearn.signal.SPoC(...).fit(X, y)", REGEN)
    r = rng("spoc")
    c, t, n = 6, 128, 30
    mixing = mixing_of(r, c)
    y = r.uniform(0.5, 3.0, n)
    xs = []
    for e in range(n):
        s = r.normal(size=(c, t))
        s[0] *= np.sqrt(y[e])
        xs.append(mixing @ s)
    x = f32(np.array(xs))
    y32 = f32(y)
    case(fix, "default", x, y32, SPoC(n_components=4), "spoc", base_words(COV_EST=1))
    case(fix, "ledoit_wolf_log_false", x, y32, SPoC(n_components=3, reg="ledoit_wolf", log=False), "spoc",
         base_words(NCOMP=3, REG=2, LOG=0, COV_EST=1))
    case(fix, "csp_space", x, y32, SPoC(n_components=2, transform_into="csp_space"), "spoc",
         base_words(NCOMP=2, INTO=1, COV_EST=1))
    # AUDIT (audit-new-csp): SPoC's per-epoch rank (MNE estimates each epoch's in its _regularized_covariance) on an
    # average reference (float64 for MNE, its float32 rounding for Mojolearn), with a shrinkage that reads it
    x64 = np.asarray(x, dtype=np.float64)
    x64 = x64 - x64.mean(axis=1, keepdims=True)
    # every epoch's estimate in its own rank-5 subspace (each epoch's rank estimated, cov.py:1331; projected,
    # estimated there and projected back, cov.py:1341-1352 / :1482), so SPoC's C is singular up to rounding. MNE
    # 1.13.2 does NOT refuse (csp-fix, 2026-12-06: audit-new-csp reasoned "scipy's eigh(Cz, C) refuses" and wrote a
    # refusal case; MNE returned filters): SPoC's restr_type is None (mne/decoding/csp.py:777), so no restriction
    # (_ged.py:17-18) and scipy.linalg.eigh(Cz, C) on the channels (_ged.py:43-45), whose Cholesky of C met a
    # rounding-level pivot > 0. OAS does not make C regular: it shrinks inside the rank-5 subspace.
    # native-fix2 (2026-12-08): that rank-None case (was `case_nulldir`, deleted) is not a fixture: whether scipy's Cholesky of that C
    # succeeds is the SIGN of its sixth pivot, a rounding-level number (MNE's float64 found it positive, Mojolearn's
    # float32 C found it negative and refused with LAPACK's words: oracle_signal_csp "raised where an answer was
    # expected"). Neither side can promise either outcome, so the case is not recorded; the average reference is
    # fitted with rank="full" instead, where OAS shrinks in all six dimensions, C is regular and every filter is a
    # function of the data (the plain `case`, no null direction to drop).
    # lane smoke-rest (native oracle_signal_csp, case avg_ref_oas_full out 4: every sixth feature -21.3 against
    # -63.9, the five others inside rtol): on an average reference the ones direction carries no power, so the sixth
    # component's band power is rounding (about e^-21 in float32, e^-64 in float64; a generalized eigenvector of the
    # shrunk C and Cz, its filter maps the data to exactly zero) and its LOG compares the two roundings, not the
    # arithmetic. smoke-rest audit: log=False is NOT the answer: MNE's CSP.transform (SPoC's) with log False
    # z-scores the powers, (power - mean_) / std_ (mne/decoding/csp.py transform, `X -= self.mean_; X /= self.std_`;
    # Mojolearn's csp_feature, signal/csp.mojo:433), so the null column becomes rounding over rounding, O(1) noise on
    # both sides. The configuration's documented output (transform_into='average_power', log None -> log power) is
    # kept; n_components is 5: filters_ and patterns_ stay whole (all six rows, the case's point: the regular OAS C),
    # transform, mean_ and std_ cover the five ordered components that carry power (the null one sorts sixth on both
    # sides: the run's every-sixth-cell failure). Tolerances unchanged.
    # audit native-fix3 (2026-12-09; native checks 5767d8c673: cells 1, 6, 11, ... of a 5-wide row): the null one
    # sorts SECOND on both sides, not sixth. SPoC sorts by |eigenvalue| (mne/decoding/_mod_ged.py `_spoc_mod`), and
    # with a shrinkage both Cz and C carry the per-epoch shrinkage terms in the null direction (lambda_e mu_e, with mu_e
    # growing with the epoch's power and so with its target), so that eigenvalue is a sizeable ratio, not 0. No index
    # is chosen here any more: `case` finds the powerless component by its band power (`null_components`, NULLMASK)
    # and leaves it out of mean_, std_ and transform on both sides; n_components is back to six, so all five
    # components that carry power are compared. RUN OWED: this generator (MNE 1.13.2), its fixture regenerated
    case(fix, "avg_ref_oas_full", f32(x64), y32, SPoC(n_components=c, reg="oas", rank="full"), "spoc",
         base_words(NCOMP=c, REG=3, COV_EST=1, RANK=-2), fit_x=x64,
         why="SPoC on an average reference with rank='full': OAS shrinks C in all six dimensions (regular); filters_ "
             "and patterns_ whole; mean_, std_ and transform over the five components that carry power (the "
             "reference's null direction, found by its band power below float32's eps times the largest: NULLMASK, "
             "is rounding on both sides); float32 against float64 rounding")
    # MNE refuses one distinct target value: SPoC.fit -> CSP._validate_params (csp.py:862 -> :230-236), classes_ =
    # np.unique(y); the text ends with y's repr, so the case keeps the head
    const = np.ones(n, dtype=np.float32)
    refuse_case(fix, "constant_target", x, const, "spoc", base_words(COV_EST=1), lambda: SPoC().fit(x, const),
                cut=" from ")
    return fix


def gen_xdawn():
    """AUDIT (audit-new-csp): pyriemann.spatialfilters.Xdawn (the public array xDAWN). Rows in the canonical sign
    of `canonical`, the evoked rows flipped with their filter rows."""
    from pyriemann.spatialfilters import Xdawn
    import pyriemann
    fix = Fixture(FAMILY, "mojolearn.signal.Xdawn", f"pyriemann {pyriemann.__version__} "
                  "pyriemann.spatialfilters.Xdawn(nfilter).fit(X, y); filters_, patterns_, evokeds_, transform(X)",
                  "mojolearn.signal.Xdawn(...).fit(X, y)", REGEN)
    r = rng("xdawn")
    c, t, n = 5, 64, 24
    template = np.sin(np.linspace(0, 3 * np.pi, t))
    mixing = mixing_of(r, c)
    for name, k, nfilter in (("two_classes", 2, 2), ("three_classes", 3, 4)):
        xs, ys = [], []
        for e in range(n):
            cls = e % k
            s = r.normal(size=(c, t))
            s[cls] += 3.0 * template * (cls + 1)
            xs.append(mixing @ s)
            ys.append(cls)
        x = f32(np.array(xs))
        y = np.array(ys)
        est = Xdawn(nfilter=nfilter).fit(np.asarray(x, dtype=np.float64), y)
        f = np.array(est.filters_, dtype=np.float64)
        p = np.array(est.patterns_, dtype=np.float64)
        ev = np.array(est.evokeds_, dtype=np.float64)
        for j in range(f.shape[0]):
            m = int(np.argmax(np.abs(f[j])))
            if f[j, m] < 0:
                f[j], p[j], ev[j] = -f[j], -p[j], -ev[j]
        feats = np.einsum("kc,nct->nkt", f, np.asarray(x, dtype=np.float64))
        cs = fix.case(name).op("XDAWN")
        cs.word("N", n).word("C", c).word("T", t).word("K", k).word("NFILTER", nfilter)
        cs.input(x, 1).input(np.asarray(y, dtype=np.float32), 1)
        cs.output(f, 1, 2e-3, 2e-4).output(p, 1, 2e-3, 2e-4).output(ev, 1, 2e-3, 2e-4)
        cs.output(feats.ravel(), 1, 2e-3, 2e-4)
        cs.why("pyriemann in float64 (scipy eigh(C, Cx)), Mojolearn in float32 (Cholesky + Jacobi): float32 rounding")
    return fix


BUILDERS = [gen_csp, gen_spoc, gen_xdawn]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each estimator's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        future_texts = pool.submit(construct_texts)
        fixtures = list(pool.map(build, BUILDERS))
        texts = future_texts.result()
    differ = write_family(FAMILY, fixtures, write)
    # MNE's construction / method refusal texts (AUDIT, audit-new-csp), compared by tools/tests/test_signal_csp_texts.py
    body = json.dumps(texts, indent=1, sort_keys=True) + "\n"
    old = TEXTS.read_text() if TEXTS.exists() else None
    if old != body:
        differ += 1
        print(f"{'WROTE' if write else 'DIFFERS'} {TEXTS}")
        if write:
            TEXTS.write_text(body)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
