# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COX PATH FUNCTION'S ENTRY (lane NEW-BIOMED, 2026-12-06): `survival.cox_elastic_net_path` through the C
library's generic function call (core/schema/functions/biomed_survival_path.json). `survival_path_host_v1` is the
CPU column's entry (survival/cox_path.mojo `cox_path_host`); survival/cox_path_entry_device.mojo's
`survival_path_device_v1` the GPU column's, the same table and request.

THE OPERATION: 0 cox_elastic_net_path (the only one). THE REQUEST (addresses borrowed until return; float64 words):
  addresses: 0 X (n x p), 1 durations (n), 2 event (n; 0 none: every event observed), 3 weights (n; 0 none),
             4 strata labels (n; 0 none), 5 entry (n; 0 none), 6 alphas (g; 0 none: the grid),
             7 penalty_factor (p; 0 none: all 1), then the outputs, each `n_alphas` rows: 8 alphas_ (r),
             9 coef_path (r x p), 10 deviance_ratio (r), 11 log_likelihood (r), 12 n_iter (r), 13 n_nonzero (r),
             14 converged (r)
  ints:      0 n, 1 p, 2 g, 3 n_alphas (the outputs' capacity), 4 ties (0 efron, 1 breslow), 5 max_iter,
             6 normalize (0 / 1), 7 .. 12 the dtype words of addresses 0 .. 5 (the device bit says the array lies in device
             memory, which the GPU column reads there; 0 for a host array)
  floats:    0 alpha_min_ratio (<= 0: 'auto'), 1 l1_ratio, 2 tol
THE RESULT: the path's length r (at most n_alphas, or len(alphas): the early stop may shorten it). The admission
refusals are CoxPHFitter's (survival/run.mojo's door words) and scikit-survival's (coxnet.py `_check_params`).
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from survival.common import F64P, I32P, any_not_positive, any_not_binary, any_at_or_after
from survival.cox import COX_EFRON, COX_BRESLOW
from survival.cox_tv import encode_codes, par_copy64
from survival.cox_path import CoxPath, CoxPathSpec, cox_path_host, cox_path_factor, cox_path_refuse_rows

comptime SURVIVAL_PATH_ABI = "mojolearn.survival.coxpath.v1"
comptime SURVIVAL_PATH_OPERATIONS = "0 cox_elastic_net_path l1_ratio"
comptime SURVIVAL_PATH_OPERATION_COUNT = 1
comptime SURVIVAL_PATH_ADDRESSES = 15
comptime SURVIVAL_PATH_INTS = 13
#: the int of X's dtype word (core/device_write.mojo `on_device`); those of the other rows follow
comptime SURVIVAL_PATH_X_DTYPE = 7
comptime SURVIVAL_PATH_FLOATS = 3

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


struct CoxPathCall(Movable):
    """One call's admitted words: the event and weight columns (ones when not given), the strata codes, the
    penalty factors, the given alphas and the settings."""
    var n: Int
    var p: Int
    var e: List[Float64]
    var w: List[Float64]
    var codes: List[Int32]
    var k: Int
    var has_strata: Bool
    var factor: List[Float64]
    var alphas: List[Float64]
    var spec: CoxPathSpec
    var plain: Bool                 # no weights, strata or entry: scikit-survival's null deviance applies

    def __init__(out self):
        self.plain = True
        self.n = 0
        self.p = 0
        self.e = List[Float64]()
        self.w = List[Float64]()
        self.codes = List[Int32]()
        self.k = 1
        self.has_strata = False
        self.factor = List[Float64]()
        self.alphas = List[Float64]()
        self.spec = CoxPathSpec()


def cox_path_admit(a: _IntP, q: _IntP, f: F64P) raises -> CoxPathCall:
    """The request's refusals (CoxPHFitter's words) and its admitted words, shared by both columns' entries."""
    var c = CoxPathCall()
    _shape(q, c)
    var n = c.n
    c.e = List[Float64](length=n, fill=1.0)
    if a[unsafe_offset=2] != 0:
        par_copy64(F64P(unsafe_from_address=Int(c.e.unsafe_ptr())), F64P(unsafe_from_address=a[unsafe_offset=2]), n)
        cox_path_refuse_rows(any_not_binary(F64P(unsafe_from_address=Int(c.e.unsafe_ptr())), n), False, False)
    c.w = List[Float64](length=n, fill=1.0)
    if a[unsafe_offset=3] != 0:
        par_copy64(F64P(unsafe_from_address=Int(c.w.unsafe_ptr())), F64P(unsafe_from_address=a[unsafe_offset=3]), n)
        cox_path_refuse_rows(False, any_not_positive(F64P(unsafe_from_address=Int(c.w.unsafe_ptr())), n), False)
    if a[unsafe_offset=5] != 0:
        cox_path_refuse_rows(False, False, any_at_or_after(F64P(unsafe_from_address=a[unsafe_offset=5]),
                                                           F64P(unsafe_from_address=a[unsafe_offset=1]), n))
    if a[unsafe_offset=4] != 0:
        var coded = encode_codes(F64P(unsafe_from_address=a[unsafe_offset=4]), n)
        c.codes = coded[0].copy()
        c.k = len(coded[1])
        c.has_strata = c.k > 1
    if not c.has_strata:
        c.codes = List[Int32](length=max(n, 1), fill=Int32(0))
        c.k = 1
    c.plain = a[unsafe_offset=3] == 0 and a[unsafe_offset=4] == 0 and a[unsafe_offset=5] == 0
    _settings(a, q, f, c)
    return c^


def cox_path_admit_lent(a: _IntP, q: _IntP, f: F64P) raises -> CoxPathCall:
    """`cox_path_admit` of a call whose rows are refused where they lie (survival/cox_path_device.mojo `cox_path_lent`): its
    shape, its penalty strengths and factors and its settings."""
    var c = CoxPathCall()
    _shape(q, c)
    _settings(a, q, f, c)
    return c^


def _shape(q: _IntP, mut c: CoxPathCall) raises:
    c.n = q[unsafe_offset=0]
    c.p = q[unsafe_offset=1]
    if c.n < 2 or c.p < 1:
        raise Error("ValueError: cox_elastic_net_path: X needs at least two rows and one covariate")


def _settings(a: _IntP, q: _IntP, f: F64P, mut c: CoxPathCall) raises:
    """The refusals of everything but the rows. The penalty strengths and the factors are host words in every call: the path's
    own loop decides by them, one strength after another."""
    var p = c.p
    var raw = List[Float64](length=p, fill=1.0)
    if a[unsafe_offset=7] != 0:
        var src = F64P(unsafe_from_address=a[unsafe_offset=7])
        for j in range(p):  # small-loop(p: the penalty factors)
            if not (src[unsafe_offset=j] >= 0.0 and src[unsafe_offset=j] < 1.0e308):
                raise Error("ValueError: penalty_factor must be finite and non-negative")
            raw[j] = src[unsafe_offset=j]
    # coxnet.py `_check_penalty_factor`: rescaled to sum to p (the alphas reflect it)
    c.factor = cox_path_factor(raw, p)
    var g = q[unsafe_offset=2]
    if a[unsafe_offset=6] != 0 and g > 0:
        if g > q[unsafe_offset=3]:
            raise Error("ValueError: cox_elastic_net_path: alphas has " + String(g) + " values and n_alphas is "
                + String(q[unsafe_offset=3]) + "; the C form sizes the path by n_alphas, so give n_alphas >= len(alphas)")
        var src = F64P(unsafe_from_address=a[unsafe_offset=6])
        c.alphas = List[Float64](length=g, fill=0.0)
        for i in range(g):  # small-loop(the given alphas)
            # coxnet.h asserts alpha > 0 (`eigen_assert(!is_zero(alpha) && alpha > 0)`): refused in words here
            if not (src[unsafe_offset=i] > 0.0 and src[unsafe_offset=i] < 1.0e308):
                raise Error("ValueError: alphas must be positive and finite")
            c.alphas[i] = src[unsafe_offset=i]
    c.spec.n_alphas = q[unsafe_offset=3]
    if q[unsafe_offset=4] != 0 and q[unsafe_offset=4] != 1:
        raise Error("ValueError: ties must be 'efron' or 'breslow'")
    c.spec.ties = COX_BRESLOW if q[unsafe_offset=4] == 1 else COX_EFRON
    c.spec.max_iter = q[unsafe_offset=5]
    c.spec.normalize = q[unsafe_offset=6] != 0
    c.spec.alpha_min_ratio = f[unsafe_offset=0]
    c.spec.l1_ratio = f[unsafe_offset=1]
    c.spec.tol = f[unsafe_offset=2]
    if c.spec.l1_ratio == 0.0 and len(c.alphas) == 0:
        raise Error("ValueError: l1_ratio must be in interval ]0;1] for the alpha grid (its largest alpha divides by"
            + " it); give alphas for a ridge path")


def cox_path_publish(path: CoxPath, a: _IntP, capacity: Int) raises -> Int:
    """The path into the caller's buffers (each `capacity` rows); its length."""
    var r = path.r
    if r > capacity:
        raise Error("RuntimeError: cox_elastic_net_path: " + String(r) + " alphas, the outputs hold "
            + String(capacity))
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=8]), F64P(unsafe_from_address=Int(path.alphas.unsafe_ptr())), r)
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=9]), F64P(unsafe_from_address=Int(path.coef.unsafe_ptr())), r * path.p)
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=10]), F64P(unsafe_from_address=Int(path.dev_ratio.unsafe_ptr())), r)
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=11]), F64P(unsafe_from_address=Int(path.loglik.unsafe_ptr())), r)
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=12]), F64P(unsafe_from_address=Int(path.n_iter.unsafe_ptr())), r)
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=13]), F64P(unsafe_from_address=Int(path.n_nonzero.unsafe_ptr())), r)
    par_copy64(F64P(unsafe_from_address=a[unsafe_offset=14]), F64P(unsafe_from_address=Int(path.converged.unsafe_ptr())), r)
    return r


def survival_path_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != SURVIVAL_PATH_ADDRESSES or np != SURVIVAL_PATH_INTS or nf != SURVIVAL_PATH_FLOATS or not aa
                or not pp or not ff or not result):
            raise Error("RuntimeError: cox path entry: the request layout differs")
        if operation != 0:
            raise Error("RuntimeError: unknown cox path operation " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = F64P(unsafe_from_address=ff)
        var c = cox_path_admit(a, q, f)
        var entry = List[Float64](length=1, fill=0.0)
        var ep = F64P(unsafe_from_address=a[unsafe_offset=5]) if a[unsafe_offset=5] != 0 else F64P(unsafe_from_address=Int(entry.unsafe_ptr()))
        var path = cox_path_host(F64P(unsafe_from_address=a[unsafe_offset=0]), F64P(unsafe_from_address=a[unsafe_offset=1]),
                                 F64P(unsafe_from_address=Int(c.e.unsafe_ptr())),
                                 F64P(unsafe_from_address=Int(c.w.unsafe_ptr())),
                                 I32P(unsafe_from_address=Int(c.codes.unsafe_ptr())), c.has_strata, c.k, ep,
                                 a[unsafe_offset=5] != 0, c.n, c.p, c.factor, c.alphas, c.spec, c.plain)
        _IntP(unsafe_from_address=result)[] = cox_path_publish(path, a, q[unsafe_offset=3])
        _ = len(entry)
        _ = c^
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
