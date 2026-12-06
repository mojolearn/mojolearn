# SPDX-License-Identifier: Apache-2.0
"""THE MCRISK FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the work bindings/mcrisk_native_door.mojo does between its UNPACK and the table
"mojolearn.mcrisk.native.v1" for its twenty functions (the copulas are classes: not this file), as typed Mojo the
generic C function call reaches through core/function_rows_f5.mojo. Python-free. Every decision is the door's own
core body, CALLED (mcrisk/mcrisk_run.mojo: the broadcast, the flag words, every range refusal, the SDE scheme and
shape, the price kinds; mcrisk/risk.mojo `mc_tail_count`; mcrisk/api.mojo `McDriver`); the door's own lines kept
here with their words are the `random_state` split (bindings/mcrisk_native_door.mojo:97-121) and the call
sequences; THE PYTHON PASS switches the door to this file's `mcrisk_fn_run` and deletes its copy.

OPERATIONS: 1 black_scholes, 2 black_scholes_merton, 3 delta, 4 gamma, 5 vega, 6 theta, 7 rho,
8 implied_volatility, 9 simulate_gbm, 10 simulate_ou, 11 simulate_heston, 12 mc_european, 13 mc_asian,
14 mc_barrier, 15 mc_american, 16 var_es, 17 value_at_risk, 18 expected_shortfall, 19 monte_carlo_var,
20 stress_test (MCRISK_FN_OPERATIONS).

THE C FORM (core/schema/functions/mcrisk.json): the closed form's per-option inputs are vectors (a scalar: one
element, broadcast as the door's McBroadcast does); `flag` is TEXT: one word ('c', 'p', 'call', 'put'), or several
joined by chr(31) (the C form of Python's sequence of flags, the D5 convention of the spec), whose count must match
the items (a sequence of flags over scalar inputs only is refused in words: the C call's output is sized by its
array inputs); outputs are vectors where Python answers a float for an all-scalar call (one element). pnl is
(scenarios,) or (scenarios, portfolios); the price functions and monte_carlo_var answer RESULT handles (Python's
SimpleNamespace fields).

THE REQUEST (descriptor; all words borrowed for the call): see the slot constants below.

CARE: once per call: the door's checks, one broadcast over at most seven shapes, the finite scans the door makes
(parallel), one table call. Nothing per option or per path here. State: none."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_f5_shared import f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from mcrisk.api import McDriver
from mcrisk.bs import BS_PRICE, BS_DELTA, BS_GAMMA, BS_VEGA, BS_THETA, BS_RHO
from mcrisk.risk import mc_tail_count
from mcrisk.mcrisk_run import (
    McBroadcast, mcrisk_flag_word, mcrisk_check_flag_count, mcrisk_check_finite_pos, mcrisk_check_all_finite,
    mcrisk_check_paths, mcrisk_check_paths_min, mcrisk_check_steps, mcrisk_check_mode, mcrisk_iv_check_tol,
    mcrisk_iv_check_maxiter, mcrisk_sde_where, mcrisk_sde_method, mcrisk_sde_check, mcrisk_check_option,
    mcrisk_price_where, mcrisk_price_kind, mcrisk_barrier_kind, mcrisk_american_check_steps, mcrisk_var_where,
    mcrisk_var_columns, mcrisk_mcvar_check_weights, mcrisk_mcvar_check_mean, mcrisk_mcvar_check_cov,
    mcrisk_mcvar_check_scenarios, mcrisk_mcvar_dist, mcrisk_check_positive_definite, mcrisk_stress_check_positions,
    mcrisk_stress_check_scenarios,
)

comptime MCRISK_FN_ABI = "mojolearn.mcrisk.functions.v1"
comptime MCRISK_FN_OPERATION_COUNT = 21
comptime MCRISK_FN_ADDRESSES = 15
comptime MCRISK_FN_INTS = 17
comptime MCRISK_FN_FLOATS = 11
comptime MCRISK_FN_OPERATIONS = "1 black_scholes -;2 black_scholes_merton -;3 delta -;4 gamma -;5 vega -;6 theta -;7 rho -;8 implied_volatility -;9 simulate_gbm -;10 simulate_ou -;11 simulate_heston -;12 mc_european -;13 mc_asian -;14 mc_barrier -;15 mc_american -;16 var_es -;17 value_at_risk -;18 expected_shortfall -;19 monte_carlo_var -;20 stress_test -"

# addresses: 0 S (or pnl, weights, positions), 1 K (mean, scenarios), 2 t (cov), 3 r, 4 sigma, 5 q, 6 price
comptime _A_PRICE = 6
comptime _A_FLAG = 7
comptime _A_TEXT = 8
comptime _A_TABLE = 10
comptime _A_OUT = 11
# ints: 0..6 the inputs' rows, 7 pnl's columns, 8 cov's columns, 9 scenarios' columns
comptime _I_COLS_PNL = 7
comptime _I_COLS_COV = 8
comptime _I_COLS_SCEN = 9
comptime _I_FLAG = 10
comptime _I_TEXT = 11
comptime _I_STEPS = 12      # n_steps / maxiter
comptime _I_PATHS = 13      # n_paths / n_scenarios
comptime _I_SEED = 14
comptime _I_FLAG2 = 15      # antithetic / return_pnl
comptime _I_CAP = 16        # the first output's capacity (the closed form's items)
# floats: the option or model scalars 0..7, 8 T / tol / confidence, 9 df, 10 df given
comptime _F_T = 8
comptime _F_DF = 9
comptime _F_DF_GIVEN = 10

#: chr(31): the separator of several flags in one TEXT value (module note)
comptime _UNIT_SEPARATOR = 31


def _seed(q: F5IntPtr, where: String) raises -> Int:
    """The door's `_seed` over the packed int (None packs 0): a non-negative int, as one 64-bit word (the C value is
    an int64, so the door's 2**64 bound cannot be reached)."""
    var seed = q[_I_SEED]
    if seed < 0:
        raise Error("ValueError: " + where + ": random_state must be a non-negative int")
    return seed


def _flags(a: F5IntPtr, q: F5IntPtr, where: String, mut words: List[Float32]) raises -> List[Int]:
    """The door's `_flags` over the lent TEXT: one word, or several joined by chr(31); answers the flags' shape
    ([] for one)."""
    var text = f5_lent_text(a[_A_FLAG], q[_I_FLAG])
    var bytes = text.as_bytes()
    var pieces = List[String]()
    var start = 0
    for k in range(len(bytes)):  # small-loop(the caller's flag text, a few bytes)
        if Int(bytes[k]) == _UNIT_SEPARATOR:
            pieces.append(String(text[byte=start:k]))
            start = k + 1
    if len(pieces) == 0:
        words.append(mcrisk_flag_word(text, where))
        return List[Int]()
    pieces.append(String(text[byte=start:len(bytes)]))
    mcrisk_check_flag_count(len(pieces), where)
    for i in range(len(pieces)):  # small-loop(the caller's flags)
        words.append(mcrisk_flag_word(pieces[i], where))
    return List[Int](length=1, fill=len(pieces))


def _vec(q: F5IntPtr, k: Int) -> List[Int]:
    return List[Int](length=1, fill=q[k])


def _closed_form(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """1 .. 7: the door's `_mc_bs` (its `where` is 'black_scholes' for every one), the inputs merged in its order:
    flag, S, K, t, r, sigma, q (black_scholes: q is the door's 0.0; the Greeks' absent q likewise)."""
    var where = String("black_scholes")
    var what = BS_PRICE
    if operation == 3:
        what = BS_DELTA
    elif operation == 4:
        what = BS_GAMMA
    elif operation == 5:
        what = BS_VEGA
    elif operation == 6:
        what = BS_THETA
    elif operation == 7:
        what = BS_RHO
    var cp = List[Float32]()
    var shape = McBroadcast()
    var scp = shape.add(_flags(a, q, where, cp), "flag", where)
    var ss = shape.add(_vec(q, 0), "S", where)
    var sk = shape.add(_vec(q, 1), "K", where)
    var st = shape.add(_vec(q, 2), "t", where)
    var sr = shape.add(_vec(q, 3), "r", where)
    var ssig = shape.add(_vec(q, 4), "sigma", where)
    var zero = List[Float32](length=1, fill=Float32(0))
    var q_at = a[5] if a[5] != 0 else Int(zero.unsafe_ptr())
    var sq = 0
    if a[5] != 0:
        sq = shape.add(_vec(q, 5), "q", where)
    else:
        sq = shape.add(List[Int](), "q", where)
    var n = shape.n
    _items(q, n, len(cp), where)
    var aa: Array[Int, 8] = [a[0], a[1], a[2], a[3], a[4], q_at, Int(cp.unsafe_ptr()), a[_A_OUT]]
    var pp: Array[Int, 9] = [n, what, ss, sk, st, sr, ssig, sq, scp]
    _ = driver.bs(aa, pp)
    _ = len(cp)
    _ = len(zero)


def _items(q: F5IntPtr, n: Int, flags: Int, where: String) raises:
    """The output was sized by the array inputs' largest length (the C form): a sequence of flags over scalar inputs
    only has more items than that, and is refused in words."""
    if q[_I_CAP] < n:
        raise Error("ValueError: " + where + ": a sequence of " + String(flags) + " flags over scalar inputs is given "
                    + "to the C library with an input of " + String(flags) + " items (an array S, K, ...)")


def _implied_volatility(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """8: the door's `_mc_iv`, in its order (tol, maxiter, then price, S, K, t, r, flag, q)."""
    var where = String("implied_volatility")
    var tol = f[_F_T]
    mcrisk_iv_check_tol(tol, where)
    var maxiter = q[_I_STEPS]
    mcrisk_iv_check_maxiter(maxiter, where)
    var cp = List[Float32]()
    var shape = McBroadcast()
    var sp = shape.add(_vec(q, _A_PRICE), "price", where)
    var ss = shape.add(_vec(q, 0), "S", where)
    var sk = shape.add(_vec(q, 1), "K", where)
    var st = shape.add(_vec(q, 2), "t", where)
    var sr = shape.add(_vec(q, 3), "r", where)
    var scp = shape.add(_flags(a, q, where, cp), "flag", where)
    var zero = List[Float32](length=1, fill=Float32(0))
    var q_at = a[5] if a[5] != 0 else Int(zero.unsafe_ptr())
    var sq = shape.add(_vec(q, 5) if a[5] != 0 else List[Int](), "q", where)
    var n = shape.n
    _items(q, n, len(cp), where)
    var status = List[Int32](length=max(n, 1), fill=Int32(0))
    var aa: Array[Int, 9] = [a[_A_PRICE], a[0], a[1], a[2], a[3], q_at, Int(cp.unsafe_ptr()), a[_A_OUT],
                             Int(status.unsafe_ptr())]
    var pp: Array[Int, 9] = [n, maxiter, sp, ss, sk, st, sr, sq, scp]
    _ = driver.iv(aa, pp, tol)
    _ = len(cp)
    _ = len(zero)
    _ = len(status)


def _sde(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """9 .. 11: the door's `_mc_sde` (model 0 GBM, 1 OU, 2 Heston), in its order: method, the model's floats and
    their checks, n_steps, n_paths, random_state."""
    var model = operation - 9
    var where = mcrisk_sde_where(model)
    var method = mcrisk_sde_method(model, f5_lent_text(a[_A_TEXT], q[_I_TEXT]), where)
    var x0 = f[0]
    var v0 = f[1]
    var mu = f[2]
    var sigma = f[3]
    var kappa = f[4]
    var theta = f[5]
    var xi = f[6]
    var rho = f[7]
    var t = f[_F_T]
    mcrisk_sde_check(model, method, x0, v0, mu, sigma, kappa, theta, xi, rho, t, where)
    var n_steps = mcrisk_check_steps(q[_I_STEPS], where)
    var n_paths = mcrisk_check_paths(q[_I_PATHS], where, False)
    var seed = _seed(q, where)
    var aa: Array[Int, 1] = [a[_A_OUT]]
    var pp: Array[Int, 6] = [model, method, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF]
    var ff: Array[Float64, 9] = [x0, v0, mu, sigma, kappa, theta, xi, rho, t / Float64(n_steps)]
    _ = driver.sde(aa, pp, ff)


def _option(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[Float64]:
    """The door's `_option_scalars`: cp, S, K, T, r, sigma, q (one flag word: a sequence is refused)."""
    var text = f5_lent_text(a[_A_FLAG], q[_I_FLAG])
    for k in range(text.byte_length()):  # small-loop(the caller's flag text, a few bytes)
        if Int(text.as_bytes()[k]) == _UNIT_SEPARATOR:
            raise Error("TypeError: " + where + ": flag must be 'c' or 'p'")
    var cp = Float64(mcrisk_flag_word(text, where))
    mcrisk_check_option(f[0], f[1], f[2], f[3], f[4], f[5], where)
    var words: List[Float64] = [cp, f[0], f[1], f[2], f[3], f[4], f[5]]
    return words^


def _price_out(a: F5IntPtr, words: List[Float32], n_paths: Int):
    """PACK: price, stderr (float32 words) and n_paths, the namespace's fields."""
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT])[] = words[0]
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 1])[] = words[1]
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 2])[] = Int64(n_paths)


def _price(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """12 .. 14: the door's `_mc_price` (kind 0 European, 1 Asian, 3 barrier), in its order."""
    var kind = 0 if operation == 12 else (1 if operation == 13 else 3)
    var where = mcrisk_price_where(kind)
    var o = _option(a, q, f, where)
    var average = String("")
    if kind == 1:
        average = f5_lent_text(a[_A_TEXT], q[_I_TEXT])
    kind = mcrisk_price_kind(kind, average, where)
    var barrier = 0.0
    var rebate = 0.0
    var barrier_kind = 0
    if kind == 3:
        barrier = f[6]
        mcrisk_check_finite_pos(barrier, "barrier", where, False)
        barrier_kind = mcrisk_barrier_kind(f5_lent_text(a[_A_TEXT], q[_I_TEXT]), where)
        rebate = f[7]
        mcrisk_check_finite_pos(rebate, "rebate", where, True)
    var n_steps = 1 if kind == 0 else mcrisk_check_steps(q[_I_STEPS], where)
    var antithetic = q[_I_FLAG2] != 0
    var n_paths = mcrisk_check_paths(q[_I_PATHS], where, antithetic)
    mcrisk_check_paths_min(n_paths, antithetic, where)
    var seed = _seed(q, where)
    var words = List[Float32](length=4, fill=Float32(0))
    var aa: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var pp: Array[Int, 7] = [kind, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
                             1 if antithetic else 0, barrier_kind]
    var ff: Array[Float64, 9] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6], barrier, rebate]
    _ = driver.price(aa, pp, ff)
    _price_out(a, words, n_paths)


def _american(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """15: the door's `_mc_american`, in its order."""
    var where = String("mc_american")
    var o = _option(a, q, f, where)
    var n_steps = mcrisk_check_steps(q[_I_STEPS], where)
    mcrisk_american_check_steps(n_steps, where)
    var antithetic = q[_I_FLAG2] != 0
    var n_paths = mcrisk_check_paths(q[_I_PATHS], where, antithetic)
    mcrisk_check_paths_min(n_paths, antithetic, where)
    var seed = _seed(q, where)
    var words = List[Float32](length=4, fill=Float32(0))
    var aa: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var pp: Array[Int, 5] = [n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, 1 if antithetic else 0]
    var ff: Array[Float64, 7] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6]]
    _ = driver.american(aa, pp, ff)
    _price_out(a, words, n_paths)


def _var(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """16 .. 18: the door's `_mc_var` (which 0 both, 1 VaR, 2 ES): pnl "[n] or [n,m]" (a vector, m = 1)."""
    var which = operation - 16
    var where = mcrisk_var_where(which)
    var n = q[0]
    var shape = List[Int](length=1, fill=n)
    shape.append(q[_I_COLS_PNL])
    var m = mcrisk_var_columns(shape, where)
    mcrisk_check_all_finite(a[0], n * m, "pnl", where)
    var k = mc_tail_count(n, f[_F_T], where)
    var var_at = a[_A_OUT]
    var es_at = a[_A_OUT + 1]
    var spare = List[Float32](length=max(m, 1), fill=Float32(0))
    if which == 1:
        es_at = Int(spare.unsafe_ptr())  # value_at_risk alone: the shortfall the table writes is not an output
    elif which == 2:
        es_at = a[_A_OUT]
        var_at = Int(spare.unsafe_ptr())
    var aa: Array[Int, 3] = [a[0], var_at, es_at]
    var pp: Array[Int, 3] = [n, m, k]
    _ = driver.value_at_risk(aa, pp)
    _ = len(spare)
    if which == 0:
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 2])[] = Int64(k)


def _mcvar(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver) raises:
    """19: the door's `_mc_mcvar`, in its order."""
    var where = String("monte_carlo_var")
    var m = mcrisk_mcvar_check_weights(_vec(q, 0), where)
    mcrisk_mcvar_check_mean(_vec(q, 1), m, where)
    var cov: List[Int] = [q[2], q[_I_COLS_COV]]
    mcrisk_mcvar_check_cov(cov, m, where)
    mcrisk_check_all_finite(a[0], m, "weights", where)
    mcrisk_check_all_finite(a[1], m, "mean", where)
    mcrisk_check_all_finite(a[2], m * m, "cov", where)
    var n = q[_I_PATHS]
    mcrisk_mcvar_check_scenarios(n, where)
    var k = mc_tail_count(n, f[_F_T], where)
    var dist = mcrisk_mcvar_dist(f5_lent_text(a[_A_TEXT], q[_I_TEXT]), where)
    var df = 0.0
    if dist == 1:
        if f[_F_DF_GIVEN] == 0.0:
            raise Error("ValueError: " + where + ": distribution='t' needs df")
        df = f[_F_DF]
        mcrisk_check_finite_pos(df, "df", where, False)
    var seed = _seed(q, where)
    var want_pnl = q[_I_FLAG2] != 0
    var res = List[Float32](length=2, fill=Float32(0))
    var res_addr = Int(res.unsafe_ptr())
    var aa: Array[Int, 6] = [a[0], a[1], a[2], res_addr, res_addr + 4, a[_A_OUT + 3] if want_pnl else 0]
    var pp: Array[Int, 6] = [n, m, k, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, dist]
    var failed = driver.mcvar(aa, pp, df)
    mcrisk_check_positive_definite(failed, "cov", where)
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT])[] = res[0]
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 1])[] = res[1]
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 2])[] = Int64(k)
    _ = len(res)


def _stress(a: F5IntPtr, q: F5IntPtr, driver: McDriver) raises:
    """20: the door's `_mc_stress`."""
    var where = String("stress_test")
    var m = mcrisk_stress_check_positions(_vec(q, 0), where)
    var scen: List[Int] = [q[1], q[_I_COLS_SCEN]]
    var s = mcrisk_stress_check_scenarios(scen, m, where)
    var aa: Array[Int, 3] = [a[0], a[1], a[_A_OUT]]
    var pp: Array[Int, 2] = [s, m]
    _ = driver.stress(aa, pp)


def mcrisk_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises:
    """ONE public mcrisk function (module note) over the request's words."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    var driver = McDriver(f5_companion(a[_A_TABLE]))
    mcrisk_check_mode(driver.mode())
    if operation >= 1 and operation <= 7:
        _closed_form(operation, a, q, f, driver)
    elif operation == 8:
        _implied_volatility(a, q, f, driver)
    elif operation >= 9 and operation <= 11:
        _sde(operation, a, q, f, driver)
    elif operation >= 12 and operation <= 14:
        _price(operation, a, q, f, driver)
    elif operation == 15:
        _american(a, q, f, driver)
    elif operation >= 16 and operation <= 18:
        _var(operation, a, q, f, driver)
    elif operation == 19:
        _mcvar(a, q, f, driver)
    elif operation == 20:
        _stress(a, q, driver)
    else:
        raise Error("RuntimeError: mojolearn.mcrisk: unknown operation " + String(operation))


def mcrisk_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != MCRISK_FN_ADDRESSES or np != MCRISK_FN_INTS or nf != MCRISK_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mcrisk function entry: the request layout differs")
        mcrisk_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
