# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MCRISK FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the work bindings/mcrisk_native_door.mojo does between its UNPACK and the table
"mojolearn.mcrisk.native.v1" for its twenty functions (the copulas are classes: not this file), and its PACK, as
typed Mojo the generic C function call reaches through mcrisk/function_rows_mcrisk.mojo. Python-free. Every decision is the
door's own core body, CALLED (mcrisk/mcrisk_run.mojo: the broadcast, the flag words, every range and shape refusal,
the SDE scheme and shape, the price kinds; mcrisk/risk.mojo `mc_tail_count`; mcrisk/api.mojo `McDriver`); the door's
own lines kept here with their words are the call sequences and the PACK; THE PYTHON PASS switches the door to this
file's `mcrisk_fn_run` and deletes its copy.

OPERATIONS: 1 black_scholes, 2 black_scholes_merton, 3 delta, 4 gamma, 5 vega, 6 theta, 7 rho,
8 implied_volatility, 9 simulate_gbm, 10 simulate_ou, 11 simulate_heston, 12 mc_european, 13 mc_asian,
14 mc_barrier, 15 mc_american, 16 var_es, 17 value_at_risk, 18 expected_shortfall, 19 monte_carlo_var,
20 stress_test (MCRISK_FN_OPERATIONS).

THE C FORM (core/schema/functions/mcrisk.json; audit-p3-f5): every array argument is of ANY rank in the caller's own
shape (the ABI 9 ranked form; rank and extents reach this entry as ints: "rank_pack" / "extents_pack"); a Python
float is a rank-0 array. The closed forms broadcast exactly as the door's McBroadcast does and answer its shape, a
rank-0 float64 field for an all-scalar call (Python's float). `flag` is a TEXT value: one str, or a list of str (C's
MOJOLEARN_VALUE_TEXTS, the items joined by chr(31)); WHICH of the two was given is the item count the generic call
writes (the "texts" entry's "count", audit-p3-f2b SN5: 0 for a str), never a separator found in the text. pnl's rank
decides var_es / value_at_risk / expected_shortfall's answer: rank 1 Python floats (rank-0 float64 fields), rank 2
(m,) float32 arrays. The entry MINTS every RESULT (audit-p3-f3b SN2) with Python's fields: the price functions'
price, stderr (float64 scalars: Python's float of the float32 words) and n_paths (int64); var_es' and
monte_carlo_var's namespace fields (pnl only with return_pnl).

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (MCRISK_FN_ADDRESSES): 0 S / pnl / weights / positions, 1 K / mean / scenarios, 2 t / cov, 3 r, 4 sigma,
    5 q, 6 price (float32 row-major), 7 the lent flag text, 8 the other lent text (method / average / barrier_type /
    distribution), 9 the column's mcrisk table (the route row's companion)
  ints (MCRISK_FN_INTS): 0..6 the arrays' ranks, 7 + 8 k .. the extents of array k (k 0..6: ints 7..62), 63 the flag
    text's bytes, 64 its item count (0: a str), 65 the other text's bytes, 66 n_steps / maxiter, 67 n_paths /
    n_scenarios, 68 random_state (None packs 0: the door's own seed for None), 69 antithetic / return_pnl, 70 df
    given (the schema's none_flag_word), 71 + k array k's dtype word (float32, core/device_write.mojo DEVICE_ARRAY_BIT
    where it is lent on the device: the closed forms, implied_volatility, the risk measures of a pnl and stress_test,
    whose array answers then stay there, lane w913; monte_carlo_var factors its covariance on the host and is lent none).
    The simulations, which have no arrays: ints 0 .. 8 are the dtype words of settings that lie on the device (`_sde`)
  floats (MCRISK_FN_FLOATS): the option or model scalars 0..7, 8 T / tol / confidence, 9 df

CARE: once per call: the door's checks, one broadcast over at most seven shapes, the finite scans the door makes
(parallel), the outputs at their real size (the door allocates them too), one table call. Nothing per option or per
path here. State: none."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_marks
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.session_context import sequence_ctx
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.fn_f5_shared import (
    f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_field, f5_addr, f5_mint,
)
from mcrisk.api import MC_SDE_LENT, McDriver
from mcrisk.paths import SDE_SETTINGS
from mcrisk.requests import MC_SDE_THERE  # lane w1278
from mcrisk.bs import BS_PRICE, BS_DELTA, BS_GAMMA, BS_VEGA, BS_THETA, BS_RHO
from mcrisk.risk import mc_tail_count
from mcrisk.mcrisk_run import (
    McBroadcast, mcrisk_flag_word, mcrisk_check_flag_count, mcrisk_check_finite_pos, mcrisk_check_all_finite,
    mcrisk_check_paths, mcrisk_check_paths_min, mcrisk_check_steps, mcrisk_check_mode, mcrisk_iv_check_tol,
    mcrisk_iv_check_maxiter, mcrisk_sde_where, mcrisk_sde_method, mcrisk_sde_check, mcrisk_sde_shape,
    mcrisk_check_option, mcrisk_price_where, mcrisk_price_kind, mcrisk_barrier_kind, mcrisk_american_check_steps,
    mcrisk_var_where, mcrisk_var_check_rank, mcrisk_var_columns, mcrisk_mcvar_check_weights, mcrisk_mcvar_check_mean,
    mcrisk_mcvar_check_cov, mcrisk_mcvar_check_scenarios, mcrisk_mcvar_dist, mcrisk_check_positive_definite,
    mcrisk_stress_check_positions, mcrisk_stress_check_scenarios,
)

comptime MCRISK_FN_ABI = "mojolearn.mcrisk.functions.v1"
comptime MCRISK_FN_OPERATION_COUNT = 21
comptime MCRISK_FN_ADDRESSES = 10
comptime MCRISK_FN_INTS = 78
comptime MCRISK_FN_FLOATS = 10
comptime MCRISK_FN_OPERATIONS = "1 black_scholes -;2 black_scholes_merton -;3 delta -;4 gamma -;5 vega -;6 theta -;7 rho -;8 implied_volatility -;9 simulate_gbm -;10 simulate_ou -;11 simulate_heston -;12 mc_european -;13 mc_asian -;14 mc_barrier -;15 mc_american -;16 var_es -;17 value_at_risk -;18 expected_shortfall -;19 monte_carlo_var -;20 stress_test -"

# addresses (module note)
comptime _A_PRICE = 6
comptime _A_FLAG = 7
comptime _A_TEXT = 8
comptime _A_TABLE = 9
# ints (module note)
comptime _I_RANK = 0
comptime _I_EXTENTS = 7
comptime _I_FLAG = 63
comptime _I_FLAG_COUNT = 64
comptime _I_TEXT = 65
comptime _I_STEPS = 66      # n_steps / maxiter
comptime _I_PATHS = 67      # n_paths / n_scenarios
comptime _I_SEED = 68
comptime _I_FLAG2 = 69      # antithetic / return_pnl
comptime _I_DF_GIVEN = 70
comptime _I_DTYPE = 71      # + k: array k's dtype word
#: lane w1278: simulate_gbm / simulate_ou / simulate_heston, which take no array: 1 from a session on a device that
#: keeps the paths there (the schema's device_answers; the dtype word of an array 6 these three do not have)
comptime _I_ANSWERS = 77
#: lane w1327: the simulations, which have no arrays and so no ranks: + k, the dtype word of the setting of float k when it
#: is a tensor on the device (the schema's device_value; its address at `_setting_address`)
comptime _I_SETTING = 0
# floats
comptime _F_T = 8
comptime _F_DF = 9

#: chr(31): the separator of a TEXTS value's items in its one lent text (wiring-contracts decision (c))
comptime _UNIT_SEPARATOR = 31


def _shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Array k's shape as the caller gave it (module note, THE C FORM)."""
    return f5_rank_shape(q, _I_RANK + k, _I_EXTENTS + 8 * k)


def _seed(q: F5IntPtr, where: String) raises -> Int:
    """The door's `_seed` over the packed int: None packs 0, the door's own seed for None (bindings/
    mcrisk_native_door.mojo:99-100: None and 0 are the same stream in Python too). A C int64 reaches 2**63 - 1, so
    the door's 2**64 bound is not reachable; a negative value is the door's refusal."""
    var seed = q[unsafe_offset=_I_SEED]
    if seed < 0:
        raise Error("ValueError: " + where + ": random_state must be a non-negative int")
    return seed


def _flags(a: F5IntPtr, q: F5IntPtr, where: String, mut words: List[Float32]) raises -> List[Int]:
    """The door's `_flags`: a str (item count 0) is one flag word and shape []; a list of `count` str is `count`
    words and shape [count] (the count is refused below 1 first, in the door's order)."""
    var text = f5_lent_text(a[unsafe_offset=_A_FLAG], q[unsafe_offset=_I_FLAG])
    var count = q[unsafe_offset=_I_FLAG_COUNT]
    if count == 0:
        words.append(mcrisk_flag_word(text, where))
        return List[Int]()
    mcrisk_check_flag_count(count, where)
    var bytes = text.as_bytes()
    var start = 0
    var seen = 0
    for k in range(len(bytes)):  # small-loop(the caller's flag text, a few bytes)
        if Int(bytes[k]) == _UNIT_SEPARATOR and seen < count - 1:
            words.append(mcrisk_flag_word(String(text[byte=start:k]), where))
            seen += 1
            start = k + 1
    # the last item (an item holding chr(31) itself stays whole here and is refused by its own words)
    words.append(mcrisk_flag_word(String(text[byte=start:len(bytes)]), where))
    return List[Int](length=1, fill=count)


@always_inline
def _lent_bit(q: F5IntPtr, k: Int, slot: Int) -> Int:
    """Bit `slot` of a table request's lent word when array k lies on the device (mcrisk/api.mojo), else 0."""
    return 1 << slot if on_device(q[unsafe_offset=_I_DTYPE + k]) else 0


struct _OptionAnswer(Movable):
    """The one answer of a call over options (the closed forms, implied_volatility): a float32 array of the broadcast
    shape, on the device when an array was lent there; Python's float (a rank-0 float64 field) for an all-scalar call."""
    var fields: List[ResultArray]
    var there: LentAnswers
    var at: Int
    var scalar: Bool

    def __init__(out self, name: String, shape: McBroadcast, scalar: Bool, lent: Bool) raises:
        self.fields = List[ResultArray]()
        self.there = LentAnswers(lent and not scalar)
        self.scalar = scalar
        if self.there.there:
            self.at = self.there.make(name.copy(), MEMBER_F32, shape.out_shape(), 4 * shape.n, 0)
        else:
            self.fields.append(f5_field(name.copy(), MEMBER_F32, shape.out_shape(), True))
            self.at = f5_addr(self.fields[0])

    def mint(mut self, result: Int) raises:
        """The RESULT, after the run wrote the words at `at`."""
        if self.scalar:
            var word = self.fields.pop(0)
            var name = word.name.copy()
            self.fields.append(_risk_field(name^, 1, word^))
        self.there.give_into(self.fields)
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        f5_mint(fields^, result)


def _closed_form(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """1 .. 7: the door's `_mc_bs` (its `where` is 'black_scholes' for every one), the inputs merged in its order:
    flag, S, K, t, r, sigma, q (black_scholes: q is the door's 0.0, a scalar; the Greeks' absent q likewise)."""
    var where = String("black_scholes")
    var what = BS_PRICE
    var name = String("price")
    if operation == 3:
        what = BS_DELTA
        name = String("delta")
    elif operation == 4:
        what = BS_GAMMA
        name = String("gamma")
    elif operation == 5:
        what = BS_VEGA
        name = String("vega")
    elif operation == 6:
        what = BS_THETA
        name = String("theta")
    elif operation == 7:
        what = BS_RHO
        name = String("rho")
    var cp = List[Float32]()
    var shape = McBroadcast()
    var scp = shape.add(_flags(a, q, where, cp), "flag", where)
    var ss = shape.add(_shape(q, 0), "S", where)
    var sk = shape.add(_shape(q, 1), "K", where)
    var st = shape.add(_shape(q, 2), "t", where)
    var sr = shape.add(_shape(q, 3), "r", where)
    var ssig = shape.add(_shape(q, 4), "sigma", where)
    var zero = List[Float32](length=1, fill=Float32(0))
    var q_at = a[unsafe_offset=5] if a[unsafe_offset=5] != 0 else Int(zero.unsafe_ptr())
    var sq = shape.add(_shape(q, 5) if a[unsafe_offset=5] != 0 else List[Int](), "q", where)
    var n = shape.n
    var lent = 0  # the table's input slots are the arrays' own numbers (S 0 .. q 5)
    for k in range(6):  # small-loop(the option's six arrays)
        lent |= _lent_bit(q, k, k)
    var answer = _OptionAnswer(name, shape, shape.scalar(len(cp)), lent != 0)
    if answer.there.there:
        lent |= 1 << 7
    var aa: Array[Int, 8] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], q_at, Int(cp.unsafe_ptr()), answer.at]
    var pp: Array[Int, 10] = [n, what, ss, sk, st, sr, ssig, sq, scp, lent]
    _ = driver.bs(aa, pp)
    _ = len(cp)
    _ = len(zero)
    answer.mint(result)


def _implied_volatility(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """8: the door's `_mc_iv`, in its order (tol, maxiter, then price, S, K, t, r, flag, q)."""
    var where = String("implied_volatility")
    var tol = f[unsafe_offset=_F_T]
    mcrisk_iv_check_tol(tol, where)
    var maxiter = q[unsafe_offset=_I_STEPS]
    mcrisk_iv_check_maxiter(maxiter, where)
    var cp = List[Float32]()
    var shape = McBroadcast()
    var sp = shape.add(_shape(q, _A_PRICE), "price", where)
    var ss = shape.add(_shape(q, 0), "S", where)
    var sk = shape.add(_shape(q, 1), "K", where)
    var st = shape.add(_shape(q, 2), "t", where)
    var sr = shape.add(_shape(q, 3), "r", where)
    var scp = shape.add(_flags(a, q, where, cp), "flag", where)
    var zero = List[Float32](length=1, fill=Float32(0))
    var q_at = a[unsafe_offset=5] if a[unsafe_offset=5] != 0 else Int(zero.unsafe_ptr())
    var sq = shape.add(_shape(q, 5) if a[unsafe_offset=5] != 0 else List[Int](), "q", where)
    var n = shape.n
    # the table's inputs are price, S, K, t, r, q (mcrisk/api.mojo MC_IV)
    var lent = (_lent_bit(q, _A_PRICE, 0) | _lent_bit(q, 0, 1) | _lent_bit(q, 1, 2) | _lent_bit(q, 2, 3)
                | _lent_bit(q, 3, 4) | _lent_bit(q, 5, 5))
    var answer = _OptionAnswer(String("volatility"), shape, shape.scalar(len(cp)), lent != 0)
    if answer.there.there:
        lent |= 1 << 7
    # the host table's status words; the device table keeps its own on the device (one word here, never written)
    var status = List[Int32](length=max(n, 1) if MEMBER_ROUTE_COLUMN_HOST else 1, fill=Int32(0))
    var aa: Array[Int, 9] = [a[unsafe_offset=_A_PRICE], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], q_at, Int(cp.unsafe_ptr()), answer.at,
                             Int(status.unsafe_ptr())]
    var pp: Array[Int, 10] = [n, maxiter, sp, ss, sk, st, sr, sq, scp, lent]
    _ = driver.iv(aa, pp, tol)
    _ = len(cp)
    _ = len(zero)
    _ = len(status)
    answer.mint(result)


@always_inline
def _setting_address(model: Int, k: Int) -> Int:
    """The address slot of setting k (float k) of a simulation, when it lies on the device: slot k, and for the horizon,
    float 8, the slot of the one setting the model has not: sigma's for Heston, else rho's."""
    if k < _F_T:
        return k
    return 3 if model == 2 else 7


def _sde(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """9 .. 11: the door's `_mc_sde` (model 0 GBM, 1 OU, 2 Heston), in its order: method, the model's floats and
    their checks, n_steps, n_paths, random_state; the paths (n_paths, n_steps + 1[, 2]) float32 (mcrisk_sde_shape)."""
    var model = operation - 9
    var where = mcrisk_sde_where(model)
    var method = mcrisk_sde_method(model, f5_lent_text(a[unsafe_offset=_A_TEXT], q[unsafe_offset=_I_TEXT]), where)
    var x0 = f[unsafe_offset=0]
    var v0 = f[unsafe_offset=1]
    var mu = f[unsafe_offset=2]
    var sigma = f[unsafe_offset=3]
    var kappa = f[unsafe_offset=4]
    var theta = f[unsafe_offset=5]
    var xi = f[unsafe_offset=6]
    var rho = f[unsafe_offset=7]
    var t = f[unsafe_offset=_F_T]
    mcrisk_sde_check(model, method, x0, v0, mu, sigma, kappa, theta, xi, rho, t, where)
    var n_steps = mcrisk_check_steps(q[unsafe_offset=_I_STEPS], where)
    var n_paths = mcrisk_check_paths(q[unsafe_offset=_I_PATHS], where, False)
    var seed = _seed(q, where)
    var fields = List[ResultArray]()
    # lane w1278: a simulation is lent no array; a session on a device that keeps its answers says so (the schema's
    # device_answers, int _I_ANSWERS: core/function_call.mojo FUNCTION_KEEPS_THERE writes it; no standalone caller and
    # no CPU library does), and the paths are then written into the RESULT's own device words (MC_SDE_THERE) and stay.
    # Before, they came home and a session sent them up again to read them. One int test a call
    var shape = mcrisk_sde_shape(model, n_paths, n_steps)
    var keeps = q[unsafe_offset=_I_ANSWERS] != 0
    var there = LentAnswers(keeps)
    var at = 0
    if keeps:
        at = there.make(String("paths"), MEMBER_F32, shape, 4 * n_paths * (n_steps + 1) * (len(shape) - 1), 0)
    else:
        fields.append(f5_field(String("paths"), MEMBER_F32, shape, True))
        at = f5_addr(fields[0])
    var aa: Array[Int, 1] = [at]
    var pp: Array[Int, 6] = [model | (MC_SDE_THERE if keeps else 0), method, n_paths, n_steps, seed & 0xFFFFFFFF,
                             (seed >> 32) & 0xFFFFFFFF]
    var ff: Array[Float64, 9] = [x0, v0, mu, sigma, kappa, theta, xi, rho, t / Float64(n_steps)]
    var lent = 0
    for k in range(SDE_SETTINGS):  # small-loop(the nine settings)
        lent |= q[unsafe_offset=_I_SETTING + k]
    if on_device(lent):
        # lane w1327: settings given as tensors on the device are read there; the checks above read the schema's stand-ins,
        # and one outside its range gives NaN paths (mcrisk/paths.mojo `sde_settings_unit`)
        pp[0] |= MC_SDE_LENT
        var on = Array[Int, 10](fill=0)
        on[0] = at
        for k in range(SDE_SETTINGS):  # small-loop(the nine settings)
            if on_device(q[unsafe_offset=_I_SETTING + k]):
                on[1 + k] = a[unsafe_offset=_setting_address(model, k)]
        _ = driver.sde_lent(on, pp, ff)
    else:
        _ = driver.sde(aa, pp, ff)
    there.give_into(fields)  # (published and waited for by the run: mcrisk/device_run.mojo `mcrisk_sde_device`)
    f5_mint(fields^, result)


def _option(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[Float64]:
    """The door's `_option_scalars`: cp, S, K, T, r, sigma, q (the flag a str: a list of str is refused in the
    door's words, decided by the item count)."""
    if q[unsafe_offset=_I_FLAG_COUNT] != 0:
        raise Error("TypeError: " + where + ": flag must be 'c' or 'p'")
    var cp = Float64(mcrisk_flag_word(f5_lent_text(a[unsafe_offset=_A_FLAG], q[unsafe_offset=_I_FLAG]), where))
    mcrisk_check_option(f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], f[unsafe_offset=4], f[unsafe_offset=5], where)
    var words: List[Float64] = [cp, f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], f[unsafe_offset=4], f[unsafe_offset=5]]
    return words^


def _price_out(words: List[Float32], n_paths: Int, result: Int) raises:
    """PACK: the namespace's price and stderr (Python's floats of the float32 words) and n_paths (an int)."""
    var fields = List[ResultArray]()
    fields.append(f5_field(String("price"), MEMBER_F64, List[Int](), True))
    fields.append(f5_field(String("stderr"), MEMBER_F64, List[Int](), True))
    fields.append(f5_field(String("n_paths"), MEMBER_I64, List[Int](), True))
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[0]))[] = Float64(words[0])
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[1]))[] = Float64(words[1])
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[2]))[] = Int64(n_paths)
    f5_mint(fields^, result)


def _price(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """12 .. 14: the door's `_mc_price` (kind 0 European, 1 Asian, 3 barrier), in its order."""
    var kind = 0 if operation == 12 else (1 if operation == 13 else 3)
    var where = mcrisk_price_where(kind)
    var o = _option(a, q, f, where)
    var average = String("")
    if kind == 1:
        average = f5_lent_text(a[unsafe_offset=_A_TEXT], q[unsafe_offset=_I_TEXT])
    kind = mcrisk_price_kind(kind, average, where)
    var barrier = 0.0
    var rebate = 0.0
    var barrier_kind = 0
    if kind == 3:
        barrier = f[unsafe_offset=6]
        mcrisk_check_finite_pos(barrier, "barrier", where, False)
        barrier_kind = mcrisk_barrier_kind(f5_lent_text(a[unsafe_offset=_A_TEXT], q[unsafe_offset=_I_TEXT]), where)
        rebate = f[unsafe_offset=7]
        mcrisk_check_finite_pos(rebate, "rebate", where, True)
    var n_steps = 1 if kind == 0 else mcrisk_check_steps(q[unsafe_offset=_I_STEPS], where)
    var antithetic = q[unsafe_offset=_I_FLAG2] != 0
    var n_paths = mcrisk_check_paths(q[unsafe_offset=_I_PATHS], where, antithetic)
    mcrisk_check_paths_min(n_paths, antithetic, where)
    var seed = _seed(q, where)
    var words = List[Float32](length=4, fill=Float32(0))
    var aa: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var pp: Array[Int, 7] = [kind, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
                             1 if antithetic else 0, barrier_kind]
    var ff: Array[Float64, 9] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6], barrier, rebate]
    _ = driver.price(aa, pp, ff)
    _price_out(words, n_paths, result)


def _american(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """15: the door's `_mc_american`, in its order."""
    var where = String("mc_american")
    var o = _option(a, q, f, where)
    var n_steps = mcrisk_check_steps(q[unsafe_offset=_I_STEPS], where)
    mcrisk_american_check_steps(n_steps, where)
    var antithetic = q[unsafe_offset=_I_FLAG2] != 0
    var n_paths = mcrisk_check_paths(q[unsafe_offset=_I_PATHS], where, antithetic)
    mcrisk_check_paths_min(n_paths, antithetic, where)
    var seed = _seed(q, where)
    var words = List[Float32](length=4, fill=Float32(0))
    var aa: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var pp: Array[Int, 5] = [n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, 1 if antithetic else 0]
    var ff: Array[Float64, 7] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6]]
    _ = driver.american(aa, pp, ff)
    _price_out(words, n_paths, result)


def _risk_field(var name: String, rank: Int, var buffer: ResultArray) raises -> ResultArray:
    """PACK of one risk measure: a 1-D pnl answers Python's float of the float32 word (rank 0, float64), a 2-D pnl
    the (m,) float32 array itself."""
    if rank == 1:
        var field = f5_field(name^, MEMBER_F64, List[Int](), True)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(field))[] = Float64(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(buffer))[])
        _ = len(buffer.data)
        return field^
    buffer.name = name^
    return buffer^


def _count_field(k: Int) -> ResultArray:
    """The tail's scenario count as the int64 field `k`."""
    var field = f5_field(String("k"), MEMBER_I64, List[Int](), True)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(field))[] = Int64(k)
    return field^


def _pnl_finite(address: Int, count: Int, lent: Bool, where: String) raises:
    """`mcrisk_check_all_finite` of the pnl, on the device where it lies there."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if lent:
            if (lent_marks(sequence_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) != 0:
                raise Error("ValueError: " + where + ": pnl must be finite (no NaN or infinity)")
            return
    mcrisk_check_all_finite(address, count, "pnl", where)


def _var(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """16 .. 18: the door's `_mc_var` (which 0 both, 1 VaR, 2 ES), in its order: pnl's rank (the caller's), its
    columns, its finiteness, k; then PACK by pnl's rank (bindings/mcrisk_native_door.mojo:443-490). ONE BODY for
    the three public names var_es, value_at_risk and expected_shortfall (necessary: three different answers; the notes
    of core/schema/functions/mcrisk.json): the one kernel call below, then only the returned fields differ."""
    var which = operation - 16
    var where = mcrisk_var_where(which)
    var shape = _shape(q, 0)
    var rank = len(shape)
    mcrisk_var_check_rank(rank, where)
    var n = shape[0]
    var m = mcrisk_var_columns(shape, where)
    var lent = _lent_bit(q, 0, 0)
    _pnl_finite(a[unsafe_offset=0], n * m, lent != 0, where)
    var k = mc_tail_count(n, f[unsafe_offset=_F_T], where)
    var out_shape = List[Int](length=1, fill=m)
    var fields = List[ResultArray]()
    if lent != 0 and rank != 1:
        # one number a portfolio stays on the device; a 1-D pnl answers Python's floats (below), from the same launch
        var there = LentAnswers(True)
        var var_at = there.alloc(4 * m)
        var es_at = there.alloc(4 * m)
        var on: Array[Int, 3] = [a[unsafe_offset=0], var_at, es_at]
        var words: Array[Int, 4] = [n, m, k, lent | 2]
        _ = driver.value_at_risk(on, words)
        if which != 2:
            fields.append(there.field(0, String("value_at_risk"), MEMBER_F32, out_shape))
        if which != 1:
            fields.append(there.field(1, String("expected_shortfall"), MEMBER_F32, out_shape))
        there.release()  # the one that is not answered; the run has waited
        if which == 0:
            fields.append(_count_field(k))
        f5_mint(fields^, result)
        return
    var var_buf = f5_field(String("value_at_risk"), MEMBER_F32, out_shape, True)
    var es_buf = f5_field(String("expected_shortfall"), MEMBER_F32, out_shape, True)
    var aa: Array[Int, 3] = [a[unsafe_offset=0], f5_addr(var_buf), f5_addr(es_buf)]
    var pp: Array[Int, 4] = [n, m, k, lent]
    _ = driver.value_at_risk(aa, pp)
    # both buffers named after the run (the kernel wrote through their addresses; part 6 last-use rule)
    _ = len(var_buf.data)
    _ = len(es_buf.data)
    if which != 2:
        fields.append(_risk_field(String("value_at_risk"), rank, var_buf^))
    if which != 1:
        fields.append(_risk_field(String("expected_shortfall"), rank, es_buf^))
    if which == 0:
        fields.append(_count_field(k))
    f5_mint(fields^, result)


def _mcvar(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: McDriver, result: Int) raises:
    """19: the door's `_mc_mcvar`, in its order; PACK: value_at_risk, expected_shortfall (Python's floats), k, and
    pnl (float32 (n_scenarios,)) only with return_pnl."""
    var where = String("monte_carlo_var")
    var m = mcrisk_mcvar_check_weights(_shape(q, 0), where)
    mcrisk_mcvar_check_mean(_shape(q, 1), m, where)
    mcrisk_mcvar_check_cov(_shape(q, 2), m, where)
    mcrisk_check_all_finite(a[unsafe_offset=0], m, "weights", where)
    mcrisk_check_all_finite(a[unsafe_offset=1], m, "mean", where)
    mcrisk_check_all_finite(a[unsafe_offset=2], m * m, "cov", where)
    var n = q[unsafe_offset=_I_PATHS]
    mcrisk_mcvar_check_scenarios(n, where)
    var k = mc_tail_count(n, f[unsafe_offset=_F_T], where)
    var dist = mcrisk_mcvar_dist(f5_lent_text(a[unsafe_offset=_A_TEXT], q[unsafe_offset=_I_TEXT]), where)
    var df = 0.0
    if dist == 1:
        if q[unsafe_offset=_I_DF_GIVEN] == 0:
            raise Error("ValueError: " + where + ": distribution='t' needs df")
        df = f[unsafe_offset=_F_DF]
        mcrisk_check_finite_pos(df, "df", where, False)
    var seed = _seed(q, where)
    var want_pnl = q[unsafe_offset=_I_FLAG2] != 0
    var res = List[Float32](length=2, fill=Float32(0))
    var res_addr = Int(res.unsafe_ptr())
    var fields = List[ResultArray]()
    fields.append(f5_field(String("value_at_risk"), MEMBER_F64, List[Int](), True))
    fields.append(f5_field(String("expected_shortfall"), MEMBER_F64, List[Int](), True))
    fields.append(f5_field(String("k"), MEMBER_I64, List[Int](), True))
    var pnl_at = 0
    if want_pnl:
        fields.append(f5_field(String("pnl"), MEMBER_F32, List[Int](length=1, fill=n), True))
        pnl_at = f5_addr(fields[3])
    var aa: Array[Int, 6] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], res_addr, res_addr + 4, pnl_at]
    var pp: Array[Int, 6] = [n, m, k, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, dist]
    var failed = driver.mcvar(aa, pp, df)
    mcrisk_check_positive_definite(failed, "cov", where)
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[0]))[] = Float64(res[0])
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[1]))[] = Float64(res[1])
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[2]))[] = Int64(k)
    _ = len(res)
    comptime if HOST_RAN_REPORTS:
        var texts: List[String] = [host_ran_text("monte_carlo_var", "the factor of the covariance",
                                                 "each of its columns is formed from the ones before it")]
        result_notices_append(fields, texts, [MEMBER_NOTICE_CATEGORY_USER])
    f5_mint(fields^, result)


def _stress(a: F5IntPtr, q: F5IntPtr, driver: McDriver, result: Int) raises:
    """20: the door's `_mc_stress` (its shape refusals over the caller's shapes); the P&L (s,) float32."""
    var where = String("stress_test")
    var m = mcrisk_stress_check_positions(_shape(q, 0), where)
    var s = mcrisk_stress_check_scenarios(_shape(q, 1), m, where)
    var lent = _lent_bit(q, 0, 0) | _lent_bit(q, 1, 1)
    var there = LentAnswers(lent != 0)
    var fields = List[ResultArray]()
    var at = 0
    if there.there:
        at = there.make(String("pnl"), MEMBER_F32, List[Int](length=1, fill=s), 4 * s, 0)
        lent |= 1 << 2
    else:
        fields.append(f5_field(String("pnl"), MEMBER_F32, List[Int](length=1, fill=s), True))
        at = f5_addr(fields[0])
    var aa: Array[Int, 3] = [a[unsafe_offset=0], a[unsafe_offset=1], at]
    var pp: Array[Int, 3] = [s, m, lent]
    _ = driver.stress(aa, pp)
    there.give_into(fields)
    f5_mint(fields^, result)


def mcrisk_fn_run(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """ONE public mcrisk function (module note) over the request's words; the RESULT's handle into `result`."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    var driver = McDriver(f5_companion(a[unsafe_offset=_A_TABLE]))
    mcrisk_check_mode(driver.mode())
    if operation >= 1 and operation <= 7:
        _closed_form(operation, a, q, f, driver, result)
    elif operation == 8:
        _implied_volatility(a, q, f, driver, result)
    elif operation >= 9 and operation <= 11:
        _sde(operation, a, q, f, driver, result)
    elif operation >= 12 and operation <= 14:
        _price(operation, a, q, f, driver, result)
    elif operation == 15:
        _american(a, q, f, driver, result)
    elif operation >= 16 and operation <= 18:
        _var(operation, a, q, f, driver, result)
    elif operation == 19:
        _mcvar(a, q, f, driver, result)
    elif operation == 20:
        _stress(a, q, driver, result)
    else:
        raise Error("RuntimeError: mojolearn.mcrisk: unknown operation " + String(operation))


def mcrisk_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != MCRISK_FN_ADDRESSES or np != MCRISK_FN_INTS or nf != MCRISK_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mcrisk function entry: the request layout differs")
        # the entry mints the RESULT and writes its handle into `result` (audit-p3-f3b SN2 "entry_result")
        mcrisk_fn_run(operation, aa, pp, ff, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
