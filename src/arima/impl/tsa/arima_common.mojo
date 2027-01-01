# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`ARIMAOrder` and `ARIMAParams`: the order, and the parameters with their
pack/unpack.

Reference: `cuml/cpp/include/cuml/tsa/arima_common.h` (`ARIMAOrder` :26-51,
`ARIMAParams` :53-148) and `cuml/cpp/src/arima/arima_common.cu`
(`ARIMAParams::pack` / `::unpack`, one thread per series) at cuML 265b9da6
(v26.08.00). `ARIMAMemory` (:151-295, the reference's arena over one `char*`) is not
implemented: every buffer it carves is a `DeviceBuffer` owned by the struct
that uses it, which is the same set of allocations without the arena.

The reference `DataT` is `double` (the Python surface is
`float64` only, `arima.pyx:326`); this implementation uses Float32 on the device,
**DEVIATION 670**, stated once here and carried by every file in `arima/`:

=============================================================================
DEVIATION 670: THEIR double IS OUR Float32 ON THE DEVICE
=============================================================================
THEIRS. Every ARIMA kernel is instantiated on `double` only
(`batched_kalman.cu`, `batched_arima.cu`: `const double*` throughout), and
`arima.pyx:326` checks the input to `float64`. `b_lyapunov`'s own comment
(`matrix.cuh:1892-1893`) says the single-precision direct solver "is not good,
use double".
OURS. Metal exposes no Float64 on the device (`mojolearn-hardware-limits`,
IDENTITY_PATHS row 1), so the device arithmetic is Float32 through the
IDENTICAL helpers, the parameter vector the host hands in and reads back
is Float32, and every host oracle that must match the device BITWISE is
Float32 too. A Float64 HOST reference is carried beside it (`arima/
checks/kalman_oracle.mojo::kalman_host_f64`) so the tolerance between the
two is MEASURED and printed by `check_kalman_matches_float64`, not assumed.

MEASURED 2026-08-23, Apple M4, n_obs 24, batch 6, IDENTICAL. Worst relative
log-likelihood gap against the Float64 reference, per order:

    n_diff = 0                       n_diff > 0 (kappa = 1e6 enters)
      arma11_k     4.7e-08             arima111     1.8e-03   (n_diff 1)
      ar1          8.1e-08             arima212     7.2e-08   (n_diff 1)
      ma2          1.4e-07             sarima_full  1.6e-03   (n_diff 3)
      ar2_unit     1.5e-07             sarima_rd8   9.8e-04   (n_diff 4)

AN EARLIER REVISION OF THIS PARAGRAPH IS STRUCK. It said the log-likelihood
"agrees to the sixth digit" and attributed the loose case to
`simple_differencing=False`. Neither survives the run. The undifferenced
orders agree to the SEVENTH digit, better than claimed; the differenced
orders agree to the THIRD, three digits worse than claimed. And the split is
not about `simple_differencing` at all, which this lane does not implement as
a switch: it is simply whether `n_diff > 0`, because that is what puts the
diffuse `kappa = 1e6` on `P0`'s leading diagonal and costs Float32 about
`ulp(1e6) = 0.0625` of absolute error there after the first step.

`arima212` is the instructive exception: `n_diff = 1` and it still agrees to
7 digits, so the diffuse block is not automatically fatal. The gap depends on
how much weight the filter ends up putting on the diffuse states, not on
their mere presence. The gate's bounds (5e-3 and 2e-2) are DERIVED, not
observed, and the measured worst is 1.8e-3. OWED: tighten them.

A Float64 device arm is not offered; the refusal is by dtype.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx

from arima.impl.wide_body import arima_takes_wide, arima_wide_words


#: DEVIATION 994: the widest exogenous design `estimate_x0` regresses. cuML bounds
#: `n_exog` by nothing but memory; its `b_gels` is a closed cuBLAS call with
#: no column limit.
comptime EXOG_MAX = 17


struct ARIMAOrder(Copyable, Movable, ImplicitlyCopyable):
    """`arima_common.h:26-51`, and three words of the call beside it: `integrated` (simple_differencing=False: the
    differences stay in the filter's state) and `missing` (the series holds a NaN), either of which sends the filter to
    arima/impl/wide_body.mojo (`wide`), and `truncate`, where the conditional sum of squares starts."""

    var p: Int
    var d: Int
    var q: Int
    var P: Int
    var D: Int
    var Q: Int
    var s: Int
    var k: Int
    var n_exog: Int
    var integrated: Bool
    var missing: Bool
    var truncate: Int
    #: a predict call that writes each step's error variance in the place of its prediction (core/arima_trend_word.mojo)
    var variance: Bool
    #: enforce_stationarity=False: the AR terms are searched as they are, and the filter's ARMA states start unknown
    var free_ar: Bool
    #: enforce_invertibility=False: the MA terms are searched as they are
    var free_ma: Bool
    #: concentrate_scale=True: the likelihood's sigma2 is its best value at the other parameters (a prediction's order never
    #: says it: a prediction reads the fitted one)
    var concentrates: Bool

    def __init__(
        out self, p: Int, d: Int, q: Int, P: Int, D: Int, Q: Int, s: Int, k: Int, n_exog: Int, integrated: Bool = False,
        missing: Bool = False, truncate: Int = 0, variance: Bool = False, free_ar: Bool = False, free_ma: Bool = False,
        concentrates: Bool = False,
    ):
        self.p = p
        self.d = d
        self.q = q
        self.P = P
        self.D = D
        self.Q = Q
        self.s = s
        self.k = k
        self.n_exog = n_exog
        self.integrated = integrated
        self.missing = missing
        self.truncate = truncate
        self.variance = variance
        self.free_ar = free_ar
        self.free_ma = free_ma
        self.concentrates = concentrates

    def wide(self) -> Bool:
        """Whether the filter of this order is arima/impl/wide_body.mojo's (its module note)."""
        return (self.rd() > 8 or self.variance or self.free_ar or self.concentrates
                or arima_takes_wide(self.r(), self.missing, self.integrated))

    def wide_words(self) -> Int:
        """The words of one series of that filter."""
        return arima_wide_words(self.r(), self.n_diff(), self.free_ar)

    def n_diff(self) -> Int:
        return self.d + self.s * self.D

    def n_phi(self) -> Int:
        return self.p + self.s * self.P

    def n_theta(self) -> Int:
        return self.q + self.s * self.Q

    def r(self) -> Int:
        var a = self.n_phi()
        var b = self.n_theta() + 1
        return a if a > b else b

    def rd(self) -> Int:
        return self.n_diff() + self.r()

    def complexity(self) -> Int:
        return self.p + self.P + self.q + self.Q + self.k + self.n_exog + 1

    def need_diff(self) -> Bool:
        """Whether the series is differenced before the filter."""
        return self.d + self.D != 0 and not self.integrated

    def without_diff(self) -> Self:
        """`order_after_prep` / `order_diff` (`batched_arima.cu:148-149`,
        `arima.pyx:429-430`): the same order with `d = D = 0`."""
        return ARIMAOrder(self.p, 0, self.q, self.P, 0, self.Q, self.s, self.k, self.n_exog, False, self.missing,
                          self.truncate, free_ar=self.free_ar, free_ma=self.free_ma, concentrates=self.concentrates)


def refuse_batch_shape(batch_size: Int, n_obs: Int, who: String) raises:
    """The two things only an entry can see, on both columns (once a call). A
    null address is refused before it reaches here."""
    if batch_size < 1:
        raise Error(
            who + ": batch_size must be >= 1 (batch_size=" + String(batch_size) + ")"
        )
    if n_obs < 2:
        raise Error(
            who + ": n_obs must be at least 2 (n_obs=" + String(n_obs) + ")"
        )


def validate_order(order: ARIMAOrder) raises:
    """`arima.pyx:306-324`'s checks, raised by name, plus this lane's own
    refusals (each named for its UNIMPLEMENTED row)."""
    if order.P + order.D + order.Q > 0 and order.s < 2:
        raise Error("ARIMA: invalid period for seasonal ARIMA: s=" + String(order.s))
    if order.d + order.D > 2:
        raise Error("ARIMA: invalid order, required d + D <= 2 (d=" + String(order.d) + ", D=" + String(order.D) + ")")
    if order.s != 0 and (order.p >= order.s or order.q >= order.s):
        raise Error("ARIMA: invalid order, required s > p and s > q")
    if order.p + order.q + order.P + order.Q + order.k + max(order.n_exog, 0) == 0:
        raise Error("ARIMA: invalid order, a model holds at least one of p, q, P, Q, a trend or a regressor")
    if order.p > 8 or order.P > 8 or order.q > 8 or order.Q > 8:
        raise Error("ARIMA: invalid order, required p, q, P, Q <= 8")
    if order.n_exog < 0:
        raise Error("ARIMA: invalid order, required n_exog >= 0 (n_exog=" + String(order.n_exog) + ")")
    if order.n_exog > EXOG_MAX:
        raise Error(
            "ARIMA: n_exog=" + String(order.n_exog) + " exogenous regressors is above the limit of "
            + String(EXOG_MAX) + "; pass at most "
            + String(EXOG_MAX) + " exogenous columns"
        )


# ---------------------------------------------------------------------------
# the parameters on the device, and their packing
# ---------------------------------------------------------------------------


struct ARIMAParams(Movable):
    """`arima_common.h:53-62`: one device array per parameter kind, laid out
    `[kind][bid * n_kind + i]` (`mu`, `sigma2` are `batch_size` long; `ar`
    is `p * batch_size`, ...). Allocated at least one float long so an
    absent kind still has a pointer to pass."""

    var mu: DeviceBuffer[DType.float32]
    var beta: DeviceBuffer[DType.float32]
    """`arima_common.h:55`, the exogenous regression coefficients, `[bid *
    n_exog + i]`. One float long when `n_exog == 0`."""
    var ar: DeviceBuffer[DType.float32]
    var ma: DeviceBuffer[DType.float32]
    var sar: DeviceBuffer[DType.float32]
    var sma: DeviceBuffer[DType.float32]
    var sigma2: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, order: ARIMAOrder, batch_size: Int) raises:
        self.mu = ctx.enqueue_create_buffer[DType.float32](max(1, order.k * batch_size))
        self.beta = ctx.enqueue_create_buffer[DType.float32](max(1, order.n_exog * batch_size))
        self.ar = ctx.enqueue_create_buffer[DType.float32](max(1, order.p * batch_size))
        self.ma = ctx.enqueue_create_buffer[DType.float32](max(1, order.q * batch_size))
        self.sar = ctx.enqueue_create_buffer[DType.float32](max(1, order.P * batch_size))
        self.sma = ctx.enqueue_create_buffer[DType.float32](max(1, order.Q * batch_size))
        self.sigma2 = ctx.enqueue_create_buffer[DType.float32](max(1, batch_size))


def pack_kernel(
    param_vec: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    beta: MutPointer[Float32, MutAnyOrigin],
    ar: MutPointer[Float32, MutAnyOrigin],
    ma: MutPointer[Float32, MutAnyOrigin],
    sar: MutPointer[Float32, MutAnyOrigin],
    sma: MutPointer[Float32, MutAnyOrigin],
    sigma2: MutPointer[Float32, MutAnyOrigin],
    batch_size_in: Int32,
    p_in: Int32, q_in: Int32, P_in: Int32, Q_in: Int32, k_in: Int32, n_exog_in: Int32,
):
    """`arima_common.cu` `ARIMAParams::pack`: `[mu, ar, ma, sar, sma,
    sigma2]` per series, `beta` (`n_exog` values) after `mu` as theirs
    (`arima_common.cu:24-36`). One thread per series; a copy, no
    arithmetic."""
    var bid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bid >= Int(batch_size_in):
        return
    var p = Int(p_in)
    var q = Int(q_in)
    var P = Int(P_in)
    var Q = Int(Q_in)
    var k = Int(k_in)
    var n_exog = Int(n_exog_in)
    var N = p + q + P + Q + k + n_exog + 1
    var o = bid * N
    if k != 0:
        param_vec.unsafe_store(o, mu.unsafe_load(bid))
        o += 1
    for i in range(n_exog):
        param_vec.unsafe_store(o + i, beta.unsafe_load(n_exog * bid + i))
    o += n_exog
    for i in range(p):
        param_vec.unsafe_store(o + i, ar.unsafe_load(p * bid + i))
    o += p
    for i in range(q):
        param_vec.unsafe_store(o + i, ma.unsafe_load(q * bid + i))
    o += q
    for i in range(P):
        param_vec.unsafe_store(o + i, sar.unsafe_load(P * bid + i))
    o += P
    for i in range(Q):
        param_vec.unsafe_store(o + i, sma.unsafe_load(Q * bid + i))
    o += Q
    param_vec.unsafe_store(o, sigma2.unsafe_load(bid))


def unpack_kernel(
    param_vec: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    beta: MutPointer[Float32, MutAnyOrigin],
    ar: MutPointer[Float32, MutAnyOrigin],
    ma: MutPointer[Float32, MutAnyOrigin],
    sar: MutPointer[Float32, MutAnyOrigin],
    sma: MutPointer[Float32, MutAnyOrigin],
    sigma2: MutPointer[Float32, MutAnyOrigin],
    batch_size_in: Int32,
    p_in: Int32, q_in: Int32, P_in: Int32, Q_in: Int32, k_in: Int32, n_exog_in: Int32,
):
    """`arima_common.cu` `ARIMAParams::unpack`, the inverse copy."""
    var bid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bid >= Int(batch_size_in):
        return
    var p = Int(p_in)
    var q = Int(q_in)
    var P = Int(P_in)
    var Q = Int(Q_in)
    var k = Int(k_in)
    var n_exog = Int(n_exog_in)
    var N = p + q + P + Q + k + n_exog + 1
    var o = bid * N
    if k != 0:
        mu.unsafe_store(bid, param_vec.unsafe_load(o))
        o += 1
    for i in range(n_exog):
        beta.unsafe_store(n_exog * bid + i, param_vec.unsafe_load(o + i))
    o += n_exog
    for i in range(p):
        ar.unsafe_store(p * bid + i, param_vec.unsafe_load(o + i))
    o += p
    for i in range(q):
        ma.unsafe_store(q * bid + i, param_vec.unsafe_load(o + i))
    o += q
    for i in range(P):
        sar.unsafe_store(P * bid + i, param_vec.unsafe_load(o + i))
    o += P
    for i in range(Q):
        sma.unsafe_store(Q * bid + i, param_vec.unsafe_load(o + i))
    o += Q
    sigma2.unsafe_store(bid, param_vec.unsafe_load(o))


comptime PARAMS_TPB = 128


def _grid(batch_size: Int) -> Int:
    return (batch_size + PARAMS_TPB - 1) // PARAMS_TPB


def pack(
    ctx: DeviceContext,
    mut params: ARIMAParams,
    order: ARIMAOrder,
    batch_size: Int,
    mut param_vec: DeviceBuffer[DType.float32],
) raises:
    ctx.enqueue_function[pack_kernel](
        param_vec.unsafe_ptr(), params.mu.unsafe_ptr(), params.beta.unsafe_ptr(),
        params.ar.unsafe_ptr(), params.ma.unsafe_ptr(), params.sar.unsafe_ptr(),
        params.sma.unsafe_ptr(), params.sigma2.unsafe_ptr(), Int32(batch_size),
        Int32(order.p), Int32(order.q), Int32(order.P), Int32(order.Q), Int32(order.k),
        Int32(order.n_exog),
        grid_dim=(_grid(batch_size), 1, 1), block_dim=(PARAMS_TPB, 1, 1),
    )


def unpack(
    ctx: DeviceContext,
    mut params: ARIMAParams,
    order: ARIMAOrder,
    batch_size: Int,
    mut param_vec: DeviceBuffer[DType.float32],
) raises:
    ctx.enqueue_function[unpack_kernel](
        param_vec.unsafe_ptr(), params.mu.unsafe_ptr(), params.beta.unsafe_ptr(),
        params.ar.unsafe_ptr(), params.ma.unsafe_ptr(), params.sar.unsafe_ptr(),
        params.sma.unsafe_ptr(), params.sigma2.unsafe_ptr(), Int32(batch_size),
        Int32(order.p), Int32(order.q), Int32(order.P), Int32(order.Q), Int32(order.k),
        Int32(order.n_exog),
        grid_dim=(_grid(batch_size), 1, 1), block_dim=(PARAMS_TPB, 1, 1),
    )


# ---------------------------------------------------------------------------
# the same layout on the host (fixtures and oracles)
# ---------------------------------------------------------------------------


@fieldwise_init
struct ARIMAParamsHost(Movable, Copyable):
    var mu: List[Float32]
    var ar: List[Float32]
    var ma: List[Float32]
    var sar: List[Float32]
    var sma: List[Float32]
    var sigma2: List[Float32]


def pack_host(params: ARIMAParamsHost, order: ARIMAOrder, batch_size: Int) -> List[Float32]:
    """The checks' host packing, `n_exog = 0` ONLY: `ARIMAParamsHost` carries
    no `beta`, and every checks fixture has no exogenous regressors. The
    exog packing on the host is `arima/host/arima_oracle.mojo::_pack`."""
    var out = List[Float32]()
    for bid in range(batch_size):
        if order.k != 0:
            out.append(params.mu[bid])
        for i in range(order.p):
            out.append(params.ar[order.p * bid + i])
        for i in range(order.q):
            out.append(params.ma[order.q * bid + i])
        for i in range(order.P):
            out.append(params.sar[order.P * bid + i])
        for i in range(order.Q):
            out.append(params.sma[order.Q * bid + i])
        out.append(params.sigma2[bid])
    return out^


def unpack_host(x: List[Float32], order: ARIMAOrder, batch_size: Int) -> ARIMAParamsHost:
    """`pack_host`'s inverse, `n_exog = 0` ONLY (see `pack_host`)."""
    var N = order.complexity()
    var mu = List[Float32]()
    var ar = List[Float32]()
    var ma = List[Float32]()
    var sar = List[Float32]()
    var sma = List[Float32]()
    var sigma2 = List[Float32]()
    for bid in range(batch_size):
        var o = bid * N
        if order.k != 0:
            mu.append(x[o])
            o += 1
        for i in range(order.p):
            ar.append(x[o + i])
        o += order.p
        for i in range(order.q):
            ma.append(x[o + i])
        o += order.q
        for i in range(order.P):
            sar.append(x[o + i])
        o += order.P
        for i in range(order.Q):
            sma.append(x[o + i])
        o += order.Q
        sigma2.append(x[o])
    return ARIMAParamsHost(mu=mu^, ar=ar^, ma=ma^, sar=sar^, sma=sma^, sigma2=sigma2^)
