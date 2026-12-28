# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed GP requests and synchronous descriptor ABI; no Python execution.

All addresses borrow caller-owned storage for one synchronous call. Kernel
tables contain postfix nodes, not Python kernel objects. The all-member
requests borrow native Int address tables (one entry per class). Route 0
retains the existing host-list path, 1 the tuned pointer path, and 2 the
resident path; capability bits preserve the old pointer/OVR switches.
Seed halves are already admitted/masked at the public boundary. The ABI
does not change their modulo-2**64 semantics or numerical validation order.
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from std.memory.alloc import unsafe_alloc

comptime GP_NATIVE_ABI = "mojolearn.gp.native.v1"
comptime GP_MODE = 0
comptime GP_VENDOR = 1
comptime GP_CAPABILITIES = 2
comptime GP_CAP_OVR = 1
comptime GP_CAP_POINTER = 2
comptime GP_CAP_RESIDENT = 4
comptime GP_CAP_FIT = 8
comptime GP_CAP_COVARIANCE = 16
comptime GP_CAP_SAMPLE = 32
comptime GP_CAP_GRADIENT = 64
comptime GP_CAP_OPTIMIZE = 128
comptime GP_CAP_THETA = 256
comptime GP_CAP_PRIOR = 512  # GP_GPR_PRIOR (lane w708)
comptime GP_CAP_LAPLACE = 1024  # GP_GPC_LIKELIHOOD (lane w708) and GP_GPC_OPTIMIZE over it (lane w737)
comptime GP_CAP_KERNEL = 2048  # GP_KERNEL (lane w737)
comptime GP_ROUTE_LIST = 0
comptime GP_ROUTE_POINTER = 1
comptime GP_ROUTE_RESIDENT = 2
comptime GP_GPR_FIT = 3
comptime GP_GPR_QUERY = 4
comptime GP_GPR_COVARIANCE = 5
comptime GP_GPR_SAMPLE = 6
comptime GP_GPR_GRADIENT = 7
comptime GP_GPR_OPTIMIZE = 8
comptime GP_GPC_FIT = 9
comptime GP_GPC_FIT_ALL = 10
comptime GP_GPC_QUERY = 11
comptime GP_GPC_QUERY_ALL = 12
comptime GP_GPC_COMBINE = 13
comptime GP_THETA = 14
comptime GP_LEASE_OPEN = 15
comptime GP_LEASE_CLOSE = 16
# lane typed-core-L8 wave 4f: the Cholesky estimator's three entries (were the by-name `cholesky_factor`,
# `cholesky_solve`, `cholesky_profile_jitter` called with two Python lists; bindings/linalg_native_door.mojo).
comptime GP_CHOL_FACTOR = 17
comptime GP_CHOL_SOLVE = 18
comptime GP_CHOL_JITTER = 19
# lane XG-A, wave 7b (the GIL-window decision, option (a)): the two-phase factor and solve (appended; 0 .. 19
# unchanged). The by-name exports copied A (factor) and L, B (solve) with the GIL HELD and computed released;
# GP_CHOL_FACTOR / GP_CHOL_SOLVE make the copies inside the caller's release. The Cholesky door calls instead:
#   GP_CHOL_LOAD (GIL held)  a [first, second, handle out (one Int word)] p [target (GP_CHOL_FACTOR: first = A;
#                            GP_CHOL_SOLVE: first = L, second = B), rows, nrhs]: exactly the copies the target's
#                            one-call body makes, into a `GPCholLoaded` the image allocates; handle 0 when that
#                            body copies nothing (the device factor under CHOL_FAST_DEVIO reads A in place, as its
#                            export did, released); answers 0.
#   GP_CHOL_FACTOR_LOADED    GP_CHOL_FACTOR's request with a[0] the handle (not A): the factor over the copy.
#   GP_CHOL_SOLVE_LOADED     GP_CHOL_SOLVE's request with a[0] the handle (L and B copied), a[1] unread.
#   GP_CHOL_FREE             a [handle]: the copies and the handle released (0: nothing); answers 0.
comptime GP_CHOL_LOAD = 20
comptime GP_CHOL_FACTOR_LOADED = 21
comptime GP_CHOL_SOLVE_LOADED = 22
comptime GP_CHOL_FREE = 23
# lane w708:
#   GP_GPR_PRIOR             the regressor BEFORE a fit (GPRPriorRequest): a [source, dst, kernel's four], p [rows,
#                            features, nodes, scale_count, what, targets, samples, seed_low, seed_high]
#   GP_GPC_LIKELIHOOD        the classifier's Laplace likelihood of a kernel (GPCLikelihoodRequest): a [source, targets,
#                            free_flags, gradient, likelihoods, kernel's four, modes], p [rows, features, nodes,
#                            scale_count, max_iterations, members, want_gradient, resume]
comptime GP_GPR_PRIOR = 24
comptime GP_GPC_LIKELIHOOD = 25
# lane w737:
#   GP_KERNEL                a kernel's own values (GPKernelRequest): a [source, other, dst, gradient, free_flags, kernel's
#                            four], p [rows, other_rows, features, nodes, scale_count, what]
#   GP_GPC_OPTIMIZE          the classifier's optimizer (GPCOptimizeRequest): a [source, codes, columns, free_flags, bounds,
#                            values, kernel's four], p [rows, features, nodes, scale_count, max_iterations, members,
#                            restarts, seed_low, seed_high]
comptime GP_KERNEL = 26
comptime GP_GPC_OPTIMIZE = 27
comptime GP_NATIVE_COUNT = 28
#: What GP_KERNEL writes into `dst`
comptime GP_KERNEL_MATRIX = 0  # k(source, other), rows x other_rows; other 0: k(source, source)
comptime GP_KERNEL_DIAGONAL = 1  # k(x_i, x_i), rows values
#: What GP_GPR_PRIOR writes into `dst`
comptime GP_PRIOR_STD = 0         # rows x targets, sqrt(k(x, x))
comptime GP_PRIOR_COVARIANCE = 1  # rows x rows x targets, k(X, X) once per target
comptime GP_PRIOR_SAMPLE = 2      # rows x targets x samples, draws of N(0, k(X, X)), independent per target

@fieldwise_init
struct GPKernelView(Copyable, Movable):
    var kinds: Int
    var parameters: Int
    var lengths: Int
    var scales: Int
    var nodes: Int
    var scale_count: Int

@fieldwise_init
struct GPQueryResult(Copyable, Movable):
    var value: Int
    var finite: Int
    var range_status: Int


# THE REGRESSOR'S TARGETS (lane w708a): `outputs` T, the last fields of the six requests below, 1 when not given. With
# T >= 2 `targets` and `dual` are rows x T row-major float32, a mean is q x T, a standard deviation q x T, a covariance
# q x q x T, the draws q x T x samples, and `scales` the address of 2 T float32 words, the targets' standard deviations
# then their means (1 and 0 without normalize_y), read instead of `normalize`, `y_std`, `y_mean`. The likelihood, its
# gradient and the optimizer's objective are the sums over the targets.
struct GPRFitRequest(Copyable, Movable):
    var source: Int
    var targets: Int
    var factor: Int
    var dual: Int
    var scalars: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var alpha: Float64
    var pointer_route: Bool
    var outputs: Int

    def __init__(out self, source: Int, targets: Int, factor: Int, dual: Int, scalars: Int, rows: Int, features: Int,
                 var kernel: GPKernelView, alpha: Float64, pointer_route: Bool, outputs: Int = 1):
        self.source = source
        self.targets = targets
        self.factor = factor
        self.dual = dual
        self.scalars = scalars
        self.rows = rows
        self.features = features
        self.kernel = kernel^
        self.alpha = alpha
        self.pointer_route = pointer_route
        self.outputs = outputs

struct GPRQueryRequest(Copyable, Movable):
    var training: Int
    var factor: Int
    var dual: Int
    var source: Int
    var mean: Int
    var variance: Int
    var stddev: Int
    var clamped: Int
    var training_rows: Int
    var features: Int
    var rows: Int
    var kernel: GPKernelView
    var info: Int
    var want_std: Bool
    var normalize: Bool
    var y_std: Float64
    var y_mean: Float64
    var route: Int
    var lease: Int
    var fold_base: Int
    var fold_rows: Int
    var fold_index: Int
    var outputs: Int
    var scales: Int

    def __init__(out self, training: Int, factor: Int, dual: Int, source: Int, mean: Int, variance: Int, stddev: Int,
                 clamped: Int, training_rows: Int, features: Int, rows: Int, var kernel: GPKernelView, info: Int,
                 want_std: Bool, normalize: Bool, y_std: Float64, y_mean: Float64, route: Int, lease: Int,
                 fold_base: Int, fold_rows: Int, fold_index: Int, outputs: Int = 1, scales: Int = 0):
        self.training = training
        self.factor = factor
        self.dual = dual
        self.source = source
        self.mean = mean
        self.variance = variance
        self.stddev = stddev
        self.clamped = clamped
        self.training_rows = training_rows
        self.features = features
        self.rows = rows
        self.kernel = kernel^
        self.info = info
        self.want_std = want_std
        self.normalize = normalize
        self.y_std = y_std
        self.y_mean = y_mean
        self.route = route
        self.lease = lease
        self.fold_base = fold_base
        self.fold_rows = fold_rows
        self.fold_index = fold_index
        self.outputs = outputs
        self.scales = scales

struct GPRCovarianceRequest(Copyable, Movable):
    var training: Int
    var factor: Int
    var dual: Int
    var source: Int
    var mean: Int
    var covariance: Int
    var training_rows: Int
    var features: Int
    var rows: Int
    var kernel: GPKernelView
    var info: Int
    var normalize: Bool
    var y_std: Float64
    var y_mean: Float64
    var outputs: Int
    var scales: Int

    def __init__(out self, training: Int, factor: Int, dual: Int, source: Int, mean: Int, covariance: Int,
                 training_rows: Int, features: Int, rows: Int, var kernel: GPKernelView, info: Int, normalize: Bool,
                 y_std: Float64, y_mean: Float64, outputs: Int = 1, scales: Int = 0):
        self.training = training
        self.factor = factor
        self.dual = dual
        self.source = source
        self.mean = mean
        self.covariance = covariance
        self.training_rows = training_rows
        self.features = features
        self.rows = rows
        self.kernel = kernel^
        self.info = info
        self.normalize = normalize
        self.y_std = y_std
        self.y_mean = y_mean
        self.outputs = outputs
        self.scales = scales

struct GPRSampleRequest(Copyable, Movable):
    var training: Int
    var factor: Int
    var dual: Int
    var source: Int
    var dst: Int
    var training_rows: Int
    var features: Int
    var rows: Int
    var kernel: GPKernelView
    var info: Int
    var samples: Int
    var seed_low: Int
    var seed_high: Int
    var normalize: Bool
    var y_std: Float64
    var y_mean: Float64
    var outputs: Int
    var scales: Int

    def __init__(out self, training: Int, factor: Int, dual: Int, source: Int, dst: Int, training_rows: Int,
                 features: Int, rows: Int, var kernel: GPKernelView, info: Int, samples: Int, seed_low: Int,
                 seed_high: Int, normalize: Bool, y_std: Float64, y_mean: Float64, outputs: Int = 1, scales: Int = 0):
        self.training = training
        self.factor = factor
        self.dual = dual
        self.source = source
        self.dst = dst
        self.training_rows = training_rows
        self.features = features
        self.rows = rows
        self.kernel = kernel^
        self.info = info
        self.samples = samples
        self.seed_low = seed_low
        self.seed_high = seed_high
        self.normalize = normalize
        self.y_std = y_std
        self.y_mean = y_mean
        self.outputs = outputs
        self.scales = scales

struct GPRGradientRequest(Copyable, Movable):
    var source: Int
    var targets: Int
    var free_flags: Int
    var gradient: Int
    var scalars: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var alpha: Float64
    var outputs: Int

    def __init__(out self, source: Int, targets: Int, free_flags: Int, gradient: Int, scalars: Int, rows: Int,
                 features: Int, var kernel: GPKernelView, alpha: Float64, outputs: Int = 1):
        self.source = source
        self.targets = targets
        self.free_flags = free_flags
        self.gradient = gradient
        self.scalars = scalars
        self.rows = rows
        self.features = features
        self.kernel = kernel^
        self.alpha = alpha
        self.outputs = outputs

struct GPROptimizeRequest(Copyable, Movable):
    var source: Int
    var targets: Int
    var free_flags: Int
    var bounds: Int
    var theta: Int
    var values: Int
    var runs: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var alpha: Float64
    var restarts: Int
    var seed_low: Int
    var seed_high: Int
    var outputs: Int

    def __init__(out self, source: Int, targets: Int, free_flags: Int, bounds: Int, theta: Int, values: Int, runs: Int,
                 rows: Int, features: Int, var kernel: GPKernelView, alpha: Float64, restarts: Int, seed_low: Int,
                 seed_high: Int, outputs: Int = 1):
        self.source = source
        self.targets = targets
        self.free_flags = free_flags
        self.bounds = bounds
        self.theta = theta
        self.values = values
        self.runs = runs
        self.rows = rows
        self.features = features
        self.kernel = kernel^
        self.alpha = alpha
        self.restarts = restarts
        self.seed_low = seed_low
        self.seed_high = seed_high
        self.outputs = outputs

@fieldwise_init
struct GPCFitRequest(Copyable, Movable):
    var source: Int
    var targets: Int
    var factor: Int
    var pi: Int
    var wsr: Int
    var scalars: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var max_iterations: Int
    var coded_targets: Bool
    var column: Int
    var target_output: Int

@fieldwise_init
struct GPCFitAllRequest(Copyable, Movable):
    var source: Int
    var codes: Int
    var columns: Int
    var targets: Int
    var factors: Int
    var pis: Int
    var wsrs: Int
    var scalars: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var max_iterations: Int
    var members: Int

@fieldwise_init
struct GPCQueryRequest(Copyable, Movable):
    var training: Int
    var targets: Int
    var pi: Int
    var wsr: Int
    var factor: Int
    var source: Int
    var mean: Int
    var variance: Int
    var probability: Int
    var training_rows: Int
    var features: Int
    var rows: Int
    var kernel: GPKernelView
    var want_probability: Bool
    var output_kind: Int
    var dst: Int

@fieldwise_init
struct GPCQueryAllRequest(Copyable, Movable):
    var training: Int
    var source: Int
    var dst: Int
    var targets: Int
    var pis: Int
    var wsrs: Int
    var factors: Int
    var training_rows: Int
    var features: Int
    var rows: Int
    var kernel: GPKernelView
    var output_kind: Int
    var members: Int
    var lease: Int
    var fold_base: Int
    var fold_rows: Int
    var fold_index: Int

@fieldwise_init
struct GPCCombineRequest(Copyable, Movable):
    """`members` class columns (the addresses at `columns`) into `rows` normalized rows and codes (one-vs-rest). With
    `probabilities` 0 (lane w849) the one-vs-one vote: `columns` is the address of the `members` binary fits' own
    probabilities, members x rows x 2 float64, and only `codes` is written."""
    var columns: Int
    var probabilities: Int
    var codes: Int
    var rows: Int
    var members: Int

@fieldwise_init
struct GPThetaRequest(Copyable, Movable):
    var source: Int
    var dst: Int
    var count: Int

@fieldwise_init
struct GPRPriorRequest(Copyable, Movable):
    """GP_GPR_PRIOR (lane w708): `what` (GP_PRIOR_*) of the zero-mean prior of `kernel` at the `rows` x `features`
    float32 rows of `source` (GP_PRIOR_STD reads it only for a kernel whose diagonal varies with the row), for
    `targets` targets, into the float32 `dst` of the extents beside GP_PRIOR_*. `samples` and the seed are read by
    GP_PRIOR_SAMPLE only."""
    var source: Int
    var dst: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var what: Int
    var targets: Int
    var samples: Int
    var seed_low: Int
    var seed_high: Int

@fieldwise_init
struct GPKernelRequest(Copyable, Movable):
    """GP_KERNEL (lane w737): `what` (GP_KERNEL_*) of `kernel` at the `rows` x `features` float32 rows of `source`,
    float32 into `dst`. The matrix is against the `other_rows` rows of `other`, or with `other` 0 against `source`
    itself (scikit-learn's Y=None: a WhiteKernel's noise on the diagonal). `gradient` (0: none; the matrix with `other`
    0 only) receives rows x rows x F float32, the derivative of every cell in the log of each of the F free
    hyperparameters, F on the last axis; `free_flags` one int32 per node (gp_grad_items.mojo A NODE'S FREE FLAG)."""
    var source: Int
    var other: Int
    var dst: Int
    var gradient: Int
    var free_flags: Int
    var rows: Int
    var other_rows: Int
    var features: Int
    var kernel: GPKernelView
    var what: Int

@fieldwise_init
struct GPCLikelihoodRequest(Copyable, Movable):
    """GP_GPC_LIKELIHOOD (lane w708): the Laplace approximation's log marginal likelihood of `kernel` for each of
    `members` binary problems on the `rows` x `features` float32 rows of `source`: `targets` holds members x rows
    float32 words, each 0 or 1; `likelihoods` receives `members` float64. With `want_gradient` (one member only)
    `gradient` receives the derivative in each free hyperparameter's log (float64, `free_flags` one int32 per kernel
    node, postfix order). `modes` (0: none; lane w708a, warm_start) holds members x rows float32 latent values: each
    problem's search leaves its mode there and, with `resume`, starts from the one it finds there instead of zero.
    `max_iterations` is the fits' iteration word (gpc_common.mojo): negative, a second search follows the first."""
    var source: Int
    var targets: Int
    var free_flags: Int
    var gradient: Int
    var likelihoods: Int
    var modes: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var max_iterations: Int
    var members: Int
    var want_gradient: Bool
    var resume: Bool

@fieldwise_init
struct GPCOptimizeRequest(Copyable, Movable):
    """GP_GPC_OPTIMIZE (lane w737): the free hyperparameters of `kernel` at which each binary problem's Laplace likelihood
    is greatest, `restarts` + 1 runs a problem. Problem c, one of `members`, separates the rows whose int32 class code in
    `codes` is the Int columns[c] from the rest. `free_flags` one int32 per kernel node; `bounds` (low, high) float32 per
    free hyperparameter; `values` receives members x F float64, the values in theta's order. `max_iterations` is the
    fits' iteration word (gpc_common.mojo): negative, each mode search starts from the last one's."""
    var source: Int
    var codes: Int
    var columns: Int
    var free_flags: Int
    var bounds: Int
    var values: Int
    var rows: Int
    var features: Int
    var kernel: GPKernelView
    var max_iterations: Int
    var members: Int
    var restarts: Int
    var seed_low: Int
    var seed_high: Int

@fieldwise_init
struct GPCholFactorRequest(Copyable, Movable):
    """`A + jitter I = L L^T`: `source` n * n float32 read, `factor` n * n
    float32 written, `scalars` 4 float64 written (info, nb, logdet, jitter).
    `jitter` crosses unclamped (the pin refuses an unpinned value by name)."""
    var source: Int
    var factor: Int
    var scalars: Int
    var rows: Int
    var jitter: Float64

@fieldwise_init
struct GPCholSolveRequest(Copyable, Movable):
    """`A X = B` from a factor: `factor` n * n, `source` n * nrhs read, `dst`
    n * nrhs written (float32). `info` is passed through so the refusal to
    solve against a failed factor fires by name."""
    var factor: Int
    var source: Int
    var dst: Int
    var rows: Int
    var nrhs: Int
    var info: Int
    var nb: Int
    var logdet: Float64
    var jitter: Float64

@fieldwise_init
struct GPCholLoadRequest(Copyable, Movable):
    """GP_CHOL_LOAD (lane XG-A, wave 7b): `target` GP_CHOL_FACTOR (`first` = A, n * n) or GP_CHOL_SOLVE (`first`
    = L, n * n; `second` = B, n * nrhs); the copies the target's one-call body makes."""
    var target: Int
    var first: Int
    var second: Int
    var rows: Int
    var nrhs: Int


struct GPCholLoaded(Movable):
    """The copies of one two-phase Cholesky call (GP_CHOL_LOAD): A (factor) or L and B (solve), float32."""
    var first: List[Float32]
    var second: List[Float32]

    def __init__(out self, var first: List[Float32], var second: List[Float32]):
        self.first = first^
        self.second = second^


comptime GPCholLoadedPtr = MutPointer[GPCholLoaded, MutUntrackedOrigin]


def gp_chol_loaded_keep(var loaded: GPCholLoaded) -> Int:
    """GP_CHOL_LOAD's last step: the copies moved into a handle the image allocates; its address."""
    var slot = unsafe_alloc[GPCholLoaded](1)
    slot.unsafe_write(loaded^)
    return Int(slot)


def gp_chol_loaded_at(handle: Int) raises -> GPCholLoadedPtr:
    """GP_CHOL_FACTOR_LOADED / GP_CHOL_SOLVE_LOADED: the handle GP_CHOL_LOAD wrote (refused when null)."""
    if handle == 0:
        raise Error("GP native ABI: null Cholesky load handle")
    return GPCholLoadedPtr(unsafe_from_address=handle)


def gp_chol_loaded_free(handle: Int):
    """GP_CHOL_FREE: the copies and the handle released (0: nothing)."""
    if handle == 0:
        return
    var slot = GPCholLoadedPtr(unsafe_from_address=handle)
    slot.unsafe_deinit_pointee()
    slot.unsafe_free()


trait GPNativeKernels:
    @staticmethod
    def mode() raises -> Int: ...
    @staticmethod
    def vendor() raises -> Int: ...
    @staticmethod
    def capabilities() raises -> Int: ...
    @staticmethod
    def lease_open() raises -> Int: ...
    @staticmethod
    def lease_close(lease: Int) raises: ...
    @staticmethod
    def gpr_fit(request: GPRFitRequest) raises -> Int: ...
    @staticmethod
    def gpr_query(request: GPRQueryRequest) raises -> GPQueryResult: ...
    @staticmethod
    def gpr_covariance(request: GPRCovarianceRequest) raises -> Int: ...
    @staticmethod
    def gpr_sample(request: GPRSampleRequest) raises -> Int: ...
    @staticmethod
    def gpr_gradient(request: GPRGradientRequest) raises -> Int: ...
    @staticmethod
    def gpr_optimize(request: GPROptimizeRequest) raises -> Int: ...
    @staticmethod
    def gpc_fit(request: GPCFitRequest) raises -> Int: ...
    @staticmethod
    def gpc_fit_all(request: GPCFitAllRequest) raises -> Int: ...
    @staticmethod
    def gpc_query(request: GPCQueryRequest) raises -> Int: ...
    @staticmethod
    def gpc_query_all(request: GPCQueryAllRequest) raises -> GPQueryResult: ...
    @staticmethod
    def gpc_combine(request: GPCCombineRequest) raises -> Int: ...
    @staticmethod
    def theta(request: GPThetaRequest) raises -> Int: ...
    @staticmethod
    def gpr_prior(request: GPRPriorRequest) raises -> Int: ...
    @staticmethod
    def gpc_likelihood(request: GPCLikelihoodRequest) raises -> Int: ...
    @staticmethod
    def gpc_optimize(request: GPCOptimizeRequest) raises -> Int: ...
    @staticmethod
    def kernel_values(request: GPKernelRequest) raises -> Int: ...
    @staticmethod
    def chol_factor(request: GPCholFactorRequest) raises -> Int: ...
    @staticmethod
    def chol_solve(request: GPCholSolveRequest) raises -> Int: ...
    @staticmethod
    def chol_jitter() raises -> Float64: ...
    # lane XG-A, wave 7b: the two-phase factor and solve (GP_CHOL_LOAD, GP_CHOL_FACTOR_LOADED, GP_CHOL_SOLVE_LOADED).
    @staticmethod
    def chol_load(request: GPCholLoadRequest) raises -> Int: ...
    @staticmethod
    def chol_factor_loaded(handle: Int, request: GPCholFactorRequest) raises -> Int: ...
    @staticmethod
    def chol_solve_loaded(handle: Int, request: GPCholSolveRequest) raises -> Int: ...

def gp_native_dispatch[K: GPNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("GP native ABI: missing result span")
        var value = 0
        if operation >= GP_MODE and operation <= GP_CAPABILITIES:
            if na != 0 or np != 0 or nf != 0:
                raise Error("GP native ABI: metadata takes no arguments")
            if operation == GP_MODE:
                value = K.mode()
            elif operation == GP_VENDOR:
                value = K.vendor()
            else:
                value = K.capabilities()
        elif operation == GP_GPR_FIT:
            if na != 9 or np != 6 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: gpr_fit requires 9 addresses, 6 integers and 1 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var kernel = GPKernelView(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPRFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, f[unsafe_offset=0], p[unsafe_offset=4] != 0, p[unsafe_offset=5])
            value = K.gpr_fit(request)
        elif operation == GP_GPR_QUERY:
            if na != 14 or np != 14 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: gpr_query requires 14 addresses, 14 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            if a[unsafe_offset=12] == 0:
                raise Error("GP native ABI: missing query status span")
            var kernel = GPKernelView(a[unsafe_offset=8], a[unsafe_offset=9], a[unsafe_offset=10], a[unsafe_offset=11], p[unsafe_offset=3], p[unsafe_offset=4])
            var request = GPRQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], kernel^, p[unsafe_offset=5], p[unsafe_offset=6] != 0, p[unsafe_offset=7] != 0, f[unsafe_offset=0], f[unsafe_offset=1], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10], p[unsafe_offset=11], p[unsafe_offset=12], p[unsafe_offset=13], a[unsafe_offset=13])
            var answer = K.gpr_query(request)
            var words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=12])
            words[unsafe_offset=0] = answer.finite
            words[unsafe_offset=1] = answer.range_status
            value = answer.value
        elif operation == GP_GPR_COVARIANCE:
            if na != 11 or np != 8 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: gpr_covariance requires 11 addresses, 8 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var kernel = GPKernelView(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], p[unsafe_offset=3], p[unsafe_offset=4])
            var request = GPRCovarianceRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], kernel^, p[unsafe_offset=5], p[unsafe_offset=6] != 0, f[unsafe_offset=0], f[unsafe_offset=1], p[unsafe_offset=7], a[unsafe_offset=10])
            value = K.gpr_covariance(request)
        elif operation == GP_GPR_SAMPLE:
            if na != 10 or np != 11 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: gpr_sample requires 10 addresses, 11 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var kernel = GPKernelView(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=3], p[unsafe_offset=4])
            var request = GPRSampleRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], kernel^, p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9] != 0, f[unsafe_offset=0], f[unsafe_offset=1], p[unsafe_offset=10], a[unsafe_offset=9])
            value = K.gpr_sample(request)
        elif operation == GP_GPR_GRADIENT:
            if na != 9 or np != 5 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: gpr_gradient requires 9 addresses, 5 integers and 1 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var kernel = GPKernelView(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPRGradientRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, f[unsafe_offset=0], p[unsafe_offset=4])
            value = K.gpr_gradient(request)
        elif operation == GP_GPR_OPTIMIZE:
            if na != 11 or np != 8 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: gpr_optimize requires 11 addresses, 8 integers and 1 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var kernel = GPKernelView(a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], a[unsafe_offset=10], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPROptimizeRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, f[unsafe_offset=0], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7])
            value = K.gpr_optimize(request)
        elif operation == GP_GPC_FIT:
            if na != 11 or np != 7 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_fit requires 11 addresses, 7 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPCFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, p[unsafe_offset=4], p[unsafe_offset=5] != 0, p[unsafe_offset=6], a[unsafe_offset=10])
            value = K.gpc_fit(request)
        elif operation == GP_GPC_FIT_ALL:
            if na != 12 or np != 6 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_fit_all requires 12 addresses, 6 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=8], a[unsafe_offset=9], a[unsafe_offset=10], a[unsafe_offset=11], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPCFitAllRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, p[unsafe_offset=4], p[unsafe_offset=5])
            value = K.gpc_fit_all(request)
        elif operation == GP_GPC_QUERY:
            if na != 14 or np != 7 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_query requires 14 addresses, 7 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=9], a[unsafe_offset=10], a[unsafe_offset=11], a[unsafe_offset=12], p[unsafe_offset=3], p[unsafe_offset=4])
            var request = GPCQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], kernel^, p[unsafe_offset=5] != 0, p[unsafe_offset=6], a[unsafe_offset=13])
            value = K.gpc_query(request)
        elif operation == GP_GPC_QUERY_ALL:
            if na != 12 or np != 11 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_query_all requires 12 addresses, 11 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            if a[unsafe_offset=11] == 0:
                raise Error("GP native ABI: missing query status span")
            var kernel = GPKernelView(a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], a[unsafe_offset=10], p[unsafe_offset=3], p[unsafe_offset=4])
            var request = GPCQueryAllRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], kernel^, p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10])
            var answer = K.gpc_query_all(request)
            var words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=11])
            words[unsafe_offset=0] = answer.finite
            words[unsafe_offset=1] = answer.range_status
            value = answer.value
        elif operation == GP_GPC_COMBINE:
            if na != 3 or np != 2 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_combine requires 3 addresses, 2 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = GPCCombineRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1])
            value = K.gpc_combine(request)
        elif operation == GP_THETA:
            if na != 2 or np != 1 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: theta requires 2 addresses, 1 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = GPThetaRequest(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0])
            value = K.theta(request)
        elif operation == GP_GPR_PRIOR:
            if na != 6 or np != 9 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpr_prior requires 6 addresses, 9 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPRPriorRequest(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8])
            value = K.gpr_prior(request)
        elif operation == GP_GPC_LIKELIHOOD:
            if na != 10 or np != 8 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_likelihood requires 10 addresses, 8 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=2], p[unsafe_offset=3])
            var request = GPCLikelihoodRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=9], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, p[unsafe_offset=4], p[unsafe_offset=5],
                                               p[unsafe_offset=6] != 0, p[unsafe_offset=7] != 0)
            value = K.gpc_likelihood(request)
        elif operation == GP_KERNEL:
            if na != 9 or np != 6 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: kernel_values requires 9 addresses, 6 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=3], p[unsafe_offset=4])
            var request = GPKernelRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], kernel^, p[unsafe_offset=5])
            value = K.kernel_values(request)
        elif operation == GP_GPC_OPTIMIZE:
            if na != 10 or np != 9 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: gpc_optimize requires 10 addresses, 9 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var kernel = GPKernelView(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], p[unsafe_offset=2], p[unsafe_offset=3])
            value = K.gpc_optimize(GPCOptimizeRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], kernel^, p[unsafe_offset=4], p[unsafe_offset=5],
                                                      p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8]))
        elif operation == GP_CHOL_FACTOR:
            if na != 3 or np != 1 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: chol_factor requires 3 addresses, 1 integers and 1 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.chol_factor(GPCholFactorRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], f[unsafe_offset=0]))
        elif operation == GP_CHOL_SOLVE:
            if na != 3 or np != 4 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: chol_solve requires 3 addresses, 4 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.chol_solve(GPCholSolveRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], f[unsafe_offset=0], f[unsafe_offset=1]))
        elif operation == GP_CHOL_LOAD:
            # lane XG-A, wave 7b: the target's copies, made with the caller's GIL held, into a handle.
            if na != 3 or np != 3 or nf != 0 or aa == 0 or pp == 0:
                raise Error("GP native ABI: chol_load requires 3 addresses, 3 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            if a[unsafe_offset=2] == 0:
                raise Error("GP native ABI: missing chol_load handle word")
            if p[unsafe_offset=0] != GP_CHOL_FACTOR and p[unsafe_offset=0] != GP_CHOL_SOLVE:
                raise Error("GP native ABI: chol_load target must be the factor or the solve")
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2])[] = K.chol_load(
                GPCholLoadRequest(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=2]))
        elif operation == GP_CHOL_FACTOR_LOADED:
            if na != 3 or np != 1 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: chol_factor requires 3 addresses, 1 integers and 1 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.chol_factor_loaded(a[unsafe_offset=0], GPCholFactorRequest(0, a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], f[unsafe_offset=0]))
        elif operation == GP_CHOL_SOLVE_LOADED:
            if na != 3 or np != 4 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("GP native ABI: chol_solve requires 3 addresses, 4 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.chol_solve_loaded(a[unsafe_offset=0], GPCholSolveRequest(0, 0, a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], f[unsafe_offset=0], f[unsafe_offset=1]))
        elif operation == GP_CHOL_FREE:
            if na != 1 or np != 0 or nf != 0 or aa == 0:
                raise Error("GP native ABI: chol_free requires 1 address")
            gp_chol_loaded_free(Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=0])
        elif operation == GP_CHOL_JITTER:
            # The pinned ridge, written as one float64 to the caller's word (the result span is an Int).
            if na != 1 or np != 0 or nf != 0 or aa == 0:
                raise Error("GP native ABI: chol_jitter requires 1 address")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            if a[unsafe_offset=0] == 0:
                raise Error("GP native ABI: missing jitter word")
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=0])[] = K.chol_jitter()
        elif operation == GP_LEASE_OPEN:
            if na != 0 or np != 0 or nf != 0:
                raise Error("GP native ABI: lease open takes no arguments")
            value = K.lease_open()
        elif operation == GP_LEASE_CLOSE:
            if na != 0 or np != 1 or nf != 0 or pp == 0:
                raise Error("GP native ABI: lease close requires one integer")
            K.lease_close(Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)[])
        else:
            raise Error("GP native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

@fieldwise_init
struct GPDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def gpr_fit(self, r: GPRFitRequest) raises -> Int:
        var a: Array[Int, 9] = [r.source, r.targets, r.factor, r.dual, r.scalars, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 6] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, Int(r.pointer_route), r.outputs]
        var f: Array[Float64, 1] = [r.alpha]
        return native_descriptor_call_fixed(self.entry, GP_GPR_FIT, a, p, f)

    def gpr_query(self, r: GPRQueryRequest) raises -> GPQueryResult:
        var words = List[Int](length=2, fill=0)
        var a: Array[Int, 14] = [r.training, r.factor, r.dual, r.source, r.mean, r.variance, r.stddev, r.clamped, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, Int(words.unsafe_ptr()), r.scales]
        var p: Array[Int, 14] = [r.training_rows, r.features, r.rows, r.kernel.nodes, r.kernel.scale_count, r.info, Int(r.want_std), Int(r.normalize), r.route, r.lease, r.fold_base, r.fold_rows, r.fold_index, r.outputs]
        var f: Array[Float64, 2] = [r.y_std, r.y_mean]
        try:
            var value = native_descriptor_call_fixed(self.entry, GP_GPR_QUERY, a, p, f)
            return GPQueryResult(value, words[0], words[1])
        finally:
            _ = words

    def gpr_covariance(self, r: GPRCovarianceRequest) raises -> Int:
        var a: Array[Int, 11] = [r.training, r.factor, r.dual, r.source, r.mean, r.covariance, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, r.scales]
        var p: Array[Int, 8] = [r.training_rows, r.features, r.rows, r.kernel.nodes, r.kernel.scale_count, r.info, Int(r.normalize), r.outputs]
        var f: Array[Float64, 2] = [r.y_std, r.y_mean]
        return native_descriptor_call_fixed(self.entry, GP_GPR_COVARIANCE, a, p, f)

    def gpr_sample(self, r: GPRSampleRequest) raises -> Int:
        var a: Array[Int, 10] = [r.training, r.factor, r.dual, r.source, r.dst, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, r.scales]
        var p: Array[Int, 11] = [r.training_rows, r.features, r.rows, r.kernel.nodes, r.kernel.scale_count, r.info, r.samples, r.seed_low, r.seed_high, Int(r.normalize), r.outputs]
        var f: Array[Float64, 2] = [r.y_std, r.y_mean]
        return native_descriptor_call_fixed(self.entry, GP_GPR_SAMPLE, a, p, f)

    def gpr_gradient(self, r: GPRGradientRequest) raises -> Int:
        var a: Array[Int, 9] = [r.source, r.targets, r.free_flags, r.gradient, r.scalars, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 5] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.outputs]
        var f: Array[Float64, 1] = [r.alpha]
        return native_descriptor_call_fixed(self.entry, GP_GPR_GRADIENT, a, p, f)

    def gpr_optimize(self, r: GPROptimizeRequest) raises -> Int:
        var a: Array[Int, 11] = [r.source, r.targets, r.free_flags, r.bounds, r.theta, r.values, r.runs, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 8] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.restarts, r.seed_low, r.seed_high, r.outputs]
        var f: Array[Float64, 1] = [r.alpha]
        return native_descriptor_call_fixed(self.entry, GP_GPR_OPTIMIZE, a, p, f)

    def gpc_fit(self, r: GPCFitRequest) raises -> Int:
        var a: Array[Int, 11] = [r.source, r.targets, r.factor, r.pi, r.wsr, r.scalars, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, r.target_output]
        var p: Array[Int, 7] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.max_iterations, Int(r.coded_targets), r.column]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPC_FIT, a, p, f)

    def gpc_fit_all(self, r: GPCFitAllRequest) raises -> Int:
        var a: Array[Int, 12] = [r.source, r.codes, r.columns, r.targets, r.factors, r.pis, r.wsrs, r.scalars, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 6] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.max_iterations, r.members]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPC_FIT_ALL, a, p, f)

    def gpc_query(self, r: GPCQueryRequest) raises -> Int:
        var a: Array[Int, 14] = [r.training, r.targets, r.pi, r.wsr, r.factor, r.source, r.mean, r.variance, r.probability, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, r.dst]
        var p: Array[Int, 7] = [r.training_rows, r.features, r.rows, r.kernel.nodes, r.kernel.scale_count, Int(r.want_probability), r.output_kind]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPC_QUERY, a, p, f)

    def gpc_query_all(self, r: GPCQueryAllRequest) raises -> GPQueryResult:
        var words = List[Int](length=2, fill=0)
        var a: Array[Int, 12] = [r.training, r.source, r.dst, r.targets, r.pis, r.wsrs, r.factors, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, Int(words.unsafe_ptr())]
        var p: Array[Int, 11] = [r.training_rows, r.features, r.rows, r.kernel.nodes, r.kernel.scale_count, r.output_kind, r.members, r.lease, r.fold_base, r.fold_rows, r.fold_index]
        var f: Array[Float64, 0] = []
        try:
            var value = native_descriptor_call_fixed(self.entry, GP_GPC_QUERY_ALL, a, p, f)
            return GPQueryResult(value, words[0], words[1])
        finally:
            _ = words

    def gpc_combine(self, r: GPCCombineRequest) raises -> Int:
        var a: Array[Int, 3] = [r.columns, r.probabilities, r.codes]
        var p: Array[Int, 2] = [r.rows, r.members]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPC_COMBINE, a, p, f)

    def theta(self, r: GPThetaRequest) raises -> Int:
        var a: Array[Int, 2] = [r.source, r.dst]
        var p: Array[Int, 1] = [r.count]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_THETA, a, p, f)

    def chol_factor(self, r: GPCholFactorRequest) raises -> Int:
        var a: Array[Int, 3] = [r.source, r.factor, r.scalars]
        var p: Array[Int, 1] = [r.rows]
        var f: Array[Float64, 1] = [r.jitter]
        return native_descriptor_call_fixed(self.entry, GP_CHOL_FACTOR, a, p, f)

    def chol_solve(self, r: GPCholSolveRequest) raises -> Int:
        var a: Array[Int, 3] = [r.factor, r.source, r.dst]
        var p: Array[Int, 4] = [r.rows, r.nrhs, r.info, r.nb]
        var f: Array[Float64, 2] = [r.logdet, r.jitter]
        return native_descriptor_call_fixed(self.entry, GP_CHOL_SOLVE, a, p, f)

    def chol_load(self, r: GPCholLoadRequest) raises -> Int:
        """GP_CHOL_LOAD (lane XG-A, wave 7b), called with the GIL held: the handle (0: the target copies
        nothing). The caller owes one `chol_free` per nonzero handle."""
        var handle: Array[Int, 1] = [0]
        var a: Array[Int, 3] = [r.first, r.second, Int(handle.unsafe_ptr())]
        var p: Array[Int, 3] = [r.target, r.rows, r.nrhs]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, GP_CHOL_LOAD, a, p, f)
        var word = handle[0]
        _ = handle
        return word

    def chol_factor_loaded(self, handle: Int, r: GPCholFactorRequest) raises -> Int:
        """GP_CHOL_FACTOR_LOADED: `chol_factor` over the handle's copy of A (`r.source` unread)."""
        var a: Array[Int, 3] = [handle, r.factor, r.scalars]
        var p: Array[Int, 1] = [r.rows]
        var f: Array[Float64, 1] = [r.jitter]
        return native_descriptor_call_fixed(self.entry, GP_CHOL_FACTOR_LOADED, a, p, f)

    def chol_solve_loaded(self, handle: Int, r: GPCholSolveRequest) raises -> Int:
        """GP_CHOL_SOLVE_LOADED: `chol_solve` over the handle's copies of L and B (`r.factor`, `r.source`
        unread)."""
        var a: Array[Int, 3] = [handle, 0, r.dst]
        var p: Array[Int, 4] = [r.rows, r.nrhs, r.info, r.nb]
        var f: Array[Float64, 2] = [r.logdet, r.jitter]
        return native_descriptor_call_fixed(self.entry, GP_CHOL_SOLVE_LOADED, a, p, f)

    def chol_free(self, handle: Int) raises:
        """GP_CHOL_FREE: the handle `chol_load` answered, released."""
        var a: Array[Int, 1] = [handle]
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, GP_CHOL_FREE, a, p, f)

    def chol_jitter(self) raises -> Float64:
        var word = List[Float64](length=1, fill=0.0)
        var a: Array[Int, 1] = [Int(word.unsafe_ptr())]
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        try:
            _ = native_descriptor_call_fixed(self.entry, GP_CHOL_JITTER, a, p, f)
            return word[0]
        finally:
            _ = word

    def gpr_prior(self, r: GPRPriorRequest) raises -> Int:
        var a: Array[Int, 6] = [r.source, r.dst, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 9] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.what, r.targets, r.samples, r.seed_low, r.seed_high]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPR_PRIOR, a, p, f)

    def gpc_likelihood(self, r: GPCLikelihoodRequest) raises -> Int:
        var a: Array[Int, 10] = [r.source, r.targets, r.free_flags, r.gradient, r.likelihoods, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales, r.modes]
        var p: Array[Int, 8] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.max_iterations, r.members, Int(r.want_gradient), Int(r.resume)]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPC_LIKELIHOOD, a, p, f)

    def gpc_optimize(self, r: GPCOptimizeRequest) raises -> Int:
        var a: Array[Int, 10] = [r.source, r.codes, r.columns, r.free_flags, r.bounds, r.values, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 9] = [r.rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.max_iterations, r.members, r.restarts, r.seed_low, r.seed_high]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_GPC_OPTIMIZE, a, p, f)

    def kernel_values(self, r: GPKernelRequest) raises -> Int:
        var a: Array[Int, 9] = [r.source, r.other, r.dst, r.gradient, r.free_flags, r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales]
        var p: Array[Int, 6] = [r.rows, r.other_rows, r.features, r.kernel.nodes, r.kernel.scale_count, r.what]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, GP_KERNEL, a, p, f)

    def lease_open(self) raises -> Int:
        return self.metadata(GP_LEASE_OPEN)

    def lease_close(self, lease: Int) raises:
        var a: Array[Int, 0] = []
        var p: Array[Int, 1] = [lease]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, GP_LEASE_CLOSE, a, p, f)
