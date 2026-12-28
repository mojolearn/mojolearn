# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelPCA native eigen requests and owning-image metadata."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

comptime KPCA_NATIVE_ABI = "mojolearn.kpca.native.v1"
comptime KPCA_NATIVE_COUNT = 5
comptime KPCA_MODE = 0
comptime KPCA_VENDOR = 1
comptime KPCA_CAPABILITIES = 2
comptime KPCA_EIGEN = 3
#: lane w749a: the eigensolve by a NAMED solver (eigen_solver='arpack' / 'randomized'); KPCA_EIGEN stays the 'auto'
#: and 'dense' operation, unchanged
comptime KPCA_EIGEN_SOLVER = 4
#: eigen_solver's codes (core/schema/xneighbors.json, KernelPCA's word 3)
comptime KPCA_SOLVER_DENSE = 0
comptime KPCA_SOLVER_AUTO = 1
comptime KPCA_SOLVER_ARPACK = 2
comptime KPCA_SOLVER_RANDOMIZED = 3
comptime KPCA_CAP_EIGEN = 1
comptime KPCA_CAP_NEIGHBORS = 2
comptime KPCA_CAP_RESIDENT = 4


@fieldwise_init
struct KPCAEigenRequest(Copyable, Movable):
    var centered: Int
    var source: Int
    var values: Int
    var vectors: Int
    var columns: Int
    var total: Int
    var resident: Bool
    var rows: Int
    var features: Int
    var requested: Int
    var lanczos: Bool
    var remove_zero: Bool
    var gamma: Float64


@fieldwise_init
struct KPCASolverRequest(Copyable, Movable):
    """The centered kernel's top eigenpairs by a named solver (lane w749a). `solver`: KPCA_SOLVER_ARPACK (the
    restarted Lanczos; it raises when it does not converge, it never answers from another solver) or
    KPCA_SOLVER_RANDOMIZED (the randomized range finder: `iterations` power iterations, `seed` its draws).
    `max_iter` (0: None) and `tol` are the Lanczos iteration's, as eigsh's."""
    var centered: Int
    var values: Int
    var vectors: Int
    var rows: Int
    var requested: Int
    var solver: Int
    var iterations: Int
    var seed: Int
    var remove_zero: Bool
    var max_iter: Int
    var tol: Float64


trait KPCANativeKernels:
    @staticmethod
    def mode() -> Int: ...
    @staticmethod
    def vendor() -> Int: ...
    @staticmethod
    def capabilities() -> Int: ...
    @staticmethod
    def eigen(request: KPCAEigenRequest) raises -> Int: ...
    @staticmethod
    def eigen_solver(request: KPCASolverRequest) raises -> Int: ...


def kpca_native_dispatch[K: KPCANativeKernels](operation: Int, aa: Int, na: Int,
    pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("KernelPCA native ABI: missing result span")
        var value = 0
        if operation >= KPCA_MODE and operation <= KPCA_CAPABILITIES:
            if na != 0 or np != 0 or nf != 0:
                raise Error("KernelPCA native ABI: metadata takes no arguments")
            if operation == KPCA_MODE:
                value = K.mode()
            elif operation == KPCA_VENDOR:
                value = K.vendor()
            else:
                value = K.capabilities()
        elif operation == KPCA_EIGEN:
            if na != 6 or np != 6 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("KernelPCA native ABI: eigen requires 6 addresses, 6 integers and one scalar")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.eigen(KPCAEigenRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5],
                p[unsafe_offset=0] != 0, p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4] != 0, p[unsafe_offset=5] != 0, f[unsafe_offset=0]))
        elif operation == KPCA_EIGEN_SOLVER:
            if na != 3 or np != 7 or nf != 1 or aa == 0 or pp == 0 or ff == 0:
                raise Error("KernelPCA native ABI: the named eigensolver requires 3 addresses, 7 integers and one scalar")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.eigen_solver(KPCASolverRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5] != 0,
                p[unsafe_offset=6], f[unsafe_offset=0]))
        else:
            raise Error("KernelPCA native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def kpca_native_v1[K: KPCANativeKernels](operation: Int, aa: Int, na: Int,
    pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError) abi("C") -> Int:
    return kpca_native_dispatch[K](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct KPCAProviderAPI[K: KPCANativeKernels](Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(KPCA_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(kpca_native_v1[Self.K])


@fieldwise_init
struct KPCANativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def eigen(self, r: KPCAEigenRequest) raises -> Int:
        var a: Array[Int, 6] = [r.centered, r.source, r.values, r.vectors, r.columns, r.total]
        var p: Array[Int, 6] = [Int(r.resident), r.rows, r.features, r.requested, Int(r.lanczos), Int(r.remove_zero)]
        var f: Array[Float64, 1] = [r.gamma]
        return native_descriptor_call_fixed(self.entry, KPCA_EIGEN, a, p, f)

    def eigen_solver(self, r: KPCASolverRequest) raises -> Int:
        """KPCA_EIGEN_SOLVER (lane w749a): the kept count by the named solver."""
        var a: Array[Int, 3] = [r.centered, r.values, r.vectors]
        var p: Array[Int, 7] = [r.rows, r.requested, r.solver, r.iterations, r.seed, Int(r.remove_zero), r.max_iter]
        var f: Array[Float64, 1] = [r.tol]
        return native_descriptor_call_fixed(self.entry, KPCA_EIGEN_SOLVER, a, p, f)
