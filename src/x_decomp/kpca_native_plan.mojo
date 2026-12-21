# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelPCA typed options and scratch plans over the unchanged Xn operations."""
from neighbors.neighbors_native_driver import XnDriver
from core.native_array_layout import NativeArrayLayout
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from x_decomp.descriptor_schema import XD_COLSUM

comptime KPCA_PRECOMPUTED = 100


def kpca_shape(rows: Int, cols: Int, vector: Bool = False) -> List[Int]:
    var shape = List[Int](length=1, fill=rows)
    if not vector:
        shape.append(cols)
    return shape^


@fieldwise_init
struct KPCAKernelOptions(Copyable, Movable):
    var kind: Int
    var degree: Int
    var gamma: Float64
    var coef0: Float64


struct KPCAFitRoute(Copyable, Movable):
    var lanczos: Bool
    var resident: Bool
    var room: Int

    def __init__(out self, rows: Int, requested: Int, kind: Int, auto: Bool, resident_available: Bool):
        # Preserve the existing public auto/top-k route. This refactor does
        # not introduce a new threshold or promote a different algorithm.
        self.lanczos = auto and rows > 200 and requested > 0 and requested < 10
        self.resident = kind == 2 and self.lanczos and resident_available
        self.room = rows if requested < 0 else min(rows, requested)


struct KPCAScratch(Movable):
    var rows: Int
    var cols: Int
    var values: List[Float32]

    def __init__(out self, rows: Int, cols: Int) raises:
        var layout = NativeArrayLayout(kpca_shape(rows, cols), 4)
        self.rows = rows
        self.cols = cols
        self.values = List[Float32](length=layout.count, fill=Float32(0))

    def address(self) -> Int:
        return Int(self.values.unsafe_ptr()) if len(self.values) else 0


struct KPCAEigenRoom(Movable):
    var values: List[Float32]
    var vectors: List[Float32]

    def __init__(out self, rows: Int, room: Int):
        # Same rooms, zero fill and prefix copies as the prior eigen owner.
        self.values = List[Float32](length=max(rows, 1), fill=Float32(0))
        self.vectors = List[Float32](length=max(rows * room, 1), fill=Float32(0))

    def values_address(self) -> Int:
        return Int(self.values.unsafe_ptr())

    def vectors_address(self) -> Int:
        return Int(self.vectors.unsafe_ptr())


@fieldwise_init
struct KPCAAlphaRequest(Copyable, Movable):
    var vectors: Int
    var values: Int
    var dst: Int
    var rows: Int
    var count: Int
    var divide: Bool


@fieldwise_init
struct KPCAQueryRequest(Copyable, Movable):
    var source: Int
    var fitted: Int
    var columns: Int
    var total: Int
    var alphas: Int
    var dst: Int
    var rows: Int
    var fitted_rows: Int
    var features: Int
    var count: Int
    var options: KPCAKernelOptions


@fieldwise_init
struct KPCANeighborDriver(Copyable, Movable):
    var native: XnDriver

    def kernel(self, source: Int, other: Int, dst: Int, rows: Int, cols: Int, features: Int,
               options: KPCAKernelOptions) raises:
        var a: Array[Int, 3] = [source, other, dst]
        var p: Array[Int, 5] = [rows, cols, features, options.kind, options.degree]
        var f: Array[Float64, 2] = [Float64(Float32(options.gamma)), Float64(Float32(options.coef0))]
        _ = self.native.run("kernel", a, p, f)

    def colsum(self, source: Int, dst: Int, rows: Int, cols: Int) raises:
        var a: Array[Int, 2] = [source, dst]
        var p: Array[Int, 2] = [rows, cols]
        var f: Array[Float64, 0] = []
        _ = self.native.run("colsum", a, p, f)

    def rowsum(self, source: Int, dst: Int, rows: Int, cols: Int) raises:
        var a: Array[Int, 2] = [source, dst]
        var p: Array[Int, 2] = [rows, cols]
        var f: Array[Float64, 0] = []
        _ = self.native.run("rowsum", a, p, f)

    def divide(self, source: Int, dst: Int, count: Int, divisor: Float64) raises:
        var a: Array[Int, 2] = [source, dst]
        var p: Array[Int, 1] = [count]
        var f: Array[Float64, 1] = [divisor]
        _ = self.native.run("scale_div", a, p, f)

    def center(self, source: Int, columns: Int, rows_mean: Int, total: Int, dst: Int,
               rows: Int, cols: Int) raises:
        var a: Array[Int, 5] = [source, columns, rows_mean, total, dst]
        var p: Array[Int, 2] = [rows, cols]
        var f: Array[Float64, 0] = []
        _ = self.native.run("kpca_center", a, p, f)

    def alpha(self, r: KPCAAlphaRequest) raises:
        var a: Array[Int, 3] = [r.vectors, r.values, r.dst]
        var p: Array[Int, 3] = [r.rows, r.count, Int(r.divide)]
        var f: Array[Float64, 0] = []
        _ = self.native.run("kpca_alpha_scale", a, p, f)

    def matmul(self, left: Int, right: Int, dst: Int, rows: Int, width: Int, cols: Int) raises:
        var a: Array[Int, 3] = [left, right, dst]
        var p: Array[Int, 3] = [rows, width, cols]
        var f: Array[Float64, 0] = []
        _ = self.native.run("matmul", a, p, f)

    def fused_query(self, r: KPCAQueryRequest) raises:
        var pre = r.options.kind == KPCA_PRECOMPUTED
        var a: Array[Int, 6] = [r.source, r.source if pre else r.fitted,
            r.columns, r.total, r.alphas, r.dst]
        var p: Array[Int, 6] = [r.rows, r.fitted_rows, r.features, r.count, r.options.kind, r.options.degree]
        var f: Array[Float64, 3] = [0.0 if pre else Float64(Float32(r.options.gamma)),
            0.0 if pre else Float64(Float32(r.options.coef0)), Float64(r.fitted_rows)]
        _ = self.native.run("kpca_transform", a, p, f)


struct KPCACenteredQuery(Movable):
    var centered: KPCAScratch

    def __init__(out self, driver: KPCANeighborDriver, r: KPCAQueryRequest) raises:
        # The centered query (an empty query or no components). All
        # private host stores are native owners, with unchanged Xn copies.
        var kernel: Optional[KPCAScratch] = None
        var address = r.source
        if r.options.kind != KPCA_PRECOMPUTED:
            kernel = Optional[KPCAScratch](KPCAScratch(r.rows, r.fitted_rows))
            address = kernel.value().address()
            driver.kernel(r.source, r.fitted, address, r.rows, r.fitted_rows, r.features, r.options)
        var centered = KPCAScratch(r.rows, r.fitted_rows)
        kpca_center_query(driver, address, r.columns, r.total, centered.address(), r.rows, r.fitted_rows)
        _ = kernel
        self.centered = centered^

    def finish(self, driver: KPCANeighborDriver, alphas: Int, dst: Int, count: Int) raises:
        driver.matmul(self.centered.address(), alphas, dst, self.centered.rows, self.centered.cols, count)
        _ = self.centered


def kpca_center_query(driver: KPCANeighborDriver, kernel: Int, columns: Int, total: Int, dst: Int, rows: Int,
                      fitted_rows: Int) raises:
    """scikit-learn's KernelCenterer.transform of the rows x fitted_rows kernel at `kernel` into `dst` (lane w550-a1:
    moved out of `KPCACenteredQuery` unchanged, the same ops in the same order): each row's sum over the fitted rows
    divided by their count (K_pred_cols), then K - K_fit_rows_[j] - K_pred_cols[i] + K_fit_all_ (the `kpca_center`
    op). The one body of KernelPCA's centered query and of KernelCenterer's transform."""
    var sums = KPCAScratch(rows, 1)
    driver.rowsum(kernel, sums.address(), rows, fitted_rows)
    var means = KPCAScratch(rows, 1)
    driver.divide(sums.address(), means.address(), rows, Float64(fitted_rows))
    driver.center(kernel, columns, means.address(), total, dst, rows, fitted_rows)
    _ = sums
    _ = means


def kpca_fit_means(driver: KPCANeighborDriver, decomp: NativeDescriptorCall, kernel: Int, columns: Int, total: Int,
                   rows: Int) raises:
    """scikit-learn's KernelCenterer.fit of the square rows x rows kernel at `kernel` (lane w550-a1: moved out of
    `KPCADenseFit` unchanged, the same ops in the same order): K_fit_rows_ (each column's sum divided by the row
    count) into `columns`, then K_fit_all_ (their mean, `kpca_fit_global_mean`) into `total`. The one body of KernelPCA's
    fit centering and of KernelCenterer's fit."""
    var sums = KPCAScratch(rows, 1)
    driver.colsum(kernel, sums.address(), rows, rows)
    driver.divide(sums.address(), columns, rows, Float64(rows))
    kpca_fit_global_mean(driver, decomp, columns, total, rows)
    _ = sums


def kpca_fit_global_mean(driver: KPCANeighborDriver, decomp: NativeDescriptorCall,
                         columns: Int, total: Int, rows: Int) raises:
    # Correctness repair (2026-11-10): reduce the n column means as an
    # n x 1 vector, then divide ONE result by n. The old colsum(1,n)
    # copied every mean and later read only columns[0]/n. Use the existing
    # blocked x_decomp reduction, not Xn's single-row serial item fold;
    # the final Xn divide retains its original Float32 divisor rounding.
    var summed = KPCAScratch(1, 1)
    var a: Array[Int, 2] = [columns, summed.address()]
    var p: Array[Int, 2] = [rows, 1]
    var f: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(decomp, XD_COLSUM, a, p, f)
    driver.divide(summed.address(), total, 1, Float64(rows))
    _ = summed


@fieldwise_init
struct KPCAFitPrepareRequest(Copyable, Movable):
    var source: Int
    var columns: Int
    var total: Int
    var rows: Int
    var features: Int
    var options: KPCAKernelOptions


struct KPCADenseFit(Movable):
    var centered: KPCAScratch

    def __init__(out self, driver: KPCANeighborDriver, decomp: NativeDescriptorCall,
                 r: KPCAFitPrepareRequest) raises:
        var kernel: Optional[KPCAScratch] = None
        var address = r.source
        if r.options.kind != KPCA_PRECOMPUTED:
            kernel = Optional[KPCAScratch](KPCAScratch(r.rows, r.rows))
            address = kernel.value().address()
            driver.kernel(r.source, r.source, address, r.rows, r.rows, r.features, r.options)
        kpca_fit_means(driver, decomp, address, r.columns, r.total, r.rows)
        var centered = KPCAScratch(r.rows, r.rows)
        driver.center(address, r.columns, r.columns, r.total, centered.address(), r.rows, r.rows)
        _ = kernel
        self.centered = centered^

    def address(self) -> Int:
        return self.centered.address()
