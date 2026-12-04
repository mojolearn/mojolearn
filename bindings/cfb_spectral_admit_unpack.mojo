# SPDX-License-Identifier: Apache-2.0
# UNPACK helpers of the spectral public doors (lane typed-core-L4, wave 5): the
# admission, validation and route helpers that bindings/cfb_spectral_door.mojo
# (SpectralEmbedding, DiffusionMap, the function forms and the lifecycle shell)
# and providers/python/member_spectral_boundary_door.mojo (the Spectral member's
# boundary and SpectralClustering's adapter) both read. Moved unchanged out of
# bindings/cfb_spectral_door.mojo, so the member door no longer imports the
# door that now calls it (no import cycle). Recoverable at d8227f9461.
from std.math import isinf
from std.python import Python, PythonObject
from core.spectral_native_api import SpectralFitOptions
from core.spectral_embedding_config import SpectralEmbeddingConfig
from core.spectral_clustering_config import SpectralClusteringConfig, spectral_assignment_method
from core.spectral_preparation_api import (
    SPECTRAL_PREPARATION_ABI, SPECTRAL_PREPARATION_COUNT, SpectralPreparationDriver, SpectralCOOStorage,
)
from bindings.admitted_family_door import admit_family
from bindings.admitted_input_unpack import admit_typed
from bindings.py_balanced import py_call, py_type, py_contains, py_setitem, py_get, py_item
from bindings.classical_arrays_door import classical_address
from bindings.family_common_unpack import family_repr, family_str, family_is_str
from bindings.family_common_pack import family_call, family_array, family_field
from bindings.spectral_umap_routes_unpack import spectral_umap_entry
from bindings.spectral_umap_routes_pack import spectral_umap_route
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_connect_factory_once,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from bindings.cfb_sparse_read_unpack import cfb_sparse_triples
from bindings.host_sparse_native_door import host_sparse_format, host_sparse_dense
from bindings.native_loaded_module_door import native_loaded_module
from bindings.cluster_keys_unpack import cluster_keys


# Spectral preparation boundary image pins around typed native requests (the
# base image's `spectral_preparation_native_api_v1`: COO count / fill, the
# k-NN affinity).

struct SpectralPreparationConnection(Movable):
    var provider: PythonObject
    var driver: SpectralPreparationDriver

    def __init__(out self, binding: PythonObject, context: PythonObject) raises:
        var factory = spectral_umap_entry(binding, "spectral_preparation_native_api_v1", context)
        var provider = neural_descriptor_connect_factory_once(factory,
            String(SPECTRAL_PREPARATION_ABI), SPECTRAL_PREPARATION_COUNT)
        self.driver = SpectralPreparationDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
        self.provider = provider



def _builtins() raises -> PythonObject:
    return native_loaded_module("builtins")



def _routed(model: PythonObject, group: String, name: String, requested: PythonObject,
            context: PythonObject) raises -> PythonObject:
    """The compiled module of one spectral group for this operation. An
    estimator's operation takes it from the ESTIMATOR'S binding route (its
    device, read once on a miss; a hit is one record read and, per held
    name, a name compare and two pointer compares). A module-level function
    has no estimator and keeps the import-time process connection."""
    if model is None:
        return spectral_umap_route(context, group, requested)
    return estimator_binding_routed(model, requested, name, context, False)



def _int(value: PythonObject) raises -> Int:
    """`int(value)`, the value's own conversion."""
    return Int(py=family_call(_builtins().int, value))


def _float(value: PythonObject) raises -> PythonObject:
    """`float(value)`, the value's own conversion."""
    return family_call(_builtins().float, value)


def _shape_of(obj: PythonObject) raises -> PythonObject:
    """`_buffer.shape_of`: `.shape` when the object has one, the nesting of
    a list or tuple otherwise."""
    var b = _builtins()
    var shape = py_call(b.getattr, obj, PythonObject("shape"), PythonObject(None))
    if shape is not None:
        return family_call(b.tuple, shape)
    if Bool(py=family_call(b.isinstance, obj, Python.tuple(b.list, b.tuple))):
        if Bool(py=family_call(b.bool, obj)) and Bool(py=family_call(b.isinstance, obj[0], Python.tuple(b.list, b.tuple))):
            return Python.tuple(family_call(b.len, obj), family_call(b.len, obj[0]))
        return Python.tuple(family_call(b.len, obj))
    if Bool(py=family_call(b.hasattr, obj, PythonObject("__len__"))):
        return Python.tuple(family_call(b.len, obj))
    return Python.tuple()


def _square(shape: PythonObject) raises -> Bool:
    """`len(shape) == 2 and shape[0] == shape[1]`."""
    if len(shape) != 2:
        return False
    return Bool(py=family_call(_builtins().bool, family_call(native_loaded_module("operator").eq, shape[0], shape[1])))


def _as_i32(source: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`_buffer.as_i32_c(source, ndim=1, name=name)`: the rank and emptiness
    refusals, then the vector itself when it is already C-order int32, else
    one int32 conversion by Array.astype's rules (truncation toward zero, a
    value outside int32 refused), split across the host's cores."""
    # TOMBSTONE: the family_view + float64 widen + serial cfb_f64_to_i32 cast (core/cfb_impl.mojo) deleted 2026-11-09 by lane a6-device-x-family-classical; code recoverable at f59d913b0b.
    # Restore: experiments/removed/A6_FAMILY_VIEW.patch. The multi-dtype
    # admission (bindings/admitted_input_unpack.mojo admit_typed) casts once in parallel.
    return admit_typed(source, "<i4", 1, name, context).keep



# TOMBSTONE: P1_SPECTRAL_TOCOO (removed: the caller's own tocoo() / toarray() inside spectral fit and predict) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_SPECTRAL_TOCOO.patch.
# P1 (audit A #4): _tocoo removed. It looked up and called the caller's
# own `tocoo()` (SciPy's Python conversion, or any object's method) inside
# fit. A sparse input is now an exact SciPy container read natively from its
# stored buffers (_is_sparse, _sparse_triples, _densified); any other object
# takes the dense admission, which refuses what it cannot read.


def _is_sparse(obj: PythonObject) raises -> Bool:
    """Whether `obj` is an exact SciPy sparse container of any format (a
    type identity check; no attribute of the object is read)."""
    return host_sparse_format(obj).byte_length() > 0


def _densified(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """An exact SciPy container whose stored coordinates were not taken
    (BSR, DIA, DOK, LIL, or a COO/CSR/CSC whose storage was not read)
    densified natively to float32 from its stored buffers, duplicates
    summed (`host_sparse_dense`); any other input unchanged."""
    var format = host_sparse_format(source)
    if format.byte_length() == 0:
        return source
    return host_sparse_dense(source, format, context)


struct _Coo(Movable):
    # Array pins are needed only for admitted sparse inputs and the public
    # triples boundary. Dense fit intermediates use the native storage owner.
    var rows: PythonObject
    var cols: PythonObject
    var vals: PythonObject
    var n: Int
    var native: Optional[SpectralCOOStorage]

    def __init__(out self, rows: PythonObject, cols: PythonObject, vals: PythonObject, n: Int):
        self.rows = rows
        self.cols = cols
        self.vals = vals
        self.n = n
        self.native = None

    def __init__(out self, n: Int, count: Int):
        self.rows = PythonObject(None)
        self.cols = PythonObject(None)
        self.vals = PythonObject(None)
        self.n = n
        self.native = SpectralCOOStorage(count)

    def count(self) raises -> Int:
        return len(self.native.value().values) if self.native else Int(py=self.vals.size)

    def row_address(self) raises -> Int:
        return Int(self.native.value().rows.unsafe_ptr()) if self.native else Int(py=classical_address(self.rows))

    def column_address(self) raises -> Int:
        return Int(self.native.value().columns.unsafe_ptr()) if self.native else Int(py=classical_address(self.cols))

    def value_address(self) raises -> Int:
        return Int(self.native.value().values.unsafe_ptr()) if self.native else Int(py=classical_address(self.vals))


def _coo_room(n: Int, count: Int, public_storage: Bool, context: PythonObject) raises -> _Coo:
    if not public_storage:
        return _Coo(n, count)
    var rows = family_array(Python.tuple(count), "<i4", context)
    var columns = family_array(Python.tuple(count), "<i4", context)
    var values = family_array(Python.tuple(count), "<f4", context)
    return _Coo(rows, columns, values, n)


def _coo_of_triples(rows: PythonObject, cols: PythonObject, vals: PythonObject, shape: PythonObject,
                    who: String, context: PythonObject) raises -> _Coo:
    """`_coo_triples`' sparse arm on (row, col, data) and the shape."""
    if not _square(shape):
        raise Error("mojolearn " + who + ": a precomputed affinity matrix "
                    + "must be square, got shape " + family_repr(shape))
    var r = _as_i32(rows, "rows", context)
    var c = _as_i32(cols, "cols", context)
    var v = admit_family(vals, 1, "vals", context).array
    return _Coo(r, c, v, _int(shape[0]))


def _sparse_triples(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`(row, col, data, shape)` of an exact SciPy COO/CSR/CSC input read
    from its stored buffers (bindings/cfb_sparse_read.mojo); None for any
    other input (the caller densifies another SciPy format natively with
    `_densified`). No method of the input is called."""
    return cfb_sparse_triples(source, context)



def _x_decomp_input(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_M.from_input(X)`: a scipy.sparse matrix densified, `as_f32_c`, and
    the finiteness refusal. An exact SciPy container is densified natively
    from its stored buffers straight to float32 (duplicates summed, as
    `toarray()` sums them; `host_sparse_dense`, which refuses an empty
    matrix). No method of the input is called (P1, audit A #4: the
    `toarray()` call on other sparse-like inputs is removed; such an object
    takes the dense admission)."""
    var x = _densified(source, context)
    # TOMBSTONE: cfb_spectral.mojo second host scans after admission (four sites) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.
    # Lane a8d: the finiteness refusal is the admission's own (tested in the
    # cast pass, or one parallel scan of a borrowed X, or in a fold's
    # gather), not a second scan after it; the same sentence.
    var a = admit_family(x, 2, "X", context, dense=True, finite=True,
                         refusal="X: input must be finite; NaN/inf are unsupported").array
    return a



struct _KnnAdmitted(Movable):
    """The admitted precomputed distances of a kNN affinity: dense (n x n) or
    COO triples, and the resolved n_neighbors. Owns the Python arrays the
    native call borrows."""
    var n: Int
    var k: Int
    var nnz: Int
    var dense: Optional[PythonObject]
    var rows: PythonObject
    var cols: PythonObject
    var vals: PythonObject

    def __init__(out self, n: Int, k: Int, nnz: Int, var dense: Optional[PythonObject],
                 rows: PythonObject, cols: PythonObject, vals: PythonObject):
        self.n = n
        self.k = k
        self.nnz = nnz
        self.dense = dense^
        self.rows = rows
        self.cols = cols
        self.vals = vals

    def sparse(self) -> Bool:
        return not self.dense

    def dense_address(self) raises -> Int:
        return 0 if not self.dense else Int(py=classical_address(self.dense.value()))

    def row_address(self) raises -> Int:
        return Int(py=classical_address(self.rows)) if self.sparse() and self.nnz else 0

    def column_address(self) raises -> Int:
        return Int(py=classical_address(self.cols)) if self.sparse() and self.nnz else 0

    def value_address(self) raises -> Int:
        return Int(py=classical_address(self.vals)) if self.sparse() and self.nnz else 0


def _knn_admit(fields: PythonObject, source: PythonObject, clustering: Bool, context: PythonObject,
               native_options: Bool, neighbors: Int, automatic_neighbors: Bool) raises -> _KnnAdmitted:
    """`_knn_affinity`'s admission: the precomputed distances (an exact SciPy
    container's stored triples, else the dense square matrix) and k."""
    var b = _builtins()
    var triples = _sparse_triples(source, context)
    var n: Int
    var nnz = 0
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var dense = Optional[PythonObject]()
    var rows = PythonObject(None)
    var cols = PythonObject(None)
    var vals = PythonObject(None)
    if triples is not None:
        var shape = triples[3]
        n = _int(shape[0])
        if not Bool(py=family_call(b.bool, family_call(native_loaded_module("operator").eq,
                                                        shape, Python.tuple(n, n)))):
            raise Error("mojolearn SpectralEmbedding: the precomputed distance graph must be square")
        rows = _as_i32(triples[0], "rows", context)
        cols = _as_i32(triples[1], "cols", context)
        vals = admit_family(triples[2], 1, "data", context).array
        if not (Int(py=rows.shape[0]) == Int(py=cols.shape[0]) and Int(py=cols.shape[0]) == Int(py=vals.shape[0])):
            raise Error("mojolearn SpectralEmbedding: the precomputed graph's row, col and data differ in length")
        nnz = Int(py=vals.shape[0])
    else:
        dense = admit_family(_densified(source, context), 2, "X", context).array
        n = Int(py=dense.value().shape[0])
        if Int(py=dense.value().shape[1]) != n:
            raise Error("mojolearn SpectralEmbedding: the precomputed distance matrix must be square")
    var k = (max(n // 10, 1) if automatic_neighbors else neighbors) if native_options else _resolved_neighbors(fields, n, clustering)
    return _KnnAdmitted(n, k, nnz, dense^, rows, cols, vals)



def _resolved_neighbors(fields: PythonObject, n: Int, clustering: Bool) raises -> Int:
    """SpectralClustering: `_n_neighbors`; SpectralEmbedding: `_n_neighbors`,
    or `max(n // 10, 1)` for None."""
    var value = family_field(fields, "_n_neighbors")
    if clustering or value is not None:
        return Int(py=value)
    return max(n // 10, 1)


def _scalar_repr(value: PythonObject, context: PythonObject) raises -> String:
    """Diagnostic for already-admitted scalar state, without NumPy printing.

    Spectral admission also permits exact size-one numeric arrays at any rank.
    Their repr enters NumPy's Python override/formatter hooks; identify that
    native storage directly. Primitive scalar representations stay unchanged.
    """
    var nk = cluster_keys()
    if py_type(value) is py_get(context, nk[].k_ndarray):
        return "<native scalar array>"
    return family_repr(value)


def _seed(random_state: PythonObject, who: String, clustering: Bool, context: PythonObject) raises -> Int:
    """`random_state` None is seed 0 (DEVIATION 891); else 0 <= seed < 2**32."""
    if random_state is None:
        return 0
    var seed = _int(random_state)
    if seed < 0 or seed >= 4294967296:
        var tail = String(" (cuML's check_random_seed refuses the same range)") if clustering else String("")
        raise Error("mojolearn " + who + ": random_state must satisfy "
                    + "0 <= random_state < 2**32, got " + _scalar_repr(random_state, context) + tail)
    return seed


def _sc_validate(fields: PythonObject, context: PythonObject) raises -> SpectralClusteringConfig:
    """`SpectralClustering._validate_params`."""
    var b = _builtins()
    var n_clusters = family_field(fields, "n_clusters")
    var n_components = family_field(fields, "n_components")
    var random_state = family_field(fields, "random_state")
    var n_neighbors = family_field(fields, "n_neighbors")
    var n_init = family_field(fields, "n_init")
    var eigen_tol = family_field(fields, "eigen_tol")
    var affinity = family_field(fields, "affinity")
    var assign_labels = family_field(fields, "assign_labels")
    var eigen_solver = family_field(fields, "eigen_solver")
    var gamma = family_field(fields, "gamma")
    var degree = family_field(fields, "degree")
    var coef0 = family_field(fields, "coef0")
    var kernel_params = family_field(fields, "kernel_params")
    var n_jobs = family_field(fields, "n_jobs")
    var verbose = family_field(fields, "verbose")
    var prediction_data = family_field(fields, "prediction_data")
    var nk = cluster_keys()
    var affinities = py_item(context, nk[].k_family_cfb_sc_affinities)
    if not py_contains(affinities, affinity):
        raise Error("mojolearn SpectralClustering: affinity=" + _scalar_repr(affinity, context) + " is "
                    + "refused; it must be one of " + family_repr(py_call(b.list, affinities)) + ". A "
                    + "callable or another kernel name builds the affinity outside "
                    + "every identity column.")
    var assigns = py_item(context, nk[].k_family_cfb_assign_labels)
    if not py_contains(assigns, assign_labels):
        raise Error("mojolearn SpectralClustering: assign_labels="
                    + _scalar_repr(assign_labels, context) + " must be one of " + family_repr(py_call(b.list, assigns)))
    var predicting = Bool(py=family_call(b.bool, prediction_data))
    var operator = native_loaded_module("operator")
    if predicting and Bool(py=family_call(b.bool, family_call(operator.ne, assign_labels, PythonObject("kmeans")))):
        raise Error("NotImplementedError: mojolearn SpectralClustering: prediction_data with "
                    + "assign_labels=" + _scalar_repr(assign_labels, context) + " is refused; the Nystrom "
                    + "predict (DEVIATION 2860) assigns by the k-means centroids")
    if eigen_solver is not None:
        raise Error("NotImplementedError: mojolearn SpectralClustering: eigen_solver=" + _scalar_repr(eigen_solver, context) + " "
                    + "is refused; there is one solver here, RAFT's thick-restart "
                    + "Lanczos, and it is the one the identity profile pins")
    var rbf = Bool(py=family_call(b.bool, family_call(operator.eq, affinity, PythonObject("rbf"))))
    if gamma is not None and not rbf:
        raise Error("NotImplementedError: mojolearn SpectralClustering: gamma is refused; it "
                    + "parameterizes the RBF affinity, and affinity is not 'rbf'")
    if predicting and py_contains(Python.tuple("rbf", "precomputed_nearest_neighbors"), affinity):
        raise Error("NotImplementedError: mojolearn SpectralClustering: prediction_data with affinity="
                    + _scalar_repr(affinity, context) + " "
                    + "is refused; the Nystrom predict (DEVIATION 2860) carries the "
                    + "'nearest_neighbors' and 'precomputed' affinities only")
    var names: List[String] = ["degree", "coef0", "kernel_params"]
    var values: List[PythonObject] = [degree, coef0, kernel_params]
    for i in range(3):  # small-loop(parameters: degree, coef0, kernel_params): 3
        if values[i] is not None:
            raise Error("NotImplementedError: mojolearn SpectralClustering: " + names[i] + " is refused; it "
                        + "parameterizes an RBF or polynomial affinity, and "
                        + "affinity is restricted to 'nearest_neighbors' and "
                        + "'precomputed'")
    if n_jobs is not None:
        raise Error("NotImplementedError: mojolearn SpectralClustering: n_jobs is refused; the work "
                    + "is on the GPU and there is no host thread pool to size")
    if Bool(py=family_call(b.bool, verbose)):
        raise Error("NotImplementedError: mojolearn SpectralClustering: verbose is refused; nothing "
                    + "in this path prints. Set MOJOLEARN_IDENTITY_TRACE=<path> "
                    + "for the identity card instead")
    var default_tol = family_str(py_item(context, nk[].k_family_cfb_default_eigen_tol))
    if family_is_str(eigen_tol):
        raise Error("NotImplementedError: mojolearn SpectralClustering: eigen_tol=" + _scalar_repr(eigen_tol, context) + " is "
                    + "refused (DEVIATION 890). cuML 26.08's Python maps 'auto' to "
                    + "0.0, which is passed straight through as the eigensolver "
                    + "tolerance and disables the convergence test (the loop "
                    + "condition is res > tol), so the solve runs to "
                    + "max_iterations = 10 * n_samples and an exactly converged "
                    + "problem hits the restart-breakdown refusal. Pass a positive "
                    + "float; " + default_tol + " is cuVS's own struct default "
                    + "and is this class's default.")
    var tol = _float(eigen_tol)
    var t = Float64(py=tol)
    if not (t > 0.0) or t != t:
        raise Error("mojolearn SpectralClustering: eigen_tol must be positive, "
                    + "got " + family_repr(tol) + " (DEVIATION 890; see the 'auto' note)")
    var seed = _seed(random_state, "SpectralClustering", True, context)
    var clusters = _int(n_clusters)
    if clusters < 1:
        raise Error("mojolearn SpectralClustering: n_clusters must be at least 1")
    var inits = _int(n_init)
    if inits < 1:
        raise Error("mojolearn SpectralClustering: n_init must be at least 1")
    var neighbors = _int(n_neighbors)
    if neighbors < 1:
        raise Error("mojolearn SpectralClustering: n_neighbors must be at least 1")
    var components = clusters if n_components is None else _int(n_components)
    if n_components is not None and components < 1:
        raise Error("mojolearn SpectralClustering: n_components must be at least "
                    + "1, or None to follow n_clusters")
    py_setitem(fields, nk[].k__n_clusters, PythonObject(clusters))
    py_setitem(fields, nk[].k__n_neighbors, PythonObject(neighbors))
    py_setitem(fields, nk[].k__n_init, PythonObject(inits))
    py_setitem(fields, nk[].k__eigen_tol, tol)
    # scikit-learn's SpectralClustering default gamma is 1.0.
    var g = PythonObject(None)
    if rbf:
        g = PythonObject(1.0) if gamma is None else _float(gamma)
    py_setitem(fields, nk[].k__gamma, g)
    py_setitem(fields, nk[].k__seed, PythonObject(seed))
    return SpectralClusteringConfig(
        SpectralFitOptions(clusters, components, inits, neighbors, t, seed, predicting),
        String(py=affinity), spectral_assignment_method(String(py=assign_labels)),
        Float64(py=g) if rbf else 0.0)


@fieldwise_init
struct _EmbeddingOptionPins(Movable):
    var components: PythonObject
    var affinity: PythonObject
    var seed: PythonObject
    var neighbors: PythonObject
    var gamma: PythonObject
    var solver: PythonObject
    var tolerance: PythonObject


def _se_validate_options(options: _EmbeddingOptionPins, context: PythonObject) raises -> SpectralEmbeddingConfig:
    """`SpectralEmbedding._validate_params`."""
    var b = _builtins()
    var n_components = options.components
    var affinity = options.affinity
    var random_state = options.seed
    var n_neighbors = options.neighbors
    var gamma = options.gamma
    var eigen_solver = options.solver
    var eigen_tol = options.tolerance
    var nk = cluster_keys()
    var affinities = py_item(context, nk[].k_family_cfb_se_affinities)
    if not py_contains(affinities, affinity):
        raise Error("mojolearn SpectralEmbedding: affinity=" + _scalar_repr(affinity, context) + " is "
                    + "refused; it must be one of " + family_repr(py_call(b.list, affinities)) + ". "
                    + "A callable affinity is Python code that no identity column "
                    + "can run.")
    var rbf = Bool(py=family_call(b.bool, family_call(native_loaded_module("operator").eq, affinity, PythonObject("rbf"))))
    if gamma is not None and not rbf:
        raise Error("NotImplementedError: mojolearn SpectralEmbedding: gamma is refused; it "
                    + "parameterizes an RBF affinity, and affinity is not 'rbf'")
    var gamma_value = Float64(1.0)
    if gamma is not None:
        gamma_value = Float64(py=_float(gamma))
        if not (gamma_value > 0):
            raise Error("mojolearn SpectralEmbedding: gamma must be positive")
    if eigen_solver is not None:
        raise Error("NotImplementedError: mojolearn SpectralEmbedding: eigen_solver=" + _scalar_repr(eigen_solver, context) + " "
                    + "is refused; there is one solver here, RAFT's thick-restart "
                    + "Lanczos. scikit-learn's 'arpack', 'lobpcg' and 'amg' are "
                    + "other algorithms, and running the Lanczos under their names "
                    + "would be a silent substitution (spectral/NOT_IMPLEMENTED.tsv)")
    var tolerance = Float64(Float32(1e-5))
    if family_is_str(eigen_tol):
        if String(py=eigen_tol) != "auto":
            raise Error("mojolearn SpectralEmbedding: eigen_tol=" + _scalar_repr(eigen_tol, context) + " "
                        + "must be 'auto' or a positive float")
    elif eigen_tol is not None:
        var tol = Float64(py=_float(eigen_tol))
        tolerance = tol
        if not (tol > 0.0) or tol != tol or isinf(tol):
            raise Error("mojolearn SpectralEmbedding: eigen_tol must be a positive "
                        + "finite float or 'auto', got " + _scalar_repr(eigen_tol, context) + " (0 disables the "
                        + "Lanczos convergence test, DEVIATION 890)")
    var components = _int(n_components)
    if components < 1:
        raise Error("mojolearn SpectralEmbedding: n_components must be at least 1")
    var neighbors = 0 if n_neighbors is None else _int(n_neighbors)
    if n_neighbors is not None and neighbors < 1:
        raise Error("mojolearn SpectralEmbedding: n_neighbors must be at least 1, "
                    + "or None for max(n_samples // 10, 1)")
    var seed = _seed(random_state, "SpectralEmbedding", False, context)
    return SpectralEmbeddingConfig(String(py=affinity), components, neighbors, seed,
        gamma_value, tolerance, n_neighbors is None, gamma is None)


def _se_validate(fields: PythonObject, context: PythonObject) raises -> SpectralEmbeddingConfig:
    var options = _EmbeddingOptionPins(family_field(fields, "n_components"),
        family_field(fields, "affinity"), family_field(fields, "random_state"),
        family_field(fields, "n_neighbors"), family_field(fields, "gamma"),
        family_field(fields, "eigen_solver"), family_field(fields, "eigen_tol"))
    var config = _se_validate_options(options, context)
    # Existing observable/private-name fields remain the archive/attribute
    # boundary. This fit consumes config directly, with no scalar readback.
    var nk = cluster_keys()
    py_setitem(fields, nk[].k__n_components, PythonObject(config.components))
    py_setitem(fields, nk[].k__n_neighbors, PythonObject(None) if config.automatic_neighbors else PythonObject(config.neighbors))
    py_setitem(fields, nk[].k__seed, PythonObject(config.seed))
    py_setitem(fields, nk[].k__gamma, PythonObject(None) if config.automatic_gamma else PythonObject(config.gamma))
    return config^
