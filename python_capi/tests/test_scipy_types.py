# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS OF scipy.stats' OWN TYPES (lane w805): make_distribution given a distribution in the place of its name, the type of
the quasi-Monte Carlo engines, FitError and the three warnings. Adapter glue only: which call is made and which class is
raised; what the core computes is its verify tests'. Each check is a function of what it checks, so its fault, the wrong
type or the wrong call, is given to it too."""
import types

import pytest

import mojolearn_capi as ml
from mojolearn_capi import _runtime as rt

LAWS = {"stats.gamma": (("a", "shape1"), ("loc", "loc"), ("scale", "scale"), ("device", "device"))}


class _Gamma(rt._Frozen):
    __slots__ = ()

    @staticmethod
    def _bind(a, loc=0, scale=1, device=None):
        """The held arguments."""


def _module(path):
    module = types.ModuleType("package." + path)
    module.__class__ = rt._FrozenModule
    module._frozen = type("frozen", (_Gamma,), {"__slots__": (), "dist": module})
    return module


def _maker(laws=LAWS):
    calls = []

    def make_distribution(dist, *shapes, **named):
        calls.append((dist, shapes, named))
        return "made"
    return rt._takes_frozen(make_distribution, "dist", "law", laws, "package"), calls


def check_calls(laws):
    """What make_distribution is called with for each form of the gamma distribution."""
    make, calls = _maker(laws)
    gamma = _module("stats.gamma")
    assert make("gamma", 2.0) == "made" and calls.pop() == ("gamma", (2.0,), {})
    assert make(gamma)(a=2.0) == "made" and calls.pop() == ("gamma", (), {"shape1": 2.0})
    assert make(gamma(2.0, scale=3.0)) == "made" and calls.pop() == ("gamma", (), {"shape1": 2.0, "scale": 3.0})
    assert make(dist=gamma(a=2.0, loc=1.0)) == "made" and calls.pop() == ("gamma", (), {"shape1": 2.0, "loc": 1.0})
    law = object.__new__(type("Law", (rt._FittedObject,), {"_stands_for": "law"}))
    assert make(law) is law and calls == []


def check_gathered(gathered):
    """SciPy's tuples: (x, f, d), (x, r) and (x, cov_x, infodict, mesg, ier)."""
    d = {"form": "dict", "outputs": ["grad", "nit"]}
    assert gathered(d, ("x", "f", "grad", "nit"), [1.0, 2.0, 3.0, 4]) == (1.0, 2.0, {"grad": 3.0, "nit": 4})
    r = {"form": "namespace", "outputs": ["iterations", "flag"], "also": ["root"]}
    root, one = gathered(r, ("root", "iterations", "flag"), [0.5, 7, "converged"])
    assert root == one.root == 0.5 and (one.iterations, one.flag) == (7, "converged")
    assert gathered(r, ("root", "iterations", "flag"), [0.5, None, None]) is None  # (full_output=False: the root alone)
    info = {"form": "dict", "outputs": ["nfev", "fvec"]}
    assert gathered(info, ("x", "cov_x", "nfev", "fvec", "ier"), [1.0, None, 3, 4.0, 1]) == (
        1.0, None, {"nfev": 3, "fvec": 4.0}, 1)


def test_several_outputs_are_one_item_of_scipys_tuple():
    check_gathered(rt._gathered)
    with pytest.raises(AssertionError):  # the fault: the outputs one by one
        check_gathered(lambda gather, names, outputs: tuple(outputs))


def test_make_distribution_takes_a_distribution_itself():
    check_calls(LAWS)
    with pytest.raises(AssertionError):  # the fault: a shape sent as the shift
        check_calls({"stats.gamma": (("a", "loc"), ("loc", "loc"), ("scale", "scale"), ("device", "device"))})
    make, _ = _maker()
    with pytest.raises(TypeError, match="distributions of one variable"):
        make(_module("stats.dirichlet"))
    with pytest.raises(TypeError):  # the shapes stand in the frozen form
        make(_module("stats.gamma")(2.0), 3.0)
    with pytest.raises(TypeError):
        make(_module("stats.gamma"))(b=2.0)


def check_engine_type(engine, kinds, others):
    assert all(issubclass(k, engine) for k in kinds) and not any(issubclass(k, engine) for k in others)
    with pytest.raises(TypeError, match="no function of yours is called"):
        engine(2)
    with pytest.raises(TypeError, match="cannot subclass QMCEngine"):
        type("Own", (engine,), {})


class _Matrix:
    """What `_in_place_call` reads of a SciPy CSR or CSC matrix."""

    def __init__(self, np, layout, data, indices, indptr, shape):
        self.format, self.shape, self.nnz = layout, shape, len(data)
        self.data = np.array(data, dtype=np.float64)
        self.indices, self.indptr = np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)
        self.has_sorted_indices = True


def test_an_inplace_function_writes_the_callers_matrix_and_returns_nothing(monkeypatch):
    """lane w818: scikit-learn's inplace_*: a CSR matrix gets the answer's three parts, a CSC one those of the counterpart
    called with the transpose, a dense array its values; integers and read-only parts are refused and left as they were."""
    np = pytest.importorskip("numpy")
    rows = types.SimpleNamespace(path="rows", fn_forms={"python_in_place": {"transposed": "columns", "reorders": True}})
    columns = types.SimpleNamespace(path="columns", fn_forms={"python_in_place": {"transposed": "rows"}})
    asked = []

    def answer(f, arrays, values, outs=()):
        asked.append((f.path, arrays[0][1].shape))
        return rt.SparseOutput(np.array([7.0, 8.0], np.float32), np.array([1, 0]), np.array([0, 1, 2]), (2, 2))

    monkeypatch.setattr(rt, "_function_call", answer)
    m = _Matrix(np, "csr", [1.0, 2.0], [0, 1], [0, 1, 2], (2, 2))
    parts = (m.data, m.indices, m.indptr)
    assert rt._in_place_call(rows, columns, (("X", m),), ()) is None
    assert (m.data is parts[0]) and list(parts[0]) == [7.0, 8.0] and list(parts[1]) == [1, 0] and list(parts[2]) == [0, 1, 2]
    assert m.has_sorted_indices is False and asked == [("rows", (2, 2))]
    turned = _Matrix(np, "csc", [1.0, 2.0], [0, 1], [0, 1, 2], (3, 2))
    rt._in_place_call(rows, columns, (("X", turned),), ())
    assert asked[-1] == ("columns", (2, 3)) and list(turned.data) == [7.0, 8.0]
    whole = _Matrix(np, "csr", [1.0, 2.0], [0, 1], [0, 1, 2], (2, 2))
    whole.data = np.array([1, 2])
    with pytest.raises(TypeError, match="holds integers"):
        rt._in_place_call(rows, columns, (("X", whole),), ())
    assert list(whole.data) == [1, 2]
    whole.data = np.array([1.0, 2.0])
    whole.data.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        rt._in_place_call(rows, columns, (("X", whole),), ())
    with pytest.raises(TypeError, match="Expected a CSR or CSC sparse matrix"):
        rt._in_place_call(rows, columns, (("X", _Matrix(np, "coo", [1.0], [0], [0], (1, 1))),), ())
    monkeypatch.setattr(rt, "_function_call", lambda f, arrays, values, outs=(): np.array([[5.0, 6.0]], np.float32))
    dense = np.array([[1.0, 2.0]])
    assert rt._in_place_call(rows, columns, (("X", dense),), ()) is None and dense.tolist() == [[5.0, 6.0]]


def test_a_data_frame_is_its_column_names_and_dtypes():
    """lane w818: compose.column_selection's and make_column_selector's data frame, and a dtype given as a type."""
    frame = types.SimpleNamespace(columns=["age", "city"], dtypes=["int64", "object"])
    assert rt._frame_columns(frame, None) == (["age", "city"], ["int64", "object"])
    assert rt._frame_columns(["age"], ["int64"]) == (["age"], ["int64"])
    assert rt._frame_columns(["age"], None) == (["age"], None)
    with pytest.raises(TypeError, match="must be str"):
        rt._frame_columns(types.SimpleNamespace(columns=[1], dtypes=["int64"]), None)
    assert rt._dtype_names("number") == "number" and rt._dtype_names(None) is None
    assert rt._dtype_names([object, "category"]) == ["object", "category"]
    np = pytest.importorskip("numpy")
    assert rt._dtype_names(np.number) == "number" and rt._dtype_names(np.dtype("float64")) == "float64"


def test_the_engines_are_of_the_type_qmcengine():
    qmc = ml.stats.qmc
    kinds = [qmc.Sobol, qmc.Halton, qmc.LatinHypercube, qmc.PoissonDisk, qmc.MultivariateNormalQMC, qmc.MultinomialQMC]
    others = [ml.RandomStream, dict]
    check_engine_type(qmc.QMCEngine, kinds, others)
    with pytest.raises(AssertionError):  # the fault: a type no engine is registered with
        check_engine_type(type("QMCEngine", (), {}), kinds, others)
    with pytest.raises(AssertionError):  # the fault: a type everything is an instance of
        check_engine_type(object, kinds, others)


def check_sparse_families(sparse, isspmatrix):
    """lane w1287: a csr_array is an array and no older matrix, a csr_matrix the reverse; each test names one format."""
    formats = ("csr", "csc", "coo", "bsr", "dia", "dok", "lil")
    for form in formats:
        array = getattr(sparse, form + "_array")([[1.0, 0.0], [0.0, 2.0]])
        older = getattr(sparse, form + "_matrix")([[1.0, 0.0], [0.0, 2.0]])
        assert isinstance(array, sparse.sparray) and not isinstance(array, sparse.spmatrix)
        assert isinstance(older, sparse.spmatrix) and not isinstance(older, sparse.sparray)
        assert not isspmatrix(array) and isspmatrix(older)
        assert sparse.issparse(array) and sparse.issparse(older)
        for other in formats:
            test = getattr(sparse, "isspmatrix_" + other)
            assert test(older) is (other == form) and test(array) is False
    assert not isspmatrix([[1.0]]) and not isinstance([[1.0]], (sparse.sparray, sparse.spmatrix))


def test_the_sparse_classes_are_of_their_two_families():
    sparse = ml.sparse
    check_sparse_families(sparse, sparse.isspmatrix)
    with pytest.raises(AssertionError):  # the fault: every sparse matrix counts as an older one
        check_sparse_families(sparse, lambda x: isinstance(x, (sparse.sparray, sparse.spmatrix)))
    for base in (sparse.sparray, sparse.spmatrix):
        with pytest.raises(TypeError, match="is a base class"):
            base([[1.0]])
        with pytest.raises(TypeError, match="cannot subclass"):
            type("Own", (base,), {})
    assert issubclass(sparse.SparseEfficiencyWarning, sparse.SparseWarning) and issubclass(sparse.SparseWarning, Warning)


def test_the_resampling_methods_are_in_stats():
    """lane w1287: scipy.stats has them; one class under two paths."""
    for name in ("PermutationMethod", "MonteCarloMethod", "BootstrapMethod"):
        assert getattr(ml.stats, name) is getattr(ml, name) and name in ml.stats.__all__


def check_two_calls(result):
    """Twenty draws and then thirty are fifty, as SciPy's SobolResult.bootstrap adds to its `_bootstrap_result`."""
    whole = result().bootstrap(n_resamples=50)
    twice = result()
    first = twice.bootstrap(n_resamples=20)
    second = twice.bootstrap(n_resamples=30)
    for order in ("first_order", "total_order"):
        a, b, c = (getattr(r, order) for r in (first, second, whole))
        assert a.bootstrap_distribution.shape == (2, 20) and b.bootstrap_distribution.shape == (2, 50)
        assert (b.bootstrap_distribution[:, :20] == a.bootstrap_distribution).all()
        assert (b.bootstrap_distribution == c.bootstrap_distribution).all()
        assert (b.standard_error == c.standard_error).all()
        for end in ("low", "high"):  # (as text: an interval of a constant index is NaN in both)
            assert repr(getattr(b.confidence_interval, end).tolist()) == repr(getattr(c.confidence_interval, end).tolist())


def test_a_second_bootstrap_of_sobol_indices_adds_to_the_first():
    def result():
        return ml.stats.sobol_indices(func=None, n=4, f_A=[0.0, 2.0, 1.0, 5.0], f_B=[2.0, 0.0, 4.0, 1.0],
                                      f_AB=[[2.0, 1.0, 1.5, 4.0], [1.0, 2.0, 3.0, 2.0]])
    check_two_calls(result)

    class Forgets:
        """The fault: every call starts anew."""

        def bootstrap(self, **named):
            return result().bootstrap(**named)
    with pytest.raises(AssertionError):
        check_two_calls(Forgets)


def test_fit_error_and_the_warnings():
    error = rt._exception("FitError: Optimization failed")
    assert isinstance(error, ml.stats.FitError) and isinstance(error, RuntimeError) and str(error) == "Optimization failed"
    assert not isinstance(rt._exception("RuntimeError: Optimization failed"), ml.stats.FitError)
    error = rt._exception("UNURANError: the density is not T-concave")
    assert isinstance(error, ml.stats.sampling.UNURANError) and isinstance(error, RuntimeError)
    assert isinstance(rt._exception("OdrError: cannot restart: run() has not been called before"), ml.odr.OdrError)
    # scipy.io's four, each still the class that was raised before it
    for word, module in (("FortranFormattingError", ml.io), ("MatReadError", ml.io), ("MatWriteError", ml.io),
                         ("ParseArffError", ml.io.arff)):
        error = rt._exception(word + ": the file is no such file")
        assert isinstance(error, getattr(module, word)) and isinstance(error, ValueError)
        assert str(error) == "the file is no such file" and error.code == "INVALID_ARGUMENT"
    assert issubclass(ml.io.arff.ParseArffError, ml.io.arff.ArffError) and issubclass(ml.io.arff.ArffError, OSError)
    # what a caller of sparse.linalg, cluster.vq, sparse.csgraph, optimize and spatial catches by SciPy's name, and by the class before
    for word, module, before, code in (
            ("ArpackNoConvergence", ml.sparse.linalg, RuntimeError, "NOT_CONVERGED"),
            ("ClusterError", ml.cluster.vq, RuntimeError, "NOT_CONVERGED"),
            ("NegativeCycleError", ml.sparse.csgraph, ValueError, "INVALID_ARGUMENT"),
            ("NoConvergence", ml.optimize, RuntimeError, "NOT_CONVERGED"),
            ("QhullError", ml.spatial, RuntimeError, "INVALID_ARGUMENT")):
        error = rt._exception(word + ": it is so")
        assert isinstance(error, getattr(module, word)) and isinstance(error, before)
        assert str(error) == "it is so" and error.code == code
    assert issubclass(ml.sparse.linalg.ArpackNoConvergence, ml.sparse.linalg.ArpackError)
    # a notice's category raises the class that SciPy has in that module
    for number, module, name in ((9, ml.optimize, "OptimizeWarning"), (15, ml.sparse.linalg, "MatrixRankWarning"),
                                 (16, ml.integrate, "IntegrationWarning"), (17, ml.integrate, "ODEintWarning"),
                                 (18, ml.signal, "BadCoefficients"), (19, ml.io, "MatWriteWarning"),
                                 (20, ml.io.wavfile, "WavFileWarning"), (22, ml.cluster.hierarchy, "ClusterWarning")):
        found = rt._warning_class(number)
        assert found.__name__ == name and issubclass(found, Warning) and issubclass(getattr(module, name), UserWarning)
    assert rt._warning_class(21).__name__ == "LinAlgWarning" and issubclass(ml.linalg.LinAlgWarning, RuntimeWarning)
    found = rt._warning_class(23)
    assert found.__name__ == "ConvergenceWarning" and issubclass(ml.exceptions.ConvergenceWarning, UserWarning)
    for name in ("ConstantInputWarning", "NearConstantInputWarning"):
        assert issubclass(getattr(ml.stats, name), ml.stats.DegenerateDataWarning)
    assert issubclass(ml.stats.DegenerateDataWarning, RuntimeWarning)
