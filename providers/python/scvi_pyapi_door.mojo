# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SCVI DOOR (lane scvi-2, 2026-11-29; lane scvi-3 the same day): UNPACK and PACK of the one binding call of
# each public SCVI method (python/mojolearn/_scvi.py). UNPACK reads the estimator's settings (its instance
# dictionary) and the arrays' descriptors into typed Mojo values (autograd/scvi_model.mojo ScviConfig,
# ScviFitOptions, ScviInferOptions, ScviCounts); RUN is autograd/scvi_model.mojo scvi_fit / scvi_infer on the
# binding's executor; PACK writes the fitted state and the results as NumPy arrays. Nothing here computes on data:
# the arrays are read in place by the RUN uploads; the only NumPy calls allocate the result arrays (`numpy.empty`),
# view the fitted vector and copy it for `get_state`.
#
# op 0 fit(X, batch, labels) -> the model; op 1..5 the inference methods (autograd/scvi_model.mojo SCVI_LATENT
# ..), args (X, batch, labels, give_mean, n_samples, library_size, transform_batch, return_mean, batch_size,
# gene_list, return_dist, refused); op 7 get_marginal_ll (lane ref-gaps-1: the same args plus
# n_mc_samples_per_pass at 12); op 8 get_state(), op 9
# set_state(state); op 10 save(dir_path, prefix, overwrite, save_anndata), op 11 load (audit-api: one npz file).
#
# SPARSE X (lane scvi-3): a CSR matrix (scipy's csr_matrix / csr_array, or any object with `indptr`, `indices`,
# `data` and `shape`, and `format == "csr"` when it names one: the single-cell prep door's rule,
# bindings/prep_scprep_native_door.mojo scprep_csr_like, restated here so this binding does not link the prep
# door) is admitted as its three buffers: int32 or int64 indices, any numeric data, its structure checked once
# (core/csr_structure_check.mojo, the prep door's check); another sparse layout is refused, never densified here.
from std.python import Python, PythonObject
from std.memory import unsafe_memcpy
from sequence.exec_trait import Exec
from core.cast_in import CastIn, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from core.csr_structure_check import csr_structure_code_of, csr_structure_words, CSR_STRUCTURE_OK
from autograd.rankn import ShapeN
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_setattr, py_contains
from providers.python.autograd_program_pyapi_door import array_input
from autograd.scvi_model import (
    ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts, scvi_fit, scvi_infer,
    scvi_param_count, scvi_infer_width,
    SCVI_LATENT, SCVI_NORMALIZED, SCVI_PREDICTIVE, SCVI_ELBO, SCVI_RECONSTRUCTION,
    SCVI_DISP_GENE, SCVI_DISP_GENE_BATCH, SCVI_DISP_GENE_LABEL, SCVI_DISP_GENE_CELL,
    SCVI_LIK_ZINB, SCVI_LIK_NB, SCVI_LIK_POISSON, SCVI_LATENT_NORMAL, SCVI_LATENT_LN,
)

comptime SCVI_FIT = 0
comptime SCVI_FIT_TRANSFORM = 6
comptime SCVI_MARGINAL_LL = 7
comptime SCVI_GET_STATE = 8
comptime SCVI_SET_STATE = 9
comptime SCVI_SAVE = 10
comptime SCVI_LOAD = 11
#: scvi-tools get_latent_representation's mc_samples default (fit_transform's latent)
comptime SCVI_MC_SAMPLES = 5000


def _word(f: PythonObject, key: String) raises -> PythonObject:
    return py_item(f, PythonObject(key))


def _is_none(v: PythonObject) -> Bool:
    return v is None


def _int(v: PythonObject, name: String, low: Int) raises -> Int:
    var b = Python.import_module("builtins")
    if not Bool(py=py_call(b.isinstance, v, b.int)) or Bool(py=py_call(b.isinstance, v, b.bool)):
        raise Error("TypeError: SCVI: " + name + " must be an integer")
    var x = Int(py=v)
    if x < low:
        raise Error("ValueError: SCVI: " + name + " must be >= " + String(low))
    return x


def _opt_int(v: PythonObject, name: String, low: Int, none: Int) raises -> Int:
    if _is_none(v):
        return none
    return _int(v, name, low)


def _float(v: PythonObject, name: String) raises -> Float64:
    var b = Python.import_module("builtins")
    if Bool(py=py_call(b.isinstance, v, b.bool)) or not (Bool(py=py_call(b.isinstance, v, b.int))
                                                          or Bool(py=py_call(b.isinstance, v, b.float))):
        raise Error("TypeError: SCVI: " + name + " must be a number")
    return Float64(py=v)


def _choice(v: PythonObject, name: String, choices: List[String]) raises -> Int:
    var b = Python.import_module("builtins")
    if Bool(py=py_call(b.isinstance, v, b.str)):
        var s = String(py=v)
        for k in range(len(choices)):  # small-loop(choices: at most four names): parameter parsing, no data
            if s == choices[k]:
                return k
    var text = String("")
    for k in range(len(choices)):  # small-loop(choices: at most four names): the refusal text
        text += ("'" if k == 0 else ", '") + choices[k] + "'"
    raise Error("ValueError: SCVI: " + name + " must be one of " + text)


def _codes(v: PythonObject, what: String) raises -> CastIn:
    """An integer code array's descriptor, or an empty descriptor for None."""
    if _is_none(v):
        return CastIn.f32_c(0, 0, 0)
    var parsed = array_input(v, what)
    if parsed[0].kind != CAST_KIND_SIGNED and parsed[0].kind != CAST_KIND_UNSIGNED:
        raise Error("TypeError: SCVI: " + what + " must be an integer array of category codes 0, 1, ...")
    return parsed[0]


def _csr_like(v: PythonObject, b: PythonObject) raises -> Bool:
    """A sparse X in CSR form (the header's rule); another sparse layout with index buffers is refused."""
    if Bool(py=py_call(b.hasattr, v, PythonObject("format"))):
        var fmt = py_call(b.getattr, v, PythonObject("format"))
        if not Bool(py=py_call(b.isinstance, fmt, b.str)) or String(py=fmt) != "csr":
            if Bool(py=py_call(b.hasattr, v, PythonObject("indptr"))):
                raise Error("ValueError: SCVI: a sparse X must be in CSR form; convert it with .tocsr() first")
            return False
    return (Bool(py=py_call(b.hasattr, v, PythonObject("indptr")))
            and Bool(py=py_call(b.hasattr, v, PythonObject("indices")))
            and Bool(py=py_call(b.hasattr, v, PythonObject("data")))
            and Bool(py=py_call(b.hasattr, v, PythonObject("shape"))))


def _index_vector(v: PythonObject, what: String) raises -> CastIn:
    """A C-contiguous int32 or int64 index vector's descriptor (the caller made it contiguous)."""
    var c = array_input(v, what)[0]
    if c.kind != CAST_KIND_SIGNED or (c.itemsize != 4 and c.itemsize != 8) or c.cols != 1 or not c.is_c_order():
        raise Error("TypeError: SCVI: " + what + " must hold int32 or int64 indices")
    return c


def _csr_structure(ip: CastIn, ix: CastIn, n: Int, d: Int, nnz: Int) -> Int:
    """core/csr_structure_check.mojo's check on the index widths the caller gave (int32 / int64 each)."""
    if ip.itemsize == 4 and ix.itemsize == 4:
        return csr_structure_code_of[DType.int32, DType.int32](ip.addr, ix.addr, n, d, nnz)
    if ip.itemsize == 4:
        return csr_structure_code_of[DType.int32, DType.int64](ip.addr, ix.addr, n, d, nnz)
    if ix.itemsize == 4:
        return csr_structure_code_of[DType.int64, DType.int32](ip.addr, ix.addr, n, d, nnz)
    return csr_structure_code_of[DType.int64, DType.int64](ip.addr, ix.addr, n, d, nnz)


def _counts(v: PythonObject, b: PythonObject, np: PythonObject) raises -> Tuple[ScviCounts, PythonObject]:
    """X's descriptor: a dense (n_cells, n_genes) array, or a CSR matrix's three buffers (the header). The
    second value holds every array the descriptors borrow, alive through the native call."""
    if not _csr_like(v, b):
        var parsed = array_input(v, "X")
        if parsed[1].ndim != 2:
            raise Error("ValueError: SCVI: X must be a (n_cells, n_genes) array of counts")
        return (ScviCounts(parsed[0]), v)
    var shape = py_call(b.getattr, v, PythonObject("shape"))
    var n = Int(py=py_call(b.int, py_item(shape, PythonObject(0))))
    var d = Int(py=py_call(b.int, py_item(shape, PythonObject(1))))
    var ip_arr = py_call(np.ascontiguousarray, py_call(b.getattr, v, PythonObject("indptr")))
    var ix_arr = py_call(np.ascontiguousarray, py_call(b.getattr, v, PythonObject("indices")))
    var data = py_call(b.getattr, v, PythonObject("data"))
    var nnz = Int(py=ix_arr.size)
    if n < 1 or d < 1:
        raise Error("ValueError: SCVI: X must have at least one cell and one gene")
    if nnz == 0:
        raise Error("ValueError: SCVI: the sparse X stores no counts")
    if nnz >= 2147483647:
        raise Error("ValueError: SCVI: a sparse X takes fewer than 2^31 stored values")
    var ip = _index_vector(ip_arr, "the CSR indptr")
    var ix = _index_vector(ix_arr, "the CSR indices")
    if ip.rows != n + 1:
        raise Error("ValueError: SCVI: the CSR indptr must hold n_cells + 1 offsets")
    var dv = array_input(data, "the CSR data")[0]
    if dv.count() != nnz:
        raise Error("ValueError: SCVI: a CSR input's data and indices differ in length")
    # THE STRUCTURE, ONCE, HERE (core/csr_structure_check.mojo): the kernels index by these words and do not test
    var structure = _csr_structure(ip, ix, n, d, nnz)
    if structure != CSR_STRUCTURE_OK:
        raise Error("ValueError: SCVI: " + csr_structure_words(structure, n, d, nnz))
    return (ScviCounts(ip, ix, dv, n, d, nnz), Python.tuple(v, ip_arr, ix_arr))


def _config_words(f: PythonObject, genes: Int, batches: Int, labels: Int) raises -> Tuple[List[Int], List[Float64]]:
    """The model words of the estimator's settings (scvi-tools SCVI / VAE names)."""
    var disp: List[String] = ["gene", "gene-batch", "gene-label", "gene-cell"]
    var lik: List[String] = ["zinb", "nb", "poisson"]
    var lat: List[String] = ["normal", "ln"]
    var norm: List[String] = ["none", "encoder", "decoder", "both"]
    # api-gaps-sc (2026-11-29): scvi-tools' fourth likelihood, 'normal' (scvi model/_scvi.py:123), refused by name
    var gl = _word(f, "gene_likelihood")
    var b0 = Python.import_module("builtins")
    if Bool(py=py_call(b0.isinstance, gl, b0.str)) and String(py=gl) == "normal":
        raise Error("ValueError: SCVI: gene_likelihood='normal' (scvi-tools' Gaussian likelihood) is not "
                    + "supported; use 'zinb', 'nb' or 'poisson'")
    var bn = _choice(_word(f, "use_batch_norm"), "use_batch_norm", norm)
    var ln = _choice(_word(f, "use_layer_norm"), "use_layer_norm", norm)
    var ints: List[Int] = [
        genes, batches, labels,
        _int(_word(f, "n_hidden"), "n_hidden", 1), _int(_word(f, "n_latent"), "n_latent", 1),
        _int(_word(f, "n_layers"), "n_layers", 1),
        _choice(_word(f, "dispersion"), "dispersion", disp), _choice(_word(f, "gene_likelihood"), "gene_likelihood", lik),
        _choice(_word(f, "latent_distribution"), "latent_distribution", lat),
        1 if Bool(py=_word(f, "use_observed_lib_size")) else 0,
        1 if Bool(py=_word(f, "encode_covariates")) else 0,
        1 if Bool(py=_word(f, "deeply_inject_covariates")) else 0,
        1 if (bn == 1 or bn == 3) else 0, 1 if (bn == 2 or bn == 3) else 0,
        1 if (ln == 1 or ln == 3) else 0, 1 if (ln == 2 or ln == 3) else 0,
    ]
    var floats: List[Float64] = [_float(_word(f, "dropout_rate"), "dropout_rate")]
    return (ints^, floats^)


def _seed_words(v: PythonObject) raises -> Tuple[Int, Int]:
    var seed = _int(v, "random_state", 0)
    return (seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF)


def _empty(np: PythonObject, dims: PythonObject) raises -> Tuple[PythonObject, Int]:
    var a = py_call(np.empty, dims, dtype=PythonObject("float32"))
    return (a, Int(py=py_item(py_item(a.__array_interface__, PythonObject("data")), PythonObject(0))))


def _transform_batches(v: PythonObject, b: PythonObject) raises -> List[Int]:
    """transform_batch: None (each cell's own batch), one batch code, or a sequence of codes (scvi-tools: the mean
    over the listed batches). Batch names are the adapter's to map (their codes are the categories' order)."""
    var out = List[Int]()
    if _is_none(v):
        return out^
    if Bool(py=py_call(b.isinstance, v, b.str)):
        raise Error("TypeError: SCVI: transform_batch takes batch codes (integers 0, 1, ...), not names")
    if Bool(py=py_call(b.hasattr, v, PythonObject("__len__"))):
        var count = Int(py=py_call(b.len, v))
        if count < 1:
            raise Error("ValueError: SCVI: transform_batch must name at least one batch")
        var operator = Python.import_module("operator")
        for k in range(count):  # small-loop(transform batches: at most the fitted batch count): parameter parsing
            var e = py_item(v, PythonObject(k))
            if Bool(py=py_call(b.isinstance, e, b.bool)) or Bool(py=py_call(b.isinstance, e, b.str)):
                raise Error("TypeError: SCVI: transform_batch takes batch codes (integers 0, 1, ...)")
            var code = Int(py=py_call(operator.index, e))
            if code < 0:
                raise Error("ValueError: SCVI: transform_batch codes must be nonnegative")
            out.append(code)
        return out^
    out.append(_int(v, "transform_batch", 0))
    return out^


def _gene_positions(v: PythonObject, genes: Int, b: PythonObject) raises -> List[Int]:
    """gene_list: None (every gene), gene positions (integers), or a boolean mask of n_genes; the kept genes in the
    model's gene order, each once (scvi-tools keeps `var_names.isin(gene_list)`, in var order). Gene names are the
    adapter's to map (`adata.var_names.get_indexer(names)`)."""
    var out = List[Int]()
    if _is_none(v):
        return out^
    if Bool(py=py_call(b.isinstance, v, b.str)):
        raise Error("TypeError: SCVI: gene_list takes gene positions or a boolean mask, not names; with AnnData "
                    + "pass adata.var_names.get_indexer(names)")
    var count = Int(py=py_call(b.len, v))
    if count < 1:
        raise Error("ValueError: SCVI: gene_list keeps no gene")
    var mask = List[Bool](length=genes, fill=False)
    var as_mask = Bool(py=py_call(b.isinstance, py_item(v, PythonObject(0)), b.bool))
    if Bool(py=py_call(b.hasattr, v, PythonObject("dtype"))):
        as_mask = String(py=py_call(b.getattr, py_call(b.getattr, v, PythonObject("dtype")), PythonObject("kind"))) == "b"
    if as_mask and count != genes:
        raise Error("ValueError: SCVI: a boolean gene_list must hold one value per gene (" + String(genes) + ")")
    var operator = Python.import_module("operator")
    for k in range(count):  # small-loop(gene_list entries: at most n_genes, once per call): parameter parsing
        var e = py_item(v, PythonObject(k))
        if as_mask:
            mask[k] = Bool(py=py_call(b.bool, e))
        else:
            if Bool(py=py_call(b.isinstance, e, b.bool)) or Bool(py=py_call(b.isinstance, e, b.str)):
                raise Error("TypeError: SCVI: gene_list takes gene positions (integers) or a boolean mask, not names; "
                            + "with AnnData pass adata.var_names.get_indexer(names)")
            var g = Int(py=py_call(operator.index, e))
            if g < 0 or g >= genes:
                raise Error("ValueError: SCVI: gene_list position " + String(g) + " is outside [0, " + String(genes) + ")")
            mask[g] = True
    for g in range(genes):  # small-loop(n_genes mask words, once per call): the kept positions in gene order
        if mask[g]:
            out.append(g)
    if len(out) == 0:
        raise Error("ValueError: SCVI: gene_list keeps no gene")
    return out^


def _refuse_given(refused: PythonObject, method: String, b: PythonObject) raises:
    """scvi-tools keywords this estimator takes by name and does not offer: each (name, value) pair given a value
    other than its default is refused, naming the supported form."""
    if _is_none(refused):
        return
    var count = Int(py=py_call(b.len, refused))
    for k in range(count):  # small-loop(refused keywords: at most five names): parameter admission
        var pair = py_item(refused, PythonObject(k))
        var name = String(py=py_item(pair, PythonObject(0)))
        var value = py_item(pair, PythonObject(1))
        if name == "return_numpy":
            if not _is_none(value) and not Bool(py=value):
                raise Error("ValueError: SCVI." + method + ": return_numpy=False is not offered: the result is a "
                            + "NumPy array (pandas is not a dependency)")
            continue
        if _is_none(value):
            continue
        if name == "indices":
            raise Error("ValueError: SCVI." + method + ": indices is not offered: pass the cells' rows, X[indices] "
                        + "(and their batch and label codes)")
        if name == "dataloader":
            raise Error("ValueError: SCVI." + method + ": dataloader is not offered: pass X (dense or CSR)")
        raise Error("ValueError: SCVI." + method + ": " + name + " is not offered")


#: the constructor's parameters, in its order (get_state / set_state)
def _init_names() -> List[String]:
    return [
        "n_hidden", "n_latent", "n_layers", "dropout_rate", "dispersion", "gene_likelihood", "latent_distribution",
        "use_observed_lib_size", "encode_covariates", "deeply_inject_covariates", "use_batch_norm", "use_layer_norm",
        "max_epochs", "batch_size", "train_size", "validation_size", "shuffle_set_split", "early_stopping",
        "early_stopping_patience", "early_stopping_min_delta", "check_val_every_n_epoch", "lr", "weight_decay", "eps",
        "n_epochs_kl_warmup", "n_steps_kl_warmup", "max_kl_weight", "min_kl_weight", "warm_start", "random_state",
        "device",
    ]


def _get_state(model: PythonObject, f: PythonObject, b: PythonObject, np: PythonObject) raises -> PythonObject:
    """PACK of get_state(): a dict of the constructor's parameters and copies of the fitted arrays (header)."""
    if _is_none(py_call(b.getattr, model, PythonObject("params_"), PythonObject(None))):
        raise Error("NotFittedError: this SCVI instance is not fitted yet; call fit first")
    var init = Python.dict()
    var names = _init_names()
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): the state's settings
        py_setitem(init, PythonObject(names[k]), _word(f, names[k]))
    var state = Python.dict()
    py_setitem(state, PythonObject("init_params"), init)
    py_setitem(state, PythonObject("params"), py_call(np.array, _word(f, "params_"), dtype=PythonObject("float32")))
    py_setitem(state, PythonObject("n_genes"), _word(f, "n_genes_"))
    py_setitem(state, PythonObject("n_batch"), _word(f, "n_batch_"))
    py_setitem(state, PythonObject("n_labels"), _word(f, "n_labels_"))
    py_setitem(state, PythonObject("n_epochs"), _word(f, "n_epochs_"))
    py_setitem(state, PythonObject("loss_curve"), py_call(np.array, _word(f, "loss_curve_"),
                                                          dtype=PythonObject("float32")))
    var vc = py_call(b.getattr, model, PythonObject("validation_curve_"), PythonObject(None))
    py_setitem(state, PythonObject("validation_curve"),
               PythonObject(None) if _is_none(vc) else py_call(np.array, vc, dtype=PythonObject("float32")))
    return state


def _set_state(model: PythonObject, state: PythonObject, b: PythonObject, np: PythonObject) raises -> PythonObject:
    """UNPACK of set_state(state): every key of get_state's dict, the parameters' count checked against the
    settings before the estimator changes."""
    if not Bool(py=py_call(b.isinstance, state, b.dict)):
        raise Error("TypeError: SCVI.set_state takes the dict get_state returns")
    var keys: List[String] = ["init_params", "params", "n_genes", "n_batch", "n_labels", "n_epochs", "loss_curve",
                              "validation_curve"]
    for k in range(len(keys)):  # small-loop(state keys: eight names): admission
        if not Bool(py=py_call(state.__contains__, PythonObject(keys[k]))):
            raise Error("ValueError: SCVI.set_state: the state has no '" + keys[k] + "'")
    var init = py_item(state, PythonObject("init_params"))
    if not Bool(py=py_call(b.isinstance, init, b.dict)):
        raise Error("TypeError: SCVI.set_state: init_params must be a dict")
    var names = _init_names()
    var known = Python.dict()
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): the known settings
        py_setitem(known, PythonObject(names[k]), PythonObject(True))
    var given = py_call(b.list, init)
    for k in range(Int(py=py_call(b.len, given))):  # small-loop(given settings: at most 31 names): admission
        var name = py_item(given, PythonObject(k))
        if not Bool(py=py_call(known.__contains__, name)):
            raise Error("ValueError: SCVI.set_state: '" + String(py=py_call(b.str, name)) + "' is not a parameter of SCVI")
    # the settings the state names, merged over the estimator's (a dict of the estimator's own fields first)
    var f = py_call(b.dict, py_call(b.vars, model))
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): the merged settings
        if Bool(py=py_call(init.__contains__, PythonObject(names[k]))):
            py_setitem(f, PythonObject(names[k]), py_item(init, PythonObject(names[k])))
    var genes = _int(py_item(state, PythonObject("n_genes")), "n_genes", 1)
    var nb = _int(py_item(state, PythonObject("n_batch")), "n_batch", 1)
    var nl = _int(py_item(state, PythonObject("n_labels")), "n_labels", 1)
    var epochs = _int(py_item(state, PythonObject("n_epochs")), "n_epochs", 0)
    var cw = _config_words(f, genes, nb, nl)
    var cfg = ScviConfig(cw[0], cw[1])
    var params = py_call(np.array, py_item(state, PythonObject("params")), dtype=PythonObject("float32"))
    if Int(py=params.ndim) != 1 or Int(py=params.size) != scvi_param_count(cfg):
        raise Error("ValueError: SCVI.set_state: params must hold " + String(scvi_param_count(cfg))
                    + " float32 values for these settings")
    var curve = py_call(np.array, py_item(state, PythonObject("loss_curve")), dtype=PythonObject("float32"))
    var vc = py_item(state, PythonObject("validation_curve"))
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): the settings set
        if Bool(py=py_call(init.__contains__, PythonObject(names[k]))):
            py_setattr(model, names[k], py_item(init, PythonObject(names[k])))
    py_setattr(model, "params_", params)
    py_setattr(model, "n_genes_", PythonObject(genes))
    py_setattr(model, "n_features_in_", PythonObject(genes))
    py_setattr(model, "n_batch_", PythonObject(nb))
    py_setattr(model, "n_labels_", PythonObject(nl))
    py_setattr(model, "n_epochs_", PythonObject(epochs))
    py_setattr(model, "loss_curve_", curve)
    py_setattr(model, "validation_curve_",
               PythonObject(None) if _is_none(vc) else py_call(np.array, vc, dtype=PythonObject("float32")))
    return model


# (merge-wave-9, 2026-11-29) `_refused_method` is gone: its last refusal, get_marginal_ll, is served (lane
# ref-gaps-1, autograd/scvi_model.mojo SCVI_MARGINAL_LL) and save / load are served below (audit-api).


# save(dir_path, prefix, overwrite, save_anndata) / load(dir_path, adata, prefix, device) (audit-api, 2026-11-29):
# scvi-tools' directory form over get_state's dict, written as one `<dir_path>/<prefix>model.npz` (NumPy's own npz,
# no pickle; scvi-tools writes `model.pt`, a PyTorch file, which is not read). PACK / UNPACK only: the members are
# get_state's arrays and scalars, one `init_<name>` per constructor setting that is not None and `init_none` naming
# the ones that are; nothing is computed. Once per call, outside every loop.
comptime _SCVI_FILE_FORMAT = "mojolearn-scvi-1"


def _call_with_keywords(callable: PythonObject, positional: PythonObject, keywords: PythonObject) raises -> PythonObject:
    """`callable(*positional, **keywords)` for a keyword dict built at run time (CPython's PyObject_Call; both
    containers borrowed, the result owned)."""
    ref cpy = Python().cpython()
    var result = cpy.PyObject_Call(callable._obj_ptr, positional._obj_ptr, keywords._obj_ptr)
    if not result:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=result)


def _no_extra(kwargs: PythonObject, method: String, b: PythonObject) raises:
    if Int(py=py_call(b.len, kwargs)) != 0:
        raise Error("TypeError: SCVI." + method + ": unexpected keyword arguments "
                    + String(py=py_call(b.str, py_call(b.sorted, kwargs))) + " (not offered)")


def _state_file(dir_path: PythonObject, prefix: PythonObject, b: PythonObject, os: PythonObject) raises -> PythonObject:
    var name = PythonObject("model.npz")
    if not _is_none(prefix):
        if not Bool(py=py_call(b.isinstance, prefix, b.str)):
            raise Error("TypeError: SCVI: prefix must be a str or None")
        name = prefix + name
    return py_call(os.path.join, py_call(os.fspath, dir_path), name)


def _save(model: PythonObject, args: PythonObject, b: PythonObject, np: PythonObject) raises -> PythonObject:
    """PACK of save(dir_path, prefix, overwrite, save_anndata, kwargs)."""
    if Bool(py=py_call(b.bool, py_item(args, PythonObject(3)))):
        raise Error("ValueError: SCVI.save: save_anndata=True is not offered (this SCVI takes arrays, not an "
                    + "AnnData); write the AnnData with its own write_h5ad")
    _no_extra(py_item(args, PythonObject(4)), "save", b)
    var state = _get_state(model, py_call(b.vars, model), b, np)
    var os = Python.import_module("os")
    var directory = py_call(os.fspath, py_item(args, PythonObject(0)))
    var path = _state_file(directory, py_item(args, PythonObject(1)), b, os)
    if Bool(py=py_call(os.path.exists, path)) and not Bool(py=py_call(b.bool, py_item(args, PythonObject(2)))):
        raise Error("ValueError: SCVI.save: " + String(py=py_call(b.str, path)) + " already exists; pass "
                    + "overwrite=True or another directory")
    _ = py_call(os.makedirs, directory, exist_ok=PythonObject(True))
    var members = Python.dict()
    py_setitem(members, PythonObject("format"), PythonObject(_SCVI_FILE_FORMAT))
    var keys: List[String] = ["params", "n_genes", "n_batch", "n_labels", "n_epochs", "loss_curve"]
    for k in range(len(keys)):  # small-loop(state members: six names)
        py_setitem(members, PythonObject(keys[k]), py_item(state, PythonObject(keys[k])))
    var vc = py_item(state, PythonObject("validation_curve"))
    if not _is_none(vc):
        py_setitem(members, PythonObject("validation_curve"), vc)
    var init = py_item(state, PythonObject("init_params"))
    var none_names = Python.list()
    var names = _init_names()
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): one member each
        var value = py_item(init, PythonObject(names[k]))
        if _is_none(value):
            _ = py_call(none_names.append, PythonObject(names[k]))
        else:
            py_setitem(members, PythonObject("init_" + names[k]), value)
    py_setitem(members, PythonObject("init_none"), py_call(np.array, none_names, dtype=PythonObject("str")))
    _ = _call_with_keywords(np.savez, Python.tuple(path), members)
    return PythonObject(None)


def _load(cls: PythonObject, args: PythonObject, b: PythonObject, np: PythonObject) raises -> PythonObject:
    """UNPACK of load(dir_path, adata, prefix, device, kwargs): the file's members as get_state's dict, restored by
    set_state on a new estimator of `cls` (its constructor only stores its arguments, which set_state sets)."""
    if not _is_none(py_item(args, PythonObject(1))):
        raise Error("ValueError: SCVI.load: adata is not taken (this SCVI reads arrays; pass X to its methods); "
                    + "leave adata=None")
    _no_extra(py_item(args, PythonObject(4)), "load", b)
    var os = Python.import_module("os")
    var path = _state_file(py_item(args, PythonObject(0)), py_item(args, PythonObject(2)), b, os)
    if not Bool(py=py_call(os.path.isfile, path)):
        raise Error("FileNotFoundError: SCVI.load: no saved model at " + String(py=py_call(b.str, path)))
    var z = py_call(np.load, path, allow_pickle=PythonObject(False))
    var files = py_call(b.set, z.files)
    var fmt = PythonObject("")
    if py_contains(files, PythonObject("format")):
        fmt = py_call(py_item(z, PythonObject("format")).item)
    if not Bool(py=py_call(b.isinstance, fmt, b.str)) or String(py=fmt) != _SCVI_FILE_FORMAT:
        _ = py_call(z.close)
        raise Error("ValueError: SCVI.load: " + String(py=py_call(b.str, path)) + " is not a model SCVI.save wrote")
    var state = Python.dict()
    var keys: List[String] = ["n_genes", "n_batch", "n_labels", "n_epochs"]
    for k in range(len(keys)):  # small-loop(state members: four scalars)
        py_setitem(state, PythonObject(keys[k]), py_call(py_item(z, PythonObject(keys[k])).item))
    py_setitem(state, PythonObject("params"), py_item(z, PythonObject("params")))
    py_setitem(state, PythonObject("loss_curve"), py_item(z, PythonObject("loss_curve")))
    var vc = PythonObject(None)
    if py_contains(files, PythonObject("validation_curve")):
        vc = py_item(z, PythonObject("validation_curve"))
    py_setitem(state, PythonObject("validation_curve"), vc)
    var init = Python.dict()
    var none_names = py_call(b.set, py_call(py_item(z, PythonObject("init_none")).tolist))
    var names = _init_names()
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): one member each
        var key = PythonObject("init_" + names[k])
        if py_contains(files, key):
            py_setitem(init, PythonObject(names[k]), py_call(py_item(z, key).item))
        elif py_contains(none_names, PythonObject(names[k])):
            py_setitem(init, PythonObject(names[k]), PythonObject(None))
    py_setitem(state, PythonObject("init_params"), init)
    var model = py_call(py_call(b.getattr, cls, PythonObject("__new__")), cls)
    _ = _set_state(model, state, b, np)
    _ = py_call(z.close)
    var device = py_item(args, PythonObject(3))
    if not _is_none(device):
        py_setattr(model, "device", device)
    return model


def scvi_runs_on_host(op: PythonObject, model: PythonObject, host: PythonObject) raises -> Bool:
    """The route of one SCVI call (UNPACK, once per public call; lane audit-python: it was a Python lookup on the
    device word). The model's `device` is None, 'gpu' or 'cpu' (else ValueError). True when it asks for the CPU and
    `host` is the host image's `scvi_call`, which the Python module connected at import beside the device image's
    on a GPU installation: the caller then hands the call to it. In a CPU-only process, and on the host image itself,
    `host` is None and the call runs where it is. `load` (a classmethod: `model` is the class) reads no device."""
    if Int(py=op) == SCVI_LOAD:
        return False
    var b = Python.import_module("builtins")
    var device = py_get(py_call(b.vars, model), PythonObject("device"))
    var cpu = False
    if device is not None:
        var known = Bool(py=py_call(b.isinstance, device, b.str))
        if known:
            var word = String(py=device)
            cpu = word == "cpu"
            known = cpu or word == "gpu"
        if not known:
            raise Error("ValueError: device must be None, 'gpu' or 'cpu'")
    if not cpu or host is None:
        return False
    if Bool(py=py_call(b.isinstance, host, b.str)):
        raise Error("ImportError: SCVI(device='cpu') needs the compiled _mojolearn_x_sequence_host binding: "
                    + String(py=host))
    return True


def scvi_call_py[E: Exec & Movable & Deinitable](
    var ex: E, op: PythonObject, model: PythonObject, args: PythonObject,
) raises -> PythonObject:
    """SCVI's one binding call: op 0 fit, 1..5 the inference methods, 6 fit_transform, 7 get_marginal_ll, 8..11
    the state, save and load methods (header)."""
    var code = Int(py=op)
    var b = Python.import_module("builtins")
    var np = Python.import_module("numpy")
    if code == SCVI_SAVE:
        return _save(model, args, b, np)
    if code == SCVI_LOAD:
        return _load(model, args, b, np)
    if code == SCVI_SET_STATE:
        return _set_state(model, py_item(args, PythonObject(0)), b, np)
    var f = py_call(b.vars, model)
    if code == SCVI_GET_STATE:
        return _get_state(model, f, b, np)
    var counted = _counts(py_item(args, PythonObject(0)), b, np)
    var x = counted[0].copy()
    var batch = _codes(args[1], "batch")
    var labels = _codes(args[2], "labels")
    var seed = _seed_words(_word(f, "random_state"))
    if code == SCVI_FIT:
        var warm = Bool(py=_word(f, "warm_start")) and not _is_none(py_call(b.getattr, model, PythonObject("params_"),
                                                                             PythonObject(None)))
        var genes = x.cols
        var nb = 0
        var nl = 0
        var warm_addr = 0
        var warm_count = 0
        var warm_arr = PythonObject(None)
        if warm:
            if Int(py=_word(f, "n_genes_")) != genes:
                raise Error("ValueError: SCVI: warm_start needs the fitted model's n_genes (" + String(Int(py=_word(f, "n_genes_"))) + ")")
            nb = Int(py=_word(f, "n_batch_"))
            nl = Int(py=_word(f, "n_labels_"))
            warm_arr = py_call(np.ascontiguousarray, _word(f, "params_"), dtype=PythonObject("float32"))
            warm_addr = Int(py=py_item(py_item(warm_arr.__array_interface__, PythonObject("data")), PythonObject(0)))
            warm_count = Int(py=warm_arr.size)
        var cw = _config_words(f, genes, nb, nl)
        var fit_ints: List[Int] = [
            _opt_int(_word(f, "max_epochs"), "max_epochs", 1, 0), _int(_word(f, "batch_size"), "batch_size", 1),
            seed[0], seed[1], 1 if Bool(py=_word(f, "shuffle_set_split")) else 0,
            _opt_int(_word(f, "n_epochs_kl_warmup"), "n_epochs_kl_warmup", 0, -1),
            _opt_int(_word(f, "n_steps_kl_warmup"), "n_steps_kl_warmup", 0, -1),
            1 if Bool(py=_word(f, "early_stopping")) else 0,
            _int(_word(f, "early_stopping_patience"), "early_stopping_patience", 1),
            _opt_int(_word(f, "check_val_every_n_epoch"), "check_val_every_n_epoch", 1, 0),
            1 if warm else 0,
        ]
        var ts = _word(f, "train_size")
        var vs = _word(f, "validation_size")
        var fit_floats: List[Float64] = [
            _float(_word(f, "lr"), "lr"), _float(_word(f, "weight_decay"), "weight_decay"), _float(_word(f, "eps"), "eps"),
            _float(_word(f, "min_kl_weight"), "min_kl_weight"), _float(_word(f, "max_kl_weight"), "max_kl_weight"),
            _float(_word(f, "early_stopping_min_delta"), "early_stopping_min_delta"),
            -1.0 if _is_none(ts) else _float(ts, "train_size"), -1.0 if _is_none(vs) else _float(vs, "validation_size"),
        ]
        var opt = ScviFitOptions(fit_ints, fit_floats, x.rows)
        var curve = _empty(np, Python.tuple(opt.epochs))
        var val_curve = _empty(np, Python.tuple(opt.epochs))
        var result = scvi_fit[E](ex^, cw[0], cw[1], opt, x, batch, labels, warm_addr, warm_count,
                                 curve[1], val_curve[1] if opt.n_val_run > 0 else 0)
        _ = args  # the arrays the descriptors borrow stay alive through the native call
        _ = counted[1]
        _ = warm_arr
        # PACK: the fitted state (one copy of the flat vector into a new array), the curves of the epochs run
        var params = _empty(np, Python.tuple(len(result.params)))
        unsafe_memcpy(dest=UnsafePointer[Float32, MutUntrackedOrigin](unsafe_from_address=params[1]),
                      src=result.params.unsafe_ptr(), count=len(result.params))
        var sl = py_call(b.slice, PythonObject(0), PythonObject(result.epochs))
        py_setattr(model, "params_", params[0])
        py_setattr(model, "n_genes_", PythonObject(genes))
        py_setattr(model, "n_features_in_", PythonObject(genes))
        py_setattr(model, "n_batch_", PythonObject(result.batches))
        py_setattr(model, "n_labels_", PythonObject(result.labels))
        py_setattr(model, "n_epochs_", PythonObject(result.epochs))
        py_setattr(model, "loss_curve_", py_item(curve[0], sl))
        py_setattr(model, "validation_curve_", py_item(val_curve[0], sl) if opt.n_val_run > 0 else PythonObject(None))
        return model
    # inference
    var method: String = "get_latent_representation"
    if code == SCVI_NORMALIZED:
        method = "get_normalized_expression"
    elif code == SCVI_PREDICTIVE:
        method = "posterior_predictive_sample"
    elif code == SCVI_ELBO:
        method = "get_elbo"
    elif code == SCVI_RECONSTRUCTION:
        method = "get_reconstruction_error"
    elif code == SCVI_MARGINAL_LL:
        method = "get_marginal_ll"
    _refuse_given(py_item(args, PythonObject(11)), method, b)
    if _is_none(py_call(b.getattr, model, PythonObject("params_"), PythonObject(None))):
        raise Error("NotFittedError: this SCVI instance is not fitted yet; call fit first")
    var cw = _config_words(f, Int(py=_word(f, "n_genes_")), Int(py=_word(f, "n_batch_")), Int(py=_word(f, "n_labels_")))
    var cfg = ScviConfig(cw[0], cw[1])
    var params = py_call(np.ascontiguousarray, _word(f, "params_"), dtype=PythonObject("float32"))
    if Int(py=params.size) != scvi_param_count(cfg):
        raise Error("ValueError: SCVI: params_ does not match the model's settings")
    var paddr = Int(py=py_item(py_item(params.__array_interface__, PythonObject("data")), PythonObject(0)))
    var n = x.rows
    # get_latent_representation draws one sample when give_mean is False (scvi-tools reads mc_samples only for
    # the mean); lane audit-python: this choice was made in Python, it is UNPACK's
    var n_samples = 1
    if code != SCVI_LATENT or Bool(py=args[3]):
        n_samples = _int(args[4], "mc_samples" if code == SCVI_LATENT else (
            "n_mc_samples" if code == SCVI_MARGINAL_LL else "n_samples"), 1)
    var lib = args[5]
    var latent_library = False
    var library_size = 1.0
    if Bool(py=py_call(b.isinstance, lib, b.str)):
        if String(py=lib) != "latent":
            raise Error("ValueError: SCVI: library_size must be a number or 'latent'")
        latent_library = True
    else:
        library_size = _float(lib, "library_size")
    var transform = _transform_batches(args[6], b)
    var return_mean = Bool(py=args[7])
    var chunk = _opt_int(args[8], "batch_size", 1, 1024)
    var genes = _gene_positions(py_item(args, PythonObject(9)), cfg.genes, b)
    var return_dist = Bool(py=py_item(args, PythonObject(10)))
    var infer_ints: List[Int] = [code, chunk, n_samples, 1 if Bool(py=args[3]) else 0, 1 if return_mean else 0,
                                 1 if latent_library else 0, seed[0], seed[1], 1 if return_dist else 0]
    if code == SCVI_MARGINAL_LL:
        # lane ref-gaps-1: the tenth word, n_mc_samples_per_pass (args[12]); above n_mc_samples it is n_mc_samples
        infer_ints.append(_int(py_item(args, PythonObject(12)), "n_mc_samples_per_pass", 1))
    var infer_floats: List[Float64] = [library_size]
    var io = ScviInferOptions(infer_ints, infer_floats, transform, genes)
    var dims = PythonObject(None)
    var Gk = scvi_infer_width(cfg, io)
    var scored = code == SCVI_ELBO or code == SCVI_RECONSTRUCTION or code == SCVI_MARGINAL_LL
    if code == SCVI_LATENT:
        dims = Python.tuple(2, n, cfg.latent) if return_dist else Python.tuple(n, cfg.latent)
    elif scored:
        dims = Python.tuple(1) if return_mean else Python.tuple(n)
    elif code == SCVI_NORMALIZED and not return_mean and n_samples > 1:
        dims = Python.tuple(n_samples, n, Gk)  # scvi-tools: (samples, cells, genes)
    elif code == SCVI_PREDICTIVE and n_samples > 1:
        dims = Python.tuple(n, Gk, n_samples)  # scvi-tools: (cells, genes, samples)
    else:
        dims = Python.tuple(n, Gk)
    var out = _empty(np, dims)
    _ = scvi_infer[E](ex^, cfg, io, x, batch, labels, paddr, out[1])
    _ = args
    _ = counted[1]
    _ = params
    if code == SCVI_LATENT and return_dist:
        return Python.tuple(py_item(out[0], PythonObject(0)), py_item(out[0], PythonObject(1)))
    if scored:
        var value = py_call(b.float, py_item(out[0], PythonObject(0))) if return_mean else out[0]
        if code == SCVI_RECONSTRUCTION:
            var d = Python.dict()
            py_setitem(d, PythonObject("reconstruction_loss"), value)
            return d
        return value
    return out[0]


def scvi_latent_args(args: PythonObject) raises -> PythonObject:
    """fit_transform's second step (UNPACK): the mean latent representation of the fitted cells (scvi-tools'
    get_latent_representation defaults: give_mean, mc_samples 5000)."""
    return Python.tuple(args[0], args[1], args[2], PythonObject(True), PythonObject(SCVI_MC_SAMPLES), PythonObject(1.0),
                        PythonObject(None), PythonObject(True), PythonObject(None), PythonObject(None),
                        PythonObject(False), PythonObject(None))
