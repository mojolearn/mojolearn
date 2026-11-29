# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SCVI DOOR (lane scvi-2, 2026-11-29): UNPACK and PACK of the one binding call of each public SCVI method
# (python/mojolearn/_scvi.py). UNPACK reads the estimator's settings (its instance dictionary) and the arrays'
# descriptors into typed Mojo values (autograd/scvi_model.mojo ScviConfig, ScviFitOptions, ScviInferOptions,
# CastIn); RUN is autograd/scvi_model.mojo scvi_fit / scvi_infer on the binding's executor; PACK writes the fitted
# state and the results as NumPy arrays. Nothing here computes on data: the arrays are read in place by the RUN
# uploads; the only NumPy calls allocate the result arrays (`numpy.empty`) and view the fitted vector.
#
# op 0 fit(X, batch, labels) -> the model; op 1..5 the inference methods (autograd/scvi_model.mojo SCVI_LATENT
# ..), args (X, batch, labels, give_mean, n_samples, library_size, transform_batch, return_mean, batch_size).
from std.python import Python, PythonObject
from std.memory import unsafe_memcpy
from sequence.exec_trait import Exec
from core.cast_in import CastIn, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from autograd.rankn import ShapeN
from bindings.py_balanced import py_call, py_item, py_setitem, py_setattr
from providers.python.autograd_program_pyapi_door import array_input
from autograd.scvi_model import (
    ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, scvi_fit, scvi_infer, scvi_param_count,
    SCVI_LATENT, SCVI_NORMALIZED, SCVI_PREDICTIVE, SCVI_ELBO, SCVI_RECONSTRUCTION,
    SCVI_DISP_GENE, SCVI_DISP_GENE_BATCH, SCVI_DISP_GENE_LABEL, SCVI_DISP_GENE_CELL,
    SCVI_LIK_ZINB, SCVI_LIK_NB, SCVI_LIK_POISSON, SCVI_LATENT_NORMAL, SCVI_LATENT_LN,
)

comptime SCVI_FIT = 0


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


def _counts(v: PythonObject) raises -> CastIn:
    var parsed = array_input(v, "X")
    if parsed[1].ndim != 2:
        raise Error("ValueError: SCVI: X must be a (n_cells, n_genes) array of counts")
    return parsed[0]


def _config_words(f: PythonObject, genes: Int, batches: Int, labels: Int) raises -> Tuple[List[Int], List[Float64]]:
    """The model words of the estimator's settings (scvi-tools SCVI / VAE names)."""
    var disp: List[String] = ["gene", "gene-batch", "gene-label", "gene-cell"]
    var lik: List[String] = ["zinb", "nb", "poisson"]
    var lat: List[String] = ["normal", "ln"]
    var norm: List[String] = ["none", "encoder", "decoder", "both"]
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


def scvi_call_py[E: Exec & Movable & Deinitable](
    var ex: E, op: PythonObject, model: PythonObject, args: PythonObject,
) raises -> PythonObject:
    """SCVI's one binding call: op 0 fit, 1..5 the inference methods (header)."""
    var code = Int(py=op)
    var b = Python.import_module("builtins")
    var np = Python.import_module("numpy")
    var f = py_call(b.vars, model)
    var x = _counts(args[0])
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
    if _is_none(py_call(b.getattr, model, PythonObject("params_"), PythonObject(None))):
        raise Error("NotFittedError: this SCVI instance is not fitted yet; call fit first")
    var cw = _config_words(f, Int(py=_word(f, "n_genes_")), Int(py=_word(f, "n_batch_")), Int(py=_word(f, "n_labels_")))
    var cfg = ScviConfig(cw[0], cw[1])
    var params = py_call(np.ascontiguousarray, _word(f, "params_"), dtype=PythonObject("float32"))
    if Int(py=params.size) != scvi_param_count(cfg):
        raise Error("ValueError: SCVI: params_ does not match the model's settings")
    var paddr = Int(py=py_item(py_item(params.__array_interface__, PythonObject("data")), PythonObject(0)))
    var n = x.rows
    var n_samples = _int(args[4], "n_samples", 1)
    var lib = args[5]
    var latent_library = False
    var library_size = 1.0
    if Bool(py=py_call(b.isinstance, lib, b.str)):
        if String(py=lib) != "latent":
            raise Error("ValueError: SCVI: library_size must be a number or 'latent'")
        latent_library = True
    else:
        library_size = _float(lib, "library_size")
    var tb = _opt_int(args[6], "transform_batch", 0, -1)
    var return_mean = Bool(py=args[7])
    var chunk = _opt_int(args[8], "batch_size", 1, 1024)
    var infer_ints: List[Int] = [code, chunk, n_samples, 1 if Bool(py=args[3]) else 0, 1 if return_mean else 0, tb,
                                 1 if latent_library else 0, seed[0], seed[1]]
    var infer_floats: List[Float64] = [library_size]
    var io = ScviInferOptions(infer_ints, infer_floats)
    var dims = PythonObject(None)
    var G = cfg.genes
    if code == SCVI_LATENT:
        dims = Python.tuple(n, cfg.latent)
    elif code == SCVI_ELBO or code == SCVI_RECONSTRUCTION:
        dims = Python.tuple(1)
    elif (code == SCVI_NORMALIZED and not return_mean and n_samples > 1) or (code == SCVI_PREDICTIVE and n_samples > 1):
        dims = Python.tuple(n_samples, n, G)
    else:
        dims = Python.tuple(n, G)
    var out = _empty(np, dims)
    _ = scvi_infer[E](ex^, cfg, io, x, batch, labels, paddr, out[1])
    _ = args
    _ = params
    if code == SCVI_ELBO or code == SCVI_RECONSTRUCTION:
        return py_call(b.float, py_item(out[0], PythonObject(0)))
    return out[0]


comptime SCVI_FIT_TRANSFORM = 6


def scvi_latent_args(args: PythonObject) raises -> PythonObject:
    """fit_transform's second step (UNPACK): the mean latent representation of the fitted cells."""
    return Python.tuple(args[0], args[1], args[2], True, 1, 1.0, PythonObject(None), True, PythonObject(None))
