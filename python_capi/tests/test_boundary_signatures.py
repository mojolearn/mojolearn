# SPDX-License-Identifier: Apache-2.0
"""Signatures, keyword-only parameters, defaults, public names and module exports of the Python adapter (lane mrun-py,
2026-12-09; AGENTS.md part 5: signatures / keyword-only / `__all__` are Python's; part 2 "Parameters are what people
expect": the names and defaults are the reference library's, so code written for it keeps working).

Successor rows: checks-c 197, 216, 233, 472, 566, 642, 646, 650, 651, 658, 662, 781, 784, 981, 987; checks-fn 309,
320, 345, 669; checks-a 98 (numeric_mode in the signature), 211 (AgglomerativeClustering's linkage default). The
expected names are the reference APIs' (PyTorch's functional ops, ONNX's ScatterND / NonMaxSuppression, scikit-learn,
the old package's module tables), as the old tests pinned them.

PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import inspect
import warnings

import pytest

import mojolearn_capi as ml

ops = ml.ops

_CONV = ["self", "x", "weight", "bias", "stride", "padding", "dilation", "groups"]
_TRANSPOSE = ["self", "x", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]
_MAX = ["self", "x", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"]
_AVG = ["self", "x", "kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"]

SESSION_OPS = [
    ("conv1d", _CONV), ("conv2d", _CONV), ("conv3d", _CONV),
    ("conv_transpose1d", _TRANSPOSE), ("conv_transpose2d", _TRANSPOSE), ("conv_transpose3d", _TRANSPOSE),
    ("sequence_mask", ["self", "lengths", "max_length"]),
    ("topk", ["self", "x", "k", "axis", "largest", "sorted"]),
    ("gather", ["self", "x", "axis", "index"]),
    ("logsumexp", ["self", "x", "axis", "keepdims"]),
    ("cross_entropy", ["self", "logits", "codes", "reduction", "weight", "probabilities"]),
    ("max_pool1d", _MAX), ("max_pool2d", _MAX), ("max_pool3d", _MAX),
    ("avg_pool1d", _AVG[:-1]), ("avg_pool2d", _AVG), ("avg_pool3d", _AVG),
    ("adaptive_avg_pool1d", ["self", "x", "output_size"]),
    ("adaptive_avg_pool2d", ["self", "x", "output_size"]),
    ("adaptive_avg_pool3d", ["self", "x", "output_size"]),
    ("adaptive_max_pool1d", ["self", "x", "output_size", "return_indices"]),
    ("adaptive_max_pool2d", ["self", "x", "output_size", "return_indices"]),
    ("interpolate", ["self", "x", "size", "scale_factor", "mode", "align_corners", "recompute_scale_factor",
                     "antialias"]),
    ("pixel_shuffle", ["self", "x", "upscale_factor"]),
    ("pixel_unshuffle", ["self", "x", "downscale_factor"]),
    ("pad", ["self", "x", "pads", "value", "mode"]),
    ("batch_norm", ["self", "input", "running_mean", "running_var", "weight", "bias", "training", "momentum", "eps"]),
    ("group_norm", ["self", "input", "num_groups", "weight", "bias", "eps"]),
    ("instance_norm", ["self", "input", "running_mean", "running_var", "weight", "bias", "use_input_stats",
                       "momentum", "eps"]),
    ("prelu", ["self", "input", "weight"]),
    ("mish", ["self", "input"]),
    ("multi_head_attention", ["self", "query", "key", "value", "num_heads", "in_proj_weight", "in_proj_bias",
                              "out_proj_weight", "out_proj_bias", "key_lengths", "attn_mask", "is_causal",
                              "dropout_p", "training", "seed", "counter"]),
    ("positional_encoding", ["self", "x", "dropout_p", "training", "seed", "counter"]),
    ("smooth_l1_loss", ["self", "input", "target", "reduction", "beta"]),
    ("nll_loss", ["self", "input", "target", "weight", "ignore_index", "reduction"]),
    ("kl_div", ["self", "input", "target", "reduction", "log_target"]),
    ("binary_cross_entropy_with_logits", ["self", "input", "target", "weight", "reduction", "pos_weight"]),
    ("ctc_loss", ["self", "log_probs", "targets", "input_lengths", "target_lengths", "blank", "reduction",
                  "zero_infinity"]),
    ("selective_scan", ["self", "u", "delta", "A_log", "B", "C", "D"]),
    ("ssd_scan", ["self", "x", "dt", "A_log", "D"]),
    ("trapezoid_scan", ["self", "v", "k", "q", "dt", "A", "trap", "D", "heads"]),
    # per-step losses and recurrences (checks-c 233)
    ("mse", ["self", "prediction", "target", "reduction", "weight"]),
    ("mae", ["self", "prediction", "target", "reduction", "weight"]),
    ("huber", ["self", "prediction", "target", "delta", "reduction", "weight"]),
    ("bce_with_logits", ["self", "logits", "target", "reduction", "weight"]),
    ("lstm", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "c_0", "lengths", "reverse",
              "return_state", "weight_hr"]),
    ("gru", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "lengths", "reverse",
             "return_state"]),
    ("rnn", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "lengths", "reverse",
             "return_state"]),
    # scatter / segment (checks-c 216) and ONNX's ScatterND / NonMaxSuppression (checks-c 472)
    ("scatter_add", ["self", "x", "dim", "index", "src"]),
    ("segment_sum", ["self", "data", "segment_ids", "num_segments"]),
    ("segment_mean", ["self", "data", "segment_ids", "num_segments"]),
    ("segment_max", ["self", "data", "segment_ids", "num_segments"]),
    ("scatter_nd", ["self", "data", "indices", "updates", "reduction"]),
    ("non_max_suppression", ["self", "boxes", "scores", "max_output_boxes_per_class", "iou_threshold",
                             "score_threshold", "center_point_box"]),
]


@pytest.mark.parametrize("name,expected", SESSION_OPS, ids=[s[0] for s in SESSION_OPS])
def test_session_op_parameter_names(name, expected):
    assert list(inspect.signature(getattr(ops.Session, name)).parameters) == expected


def test_pool_defaults_are_torchs():
    p = inspect.signature(ops.Session.avg_pool2d).parameters
    assert (p["stride"].default, p["padding"].default, p["ceil_mode"].default, p["count_include_pad"].default,
            p["divisor_override"].default) == (None, 0, False, True, None)
    p = inspect.signature(ops.Session.max_pool3d).parameters
    assert (p["dilation"].default, p["return_indices"].default) == (1, False)


def test_sequential_compile_takes_param_groups_and_no_decay_defaulting_to_none():
    params = inspect.signature(ml.Sequential.compile).parameters
    assert params["param_groups"].default is None
    assert params["no_decay"].default is None


@pytest.mark.parametrize("name", ["StepLR", "ExponentialLR", "OneCycleLR", "ConstantLR", "WarmupLinearLR",
                                  "WarmupCosineLR", "Generator", "LayerNorm", "MoEBlock", "SGD", "Adam", "AdamW",
                                  "RMSprop", "Adagrad", "Lion", "Adafactor", "LAMB", "Adamax", "NAdam"])
def test_device_is_keyword_only_with_default_none(name):
    parameter = inspect.signature(getattr(ml, name).__init__).parameters["device"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


def test_every_signal_function_takes_device():
    module = ml.signal
    names = [n for n in dir(module) if not n.startswith("_") and inspect.isfunction(getattr(module, n))]
    assert names
    for name in names:
        assert "device" in inspect.signature(getattr(module, name)).parameters, name


@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier",
                                  "ExtraTreesRegressor"])
def test_numeric_mode_is_in_the_forest_signatures(name):
    assert "numeric_mode" in inspect.signature(getattr(ml, name)).parameters


def test_agglomerative_clusterings_default_linkage_is_ward():
    assert inspect.signature(ml.AgglomerativeClustering).parameters["linkage"].default == "ward"
    model = ml.AgglomerativeClustering()
    assert model.linkage == "ward"
    assert model.get_params()["linkage"] == "ward"


# ---- public names and module exports (checks-c 566, 781, 784; checks-fn 309, 320, 345)


@pytest.mark.parametrize("name", ["Conv3d", "ConvTranspose2d", "ConvTranspose3d", "Upsample"])
def test_layer_names_are_importable(name):
    assert isinstance(getattr(ml, name), type)
    assert name in ml.__all__


def test_the_package_exports_the_tokenizer_class_in_both_places():
    assert "BpeTokenizer" in ml.__all__
    assert "tokenizer" in ml.__all__
    assert ml.BpeTokenizer is ml.tokenizer.BpeTokenizer
    assert "BpeTokenizer" in ml.tokenizer.__all__


def test_gpt2_tokenizer_is_a_deprecated_alias():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        a = ml.GPT2Tokenizer
        b = ml.tokenizer.GPT2Tokenizer
    assert a is b is ml.tokenizer.BpeTokenizer
    msgs = [str(w.message) for w in seen if issubclass(w.category, DeprecationWarning)]
    assert len(msgs) >= 2 and all("renamed BpeTokenizer" in m for m in msgs), msgs
    assert "GPT2Tokenizer" not in ml.__all__


def test_pharmacometrics_holds_its_seven_names_and_shares_expm_with_linalg():
    pmx = ml.pharmacometrics
    assert set(pmx.__all__) == {"simulate", "vpc", "npde", "expm", "expm_multiply", "read_nmtran",
                                "NonlinearMixedEffects"}
    assert ml.NonlinearMixedEffects is pmx.NonlinearMixedEffects
    for gone in ("nlme", "pkpd"):
        assert not hasattr(ml, gone), gone


def test_pharmadev_exports_its_four_functions():
    assert set(ml.pharmadev.__all__) == {"nca", "bioequivalence", "drm", "pbpk_simulate"}


# ---- a schedule's Python call forms and attribute edits (checks-a 224, 225)


def test_a_schedules_keyword_and_arity_forms_are_pythons():
    schedule = ml.WarmupCosineLR(3e-4, warmup_steps=50, total_steps=900, min_lr=3e-5)
    assert float(schedule.lr_at(t=5)) == float(schedule.lr_at(5))
    assert int(schedule.bits_at(t=700)) == int(schedule.bits_at(700))
    with pytest.raises(TypeError, match="unexpected keyword argument 'step'"):
        schedule.lr_at(step=5)
    with pytest.raises(TypeError, match="multiple values for argument 't'"):
        schedule.lr_at(5, t=5)
    with pytest.raises(TypeError, match="missing 1 required positional argument: 't'"):
        schedule.bits_at()
    with pytest.raises(TypeError, match="takes 2 positional arguments but 3 were given"):
        schedule.lr_at(1, 2)


def test_an_edited_schedule_setting_is_used_by_the_next_call():
    schedule = ml.ConstantLR(1e-3, warmup_steps=10)
    before = float(schedule.lr_at(300))
    schedule.peak_lr = 2e-3
    after = float(schedule.lr_at(300))
    assert after != before
    assert after == float(ml.ConstantLR(2e-3, warmup_steps=10).lr_at(300))
    step = ml.StepLR(0.1, 70, 0.5)
    _ = step.lr_at(100)
    step.gamma = 0.25
    assert float(step.lr_at(100)) == float(ml.StepLR(0.1, 70, 0.25).lr_at(100))


# ---- get_params and attribute defaults as the reference libraries document them (checks-a 7, 185, 187, 193)


def test_causal_defaults_read_back_through_get_params():
    causal = ml.causal
    p = causal.DRLearner().get_params(deep=False)
    assert p["model_propensity"] == "auto" and p["model_regression"] == "auto" and p["cv"] == 2
    assert p["min_propensity"] == 1e-6 and p["random_state"] is None and p["model_final"] is None
    p = causal.IPWEstimator().get_params(deep=False)
    assert p["estimand"] == "ate" and p["weighting"] == "hajek" and p["propensity_model"] is None
    assert tuple(p["clip_bounds"]) == (1e-3, 0.999) and p["trim"] is None and p["alpha"] == 0.05
    assert p["device"] is None
    m = causal.LogisticRegressionPropensityModel().get_params(deep=False)
    assert m["C"] == 1.0 and m["penalty"] == "l2" and m["max_iter"] == 1000 and m["fit_intercept"] is True
    p = causal.NearestNeighborMatch().get_params(deep=False)
    assert p["caliper"] == 0.2 and p["replace"] is False and p["ratio"] == 1 and p["shuffle"] is True
    assert p["random_state"] is None and p["n_jobs"] == -1


def test_mcmc_defaults_follow_numpyro():
    import math
    bayes = ml.bayes
    import numpy as np
    model = bayes.MultivariateNormalModel(np.array([1.0, -1.0], dtype=np.float32),
                                          np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32))
    n = bayes.NUTS(model)
    assert (n.step_size, n.adapt_step_size, n.adapt_mass_matrix, n.dense_mass, n.target_accept_prob,
            n.max_tree_depth) == (1.0, True, True, False, 0.8, 10)
    h = bayes.HMC(model)
    assert h.num_steps is None and h.trajectory_length == pytest.approx(2 * math.pi)
    m = bayes.MCMC(n, num_warmup=10, num_samples=20)
    assert (m.num_chains, m.thinning, m.postprocess_fn, m.chain_method, m.progress_bar, m.jit_model_args,
            m.device) == (1, 1, None, "parallel", True, False, None)
    assert bayes.RandomWalkMetropolis(model).scale == 1.0


def test_vpc_takes_no_callback_keyword():
    assert not any("callback" in p or p.startswith("on_") for p in inspect.signature(ml.pharmacometrics.vpc).parameters)


# ---- lane api-fix (2026-12-09): the call forms the final API comparison found lost (api-parity2-a / -b / -c), each
# in the old package's signature (git 216b2387dc bindings/mojolearn/...)


def _params(fn):
    return [(p.name, p.kind.name, p.default) for p in inspect.signature(fn).parameters.values()]


_PK, _KO, _VP, _VK = "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY", "VAR_POSITIONAL", "VAR_KEYWORD"
_E = inspect.Parameter.empty


@pytest.mark.parametrize("name", ["Mamba1Block", "Mamba2Block", "Mamba3Block", "TransformerBlock"])
def test_a_blocks_to_takes_the_device_by_position(name):
    # old _mamba_impl.py:308 / _transformer_impl.py:536 `to(*args, **kwargs)`: block.to("cpu")
    got = _params(getattr(ml, name).to)[:3]
    assert got == [("self", _PK, _E), ("device", _PK, None), ("dtype", _PK, None)]


@pytest.mark.parametrize("name", ["Mamba1Block", "Mamba2Block", "Mamba3Block"])
def test_a_block_is_callable_as_its_forward(name):
    # old `__call__ = forward` (_mamba_impl.py:552, :857, :1238)
    cls = getattr(ml, name)
    assert cls.__call__ is cls.forward


def test_causal_lm_is_callable_as_its_forward():
    # old models/causal_lm.py:247 `__call__ = forward`
    assert ml.models.CausalLM.__call__ is ml.models.CausalLM.forward


def test_batch_feed_and_rate_table_take_their_step_by_position():
    # old cross_vendor.py:125, :134
    assert [n for n, _k, _d in _params(ml.cross_vendor.BatchFeed.__call__)] == ["self", "step", "shard"]
    assert [k for _n, k, _d in _params(ml.cross_vendor.BatchFeed.__call__)] == [_PK, _PK, _PK]
    assert _params(ml.cross_vendor.LearningRateTable.__call__) == [("self", _PK, _E), ("step", _PK, _E)]


def test_hdbscan_functions_keep_the_hdbscan_librarys_names():
    # old hdbscan.py:314, :366, :421
    assert _params(ml.hdbscan.approximate_predict) == [
        ("clusterer", _PK, _E), ("points_to_predict", _PK, _E), ("device", _KO, None)]
    assert _params(ml.hdbscan.membership_vector) == [
        ("clusterer", _PK, _E), ("points_to_predict", _PK, _E), ("batch_size", _PK, 4096), ("device", _KO, None)]
    assert _params(ml.hdbscan.all_points_membership_vectors) == [
        ("clusterer", _PK, _E), ("batch_size", _PK, 4096), ("device", _KO, None)]


def test_sequential_add_takes_the_layers_arguments():
    # old _x_sequence_model.py:247 `add(self, kind, *args, **kwargs)`
    assert _params(ml.Sequential.add) == [("self", _PK, _E), ("kind", _PK, _E), ("args", _VP, _E),
                                          ("kwargs", _VK, _E)]


def test_sequential_load_takes_numeric_mode_and_device_by_position():
    # old _x_sequence_model.py:3344 `load(cls, path, numeric_mode=None, device=None)`
    # (a named constructor's left-out value is its "not given" sentinel: the names and kinds are the form)
    assert [(n, k) for n, k, _d in _params(ml.Sequential.load)] == [("path", _PK), ("numeric_mode", _PK),
                                                                     ("device", _PK)]


def test_star_arguments_of_the_session_and_sequential():
    # old ops.py:1644, :2352, :2880; _x_sequence_model.py:752
    Session = ml.ops.Session
    assert _params(Session.checkpoint)[:3] == [("self", _PK, _E), ("segment", _PK, _E), ("inputs", _VP, _E)]
    assert [n for n, _k, _d in _params(Session.checkpoint)[3:]] == ["params", "counter", "recompute"]
    assert _params(Session.custom) == [("self", _PK, _E), ("op", _PK, _E), ("inputs", _VP, _E)]
    assert _params(Session.einsum) == [("self", _PK, _E), ("equation", _PK, _E), ("operands", _VP, _E)]
    assert _params(ml.Sequential.parallel) == [("self", _PK, _E), ("branches", _VP, _E)]


def test_sequential_fit_takes_the_graph():
    # old _x_sequence_model.py:2747-2749 `fit(..., graph=None)`
    assert ("graph", _KO, None) in _params(ml.Sequential.fit)


def test_program_fit_if_takes_its_targets_array():
    # old ops.py:4295 `fit_if(self, condition, otherwise, *arrays, targets=None, optimizer, ...)`
    got = _params(ml.ops.Program.fit_if)
    assert got[:4] == [("self", _PK, _E), ("condition", _PK, _E), ("otherwise", _PK, _E), ("arrays", _VP, _E)]
    assert ("targets", _KO, None) in got and ("optimizer", _KO, _E) in got


def test_parallel_causal_lm_takes_the_causal_lm_keywords():
    # old models/parallel_causal_lm.py:101 `(plan, weights, *, layer_devices, **kwargs)`
    got = [(n, k) for n, k, _d in _params(ml.models.ParallelCausalLM.__init__)]
    assert {("layer_devices", _KO), ("weight_format", _KO), ("max_positions", _KO), ("numeric_profile", _KO)} <= set(got)


def test_causal_lm_check_names_its_ids():
    # old models/causal_lm.py:327 `check(self, ids, *, method=None)`
    assert _params(ml.models.CausalLM.check)[:3] == [("self", _PK, _E), ("ids", _PK, _E), ("method", _KO, None)]


def test_vendor_used_takes_numeric_mode():
    # old _survx_rsf.py:148 `vendor_used(self, *, numeric_mode=None)`
    assert _params(ml.RandomSurvivalForest.vendor_used) == [("self", _PK, _E), ("numeric_mode", _KO, None)]


def test_kernel_pca_fit_transform_takes_fit_params():
    # old _decomp_kernel_pca.py:159 `fit_transform(self, X, y=None, **params)`
    assert _params(ml.KernelPCA.fit_transform)[-1] == ("params", _VK, _E)


def test_medimage_predict_labels_is_a_module_function():
    # old adapters/medimage.py:338 `predict_labels(model, X, *, device=None, dtype="float32")`
    got = [n for n, _k, _d in _params(ml.adapters.medimage.predict_labels)]
    assert got[:2] == ["model", "X"] and "device" in got and "dtype" in got


def test_the_tuple_defaults_are_tuples():
    # old _x_sequence_mlp.py:44, medimg.py:608 / :662, model_selection.py:1986, mcrisk.py:854-932
    assert inspect.signature(ml.MLPClassifier).parameters["hidden_layer_sizes"].default == (100,)
    assert inspect.signature(ml.MLPRegressor).parameters["hidden_layer_sizes"].default == (100,)
    for fn in (ml.medimg.register_rigid, ml.medimg.register_affine):
        ps = inspect.signature(fn).parameters
        assert ps["shrink_factors"].default == (4, 2, 1) and ps["smoothing_sigmas"].default == (2.0, 1.0, 0.0)
    assert inspect.signature(ml.model_selection.learning_curve).parameters["train_sizes"].default == (
        0.1, 0.325, 0.55, 0.775, 1.0)
    # (fix-py audit: cdf is the ARCHIMEDEAN copulas' only, as in the old package, e8b04101e1^ bindings/mojolearn/
    # mcrisk.py:929 `_ArchimedeanCopula.cdf`; GaussianCopula never had one: it was asked of GaussianCopula here)
    for cls, methods in ((ml.mcrisk.GaussianCopula, ("rvs", "logpdf", "pdf")),
                         (ml.mcrisk.ClaytonCopula, ("rvs", "logpdf", "pdf", "cdf"))):
        for method in methods:
            assert inspect.signature(getattr(cls, method)).parameters["args"].default == ()


@pytest.mark.parametrize("name", ["delta", "gamma", "vega", "theta", "rho", "implied_volatility"])
def test_the_greeks_dividend_yield_defaults_to_zero(name):
    # old mcrisk.py:150-309 `q=0.0`
    assert inspect.signature(getattr(ml.mcrisk, name)).parameters["q"].default == 0.0


def test_model_families_keep_the_old_index_positions():
    # old models/config.py:160 `model_type -> (plan_fn, tokenizer, note)`: [1] the tokenizer, [2] the note
    row = ml.models.FAMILIES["llama"]
    assert len(row) == 3 and row[0] is None
    assert row[1] == "bytelevel-bpe (Llama 3) or sentencepiece (Llama 2, refused)"
    assert row[2] == "Llama 2/3, TinyLlama, SmolLM, SmolLM2 (model_type llama)"


@pytest.mark.parametrize("cls, name", [("MaxPool2d", "indices_"), ("BaggingClassifier", "estimators_"),
                                       ("SGD", "exp_avg"), ("Adam", "exp_avg_sq"), ("RMSprop", "state"),
                                       ("Adafactor", "state")])
def test_a_property_setter_is_not_shadowed_by_its_attribute(cls, name):
    # api-parity2-a row 22: the setter was emitted before the attribute descriptor of its name, which replaced it
    assert type(vars(getattr(ml, cls))[name]).__name__ == "_PropertySetter"
