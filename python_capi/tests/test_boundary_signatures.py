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
