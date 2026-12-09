# SPDX-License-Identifier: Apache-2.0
"""The `device=` boundary of the public functions and estimators: what the old package's bindings/mojolearn/tests/
test_vdf_metrics_device.py, test_vdf_misc_device.py, test_vdf2_public_device.py, test_vdf2_tokmodel_device.py,
test_vdf_linalg_device.py, test_vdf_meta_device.py, test_vdf_msel_device.py, test_vdf_parallel_device.py,
test_vdf_sched_device.py, test_vdf_seq_device.py and test_vdf_tail_d_device.py (last at e8b04101e1^) checked there and
no current file did (audit parity-tests E, chunk 7): the keyword is keyword-only with default None, an unknown word
('tpu', 0, 'GPU') is refused in the shared words before any work, 'gpu' on a CPU-only installation is refused in the
estimators' words, 'cpu' is admitted, the device a splitter / schedule / estimator was given is stored (get_params,
clone, pickle, config), a member or schedule built for the other side is refused in words naming both, a Python
schedule is refused, and the GPU side of the tokenizers answers the CPU side's ids and words.

Words and exception classes only: the numbers of both sides are the core verify's and the native checks'. The old
TrainDeviceArray / SequenceDeviceTensor / DeviceRows / _device_table tests were of old Python objects (see the audit
report). No expected value is computed with NumPy. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import inspect
import json
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

BAD = "device must be 'gpu', 'cpu' or None"
GPU_ABSENT = "needs a GPU build of mojolearn"
MISMATCH = "was constructed with device='cpu'; give both the same device, or leave one of them None"
COLUMN = ml.column()
GPU = COLUMN["device"] != "cpu"
SIDE = "gpu" if GPU else "cpu"
IDENTICAL = COLUMN["numeric_mode"] == "identical"


def _get(module, name):
    """`mojolearn.<module>.<name>`, else the top-level `mojolearn.<name>` (the package keeps every name top-level)."""
    m = getattr(ml, module, None)
    found = getattr(m, name, None) if m is not None else None
    return found if found is not None else getattr(ml, name)


def _keyword_only_none(callable_):
    parameter = inspect.signature(callable_).parameters["device"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


def _a():
    return np.ones((2, 2), dtype=np.float32)


# ---------------------------------------------------------------- metrics (lane vdf-metrics)

METRICS = sorted(set(ml.metrics.__all__) | {"regression_report", "ranking_report"})


def _metric_call(name, device):
    function = _get("metrics", name)
    positional, keywords = [], {}
    for parameter in inspect.signature(function).parameters.values():  # driver-loop: over the parameters
        if parameter.default is not inspect.Parameter.empty:
            continue
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            keywords[parameter.name] = None
        else:
            positional.append(None)
    return function(*positional, device=device, **keywords)


@pytest.mark.parametrize("name", METRICS)
def test_metric_device_is_keyword_only_and_defaults_to_none(name):
    _keyword_only_none(_get("metrics", name))


@pytest.mark.parametrize("name", METRICS)
@pytest.mark.parametrize("bad", ["tpu", 0])
def test_metric_unknown_device_is_refused_first(name, bad):
    with pytest.raises(ValueError, match=BAD):
        _metric_call(name, bad)


@pytest.mark.parametrize("name", METRICS)
def test_metric_gpu_on_a_cpu_only_installation(name):
    if GPU:
        try:
            _metric_call(name, "gpu")
        except Exception as error:  # the metric's own refusal of the None inputs
            assert "device must be" not in str(error) and GPU_ABSENT not in str(error)
    else:
        with pytest.raises(ValueError, match="device='gpu' needs a GPU build"):
            _metric_call(name, "gpu")


# ---------------------------------------------------------------- misc (lane vdf-misc)

def test_spectral_embedding_cpu_is_never_refused_for_the_device():
    x = np.arange(24, dtype=np.float32).reshape(8, 3) % 5
    try:
        ml.manifold.spectral_embedding(x, n_components=2, device="cpu")
    except Exception as error:
        assert "device=" not in str(error)


# ---------------------------------------------------------------- pretokenize, prepare, linalg_fast (lane vdf2-public)

def test_pretokenize_and_prepare_take_keyword_only_device():
    _keyword_only_none(ml.models.tokenizer.pretokenize)
    _keyword_only_none(ml.lm_corpus.prepare)


@pytest.mark.parametrize("bad", ["tpu", 0, "GPU"])
def test_pretokenize_refuses_a_bad_word_before_reading_the_data(bad):
    with pytest.raises(ValueError, match=BAD):
        ml.models.tokenizer.pretokenize(object(), "gpt2", device=bad)


@pytest.mark.parametrize("bad", ["tpu", 0])
def test_prepare_refuses_a_bad_word_before_reading_any_file(bad, tmp_path):
    with pytest.raises(ValueError, match=BAD):
        ml.lm_corpus.prepare(tmp_path / "absent.txt", cache_dir=tmp_path, device=bad)


@pytest.mark.skipif(GPU, reason="a CPU-only installation refuses device='gpu'")
def test_pretokenize_and_prepare_gpu_on_cpu_only_are_refused(tmp_path):
    with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn"):
        ml.models.tokenizer.pretokenize(b"a b", "gpt2", device="gpu")
    with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn"):
        ml.lm_corpus.prepare(tmp_path / "absent.txt", cache_dir=tmp_path, device="gpu")


@pytest.mark.skipif(not GPU, reason="the GPU side runs only on a GPU installation")
def test_prepare_gpu_reads_the_corpus_like_the_host_side(tmp_path):
    with pytest.raises(Exception) as refused:
        ml.lm_corpus.prepare(tmp_path / "absent.txt", cache_dir=tmp_path, device="gpu")
    assert "is not available for mojolearn.lm_corpus.prepare" not in str(refused.value)


def test_pretokenize_returns_a_list_of_ints_and_refuses_an_unknown_pattern():
    for device in ("cpu", "gpu") if GPU else ("cpu",):  # driver-loop: over the installation's sides
        cut = ml.models.tokenizer.pretokenize(b"Hello world", "llama3", device=device)
        assert type(cut) is list and all(type(offset) is int for offset in cut)
        with pytest.raises(ValueError, match="unknown pattern"):
            ml.models.tokenizer.pretokenize(b"Hello world", "gpt3", device=device)


def test_linalg_fast_answers_on_every_installation():
    assert callable(ml.linalg_fast.has_bf16)
    if not GPU:
        assert ml.linalg_fast.has_bf16() is False


# ---------------------------------------------------------------- models.Tokenizer (lane vdf2-tokmodel)

def _hf_tokens():
    tokens = [bytes([b]) for b in range(256)]
    tokens += [b"th", b"he", b"the", b" t", b" the", b"in", b"ing", b"ll", b"'s"]
    merges = [(b"t", b"h"), (b"h", b"e"), (b"th", b"e"), (b" ", b"t"), (b" t", b"he"), (b"i", b"n"),
              (b"in", b"g"), (b"l", b"l"), (b"'", b"s")]
    return tokens, merges


def _hf(pattern, device=None):
    tokens, merges = _hf_tokens()
    added = {"<|endoftext|>": 300, "<|end": 301, "aa": 302}
    return ml.models.Tokenizer(tokens, merges, pattern=pattern, added=added, device=device)


TEXTS = ["the cat's hat<|endoftext|>the thing", "aaaaa <|end<|endoftext|>", "  in\n\n the  ", "", "x"]


def test_model_tokenizer_device_signatures():
    _keyword_only_none(ml.models.Tokenizer.__init__)
    _keyword_only_none(ml.models.Tokenizer.from_pretrained)


@pytest.mark.parametrize("bad", ["tpu", 0, "GPU"])
def test_model_tokenizer_from_pretrained_refuses_a_bad_word_first(bad, tmp_path):
    with pytest.raises(ValueError, match=BAD):
        ml.models.Tokenizer.from_pretrained(tmp_path / "absent", device=bad)


@pytest.mark.parametrize("bad", ["tpu", 0])
def test_model_tokenizer_constructor_refuses_a_bad_word(bad):
    with pytest.raises(ValueError, match=BAD):
        _hf("gpt2", device=bad)


@pytest.mark.parametrize("device", [None, "cpu"])
def test_model_tokenizer_device_is_stored_as_given(device):
    assert _hf("gpt2", device=device).device == device


@pytest.mark.skipif(GPU, reason="a CPU-only installation refuses device='gpu'")
def test_model_tokenizer_gpu_on_cpu_only_is_refused_before_reading_any_file(tmp_path):
    with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn"):
        ml.models.Tokenizer.from_pretrained(tmp_path / "absent", device="gpu")


@pytest.mark.skipif(not GPU, reason="the GPU side runs only on a GPU installation")
@pytest.mark.parametrize("pattern", ["gpt2", "llama3", "qwen2"])
def test_model_tokenizer_gpu_gives_the_cpu_ids_and_bytes(pattern):
    cpu = _hf(pattern, device="cpu")
    gpu = _hf(pattern, device="gpu")
    assert gpu.device == "gpu"
    for text in TEXTS:  # driver-loop: over the texts
        for allow in (False, True):
            ids = list(cpu.encode(text, allow_special=allow))
            assert list(gpu.encode(text, allow_special=allow)) == ids
            assert gpu.decode_bytes(ids) == cpu.decode_bytes(ids)
            assert gpu.decode(ids) == cpu.decode(ids)


@pytest.mark.skipif(not GPU, reason="the GPU side runs only on a GPU installation")
def test_model_tokenizer_gpu_decode_refuses_a_bad_id_in_the_cpu_words():
    with pytest.raises(ValueError) as host:
        _hf("gpt2", device="cpu").decode_bytes([5, 299, 7])
    with pytest.raises(ValueError) as device:
        _hf("gpt2", device="gpu").decode_bytes([5, 299, 7])
    assert str(device.value) == str(host.value)


@pytest.mark.skipif(not GPU, reason="the GPU side runs only on a GPU installation")
def test_model_tokenizer_from_pretrained_gpu_gives_the_cpu_ids(tmp_path):
    tokens, merges = _hf_tokens()
    table = {}
    for b in list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)):
        table[b] = chr(b)
    extra = 0
    for b in range(256):  # driver-loop: GPT-2's byte-to-unicode spelling (layout of the file)
        if b not in table:
            table[b] = chr(256 + extra)
            extra += 1

    def spell(raw):
        return "".join(table[b] for b in raw)

    data = {"model": {"type": "BPE", "vocab": {spell(t): i for i, t in enumerate(tokens)},
                      "merges": [spell(a) + " " + spell(b) for a, b in merges]},
            "pre_tokenizer": {"type": "ByteLevel"}, "decoder": {"type": "ByteLevel"},
            "added_tokens": [{"content": "<|endoftext|>", "id": 300}]}
    (tmp_path / "tokenizer.json").write_text(json.dumps(data))
    cpu = ml.models.Tokenizer.from_pretrained(tmp_path, device="cpu")
    gpu = ml.models.Tokenizer.from_pretrained(tmp_path, device="gpu")
    assert gpu.device == "gpu"
    for text in TEXTS:  # driver-loop: over the texts
        assert list(gpu.encode(text, allow_special=True)) == list(cpu.encode(text, allow_special=True))


# ---------------------------------------------------------------- linear algebra, low bit, training (lane vdf-linalg)

LINALG_CALLS = [
    ("linalg", "matmul", lambda f, d: f(_a(), _a(), device=d)),
    ("linalg", "to_bf16", lambda f, d: f(_a(), device=d)),
    ("linalg", "from_bf16", lambda f, d: f(np.zeros((2, 2), np.uint16), device=d)),
    ("linalg", "quantize_int8", lambda f, d: f(_a(), device=d)),
    ("linalg", "dequantize_int8", lambda f, d: f(np.zeros((2, 2), np.int8), np.zeros(2, np.int32), device=d)),
    ("linalg", "matmul_bf16", lambda f, d: f(_a(), np.zeros((2, 2), np.uint16), device=d)),
    ("linalg", "matmul_int8", lambda f, d: f(_a(), _a(), device=d)),
    ("linalg", "quantize_int15", lambda f, d: f(_a(), device=d)),
    ("linalg", "dequantize_int15", lambda f, d: f(np.zeros((2, 2), np.int8), np.zeros((2, 2), np.int8),
                                                   np.zeros(2, np.int32), device=d)),
    ("linalg", "matmul_int15", lambda f, d: f(_a(), _a(), device=d)),
    ("linalg", "qr", lambda f, d: f(_a(), device=d)),
    ("linalg", "eigh", lambda f, d: f(_a(), device=d)),
    ("linalg", "svdvals", lambda f, d: f(_a(), device=d)),
    ("linalg", "svd", lambda f, d: f(_a(), device=d)),
    ("lowbit", "widen_bf16", lambda f, d: f(np.zeros((2, 2), np.uint16), device=d)),
    ("lowbit", "pack_one", lambda f, d: f(_a(), "bfloat16", device=d)),
    ("lowbit", "materialize_one", lambda f, d: f(_a(), device=d)),
    ("lowbit", "pack", lambda f, d: f({"w": _a()}, "bfloat16", device=d)),
    ("lowbit", "unpack", lambda f, d: f({"w": _a()}, device=d)),
    ("", "lu_factor", lambda f, d: f(_a(), device=d)),
    ("", "solve", lambda f, d: f(_a(), _a(), device=d)),
    ("", "lstsq", lambda f, d: f(_a(), _a(), device=d)),
    ("", "randomized_svd", lambda f, d: f(_a(), 1, device=d)),
    ("", "sparse_encode", lambda f, d: f(_a(), _a(), device=d)),
    ("training", "clip_grad_norm_", lambda f, d: f([_a()], 1.0, device=d)),
    ("training", "cross_entropy", lambda f, d: f(_a(), np.zeros(2, np.int64), device=d)),
    ("training", "accumulate_grads", lambda f, d: f([[_a()]], [1], device=d)),
    ("training", "embedding_forward", lambda f, d: f(_a(), np.zeros(2, np.int64), device=d)),
    ("training", "rms_norm_forward", lambda f, d: f(_a(), np.ones(2, np.float32), 1e-5, device=d)),
    ("training", "linear_forward", lambda f, d: f(_a(), _a(), device=d)),
    ("training", "linear_backward", lambda f, d: f(_a(), _a(), _a(), device=d)),
    ("training", "chunked_lm_head_loss", lambda f, d: f(_a(), _a(), np.zeros(2, np.int64), device=d)),
    ("training", "residual_dropout", lambda f, d: f(_a(), _a(), device=d)),
    ("training", "residual_dropout_backward", lambda f, d: f(_a(), device=d)),
    ("cross_vendor", "fold_pair", lambda f, d: f(np.ones(2, np.float32), np.ones(2, np.float32), device=d)),
    ("cross_vendor", "ordered_fold", lambda f, d: f([np.ones(2, np.float32)], device=d)),
]
LINALG_SIGNATURES_ONLY = [("linalg_fast", "matmul_fused"), ("training", "mlp_inference_sessions"),
                          ("training", "embedding_backward"), ("training", "rms_norm_backward"), ("", "lu_solve")]
LINALG_IDS = [m + "." + n if m else n for m, n, _ in LINALG_CALLS]


@pytest.mark.parametrize("module,name", [(m, n) for m, n, _ in LINALG_CALLS] + LINALG_SIGNATURES_ONLY)
def test_linalg_signature_has_keyword_only_device(module, name):
    _keyword_only_none(_get(module, name))


@pytest.mark.parametrize("bad", ["tpu", 0, "GPU"])
@pytest.mark.parametrize("module,name,call", LINALG_CALLS, ids=LINALG_IDS)
def test_linalg_bad_word_is_refused(module, name, call, bad):
    with pytest.raises(ValueError, match=BAD):
        call(_get(module, name), bad)


@pytest.mark.parametrize("name", ["state_hash", "trainer_state_hash"])
def test_cross_vendor_digests_take_no_device(name):
    assert "device" not in inspect.signature(_get("cross_vendor", name)).parameters


@pytest.mark.skipif(GPU, reason="CPU-only installation check")
@pytest.mark.parametrize("module,name,call", LINALG_CALLS, ids=LINALG_IDS)
def test_linalg_gpu_on_cpu_only_installation_is_refused(module, name, call):
    with pytest.raises(ValueError, match=GPU_ABSENT):
        call(_get(module, name), "gpu")


@pytest.mark.skipif(not GPU or IDENTICAL, reason="GPU fast-mode installation check")
def test_matmul_fused_cpu_beside_gpu_is_refused():
    with pytest.raises(ValueError, match="device='cpu' is not available for mojolearn.linalg_fast.matmul_fused"):
        ml.linalg_fast.matmul_fused(_a(), _a(), device="cpu")


# ---------------------------------------------------------------- meta-estimators (lane vdf-meta)

def _tree(name, **params):
    return getattr(ml, name)(max_depth=2, **params)


META_BUILD = {
    "VotingClassifier": lambda **m: ml.VotingClassifier([("a", _tree("DecisionTreeClassifier", **m))]),
    "VotingRegressor": lambda **m: ml.VotingRegressor([("a", _tree("DecisionTreeRegressor", **m))]),
    "StackingClassifier": lambda **m: ml.StackingClassifier([("a", _tree("DecisionTreeClassifier", **m))], cv=2),
    "StackingRegressor": lambda **m: ml.StackingRegressor([("a", _tree("DecisionTreeRegressor", **m))], cv=2),
    "MultiOutputClassifier": lambda **m: ml.MultiOutputClassifier(_tree("DecisionTreeClassifier", **m)),
    "MultiOutputRegressor": lambda **m: ml.MultiOutputRegressor(_tree("DecisionTreeRegressor", **m)),
    "OneVsRestClassifier": lambda **m: ml.OneVsRestClassifier(_tree("DecisionTreeClassifier", **m)),
    "CalibratedClassifierCV": lambda **m: ml.CalibratedClassifierCV(_tree("DecisionTreeClassifier", **m), cv=2),
    "OneClassSVM": lambda **m: ml.OneClassSVM(),
}
META_CLASSES = sorted(META_BUILD)
META = [c for c in META_CLASSES if c != "OneClassSVM"]
MULTI = ("MultiOutputClassifier", "MultiOutputRegressor")
REGRESSORS = ("VotingRegressor", "StackingRegressor", "MultiOutputRegressor")


def _meta_data(name):
    rng = np.random.default_rng(0)
    x = rng.random((24, 3), dtype=np.float32)
    if name in MULTI:
        y = np.stack([(x[:, 0] > 0.5), (x[:, 1] > 0.5)], axis=1)
        return x, (y.astype(np.float32) if name in REGRESSORS else y.astype(np.int64))
    if name in REGRESSORS:
        return x, x[:, 0].astype(np.float32)
    return x, (x[:, 0] > 0.5).astype(np.int64)


@pytest.mark.parametrize("name", META_CLASSES)
def test_meta_device_is_a_parameter_defaulting_to_none(name):
    _keyword_only_none(getattr(ml, name).__init__)
    assert META_BUILD[name]().get_params()["device"] is None


@pytest.mark.parametrize("name", META_CLASSES)
@pytest.mark.parametrize("word", ["tpu", 0])
def test_meta_bad_word_is_refused_in_the_shared_words(name, word):
    with pytest.raises(ValueError, match=BAD):
        META_BUILD[name]().set_params(device=word)


@pytest.mark.parametrize("name", META_CLASSES)
def test_meta_cpu_is_admitted_on_every_installation(name):
    assert META_BUILD[name]().set_params(device="cpu").get_params()["device"] == "cpu"


@pytest.mark.skipif(GPU, reason="holds on a CPU-only installation only")
@pytest.mark.parametrize("name", META_CLASSES)
def test_meta_gpu_on_a_cpu_only_installation_is_refused(name):
    with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn"):
        META_BUILD[name]().set_params(device="gpu")


@pytest.mark.skipif(not GPU, reason="holds on a GPU installation only")
@pytest.mark.parametrize("name", META)
def test_meta_member_with_another_explicit_device_is_refused_before_the_fit(name):
    x, y = _meta_data(name)
    model = META_BUILD[name](device="gpu").set_params(device="cpu")
    with pytest.raises(ValueError, match=name + " was given device='cpu' but its estimator DecisionTree"
                                              "(Classifier|Regressor) was constructed with device='gpu'"):
        model.fit(x, y)


@pytest.mark.skipif(not GPU, reason="holds on a GPU installation only")
def test_meta_nested_refusal_names_the_meta_estimator_that_handed_the_device():
    x, y = _meta_data("VotingClassifier")
    inner = ml.StackingClassifier([("a", _tree("DecisionTreeClassifier", device="gpu"))], cv=2)
    outer = ml.VotingClassifier([("s", inner)], device="cpu")
    with pytest.raises(ValueError, match="VotingClassifier was given device='cpu', handed to StackingClassifier, "
                                         "but its estimator DecisionTreeClassifier was constructed with device='gpu'"):
        outer.fit(x, y)


def test_meta_search_hands_the_device_to_members_that_name_none():
    x, y = _meta_data("VotingClassifier")
    voting = ml.VotingClassifier([("a", _tree("DecisionTreeClassifier"))], device="cpu")
    best = ml.model_selection.GridSearchCV(voting, {"voting": ["hard"]}, cv=2).fit(x, y).best_estimator_
    assert best.get_params()["device"] == "cpu"
    assert all(member.get_params()["device"] == "cpu" for member in best.estimators_)


# ---------------------------------------------------------------- model selection (lane vdf-msel)

MS_X = np.arange(40, dtype=np.float32).reshape(20, 2)
MS_Y = np.arange(20, dtype=np.float32)
MS_LABELS = np.array([0, 1] * 10, dtype=np.int64)


def _ms(name):
    return _get("model_selection", name)


MS_FUNCTIONS = {
    "cross_val_score": lambda d: _ms("cross_val_score")(ml.Ridge(), MS_X, MS_Y, cv=2, device=d),
    "cross_validate": lambda d: _ms("cross_validate")(ml.Ridge(), MS_X, MS_Y, cv=2, device=d),
    "cross_val_predict": lambda d: _ms("cross_val_predict")(ml.Ridge(), MS_X, MS_Y, cv=2, device=d),
    "learning_curve": lambda d: _ms("learning_curve")(ml.Ridge(), MS_X, MS_Y, cv=2, train_sizes=[1.0], device=d),
    "validation_curve": lambda d: _ms("validation_curve")(ml.Ridge(), MS_X, MS_Y, param_name="alpha",
                                                          param_range=[1.0], cv=2, device=d),
    "permutation_test_score": lambda d: _ms("permutation_test_score")(ml.Ridge(), MS_X, MS_Y, cv=2,
                                                                      n_permutations=2, device=d),
    "train_test_split": lambda d: _ms("train_test_split")(MS_X, MS_Y, random_state=0, device=d),
    "check_cv": lambda d: _ms("check_cv")(2, MS_LABELS, classifier=True, device=d),
    "split_descriptor": lambda d: _ms("split_descriptor")(MS_X, MS_Y, estimator=ml.Ridge(), cv=2, device=d),
    "default_folds": lambda d: _ms("default_folds")(MS_LABELS, 2, classifier=True, device=d),
}
MS_SPLITTERS = {
    "KFold": lambda d: _ms("KFold")(2, device=d),
    "StratifiedKFold": lambda d: _ms("StratifiedKFold")(2, device=d),
    "GroupKFold": lambda d: _ms("GroupKFold")(2, device=d),
    "StratifiedGroupKFold": lambda d: _ms("StratifiedGroupKFold")(2, device=d),
    "TimeSeriesSplit": lambda d: _ms("TimeSeriesSplit")(2, device=d),
    "LeaveOneOut": lambda d: _ms("LeaveOneOut")(device=d),
    "LeavePOut": lambda d: _ms("LeavePOut")(2, device=d),
    "LeaveOneGroupOut": lambda d: _ms("LeaveOneGroupOut")(device=d),
    "LeavePGroupsOut": lambda d: _ms("LeavePGroupsOut")(2, device=d),
    "RepeatedKFold": lambda d: _ms("RepeatedKFold")(n_splits=2, n_repeats=2, device=d),
    "RepeatedStratifiedKFold": lambda d: _ms("RepeatedStratifiedKFold")(n_splits=2, n_repeats=2, device=d),
    "ShuffleSplit": lambda d: _ms("ShuffleSplit")(2, device=d),
    "GroupShuffleSplit": lambda d: _ms("GroupShuffleSplit")(2, device=d),
    "StratifiedShuffleSplit": lambda d: _ms("StratifiedShuffleSplit")(2, device=d),
    "PredefinedSplit": lambda d: _ms("PredefinedSplit")([0, 1, 0, 1], device=d),
}


@pytest.mark.parametrize("name", sorted(MS_FUNCTIONS))
def test_msel_function_signature(name):
    _keyword_only_none(_ms(name))


@pytest.mark.parametrize("name", sorted(MS_SPLITTERS))
def test_msel_splitter_signature(name):
    _keyword_only_none(_ms(name).__init__)


@pytest.mark.parametrize("bad", ["tpu", 0])
@pytest.mark.parametrize("name", sorted(MS_FUNCTIONS))
def test_msel_function_bad_word(name, bad):
    with pytest.raises(ValueError, match=BAD):
        MS_FUNCTIONS[name](bad)


@pytest.mark.parametrize("bad", ["tpu", 0])
@pytest.mark.parametrize("name", sorted(MS_SPLITTERS))
def test_msel_splitter_bad_word_at_construction(name, bad):
    with pytest.raises(ValueError, match=BAD):
        MS_SPLITTERS[name](bad)


@pytest.mark.parametrize("name", sorted(MS_SPLITTERS))
def test_msel_splitter_stores_its_device(name):
    for device in (None, "cpu"):  # driver-loop: two words
        splitter = MS_SPLITTERS[name](device)
        assert splitter.get_params()["device"] == device
        assert splitter.device == device
        assert type(splitter)(**splitter.get_params()).get_params() == splitter.get_params()
        assert pickle.loads(pickle.dumps(splitter)).get_params() == splitter.get_params()


@pytest.mark.parametrize("name", sorted(MS_SPLITTERS))
def test_msel_splitter_refuses_a_bad_word_before_its_other_arguments(name):
    build = {"PredefinedSplit": lambda: _ms("PredefinedSplit")(None, device="tpu"),
             "LeavePOut": lambda: _ms("LeavePOut")(None, device="tpu"),
             "LeavePGroupsOut": lambda: _ms("LeavePGroupsOut")(None, device="tpu")}.get(
        name, lambda: MS_SPLITTERS[name]("tpu"))
    with pytest.raises(ValueError, match=BAD):
        build()


@pytest.mark.skipif(GPU, reason="a CPU-only installation refuses device='gpu'")
@pytest.mark.parametrize("name", sorted(MS_FUNCTIONS))
def test_msel_gpu_refused_on_cpu_only(name):
    with pytest.raises(ValueError, match=GPU_ABSENT):
        MS_FUNCTIONS[name]("gpu")


@pytest.mark.skipif(not GPU, reason="a member device='gpu' is refused at construction on a CPU-only installation")
def test_msel_member_with_another_device_is_refused():
    with pytest.raises(ValueError, match="cross_val_score was given device='cpu' but its estimator Ridge was "
                                         "constructed with device='gpu'"):
        _ms("cross_val_score")(ml.Ridge(device="gpu"), MS_X, MS_Y, cv=2, device="cpu")


# ---------------------------------------------------------------- BPE tokenizers (lane vdf-parallel)

MISSING_FILE = "vdf-parallel-no-such-checkpoint.ckpt"
TOKENS = [bytes([i]) for i in range(256)]
BPE = ml.tokenizer.BpeTokenizer
TRAINER = ml.tokenizer.BpeVocabularyTrainer
TRAINED = ml.tokenizer.TrainedBpeVocabulary
needs_identical = pytest.mark.skipif(not IDENTICAL, reason="the cases pin the identical column")

BPE_CONSTRUCTORS = [
    ("init", lambda **kw: BPE(MISSING_FILE, **kw)),
    ("from_ranks_file", lambda **kw: BPE.from_ranks_file(MISSING_FILE, **kw)),
    ("from_token_bytes", lambda **kw: BPE.from_token_bytes(TOKENS, **kw)),
    ("from_files", lambda **kw: BPE.from_files(MISSING_FILE, MISSING_FILE, **kw)),
    ("trained.tokenizer", lambda **kw: TRAINED(TOKENS, [], {}).tokenizer(**kw)),
    ("trainer", lambda **kw: TRAINER(vocab_size=300, **kw)),
]


def test_bpe_constructors_take_keyword_only_device_default_none():
    for method in (BPE.__init__, BPE.from_ranks_file, BPE.from_token_bytes, BPE.from_files, TRAINER.__init__,
                   TRAINED.tokenizer):  # driver-loop: over six signatures
        _keyword_only_none(method)
    assert "device" not in inspect.signature(TRAINED.__init__).parameters


@needs_identical
@pytest.mark.parametrize("name,build", BPE_CONSTRUCTORS, ids=[n for n, _ in BPE_CONSTRUCTORS])
@pytest.mark.parametrize("bad", ["tpu", 0])
def test_bpe_unknown_device_is_refused_in_the_shared_words(name, build, bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got "):
        build(device=bad)


@needs_identical
def test_bpe_gpu_side():
    if not GPU:
        with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn"):
            BPE.from_token_bytes(TOKENS, device="gpu")
        with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn"):
            TRAINER(vocab_size=300, device="gpu")
        return
    tok = BPE.from_token_bytes(TOKENS, device="gpu")
    ids = list(tok.encode("ab cd"))
    assert all(isinstance(i, int) for i in ids)
    assert tok.decode(ids) == "ab cd"
    assert list(tok.decode_batch(tok.encode_batch(["a", "", "b<|endoftext|>"], allow_endoftext=True))) == [
        "a", "", "b<|endoftext|>"]
    with pytest.raises(ValueError, match="id 999 at position 1 is outside"):
        tok.decode([1, 999])
    for size in (260, 50000):  # driver-loop: two vocabulary sizes
        assert isinstance(TRAINER(vocab_size=size, device="gpu").train(["abab abab", "ab"]), TRAINED)


@needs_identical
def test_bpe_decode_batch_reports_the_earliest_sequence_error_first():
    for device in ("cpu", "gpu") if GPU else ("cpu",):  # driver-loop: over the installation's sides
        tok = BPE.from_token_bytes(TOKENS, device=device)
        with pytest.raises(ValueError, match="id 999 at position 0 is outside"):
            tok.decode_batch([[999], ["x"]])
        with pytest.raises(TypeError):
            tok.decode_batch([[1], ["x"]])


@needs_identical
def test_bpe_cpu_runs_the_host_code_in_identical_mode():
    tok = BPE.from_token_bytes(TOKENS, device="cpu")
    assert tok.decode(tok.encode("ab")) == "ab"
    assert isinstance(TRAINER(vocab_size=257, device="cpu").train(["abab"]), TRAINED)


@pytest.mark.skipif(COLUMN["numeric_mode"] != "fast" or COLUMN.get("vendor") != "metal",
                    reason="holds on the Apple fast column only")
def test_bpe_cpu_in_fast_mode_is_refused():
    with pytest.raises(ValueError, match="device='cpu' runs in identical mode only"):
        BPE.from_token_bytes(TOKENS, device="cpu")
    with pytest.raises(ValueError, match="device='cpu' runs in identical mode only"):
        TRAINER(vocab_size=300, device="cpu")


# ---------------------------------------------------------------- schedules and the Generator (lane vdf-sched)

def _params():
    return [np.ones(4, dtype=np.float32)]


SCHED_CONSTRUCTIONS = [
    ("training", "ConstantLR", lambda c, d: c(1e-3, warmup_steps=2, device=d)),
    ("training", "WarmupLinearLR", lambda c, d: c(1e-3, warmup_steps=2, total_steps=10, device=d)),
    ("training", "WarmupCosineLR", lambda c, d: c(1e-3, warmup_steps=2, total_steps=10, device=d)),
    ("", "StepLR", lambda c, d: c(0.1, step_size=3, device=d)),
    ("", "ExponentialLR", lambda c, d: c(0.1, gamma=0.9, device=d)),
    ("", "OneCycleLR", lambda c, d: c(max_lr=0.01, total_steps=10, device=d)),
    ("training", "Generator", lambda c, d: c(0, device=d)),
]
SCHED_IDS = [n for _, n, _ in SCHED_CONSTRUCTIONS]


@pytest.mark.parametrize("module,name,make", SCHED_CONSTRUCTIONS, ids=SCHED_IDS)
def test_sched_signature_has_keyword_only_device(module, name, make):
    _keyword_only_none(_get(module, name))


@pytest.mark.parametrize("bad", ["tpu", 0, "GPU"])
@pytest.mark.parametrize("module,name,make", SCHED_CONSTRUCTIONS, ids=SCHED_IDS)
def test_sched_bad_word_is_refused(module, name, make, bad):
    with pytest.raises(ValueError, match=BAD):
        make(_get(module, name), bad)


@pytest.mark.parametrize("module,name,make", SCHED_CONSTRUCTIONS, ids=SCHED_IDS)
def test_sched_none_and_the_installation_side_construct_and_gpu_rule(module, name, make):
    cls = _get(module, name)
    make(cls, None)
    make(cls, SIDE)
    if GPU:
        make(cls, "gpu")
    else:
        with pytest.raises(ValueError, match=GPU_ABSENT):
            make(cls, "gpu")


def test_schedule_keeps_its_device():
    assert _get("training", "WarmupCosineLR")(1e-3, warmup_steps=2, total_steps=10, device="cpu").device == "cpu"
    assert _get("training", "ConstantLR")(1e-3).device is None


def test_optimizer_with_other_side_schedule():
    sched = _get("training", "WarmupCosineLR")(1e-3, warmup_steps=2, total_steps=10, device="cpu")
    sgd = _get("training", "SGD")
    if not GPU:
        with pytest.raises(ValueError, match=GPU_ABSENT):
            sgd(_params(), lr_schedule=sched, device="gpu")
    else:
        with pytest.raises(ValueError, match="mojolearn.SGD was given device='gpu' but its lr_schedule WarmupCosineLR "
                                             + MISMATCH):
            sgd(_params(), lr_schedule=sched, device="gpu")


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_set_params_with_other_side_schedule(name):
    cls = _get("training", name)
    sched = ml.StepLR(0.1, step_size=3, device="cpu")
    if not GPU:
        with pytest.raises(ValueError, match=GPU_ABSENT):
            cls(_params(), device="gpu")
        return
    opt = cls(_params(), device="gpu")
    with pytest.raises(ValueError, match="its lr_schedule StepLR " + MISMATCH):
        opt.set_params(lr_schedule=sched)


def test_optimizer_with_same_or_unnamed_side_schedule():
    sgd = _get("training", "SGD")
    constant = _get("training", "ConstantLR")
    sgd(_params(), lr_schedule=constant(1e-3, device=SIDE), device=SIDE)
    sgd(_params(), lr_schedule=constant(1e-3), device=SIDE)
    sgd(_params(), lr_schedule=constant(1e-3, device=SIDE))


# ---------------------------------------------------------------- layer norm, MoE, optimizers (lane vdf-seq)

def _sx():
    return np.ones((2, 4), dtype=np.float32)


def _sw():
    return np.zeros(4, dtype=np.float32)


SEQ_CALLS = [
    ("", "layer_norm_forward", lambda c, d: c(_sx(), device=d)),
    ("", "layer_norm_backward", lambda c, d: c(_sx(), _sx(), device=d)),
    ("", "LayerNorm", lambda c, d: c(4, device=d)),
    ("", "MoEBlock", lambda c, d: c(hidden_size=4, intermediate_size=4, num_experts=2, top_k=1, device=d)),
    ("", "RMSprop", lambda c, d: c([_sw()], device=d)),
    ("", "Adagrad", lambda c, d: c([_sw()], device=d)),
    ("", "Lion", lambda c, d: c([_sw()], device=d)),
    ("", "Adamax", lambda c, d: c([_sw()], device=d)),
    ("", "NAdam", lambda c, d: c([_sw()], device=d)),
    ("", "Adafactor", lambda c, d: c([_sw()], device=d)),
    ("", "LAMB", lambda c, d: c([_sw()], device=d)),
    ("training", "SGD", lambda c, d: c([_sw()], device=d)),
    ("training", "Adam", lambda c, d: c([_sw()], device=d)),
    ("training", "AdamW", lambda c, d: c([_sw()], device=d)),
]
SEQ_IDS = [n for _, n, _ in SEQ_CALLS]


def _signature_target(obj):
    return obj.__init__ if isinstance(obj, type) else obj


@pytest.mark.parametrize("module,name,call", SEQ_CALLS, ids=SEQ_IDS)
def test_seq_signature_has_keyword_only_device(module, name, call):
    _keyword_only_none(_signature_target(_get(module, name)))


@pytest.mark.parametrize("bad", ["tpu", 0, "GPU"])
@pytest.mark.parametrize("module,name,call", SEQ_CALLS, ids=SEQ_IDS)
def test_seq_bad_word_is_refused(module, name, call, bad):
    with pytest.raises(ValueError, match=BAD):
        call(_get(module, name), bad)


@pytest.mark.skipif(GPU, reason="CPU-only installation check")
@pytest.mark.parametrize("module,name,call", SEQ_CALLS, ids=SEQ_IDS)
def test_seq_gpu_on_cpu_only_installation_is_refused(module, name, call):
    with pytest.raises(ValueError, match=GPU_ABSENT):
        call(_get(module, name), "gpu")


@pytest.mark.parametrize("module,name,call", SEQ_CALLS, ids=SEQ_IDS)
def test_seq_none_and_cpu_construct_or_run(module, name, call):
    target = _get(module, name)
    call(target, None)
    if not GPU or IDENTICAL:
        call(target, "cpu")


def test_device_is_a_get_params_word_of_the_optimizers():
    for name in ("SGD", "Adam", "AdamW"):  # driver-loop: three optimizers
        assert _get("training", name)([_sw()]).get_params()["device"] is None


@pytest.mark.skipif(not GPU, reason="GPU installation check")
def test_seq_fast_mode_cpu_is_refused():
    with pytest.raises(ValueError):
        ml.layer_norm_forward(_sx(), numeric_mode="fast", device="cpu")


# ---------------------------------------------------------------- schedules on the sequence optimizers (vdf-tail-d)

SEQ_OPTIMIZERS = ["RMSprop", "Adagrad", "Lion", "Adamax", "NAdam", "LAMB", "Adafactor"]


def _seq_opt(name, device):
    return getattr(ml, name)([np.zeros(8, dtype=np.float32)], device=device)


@pytest.mark.parametrize("name", SEQ_OPTIMIZERS)
def test_sequence_optimizer_refuses_other_side_schedule_where_attached(name):
    if not GPU:
        with pytest.raises(ValueError, match=GPU_ABSENT):
            _seq_opt(name, "gpu")
        return
    opt = _seq_opt(name, "gpu")
    sched = ml.StepLR(0.1, step_size=3, device="cpu")
    with pytest.raises(ValueError, match="mojolearn." + name + " was given device='gpu' but its lr_schedule StepLR "
                       + MISMATCH):
        opt.lr_schedule = sched
    assert opt.lr_schedule is None


@pytest.mark.parametrize("name", SEQ_OPTIMIZERS)
def test_sequence_optimizer_takes_same_or_unnamed_side_schedule(name):
    opt = _seq_opt(name, SIDE)
    for sched in (ml.ExponentialLR(0.1, gamma=0.9, device=SIDE), ml.ExponentialLR(0.1, gamma=0.9)):
        opt.lr_schedule = sched
        assert opt.lr_schedule.get_params() == sched.get_params()
    unnamed = _seq_opt(name, None)
    unnamed.lr_schedule = ml.StepLR(0.1, step_size=3, device=SIDE)
    del unnamed.lr_schedule
    assert unnamed.lr_schedule is None


@pytest.mark.parametrize("name", SEQ_OPTIMIZERS)
def test_sequence_optimizer_refuses_a_python_schedule(name):
    opt = _seq_opt(name, None)
    with pytest.raises(TypeError, match="built-in native schedule"):
        opt.lr_schedule = lambda t: 0.1


TAIL_SCHEDULES = [
    ("ConstantLR", lambda c, d: c(1e-3, warmup_steps=2, device=d)),
    ("WarmupLinearLR", lambda c, d: c(1e-3, warmup_steps=2, total_steps=10, device=d)),
    ("WarmupCosineLR", lambda c, d: c(1e-3, warmup_steps=2, total_steps=10, device=d)),
]


@pytest.mark.parametrize("name,make", TAIL_SCHEDULES, ids=[n for n, _ in TAIL_SCHEDULES])
@pytest.mark.parametrize("device", [None, SIDE])
def test_schedule_config_carries_device(name, make, device):
    cls = _get("training", name)
    cfg = make(cls, device).config()
    assert cfg["device"] == device
    assert cls.from_config(cfg).device == device


def test_schedule_from_config_without_device_and_with_a_bad_word():
    cls = _get("training", "WarmupCosineLR")
    cfg = dict(cls(1e-3, warmup_steps=2, total_steps=10).config())
    del cfg["device"]
    assert cls.from_config(cfg).device is None
    cfg["device"] = "tpu"
    with pytest.raises(ValueError, match=BAD):
        cls.from_config(cfg)
