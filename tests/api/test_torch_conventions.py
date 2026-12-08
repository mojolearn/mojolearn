# SPDX-License-Identifier: Apache-2.0
"""PyTorch conventions at the Python boundary (docs/api/TORCH_CONVENTIONS.md).

Device: only None, 'gpu' and 'cpu' (Andrew, 2026-11-21); PyTorch's device words are refused like any unknown value.
Neural blocks: `state_dict`,
`load_state_dict`, `parameters`, `named_parameters` and `to(device, dtype)` with PyTorch's meaning. The tests check
the boundary only (names, refusals, identity of the returned arrays, the route after `to`); the numerics of a rebuilt
block are the constructor's and are tested there.
"""
import importlib.util
import os

import numpy as np
import pytest

mojolearn = pytest.importorskip("mojolearn_capi")

FAMILIES = ["llama", "mamba", "mamba2"]
COLUMN = mojolearn.column()
HAS_GPU = COLUMN["device"] != "cpu"
VENDOR = COLUMN["vendor"]
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="a CPU-only installation has no GPU route")

# The CausalLM cases load a tiny checkpoint the test writes (tests/proving/_causal_checkpoint.py: the old package's
# fixture writer moved into the tests, lane old-python-core r3 PF), through mojolearn_capi's CausalLM.load.
_spec = importlib.util.spec_from_file_location(
    "mojolearn_causal_checkpoint_by_path",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proving", "_causal_checkpoint.py"))
_checkpoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_checkpoint)
family_fixture = _checkpoint.family_fixture
CausalLM = mojolearn.CausalLM


def _write_checkpoint(path, config, tensors):
    _checkpoint.write_checkpoint(path, config, tensors)


# GAP (lane old-python-tools, 2026-12-08): the neural-block cases built a standalone block from a checkpoint's layer
# by the old block internals (_W_NAMES, _w, models.causal_lm._NATIVE_CONTEXT), which are not used; a block over
# mojolearn_capi is constructed from its named weights, and these cases skip until they are written that way.
_BLOCK_GAP = ("GAP: the standalone neural-block cases read the old package's block internals (_W_NAMES, _w); "
              "not yet written over mojolearn_capi's block constructors")


def block_inputs(tmp_path, family):
    """The GPU block class of `family`, its weights, its keyword arguments and an input."""
    pytest.skip(_BLOCK_GAP)


# ---- device words -----------------------------------------------------------

@pytest.mark.parametrize("word", ["cuda", "cuda:0", "mps", "mps:0", "xpu"])
def test_pytorch_device_words_are_refused(tmp_path, word):
    cls, weights, kwargs, _ = block_inputs(tmp_path, "llama")
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        cls(weights, device=word, **kwargs)
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        cls(weights, device="cpu", **kwargs).to(word)


# ---- neural block state ------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_state_dict_is_the_weights_by_name_over_the_same_arrays(tmp_path, family):
    cls, weights, kwargs, _ = block_inputs(tmp_path, family)
    block = cls(weights, device="cpu", **kwargs)
    sd = block.state_dict()
    assert type(sd) is dict and sd is not weights
    assert list(sd) == list(weights)
    assert all(sd[k] is weights[k] for k in weights)
    assert [p is weights[k] for p, k in zip(block.parameters(), weights)] == [True] * len(weights)
    assert iter(block.parameters()) is not None and not isinstance(block.parameters(), list)
    named = list(block.named_parameters())
    assert [n for n, _ in named] == list(weights)
    assert all(a is weights[n] for n, a in named)


@pytest.mark.parametrize("family", FAMILIES)
def test_load_state_dict_rebuilds_and_returns_the_block(tmp_path, family):
    cls, weights, kwargs, x = block_inputs(tmp_path, family)
    block = cls(weights, device="cpu", **kwargs)
    before = np.asarray(block.forward(x)).tobytes()
    scaled = {k: (v * np.float32(0.5)).astype("f4") for k, v in weights.items()}
    assert block.load_state_dict(scaled) is block
    assert block.state_dict()[next(iter(scaled))] is scaled[next(iter(scaled))]
    assert np.asarray(block.forward(x)).tobytes() == np.asarray(cls(scaled, device="cpu", **kwargs).forward(x)).tobytes()
    assert block.load_state_dict(weights).forward(x) is not None
    assert np.asarray(block.forward(x)).tobytes() == before


@pytest.mark.parametrize("family", FAMILIES)
def test_load_state_dict_refuses_incomplete_and_non_strict(tmp_path, family):
    cls, weights, kwargs, x = block_inputs(tmp_path, family)
    block = cls(weights, device="cpu", **kwargs)
    before = np.asarray(block.forward(x)).tobytes()
    partial = dict(list(weights.items())[1:])
    with pytest.raises((ValueError, KeyError)):
        block.load_state_dict(partial)
    with pytest.raises(ValueError, match="strict=True"):
        block.load_state_dict(weights, strict=False)
    with pytest.raises(TypeError):
        block.load_state_dict(list(weights.items()))
    assert np.asarray(block.forward(x)).tobytes() == before


# ---- to(device, dtype) ---------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_to_float32_is_accepted_and_other_dtypes_refused(tmp_path, family):
    cls, weights, kwargs, _ = block_inputs(tmp_path, family)
    block = cls(weights, device="cpu", **kwargs)
    assert block.to("float32") is block
    assert block.to(dtype=np.dtype("float32")) is block
    for bad in ("float16", "bfloat16", "float64", np.dtype("float64")):
        with pytest.raises(ValueError, match="float32 only"):
            block.to(dtype=bad)
    with pytest.raises(TypeError):
        block.to(memory_format="channels_last")


def test_to_accepts_torch_dtypes(tmp_path):
    torch = pytest.importorskip("torch")
    cls, weights, kwargs, _ = block_inputs(tmp_path, "llama")
    block = cls(weights, device="cpu", **kwargs)
    assert block.to(torch.float32) is block
    assert block.to("cpu", torch.float32, non_blocking=True) is block
    with pytest.raises(ValueError, match="float32 only"):
        block.to(torch.bfloat16)


@needs_gpu
@pytest.mark.parametrize("family", FAMILIES)
def test_to_moves_the_block_between_routes(tmp_path, family):
    cls, weights, kwargs, x = block_inputs(tmp_path, family)
    block = cls(weights, device="cpu", **kwargs)
    assert block.vendor_used() == "cpu"
    assert block.to("gpu") is block
    assert block.get_params()["device"] == "gpu"
    assert block.vendor_used() == VENDOR
    on_gpu = np.asarray(block.forward(x)).tobytes()
    assert block.to("cpu").vendor_used() == "cpu"
    assert np.asarray(block.forward(x)).tobytes() == on_gpu


# TOMBSTONE: test_inference_twin_refuses_a_gpu_word_in_to (the CPU-by-class
# `*BlockInference` twins it covered were removed 2026-11-22 by lane
# neural-consolidate-2; a block with device="cpu" moves with `to`).


def test_blocks_of_a_whole_model_are_its_layers_and_leave_it_unchanged(tmp_path):
    # The core serves a whole model's layer as an NN block (core/schema/lm_causal.json `blocks`: "made from the layer
    # as the model holds it"); the old package refused state_dict on it ("whole model"), the core answers it. Reading
    # the blocks and their weights leaves the model's output unchanged.
    config, tensors = family_fixture("llama", False)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    before = _causal_logits(model)
    blocks = model.blocks
    assert isinstance(blocks, tuple) and len(blocks) == config["num_hidden_layers"] == model.n_layers
    assert blocks[0].state_dict() is not None
    assert _causal_logits(model) == before


# ---- round 2: Sequential, parameters() as torch's iterators --------------------

def _sequential_state():
    rng = np.random.default_rng(0)
    return {"0.weight": rng.standard_normal((8, 4), dtype=np.float32), "0.bias": rng.standard_normal(8, dtype=np.float32),
            "2.weight": rng.standard_normal((3, 8), dtype=np.float32), "2.bias": np.zeros(3, dtype=np.float32)}


def test_sequential_state_dict_round_trips_in_torch_layout():
    state = _sequential_state()
    model = mojolearn.Sequential().linear(8).relu().linear(3).load_state_dict(state)
    sd = model.state_dict()
    assert list(sd) == ["0.weight", "0.bias", "2.weight", "2.bias"]
    for name, value in state.items():
        assert sd[name].shape == value.shape and sd[name].dtype == np.float32
        assert sd[name].tobytes() == value.tobytes()
    again = mojolearn.Sequential().linear(8).relu().linear(3).load_state_dict(sd)
    assert np.asarray(again.params_).tobytes() == np.asarray(model.params_).tobytes()
    assert [a.shape for a in model.parameters()] == [v.shape for v in state.values()]
    assert [n for n, _ in model.named_parameters()] == list(state)


def test_sequential_state_dict_loads_into_torch():
    torch = pytest.importorskip("torch")
    model = mojolearn.Sequential().linear(8).relu().linear(3).load_state_dict(_sequential_state())
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
    net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in model.state_dict().items()})
    X = np.random.default_rng(1).random((5, 4), dtype=np.float32)
    np.testing.assert_allclose(net(torch.from_numpy(X)).detach().numpy(), np.asarray(model.predict(X)), rtol=1e-5, atol=1e-6)


def test_sequential_state_dict_needs_parameters():
    with pytest.raises(ValueError, match="no parameters yet"):
        mojolearn.Sequential().linear(2).state_dict()


def test_sequential_to_takes_gpu_cpu_and_float32_only():
    model = mojolearn.Sequential().linear(8).relu().linear(3).load_state_dict(_sequential_state())
    assert model.to("cpu") is model and model.vendor_used() == "cpu"
    assert model.to(dtype="float32") is model
    with pytest.raises(ValueError, match="float32 only"):
        model.to(dtype="float64")
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None"):
        model.to("cuda")
    X = np.random.default_rng(1).random((5, 4), dtype=np.float32)
    on_cpu = np.asarray(model.predict(X)).tobytes()
    if HAS_GPU:
        assert model.to("gpu").vendor_used() == VENDOR
        assert np.asarray(model.predict(X)).tobytes() == on_cpu


def test_causal_lm_parameters_are_torch_iterators(tmp_path):
    config, tensors = family_fixture("llama", False)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    assert not isinstance(model.parameters(), list) and iter(model.parameters()) is not None
    named = dict(model.named_parameters())
    assert "lm_head.weight" in named
    assert sorted(named) == sorted(tensors)
    arrays = list(model.parameters())
    assert len(arrays) == len(named)
    # The arrays are the checkpoint's float32 values as loaded (fp32_v1, float32 weights: no packing).
    for name, value in named.items():
        assert np.asarray(value).tobytes() == tensors[name][2], name


# ---- round 3: CausalLM state_dict / load_state_dict ---------------------------

def _causal_logits(model):
    ids = np.array([[1, 2, 3, 4]], dtype=np.int32)
    return np.asarray(model.forward(ids)).tobytes()


@pytest.mark.parametrize("family", FAMILIES)
def test_causal_lm_state_dict_is_named_parameters(tmp_path, family):
    config, tensors = family_fixture(family, False)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    sd = model.state_dict()
    assert isinstance(sd, dict)
    assert sorted(sd) == sorted(dict(model.named_parameters()))


@pytest.mark.parametrize("family", FAMILIES)
def test_causal_lm_digest_is_the_hash_of_the_weights_as_they_are(tmp_path, family):
    config, tensors = family_fixture(family, False)
    _write_checkpoint(str(tmp_path), config, tensors)
    if COLUMN["numeric_mode"] != "identical":
        pytest.skip("digest_ is served in identical mode only (core/schema/lm_causal.json digest_)")
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    first = model.digest_
    assert isinstance(first, str) and len(first) == 64 and first == first.lower()
    # The same checkpoint loaded again has the same digest; nothing is stored on the model.
    assert CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1").digest_ == first
    assert "digest_" not in getattr(model, "__dict__", {})
    # The C library hands copies (lm_causal.json parameters): a write into a returned array never reaches the model,
    # so the next read is the same digest; a load of changed weights changes it (it is hashed at every read).
    weight = next(iter(model.parameters()))
    np.asarray(weight)[...] = 0
    assert model.digest_ == first
    sd = {k: np.array(np.asarray(v), dtype=np.float32) for k, v in model.state_dict().items()}
    name = sorted(sd)[0]
    sd[name] = np.zeros_like(sd[name])
    model.load_state_dict(sd)
    assert model.digest_ != first


def test_causal_lm_state_dict_is_copies_and_keeps_the_model_unexposed(tmp_path):
    config, tensors = family_fixture("llama", False)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    before = _causal_logits(model)
    sd = model.state_dict()
    # Editing a state-dict array never reaches the model.
    for value in sd.values():
        np.asarray(value)[...] = 0
    assert _causal_logits(model) == before
    # The next state dict still holds the model's weights, not the zeros.
    assert any(np.asarray(v).any() for v in model.state_dict().values())


@pytest.mark.parametrize("family", FAMILIES)
def test_causal_lm_load_state_dict_round_trips_and_moves_the_weights(tmp_path, family):
    config, tensors = family_fixture(family, False)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    before = _causal_logits(model)
    sd = {k: np.array(np.asarray(v), dtype=np.float32) for k, v in model.state_dict().items()}
    assert model.load_state_dict(sd) is None
    assert _causal_logits(model) == before
    name = sorted(sd)[0]
    sd[name] = sd[name] * np.float32(0.5)
    model.load_state_dict(sd)
    assert np.asarray(model.state_dict()[name]).tobytes() == sd[name].tobytes()
    # The same weights from a checkpoint give the same bits.
    fresh = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    fresh.load_state_dict(sd)
    assert _causal_logits(fresh) == _causal_logits(model)


def test_causal_lm_load_state_dict_is_strict_and_all_or_nothing(tmp_path):
    config, tensors = family_fixture("llama", False)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(str(tmp_path), device="cpu", numeric_profile="fp32_v1")
    before = _causal_logits(model)
    sd = {k: np.array(np.asarray(v), dtype=np.float32) for k, v in model.state_dict().items()}
    name = sorted(sd)[0]
    with pytest.raises(ValueError, match="missing key"):
        model.load_state_dict({k: v for k, v in sd.items() if k != name})
    with pytest.raises(ValueError, match="unexpected key"):
        model.load_state_dict({**sd, "extra.weight": sd[name]})
    bad = dict(sd)
    bad[name] = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises((ValueError, TypeError)):
        model.load_state_dict(bad)
    with pytest.raises(TypeError):
        model.load_state_dict(list(sd.items()))
    assert _causal_logits(model) == before


# ---- round 2: CNN layer state_dict / load_state_dict --------------------------

def test_conv_state_dict_round_trips_and_matches_torch_names():
    conv = mojolearn.Conv2d(3, 4, 3, device="cpu")
    sd = conv.state_dict()
    assert sorted(sd) == ["bias", "weight"] and sd["weight"].shape == (4, 3, 3, 3)
    other = mojolearn.Conv2d(3, 4, 3, device="cpu").load_state_dict(sd)
    assert np.asarray(other.weight_).tobytes() == sd["weight"].tobytes()
    with pytest.raises(ValueError, match="no entry 'bias'"):
        other.load_state_dict({"weight": sd["weight"]})
    with pytest.raises(ValueError, match="unexpected keys"):
        other.load_state_dict({**sd, "extra": sd["bias"]})


def test_conv1d_state_dict_is_torch_rank_three():
    conv = mojolearn.Conv1d(2, 5, 3, device="cpu")
    sd = conv.state_dict()
    assert sd["weight"].shape == (5, 2, 3)
    assert mojolearn.Conv1d(2, 5, 3, device="cpu").load_state_dict(sd).state_dict()["weight"].tobytes() == sd["weight"].tobytes()


def test_batchnorm_state_dict_has_torch_names():
    bn = mojolearn.BatchNorm2d(4, device="cpu")
    sd = bn.state_dict()
    assert sorted(sd) == ["bias", "num_batches_tracked", "running_mean", "running_var", "weight"]
    sd["running_mean"] = np.full(4, 0.5, dtype=np.float32)
    bn.load_state_dict(sd)
    assert np.asarray(bn.running_mean_).tobytes() == sd["running_mean"].tobytes()
    with pytest.raises(ValueError, match="num_features"):
        bn.load_state_dict({**sd, "weight": np.ones(3, dtype=np.float32)})


def test_basic_block_state_dict_uses_torchvision_names():
    block = mojolearn.BasicBlock(4, 4, device="cpu")
    sd = block.state_dict()
    assert "conv1.weight" in sd and "bn2.running_var" in sd and "conv1.bias" not in sd
    again = mojolearn.BasicBlock(4, 4, random_state=1, device="cpu").load_state_dict(sd)
    assert {k: np.asarray(v).tobytes() for k, v in again.state_dict().items()} == {k: np.asarray(v).tobytes() for k, v in sd.items()}


# ---- round 3: torch-form parameters() on the CNN layers ----------------------

def test_basic_block_parameters_follow_torch():
    block = mojolearn.BasicBlock(2, 4, stride=2, device="cpu")
    named = list(block.named_parameters())
    names = [name for name, _ in named]
    assert names == ["conv1.weight", "bn1.weight", "bn1.bias", "conv2.weight", "bn2.weight", "bn2.bias",
                     "downsample.0.weight", "downsample.1.weight", "downsample.1.bias"]
    sd = block.state_dict()
    assert all(np.asarray(v).tobytes() == np.asarray(sd[k]).tobytes() for k, v in named)
    assert len(list(block.parameters())) == len(names)


def test_conv_and_batchnorm_parameters_exclude_buffers():
    assert [n for n, _ in mojolearn.Conv2d(3, 4, 3, device="cpu").named_parameters()] == ["weight", "bias"]
    assert [n for n, _ in mojolearn.BatchNorm2d(4, device="cpu").named_parameters()] == ["weight", "bias"]


def test_basic_block_load_state_dict_is_all_or_nothing():
    block = mojolearn.BasicBlock(4, 4, device="cpu")
    before = {k: np.asarray(v).tobytes() for k, v in block.state_dict().items()}
    other = mojolearn.BasicBlock(4, 4, random_state=1, device="cpu").state_dict()
    # A wrong shape in the LAST sublayer: no earlier sublayer may change.
    other["bn2.weight"] = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="num_features"):
        block.load_state_dict(other)
    assert {k: np.asarray(v).tobytes() for k, v in block.state_dict().items()} == before


# ---- round 3: GCNConv / SAGEConv state_dict / load_state_dict (PyG names) ---

def _graph_inputs():
    rng = np.random.default_rng(3)
    x = rng.random((6, 4), dtype=np.float32)
    edge_index = np.array([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=np.int64)
    return x, edge_index


def test_gcn_state_dict_uses_pyg_names_and_round_trips():
    conv = mojolearn.GCNConv(4, 3, device="cpu")
    sd = conv.state_dict()
    assert list(sd) == ["bias", "lin.weight"] and sd["lin.weight"].shape == (3, 4)
    x, edge_index = _graph_inputs()
    other = mojolearn.GCNConv(4, 3, random_state=5, device="cpu").load_state_dict(sd)
    assert np.asarray(other.forward(x, edge_index)).tobytes() == np.asarray(conv.forward(x, edge_index)).tobytes()
    assert list(mojolearn.GCNConv(4, 3, bias=False, device="cpu").state_dict()) == ["lin.weight"]


def test_sage_state_dict_uses_pyg_names_and_round_trips():
    conv = mojolearn.SAGEConv(4, 3, project=True, device="cpu")
    sd = conv.state_dict()
    assert list(sd) == ["lin.weight", "lin.bias", "lin_l.weight", "lin_l.bias", "lin_r.weight"]
    x, edge_index = _graph_inputs()
    other = mojolearn.SAGEConv(4, 3, project=True, random_state=5, device="cpu").load_state_dict(sd)
    assert np.asarray(other.forward(x, edge_index)).tobytes() == np.asarray(conv.forward(x, edge_index)).tobytes()
    assert list(mojolearn.SAGEConv(4, 3, root_weight=False, bias=False, device="cpu").state_dict()) == ["lin_l.weight"]


@pytest.mark.parametrize("make", [lambda: mojolearn.GCNConv(4, 3, device="cpu"),
                                  lambda: mojolearn.SAGEConv(4, 3, project=True, device="cpu")])
def test_graph_parameters_are_torch_iterators(make):
    conv = make()
    sd = conv.state_dict()
    named = list(conv.named_parameters())
    assert [name for name, _ in named] == list(sd)
    assert all(np.asarray(a).tobytes() == np.asarray(sd[n]).tobytes() for n, a in named)
    arrays = list(conv.parameters())
    assert len(arrays) == len(sd)
    assert iter(conv.parameters()) is not None and not isinstance(conv.parameters(), (list, dict))


def test_graph_load_state_dict_is_strict_and_all_or_nothing():
    conv = mojolearn.SAGEConv(4, 3, device="cpu")
    before = {k: np.asarray(v).tobytes() for k, v in conv.state_dict().items()}
    bad = mojolearn.SAGEConv(4, 3, random_state=9, device="cpu").state_dict()
    bad["lin_r.weight"] = np.ones((3, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="wrong shape"):
        conv.load_state_dict(bad)
    with pytest.raises(ValueError, match="no entry"):
        conv.load_state_dict({"lin_l.weight": bad["lin_l.weight"]})
    assert {k: np.asarray(v).tobytes() for k, v in conv.state_dict().items()} == before
