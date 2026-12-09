# SPDX-License-Identifier: Apache-2.0
"""Parity of the old bindings/mojolearn/tests/test_numeric_profile.py (last held at e8b04101e1^) at the Python boundary:
the selector's public functions and their exception classes, the environment's starting value in a fresh process, a
TransformerBlock's profile and its fixed15_v1 backward refusal, and CausalLM.load's profile refusals before the path
is read. The registry's rows, its refusal words, the process defaults' arithmetic and the models' bits are the native
check src/checks/native_tests/parity_numeric_profile.mojo. Audit parity-tests E, chunk 1 (2026-12-09).

Independent tests (pytest -n <cores>); the one that sets the process default puts it back; the environment test runs
its children in fresh processes (the default is read once per process). Expected values are the old test's literals.
"""
import os
import subprocess
import sys

import pytest

import mojolearn_capi as ml

_ENV = "MOJOLEARN_NUMERIC_PROFILE"
_NAMES = ("numeric_profile", "set_numeric_profile", "numeric_profiles", "numeric_profile_measured")


def _shipped_default():
    if os.environ.get(_ENV, "").strip():
        pytest.skip("MOJOLEARN_NUMERIC_PROFILE is set in this environment; these tests read the shipped default")


def test_the_package_exports_the_selector_and_it_is_not_the_mode():
    # old: test_the_package_exports_the_selector_and_it_is_not_the_mode
    _shipped_default()
    for name in _NAMES:
        assert callable(getattr(ml, name, None)), name
    assert ml.numeric_profile() == "fixed15_v1"
    assert ml.numeric_profile("training") == "fp32_v1"
    assert [r["name"] for r in ml.numeric_profiles() if r["default"]] == ["fixed15_v1"]
    before = ml.numeric_mode()
    previous = ml.set_numeric_profile("fp32_v1")
    try:
        assert previous == "fixed15_v1"
        assert ml.numeric_mode() == before, "choosing a profile changed the numeric mode"
    finally:
        ml.set_numeric_profile(previous)
    # a profile name is not a mode, nor a mode a profile
    with pytest.raises(ValueError):
        ml.set_numeric_profile(before)


@pytest.mark.parametrize("bad", [1, 1.0, b"fp32_v1", ("fp32_v1",)])
def test_a_name_that_is_not_a_str_is_a_type_error(bad):
    # old: test_a_name_that_is_not_a_str_is_a_type_error
    before = ml.numeric_profile()
    with pytest.raises(TypeError):
        ml.set_numeric_profile(bad)
    assert ml.numeric_profile() == before


@pytest.mark.parametrize("bad", ["fp32", "fp32_v2", "bf16", "fast", "", "identical"])
def test_an_unregistered_name_is_a_value_error_naming_the_registered(bad):
    # old: test_an_unregistered_name_is_refused_with_the_registered_names (its class at the boundary)
    with pytest.raises(ValueError) as e:
        ml.set_numeric_profile(bad)
    assert "fp32_v1" in str(e.value) and "fixed15_v1" in str(e.value)


def test_training_refuses_fixed15_by_name_and_keeps_its_default():
    # old: test_training_is_its_own_gate, test_every_trainer_resolves_fp32_v1_under_the_default_and_refuses_fixed15_
    # by_name (the public half: the class and the words)
    with pytest.raises(NotImplementedError) as e:
        ml.set_numeric_profile("fixed15_v1", use="training")
    assert "fixed15_v1" in str(e.value) and "refused for training" in str(e.value)
    assert ml.numeric_profile("training") == "fp32_v1"
    with pytest.raises(ValueError):
        ml.numeric_profile("fine-tuning")


def _child(env_profile):
    """`numeric_profile()` (or its refusal's class) in a fresh process whose environment names `env_profile`."""
    package = ml.__name__  # "mojolearn" when the installed package serves the tests (conftest.py), else the source
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env.pop(_ENV, None)
    if env_profile is not None:
        env[_ENV] = env_profile
    if package != "mojolearn":
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import importlib, sys\n"
            "ml = importlib.import_module(sys.argv[1])\n"
            "try:\n"
            "    print('ok', ml.numeric_profile())\n"
            "except Exception as e:\n"
            "    print('raised', type(e).__name__)\n")
    r = subprocess.run([sys.executable, "-c", code, package], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.split()[-2:]


@pytest.mark.parametrize("env_profile,want", [
    (None, ["ok", "fixed15_v1"]),
    ("fp32_v1", ["ok", "fp32_v1"]),
    ("fixed15_v1", ["ok", "fixed15_v1"]),
    (" fp32_v1 ", ["ok", "fp32_v1"]),
    ("nonsense_v9", ["raised", "ValueError"]),
    ("int8_v1", ["raised", "ValueError"]),
])
def test_the_environment_sets_only_the_starting_value(env_profile, want):
    # old: test_the_environment_sets_only_the_starting_value, test_the_escape_hatch_gives_fp32_v1_everywhere (the
    # environment arm), test_what_failed_quality_is_not_offered_and_says_why (the environment arm)
    assert _child(env_profile) == want


def _block_weights(np, dm=16, it=32):
    def f32(shape, seed):
        n = 1
        for s in shape:
            n *= s
        return np.asarray([((i * 2654435761 + seed) % 1000) / 4000.0 - 0.125 for i in range(n)],
                          dtype=np.float32).reshape(shape)
    w = {"input_layernorm.weight": f32((dm,), 1), "post_attention_layernorm.weight": f32((dm,), 2),
         "q_proj.weight": f32((dm, dm), 3), "k_proj.weight": f32((dm, dm), 4),
         "v_proj.weight": f32((dm, dm), 5), "o_proj.weight": f32((dm, dm), 6),
         "gate_proj.weight": f32((it, dm), 7), "up_proj.weight": f32((it, dm), 8),
         "down_proj.weight": f32((dm, it), 9)}
    return w, f32((1, 3, dm), 11)


def test_a_bare_block_stays_fp32_v1_and_its_backward_refuses_fixed15():
    # old: test_a_bare_block_stays_fp32_v1_and_its_backward_refuses_fixed15
    np = pytest.importorskip("numpy")
    _shipped_default()
    w, x = _block_weights(np)
    bare = ml.TransformerBlock(w, n_heads=2)
    named = ml.TransformerBlock(w, n_heads=2, numeric_profile="fp32_v1")
    # a bare block computes fp32_v1 (the inference default reaches the transformer models only)
    assert np.asarray(bare.forward(x)).tobytes() == np.asarray(named.forward(x)).tobytes()
    blk15 = ml.TransformerBlock(w, n_heads=2, numeric_profile="fixed15_v1")
    assert blk15.get_params()["numeric_profile"] == "fixed15_v1"
    with pytest.raises(NotImplementedError) as e:
        blk15.backward(x, x)
    assert "fixed15_v1" in str(e.value)


def _causal_lm():
    models = getattr(ml, "models", None)
    return getattr(models, "CausalLM", None) or ml.CausalLM


def test_the_loader_refuses_a_profile_before_it_reads_the_path(tmp_path):
    # old: test_the_loader_refuses_a_profile_before_it_reads_the_path (its sabotage arm, a registry row closed in the
    # old module's private copy, has no successor: the registry is core data)
    CausalLM = _causal_lm()
    missing = str(tmp_path / "no-such-model")
    with pytest.raises(ValueError):
        CausalLM.load(missing, numeric_profile="nonsense_v9")
    with pytest.raises(ValueError) as e:
        CausalLM.load(missing, numeric_profile="int8_v1")
    assert "not offered" in str(e.value)
    with pytest.raises(ValueError) as e:
        CausalLM.load(missing, numeric_profile={"preset": "fp32_v1", "no_such_part": "fixed15_v1"})
    assert "no_such_part" in str(e.value)
    # naming none, or fp32_v1, reaches the path check
    with pytest.raises(FileNotFoundError):
        CausalLM.load(missing)
    with pytest.raises(FileNotFoundError):
        CausalLM.load(missing, numeric_profile="fp32_v1")
