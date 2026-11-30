# SPDX-License-Identifier: Apache-2.0
"""Every optional dependency refuses by name, with the extra that installs it.

`python -m mojolearn` refuses a command that needs NumPy before any work when
NumPy is absent (one line naming `pip install "mojolearn[verify]"`, exit 4, no
traceback, no output file, no lane verdict), and keeps running the commands
that do not need it. The adapters refuse without their framework and keep the
framework's own error when it is installed but broken. The missing module is
simulated (`sys.modules[name] = None`, a meta-path finder); nothing is
uninstalled.
"""
import importlib
import importlib.machinery
import sys

import pytest

from mojolearn import __main__ as cli
from mojolearn import _check_both, _optional, _verify_recipe

VERIFY_REFUSAL = ('mojolearn: {} needs NumPy. Install it with: pip install "mojolearn[verify]"\n')

#: (argv, the feature the refusal names): every route of every command that needs NumPy
NEEDS_NUMPY = [
    (["verify"], "python -m mojolearn verify"),
    (["verify", "--all"], "python -m mojolearn verify"),
    (["verify", "--classic", "--json"], "python -m mojolearn verify"),
    (["verify", "--quick", "--json-out", "report.json"], "python -m mojolearn verify"),
    (["verify", "--coverage"], "python -m mojolearn verify"),
    (["verify", "--models-only"], "python -m mojolearn verify"),
    (["verify", "--tamper-test"], "python -m mojolearn verify"),
    (["verify", "--cross-check"], "python -m mojolearn verify"),
    (["verify", "--all", "--emit-reference", "table.json"], "python -m mojolearn verify"),
    (["verify", "--check", "model.bin", "--estimator", "PCA", "--inputs", "rows.npy"], "python -m mojolearn verify"),
    (["verify", "--fit-both", "--estimator", "PCA", "--inputs", "rows.npy", "--fit-inputs", "fit.npy"],
     "python -m mojolearn verify"),
    (["verify", "--recipe", "example:pca"], "python -m mojolearn verify"),
    (["identity"], "python -m mojolearn identity"),
    (["identity", "--json", "--keep", "column"], "python -m mojolearn identity"),
    (["verify-model", "model.bin", "--out", "model.json"], "python -m mojolearn verify-model"),
    (["verify-generation", "--out", "generation/report.json"], "python -m mojolearn verify-generation"),
    (["verify-graph", "--vendor", "cpu", "--out", "graph.json"], "python -m mojolearn verify-graph"),
    (["verify-distributed-program", "--output", "distributed.json"], "python -m mojolearn verify-distributed-program"),
    (["verify-partitioned-program", "--output", "partitioned.json"], "python -m mojolearn verify-partitioned-program"),
]

#: commands that need no NumPy: never refused for it
NO_NUMPY = [
    ["env"], ["env", "--json"], ["check-fixture"], ["install-reference", "produced.card", "confirmed.card"],
    ["conformance", "validate", "bundle"], ["conformance", "diff", "bundle", "--self"],
    ["conformance", "export", "bundle", "--from-card", "card"],
    ["verify", "--compare", "a.json", "b.json"], ["verify", "--commitment", "doc.json"],
    ["verify", "--show-paths"], ["verify", "--show-paths", "ols", "--from", "run.json"],
    ["verify", "--keep"], ["verify", "--all-stages"], ["verify", "--emit-reference", "card.card"],
    ["identity", "--check"], ["verify-causal-lm", "--output", "lm.json"],
    ["verify-causal-lm", "--compare", "a.json", "b.json"],
]


@pytest.fixture
def no_numpy(monkeypatch):
    # `import numpy` and `importlib.util.find_spec("numpy")` both see NumPy as absent while this is set
    monkeypatch.setitem(sys.modules, "numpy", None)


def _parse(argv):
    return cli.build_parser().parse_args(argv)


@pytest.mark.parametrize("argv, feature", NEEDS_NUMPY)
def test_command_needing_numpy_refuses_before_any_work(argv, feature, no_numpy, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def no_dispatch(*args, **kwargs):
        raise AssertionError("dispatched without NumPy")

    # the thread-budget child is the first work main() does after parsing: the refusal comes before it
    import mojolearn._verify_resources as resources
    monkeypatch.setattr(resources, "run_with_budget", no_dispatch)
    assert cli.main(argv) == 4
    out, err = capsys.readouterr()
    assert out == ""
    assert err == VERIFY_REFUSAL.format(feature)
    assert "Traceback" not in err
    assert list(tmp_path.iterdir()) == []  # no partial output file or directory


@pytest.mark.parametrize("argv", NO_NUMPY, ids=" ".join)
def test_command_needing_no_numpy_is_not_refused(argv, no_numpy):
    args = _parse(argv)
    assert cli._numpy_feature(args) is None
    assert cli._numpy_refusal(args) is None


@pytest.mark.parametrize("argv, feature", NEEDS_NUMPY)
def test_numpy_present_is_never_refused(argv, feature):
    pytest.importorskip("numpy")
    args = _parse(argv)
    assert cli._numpy_feature(args) == feature
    assert cli._numpy_refusal(args) is None


def test_feature_decision_leaves_the_arguments_unchanged():
    args = _parse(["verify", "--neural"])
    before = dict(vars(args))
    cli._numpy_feature(args)
    assert vars(args) == before  # dispatch sets `routine` and `no_models` itself, later


def test_check_fixture_runs_without_numpy(no_numpy, capsys):
    # a command that needs no NumPy keeps working without it, end to end
    assert cli.main(["check-fixture", "--json"]) == 0
    assert '"match": true' in capsys.readouterr().out


def test_verify_refuses_in_an_interpreter_without_numpy():
    # The real case: NumPy cannot be imported at all, `python -m mojolearn` imports every family
    # (`_families.load_all()`) and then refuses `verify` with the one line.
    from mojolearn.tests._fresh_process import BLOCK_NUMPY, shared_child
    code = r'''
import contextlib, io, sys
from mojolearn import __main__ as cli
err = io.StringIO()
with contextlib.redirect_stderr(err):
    code = cli.main(["verify", "--json"])
assert code == 4, code
assert err.getvalue() == 'mojolearn: python -m mojolearn verify needs NumPy. Install it with: pip install "mojolearn[verify]"\n', err.getvalue()
assert "numpy" not in sys.modules
print("OK")
'''
    child = shared_child(BLOCK_NUMPY + "import mojolearn\nfrom mojolearn import __main__\n")
    assert child.run(code).strip().endswith("OK")


@pytest.mark.parametrize("module, feature", [(_check_both, "mojolearn.check"), (_verify_recipe, "mojolearn.recipe")])
def test_verification_tools_name_the_extra_without_numpy(module, feature, no_numpy):
    with pytest.raises(ImportError) as raised:
        module._np()
    assert type(raised.value) is ImportError and raised.value.name == "numpy"
    assert str(raised.value) == f'{feature} needs NumPy. Install it with: pip install "mojolearn[verify]"'


# --------------------------------------------------------------------------- the shared helper


def test_refusal_names_feature_package_and_extra():
    error = ModuleNotFoundError("No module named 'anndata'", name="anndata")
    with pytest.raises(ImportError) as raised:
        _optional.refuse_missing(error, "anndata", feature="mojolearn.adapters.anndata", package="AnnData",
                                 extra="anndata")
    assert type(raised.value) is ImportError
    assert raised.value.name == "anndata" and raised.value.__cause__ is error
    assert str(raised.value) == ('mojolearn.adapters.anndata needs AnnData. Install it with: '
                                 'pip install "mojolearn[anndata]"')


def test_refusal_for_a_missing_parent_package():
    error = ModuleNotFoundError("No module named 'onnx'", name="onnx")
    with pytest.raises(ImportError) as raised:
        _optional.refuse_missing(error, "onnx.helper", feature="f", package="ONNX", extra="onnx", hint="(see docs)")
    assert raised.value.name == "onnx"
    assert str(raised.value).endswith('pip install "mojolearn[onnx]" (see docs)')


@pytest.mark.parametrize("error", [
    ModuleNotFoundError("No module named 'typing_extensions'", name="typing_extensions"),
    ModuleNotFoundError("No module named 'torchvision'", name="torchvision"),
    ImportError("libtorch_cpu.so: cannot open shared object file"),
])
def test_a_broken_installation_keeps_its_own_error(error):
    with pytest.raises(ImportError) as raised:
        _optional.refuse_missing(error, "torch", feature="f", package="PyTorch", extra="torch")
    assert raised.value is error


# --------------------------------------------------------------------------- the adapters


# The framework adapters that refused a missing framework by name (torch, max) were removed on 2026-11-30
# (docs/TOMBSTONES.md); their modules now refuse with the replacement whatever is installed (below).


@pytest.mark.parametrize("torch_present", [False, True])
def test_the_removed_torch_adapter_refuses_with_the_replacement(torch_present, monkeypatch):
    # torch.ops.mojolearn.train was removed (docs/TOMBSTONES.md): the module refuses whether or not torch is
    # installed, naming Sequential.fit and run_torch, and leaves nothing half-imported
    if not torch_present:
        monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "mojolearn.adapters.torch", raising=False)
    with pytest.raises(ImportError) as raised:
        importlib.import_module("mojolearn.adapters.torch")
    text = str(raised.value)
    assert text.startswith("mojolearn.adapters.torch was removed: the registered operator "
                           "torch.ops.mojolearn.train is retired.")
    assert "Sequential(...).compile(...).fit(x, y)" in text and "fit(..., resume=True)" in text
    assert "import_model(path).run_torch" in text
    assert "mojolearn.adapters.torch" not in sys.modules


@pytest.mark.parametrize("max_present", [False, True])
def test_the_removed_max_adapter_refuses_with_the_replacement(max_present, monkeypatch):
    # the MAX operations mojolearn_train / mojolearn_train_resume were removed (docs/TOMBSTONES.md): the module
    # refuses whether or not MAX is installed, naming Sequential.fit and the array route for MAX data
    if not max_present:
        monkeypatch.setitem(sys.modules, "max", None)
    monkeypatch.delitem(sys.modules, "mojolearn.adapters.max", raising=False)
    with pytest.raises(ImportError) as raised:
        importlib.import_module("mojolearn.adapters.max")
    text = str(raised.value)
    assert text.startswith("mojolearn.adapters.max was removed: the MAX operations mojolearn_train and "
                           "mojolearn_train_resume are retired.")
    assert "Sequential(...).compile(...).fit(x, y)" in text and "fit(..., resume=True)" in text
    assert "buffer.to_numpy()" in text and "Buffer.from_dlpack" in text
    assert "mojolearn.adapters.max" not in sys.modules
