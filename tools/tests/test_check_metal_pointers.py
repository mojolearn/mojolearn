# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_metal_pointers.py finds both Apple-only kernel forms, and passes the repaired ones."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import check_metal_pointers as M  # noqa: E402

KERNEL = """from a.body import step
def k(p: FP, at: Int):
    step(0, Args(p, at))
def run(ctx: Ctx) raises:
    ctx.enqueue_function[k](p, 3)
"""


def _find(tmp_path, monkeypatch, body):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    (tmp_path / "src" / "a").mkdir(parents=True)
    (tmp_path / "src" / "a" / "kernel.mojo").write_text(KERNEL)
    (tmp_path / "src" / "a" / "body.mojo").write_text(body)
    files = [M.read(p) for p in sorted((tmp_path / "src").rglob("*.mojo"))]
    return [(f, rule) for f, _, _, rule in M.findings(files)]


def test_a_pointer_made_from_an_integer(tmp_path, monkeypatch):
    body = "def step(t: Int, a: Args):\n    var q = FP(unsafe_from_address=Int(a.p0))\n    q[0] = 1\n"
    assert _find(tmp_path, monkeypatch, body) == [("a/body.mojo", "address")]


def test_a_changed_copy_of_the_arguments(tmp_path, monkeypatch):
    body = "def step(t: Int, a: Args):\n    var b = a\n    b.f5 = 2\n    use(t, b)\n"
    assert _find(tmp_path, monkeypatch, body) == [("a/body.mojo", "args-copy")]


def test_the_repaired_forms_and_host_code_pass(tmp_path, monkeypatch):
    body = ("def step(t: Int, a: Args):\n    use_with(t, a.p0.bitcast[Int32](), 2)\n"
            "def host(a: Args) raises:\n    var b = a\n    b.f5 = 2\n")
    assert _find(tmp_path, monkeypatch, body) == []


def test_the_tree_is_clean():
    assert M.main() == 0
