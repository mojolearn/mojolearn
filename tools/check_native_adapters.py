#!/usr/bin/env python3
"""External qualification controller, never imported by product execution.

The run-torch phase of the adapter smoke: the WHOLE-MODEL PyTorch surface of the
installed mojolearn, `mojolearn.import_model(path).run_torch`, on one device:

  * import_model(path).run_torch on several exported models: the output is
    close to eager PyTorch (torch sums in another order) and BIT FOR BIT the
    output of mojolearn.import_model(path).run(x), on the
    input's device, the same bits on every repeated call, re-imported after an
    explicitly exported weight change;
  * a model with an operation the import does not support is refused, nothing
    runs eagerly;
  * no mojolearn operator is registered with torch: torch.ops.mojolearn.train
    (removed 2026-11-30) and torch.ops.mojolearn.operation (removed 2026-10-24,
    docs/TOMBSTONES.md) must not come back, and mojolearn.adapters.torch refuses
    by name with the replacement.

Keep logs and result JSON under the caller's retained
run directory. No performance or cross-vendor qualification is inferred here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import subprocess
import traceback

# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the registration
# build (--stage, --fault, --host-staging, the C++ compile of registration.cpp) and its dispatch-table check went with
# it; --installed is accepted and is the only mode. Code recoverable at 1c4c1c3b4b.
# Restore: experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--installed", action="store_true",
                   help="accepted for older callers: the installed mojolearn is always what is checked")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"complete": False, "scope": "run_torch functionality on one machine", "checks": [], "failures": [],
              "not_applicable": []}
    try:
        import torch
        report["torch"] = torch.__version__
        report["hip"] = torch.version.hip
        report["device"] = args.device
        import mojolearn  # the installed name (mojolearn_capi is the source tree's name only; lane w483)
        report["mojolearn"] = getattr(mojolearn, "__version__", None)
        device = torch.device(args.device)
        if device.type == "cuda":
            assert torch.cuda.is_available(), "GPU qualification cannot fall back to CPU"
            report["hardware"] = torch.cuda.get_device_name(device)
        elif device.type == "mps":
            assert torch.backends.mps.is_available(), "MPS qualification cannot fall back to CPU"
            assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0", "disable MPS CPU fallback for qualification"
            report["hardware"] = subprocess.check_output(["system_profiler", "SPDisplaysDataType"], text=True)
        report["surface"] = "whole-model: mojolearn.import_model(path).run_torch"

        def checked(name, fn):
            try:
                fn()
                report["checks"].append({"name": name, "passed": True})
            except Exception:
                report["failures"].append({"name": name, "traceback": traceback.format_exc()})

        def no_registered_operator():
            # No mojolearn operator is registered with torch: train was removed on 2026-11-30, operation on
            # 2026-10-24 (docs/TOMBSTONES.md); importing the old module refuses with the replacement.
            for name in ("train", "operation"):
                try:
                    getattr(torch.ops.mojolearn, name)
                except (AttributeError, RuntimeError):
                    continue
                raise AssertionError(f"torch.ops.mojolearn.{name} is registered again: it was removed "
                                     "(docs/TOMBSTONES.md) and must not come back")
            # The installed package's mojolearn.adapters.torch refuses by name, naming the replacement (lane w482,
            # 2026-12-17: was `import mojolearn_capi.adapters.torch`, the source tree's name, whose ModuleNotFoundError
            # on the installed package passed this check without reaching the module).
            try:
                import mojolearn.adapters.torch  # noqa: F401
            except ImportError as error:
                assert error.name == "mojolearn.adapters.torch" and "Sequential" in str(error), \
                    "mojolearn.adapters.torch did not refuse by name with the replacement: %r" % (error,)
            else:
                raise AssertionError("mojolearn.adapters.torch imported: the per-operation torch module must not "
                                     "come back")
        checked("no_registered_operator", no_registered_operator)

        import numpy as np
        from mojolearn import import_model

        def outputs(answer):
            # run_torch and run answer one array for a one-output model, else a tuple (lane w481, as eager PyTorch and
            # the docs' `y = program.run(x)`); a list is never their answer
            assert not isinstance(answer, list), "a program's run answered a list: %r" % (type(answer),)
            return answer if isinstance(answer, tuple) else (answer,)

        def run_host(program, x):
            # ImportedProgram.run as the docs call it, the one input as a bare array (audit w481a); the same inputs by
            # name (a dict of the exported input names: INPUT, below) must answer the same words
            bare = outputs(program.run(x))
            named = outputs(program.run({INPUT: x}))
            assert len(bare) == len(named), (len(bare), len(named))
            for k, (b, n) in enumerate(zip(bare, named)):
                same_bits(b, n, "run output %d: a bare array vs by name" % k)
            return bare

        def words(t):
            # Test oracle/inspection only: the raw 32-bit words of a result.
            a = t.detach().cpu().contiguous().numpy() if hasattr(t, "detach") else np.ascontiguousarray(t)
            return a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint8)

        def same_bits(actual, expected, what):
            a, e = words(actual), words(expected)
            assert a.shape == e.shape and np.array_equal(a, e), what + ": words differ"

        class TwoHeads(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.body = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh())
                self.a, self.b = torch.nn.Linear(8, 3), torch.nn.Linear(8, 2)

            def forward(self, x):
                h = self.body(x)
                return self.a(h), torch.sigmoid(self.b(h))

        rng = np.random.default_rng(0)
        torch.manual_seed(0)
        models = {
            "mlp": (torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2)), (32, 3)),
            "conv": (torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Flatten(),
                                         torch.nn.Linear(4 * 6 * 6, 5)), (8, 1, 6, 6)),
            "layernorm_softmax": (torch.nn.Sequential(torch.nn.Linear(5, 12), torch.nn.LayerNorm(12), torch.nn.GELU(),
                                                      torch.nn.Linear(12, 4), torch.nn.Softmax(dim=-1)), (16, 5)),
            "two_outputs": (TwoHeads(), (10, 6)),
        }

        INPUT = "input"  # the one input name every exported model of this check is given

        def export_artifact(name, net, x):
            # Test fixture preparation, outside all product operations.
            artifact = out / (name + ".onnx")
            torch.onnx.export(net, (x,), str(artifact), opset_version=17,
                              input_names=[INPUT], dynamo=False)
            return artifact

        def whole_model(name, net, shape):
            net = net.eval().to(device)
            x = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32)).to(device)
            artifact = export_artifact(name, net, x)
            imported = import_model(str(artifact))
            # (lane w482: run_torch is always served; the fallback to run for an adapter without it is gone)
            compiled = imported.run_torch
            with torch.no_grad():
                answer = compiled(x)
                eager = outputs(net(x))
                again = outputs(compiled(x))
            # run_torch's contract: one tensor for a one-output model, else a tuple of tensors (as eager PyTorch)
            assert isinstance(answer, (torch.Tensor, tuple)), f"{name}: run_torch answered {type(answer).__name__}"
            got = outputs(answer)
            for k, g in enumerate(got):
                assert isinstance(g, torch.Tensor), f"{name} output {k}: run_torch answered {type(g).__name__}"
            direct = run_host(imported, x.detach().cpu().numpy())
            assert len(got) == len(eager) == len(direct), (len(got), len(eager), len(direct))
            for k, (g, e, d, r) in enumerate(zip(got, eager, direct, again)):
                assert g.device == x.device, f"output {k} on {g.device}, input on {x.device}"
                assert tuple(g.shape) == tuple(e.shape) and g.dtype == e.dtype
                # torch sums in another order: close to eager, never claimed to be its bits
                assert torch.allclose(g.cpu(), e.cpu(), rtol=1e-4, atol=1e-5), f"{name} output {k} far from eager"
                same_bits(g, d, f"{name} output {k}: compiled vs import_model")
                same_bits(r, g, f"{name} output {k}: repeated call")
            np.savez(out / f"run-torch-{name}.npz", x=x.cpu().numpy(),
                     **{f"compiled_{k}": g.cpu().numpy() for k, g in enumerate(got)},
                     **{f"import_model_{k}": np.asarray(d) for k, d in enumerate(direct)})
            # Artifact weights are a snapshot; source mutations cannot change it.
            with torch.no_grad():
                first = next(net.parameters())
                first.mul_(0.5)
                unchanged = outputs(compiled(x))
            for k, (u, g) in enumerate(zip(unchanged, got)):
                same_bits(u, g, f"{name} output {k}: retained artifact snapshot")
            updated = import_model(str(export_artifact(name + "-updated", net, x)))
            changed = outputs(updated.run_torch(x))
            fresh = run_host(updated, x.detach().cpu().numpy())
            assert len(changed) == len(fresh), (len(changed), len(fresh))
            for k, (c, f) in enumerate(zip(changed, fresh)):
                same_bits(c, f, f"{name} output {k}: after an in-place weight change")
        for name, (net, shape) in models.items():
            checked("run_torch:" + name, lambda n=name, m=net, s=shape: whole_model(n, m, s))

        def refuses_unsupported():
            # ONNX Det (torch.det, opset 11+) is not lowered by the importer (autograd/import_lower.mojo _in_table).
            # TopK was the unsupported op here until lane onnx-ops-2 (9873fb3229) made it importable.
            class Det(torch.nn.Module):
                def forward(self, x):
                    return torch.det(x)
            square = torch.eye(3, device=device).repeat(2, 1, 1)
            artifact = export_artifact("unsupported-det", Det(), square)
            try:
                import_model(str(artifact))
            except Exception as error:
                text = "%s: %s" % (type(error).__name__, error)
                assert "UnsupportedModel" in text or "Det" in text, text
                return
            raise AssertionError("an unsupported model compiled: something ran outside mojolearn")
        checked("run_torch:refuses_unsupported_model", refuses_unsupported)

        def negative_control():
            net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU()).eval()
            x = torch.from_numpy(rng.standard_normal((4, 3), dtype=np.float32))
            direct = run_host(import_model(str(export_artifact("negative-control", net, x))), x.numpy())[0]
            changed = np.array(direct, copy=True)
            changed.view(np.uint32).flat[0] ^= 1
            try:
                same_bits(changed, direct, "negative control")
            except AssertionError:
                return
            raise AssertionError("word comparator failed to detect injected output corruption")
        checked("output_word_negative_control", negative_control)
        report["complete"] = not report["failures"]
    except Exception:
        report["failures"].append({"name": "setup", "traceback": traceback.format_exc()})
    (out / "adapter-results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"complete": report["complete"], "passed": len(report["checks"]),
                      "failures": [f["name"] for f in report["failures"]]}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
