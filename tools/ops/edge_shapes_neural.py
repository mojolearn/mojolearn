#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tools/ops/edge_shapes_neural.py -- the neural share's edge-shape sweep (lane edge-hunt-neural, 2026-12-02).

    python3 tools/ops/edge_shapes_neural.py [--jobs N] [--only NAME[,NAME]]

Runs from an INSTALLED wheel (it imports `mojolearn`, never the source tree). Once per release only (Andrew,
2026-12-02): the release CPU gate on GitHub (tools/qualify_release_host_boundary.py) and the release gate's box job
(tools/ops/release_gate_job.sh, phase edgeshapes); never on measurement, development or lane builds.

The estimators come from the public API census (`mojolearn._verification_endpoint_data`): every public class
whose `fit` is defined in a neural module (NEURAL_MODULES), so a new neural estimator is swept without an edit
here. Each is matched to an input recipe by what the class is (tabular X for the MLP-style estimators, (n, T, F)
sequences for the recurrent ones (`_CELL`), images for a class that takes `input_shape`, counts for a class with
`get_latent_representation`); a class no recipe fits prints SKIP with the reason, so it is visible, never silent.

Every case is a degenerate shape or layout through fit and predict / predict_proba / transform: one row, one
column, one row and one column, two rows, 0 rows, 1-D X where 2-D is expected, C vs F order, strided views,
float64 / int X, NaN, one class, y (n, 1), y of the wrong length, one-row predict after a many-row fit; and for
sequences one step, one feature, no step. Each case runs on device="cpu" and, on a GPU installation, on the
default device too, so an entry present on one image and missing on the other shows up. Tiny inputs and 1-2
epochs: the point is the path, never the model's quality.

Verdicts: PASS (ran, output shapes right, and a layout case gave the C-ordered X's exact answer); REFUSED (an
`expect="refuse"` or `"either"` case raised a ValueError / TypeError / NotImplementedError with a message);
FAIL (anything else: a refusal of a case that must run, a run of a case that must refuse, a wrong shape or value,
another exception type, or a crashed worker). One line per case, then
`EDGE-SHAPES share=neural pass=.. refused=.. fail=.. skip=..`; exit 1 on any FAIL.

Parallel: one worker process per (estimator, device) unit, as many at once as the host has cores (os.cpu_count,
or the affinity mask), so a crash in one unit fails that unit's cases and never the sweep.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys

SHARE = "neural"
NEURAL_MODULES = ("_x_sequence_mlp.py", "_x_sequence_rnn.py", "_x_sequence_model.py", "_cnn_classifier.py",
                  "_scvi.py", "_mamba_impl.py", "_transformer_impl.py", "embedding.py", "_x_sequence_layers.py")
# Constructor words that keep a case tiny, applied when the class takes them.
TINY = dict(max_iter=2, max_epochs=2, hidden_layer_sizes=(3,), hidden_size=3, batch_size=4, conv_channels=(2,),
            n_hidden=4, n_latent=2, random_state=0, n_epochs_kl_warmup=1)
# `Exception` itself is a native refusal raised without a class word (bindings/native_error_class.mojo); its
# subclasses outside this list (RuntimeError, SystemError, ...) are not refusals.
REFUSAL_TYPES = ("ValueError", "TypeError", "NotImplementedError", "IndexError", "Exception")
UNIT_TIMEOUT_S = 240


def _cores():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


# ---------------------------------------------------------------- the controller

def census_classes():
    """The public neural classes with a `fit`, from the installed wheel's endpoint census."""
    from mojolearn._verification_endpoint_data import DATA
    names = set()
    for e in DATA["endpoints"]:
        where = (e.get("where") or "").split(":")[0]
        if e.get("op") == "fit" and os.path.basename(where) in NEURAL_MODULES:
            names.add(e["public"])
    return sorted(names)


def sides():
    import mojolearn
    return ["cpu"] if mojolearn.vendor() == "cpu" else ["cpu", "default"]


def run_unit(public, side):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", public, side]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=UNIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return [dict(case="*", verdict="FAIL", why=f"unit timed out after {UNIT_TIMEOUT_S} s")]
    rows = []
    for line in done.stdout.splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
    if done.returncode != 0:
        tail = " | ".join(done.stderr.strip().splitlines()[-3:])
        rows.append(dict(case="*", verdict="FAIL", why=f"worker exited {done.returncode}: {tail}"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=int, default=_cores())
    p.add_argument("--only", default="")
    p.add_argument("--worker", nargs=2, metavar=("PUBLIC", "SIDE"))
    args = p.parse_args()
    if args.worker:
        return worker(*args.worker)
    classes = census_classes()
    if args.only:
        keep = set(args.only.split(","))
        classes = [c for c in classes if c.split(".")[-1] in keep]
    units = [(c, s) for c in classes for s in sides()]
    counts = dict(PASS=0, REFUSED=0, FAIL=0, SKIP=0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for (public, side), rows in zip(units, pool.map(lambda u: run_unit(*u), units)):
            name = public.split(".")[-1]
            if not rows:
                rows = [dict(case="*", verdict="FAIL", why="the worker reported no case")]
            for r in rows:
                counts[r["verdict"]] += 1
                why = (": " + r["why"]) if r.get("why") else ""
                print(f"{r['verdict']} {name} device={side} {r['case']}{why}"[:400], flush=True)
    print(f"EDGE-SHAPES share={SHARE} pass={counts['PASS']} refused={counts['REFUSED']} fail={counts['FAIL']} "
          f"skip={counts['SKIP']} units={len(units)} jobs={args.jobs}")
    return 1 if counts["FAIL"] else 0


# ---------------------------------------------------------------- the worker (one estimator on one device)

def worker(public, side):
    import inspect
    import numpy as np
    import mojolearn

    cls = getattr(mojolearn, public.split(".")[-1])
    params = inspect.signature(cls.__init__).parameters
    rng = np.random.default_rng(0)

    def emit(case, verdict, why=""):
        print(json.dumps(dict(case=case, verdict=verdict, why=why)), flush=True)

    def make(**extra):
        kw = {k: v for k, v in TINY.items() if k in params}
        kw.update(extra)
        if side == "cpu":
            kw["device"] = "cpu"
        return cls(**kw)

    if side == "cpu":
        try:
            make()
        except TypeError as e:
            if "device" in str(e):
                emit("*", "SKIP", "the class takes no device=; its default side covers it")
                return 0
        except Exception:
            pass  # a required argument: the recipe below supplies it

    def kind():
        if hasattr(cls, "_CELL"):
            return "sequence"
        if "input_shape" in params:
            return "image"
        if hasattr(cls, "get_latent_representation"):
            return "counts"
        required = [n for n, q in params.items() if n != "self" and q.default is inspect.Parameter.empty
                    and q.kind not in (q.VAR_POSITIONAL, q.VAR_KEYWORD)]
        if getattr(cls, "_estimator_type", None) in ("classifier", "regressor") and not required \
                and not hasattr(cls, "compile"):
            return "tabular"
        return None

    k = kind()
    if k is None:
        emit("*", "SKIP", "no edge-shape recipe for this class (a layer, a model built by its own calls, or a "
                          "constructor that needs arguments); add one here")
        return 0
    classifier = getattr(cls, "_estimator_type", None) == "classifier" or k == "image"

    def labels(n, distinct=2):
        return (np.arange(n) % distinct).astype(np.int64)

    def check_out(model, X, n):
        out = {}
        methods = ("get_latent_representation",) if k == "counts" else ("predict", "predict_proba", "transform")
        for method in methods:
            if not hasattr(model, method):
                continue
            if method == "predict_proba" and not classifier:
                continue
            got = np.asarray(getattr(model, method)(X))
            if got.shape[0] != n:
                raise AssertionError(f"{method} returned {got.shape[0]} rows for {n}")
            if method == "predict_proba":
                width = len(model.classes_)
                if got.ndim != 2 or got.shape[1] != width:
                    raise AssertionError(f"predict_proba shape {got.shape}, classes {width}")
            out[method] = got
        return out

    def case(name, expect, fit_args, predict_x, n_pred, model_kw=None, same_as=None, ctor=None):
        """expect: "ok" must run, "refuse" must raise a clear error, "either" may do either."""
        try:
            model = (ctor or make)(**(model_kw or {}))
            model.fit(*fit_args)
            out = check_out(model, predict_x, n_pred)
            if same_as is not None:
                for method, x_ref in same_as(model).items():
                    if not np.array_equal(out[method], x_ref, equal_nan=out[method].dtype.kind == "f"):
                        raise AssertionError(f"{method} differs from the C-ordered X's answer")
        except AssertionError as e:
            emit(name, "FAIL", str(e))
            return
        except Exception as e:
            text = f"{type(e).__name__}: {e}".replace("\n", " ")[:240]
            refusal = type(e).__name__ in REFUSAL_TYPES or any(t in str(e)[:40] for t in REFUSAL_TYPES)
            if expect == "ok" or not refusal or not str(e).strip():
                emit(name, "FAIL", text)
            else:
                emit(name, "REFUSED", text)
            return
        if expect == "refuse":
            emit(name, "FAIL", "ran where a refusal was expected")
        else:
            emit(name, "PASS")

    def layouts(X, y, n):
        """C vs F order and a strided view of the same values: the same predictions, bit for bit."""
        def ref(model):
            return check_out(model, np.ascontiguousarray(X), n)
        F = np.asfortranarray(X)
        case("F-order predict", "ok", (X, y), F, n, same_as=ref)
        wide = np.repeat(X, 2, axis=0)
        strided = wide[::2]
        case("strided predict", "ok", (X, y), strided, n, same_as=ref)
        case("F-order fit", "ok", (F, y), X, n)
        case("float64 X", "ok", (X.astype(np.float64), y), X.astype(np.float64), n)

    if k == "tabular":
        n, d = 20, 3
        X = rng.standard_normal((n, d)).astype(np.float32)
        y = labels(n) if classifier else X.sum(axis=1)
        case("baseline", "ok", (X, y), X, n)
        layouts(X, y, n)
        case("int X", "ok", ((X * 4).astype(np.int64), y), (X * 4).astype(np.int64), n)
        case("bool X", "either", (X > 0, y), X > 0, n)
        case("one column C", "ok", (X[:, :1].copy(), y), X[:, :1].copy(), n)
        case("one column F", "ok", (np.asfortranarray(X[:, :1]), y), np.asfortranarray(X[:, :1]), n)
        case("one column strided", "ok", (X[:, 1:2], y), X[:, 1:2], n)
        case("two rows", "ok", (X[:2], y[:2]), X[:2], 2)
        case("one row", "refuse" if classifier else "ok", (X[:1], y[:1]), X[:1], 1)
        case("one row one column", "refuse" if classifier else "ok", (X[:1, :1], y[:1]), X[:1, :1], 1)
        case("0 rows", "refuse", (X[:0], y[:0]), X[:0], 0)
        case("0 columns", "refuse", (X[:, :0], y), X[:, :0], n)
        case("1-D X", "refuse", (X[:, 0], y), X[:, 0], n)
        case("predict one row", "ok", (X, y), X[:1], 1)
        case("predict one row F", "ok", (X, y), np.asfortranarray(X[:1]), 1)
        case("predict wrong width", "refuse", (X, y), X[:, :2], n)
        Xn = X.copy(); Xn[0, 0] = np.nan
        case("NaN in X", "either", (Xn, y), Xn, n)
        case("y wrong length", "refuse", (X, y[:-1]), X, n)
        if classifier:
            case("one class", "refuse", (X, np.zeros(n, np.int64)), X, n)
            case("string labels", "ok", (X, np.where(y == 1, "b", "a")), X, n)
            case("three classes", "ok", (X, labels(n, 3)), X, n)
            case("y (n, 1)", "either", (X, y.reshape(-1, 1)), X, n)
        else:
            case("y (n, 1)", "ok", (X, y.reshape(-1, 1)), X, n)
            case("y (n, 2)", "ok", (X, np.stack([y, -y], axis=1)), X, n)
            case("y int", "ok", (X, labels(n, 5)), X, n)
        if hasattr(cls, "partial_fit"):
            def pf(name, expect, X1, y1, cls_kw):
                try:
                    m = make()
                    m.partial_fit(X1, y1, **cls_kw)
                    m.partial_fit(X1, y1)
                    check_out(m, X1, X1.shape[0])
                except Exception as e:
                    refusal = type(e).__name__ in REFUSAL_TYPES
                    emit(name, "REFUSED" if (refusal and expect != "ok") else "FAIL",
                         f"{type(e).__name__}: {e}"[:240])
                    return
                emit(name, "PASS")
            ckw = dict(classes=np.array([0, 1])) if classifier else {}
            pf("partial_fit one row", "ok", X[:1], y[:1], ckw)
            pf("partial_fit one column F", "ok", np.asfortranarray(X[:, :1]), y, ckw)
        return 0

    if k == "sequence":
        n, t, f = 8, 4, 2
        X = rng.standard_normal((n, t, f)).astype(np.float32)
        y = labels(n) if classifier else X[:, -1, 0].copy()
        case("baseline", "ok", (X, y), X, n)
        layouts(X, y, n)
        case("one feature", "ok", (X[:, :, :1].copy(), y), X[:, :, :1].copy(), n)
        case("one feature strided", "ok", (X[:, :, 1:2], y), X[:, :, 1:2], n)
        case("one step", "ok", (X[:, :1].copy(), y), X[:, :1].copy(), n)
        case("one step one feature", "ok", (X[:, :1, :1].copy(), y), X[:, :1, :1].copy(), n)
        case("two sequences", "ok", (X[:2], y[:2]), X[:2], 2)
        case("one sequence", "refuse" if classifier else "ok", (X[:1], y[:1]), X[:1], 1)
        case("0 sequences", "refuse", (X[:0], y[:0]), X[:0], 0)
        case("0 steps", "refuse", (X[:, :0], y), X[:, :0], n)
        case("predict 0 steps", "refuse", (X, y), X[:, :0], n)
        case("2-D X", "refuse", (X[:, :, 0], y), X[:, :, 0], n)
        case("predict one sequence", "ok", (X, y), X[:1], 1)
        case("predict longer sequences", "ok", (X, y), np.concatenate([X, X], axis=1), n)
        case("y wrong length", "refuse", (X, y[:-1]), X, n)
        case("y one too many", "refuse", (X, np.r_[y, y[:1]]), X, n)
        if classifier:
            case("one class", "refuse", (X, np.zeros(n, np.int64)), X, n)
            case("string labels", "ok", (X, np.where(y == 1, "b", "a")), X, n)
        else:
            case("y (n, 1)", "ok", (X, y.reshape(-1, 1)), X, n)
        return 0

    if k == "image":
        c, h, w = 1, 4, 4
        n = 12
        X = rng.standard_normal((n, c * h * w)).astype(np.float32)
        y = labels(n)

        def img(**kw):
            return make(input_shape=(c, h, w), **kw)
        case("baseline flat", "ok", (X, y), X, n, ctor=img)
        X4 = X.reshape(n, c, h, w)
        case("baseline images", "ok", (X4, y), X4, n, ctor=img)
        case("F-order predict", "ok", (X, y), np.asfortranarray(X), n, ctor=img,
             same_as=lambda m: check_out(m, X, n))
        case("strided predict", "ok", (X, y), np.repeat(X, 2, axis=0)[::2], n, ctor=img,
             same_as=lambda m: check_out(m, X, n))
        case("float64 X", "ok", (X.astype(np.float64), y), X.astype(np.float64), n, ctor=img)
        case("predict one image", "ok", (X, y), X[:1], 1, ctor=img)
        case("two images", "ok", (X[:2], y[:2]), X[:2], 2, ctor=img)
        case("0 images", "refuse", (X[:0], y[:0]), X[:0], 0, ctor=img)
        case("wrong width", "refuse", (X[:, :15], y), X[:, :15], n, ctor=img)
        # one class: 0.8.66 fitted it (no two-class refusal in the CNN door); either verdict until that is decided
        case("one class", "either", (X, np.zeros(n, np.int64)), X, n, ctor=img)
        case("y wrong length", "refuse", (X, y[:-1]), X, n, ctor=img)
        return 0

    if k == "counts":
        n, g = 12, 5
        X = rng.poisson(3.0, (n, g)).astype(np.float32)
        case("baseline", "ok", (X,), X, n)
        case("F-order predict", "ok", (X,), np.asfortranarray(X), n,
             same_as=lambda m: check_out(m, X, n))
        case("int64 counts", "ok", (X.astype(np.int64),), X.astype(np.int64), n)
        case("float64 counts", "ok", (X.astype(np.float64),), X.astype(np.float64), n)
        case("one gene", "either", (X[:, :1].copy(),), X[:, :1].copy(), n)
        case("one cell", "either", (X[:1],), X[:1], 1)
        case("0 cells", "refuse", (X[:0],), X[:0], 0)
        case("1-D X", "refuse", (X[:, 0],), X[:, 0], n)
        case("predict one cell", "ok", (X,), X[:1], 1)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
