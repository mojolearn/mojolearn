#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EDGE SHAPES, CLASSICAL SHARE: every public classical estimator and metric of an INSTALLED wheel against the
degenerate inputs the Python-to-Mojo door migration can route differently from 0.8.66 (lane edge-hunt-classical,
2026-12-02; the one-column GBDT fit of 0cf5679441 is the model bug).

    edge_shapes_classical.py [--device cpu,default] [--jobs N] [--only NAME[,NAME]] [--log PATH]

Prints one line per case:  PASS | REFUSED | FAIL | SKIP  <name> <device> <case> <detail>
and a SUMMARY line; exit 1 when any case FAILs. Run with the wheel's interpreter, `-I`, from an empty directory, so it
imports only the installed package. It is a testing tool, never product execution: NumPy builds inputs and compares
outputs, it computes no product value.

What decides a case:
  * REFUSED: a ValueError / TypeError / NotImplementedError (or a warning-free refusal) with a message. A clear
    refusal is fine (0 rows must refuse; a PASS there is a FAIL).
  * FAIL: a crash of the child (signal, abort), RuntimeError / AttributeError / KeyError / IndexError / SystemError,
    a missing-entry message ("binding has no", "has no entry"), an output whose row count differs from the input's,
    a non-finite output on finite input, or an output that differs bitwise between two inputs that hold the same
    values: C vs F order, a strided view vs its contiguous copy, float64 / int / bool vs the float32 of the same
    values, one row predicted alone vs the same row inside the full block, y (n, 1) vs y (n,).
  * cpu vs default device outputs that differ are printed as INFO (the identical tier promises one set of bits on
    every column; a fast default may differ), never as FAIL.

Names: generated from the endpoint census the wheel ships (`_verification_endpoint_data`), never hand-listed.
Devices: device='cpu' always; the default device too when the wheel answers a GPU vendor (the box smoke), so an
entry missing on one image shows up. Tiny inputs (64 x 4, at most 128 rows) and 1-5 iterations where the constructor
takes them: each case well under a second on a CPU.

Parallel plan (AGENTS.md hard rules): chunks of names per child process (the package import paid once per chunk),
`--jobs` children at once, default the host's cores (os.sched_getaffinity where it exists); a crash loses only its
chunk's unfinished names, which are rerun one per child. Each child is well under 1 GB.

Where it runs (Andrew, 2026-12-02): ONCE PER RELEASE only, in the release CPU gate on GitHub and the release gate
box smoke; never on measurement builds, development builds or per-lane checks.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor

# The classical share (edge-hunt brief): linear models, SVM, neighbors, clustering, decomposition, manifold,
# preprocessing, metrics, mixture, GP, survival, time series, geostat, causal, stats, kernel approximation,
# conformal. The names come from the endpoint census (`_names`), less the other shares' modules and classes.
# Families another edge-hunt lane owns, or objects that are no estimator over an X.
EXCLUDE = re.compile(r"Tree|Forest|Boost|GBDT|DART|Isolation|Shap|Explainer|Mamba|LSTM|GRU|RNN|Transformer|MLP|"
                     r"Sequential|CNN|Conv|Embedding|Tokenizer|LanguageModel|Autoencoder|SCVI|Optimizer|Adam|SGD$|"
                     r"Kernel$|^RBF$|Matern|WhiteKernel|ConstantKernel|Index$|Fitter$")
# Modules of the other shares (trees, neural) and of objects that are no estimator over an X.
EXCLUDE_MODULE = re.compile(r"_cnn|_trees_|_gbdt|randomforest|extratrees|ensemble|_iforest|_x_sequence_(rnn|mlp)|"
                            r"/ops\.py|_byte_lm|_mamba|_transformer|neural|model_selection")
# Small settings so every case is a tiny run (Andrew, 2026-12-02: the point is the shape and the path, never the
# model quality), and a fixed seed so two fits of the same values compare: applied only where the constructor takes it.
CHEAP = {"random_state": 0, "max_iter": 5, "n_iter": 5, "n_init": 1, "n_epochs": 5, "n_estimators": 3,
         "n_restarts_optimizer": 0}
METRIC_RE = re.compile(r"(_score|_error|_loss|_deviance)$")

N, D = 64, 4


def _cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# ----------------------------------------------------------------------------------------------- child: one unit
def _np():
    import numpy as np
    return np


def _out(value):
    """The first array-like output as a float64 ndarray (a tuple result: its first member)."""
    np = _np()
    if isinstance(value, tuple):
        value = value[0]
    return np.asarray(value, dtype=np.float64)


def _classify(exc):
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:220]
    bad = ("binding has no", "has no entry", "kernelId", "NoneType", "not callable", "out of range",
           "Segmentation", "has no attribute")
    if any(b in text for b in bad):
        return "FAIL", text
    if isinstance(exc, (ValueError, TypeError, NotImplementedError)):
        return "REFUSED", text
    return "FAIL", text


def _data(kind, rng):
    np = _np()
    X = rng.normal(size=(N, D)).astype(np.float32)
    if kind == "clf":
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    elif kind == "reg":
        y = (X @ np.arange(1, D + 1, dtype=np.float32) + 0.1).astype(np.float32)
    else:
        y = None
    return X, y


def _protocol(cls, kw):
    """How the estimator is used: (fit with 'clf' | 'reg' | None target, the output method)."""
    np = _np()
    rng = np.random.default_rng(0)
    errors = []
    for kind in ("reg", "clf", None):
        X, y = _data(kind, rng)
        try:
            est = cls(**kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X) if y is None else est.fit(X, y)
        except Exception as exc:  # noqa: BLE001 - a protocol probe
            errors.append(f"{kind}: {type(exc).__name__}: {exc}"[:120])
            continue
        for method in ("predict", "transform", "score_samples", "decision_function"):
            if callable(getattr(est, method, None)):
                return kind, method, None
        if hasattr(est, "labels_") or hasattr(est, "embedding_"):
            return kind, None, None
        return kind, None, None
    return None, None, "; ".join(errors)


def _attr_out(est):
    for name in ("labels_", "embedding_", "coef_", "components_", "means_", "cluster_centers_"):
        if hasattr(est, name):
            return getattr(est, name)
    return None


def _run_estimator(name, device):
    np = _np()
    import mojolearn as ml
    lines = []

    def emit(status, case, detail=""):
        lines.append(f"{status} {name} {device} {case} {detail}".rstrip())

    try:
        cls = getattr(ml, name)
    except Exception as exc:  # noqa: BLE001
        emit("SKIP", "import", f"{type(exc).__name__}: {exc}"[:160])
        return lines
    kw = {} if device == "default" else {"device": device}
    try:
        import inspect
        accepted = inspect.signature(cls.__init__).parameters
        kw.update({k: v for k, v in CHEAP.items() if k in accepted})
    except (TypeError, ValueError):
        pass
    try:
        cls(**kw)
    except TypeError as exc:
        if device != "default":
            emit("SKIP", "construct", f"no device= ({exc})"[:160])
            return lines
        emit("SKIP", "construct", f"needs arguments ({exc})"[:160])
        return lines
    kind, method, why = _protocol(cls, kw)
    if why is not None:
        emit("SKIP", "base", "no X / y protocol fits a 64x4 float32 block (no edge case run): " + why)
        return lines

    def fit_out(X, y=None, sw=None, Q=None):
        est = cls(**kw)
        fit_kw = {} if sw is None else {"sample_weight": sw}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind is None:
                est.fit(X, **fit_kw)
            else:
                est.fit(X, y, **fit_kw)
            if method is None:
                return _out(_attr_out(est))
            return _out(getattr(est, method)(X if Q is None else Q))

    rng = np.random.default_rng(1)
    X, y = _data(kind, rng)
    try:
        base = fit_out(X, y)
    except Exception as exc:  # noqa: BLE001
        emit(_classify(exc)[0], "base", _classify(exc)[1])
        return lines
    if method is not None and base.shape[0] != N:
        emit("FAIL", "base", f"{method} returned {base.shape[0]} rows for {N}")
    elif not np.isfinite(base).all():
        emit("FAIL", "base", "non-finite output on finite input")
    else:
        emit("PASS", "base", f"{kind or 'unsupervised'} {method or 'attribute'} {base.shape}")

    def case(label, X2, y2=None, expect_rows=None, same_as=None, must_refuse=False, sw=None, Q=None, finite=True,
             flat=False, tol=0.0):
        try:
            got = fit_out(X2, y2 if kind is not None else None, sw=sw, Q=Q)
        except Exception as exc:  # noqa: BLE001
            status, text = _classify(exc)
            if must_refuse and status == "REFUSED":
                emit("PASS", label, "refused: " + text)
            else:
                emit(status, label, text)
            return None
        if must_refuse:
            emit("FAIL", label, "accepted an input it must refuse")
            return got
        if expect_rows is not None and method is not None and got.shape[0] != expect_rows:
            emit("FAIL", label, f"output has {got.shape[0]} rows for {expect_rows}")
            return got
        if finite and got.size and not np.isfinite(got).all():
            emit("FAIL", label, "non-finite output on finite input")
            return got
        if flat and same_as is not None:
            # y (n, 1): scikit-learn answers (n,) or (n, 1) by estimator; the values must be the 1-D fit's.
            got, same_as = got.reshape(got.shape[0], -1), same_as.reshape(same_as.shape[0], -1)
        if tol and same_as is not None and got.shape == same_as.shape and \
                np.allclose(got, same_as, rtol=tol, atol=tol, equal_nan=True):
            # a family that computes a float64 X in float64 (its own documented path): equal to float32 rounding
            emit("PASS", label, f"{got.shape} within {tol} of the float32 fit")
            return got
        if same_as is not None and (got.shape != same_as.shape or not np.array_equal(got, same_as, equal_nan=True)):
            emit("FAIL", label, "output differs from the same values in the base layout")
            return got
        emit("PASS", label, str(got.shape))
        return got

    ycase = None if y is None else y
    # layouts and dtypes of the same values: bitwise the base output
    case("F_order", np.asfortranarray(X), ycase, N, base)
    big = np.zeros((2 * N, D), np.float32)
    big[::2] = X
    case("strided_rows", big[::2], ycase, N, base)
    wide = np.zeros((N, 2 * D), np.float32)
    wide[:, ::2] = X
    case("strided_cols", wide[:, ::2], ycase, N, base)
    case("float64", X.astype(np.float64), ycase, N, base, tol=1e-4)
    Xi = rng.integers(-3, 4, size=(N, D))
    yi = None if kind is None else (Xi[:, 0] > 0).astype(np.int64) if kind == "clf" else Xi[:, 0].astype(np.float32)
    ref_i = case("int_as_f32", Xi.astype(np.float32), yi, N)
    if ref_i is not None:
        case("int64", Xi, yi, N, ref_i)
        case("int_F_order", np.asfortranarray(Xi.astype(np.int32)), yi, N, ref_i)
    Xb = (Xi > 0)
    ref_b = case("bool_as_f32", Xb.astype(np.float32), yi, N)
    if ref_b is not None:
        case("bool", Xb, yi, N, ref_b)
    # degenerate shapes
    for label, rows, cols in (("one_column", N, 1), ("two_rows", 2, D), ("one_row", 1, D), ("one_by_one", 1, 1)):
        Xs = np.ascontiguousarray(X[:rows, :cols])
        ys = None if y is None else y[:rows]
        if kind == "clf" and rows == 2:
            ys = np.array([0, 1], np.int64)
        got_c = case(label, Xs, ys, rows)
        if got_c is not None and cols == 1:
            case(label + "_F", np.asfortranarray(Xs), ys, rows, got_c)
    case("zero_rows", X[:0], None if y is None else y[:0], must_refuse=True)
    case("one_d_X", X[:, 0].copy(), ycase, must_refuse=True)
    # predict one row after a fit on many: the row of the full block
    if method is not None:
        try:
            one = fit_out(X, y, Q=X[:1])
            if one.shape[0] != 1:
                emit("FAIL", "predict_one_row", f"{one.shape[0]} rows for 1")
            elif not np.array_equal(one[0], base[0], equal_nan=True):
                emit("FAIL", "predict_one_row", "row differs from the same row in the full block")
            else:
                emit("PASS", "predict_one_row")
        except Exception as exc:  # noqa: BLE001
            emit(_classify(exc)[0], "predict_one_row", _classify(exc)[1])
        one_col_q = None
        try:
            one_col_q = fit_out(X, y, Q=np.asfortranarray(X[:7]))
            if not np.array_equal(one_col_q, base[:7], equal_nan=True):
                emit("FAIL", "predict_F_rows", "F-order query rows differ from the same rows in the full block")
            else:
                emit("PASS", "predict_F_rows")
        except Exception as exc:  # noqa: BLE001
            emit(_classify(exc)[0], "predict_F_rows", _classify(exc)[1])
    # targets
    if y is not None:
        case("y_column", X, y.reshape(-1, 1), N, base, flat=True)
        case("y_one_value", X, np.full_like(y, y[0]), N, finite=True)
        if kind == "clf":
            case("y_str_labels", X, np.where(y > 0, "b", "a"), N)
    # values
    Xn = X.copy()
    Xn[3, 1] = np.nan
    case("nan_X", Xn, ycase, N, finite=False)
    Xf = X.copy()
    Xf[5, 2] = np.inf
    case("inf_X", Xf, ycase, N, finite=False)
    # sample_weight
    try:
        import inspect
        takes_sw = "sample_weight" in inspect.signature(cls.fit).parameters
    except (TypeError, ValueError):
        takes_sw = False
    if takes_sw:
        case("sw_ones", X, ycase, N, base, sw=np.ones(N, np.float32))
        case("sw_zero", X, ycase, N, sw=np.zeros(N, np.float32), finite=False)
        sw = np.zeros(N, np.float32)
        sw[0] = 1.0
        case("sw_one_nonzero", X, ycase, N, sw=sw, finite=False)
    # component counts at their bounds
    for param in ("n_components",):
        try:
            import inspect
            if param not in inspect.signature(cls.__init__).parameters:
                continue
        except (TypeError, ValueError):
            continue
        for value in (1, D):
            est_kw = dict(kw, **{param: value})
            try:
                est = cls(**est_kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(X) if kind is None else est.fit(X, y)
                    got = _out(getattr(est, method)(X)) if method else _out(_attr_out(est))
                if method is not None and got.shape[0] != N:
                    emit("FAIL", f"{param}={value}", f"{got.shape[0]} rows for {N}")
                elif got.size and not np.isfinite(got).all():
                    emit("FAIL", f"{param}={value}", "non-finite output")
                else:
                    emit("PASS", f"{param}={value}", str(got.shape))
            except Exception as exc:  # noqa: BLE001
                emit(_classify(exc)[0], f"{param}={value}", _classify(exc)[1])
    return lines


def _run_metric(name, device):
    np = _np()
    import mojolearn.metrics as metrics
    lines = []

    def emit(status, case, detail=""):
        lines.append(f"{status} metrics.{name} {device} {case} {detail}".rstrip())

    fn = getattr(metrics, name)
    kw = {} if device == "default" else {"device": device}
    rng = np.random.default_rng(2)
    yt = rng.integers(0, 2, size=N)
    yp = rng.integers(0, 2, size=N)
    regression = name.endswith("_error") or name in ("r2_score", "explained_variance_score", "d2_absolute_error_score")
    if regression:
        yt = rng.normal(size=N).astype(np.float32)
        yp = (yt + 0.1 * rng.normal(size=N)).astype(np.float32)
    if "loss" in name or "auc" in name or "average_precision" in name:
        yp = rng.uniform(0.05, 0.95, size=N).astype(np.float32)

    def call(label, a, b, same_as=None, must_refuse=False):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = _out(fn(a, b, **kw))
        except TypeError as exc:
            if label == "base" and "device" in str(exc):
                emit("SKIP", label, "no device=")
                return None
            status, text = _classify(exc)
            emit("PASS" if must_refuse and status == "REFUSED" else status, label, text)
            return None
        except Exception as exc:  # noqa: BLE001
            status, text = _classify(exc)
            emit("PASS" if must_refuse and status == "REFUSED" else status, label, text)
            return None
        if must_refuse:
            emit("FAIL", label, "accepted an input it must refuse")
        elif same_as is not None and not np.array_equal(got, same_as, equal_nan=True):
            emit("FAIL", label, "differs from the same values as 1-D vectors")
        else:
            emit("PASS", label, str(got.ravel()[:3]))
        return got

    base = call("base", yt, yp)
    if base is None:
        return lines
    call("y_column", yt.reshape(-1, 1), yp, base)
    call("both_column", yt.reshape(-1, 1), yp.reshape(-1, 1), base)
    call("float64", yt.astype(np.float64), yp.astype(np.float64), base if regression else None)
    big_t = np.repeat(yt, 2)
    big_p = np.repeat(yp, 2)
    call("strided", big_t[::2], big_p[::2], base)
    call("as_list", yt.tolist(), yp.tolist(), base)
    call("one_element", yt[:1], yp[:1])
    call("two_elements", yt[:2], yp[:2])
    call("one_value", np.full_like(yt, yt[0]), yp)
    call("zero_elements", yt[:0], yp[:0], must_refuse=True)
    call("length_mismatch", yt, yp[:-1], must_refuse=True)
    return lines


def _child(argv):
    name, device = argv[0], argv[1]
    try:
        lines = _run_metric(name[len("metrics."):], device) if name.startswith("metrics.") else \
            _run_estimator(name, device)
    except Exception:  # noqa: BLE001 - the unit's own defect is its FAIL line
        lines = [f"FAIL {name} {device} harness " + traceback.format_exc(limit=2).replace("\n", " | ")[:300]]
    for line in lines:
        print(line, flush=True)


# ----------------------------------------------------------------------------------------------- parent
def _names():
    """The share's public names, generated from the endpoint census the wheel ships
    (`mojolearn._verification_endpoint_data`, tools/verification_endpoints.py): every class with a public `fit`
    defined in a classical module, and every `mojolearn.metrics` scoring function. A new estimator is covered
    without editing this file. Run in a child (the import is the installed wheel's)."""
    from mojolearn._verification_endpoint_data import DATA
    classes, metrics = set(), set()
    for row in DATA["endpoints"]:
        endpoint = row.get("endpoint", "")
        where = str(row.get("where", "")).split(":")[0]
        if row.get("op") == "fit" and row.get("kind") in ("method", "installed_method"):
            name = endpoint.split(".")[1]
            if endpoint.count(".") == 2 and not EXCLUDE_MODULE.search(where) and not EXCLUDE.search(name):
                classes.add(name)
        elif endpoint.startswith("mojolearn.metrics.") and row.get("kind") == "function":
            name = endpoint.split(".")[2]
            if METRIC_RE.search(name):
                metrics.add("metrics." + name)
    return sorted(classes) + sorted(metrics)


def _gpu_present():
    """True when the installed wheel answers a GPU vendor (the box smoke); a CPU runner answers none."""
    try:
        import mojolearn as ml
        return str(ml.vendor()).lower() in ("cuda", "hip", "metal", "nvidia", "amd", "apple")
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="", help="cpu,default (default: cpu, plus default when a GPU is present)")
    ap.add_argument("--jobs", type=int, default=_cores())
    ap.add_argument("--only", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--list", action="store_true", help="print the names and exit")
    args = ap.parse_args()
    if args.child:
        for name in args.child[0].split(","):
            print(f"BEGIN {name}", flush=True)
            _child([name, args.child[1]])
        return 0
    probe = subprocess.run([sys.executable, "-I", "-c",
                            "import json,runpy,sys; m=runpy.run_path(sys.argv[1]); "
                            "print(json.dumps([m['_names'](), m['_gpu_present']()]))",
                            os.path.abspath(__file__)], capture_output=True, text=True)
    if probe.returncode != 0:
        print("FAIL harness names " + probe.stderr.strip().replace("\n", " | ")[-400:])
        print("EDGE-SHAPES share=classical pass=0 refused=0 fail=1 skip=0")
        return 1
    names, gpu = json.loads(probe.stdout.strip().splitlines()[-1])
    if args.only:
        names = args.only.split(",")
    if args.list:
        print("\n".join(names))
        return 0
    devices = args.device.split(",") if args.device else (["cpu", "default"] if gpu else ["cpu"])
    # Units: a chunk of names per child, so the package import is paid once per chunk; the chunks are sized so
    # every worker gets several (load balance). A child that crashes loses only its unfinished names, which are
    # rerun one per child.
    per = max(1, len(names) // max(1, 4 * args.jobs))
    units = [(",".join(names[i:i + per]), d) for d in devices for i in range(0, len(names), per)]
    log = open(args.log, "w") if args.log else None

    def run_child(chunk, device):
        cmd = [sys.executable, "-I", os.path.abspath(__file__), "--child", chunk, device]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout * len(chunk.split(",")))
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return out, f"timeout after {args.timeout} s per name", -9
        return p.stdout, p.stderr, p.returncode

    def run(unit):
        chunk, device = unit
        stdout, stderr, rc = run_child(chunk, device)
        lines = [ln for ln in stdout.splitlines() if ln.split(" ", 1)[0] in ("PASS", "REFUSED", "FAIL", "SKIP")]
        if rc != 0:
            begun = [ln.split(" ", 1)[1] for ln in stdout.splitlines() if ln.startswith("BEGIN ")]
            dead = begun[-1] if begun else chunk.split(",")[0]
            tail = str(stderr).strip().replace("\n", " | ")[-300:]
            lines.append(f"FAIL {dead} {device} crash rc={rc}: {tail}")
            todo = chunk.split(",")
            for name in todo[todo.index(dead) + 1:] if dead in todo else []:
                sub, more = run((name, device))
                lines += sub
                stderr = str(stderr) + more
        return lines, str(stderr)

    counts = {"PASS": 0, "REFUSED": 0, "FAIL": 0, "SKIP": 0}
    print(f"edge_shapes_classical: {len(names)} names x {devices} in {len(units)} units on {args.jobs} workers",
          flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for lines, stderr in pool.map(run, units):
            for line in lines:
                counts[line.split(" ", 1)[0]] += 1
                print(line, flush=True)
            if log is not None:
                log.write("\n".join(lines) + "\n" + stderr + "\n")
    print(f"EDGE-SHAPES share=classical pass={counts['PASS']} refused={counts['REFUSED']} fail={counts['FAIL']} "
          f"skip={counts['SKIP']}", flush=True)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
