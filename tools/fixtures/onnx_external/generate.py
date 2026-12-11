#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EXTERNALLY EXPORTED ONNX MODELS, AND WHAT THE ORIGINAL RUNTIME ANSWERS (lane onnx-ext, 2026-12-11).

Andrew, 2026-12-11: "load one externally exported ONNX model through the installed public API and compare its
predictions with the original runtime. Include an input that exercises a known semantic difference, such as an unseen
LabelEncoder category." This tool makes those models and that reference ONCE; the test
(tests/api/test_onnx_external.py) reads only the committed files and imports neither onnx nor onnxruntime.

    python3 -I tools/fixtures/onnx_external/generate.py [--out DIR] [--any-version]

A TEST TOOL, never product code and never imported by the product: scikit-learn fits tiny models with fixed seeds,
skl2onnx exports them (the exporter people use), onnxruntime runs them (the ORIGINAL RUNTIME, an independent oracle:
Mojolearn's reader and kernels share nothing with it). It writes under tests/fixtures/onnx_external/:

  rf.onnx               RandomForestClassifier, 4 trees, depth 3, 3 classes (TreeEnsembleClassifier, no ZipMap)
  zero_threshold.onnx   DecisionTreeClassifier whose split x0 <= 0.0 sits in the float32 subnormal band
  logreg.onnx           LogisticRegression, multinomial, 3 classes (LinearClassifier SOFTMAX, a ZipMap after it:
                        skl2onnx's default, stated as the option zipmap True)
  label_encoder.onnx    LabelEncoder of str labels (ai.onnx.ml LabelEncoder with its default_int64)
  rf_pipeline.onnx      StandardScaler + RandomForestClassifier in one graph (Scaler, TreeEnsembleClassifier)
  <model>.json          the inputs and onnxruntime's outputs: float32 words as 8-digit hex bits (exact), labels and
                        codes as integers, scikit-learn's own answer beside them where it exists (information only)
  PROVENANCE.json       package versions, opsets, seed, the command, the sha256 of every file written

THE SEMANTIC-DIFFERENCE INPUTS (each premise is checked here; a fixture that does not show it is refused, so the
committed files always exercise what the test asserts):
  rf "nan"              a NaN feature: onnxruntime routes it by nodes_missing_value_tracks_true; Mojolearn's forest
                        refuses a NaN X in words (its admission)
  rf "subnormal"        a float32 subnormal feature: every threshold of rf.onnx is a normal float32, so `identical`'s
                        flush of a subnormal input to zero cannot change a branch: equal
  rf "threshold"        tree 0's root feature set exactly to its float32 threshold (BRANCH_LEQ: left in onnxruntime);
                        scikit-learn compares against its float64 threshold, which skl2onnx rounded to float32, so
                        scikit-learn may answer otherwise ("rounds_up" records it); Mojolearn reads the file's float32
                        test: equal to onnxruntime
  zero_threshold        a split at 0.0: `identical` refuses the whole model in words (it flushes a subnormal x to 0
                        before the compare, so +subnormal and 0 would take one branch where ONNX splits them) and names
                        `fast`; `fast` loads it; the +/- subnormal rows go right / left in onnxruntime
  label_encoder "zebra" and "": labels outside the classes; onnxruntime answers default_int64; scikit-learn refuses
  rf_pipeline           a Scaler feeding a TreeEnsembleClassifier (skl2onnx's Pipeline(StandardScaler, forest)):
                        Mojolearn folds the Scaler exactly into the trees' float32 tests and loads the forest (audit
                        onnx-ext); "rows" and "fold_edge" (tree 0's root feature on the largest float32 x whose scaled
                        value passes the root's test, and on the float32 just past it: onnxruntime splits them): equal

Pinned versions (`PINS`; --any-version records whatever is installed instead of refusing). onnxruntime runs with one
intra-op thread so its tree sums are in tree order (the reference is the runtime's sequential arithmetic).

PARALLEL PLAN: the five models are independent units, run across min(5, cores) worker processes; each unit is a few
milliseconds of fitting and one export, so nothing larger is worth splitting.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tests" / "fixtures" / "onnx_external"
PINS = {"numpy": "1.26.4", "scikit-learn": "1.5.2", "skl2onnx": "1.17.0", "onnx": "1.16.2", "onnxruntime": "1.19.2", "protobuf": "4.25.5"}
#: the default domain's opset and ai.onnx.ml 3 (TreeEnsembleClassifier v3, LinearClassifier v1, LabelEncoder v2): the
#: opsets Mojolearn's import reads (core/onnx_ml_import.mojo "VERSIONS READ"); ai.onnx.ml 5 would write TreeEnsemble
OPSETS = {"": 17, "ai.onnx.ml": 3}
SEED = 20261211
F32_MIN_NORMAL = 2.0 ** -126
#: a positive float32 subnormal (about 1.4e-42)
SUBNORMAL_BITS = 0x00000400
#: rows whose two most likely classes are closer than this are not used (a near tie decides a label by rounding)
CLEAR_GAP = 1e-3


class PremiseError(RuntimeError):
    """The exported model or the runtime's answer does not show what the fixture is for."""


def _premise(ok, what):
    if not ok:
        raise PremiseError(what)


def hex_f32(a):
    """A float32 array as {"shape", "f32_hex": its words' bits, row-major}: exact, NaN payloads included."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return {"shape": list(a.shape), "f32_hex": ["%08x" % w for w in a.view(np.uint32).ravel().tolist()]}


def ints(a):
    return [int(v) for v in np.asarray(a).ravel().tolist()]


def _session(raw):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1  # module note: the runtime's sums in tree order
    so.inter_op_num_threads = 1
    return ort.InferenceSession(raw, so, providers=["CPUExecutionProvider"])


def _nodes(model, op):
    return [n for n in model.graph.node if n.op_type == op]


def _attr(node, name):
    from onnx import helper
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return None


def _classify(sess, x, classes):
    """onnxruntime's (output names, labels, probabilities float32 [n, k]) of a classifier; a ZipMap output (a list of
    {class: probability}) laid out in the class order."""
    outs = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x, dtype=np.float32)})
    names = [o.name for o in sess.get_outputs()]
    prob = outs[1]
    if isinstance(prob, list):
        prob = [[row[c] for c in classes] for row in prob]
    return names, np.asarray(outs[0]).astype(np.int64), np.asarray(prob, dtype=np.float32)


def _clear(prob):
    s = np.sort(prob, axis=1)
    return (s[:, -1] - s[:, -2]) > CLEAR_GAP


def _case(sess, x, classes, sk=None):
    names, label, prob = _classify(sess, x, classes)
    case = {"X": hex_f32(x), "ort": {"outputs": names, "label": ints(label), "probabilities": hex_f32(prob)}}
    if sk is not None:
        case["sklearn"] = {"label": ints(sk.predict(x)),
                           "probabilities": hex_f32(sk.predict_proba(x).astype(np.float32))}
    return case


def _data():
    """60 training rows in [1, 2) (every threshold a normal float32), three classes, and 64 candidate rows."""
    rng = np.random.default_rng(SEED)
    x = rng.uniform(1.0, 2.0, size=(60, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 3.0).astype(np.int64) + (x[:, 2] > 1.6).astype(np.int64)
    pool = rng.uniform(1.0, 2.0, size=(64, 4)).astype(np.float32)
    _premise(sorted(set(y.tolist())) == [0, 1, 2], "the training labels are not the three classes 0, 1, 2")
    return x, y, pool


def _model_info(model):
    return {"ir_version": int(model.ir_version), "producer": "%s %s" % (model.producer_name, model.producer_version),
            "opset_import": {(o.domain or ""): int(o.version) for o in model.opset_import},
            "ops": sorted({"%s:%s" % (n.domain or "", n.op_type) for n in model.graph.node})}


def _export(model_obj, initial_types, options=None):
    from skl2onnx import convert_sklearn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return convert_sklearn(model_obj, name=type(model_obj).__name__, initial_types=initial_types,
                               target_opset=OPSETS, options=options)


def _float_input(d):
    from skl2onnx.common.data_types import FloatTensorType
    return [("X", FloatTensorType([None, d]))]


def _boundary_pair(sess, pool, classes, feature, left, right):
    """Two otherwise identical rows whose reference probabilities expose a changed branch."""
    pairs = np.repeat(pool, 2, axis=0)
    pairs[0::2, feature] = left
    pairs[1::2, feature] = right
    prob = _classify(sess, pairs, classes)[2]
    clear = _clear(prob)
    candidates = np.flatnonzero(clear[0::2] & clear[1::2] &
                                (np.max(np.abs(prob[0::2] - prob[1::2]), axis=1) > CLEAR_GAP))
    _premise(len(candidates) > 0, "no reference probability distinguishes the two sides of the root split")
    first = 2 * candidates[0]
    return pairs[first:first + 2]


def unit_rf():
    from sklearn.ensemble import RandomForestClassifier
    x, y, pool = _data()
    rf = RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0).fit(x, y)
    model = _export(rf, _float_input(4), {RandomForestClassifier: {"zipmap": False}})
    raw = model.SerializeToString()
    ens = _nodes(model, "TreeEnsembleClassifier")
    _premise(len(ens) == 1 and len(model.graph.node) <= 3, "rf.onnx is not one TreeEnsembleClassifier (ops %s)"
             % _model_info(model)["ops"])
    node = ens[0]
    modes = [m.decode() if isinstance(m, bytes) else m for m in _attr(node, "nodes_modes")]
    values = np.asarray(_attr(node, "nodes_values"), dtype=np.float64)
    split = np.array([m != "LEAF" for m in modes])
    _premise(set(m for m, s in zip(modes, split) if s) == {"BRANCH_LEQ"}, "rf.onnx's splits are not all BRANCH_LEQ")
    _premise(bool(np.all(np.abs(values[split]) >= F32_MIN_NORMAL)),
             "a threshold of rf.onnx lies in the subnormal band (identical would refuse it; its case is zero_threshold)")
    classes = [int(c) for c in rf.classes_]
    sess = _session(raw)
    _, _, prob = _classify(sess, pool, classes)
    keep = np.flatnonzero(_clear(prob))[:8]
    _premise(len(keep) == 8, "fewer than 8 candidate rows have a clear most likely class")
    rows = pool[keep]
    cases = {"rows": _case(sess, rows, classes, rf)}
    nan = rows[:1].copy()
    nan[0, 0] = np.nan
    cases["nan"] = _case(sess, nan, classes)
    sub = rows[:1].copy()
    sub[0, 1] = np.array([SUBNORMAL_BITS], dtype=np.uint32).view(np.float32)[0]
    cases["subnormal"] = _case(sess, sub, classes, rf)
    # tree 0's root (every row reaches it): its feature set to the file's float32 threshold
    tree_ids = list(_attr(node, "nodes_treeids"))
    node_ids = list(_attr(node, "nodes_nodeids"))
    at = next(i for i in range(len(tree_ids)) if tree_ids[i] == 0 and node_ids[i] == 0)
    feature = int(_attr(node, "nodes_featureids")[at])
    t32 = np.float32(values[at])
    t64 = float(rf.estimators_[0].tree_.threshold[0])
    _premise(int(rf.estimators_[0].tree_.feature[0]) == feature, "tree 0's root feature differs between the model "
             "and the file")
    chosen = _boundary_pair(sess, pool, classes, feature, t32, np.nextafter(t32, np.float32(np.inf)))
    case = _case(sess, chosen, classes, rf)
    case["threshold"] = {"tree": 0, "node": 0, "feature": feature, "onnx_f32_hex": "%08x" % int(
        np.array([t32]).view(np.uint32)[0]), "sklearn_f64_hex": t64.hex(), "rounds_up": bool(float(t32) > t64)}
    cases["threshold"] = case
    doc = {"model": "rf.onnx", "kind": "classifier", "classes": classes, "info": _model_info(model), "cases": cases}
    return [("rf.onnx", raw), ("rf.json", _json(doc))]


def unit_zero_threshold():
    from sklearn.tree import DecisionTreeClassifier
    x = np.array([[-0.5, 0.0], [0.5, 0.0], [-0.5, 5.0], [0.5, 5.0]] * 4, dtype=np.float32)
    y = np.array([0, 1, 2, 2] * 4, dtype=np.int64)
    dt = DecisionTreeClassifier(max_depth=2, random_state=0).fit(x, y)
    model = _export(dt, _float_input(2), {DecisionTreeClassifier: {"zipmap": False}})
    raw = model.SerializeToString()
    node = _nodes(model, "TreeEnsembleClassifier")[0]
    modes = [m.decode() if isinstance(m, bytes) else m for m in _attr(node, "nodes_modes")]
    values = [float(v) for v, m in zip(_attr(node, "nodes_values"), modes) if m != "LEAF"]
    _premise(0.0 in values, "zero_threshold.onnx has no split at 0.0 (thresholds %s)" % values)
    classes = [int(c) for c in dt.classes_]
    sess = _session(raw)
    sub = float(np.array([SUBNORMAL_BITS], dtype=np.uint32).view(np.float32)[0])
    rows = np.array([[-0.5, 0.0], [0.5, 0.0], [0.25, 5.0], [0.0, 0.0]], dtype=np.float32)
    subs = np.array([[sub, 0.0], [-sub, 0.0]], dtype=np.float32)
    cases = {"rows": _case(sess, rows, classes, dt), "subnormal": _case(sess, subs, classes, dt)}
    _premise(cases["rows"]["ort"]["label"] == [0, 1, 2, 0], "the zero-threshold tree's rows are not 0, 1, 2, 0")
    _premise(cases["subnormal"]["ort"]["label"] == [1, 0], "onnxruntime does not split +subnormal (right, class 1) "
             "from -subnormal (left, class 0): a flushing runtime cannot show the difference")
    doc = {"model": "zero_threshold.onnx", "kind": "classifier", "classes": classes, "info": _model_info(model),
           "cases": cases}
    return [("zero_threshold.onnx", raw), ("zero_threshold.json", _json(doc))]


def unit_logreg():
    from sklearn.linear_model import LogisticRegression
    x, y, pool = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scikit-learn 1.5 warns that multi_class is deprecated; it is honoured
        lr = LogisticRegression(multi_class="multinomial", max_iter=2000).fit(x, y)
    # skl2onnx's default stated explicitly (audit onnx-ext): a ZipMap of the probabilities, the shape most exported
    # classifiers have; the forests set zipmap False (probabilities as a tensor)
    model = _export(lr, _float_input(4), {LogisticRegression: {"zipmap": True}})
    raw = model.SerializeToString()
    lc = _nodes(model, "LinearClassifier")
    _premise(len(lc) == 1, "logreg.onnx is not one LinearClassifier")
    post = _attr(lc[0], "post_transform")
    post = post.decode() if isinstance(post, bytes) else post
    _premise(post == "SOFTMAX", "logreg.onnx's post_transform is %r, not SOFTMAX (multinomial)" % post)
    _premise(len(_nodes(model, "ZipMap")) == 1, "logreg.onnx has no ZipMap (skl2onnx's default export)")
    classes = [int(c) for c in lr.classes_]
    sess = _session(raw)
    _, _, prob = _classify(sess, pool, classes)
    keep = np.flatnonzero(_clear(prob))[:8]
    _premise(len(keep) == 8, "fewer than 8 candidate rows have a clear most likely class")
    doc = {"model": "logreg.onnx", "kind": "classifier", "classes": classes, "info": _model_info(model),
           "cases": {"rows": _case(sess, pool[keep], classes, lr)}}
    return [("logreg.onnx", raw), ("logreg.json", _json(doc))]


def unit_label_encoder():
    from sklearn.preprocessing import LabelEncoder
    from skl2onnx.common.data_types import StringTensorType
    le = LabelEncoder().fit(["cat", "dog", "fish", "dog"])
    model = _export(le, [("y", StringTensorType([None]))])
    raw = model.SerializeToString()
    enc = _nodes(model, "LabelEncoder")
    _premise(len(enc) == 1, "label_encoder.onnx is not one LabelEncoder")
    default = _attr(enc[0], "default_int64")
    default = -1 if default is None else int(default)  # ONNX's default when the attribute is absent
    inputs = ["dog", "cat", "zebra", "fish", ""]
    sess = _session(raw)
    codes = ints(sess.run(None, {sess.get_inputs()[0].name: np.array(inputs, dtype=object)})[0])
    _premise(codes[2] == default and codes[4] == default, "onnxruntime does not answer default_int64 for an unseen "
             "label (%s)" % codes)
    try:
        le.transform(inputs)
        said = None
    except ValueError as e:
        said = "ValueError: %s" % e
    _premise(said is not None, "scikit-learn answered an unseen label")
    doc = {"model": "label_encoder.onnx", "kind": "label_encoder", "classes": [str(c) for c in le.classes_],
           "default_int64": default, "info": _model_info(model),
           "cases": {"labels": {"y": inputs, "ort": {"codes": codes}, "sklearn": {"refusal": said},
                                "unseen": [i for i, v in enumerate(inputs) if v not in set(le.classes_)]}}}
    return [("label_encoder.onnx", raw), ("label_encoder.json", _json(doc))]


def unit_pipeline():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    x, y, pool = _data()
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("rf", RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0))]).fit(x, y)
    model = _export(pipe, _float_input(4), {RandomForestClassifier: {"zipmap": False}})
    raw = model.SerializeToString()
    scalers, ens = _nodes(model, "Scaler"), _nodes(model, "TreeEnsembleClassifier")
    _premise(len(scalers) == 1 and len(ens) == 1,
             "rf_pipeline.onnx is not a Scaler and a TreeEnsembleClassifier (ops %s)" % _model_info(model)["ops"])
    # audit onnx-ext: Mojolearn folds the Scaler into the trees' tests when the Scaler's output is the ensemble's input
    _premise(list(scalers[0].output)[0] == list(ens[0].input)[0], "rf_pipeline.onnx's Scaler does not feed the "
             "TreeEnsembleClassifier directly")
    node = ens[0]
    modes = [m.decode() if isinstance(m, bytes) else m for m in _attr(node, "nodes_modes")]
    _premise(set(m for m in modes if m != "LEAF") == {"BRANCH_LEQ"}, "rf_pipeline.onnx's splits are not all "
             "BRANCH_LEQ")
    offset = np.asarray(_attr(scalers[0], "offset"), dtype=np.float32)
    scale = np.asarray(_attr(scalers[0], "scale"), dtype=np.float32)
    _premise(offset.shape == (4,) and scale.shape == (4,) and bool(np.all(scale != 0)),
             "rf_pipeline.onnx's Scaler is not one nonzero float32 offset and scale per feature")
    classes = [int(c) for c in pipe.classes_]
    sess = _session(raw)
    _, _, prob = _classify(sess, pool, classes)
    keep = np.flatnonzero(_clear(prob))[:8]
    _premise(len(keep) == 8, "fewer than 8 candidate rows have a clear most likely class")
    rows = pool[keep]
    cases = {"rows": _case(sess, rows, classes, pipe)}
    # THE FOLD'S EDGE: tree 0's root tests y_f = (x_f - offset_f) * scale_f (float32 steps) <= t; X* is the largest
    # float32 x_f with y_f <= t when scale_f > 0 (the smallest with y_f <= t when scale_f < 0). One row with x_f = X*,
    # one with x_f the float32 just past it on the other side: onnxruntime sends them to different children of the root
    tree_ids = list(_attr(node, "nodes_treeids"))
    node_ids = list(_attr(node, "nodes_nodeids"))
    at = next(i for i in range(len(tree_ids)) if tree_ids[i] == 0 and node_ids[i] == 0)
    f = int(_attr(node, "nodes_featureids")[at])
    t = np.float32(_attr(node, "nodes_values")[at])

    def y(v):
        return (np.float32(v) - offset[f]) * scale[f]

    edge = _fold_edge(y, t, bool(scale[f] > 0))
    past = np.nextafter(edge, np.float32(np.inf if scale[f] > 0 else -np.inf), dtype=np.float32)
    _premise(bool(y(edge) <= t) and not bool(y(past) <= t), "the fold edge %r / %r does not straddle the root's test"
             % (edge, past))
    chosen = _boundary_pair(sess, pool, classes, f, edge, past)
    case = _case(sess, chosen, classes)
    case["fold_edge"] = {"tree": 0, "node": 0, "feature": f, "threshold_f32_hex": "%08x" % int(
        np.array([t]).view(np.uint32)[0]), "offset_f32_hex": "%08x" % int(offset[f:f + 1].view(np.uint32)[0]),
        "scale_f32_hex": "%08x" % int(scale[f:f + 1].view(np.uint32)[0])}
    cases["fold_edge"] = case
    doc = {"model": "rf_pipeline.onnx", "kind": "classifier", "classes": classes, "info": _model_info(model),
           "cases": cases}
    return [("rf_pipeline.onnx", raw), ("rf_pipeline.json", _json(doc))]


def _f32_key(v):
    b = int(np.array([v], dtype=np.float32).view(np.uint32)[0])
    return -(b - 0x80000000) if b >= 0x80000000 else b


def _f32_at(key):
    b = (0x80000000 + (-key)) if key < 0 else key
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def _fold_edge(y, t, rising):
    """The largest finite float32 x with y(x) <= t (`rising`: y non-decreasing), else the smallest (y non-increasing),
    by bisection of the ordered float32 line: the generator's own statement of the test Mojolearn's fold computes."""
    top = np.float32(np.finfo(np.float32).max)
    lo, hi = _f32_key(-top), _f32_key(top)
    _premise(bool(y(-top) <= t) != bool(y(top) <= t), "the root's test is the same for every finite x")
    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        if bool(y(_f32_at(mid)) <= t) == rising:
            lo = mid
        else:
            hi = mid
    return _f32_at(lo if rising else hi)


def _json(doc):
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")


UNITS = (unit_rf, unit_zero_threshold, unit_logreg, unit_label_encoder, unit_pipeline)


def _run(index):
    return UNITS[index]()


def _versions():
    return {name: importlib.metadata.version(name) for name in PINS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT), help="the fixture directory (default %(default)s)")
    ap.add_argument("--any-version", action="store_true", help="record the installed versions instead of refusing "
                    "versions other than the pins")
    args = ap.parse_args(argv)
    versions = _versions()
    off = {k: v for k, v in versions.items() if v != PINS[k]}
    if off and not args.any_version:
        print("generate.py: installed %s differ from the pins %s (pip install %s; or --any-version)" % (
            off, {k: PINS[k] for k in off}, " ".join("%s==%s" % kv for kv in PINS.items())), file=sys.stderr)
        return 2
    allocated = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = max(1, min(len(UNITS), allocated))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run, range(len(UNITS))))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for written in results:
        for name, data in written:
            (out / name).write_bytes(data)
            files[name] = hashlib.sha256(data).hexdigest()
    provenance = {
        "tool": "tools/fixtures/onnx_external/generate.py (lane onnx-ext, 2026-12-11)",
        "command": "python3 -I tools/fixtures/onnx_external/generate.py" + (" --any-version" if args.any_version else ""),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions, "pins": PINS, "pinned": not off,
        "opsets": {(k or "ai.onnx"): v for k, v in OPSETS.items()}, "seed": SEED,
        "onnxruntime": {"providers": ["CPUExecutionProvider"], "intra_op_num_threads": 1},
        "files": dict(sorted(files.items())),
    }
    (out / "PROVENANCE.json").write_bytes(_json(provenance))
    total = sum((out / n).stat().st_size for n in files)
    print("generate.py: %d files, %d bytes, into %s (workers %d of %d cores)" % (
        len(files) + 1, total, out, workers, allocated))
    return 0


if __name__ == "__main__":
    sys.exit(main())
