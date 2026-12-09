# SPDX-License-Identifier: Apache-2.0
"""`device` on the CNN layers and CNNClassifier at the Python boundary: what the old package's
bindings/mojolearn/tests/test_xcnn_device_boundary.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 8). The conformance replay (test_conformance.py) checks the device rule for the
estimators in its table (CNNClassifier among them); the layers below are not in it.

Today one library is one column (ml.column()): `device=None` runs on it, the column's own device word is admitted,
the other column's word is refused in words, and any other value is refused in words. The old package's two compiled
sets in one process (device='cpu' beside a GPU set, the classifier's check across both, the Python child-layer
objects) are gone with it (audit report chunk8-REPORT.tsv). PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
HERE = COLUMN["device"]
OTHER = "gpu" if HERE == "cpu" else "cpu"
OTHER_WORDS = ("device='gpu' needs a GPU build of mojolearn.*Use device='cpu'" if HERE == "cpu"
               else "device='cpu' runs on the CPU column")
UNKNOWN_WORDS = "device must be 'gpu', 'cpu' or None"


def images(rows=4, channels=3, side=8, seed=3):
    return np.random.default_rng(seed).random((rows, channels, side, side), dtype=np.float32)


def signals(rows=4, channels=3, length=12, seed=3):
    return np.random.default_rng(seed).random((rows, channels, length), dtype=np.float32)


def graph(nodes=10, features=3, seed=5):
    x = np.random.default_rng(seed).random((nodes, features), dtype=np.float32)
    source = np.arange(nodes, dtype=np.int64)
    edges = np.stack([np.concatenate([source, source]), np.concatenate([(source + 1) % nodes, (source + 3) % nodes])])
    return x, edges


def labeled(rows=48, channels=1, side=8, seed=7):
    x = np.random.default_rng(seed).random((rows, channels, side, side), dtype=np.float32)
    return x, (x.mean(axis=(1, 2, 3)) > np.float32(0.5)).astype(np.int64)


# (id, class name, positional arguments, keywords, the forward's arguments)
LAYERS = [
    ("conv2d", "Conv2d", (3, 4, 3), dict(padding=1, random_state=1), lambda: (images(),)),
    ("conv1d", "Conv1d", (3, 4, 3), dict(padding=1, random_state=1), lambda: (signals(),)),
    ("maxpool2d", "MaxPool2d", (2,), {}, lambda: (images(),)),
    ("avgpool2d", "AvgPool2d", (2,), {}, lambda: (images(),)),
    ("maxpool1d", "MaxPool1d", (2,), {}, lambda: (signals(),)),
    ("avgpool1d", "AvgPool1d", (2,), {}, lambda: (signals(),)),
    ("batchnorm2d", "BatchNorm2d", (3,), {}, lambda: (images(),)),
    ("batchnorm1d", "BatchNorm1d", (3,), {}, lambda: (signals(),)),
    ("dropout2d", "Dropout2d", (), dict(p=0.25, random_state=2), lambda: (images(),)),
    ("adaptive-avg", "AdaptiveAvgPool2d", (2,), {}, lambda: (images(),)),
    ("adaptive-max", "AdaptiveMaxPool2d", (2,), {}, lambda: (images(),)),
    ("basic-block", "BasicBlock", (3, 4), dict(stride=2, random_state=1), lambda: (images(),)),
    ("gcn", "GCNConv", (3, 4), dict(random_state=1), graph),
    ("sage", "SAGEConv", (3, 4), dict(random_state=1), graph),
    ("sage-project", "SAGEConv", (3, 4), dict(project=True, random_state=1), graph),
]
layer = pytest.mark.parametrize("spec", LAYERS, ids=[spec[0] for spec in LAYERS])
CLASSIFIER = dict(conv_channels=(4,), kernel_size=3, pool_size=2, batch_size=16, max_iter=2, random_state=3)


def build(spec, **extra):
    return getattr(ml, spec[1])(*spec[2], **dict(spec[3], **extra))


@layer
def test_device_is_a_constructor_parameter_with_default_none(spec):
    assert build(spec).device is None
    assert build(spec).get_params()["device"] is None
    assert build(spec, device=HERE).device == HERE


@layer
@pytest.mark.parametrize("value", ["GPU", "cuda", "", 0, True, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction(spec, value):
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        build(spec, device=value)


@layer
def test_the_other_columns_device_is_refused_in_words(spec):
    with pytest.raises(ValueError, match=OTHER_WORDS):
        build(spec, device=OTHER)


@layer
def test_this_columns_device_runs_and_answers(spec):
    out = np.asarray(build(spec, device=HERE).forward(*spec[4]()))
    assert out.dtype == np.float32 and out.size > 0
    default = np.asarray(build(spec).forward(*spec[4]()))
    assert out.tobytes() == default.tobytes()


def test_a_constructor_run_again_reads_the_device_again():
    model = ml.Conv2d(3, 4, 3, padding=1, random_state=1)
    first = np.asarray(model.forward(images()))
    model.__init__(3, 4, 3, padding=1, random_state=1, device=HERE)
    assert model.device == HERE
    assert np.asarray(model.forward(images())).shape == first.shape
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        model.__init__(3, 4, 3, device="tpu")


def test_classifier_takes_device():
    x, y = labeled()
    model = ml.CNNClassifier((1, 8, 8), device=HERE, **CLASSIFIER).fit(x, y)
    assert model.device == HERE
    assert np.asarray(model.predict(x)).shape == (len(x),)
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        ml.CNNClassifier((1, 8, 8), device="cuda", **CLASSIFIER)
