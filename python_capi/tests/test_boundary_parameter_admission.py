# SPDX-License-Identifier: Apache-2.0
"""Parameter and input admission of the Python objects that reach the core (lane mrun-py, 2026-12-09; AGENTS.md
part 5: buffer admission, dtype refusals and hooks never invoked are Python's): the four tests whose library half has
no case or Mojo check yet. Each one's reason, and where the file's other tests went:

  * a Python int seed beyond 64 bits is admitted, kept, and answers as its 64-bit reduction: the case format has no
    construct kind for an UNTYPED integer beyond int64 (tools/ops/conformance_cases.py CONSTRUCT_KINDS), so the core's
    reduction has no case; the adapter half is test_stub_forms.py test_a_python_int_beyond_64_bits_keeps_its_spelling;
  * get_support refuses a hooked `indices=` and its indices are the flagged positions: no get_support case states the
    selector's flags for a fixture (they need SelectKBest's scores of it);
  * the tokenizer refuses an input with iteration / length / buffer hooks, and an int or list subclass, before running
    them: no forms line drives a BpeTokenizer over the stand-in, and no case gives encode / decode such an input.

Moved out (2026-12-15): the hooked constructor and set_params values of OneClassSVM, TruncatedSVD, UMAP,
PLSRegression, PolynomialCountSketch and SpectralEmbedding, and the int-subclass seed (adapter: test_stub_forms.py
test_a_value_with_hooks_is_sent_as_an_object_and_never_read, test_hooked_values_at_construction_set_params_and_an_
attribute_are_sent_unread, test_a_refused_set_params_leaves_the_state_unchanged; library: member_cases_old_python.json
py_an_object_parameter_is_refused_at_fit_*); the invalid 0-d text, 0-d arrays and two-element object arrays
(test_numpy_text_scalars_and_zero_dimensional_arrays_are_their_plain_values,
test_an_object_array_of_texts_is_texts_and_one_of_numbers_is_refused_here; each class's enum refusals; two texts for
gamma: py_one_value_parameters_refuse_two_texts_and_a_scaler_answers_float64_as_float32); Array.from_list's one
rounding (test_array_from_list_rounds_each_double_once); the scalers on float64 and list rows (that case and
test_a_fits_x_in_every_layout_reaches_the_core_with_its_values); get_support unfitted (the E records' unfitted
refusals). PARALLEL PLAN: independent tests (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

from _boundary_models import as_bytes  # noqa: E402

_X = np.array([[((3 * i + j) % 11) / 10.0 + (2.0 if i >= 10 else 0.0) for j in range(3)] for i in range(20)],
              dtype=np.float32)


class _Hooked:
    """Every conversion / comparison hook recorded; the boundary must run none."""

    def __init__(self, calls):
        object.__setattr__(self, "_calls", calls)

    def _hit(self, name):
        self._calls.append(name)
        raise AssertionError("Python hook %s executed" % name)

    @property
    def __class__(self):
        self._calls.append("class")
        return float

    def __int__(self):
        self._hit("int")

    def __index__(self):
        self._hit("index")

    def __float__(self):
        self._hit("float")

    def __bool__(self):
        self._hit("bool")

    def __eq__(self, other):
        self._hit("eq")

    def __hash__(self):
        self._hit("hash")

    def __repr__(self):
        self._hit("repr")

    def __str__(self):
        self._hit("str")


@pytest.mark.parametrize("big", [2 ** 70 + 5, -(2 ** 70) + 5])
def test_a_python_int_seed_beyond_64_bits_is_admitted(big):
    model = ml.PolynomialCountSketch(n_components=8, random_state=big).fit(_X)
    assert model.get_params()["random_state"] == big
    a = model.transform(_X)
    b = ml.PolynomialCountSketch(n_components=8, random_state=5).fit(_X).transform(_X)
    assert as_bytes(a) == as_bytes(b)
    with pytest.raises(TypeError):
        ml.PolynomialCountSketch(n_components=8, random_state=str(big)).fit(_X)


# ---- selectors' get_support (checks-b 416-418)


def test_get_support_refuses_a_hooked_indices_flag():
    calls = []
    labels = np.array([i % 2 for i in range(20)], dtype=np.int64)
    model = ml.SelectKBest(k=2).fit(_X, labels)
    with pytest.raises(TypeError):
        model.get_support(indices=_Hooked(calls))
    assert calls == []
    support = model.get_support()
    assert np.asarray(support).dtype == np.bool_ and np.asarray(support).shape == (3,)
    assert sorted(np.asarray(model.get_support(indices=True)).tolist()) == [
        i for i, flag in enumerate(np.asarray(support).tolist()) if flag]


# ---- the tokenizer's inputs (checks-b 787, 789)


def _tokenizer(tmp_path):
    path = tmp_path / "ranks.tsv"
    path.write_text("".join("%d\t%02x\n" % (i, i) for i in range(256)) + "256\t7468\n", encoding="utf-8")
    return ml.BpeTokenizer.from_ranks_file(str(path))


def test_the_tokenizer_refuses_an_input_with_protocol_hooks_before_running_them(tmp_path):
    tok = _tokenizer(tmp_path)
    calls = []

    class Text:
        def __iter__(self):
            calls.append("iter")
            return iter(["the"])

        def __len__(self):
            calls.append("len")
            return 1

        def __buffer__(self, flags):
            calls.append("buffer")
            return memoryview(b"the")

        def __str__(self):
            calls.append("str")
            return "the"

    for call in (lambda: tok.encode(Text()), lambda: tok.encode_batch(Text()), lambda: tok.decode(Text())):
        with pytest.raises(TypeError):
            call()
    assert calls == []


def test_the_tokenizer_never_reads_a_subclass_hook(tmp_path):
    tok = _tokenizer(tmp_path)
    calls = []

    class Id(int):
        def __index__(self):
            calls.append("index")
            return 0

        def __int__(self):
            calls.append("int")
            return 0

    class Ids(list):
        def __iter__(self):
            calls.append("iter")
            return super().__iter__()

    with pytest.raises(TypeError):
        tok.decode([Id(116)])
    with pytest.raises(TypeError):
        tok.decode(Ids([116, 104]))
    assert calls == []
    assert tok.decode(tok.encode("the")) == "the"
