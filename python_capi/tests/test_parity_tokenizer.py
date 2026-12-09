# SPDX-License-Identifier: Apache-2.0
"""The tokenizers' public surface at the Python boundary: what the old package's bindings/mojolearn/tests/
test_tokenizer_manifest.py and test_tokenizer_public_admission.py (last at e8b04101e1^) checked there and no current
file did (audit parity-tests E, chunk 7): the exports and the deprecated GPT2Tokenizer alias, no vocabulary in the
installed distribution, a missing vocabulary refused by name, native buffers / iterators / batches and their results,
callback and protocol objects refused before they are invoked, training -> files -> identity, and UTF-8 decoding under
each canonical error policy without consulting the codec registry.

The checkpoint fingerprint (the identity stream and the pinned Unicode version) is the native check
src/checks/native_tests/parity_tokenizer.mojo. No expected value is computed here: the decoded texts are literals
(CPython's UTF-8 decoder's answers for these bytes, written out). PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import _codecs
import array
import os
import warnings

import pytest

import mojolearn_capi as ml  # noqa: E402

BpeTokenizer = ml.tokenizer.BpeTokenizer
BpeVocabularyTrainer = ml.tokenizer.BpeVocabularyTrainer
Tokenizer = ml.models.Tokenizer


@pytest.fixture
def bpe():
    return BpeTokenizer.from_token_bytes([bytes([i]) for i in range(256)])


# ---------------------------------------------------------------- the manifest

def test_package_exports_the_class():
    assert "BpeTokenizer" in ml.__all__
    assert "tokenizer" in ml.__all__
    assert ml.BpeTokenizer is ml.tokenizer.BpeTokenizer
    assert "BpeTokenizer" in ml.tokenizer.__all__


def test_gpt2_tokenizer_is_a_deprecated_alias():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        a = ml.GPT2Tokenizer
        b = ml.tokenizer.GPT2Tokenizer
    assert a is b is ml.tokenizer.BpeTokenizer
    msgs = [str(w.message) for w in seen if issubclass(w.category, DeprecationWarning)]
    assert len(msgs) >= 2 and all("renamed BpeTokenizer" in m for m in msgs), msgs


_VOCAB_NAMES = ("vocab.json", "merges.txt", "tokenizer.json", "ranks.tsv", "encoder.json", "vocab.bpe")


def test_installed_package_ships_no_vocabulary():
    from importlib.metadata import PackageNotFoundError, files
    try:
        listed = files("mojolearn")
    except PackageNotFoundError:
        listed = None
    if not listed:
        pytest.skip("mojolearn is not installed as a distribution here")
    shipped = [str(f) for f in listed if f.name in _VOCAB_NAMES or f.suffix in (".tiktoken", ".bpe")]
    assert shipped == [], shipped


def test_missing_vocabulary_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match="needs a vocabulary; mojolearn ships none"):
        ml.BpeTokenizer()
    with pytest.raises(FileNotFoundError, match="does not exist"):
        ml.BpeTokenizer.from_ranks_file(os.path.join(str(tmp_path), "ranks.tsv"))


# ---------------------------------------------------------------- admission

def test_native_buffers_iterators_batch_and_decoding_keep_results(bpe):
    data = memoryview(bytearray(b"axbxc"))[::2]
    assert list(bpe.encode(data)) == list(b"abc")
    assert [list(r) for r in bpe.encode_batch(iter(["abc", b"", data]))] == [list(b"abc"), [], list(b"abc")]
    assert bpe.decode_bytes(array.array("i", [97, 98, 99])) == b"abc"
    assert bpe.decode_bytes(memoryview(array.array("i", [97, 0, 98]))[::2]) == b"ab"
    assert list(bpe.decode_batch([[], [97]])) == ["", "a"]
    with pytest.raises(UnicodeDecodeError):
        bpe.decode([0xC3], errors="strict")


@pytest.mark.parametrize("operation", ["encode", "encode_batch", "decode_bytes"])
def test_input_protocols_are_refused_before_invocation(bpe, operation):
    seen = []

    class Hook:
        def __iter__(self):
            seen.append("iter")
            return iter([])

        def __len__(self):
            seen.append("len")
            return 0

        def __buffer__(self, flags):
            seen.append("buffer")
            return memoryview(b"a")

    with pytest.raises(TypeError):
        getattr(bpe, operation)(Hook())
    assert seen == []


def test_nested_scalar_and_list_subclass_hooks_are_not_read(bpe):
    seen = []

    class Integer(int):
        def __index__(self):
            seen.append("index")
            return 97

        def __int__(self):
            seen.append("int")
            return 97

    class Documents(list):
        def __iter__(self):
            seen.append("iter")
            return super().__iter__()

    with pytest.raises(TypeError):
        bpe.decode([Integer(97)])
    with pytest.raises(TypeError):
        bpe.encode_batch(Documents(["a"]))
    assert seen == []


def test_training_rendering_files_and_identity_round_trip(tmp_path):
    trained = BpeVocabularyTrainer(vocab_size=258, min_frequency=1).train([b"ab ab", "abc"])
    ranks = tmp_path / "ranks.tsv"
    tokenizer_json = tmp_path / "tokenizer.json"
    assert trained.write_ranks(ranks) is ranks
    assert trained.write_tokenizer_json(tokenizer_json) is tokenizer_json
    from_ranks = BpeTokenizer.from_ranks_file(ranks)
    assert from_ranks.identity == trained.identity == trained.tokenizer().identity
    loaded = Tokenizer.from_pretrained(tokenizer_json)
    assert loaded.decode(loaded.encode("abc")) == "abc"


# CPython's UTF-8 decoder on b"a\xc3(\xed\xa0\x80" under each canonical policy (None: it raises)
_DECODED = {
    "strict": None,
    "ignore": "a(",
    "replace": "a�(���",
    "backslashreplace": "a\\xc3(\\xed\\xa0\\x80",
    "surrogateescape": "a\udcc3(\udced\udca0\udc80",
    "surrogatepass": None,
}


@pytest.mark.parametrize("policy", sorted(_DECODED))
@pytest.mark.parametrize("surface", ["bpe", "model"])
def test_canonical_error_policies_give_the_utf8_decoder_result(bpe, policy, surface):
    tokenizer = Tokenizer([bytes([i]) for i in range(256)], [], pattern="gpt2") if surface == "model" else bpe
    raw = b"a\xc3(\xed\xa0\x80"
    want = _DECODED[policy]
    if want is None:
        with pytest.raises(UnicodeDecodeError):
            tokenizer.decode(list(raw), errors=policy)
    else:
        assert tokenizer.decode(list(raw), errors=policy) == want


def test_decode_never_consults_the_codec_registry(bpe, monkeypatch):
    seen = []

    def lookup(policy):
        seen.append(policy)
        raise AssertionError("the codec registry must not be consulted")

    monkeypatch.setattr(_codecs, "lookup_error", lookup)
    assert bpe.decode([0xC3], errors="replace") == "�"
    assert seen == []
