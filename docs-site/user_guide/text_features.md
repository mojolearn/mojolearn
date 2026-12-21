# Text features

Text feature extraction turns documents into a sparse matrix a model can read: one row per document, one column per
word, character n-gram or hashed feature. The estimators are scikit-learn's, with its parameters and defaults; the
matrices come back in CSR form.

| Use | Estimators and functions |
|---|---|
| Counting words or n-grams | `feature_extraction.text.CountVectorizer` |
| TF-IDF weights | `feature_extraction.text.TfidfVectorizer`, `feature_extraction.text.TfidfTransformer` |
| Hashing, no vocabulary to keep | `feature_extraction.text.HashingVectorizer`, `feature_extraction.FeatureHasher` |
| Feature mappings to columns | `feature_extraction.DictVectorizer` |
| String helpers | `strip_accents_unicode()`, `strip_accents_ascii()`, `strip_tags()`, `utils.murmurhash3_32()` |

## Counting and TF-IDF

```python
from mojolearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

corpus = [
    "This is the first document.",
    "This document is the second document.",
    "And this is the third one.",
    "Is this the first document?",
]
counts = CountVectorizer().fit(corpus)
counts.get_feature_names_out()
# ['and', 'document', 'first', 'is', 'one', 'second', 'the', 'third', 'this']

tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X = tfidf.fit_transform(corpus)
```

Documents are analyzed on every core. The vocabulary is sorted the way scikit-learn sorts it, so the columns are
the same on every machine and in every run. TF-IDF weights and the row norms are computed in float32 in one fixed
order, on the GPU of a GPU installation, and give the same bits on every device; scikit-learn computes them in the
input's float type (float64 for counts), so the last digits can differ from its answer.

## The analyzer

- `lowercase=True` applies Python's `str.lower()`, including the final sigma of Greek.
- `strip_accents="unicode"` or `"ascii"` uses NFKD, as scikit-learn does.
- `analyzer="word"` splits with `token_pattern`, a regular expression read as Python's `re` reads it. Character
  classes, `\w`, `\d`, `\s`, `\b`, groups, alternation and the quantifiers `? * + {m,n}` (greedy or lazy) are
  supported; with one capturing group, the group's text is the token. Any other construct (flags other than `(?u)`,
  lookaround, back references) raises an error that names it.
- `analyzer="char"` and `"char_wb"` give character n-grams; `ngram_range=(min_n, max_n)` chooses their lengths.
- `stop_words="english"` uses scikit-learn's list; a list of your own words works too.
- `preprocessor`, `tokenizer` and a callable `analyzer` are refused: a Python function is never called. Use the
  parameters above instead.

## Hashing

```python
from mojolearn.feature_extraction import FeatureHasher
from mojolearn.utils import murmurhash3_32

h = FeatureHasher(n_features=10)
X = h.transform([{"dog": 1, "cat": 2, "elephant": 4}, {"dog": 2, "run": 5}])

murmurhash3_32(b"Hello World!", seed=42)   # 3565178
```

`HashingVectorizer` and `FeatureHasher` hash each feature's UTF-8 bytes with MurmurHash3 (32-bit, seed 0), as
scikit-learn does, so the columns match scikit-learn's.

## Feature mappings

```python
from mojolearn.feature_extraction import DictVectorizer

v = DictVectorizer(sparse=False)
v.fit_transform([{"foo": 1, "bar": 2}, {"foo": 3, "baz": 1}])
# [[2, 0, 1], [0, 1, 3]]
v.get_feature_names_out()   # ['bar', 'baz', 'foo']
```
