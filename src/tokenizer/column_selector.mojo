# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH COLUMNS OF A DATA FRAME A SELECTOR PICKS (lane w818, 2026-12-24): scikit-learn 1.9.1's
`sklearn.compose.make_column_selector` (sklearn/compose/_column_transformer.py) over the columns' names and dtypes, which
is all of a frame it reads: `frame.select_dtypes(include, exclude)`, then the names the pattern is found in
(`str.contains(pattern, regex=True)`). Operation 4 of the text functions' entry (tokenizer/text_features_fn_entry.mojo;
core/schema/functions/compose.json), beside the regular expressions it uses (tokenizer/impl/regex.mojo THE PYTHON
DIALECT, token_pattern's).

Host code: texts, once per call, a handful of columns. No state."""
from core.fn_entry_kit import FnIntPtr, fn_text
from core.fn_f5_shared import f5_text_field
from core.fn_words import fn_given
from core.result_store import ResultArray, result_mint
from tokenizer.impl.regex import RegexScratch, regex_compile_python, regex_find_all_python
from tokenizer.impl.unicode_steps import StepTables

#: the request: addresses 0 the names, 1 the dtypes, 2 the pattern, 3 dtype_include, 4 dtype_exclude (lists joined by
#: chr(31)); ints: each one's bytes (0 .. 4), the lists' counts 5 names, 6 dtypes, 7 include, 8 exclude, 9 pattern given
comptime COLUMN_SELECTOR_ADDRESSES = 5
comptime COLUMN_SELECTOR_INTS = 10


def _list(a: FnIntPtr, q: FnIntPtr, slot: Int, count: Int) raises -> List[String]:
    """A list the request lends, or the one text given in its place."""
    var held = List[String]()
    if a[unsafe_offset=slot] == 0 or (q[unsafe_offset=count] < 1 and q[unsafe_offset=slot] < 1):
        return held^
    var joined = fn_text(a[unsafe_offset=slot], q[unsafe_offset=slot])
    for part in joined.split("\x1f"):  # small-loop(the texts of one list)
        held.append(String(part))
    return held^


def column_dtype_is(dtype: String, word: String) -> Bool:
    """Whether a column of the dtype named `dtype` is one of `word`'s, as pandas' select_dtypes reads the word: a dtype's
    own name, or 'number', 'integer', 'floating', 'datetime', 'timedelta' for a family of them."""
    var d = dtype.lower()
    var w = word.lower()
    if d == w:
        return True
    var whole = d.startswith("int") or d.startswith("uint")
    var real = d.startswith("float")
    if w == "number":
        return whole or real or d.startswith("complex")
    if w == "integer":
        return whole
    if w == "floating":
        return real
    if w == "int":
        return d == "int64"
    if w == "float":
        return d == "float64"
    if w == "datetime" or w == "datetime64":
        return d.startswith("datetime64")
    if w == "timedelta" or w == "timedelta64":
        return d.startswith("timedelta64")
    return False


def _any_of(dtype: String, words: List[String]) -> Bool:
    for k in range(len(words)):  # small-loop(the dtypes named)
        if column_dtype_is(dtype, words[k]):
            return True
    return False


def column_selection(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The RESULT with the names picked, in the frame's order."""
    var names = _list(a, q, 0, 5)
    var dtypes = _list(a, q, 1, 6)
    var include = _list(a, q, 3, 7)
    var exclude = _list(a, q, 4, 8)
    if (len(include) > 0 or len(exclude) > 0) and len(dtypes) != len(names):
        raise Error("ValueError: make_column_selector: dtypes names the dtype of each column: got " + String(len(dtypes))
                    + " for " + String(len(names)) + " columns")
    for k in range(len(include)):  # small-loop(the dtypes named)
        for j in range(len(exclude)):  # small-loop(the dtypes named)
            if include[k] == exclude[j]:
                raise Error("ValueError: include and exclude overlap on '" + include[k] + "'")
    var picked = List[String]()
    var by_name = fn_given(q, 9)
    var tables = StepTables()
    var pattern = regex_compile_python(fn_text(a[unsafe_offset=2], q[unsafe_offset=2]) if by_name else String(""), tables)
    var scratch = RegexScratch()
    for i in range(len(names)):  # driver-loop: over the frame's columns
        if len(include) > 0 and not _any_of(dtypes[i], include):
            continue
        if _any_of(dtypes[i] if i < len(dtypes) else String(), exclude):
            continue
        if by_name:
            var found = List[Int]()
            regex_find_all_python(pattern, names[i].as_bytes(), scratch, found)
            if len(found) == 0:
                continue
        picked.append(names[i].copy())
    var fields = List[ResultArray]()
    fields.append(f5_text_field("columns", picked, 1))
    return result_mint(-1, fields^)
