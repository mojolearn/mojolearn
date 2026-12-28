# SPDX-License-Identifier: Apache-2.0
"""THE RELATIONS a verify test may state of an answer that has no single hand value (lane w1035): a random split's rows, a
random generator's draws, a projection known up to its draws, a clustering known up to its clusters' numbers, a vector known
up to its sign. One table and one reading of an expectation of this form, for tools/ops/gen_member_schema.py (an estimator
test's "expect"), gen_verify_table.py (both kinds' statements), check_verify_test_words.py (the other outputs it names) and
verify_method_coverage.py (which of them judge). core/verify_run.mojo `_relation_check` holds each of them exactly.

An expectation of this form is {"name": an output, "relation": a word of RELATIONS, and the word's own keys}; an estimator
test may leave the name out of a word without "with", for a call that answers one output:

  disjoint         "with": [outputs]                 no value of the output is one of theirs (none of them empty)
  size-is          "values": [n]                     the output holds n values
  count-in         "values": [k, v, ..]              exactly k of the output's values are among v, ..
  sorted                                             the output's two or more values never descend
  union-is         "with": [outputs], "values"       the output's values and theirs, together, are the stated ones, each as
                                                     often as it is stated, in any order: every row once, on one side
  permutation-of   "values"                          the output's values are the stated ones, in any order
  whole-groups     "values": a label a row           the output holds rows' places, none twice: every group's rows or none of
                                                     them, some group and not all of them
  within           "of": STATISTICS, "values": [lo, hi], "excludes": [v, ..]
                                                     a statistic of the output's values, no NaN among them, is in the stated
                                                     bounds. "excludes": what a wrong answer's statistic is (0 for columns
                                                     drawn apart); one inside the bounds refuses the test
  gram             "values": n x n, "cols", "atol"   the output's rows' products with one another, whatever turned them, and its
                                                     width, which the products do not show (a column of zeros more)
  partition        "values": a label a value         two values of the output are equal exactly where the labels are
  column-signs     "values", "cols", "atol"          the output's columns, that many, each up to its own sign: for vectors
                                                     whose sign the reference itself leaves to its solver

JUDGES names the words that state an answer: a wrong implementation of the method breaks them. The others only stand beside
one of those: an empty side is disjoint from anything, and any answer has a size. `judges` asks it of one relation: a
"within" is one only of a rank correlation whose bounds leave 0 out."""

#: {word: its keys besides "name", "relation" and "note"}; "with" is a list of outputs, "values" and "excludes" of numbers
RELATIONS = {"disjoint": ("with",), "size-is": ("values",), "count-in": ("values",), "sorted": (),
             "union-is": ("with", "values"), "permutation-of": ("values",), "whole-groups": ("values",),
             "within": ("of", "values", "excludes"), "gram": ("values", "cols", "atol"), "partition": ("values",),
             "column-signs": ("values", "cols", "atol")}
#: the words that state an answer (module note)
JUDGES = ("union-is", "permutation-of", "whole-groups", "within", "gram", "partition", "column-signs")
#: what "within" reads: the values' sum or mean, the least or the greatest of them, or Kendall's tau-a of the first two
#: columns, the concordant pairs of rows less the discordant ones over all of them
STATISTICS = ("sum", "mean", "min", "max", "kendall")


def _numbers(values):
    return isinstance(values, list) and bool(values) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf") for v in values)


def _whole(v):
    return v == int(v) and v >= 0


def read_relation(x):
    """Expectation `x` of the relation form as {"name" (when given), "relation", "with": [..], "of", "values": [floats],
    "atol"}, or None when it is malformed or could hold for any answer."""
    if not isinstance(x, dict) or not isinstance(x.get("relation"), str) or x["relation"] not in RELATIONS:
        return None
    word, keys = x["relation"], RELATIONS[x["relation"]]
    if set(x) - {"note", "name"} != {"relation"} | set(keys) or not isinstance(x.get("name", "-"), str) or x.get("name") == "":
        return None
    if "with" in keys and "name" not in x:
        return None
    values, other = x.get("values", []), x.get("with", [])
    if "values" in keys and not _numbers(values):
        return None
    if "with" in keys and (not isinstance(other, list) or not other
                           or not all(isinstance(o, str) and o and "|" not in o for o in other)
                           or len(set(other + [x["name"]])) != len(other) + 1):
        return None
    atol = x.get("atol", 0.0)
    if not isinstance(atol, (int, float)) or isinstance(atol, bool) or atol < 0:
        return None
    if word == "size-is" and not (len(values) == 1 and _whole(values[0]) and values[0] > 0):
        return None
    if word == "count-in" and not (len(values) > 1 and _whole(values[0])):
        return None
    if word in ("partition", "whole-groups") and len(set(values)) < 2:
        return None  # (one group: every answer that holds all the rows, or a constant one, keeps it whole)
    if word in ("partition", "whole-groups") and len(set(values)) == len(values):
        return None  # (a group a row: no answer parts one, and the rows' own numbers are such a clustering)
    if word == "gram" and int(round(len(values) ** 0.5)) ** 2 != len(values):
        return None
    cols = x.get("cols", 1)
    if not isinstance(cols, int) or isinstance(cols, bool) or cols < 1:
        return None
    if word == "column-signs" and (len(values) % cols or any(
            all(abs(v) <= atol for v in values[c::cols]) for c in range(cols))):
        return None  # (a column of zeros would pass)
    if word == "gram" and all(abs(v) <= atol for v in values):
        return None  # (an answer of zeros)
    if word == "within" and not (x["of"] in STATISTICS and len(values) == 2 and values[0] <= values[1]
                                 and _numbers(x["excludes"])
                                 and not any(values[0] <= v <= values[1] for v in x["excludes"])):
        return None
    out = {"relation": word, "with": list(other), "of": x.get("of", ""), "values": [float(v) for v in values],
           "cols": cols if "cols" in keys else 0, "atol": float(atol)}
    return dict(out, name=x["name"]) if "name" in x else out


def judges(x):
    """Whether relation `x` states an answer (module note). A constant one has a sum, a mean and a least value inside any
    bounds a right one's are in, and the rank correlation 0: a "within" states an answer by a correlation that is not 0."""
    if x.get("relation") != "within":
        return x.get("relation") in JUDGES
    return x["of"] == "kendall" and not x["values"][0] <= 0 <= x["values"][1]


def relation_text(x):
    """A read relation's word and the outputs, the statistic or the width it names, as the runner takes them apart ('|'
    between)."""
    return "|".join([x["relation"]] + ([x["of"]] if x["of"] else []) + ([str(x["cols"])] if x["cols"] else []) + x["with"])
