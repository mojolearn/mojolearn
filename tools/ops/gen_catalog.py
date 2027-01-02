#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CATALOG: what every public operation of this library is, as data a program reads (docs/ARCHITECTURE.md "Reachable by a
program, not only by a person"; docs/plans/OPEN_WORK_0.9.2.md "Helping AI agents use Mojolearn").

    python3 tools/ops/gen_catalog.py --out DIR      write the catalog into DIR (the package step: tools/ops/package_parts.py)
    python3 tools/ops/gen_catalog.py --check DIR    rc 1 when DIR's catalog is not what this would write
    python3 tools/ops/gen_catalog.py --facts FILE   how many operations state every shape, some, or none, by domain; into FILE, a table, each
                                                    array whose shape nothing states (`facts_state`)

NOTHING HERE IS TYPED BY HAND AND NOTHING IS PARSED A SECOND TIME. Each fact is read from the place the library reads it:

  what there is, its values, arrays, outputs, docs   src/capi/mojolearn_api.json through adapter_templates/plan.py (the call plans)
  its Python signature                               adapter_templates/python_template.py: the very `def` lines the package has
  its derivative rule and the arguments it serves    the rules' registrations (rule_readers.py), and the verify tests that read a
                                                     gradient back (`lane_gradients`)
  the range a number must lie in                     the schema's own "min" and "max" (src/core/schema/), which the core refuses by
  a shape or a range that an entry decides itself    src/core/schema/call_facts.tsv, each line with the words of the code that decides it
  the shapes of a session's own operations           src/core/schema/session_operations.tsv; their gradients: src/autograd/op_facts.mojo
  why it has no gradient; what a Program holds       src/core/schema/gradient_reasons.tsv and the schema; src/autograd/op_declared.mojo
                                                     (capability_facts.py; capability_coverage.py counts them)
  what a call copies between host and device         the verify tests that count it (`lane_transfers`)
  the verify tests that run it                       src/core/verify_coverage.tsv (gen_verify_table.py writes it)
  other words for it, the version that first had it  the schema's own "keywords" and "since" (src/core/schema/)
  a program that uses it                             recipes/<name>/ and the doc's own example
  what a solver's program may hold                   the evaluator's own words and codes, src/usermodel/lower.mojo (`evaluated_operations`)
  the other operations for its problem               src/core/schema/see_also.tsv, a line a problem

WHAT IS WRITTEN (UTF-8; a tab between columns; no header line but where it is said; a line ends with "\\n"):

  index.tsv             a line per operation, sorted by path in byte order: path, kind (function | estimator), domain, facets (a
                        decimal integer: bit b of facets.tsv is 1 << b), shard, offset and length in bytes of its entry in the shard
                        (the line's end is not counted), summary, keywords
  shards/<domain>.jsonl an operation a line, in the index's order: the whole answer of `describe` (`entry_of`). In a row of its lists
                        (a parameter, a return, an attribute) a member that nothing states is left out. WHAT A CALL MUST SATISFY is
                        data too: a value's range (`number_range`), an array's rank and types, the axes that must have one length
                        (`dimensions_of`), an answer's extents, and by argument what its derivative is (`gradient_rows`). "transfers": what
                        crosses between host and device in one call, a word (zero_copy, counted, host, no_array, uncounted:
                        capability_facts.py TRANSFERS), of a counted one also to_device, from_device, test and some_calls_make_none;
                        arguments: the copies that giving an optional argument as a tensor makes
  facets.tsv            bit, name, meaning (FACETS): a reader finds a facet by its name here, so a new one needs no change of it
  recipes.tsv           with a header line; a line per recipe and language: name, title, keywords, path (of the file, under the
                        catalog), language, operations (the paths it uses, a space between)
  recipes/<name>/       the recipes' files
  solver_methods.tsv    which optimizer needs, takes and is best for what, and solver_properties.tsv, what those words mean: the two tables
                        of src/core/schema/, as they are, once every path, method and property in them is one there is (`solver_files`)
  shape_words.tsv       word, kind, meaning (SHAPE_WORDS): what a rule or an operator in an entry's shape means, said once and for all
  installed.json        the package version, the schema hash, the counts, the commit

A path is what a user writes after `mojolearn.`; its domain is its first part, and `mojolearn` for the names of the package itself.
catalog/languages/ and catalog/portability.tsv are gen_catalog_languages.py's: neither written nor judged here.

TO ADD A FACET: one row of FACETS, with the function that answers it from the facts of an operation (`Facts`) and, in a comment, where
the fact comes from. A fact that has no source is not guessed: it is added to its source first.

UNTANGLED: this file is in no key (tools/ops/capi_split.py KEY_BUILD): an edit of it, or of what it alone reads, rebuilds and
reverifies nothing. PARALLEL: the verify tests' files, then the operations, each over the cores (fork_map.py).
"""
import argparse
import ast
import fnmatch
import json
import re
import subprocess
import sys
import types
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402  (why there is no gradient, what a Program holds and is told)
import fork_map  # noqa: E402
import function_schema_file  # noqa: E402  (what a function schema file states once, written out)
import gen_import_formats  # noqa: E402  (the reader of the names kept out of the public docs)
import gen_member_schema  # noqa: E402  (SEED_PARAMS: the names a seed is given by)
import gen_verify_table  # noqa: E402  (which verify tests run on the CPU by their own setting)
import rule_readers  # noqa: E402
from adapter_templates import plan, python_template as PT, views  # noqa: E402
from adapter_templates.summary import summary as sentence  # noqa: E402  (the one rule of a doc's first sentence)

#: the catalog's own format number, raised when a reader of the one before would misread it (a new column, member, facet or file is
#: none): the core refuses another than its own (src/catalog/kept.mojo CATALOG_FORMAT)
FORMAT = 1
#: what this file owns in the catalog's directory; everything else there is another generator's
OWN = ("index.tsv", "facets.tsv", "recipes.tsv", "installed.json", "solver_methods.tsv", "solver_properties.tsv", "shape_words.tsv")
OWN_DIRS = ("shards", "recipes")
#: the longest summary of an index line; the whole one is in the entry
SUMMARY_MAX = 160
#: the language of a recipe's file by its suffix, in the order the files of one recipe are listed: the first is its default
LANGUAGE_OF = {".py": "python", ".c": "c", ".cpp": "cpp", ".rs": "rust", ".go": "go", ".jl": "julia", ".R": "r", ".m": "matlab",
               ".lean": "lean", ".mojo": "mojo"}
#: how many of the verify tests of an operation its entry names (KMeans has 38, Ridge 122): its own first
TESTS_NAMED = 5
#: what `restrictions` says of a rule that nothing says the arguments of
UNNAMED = "Gradient: It has a derivative rule; the arguments the rule serves are not listed"
#: how a note begins that names a family whose words the rules' reader could not run: what its rules serve is then missing from every
#: entry, so nothing is written (`main`) and the merge check fails (capability_coverage.py)
UNREAD = "UNREAD"
#: in `differentiable_in` of a class: the arrays its object was fitted on (a rule through the fit names its answer, not them)
THE_FIT = "fit"
#: the forms of a rule's line that go through the fit alone (autograd/member_family.mojo, its note; `prophet`, the family's own: the
#: times a forecast is asked at take no gradient; `fitted`: a tree's answer is constant in its X between the thresholds)
THROUGH_FIT = ("fit", "prophet", "fitted")
#: the family whose classes without a method are DECLARATIONS: a layer, or a loss (its kind from gen_member_schema.LOSS_KIND_FIRST on),
#: that the model below runs; and the model's methods that have the rule, for a layer and for a loss
LAYERS, MODEL_OF_LAYERS = "NN_LAYER", ("Sequential.forward", "Sequential.loss_and_grads")
#: the class whose methods are the session's own operations, and the table of their shapes (`read_session_operations`)
SESSION, SESSION_TABLE = "Session", "src/core/schema/session_operations.tsv"
#: WHAT THE WORDS OF A SHAPE MEAN, each said once (shape_words.tsv of the catalog, which `describe` reads beside an entry that has one):
#: a "rule", by which an answer has its shape where symbols can not say it, a word of src/catalog/answer_shapes.mojo `answer_shape`; an
#: "operator", the length of an axis as "word:operand:..", of src/catalog/call_numbers.mojo `operated`
SHAPE_WORDS = (
    ("same", "rule", "The first array's shape."),
    ("broadcast", "rule", "The arrays' shapes aligned at their last axes; a length of 1 stretches."),
    ("matmul", "rule", "A product of matrices, as numpy.matmul: the last axis of the first has the length of the last but one of the second."),
    ("weighted", "rule", "The first array's shape, its last axis as long as the weight has rows; an input of one axis is one row: (1, o)."),
    ("outer", "rule", "Two axes: the count of each array."),
    ("transpose", "rule", "The axes a and b exchanged."),
    ("permute", "rule", "The axes in the order of dims."),
    ("reshape", "rule", "The argument shape; one -1 is worked out, and the counts must agree."),
    ("unsqueeze", "rule", "An axis of 1 put in at dim."),
    ("squeeze", "rule", "Without the axes of dim that are 1 long; without dim, without every axis of 1."),
    ("expand", "rule", "The argument shape, which the array's axes stretch to; -1 keeps one."),
    ("cat", "rule", "The arrays joined along dim; they agree on every other axis."),
    ("stack", "rule", "The arrays, of one shape, joined along a new axis dim."),
    ("reduce", "rule", "Without the axes dim, every one where dim is None; an axis of 1 in their place under keepdim."),
    ("reduce_all", "rule", "The arrays, with axes of 1 in front until they have one count, without the axes dim (axis), every one where that is None; "
     "what is left broadcasts, and an axis of 1 stands in their place under keepdims."),
    ("paired", "rule", "As reduce_all, of samples paired value by value: they broadcast on the axes that go too, and where axis is None they hold "
     "one count of numbers."),
    ("paired_or_one", "rule", "As paired, and where axis is None one of them may also hold a single number."),
    ("matched", "rule", "As reduce_all, of samples paired value by value: along the axes that go they have one length, and a length of 1 does not "
     "stretch there; with every axis gone they hold one count of numbers."),
    ("one_shape", "rule", "As reduce_all, of samples that have one shape (with every axis gone, one count of numbers)."),
    ("but_along", "rule", "As reduce_all, of samples that have one shape but for their lengths along the axes that go."),
    ("lead", "rule", "The axes that '...' stands for in the arrays' shapes, broadcast: of [...,k] those before the last, of [...] every one."),
    ("derivatives", "rule", "An axis of diff_n + 1, the value and its derivatives, and behind it the arrays' shapes broadcast."),
    ("drawn", "rule", "size, which the arrays' shapes broadcast to; without size their broadcast, its leading axes of 1 dropped."),
    ("reduce_one", "rule", "Without the axis dim, an axis of 1 in its place under keepdim; of an array of one axis, one axis of 1."),
    ("alike", "rule", "The first array's shape, which every other must have."),
    ("items", "rule", "Each array holds one number or as many as the largest: the shape of the first that holds as many, (1,) where all are numbers."),
    ("each_matrix", "rule", "The first array's axes before its last two: one number for one matrix."),
    ("pairs", "rule", "Two axes: the rows of the first array and the rows of the second, or the first's rows twice where it stands alone."),
    ("convolved", "rule", "Two arrays of one count of axes, each axis by mode: 'full' n1 + n2 - 1, 'same' n1, 'valid' the longer less the shorter "
     "and one, where one of the two must be as long as the other on every axis."),
    ("convolved_axes", "rule", "The same along axes, every one where that is None; on another axis the two have one length, or one of them 1."),
    ("one_or_alike", "rule", "Each array holds one number, or has the one shape of every other that holds more: that shape. They do not broadcast."),
    ("along", "rule", "The first array's shape, its axis dim (axis) as long as the call's m, num, N or n, or as it is where that is None."),
    ("along_each", "rule", "The first array's shape, each axis of axes (axis) as long as s (shape, n) says, or as it is; every axis where axes is None."),
    ("halved", "rule", "As along_each, and the last of those axes is n // 2 + 1 long."),
    ("doubled", "rule", "As along_each, and the last of those axes, without a length given, is 2 * (m - 1) long."),
    ("loss", "rule", "1 by 1; under reduction='none' the input's shape. The target has the input's shape."),
    ("class_loss", "rule", "1 by 1; under reduction='none' the input's shape without its last axis, the classes."),
    ("sequence_loss", "rule", "1 by 1; under reduction='none' one number for each of the input's axis 1."),
    ("flatten", "rule", "The axes start_dim to end_dim made one."),
    ("pad", "rule", "Each axis longer by its two counts in pad, which lists pairs (before, after) from the last axis backwards."),
    ("tile", "rule", "Each axis as many times as its number in reps or sizes; axes are added in front where there are more numbers."),
    ("topk", "rule", "The axis dim is k long."),
    ("index_select", "rule", "The axis dim is as long as index has numbers."),
    ("slice", "rule", "The axis dim is as long as start:stop:step picks of it."),
    ("repeat_interleave", "rule", "The axis dim is repeats times as long."),
    ("gather", "rule", "The index's shape, which is the input's on every axis but dim."),
    ("scatter_add", "rule", "The input's shape; index has the shape of src, and that is the input's on every axis but dim."),
    ("scatter", "rule", "The input's shape; index is no longer than src on any axis, nor than the input on any but dim."),
    ("scatter_nd", "rule", "The data's shape; updates has that of indices without its last axis, then the data's axes behind the indexed ones."),
    ("segments", "rule", "The data's shape with num_segments rows; one id for each row of the data."),
    ("embedding", "rule", "The input's shape and behind it the width of the table."),
    ("embedding_bag", "rule", "A row for each bag, as wide as the table: a bag is a row of an input of two axes, else what offsets starts."),
    ("one_hot", "rule", "The codes' shape and behind it num_classes."),
    ("index", "rule", "The index arrays' broadcast in the place of the axes they index, or in front where those are no neighbours."),
    ("einsum", "rule", "The axes that equation names behind its arrow."),
    ("fft", "rule", "The input's shape, its transformed axes n or s long; the last axis, of 2, is the real and the imaginary part."),
    ("rfft", "rule", "The same of a real input, n // 2 + 1 long on the last transformed axis, and an axis of 2 behind."),
    ("irfft", "rule", "The same without the axis of 2: 2 * (m - 1) long on the last transformed axis of m where n or s is None."),
    ("full", "rule", "The argument shape."),
    ("arange", "rule", "One axis, as long as there are steps from start to stop."),
    ("attention", "rule", "The query's shape, as wide as value (under num_heads as the query); query, key and value have one count of axes, the "
     "query as many heads as the keys, or under enable_gqa a multiple, and attn_mask stretches to batch, heads, queries, keys; under num_heads it is queries by keys, or batch * num_heads of those."),
    ("projected", "rule", "Steps, sequences and the columns of weight_hh: the hidden size, or under weight_hr a smaller one, the projection's."),
    ("conv", "operator", "conv:l:k:a:n is what a window of k leaves of l on spatial axis a of n: "
     "(l + 2 * padding - dilation * (k - 1) - 1) // stride + 1; 'same' keeps l."),
    ("deconv", "operator", "deconv:l:k:a:n is (l - 1) * stride - 2 * padding + dilation * (k - 1) + output_padding + 1."),
    ("pool", "operator", "pool:l:a:n is conv's with kernel_size for k and, where stride is None, for stride; rounded up under ceil_mode, without "
     "a window that would begin behind the input and its left padding."),
    ("adaptive", "operator", "adaptive:l:a:n is output_size, or l where that is None or -1."),
    ("resize", "operator", "resize:l:a:n is size, or l * scale_factor rounded down."),
    ("multiple", "operator", "multiple:x:g is x, which g must divide."),
    ("*", "form", "[*c] is an array of c numbers in any shape; [*m,d] has d on its last axis and m in all on those before it."),
    # an EXPRESSION, a rule that is no word, or an argument's `must`: src/catalog/shape_expression.mojo reads it, `read_expression` holds it
    ("x[1:]", "expression", "A shape worked out as Python works it out, from the arguments' names: an array's stands for its shape, a tuple (None where "
     "it is left out), cut and joined as tuples are; call.axis is what the call gives axis, or its default; any other name is that axis's length "
     "in the shapes, and unknown what the values or a program decide. An argument's must is a truth: where it does not hold, the operation refuses the argument."),
    ("len()", "function", "How many axes, arrays of a list, items or letters; 1 of one number."),
    ("count()", "function", "How many numbers an array of that shape holds."),
    ("min()", "function", "The least of the numbers, or of a tuple's."),
    ("max()", "function", "The largest of the numbers, or of a tuple's."),
    ("broadcast()", "function", "The shape that the shapes broadcast to, as NumPy; one that is None is left out, and a list of arrays is every one of them."),
    ("broadcasts()", "function", "Whether the shapes broadcast."),
    ("stretches()", "function", "Whether the first shape broadcasts to the second as it is."),
    ("without()", "function", "without(x, axis, keep): x without that axis, or the axes of a list, every one where axis is None; where keep is true an "
     "axis of 1 in their place; of a list of arrays each one's, padded in front with axes of 1 to the most axes."),
    ("along()", "function", "along(x, axis, n): x with that axis n long, or the axes of a list, each as long as n or as its own number of n; "
     "(n,) where axis is None."),
    ("placed()", "function", "placed(x, axis, y): x with the axes y in the place of that axis."),
    ("root()", "function", "The whole part of a whole number's square root."),
    ("single()", "function", "Whether an argument is one number, and no list of them."),
    ("listed()", "function", "A number or a list of them as a tuple, as a size is given; empty of None."),
    ("squeezed()", "function", "x without its axes of 1."),
    ("joined()", "function", "joined(x, axis): the arrays of a list one behind another along axis; they agree on every other."),
    ("sum()", "function", "The sum of a tuple's numbers."),
    ("items()", "function", "Each shape holds one number or as many as the largest: the shape of the first that holds as many; one that is None is left out."),
    ("each()", "function", "each(x, a, b): every axis of x times a, and b added; a and b are numbers, or tuples with one for each axis."),
    ("axes()", "function", "axes(x, k): axis k of each array of a list, as a tuple."),
    ("chained()", "function", "The shapes of a list's arrays, one behind the other."),
    ("inserted()", "function", "inserted(x, k, y): x with the axes y put in before its axis k, -1 behind the last."),
    ("entries()", "function", "How many arrays a list has; of one array its rows, and 1 of one without rows."),
    ("points()", "function", "points(x, d): the shape of the points of d coordinates in x: what the d arrays of a list broadcast to, an array without its "
     "last axis of d, or, with d 1, an array as it is unless that axis is 1 long."),
)
RULES = tuple(word for word, kind, _ in SHAPE_WORDS if kind == "rule")
#: the functions of an expression, each with the counts of values it takes
FUNCTIONS = {"len": (1,), "count": (1,), "min": range(1, 9), "max": range(1, 9), "broadcast": range(1, 17), "broadcasts": range(1, 17),
             "stretches": (2,), "without": (2, 3), "along": (3,), "placed": (3,), "squeezed": (1,), "joined": (2,), "sum": (1,),
             "items": range(1, 17), "each": (3,), "axes": (2,), "chained": (1,), "inserted": (3,), "entries": (1,), "single": (1,), "listed": (1,), "root": (1,),
             "points": (2,)}
#: the table of what an entry's own code decides (`read_call_facts`), and what a line of it may state: of an array's form one of the first;
#: "undecided": why no form can be stated, in words (an answer as long as the data makes it)
CALL_TABLE = "src/core/schema/call_facts.tsv"
FORM_FACTS = ("shape", "shape_of", "rule", "undecided")
#: of an argument alone, beside its form: a truth of the call that the operation refuses it without, an expression
TRUTH = "must"
RANGE_FACTS = ("minimum", "exclusive_minimum", "maximum", "exclusive_maximum")
#: the name of a line that speaks of every answer of the function that no line names
EVERY_ANSWER = "->*"
#: THE BUDGET, in bytes: the index is read whole at the first question of a process; the whole catalog, compressed, is what a package
#: gains. Past either, nothing is written: what an entry holds is cut, or the budget is raised here with its reason. Measured 2026-12-31 over
#: 4,949 operations: the index 1,249,106 and the catalog 1,958,589 compressed (14,914,276 as it lies), 396 an operation
INDEX_BUDGET = 2_000_000
PACKED_BUDGET = 4_000_000


class CatalogError(Exception):
    """A source is missing or says something this file cannot read."""


# ---- the texts

def documented_example(doc):
    """The example a doc gives ("Example: median([[10, 7, 4], [3, 2, 1]]) is 3.5"), or None."""
    _, mark, rest = (doc or "").partition("Example: ")
    return sentence(rest) if mark else None


def cut(text, most=SUMMARY_MAX):
    return text if len(text) <= most else text[:most - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."


#: the libraries a doc names an operation after, and the words a user looks for them by
LIBRARIES = {"SciPy": "scipy", "scikit-learn": "scikit-learn sklearn", "PyTorch": "pytorch torch", "NumPy": "numpy",
             "statsmodels": "statsmodels", "lifelines": "lifelines", "Scanpy": "scanpy", "XGBoost": "xgboost",
             "LightGBM": "lightgbm", "CatBoost": "catboost", "scikit-image": "scikit-image skimage", "HDBSCAN": "hdbscan",
             "ONNX": "onnx", "NONMEM": "nonmem", "MONAI": "monai", "PyMC": "pymc", "QuantLib": "quantlib"}
NAMED = re.compile(r"\b(?:scipy|sklearn|torch|numpy|statsmodels|skimage|lifelines)(?:\.[A-Za-z_]\w*)+")


def path_words(path):
    """A path's words: each part whole, and cut at "_" and where its case changes (RandomForestClassifier: random, forest)."""
    out = []
    for part in path.split("."):
        out.append(part.lower())
        for piece in part.split("_"):
            out += [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", piece)]
    return [w for w in dict.fromkeys(out) if w]


def keywords_of(path, doc, stated):
    words = path_words(path) + list(stated)
    for name, given in LIBRARIES.items():
        if re.search(r"(?<![\w.])%s(?!\w)" % re.escape(name), doc):
            words += given.split()
    words += [w.lower() for w in NAMED.findall(doc)]
    return " ".join(dict.fromkeys(words))


# ---- the signature: the package's own `def` line, each default in the place of the slot the generated module reads it from

SLOTS = re.compile(r"^(_(?:FD|D|C)_\w+) = (\(.*\))$")
SLOT = re.compile(r"\b(_(?:FD|D|C)_\w+)\[(\d+)\]")
#: names the generated modules bind for what Python has no literal of, and a constructor's None that was not given
BOUND = {"_INF": "inf", "_NAN": "nan", "_UNSET": "None"}


def flat(lines):
    return "\n".join(lines).split("\n")


def slots_of(lines):
    """{a slot of defaults: [each default's text]} of the rendered lines."""
    found = {}
    for line in lines:
        m = SLOTS.match(line)
        if m:
            held = ast.parse(m.group(2), mode="eval").body
            items = held.elts if isinstance(held, ast.Tuple) else [held]
            found[m.group(1)] = [ast.get_source_segment(m.group(2), x) for x in items]
    return found


def written(arguments, slots):
    """The arguments of a `def` line as a reader sees them."""
    text = SLOT.sub(lambda m: slots[m.group(1)][int(m.group(2))], re.sub(r"^(?:self|cls)(?:, |$)", "", arguments))
    return re.sub(r"\b(_INF|_NAN|_UNSET)\b", lambda m: BOUND[m.group(1)], text)


def def_line(lines, pattern):
    """The arguments of the first line that is the `def` of `pattern`."""
    for line in lines:
        m = re.match(r"^ *def %s\((.*)\):$" % pattern, line)
        if m:
            return m.group(1)
    raise CatalogError("the Python adapter's text has no def of %s" % pattern)


def shown(name):
    """Whether a method's name is a user's: public, or a protocol of Python's (__call__, __len__), not the constructor."""
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__") and name != "__init__")


def methods_written(lines, slots):
    """{a user's method: its signature} of a class's lines, a property its bare name."""
    out = {}
    for before, line in zip([""] + lines, lines):
        m = re.match(r"^    def (\w+)\((.*)\):$", line)
        if m and shown(m.group(1)) and m.group(1) not in out:
            out[m.group(1)] = m.group(1) + ("" if before.strip() == "@property" else "(%s)" % written(m.group(2), slots))
    return out


# ---- the two tables of what a schema row does not hold

def table_lines(path, columns):
    """[(the line's number, its cells)] of a table of the schema's: a tab between, comments and empty lines left out; [] for no file."""
    out = []
    for number, line in enumerate(path.read_text().split("\n") if path.is_file() else [], 1):
        if line.strip() and not line.startswith("#"):
            cells = [c.strip() for c in line.split("\t")]
            if len(cells) != columns or not all(cells):
                raise CatalogError("%s:%d: a line has %d cells, a tab between, none of them empty" % (path.name, number, columns))
            out.append((number, cells))
    return out


#: the operations that serve one problem, a line a problem: what an entry's "see_also" says
BESIDE_TABLE = "src/core/schema/see_also.tsv"


def read_beside(path):
    """{a path: {a problem: [the other operations of it]}} of BESIDE_TABLE, whose lines are a problem in words and its operations' paths, a
    space between."""
    out = {}
    for number, (problem, listed) in table_lines(path, 2):
        paths = listed.split()
        if len(set(paths)) != len(paths) or len(paths) < 2:
            raise CatalogError("%s:%d: a problem has two operations or more, each once" % (path.name, number))
        for p in paths:
            held = out.setdefault(p, {})
            if problem in held:
                raise CatalogError("%s:%d: %s is said twice" % (path.name, number, problem))
            held[problem] = [q for q in paths if q != p]
    return out


#: the evaluator that a solver runs a program of the caller's with, and the class a solver takes one as, whose entry says by this what such a
#: program may hold ("program_operations")
EVALUATOR, PROGRAM_CLASS = "src/usermodel/lower.mojo", "UserObjective"
#: the evaluator's functions that turn a node of such a program into instructions, one test of its code an operation. The file's other readers
#: of codes are the reverse pass's, which also differentiates a Session's programs (softmax, the losses, where: its note THE SESSION'S
#: OPERATIONS): an operation that only they read has no instruction, and a solver refuses a program that holds it
LOWERING = ("_unary_op", "_binary_op", "um_lower_record_sized")


def evaluated_operations(path, session):
    """[{"name": a method of the session, with the form of its answer}] of every operation that a solver's program may hold: the words of the
    evaluator's own refusal (`_language` in EVALUATOR), held to the operation codes that its LOWERING reads (`comptime _OPS_X = n`) by the
    session's table, in both directions; [] for no file."""
    if not path.is_file():
        return []
    text = path.read_text()
    said = re.search(r"\ndef _language\(\) -> String:\n((?:[ \t]+.*\n)+)", text)
    words = re.split(r", | and ", "".join(re.findall(r'"([^"]*)"', said.group(1)))) if said else []
    numbers = {name: int(n) for name, n in re.findall(r"^comptime (_OPS_\w+) = (\d+)$", text, re.M)}
    bodies = {f: re.search(r"^def %s\(.*?(?=\n\S|\Z)" % f, text, re.M | re.S) for f in LOWERING}  # (to the next line that is not indented)
    read = {numbers[name] for body in bodies.values() if body for name in re.findall(r"\b_OPS_\w+", body.group(0)) if name in numbers}
    codes = {w: set(session[w][0]) if w in session else set() for w in words}
    wrong = ["no function %s" % f for f in LOWERING if not bodies[f]]
    wrong += ["%s is read by none of its codes" % w for w in words if not codes[w] & read]
    wrong += ["no word says the operation %d" % n for n in sorted(read - set().union(*codes.values()))]
    if wrong or not words:
        raise CatalogError("%s: _language and the operations it reads: %s" % (path.name, "; ".join(wrong) or "no word"))
    return [{"name": w, **(session[w][2][0][1] if session[w][2] else {})} for w in words]


def number_of(text):
    """A number as JSON writes it: a whole one as an int."""
    return int(text) if re.fullmatch(r"-?\d+", text) else float(text)


#: the parts of Python that an expression is made of (src/catalog/shape_expression.mojo reads no other)
EXPRESSION_NODES = (ast.Expression, ast.IfExp, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.BinOp, ast.Add, ast.Sub, ast.Mult,
                    ast.FloorDiv, ast.Mod, ast.Pow, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.Call,
                    ast.Subscript, ast.Slice, ast.Attribute, ast.Name, ast.Constant, ast.List, ast.Load)


def read_expression(text):
    """({the names it reads: arrays and symbols}, {the arguments it reads as call.x}) of an expression; None for what is none: another part of
    Python, a function that there is not, or one of another count of values."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None
    names, called, functions = set(), set(), set()
    for node in ast.walk(tree):
        if not isinstance(node, EXPRESSION_NODES):
            return None
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords or len(node.args) not in FUNCTIONS.get(node.func.id, ()):
                return None
            functions.add(node.func)
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.value.id != "call":
                return None
            called.add(node.attr)
        elif isinstance(node, ast.Compare):
            # (one comparison, "a < b"; "is" asks for None alone)
            none = isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None
            if len(node.ops) != 1 or isinstance(node.ops[0], (ast.Is, ast.IsNot)) != none:
                return None
        elif isinstance(node, ast.Slice) and node.step is not None or isinstance(node, ast.Constant) and isinstance(node.value, float):
            return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node not in functions and node.id != "call":
            names.add(node.id)
    return names, called


def read_call_facts(path):
    """[(a path or a pattern, a name, a fact, its value, the file, its words)] of CALL_TABLE, in its order."""
    out = []
    for number, (where, name, fact, value, file, words) in table_lines(path, 6):
        if fact not in FORM_FACTS + RANGE_FACTS + (TRUTH,) or (fact == "rule") > name.startswith("->") or (
                fact in RANGE_FACTS + (TRUTH,) and name.startswith("->")) or (fact == "rule" and value not in RULES and not (
                    re.search(r"[\[( .]", value) and read_expression(value))) or (fact == TRUTH and not read_expression(value)):
            raise CatalogError("%s:%d: %s of %s is no fact this table states" % (path.name, number, fact, name))
        if fact == "shape" and not shape_forms(value):
            raise CatalogError("%s:%d: a shape is its axes in brackets, \"[m,n]\"" % (path.name, number))
        out.append((where, name, fact, number_of(value) if fact in RANGE_FACTS else value, file, words))
    return out


def call_facts_of(lines, path):
    """{an argument or "->" an answer: {a fact: its value}} of function `path`: a line that names it goes before a pattern, and one form of an
    answer before another."""
    found = {}
    for exact in (True, False):
        for where, name, fact, value, _, _ in lines:
            if where == path if exact else "*" in where and fnmatch.fnmatchcase(path, where):
                held = found.setdefault(name, {})
                if not any(f in held for f in (FORM_FACTS if fact in FORM_FACTS else (fact,))):
                    held[fact] = value
    return found


#: what a mark before a tensor's name says of its gradient, whatever the operation's number says (session_operations.tsv's head)
MARKS = {"-": {"derivative": False, "reason": "unserved"}, "~": {"derivative": False, "reason": "stops"}, "+": {"derivative": True, "order": 1}}


#: the operations whose reduction decides whether a gradient passes: the method's argument, and of each of its words the number of the
#: reduction that is recorded (src/autograd/nn_scatter_ops.mojo SCT_ND_*; a mean is a sum, then divided). Which numbers have a derivative is
#: asked of src/autograd/op_refusals.mojo `op_scatter_ruled`, by which a backward refuses the others
REDUCTIONS = {"scatter": ("reduce", {"add": 1, "multiply": 2}),
              "scatter_reduce": ("reduce", {"sum": 1, "mean": 1, "prod": 2, "amin": 3, "amax": 4}),
              "scatter_nd": ("reduction", {"none": 0, "add": 1, "mul": 2, "min": 3, "max": 4})}


def answer_told(text):
    """{"rule", "shape_of" or "shape": ..} of an answer's cell of SESSION_TABLE; None for one that says none of them."""
    if text in RULES:
        return {"rule": text}
    word, _, name = text.partition(":")
    return {"shape_of": name} if word == "shape_of" and name else {"shape": text} if shape_forms(text) else None


def read_session_operations(path):
    """{a method of the session: (the operation's numbers, [(a tensor, its shape or None, its mark)] in the operands' order, [(an answer's
    name, None for the first, {"shape", "shape_of" or "rule": its form})])} of SESSION_TABLE."""
    out = {}
    for number, (method, code, arrays, answer) in table_lines(path, 4):
        listed = []
        for item in arrays.split(";") if arrays != "-" else ():
            name, _, shape = item.partition("=")
            mark = name[:1] if name[:1] in MARKS else ""
            listed.append((name[len(mark):], None if shape == "*" else shape, mark))
        answers_of = []
        for k, item in enumerate(answer.split(";") if answer != "-" else ()):
            name, _, form = item.partition("=") if k else (None, "", item)
            answers_of.append((name, answer_told(form)))
        if method in out or not all(c.isdigit() for c in code.split(",")) or not all(told for _, told in answers_of):
            raise CatalogError("%s:%d: a second line of %s, or a number or an answer that is none" % (path.name, number, method))
        out[method] = ([int(c) for c in code.split(",")], listed, answers_of)
    return out


def session_gradients(operations):
    """{"matmul.input": {"derivative": ..}} of the session's operations: what a backward does with each operand, asked of the engine's own
    table (src/autograd/op_facts.mojo `op_gradient`, run as Python), which Program.validate reads too. {"unless": {"reduce": ["multiply"]}}:
    under these words of the call's argument the operand has no derivative (`REDUCTIONS`)."""
    ask = rule_readers.constant("autograd.op_facts", "op_gradient")
    flows, *ends = (rule_readers.constant("autograd.op_facts", name) for name in ("GRAD_FLOWS", "GRAD_ZERO", "GRAD_STOPS"))
    first_import = rule_readers.constant("autograd.ops_api", "OPS_IMP_FIRST")
    out = {}
    for method, ((code, *_), arrays, _) in operations.items():
        node = types.SimpleNamespace(code=[code], a_at=[0, len(arrays)], i_at=[0, 0], ints=[])  # (one node, without words)
        for k, (name, _, mark) in enumerate(arrays):
            does = ask(node, 0, k)
            second = code < first_import or code in rule_readers.RECORDED_IMPORT
            out["%s.%s" % (method, name)] = dict(MARKS[mark]) if mark else (
                {"derivative": True, "order": 2 if second else 1} if does == flows else
                {"derivative": False, "reason": STOPS if does in ends else UNSERVED})
            if method in REDUCTIONS and out["%s.%s" % (method, name)]["derivative"]:
                argument, words = REDUCTIONS[method]
                ruled = rule_readers.constant("autograd.op_refusals", "op_scatter_ruled")
                out["%s.%s" % (method, name)]["unless"] = {argument: [word for word, kind in words.items() if not ruled(kind)]}
    return out


# ---- the verify tests' own data

def read_as(kind, text):
    """The JSON value of `text` when it is a `kind`, else an empty one (a test may hand the library a text that is wrong)."""
    try:
        value = json.loads(text)
    except ValueError:
        return kind()
    return value if isinstance(value, kind) else kind()


def placed(value):
    """The inputs that a session call's argument is made of: {"@input": 2}, {"@input": [0, 1]} (an array list), or a list with such."""
    if isinstance(value, dict):
        named = value.get("@input")
        return [named] if isinstance(named, int) else [k for k in named if isinstance(k, int)] if isinstance(named, list) else []
    return [k for x in value for k in placed(x)] if isinstance(value, list) else []


#: what a refused backward names (autograd/function_node.mojo: "the function 'KMeans.predict' has no derivative rule for ..")
NO_RULE = re.compile(r"the function '([^']+)' has no derivative rule")


def answered(call):
    """The names a test gives to what a call answers ("as", and "also": one of its outputs)."""
    return {n for n in (call.get("as"), *(call.get("also") or ())) if isinstance(n, str)}


def beneath(made, names):
    """`names` and every value they are made of."""
    found, left = set(), list(names)
    while left:
        name = left.pop()
        if name not in found:
            found.add(name)
            left += made.get(name, ())
    return found


def lane_gradients(lane):
    """[(path, argument)] of a verify test: the arguments of the session's function calls that were given a tensor that requires a
    gradient and whose gradient the test reads back. A call the test expects to be refused is none of them, nor is one whose answers
    reach a backward that is refused and none that runs: another part of the test gave the gradient it reads."""
    if lane.get("expect_refusal"):
        return []
    leaves, read, called, refused = set(), set(), [], set()
    made, runs, fails = {}, set(), set()  # {a value: the values its call read}, what the backwards start from
    for call in lane.get("calls") or []:
        if not isinstance(call, dict):
            continue
        said = call.get("refusal") or call.get("expect_refusal")
        values = [v for v in call.get("values") or [] if isinstance(v, dict)]
        reads = {v["ref"] for v in values if isinstance(v.get("ref"), str)}
        if call.get("method") == "backward":
            (fails if said else runs).update(reads)
        if said:  # (its words may name the call that has no rule)
            refused |= set(NO_RULE.findall(json.dumps(said)))
            continue
        for name in answered(call):
            made.setdefault(name, set()).update(reads)
        if call.get("method") == "tensor" and any(v.get("key") == "requires_grad" and v.get("integer") for v in values):
            leaves.add(call.get("as"))
        elif call.get("method") in ("grad", "grad_tensor"):
            read |= {v.get("ref") for v in values if v.get("key") == "h"}
        elif call.get("method") == "function":
            called.append((values, answered(call)))
    runs, fails = beneath(made, runs), beneath(made, fails)
    out = []
    for values, answers_of in called:
        if answers_of & fails and not answers_of & runs:
            continue
        words = {v.get("key"): v.get("text") for v in values if isinstance(v.get("text"), str)}
        inputs = [v.get("ref") for v in values if v.get("key") == "inputs"]
        out += [(words.get("function"), name) for name, value in read_as(dict, words.get("arguments") or "{}").items()
                if not name.startswith("@") and words.get("function") not in refused
                and any(k < len(inputs) and inputs[k] in leaves & read for k in placed(value))]
    return out


def report_rows(x):
    """The rows an expectation of a session's report states: all of it ("text"), or its first ones ("contains": the report's beginning,
    without its end, where a backward adds rows of its own)."""
    whole, begun = str(x.get("text", "")), str(x.get("contains", ""))
    return read_as(list, whole if whole.startswith("[") else begun + "\n]" if begun.startswith("[") else "[]")


def lane_transfers(lane):
    """[(path, uploads, downloads)] a verify test states of its calls (Session.function_report: the copies to and from the device).
    None of a test that runs on the CPU by its own setting, where there is no device to copy to, and none of a row that states one of the
    two numbers and not the other: what a test does not state it has not counted. Nor is what a test expects of a CPU library alone
    ("column": "cpu") a count: beside it stands what a GPU library copies."""
    if gen_verify_table._cpu_route_lane(lane):
        return []
    out, stack = [], [lane.get("expect")] + [c.get("expect") for c in lane.get("calls") or [] if isinstance(c, dict)]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack += x
        elif isinstance(x, dict) and x.get("name") == "report" and x.get("column") != "cpu":
            out += [(r["function"], r["uploads"], r["downloads"]) for r in report_rows(x)
                    if isinstance(r, dict) and {"function", "uploads", "downloads"} <= r.keys()]
    return out


#: the generated verify tests (tools/ops/gen_residency_tests.py) of a function given an argument that its docs say is read on the host: each
#: states that argument's copies, one a tensor
SETTING_TESTS = "identity.residency.setting."


#: the row of a report that is the session's whole count (Session.function_report, its field "total"): every function it ran, those that a
#: derivative rule's programs call included
WHOLE = "*"


def lane_backwards(lane):
    """The paths whose BACKWARD a verify test counts no copy in, end to end: it reads their gradient back, and states, after the backward, that
    the session's whole count is none (WHOLE). A report of the calls alone is not enough: the functions that a rule's programs call have
    no row in it once the program has ended."""
    calls = [c for c in lane.get("calls") or [] if isinstance(c, dict) and not c.get("refusal")]
    methods = [c.get("method") for c in calls]
    after = calls[methods.index("backward"):] if "backward" in methods else []
    if (WHOLE, 0, 0) not in lane_transfers({"calls": after}):
        return []
    rows = lane_transfers(lane)
    crossed = {path for path, up, down in rows if up or down}
    return sorted({path for path, _ in lane_gradients(lane)} & {path for path, _, _ in rows} - crossed)


def lanes_in(path):
    return [lane for lane in json.loads(path.read_text()).get("lanes") or [] if isinstance(lane, dict)]


def said_by(lanes):
    """What `lanes_read` answers, of the tests themselves."""
    gradients, moved, backs, keys = [], [], [], {}
    for lane in lanes:
        name, rows = lane.get("lane", ""), lane_transfers(lane)
        gradients += lane_gradients(lane)
        moved += [(*row, name) for row in rows if row[0] != WHOLE]
        backs += [(p, name) for p in lane_backwards(lane)]
        if rows:
            keys[name] = capability_facts.test_key(lane)
    return gradients, moved, backs, keys


def lanes_read(path):
    """([(path, argument)], [(path, uploads, downloads, the test)], [(a path whose backward is counted, the test)], {a test that states
    copies: the key of its text}) of one file of verify tests."""
    return said_by(lanes_in(path))


def layers_said(lanes):
    """[(a layer's class, the test)] of the verify tests whose report states no copy of a model that holds the layer. (Apart from `lanes_read`,
    which gen_residency_tests.py reads for what a person's test counts: it would write no test of such a layer.)"""
    out = []
    for lane in lanes:
        rows = lane_transfers(lane)
        if any(path.startswith("Sequential") for path, _, _ in rows) and not any(up or down for _, up, down in rows):
            calls = [{v.get("key"): v.get("text") for v in c.get("values") or []} for c in lane.get("calls") or []
                     if isinstance(c, dict) and c.get("method") == "function" and "on" not in c]
            out += [(name, lane.get("lane", "")) for name in
                    capability_facts.layers_within([(c.get("function"), c.get("arguments") or "") for c in calls])]
    return out


def lanes_and_layers(path):
    """(`lanes_read`, `layers_said`) of one file, read once."""
    lanes = lanes_in(path)
    return said_by(lanes), layers_said(lanes)


# ---- the facts and the facets

class Facts:
    """What the facets and the entry are read from, of one operation."""
    #: what a function's row declares to the planner; a class has no such row
    declares = ()
    #: whether a verify test counts no copy in its backward, and passed on a GPU; whether its rule has a rule (read of a function's alone)
    back_written = back_there = twice = False
    #: the vendors on which the tests that count its copies passed
    resident_on = ()
    #: what its arguments hold and what it answers, in the words of `takes_words` and `answers_words`
    takes = gives = frozenset()
    #: the copies that the verify tests state of its calls, and those of an optional argument that the host reads (`Source.transfers`)
    counts = ((), ())

    def __init__(self, **given):
        self.__dict__.update(given)

    @property
    def transfers(self):
        """What crosses between host and device in one call (capability_facts.py TRANSFERS)."""
        return capability_facts.transfers_of(self.residency[0], *self.counts)


FIT_METHODS = ("fit", "fit_transform", "fit_predict", "partial_fit")

FACETS = (
    # the schema's "devices" and "modes"
    (0, "cpu", "Runs on the CPU.", lambda x: "cpu" in x.devices),
    (1, "gpu", "Runs on a GPU.", lambda x: "gpu" in x.devices),
    (2, "identical", "Has the identical mode: the same bits on every supported device.", lambda x: "identical" in x.modes),
    (3, "fast", "Has the fast mode.", lambda x: "fast" in x.modes),
    # an argument is named by its rule, or by a verify test that reads its gradient (`Source.function_gradient`, `class_gradient`)
    (4, "differentiable", "A gradient passes through it inside a recording Session, in the arguments that differentiable_in names. "
     "Unset: none, or its rule names no argument (restrictions then has the rule's words).", lambda x: bool(x.differentiable_in)),
    # what a Session calls (plan.py `in_session`), what another class's parameters admit (`Source.classes_held`)
    (5, "composable", "Can be a step of a larger computation: a call of a Session, or a member of another estimator.",
     lambda x: x.composable != "no"),
    # a verify test counts the copies of its fit, or of its call, and states none (`lane_transfers`), and a GPU passed it (`Source.passed`)
    (6, "fits_on_device", "Its verify tests count no copy between host and device in its fit (a function: in its call) on tensors that "
     "lie on the GPU, and passed on a GPU. Unset: not counted, not run on a GPU as they stand, or a copy is made.",
     lambda x: x.stays_there),
    # a recipe uses it, or its doc has an example
    (7, "has_example", "Its entry has an example.", lambda x: x.example is not None),
    # src/core/verify_coverage.tsv
    (8, "verified", "At least one verify test runs it.", lambda x: x.verify["count"] > 0),
    (9, "estimator", "A class with a fit, or a value another class takes.", lambda x: x.kind == "estimator"),
    (10, "function", "A function, or a class made by one call.", lambda x: x.kind == "function"),
    # the schema's sparse rules ("sparse" of an array or a method)
    (11, "sparse_input", "Takes a sparse matrix.", lambda x: x.sparse),
    # the schema's "rows_independent" of a method
    # and, of a function, its row's "batched" (lane w1301; tools/ops/gen_function_schema.py `check_batched`)
    (12, "batched", "Many requests can go in one call. Of an estimator: a method answers each row by itself. Of a function: its "
     "arrays may carry one more leading axis of problems, each answered as the call given that problem alone, so a mapped "
     "Program (Program.vmap) holds one call of it for all units.", lambda x: x.batched),
    # a parameter named as a seed is (gen_member_schema.py SEED_PARAMS)
    (13, "seeded", "Takes a seed.", lambda x: x.seeded),
    # what a Session calls (plan.py `in_session`), a class's method that answers numbers (capability_facts.py `class_capturable`)
    (14, "program_capturable", "A saved Program can hold a call of it: the call can be part of the objective, a constraint or the "
     "right-hand side that a solver is given, and of a training step.", lambda x: x.capturable),
    # src/autograd/op_declared.mojo (capability_facts.py `node_declares`)
    (15, "optimizer_declared", "The planner of a Program is told what a call of it does to its operands' storage. Unset: the call may "
     "write what it is given (a method of an object writes the object's state), so no storage before it is given back early.",
     lambda x: x.declared),
    # capability_facts.py: the table src/core/schema/gradient_reasons.tsv, else the schema's kinds
    (16, "gradient_owed", "It has no gradient and nothing says that none is defined: its rule is not written.",
     lambda x: x.gradient_reason == capability_facts.OWED),
    # the function's own row says so: its "repeatable" and "elementwise" (capability_facts.py `function_declares`)
    (17, "repeatable", "Two calls with equal arguments, given no array to write, answer the same and do nothing else, so a Program "
     "makes them one. Stated of functions only; unset: it draws, reads or keeps something, or nobody has declared it.",
     lambda x: "repeatable" in x.declares),
    (18, "elementwise", "Each element of its answer depends on the same element of its array arguments alone (they broadcast), so a "
     "solver may evaluate many points in one call. Stated of functions only; unset: it is not so, or nobody has declared it.",
     lambda x: "elementwise" in x.declares),
    # WHERE THE ARRAYS ARE: with fits_on_device and residency_written, the five classes of capability_facts.py RESIDENCY, one of which
    # every operation has
    (19, "host_stated", "Its schema or its doc states what it does on the host; residency_why says it.",
     lambda x: x.residency[0] == capability_facts.HOST_STATED),
    (20, "takes_no_array", "No array crosses between host and device: it takes none and answers none.",
     lambda x: x.residency[0] == capability_facts.INAPPLICABLE),
    (21, "residency_unverified", "No verify test counts its copies between host and device, and nothing states one: not known, either way.",
     lambda x: x.residency[0] == capability_facts.MISSING),
    # a verify test counts the copies of a session up to the end of a backward through it and states none (`lane_backwards`)
    (22, "backward_on_device", "Its verify tests count no copy between host and device in its backward, in every function its derivative "
     "rule calls, and passed on a GPU. Unset: not counted, not run on a GPU as they stand, or none is defined.", lambda x: x.back_there),
    # the rule's own formula (rule_readers.py `twice_differentiable`)
    (23, "twice_differentiable", "The derivative that `differentiable` speaks of can itself be differentiated, so a solver can ask a "
     "saved program that calls it for the product of its Jacobian and a direction. Unset: a first derivative only, or its rule is "
     "written as a program, which is not judged. Stated of functions only.", lambda x: x.twice),
    # the tests of 6 and of 22, before a GPU passed them
    (24, "residency_written", "A verify test states that no copy between host and device is made in it, and no GPU has passed that test as it "
     "stands: not known yet.", lambda x: x.residency[0] == capability_facts.WRITTEN),
    (25, "backward_written", "A verify test states that no copy between host and device is made in its backward, whether or not a GPU has "
     "passed it.", lambda x: x.back_written),
    # WHAT IT TAKES AND WHAT IT ANSWERS: the schema's types and kinds (`takes_words`, `answers_words`)
    (26, "takes_program", "Takes a function of the caller's own, as a saved Program in optimize.UserObjective.", lambda x: "program" in x.takes),
    (27, "takes_integers", "An array it takes holds whole numbers alone: labels, ids, positions, counts.", lambda x: "integers" in x.takes),
    (28, "takes_text", "An array it takes holds texts.", lambda x: "text" in x.takes),
    (29, "takes_complex", "An array it takes may hold complex numbers.", lambda x: "complex" in x.takes),
    (30, "answers_number", "All it answers is single numbers. Stated of functions only.", lambda x: x.gives and x.gives <= {"number"}),
    (31, "answers_array", "It answers an array of numbers.", lambda x: "array" in x.gives),
    (32, "answers_integers", "An array it answers holds whole numbers: labels, ids, positions, counts.", lambda x: "integers" in x.gives),
    (33, "answers_object", "It answers an object with methods of its own, which later calls take.", lambda x: "object" in x.gives),
    # WHAT CROSSES (`Facts.transfers`): an operation that copies is never `fits_on_device` or `residency_written`
    (34, "counted_copies", "A call of it copies between host and device, and a verify test states how often: transfers says it.",
     lambda x: x.transfers["word"] == capability_facts.COUNTED),
    (35, "host_operation", "It runs on the host, or the host reads its arrays; no verify test counts a copy. residency_why says it.",
     lambda x: x.transfers["word"] == capability_facts.HOST),
)


def facets_of(facts):
    """(the integer of the facets, their names)."""
    held = [(bit, name) for bit, name, _, reader in FACETS if reader(facts)]
    return sum(1 << bit for bit, _ in held), [name for _, name in held]


# ---- the sources

class Source:
    """Every source, read once. `rules` answers what tools/ops/rule_readers.py does of the library's own rules."""

    #: a source that must be there, and who writes it
    NEEDED = {"src/capi/mojolearn_api.json": "tools/ops/gen_member_schema.py",
              "src/core/verify_coverage.tsv": "tools/ops/gen_verify_table.py",
              "src/core/schema/verify_lanes.d": "the verify tests, a file a subject",
              "src/core/schema/functions": "the functions' schemas",
              capability_facts.TABLE: "why an operation has no gradient, where the schema does not decide it",
              gen_import_formats.EXCLUDE: "the names no public text has"}

    def __init__(self, repo=REPO, rules=rule_readers, commit=None):
        self.repo, self.rules = Path(repo), rules
        absent = ["%s (%s)" % (rel, who) for rel, who in self.NEEDED.items() if not (self.repo / rel).exists()]
        if absent:
            raise CatalogError("a source of the catalog is missing: %s" % "; ".join(absent))
        self.manifest = json.loads((self.repo / "src/capi/mojolearn_api.json").read_text())
        plans = plan.build_plans(self.manifest)
        self.estimators, left_classes = PT.python_offered(plans)
        self.functions, left_functions = PT.python_functions(plans, PT.package_names(self.estimators))
        #: what the C path does not serve is no operation; what Python alone does not offer is one, without its signature
        self.unwritten = {name: re.sub("^Python: ", "", why) for name, member, why in left_classes + left_functions
                          if member is None and not why.startswith("C path: ")}
        self.plans_of = {**{e["name"]: e for e in plans["estimators"]}, **{f["path"]: f for f in plans["functions"]}}
        self.bodies = PT.method_bodies(self.functions)
        self.objects = plan.objects(self.functions)
        #: {the slot of a function's defaults in the generated module: the function}
        self.by_slot = {"_FD" + PT.function_slot(f): f for f in self.functions}
        #: the names kept out of every public text, with the reason beside each there (AGENTS.md part 7)
        self.excluded = gen_import_formats.excluded_names(self.repo)
        self.read_coverage()
        self.read_lanes()
        self.read_schema_words()
        self.call_facts = read_call_facts(self.repo / CALL_TABLE)
        self.class_facts = [line for line in self.call_facts if "()" in line[0]]
        self.session = read_session_operations(self.repo / SESSION_TABLE)
        self.evaluated = evaluated_operations(self.repo / EVALUATOR, self.session)
        self.beside = read_beside(self.repo / BESIDE_TABLE)
        self.read_recipes()
        self.held = self.classes_held()
        try:
            self.ruled, self.composed = self.rules.ruled(), self.rules.composed_classes()
            self.forms, self.class_reasons = self.rules.class_forms(), self.rules.class_reasons()
            self.reasons = capability_facts.read_table(self.repo / capability_facts.TABLE)
            self.session_gradients = session_gradients(self.session) if self.session else {}
            capability_facts.node_declares()  # (read once here, before the workers start)
        except (capability_facts.TableError, rule_readers.Unread) as why:
            raise CatalogError(str(why)) from why
        self.gradient_words("")  # (the rules' texts are read once here, before the workers start)
        self.object_lines = flat(PT.object_lines(self.functions, PT.function_def_names(self.functions)))
        self.commit = commit if commit is not None else self.commit_here()

    def commit_here(self):
        try:
            asked = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        except OSError:
            return ""
        return asked.stdout.strip() if asked.returncode == 0 else ""

    def read_coverage(self):
        """{(kind, name): [the verify tests that run it, its own first]}, and of the session {a method: how many tests call it}: a program's
        operations are its methods, whose tests Program.validate asks for one by one."""
        self.tests, self.session_tests = {}, {}
        for line in (self.repo / "src/core/verify_coverage.tsv").read_text().split("\n"):
            columns = line.split("\t")
            if line.startswith("#") or len(columns) < 5 or columns[:2] == ["name", "kind"]:
                continue
            tests = [x for x in columns[4].split("; ") if x]
            names = [x[:x.rindex("[")] if x.endswith("]") else x for x in tests]
            self.tests[columns[1], columns[0]] = sorted(dict.fromkeys(names), key=lambda n: n != columns[0])
            if columns[:2] == [SESSION, "estimator"]:
                for said in (x[x.rindex("[") + 1:-1] for x in tests if x.endswith("]")):
                    for word in said.split(","):
                        if word.startswith("call:"):
                            self.session_tests[word[5:]] = self.session_tests.get(word[5:], 0) + 1

    def read_lanes(self):
        schema = self.repo / "src/core/schema"
        files = sorted((schema / "verify_lanes.d").glob("*.json"))
        files += [p for p in (schema / "verify_lanes.json",) if p.is_file()]
        #: {a path: the arguments a verify test reads a gradient of}, {a path: [(uploads, downloads, the test)]}, {a path whose
        #: backward a verify test counts no copy in: the tests}, {such a test: the key of its text}, and what passed on which vendor
        self.gradients, self.moved, self.backs, self.keys = {}, {}, {}, {}
        try:
            self.passed = capability_facts.read_passed(self.repo / capability_facts.PASSED)
        except capability_facts.TableError as why:
            raise CatalogError(str(why)) from why
        # (a layer runs inside the model that holds it: what a test states of the model's calls is stated of the layer's forward)
        forward = {e["name"] for e in self.estimators if any(m["name"] == "forward" for m in e["methods"])}
        for (gradients, moved, backs, keys), layers in fork_map.fork_map(lanes_and_layers, files):
            moved = moved + [(name + ".forward", 0, 0, test) for name, test in layers if name in forward]
            self.keys.update(keys)
            for path, test in backs:
                self.backs.setdefault(path, set()).add(test)
            for path, argument in gradients:
                self.gradients.setdefault(path, {})[argument] = True
            for path, *row in moved:
                self.moved.setdefault(path, []).append(tuple(row))

    def read_schema_words(self):
        """{an estimator's name, or the path of a function or of an object: {"keywords", "since", "process_state"}} where the schema states
        them; and {a function's path, a class's name, or "Class.method": {a parameter: the range its number must lie in}}."""
        schema = self.repo / "src/core/schema"
        self.words, self.ranges = {}, {}
        for path in sorted(schema.glob("*.json")) + sorted((schema / "functions").glob("*.json")):
            doc = json.loads(path.read_text())
            if not isinstance(doc, dict):
                continue
            module = doc.get("module") or ""
            # (a function file's shared words written out into its functions; what is wrong with one is the schema generator's to say)
            doc = function_schema_file.expand(doc, [])
            # (an object that has the name of its function is that function's line, where its words are then stated: `operations`)
            functions = {f.get("name") for f in doc.get("functions") or [] if isinstance(f, dict)}
            objects = [o for o in doc.get("objects") or [] if isinstance(o, dict) and o.get("name") not in functions]
            for entry in (doc.get("estimators") or []) + (doc.get("functions") or []) + objects:
                if isinstance(entry, dict):
                    name = (module + "." if module else "") + str(entry.get("name"))
                    said = {k: v for k, v in entry.items() if k in ("keywords", "since", "process_state")}
                    # (lane w1424: what a required array's own row says is read on the host; an optional one that no call need give says nothing of it)
                    told = next(filter(None, (capability_facts.stated_host(a.get("doc")) for a in entry.get("arrays") or []
                                              if isinstance(a, dict) and not a.get("optional"))), "")
                    if told:
                        said["array_host"] = told
                    if said:
                        self.words[name] = said
                    for owner, holder in [(name, entry)] + [("%s.%s" % (name, m.get("name")), m) for m in entry.get("methods") or []
                                                            if isinstance(m, dict)]:
                        found = {p["name"]: number_range(p) for p in holder.get("params") or [] if isinstance(p, dict) and "name" in p}
                        found = {k: v for k, v in found.items() if v}
                        if found:
                            self.ranges[owner] = found

    def read_recipes(self):
        """The recipes (recipes/<name>/recipe.json and its programs, one a language), and {an operation's name: [recipes]}."""
        self.recipes, self.recipes_of = [], {}
        for path in sorted((self.repo / "recipes").glob("*/recipe.json")):
            doc = json.loads(path.read_text())
            files = sorted((p for p in path.parent.glob("recipe.*") if p.suffix in LANGUAGE_OF),
                           key=lambda p: list(LANGUAGE_OF).index(p.suffix))
            words = doc.get("keywords") or []
            row = {"name": path.parent.name, "title": doc.get("title"), "operations": doc.get("operations"), "files": files,
                   "keywords": " ".join(words) if isinstance(words, list) else str(words)}
            if not files or not isinstance(row["title"], str) or not isinstance(row["operations"], list):
                raise CatalogError("recipes/%s: a recipe has a title, its operations (a list of paths) and a recipe.<ext>"
                                   % row["name"])
            self.recipes.append(row)
            for name in row["operations"]:
                self.recipes_of.setdefault(name, []).append(row)

    def classes_held(self):
        """The classes that another class holds: HOW A COMPOSITION ADMITS A MEMBER is its parameter's own words in the manifest: the
        roles, the family or the classes it takes and the methods it needs; one that states none of them (a Pipeline's step, a
        search's estimator) takes any class with a fit; a cross-validation's takes a splitter."""
        takes = [p for e in self.manifest.get("estimators") or [] for p in e.get("params") or []
                 if p.get("reading") in ("estimator", "estimator_list", "cv")]

        def admits(p, e, names, fits):
            if p["reading"] == "cv":
                return e["role"] == "splitter"
            if not (p.get("roles") or p.get("family") or p.get("kinds")) and not fits:
                return False
            return (e["role"] in (p.get("roles") or [e["role"]]) and e["family"] == p.get("family", e["family"])
                    and e["name"] in (p.get("kinds") or [e["name"]]) and set(p.get("needs") or ()) <= names)
        held = set()
        for e in self.manifest.get("estimators") or []:
            names, fits = {m["name"] for m in e["methods"]}, any(m["op"] == "FIT" for m in e["methods"])
            if any(admits(p, e, names, fits) for p in takes):
                held.add(e["name"])
        return held

    # -- what is asked of one operation

    def facts_of_call(self, path):
        """(the ranges of function `path`'s numbers, the schema's own before CALL_TABLE's; that table's shapes, {an argument, or "->" an
        answer: {"shape", "shape_of" or "rule": ..}})."""
        told = call_facts_of(self.call_facts, path)
        ranges = {name: {k: v for k, v in held.items() if k in RANGE_FACTS} for name, held in told.items()}
        for name, held in self.ranges.get(path, {}).items():
            # (one end is one fact, whichever of the two states it: an inclusive bound beside an exclusive one would be two)
            ends = {k.replace("exclusive_", "") for k in held}
            ranges[name] = {**{k: v for k, v in ranges.get(name, {}).items() if k.replace("exclusive_", "") not in ends}, **held}
        return ranges, {name: {k: v for k, v in held.items() if k in FORM_FACTS + (TRUTH,)} for name, held in told.items()}

    def forms_of_class(self, path):
        """`facts_of_call`'s forms of a class's constructor ("nn.Conv2d()", or a named one, "embedding.Embedding.from_pretrained()") or method
        ("nn.Conv2d().forward"): the lines of CALL_TABLE whose
        path has the parentheses, so that no pattern of a module's functions fits a class."""
        told = call_facts_of(self.class_facts, path)
        return {name: {k: v for k, v in held.items() if k in FORM_FACTS + (TRUTH,)} for name, held in told.items()}

    def gradient_words(self, path):
        """(what the core's refusal of a gradient through function `path` says: which arguments its rule serves, or why none; {a family
        whose words could not be read: why})."""
        try:
            return self.rules.refusal_words(path), {}
        except Exception as why:  # noqa: BLE001 (a sentence written with a word of Mojo's that the reader has not: said, not lost)
            return getattr(why, "said", ""), getattr(why, "failed", None) or {"the rules' reader": str(why)}

    def function_gradient(self, f, words):
        """(the arguments a gradient passes in, what `restrictions` says of it) of a function: the arguments its rule lists, and those
        a verify test reads the gradient of (a rule described only in prose lists none)."""
        path, order = f["path"], [s["name"] for s in f["signature"]]
        found = {} if path not in self.ruled else dict.fromkeys(self.rules.served_arguments(words, order), True)
        found.update({} if rule_readers.serves_nothing(words) else self.gradients.get(path, {}))
        within = sorted(found, key=lambda n: (n not in order, order.index(n) if n in order else 0))
        return within, ["Gradient: %s" % words.lstrip(". ")] if words else self.unnamed(path in self.ruled, within)

    def has_rule(self, path, words):
        """Whether function `path` has a rule that serves something; `words`: what its refusal says."""
        return path in self.ruled and not rule_readers.serves_nothing(words)

    def class_gradient(self, e):
        """The same of a class: "transform.X" for each method with a rule or taken apart into its members' (a Pipeline's), and what the
        verify tests read. A rule of a fitted map is in its input X (autograd/member_family.mojo), a layer's in its x, a density's in
        its points (`gradient_inputs`); one of a fitted attribute, or of a method that takes no array (a forecast of h steps), is in
        what the object was fitted on (THE_FIT). A layer or a loss that is declared alone has the rule of the model that holds it."""
        head, found = e["name"] + ".", {}
        ruled = [p[len(head):] for p in sorted(self.ruled) if p.startswith(head)]
        methods, attributes = {m["name"]: m for m in e["methods"]}, {a["name"] for a in e["attributes"]}
        for name in dict.fromkeys(ruled + list(self.composed.get(e["name"], ()))):
            within = (gradient_inputs(methods[name]) if name in methods and self.forms.get(head + name) not in THROUGH_FIT else [])
            found.update(dict.fromkeys("%s.%s" % (name, a) for a in within))
            if not within and name in ruled and (name in methods or name in attributes):
                found[THE_FIT] = True
        for path in sorted(p for p in self.gradients if p.startswith(head)):
            found.update(dict.fromkeys("%s.%s" % (path[len(head):], a) for a in self.gradients[path]))
        if any(name.startswith(THE_FIT + ".") for name in found):  # (a test says which of the fit's arrays)
            found.pop(THE_FIT, None)
        if e.get("family") == LAYERS and e["role"] == "spec" and not capability_facts.shown_methods(e):
            path = MODEL_OF_LAYERS[e["kind"] >= gen_member_schema.LOSS_KIND_FIRST]
            found.update({path + ".X": True} if path in self.ruled else {})
        return list(found), self.unnamed(bool(ruled or self.composed.get(e["name"])), list(found))

    def gradient_reason(self, has, decided, *paths):
        """Why an operation without a gradient (`has`: it has one, or a rule) has none: the table's row of `paths` (its own path, then
        its class's), else its name's (a derivative itself), else what the schema `decided`, else owed."""
        if has:
            return None
        row = capability_facts.row_of(self.reasons, *paths)
        return self.reasons[row][0] if row else capability_facts.reason_of_name(paths[0]) or decided or capability_facts.OWED

    @staticmethod
    def unnamed(ruled, within):
        """What `restrictions` says where a rule is registered, nothing says in which arguments, and no test reads a gradient."""
        return [UNNAMED] if ruled and not within else []

    def transfers(self, paths, fits):
        """(whether a test states no copy, the copies counted, the vendors on which every test that decides passed, what
        capability_facts.py `transfers_of` reads: [(uploads, downloads, the test)] and [(an argument, uploads, downloads, the test)]) of an
        operation's paths; `fits`: those whose count decides. A copy of an optional argument that the docs give to the host (SETTING_TESTS) is
        counted and shown, and decides nothing: a call that leaves the argument out makes none."""
        every = [(path, *row) for path in paths for row in self.moved.get(path, [])]
        rows = [row for row in every if not row[3].startswith(SETTING_TESTS)]
        optional = ["%s: %d to the device and %d from it in one call given an argument that the host reads (counted by the verify test %s)" % row
                    for row in dict.fromkeys(every) if row[3].startswith(SETTING_TESTS) and row[2] and not row[1]]
        crossed = {}
        for path, up, down, test in rows:
            if up or down:
                crossed.setdefault(path, "%s: %d to the device and %d from it in one call (counted by the verify test %s)" % (
                    path, up, down, test))
        deciding = {test for path, _, _, test in rows if path in fits}
        stays = not crossed and bool(deciding)
        # (a setting's test also holds rows of the functions its chain calls before: they are neither given nor counted)
        given = [(test[len(SETTING_TESTS + path) + 1:], up, down, test) for path, up, down, test in every
                 if test.startswith(SETTING_TESTS + path + ".")]
        return (stays, list(crossed.values()) + optional, capability_facts.passed_on(self.passed, self.keys, deciding) if stays else [],
                ([row[1:] for row in rows], given))

    def backward(self, tests):
        """Whether a test states no copy in an operation's backward (`tests`: those that do), and whether a GPU passed them all."""
        return {"back_written": bool(tests), "back_there": bool(capability_facts.passed_on(self.passed, self.keys, tests))}

    def class_transfers(self, e):
        """`transfers` of a class: its fit's count decides, or, where it has no fit (a law, a stream, a layer), any method's."""
        head = e["name"] + "."
        paths = sorted(p for p in self.moved if p == e["name"] or p.startswith(head))
        fits = [head + m["name"] for m in e["methods"] if m["name"] in FIT_METHODS]
        return self.transfers(paths, fits or [p for p in paths if p != e["name"]])

    def verify_of(self, *names):
        tests = list(dict.fromkeys(t for key in names for t in self.tests.get(key, [])))
        named = tests[:TESTS_NAMED]
        return {"tests": named, "count": len(tests),
                "command": "python -m mojolearn verify --lanes %s" % ",".join(named) if named else None}

    def example_of(self, *names, doc):
        """(the example's text, the recipes' names): the shortest-listed recipe's program, else the doc's own example."""
        found = {r["name"]: r for n in names for r in self.recipes_of.get(n, [])}
        if not found:
            return documented_example(doc), []
        first = min(found.values(), key=lambda r: (len(r["operations"]), r["name"]))
        return first["files"][0].read_text(), sorted(found)

    # -- the operations

    def operations(self):
        """[(path, domain, the function that makes its facts and its entry)], sorted by path."""
        out = {}

        def add(path, make, *given):
            if path in out:
                raise CatalogError("two operations have the path %s" % path)
            # (a class's own function, "BatchSource.seal", stays with the package's own names)
            out[path] = (path, views.domain(path), make, given)
        for f in self.functions:
            if f["path"] not in self.bodies:  # (a class's method body has its class's name alone)
                add(f["path"], self.of_function, f)
        for o in self.objects:
            if not o["same_name"]:  # (make_interp_spline, which answers its object, is a function above)
                add("%s.%s" % (o["module"], o["name"]), self.of_object, o)
        for e in self.estimators:
            add(self.class_path(e, e.get("py_def") or e["name"]), self.of_class, e)
            for c in e["named_ctors"] + e.get("maker_defs", []):
                add(self.class_path(e, c["name"]), self.of_constructor, c, e)
        for name in self.unwritten:
            x = self.plans_of[name]
            if "path" in x:
                add(x["path"], self.of_function, x)
            else:
                add(self.class_path(x, name), self.of_class, dict(x, offered_methods=[], offered_attributes=[]))
        return [out[path] for path in sorted(out, key=str.encode)
                if path not in self.excluded and path.rsplit(".", 1)[-1] not in self.excluded]

    @staticmethod
    def class_path(e, name):
        modules = e.get("modules") or []
        return "%s.%s" % (modules[0], name) if modules else name

    def of_function(self, f):
        path, unwritten = f["path"], self.unwritten.get(f["path"])
        lines = [] if unwritten else flat(PT.function_lines(f, "catalog_def"))
        signature = "" if unwritten else "%s(%s)" % (f["name"], written(
            def_line(lines, "_?catalog_def(?:_make)?"), slots_of(lines)))
        words, unread = self.gradient_words(path)
        within, gradient = self.function_gradient(f, words)
        stays, crossings, on, counts = self.transfers([path], [path])
        example, recipes = self.example_of(path, doc=f["doc"])
        # (what reads or writes the process, the installed package or a file is no step of a computation, though a Session calls it)
        process_state = bool(self.words.get(path, {}).get("process_state"))
        node = plan.in_session(f) and not process_state
        facts = Facts(kind="function", devices=f["devices"], modes=f["modes"], differentiable_in=within,
                      composable="node" if node else "no", stays_there=bool(on), resident_on=on, crossings=crossings, counts=counts, example=example,
                      recipes=recipes, verify=self.verify_of(("function", path)), sparse=any(map(takes_sparse, f["arrays"])),
                      batched=f.get("batched") is True,  # lane w1301: the function's own row says so (its manifest entry)
                      seeded=has_seed(f["params"]), capturable=node,
                      declared=node and capability_facts.node_declares(path), declares=capability_facts.function_declares(f),
                      gradient_reason=self.gradient_reason(bool(within) or self.has_rule(path, words),
                                                           capability_facts.reason_of_function(answers(f), f["arrays"], f["params"]),
                                                           path),
                      residency=capability_facts.function_residency(f, answers(f), stays, process_state, on,
                                                                    self.words.get(path, {}).get("array_host", "")),
                      **self.backward(self.backs.get(path, ())), twice=bool(within) and self.rules.twice_differentiable(path),
                      takes=takes_words(f["arrays"], f["params"]), gives=answers_words(answers(f)),
                      restrictions=gradient + (["Not offered in Python: %s" % unwritten] if unwritten else []))
        ranges, forms = self.facts_of_call(path)
        rows, returns = function_parameters(f, ranges, forms), function_returns(f, forms)
        if "elementwise" in facts.declares:
            # (each element of an answer is of the same element of the arrays: what its row declares says its shape)
            for r in returns:
                if has_axes(r) and not shape_stated(r):
                    r["rule"] = "broadcast"
        return facts, entry_of(path, facts, f["doc"], signature, rows, returns,
                               gradients=gradient_rows(rows, within, facts.gradient_reason,
                                                       self.rules.twice_arguments(path) if within else ()),
                               since=self.words.get(path, {}).get("since")), unread

    def object_call(self, f, own=None, held=()):
        """What a method of an object's takes and answers, by its function `f`: `own` its own arguments (None: all of the function's), each with
        "argument" where the function calls it otherwise; "holds": the arrays the object gives of its own, which a Session, where the
        function's path is the only spelling ("session"), is handed like any other."""
        ranges, forms = self.facts_of_call(f["path"])
        rows = {r["name"]: r for r in function_parameters(f, ranges, forms)}
        taken = list(rows.values()) if own is None else [
            rows[x["argument"]] if x["name"] == x["argument"] else dict(rows[x["argument"]], name=x["name"], argument=x["argument"])
            for x in own if x["argument"] in rows]
        lent = [rows[n] for n in held if n in rows and "array" in rows[n]["kind"]]
        out = {"parameters": taken, "dimensions": dimensions_of(taken + lent), "returns": function_returns(f, forms)}
        out.update({"holds": lent} if lent else {})
        out.update({"session": f["path"]} if plan.in_session(f) else {})
        return out

    def of_object(self, o):
        """A class made by one call (scipy's CubicSpline(x, y)): its constructor, and the methods of the class it is."""
        path = "%s.%s" % (o["module"], o["name"])
        functions = ([o["fit"]] if o["fit"] else []) + [m["function"] for m in o["kind"]["methods"]]
        own = class_block(self.object_lines, PT.object_class(o["module"], o["name"]))
        whole = class_block(self.object_lines, PT.object_class(o["module"], o["makes"]))
        # (the defaults its class's lines name, of whichever functions they are)
        slots = {}
        for name in dict.fromkeys(m.group(1) for line in own + whole for m in SLOT.finditer(line)):
            slots.update(slots_of(flat(PT.function_lines(self.by_slot[name], "catalog_def"))))
        made = methods_written(whole, slots)
        parameters, (ranges, forms) = [], self.facts_of_call(o["fit"]["path"]) if o["fit"] else ({}, {})
        for s in o["signature"]:
            is_array, spec = plan.object_spec(o, s["name"])
            told = forms.get(s["name"])
            parameters.append(array_row(spec, told=told) if is_array else told_value(value_row(spec, ranges=ranges), told))
        maker, paths = o["fit"] or functions[0], [f["path"] for f in functions]
        words, unread = self.gradient_words(maker["path"]) if o["fit"] else ("", {})
        within, gradient = self.function_gradient(maker, words) if o["fit"] else ([], [])
        ruled = bool(o["fit"]) and self.has_rule(maker["path"], words)
        made_with = {s["name"] for s in o["signature"]}
        for m in o["kind"]["methods"]:  # (and what a method's function serves: "slope.at" of its own arguments, and what the object holds)
            named = {x["argument"]: "%s.%s" % (m["name"], x["name"]) for x in m["own"]}
            named.update((a, a if a in made_with else "%s.%s" % (m["name"], a)) for a in m["held"] if a not in named)
            said, lost = self.gradient_words(m["function"]["path"])
            unread = {**lost, **unread}  # (a method's function is no operation of its own: said here or nowhere)
            served, _ = self.function_gradient(m["function"], said)
            within = within + [named[a] for a in served if a in named and named[a] not in within]
            ruled = ruled or self.has_rule(m["function"]["path"], said)
        sorts = [capability_facts.answer_sort(x) for m in o["kind"]["methods"] for x in answers(m["function"])]
        nodes = [m["function"]["path"] for m in o["kind"]["methods"] if plan.in_session(m["function"])]
        stays, crossings, on, counts = self.transfers(paths, paths[:1])

        def said_of(f, outputs, stays=False, on=()):
            word = self.words.get(f["path"], {})
            return capability_facts.function_residency(f, outputs, stays, bool(word.get("process_state")), on, word.get("array_host", ""))
        # (what the object's own doc and its maker's tests say, else the first of its functions that states its work on the host)
        residency = capability_facts.object_residency(
            capability_facts.function_residency(
                dict(maker, doc=o["doc"]), [x for m in o["kind"]["methods"] for x in answers(m["function"])], stays, on=on),
            [("", said_of(maker, answers(maker)))] + [(m["name"], said_of(m["function"], answers(m["function"]))) for m in o["kind"]["methods"]])
        example, recipes = self.example_of(path, doc=o["doc"])
        # (a Session calls the function that makes it, by that function's path, and answers what the object would hold)
        session = {"operation": maker["path"], "returns": function_returns(maker, forms)} if o["fit"] and plan.in_session(maker) else None
        facts = Facts(kind="function", devices=maker["devices"], modes=maker["modes"], differentiable_in=within,
                      composable="node" if session else "no", stays_there=bool(on), resident_on=on, crossings=crossings, example=example, recipes=recipes,
                      verify=self.verify_of(*(("function", p) for p in paths)),
                      sparse=any(takes_sparse(a) for a in maker["arrays"]), batched=False, seeded=has_seed(maker["params"]),
                      capturable=bool(nodes), declared=bool(nodes) and all(map(capability_facts.node_declares, nodes)),
                      gradient_reason=self.gradient_reason(bool(within) or ruled, capability_facts.reason_of_answers(sorts), path),
                      residency=residency, counts=counts, takes=takes_words(maker["arrays"], maker["params"]), gives=frozenset(["object"]),
                      **self.backward(self.backs.get(maker["path"], ())), restrictions=gradient)
        calls = {m["name"]: (m["function"], m["own"], m["held"]) for m in o["kind"]["methods"]}
        calls.update({s["name"]: (s["function"], None, ()) for s in o["kind"]["statics"] if s["function"]})
        methods = [{"name": n, "signature": text, "doc": sentence(plan.body_doc(calls[n][0]["doc"])), **self.object_call(*calls[n])}
                   for n, text in made.items() if n in calls]
        taken = parameters + [dict(r, name="%s.%s" % (m["name"], r["name"])) for m in methods if calls[m["name"]][1] is not None
                              for r in m["parameters"] + [h for h in m.get("holds", ()) if h["name"] not in made_with]]
        return facts, entry_of(path, facts, o["doc"], "%s(%s)" % (o["name"], written(def_line(own, "__init__"), slots)), parameters,
                               [{"name": o["makes"], "kind": "object"}], methods=methods,
                               gradients=gradient_rows(taken, within, facts.gradient_reason),
                               since=self.words.get(path, {}).get("since"), session=session), unread

    def of_class(self, e):
        name, unwritten = e["name"], self.unwritten.get(e["name"])
        path, made, signature = self.class_path(e, e.get("py_def") or name), {}, ""
        if not unwritten:
            lines = [line for m in e["offered_methods"] for line in PT.slot_lines(e, m)]
            lines += [line for c in e["named_ctors"] for line in PT.ctor_slot_lines(c)]
            lines = flat(lines + PT.class_lines(e))
            slots = slots_of(lines)
            made = methods_written(lines, slots)
            signature = "%s(%s)" % (e.get("py_def") or name, written(def_line(lines, "__init__"), slots))
        methods = []
        for m in e["offered_methods"]:
            public = PT.def_name(m)
            if public in made and "%s.%s" % (name, public) not in self.excluded and all(x["name"] != public for x in methods):
                forms = self.forms_of_class("%s().%s" % (path, m["name"]))
                rows = [told_row(r, forms.get(r["name"])) for r in method_parameters(m, self.ranges.get("%s.%s" % (name, m["name"])))]
                returns = [told_row(r, forms.get("->" + r["name"]) or forms.get(EVERY_ANSWER)) for r in method_returns(m)]
                more = self.session_call(m["name"], rows, returns) if name == SESSION else {}
                methods.append({"name": public, "signature": made[public], "doc": sentence(m["doc"] or PT.METHOD_DOCS.get(public, "")),
                                "parameters": rows, "dimensions": dimensions_of(rows), "returns": returns, **more})
        within, gradient = self.class_gradient(e)
        reason = self.gradient_reason(bool(within or gradient), capability_facts.reason_of_class(e), path)
        if reason and name in self.class_reasons:  # (the core's own words, of a class that has no rule at all)
            gradient = ["Gradient: It runs forward only: %s" % self.class_reasons[name]]
        capturable = capability_facts.class_capturable(e)
        head = name + "."
        stays, crossings, on, counts = self.class_transfers(e)
        example, recipes = self.example_of(path, name, *(head + m["name"] for m in methods), doc=e["doc"])
        settings = e["params"] + [q for m in e["offered_methods"] for q in m["params"]]
        facts = Facts(kind="estimator", devices=e["devices"], modes=e["modes"], differentiable_in=within,
                      composable="member" if name in self.held else "no", stays_there=bool(on), resident_on=on, crossings=crossings, example=example,
                      recipes=recipes, verify=self.verify_of(("estimator", name)),
                      sparse=(e.get("sklearn_tags") or {}).get("input_tags.sparse") is True or any(
                          m.get("sparse") or any(map(takes_sparse, m["arrays"])) for m in e["methods"]),
                      batched=any(m.get("rows_independent") for m in e["methods"]), seeded=has_seed(settings),
                      capturable=capturable, declared=capturable and capability_facts.node_declares(name, True), gradient_reason=reason,
                      residency=capability_facts.class_residency(e, stays, on), counts=counts,
                      **self.backward({test for p, held in self.backs.items() if p.startswith(head) for test in held}),
                      takes=frozenset().union(*(takes_words(m["arrays"] + [dict(i, dtypes=[i["dtype"]] if i.get("dtype") else [])
                                                                          for i in m["inputs"]], m["params"]) for m in e["methods"]),
                                              takes_words([], e["params"])),
                      gives=frozenset().union(*(answers_words(method_answers(m)) - {"number"}
                                                for m in capability_facts.shown_methods(e))),
                      restrictions=gradient + ["%s: %s" % kv for kv in sorted((e.get("refused_methods") or {}).items())]
                      + (["Not offered in Python: %s" % unwritten] if unwritten else []))
        attributes = [row(name=a.get("py_name", a["name"]), shape=a.get("shape"), dtype=a.get("as") or a.get("dtype"), doc=a["doc"])
                      for a in e["offered_attributes"] if "%s.%s" % (name, a["name"]) not in self.excluded]
        taken = [dict(r, name="%s.%s" % (m["name"], r["name"])) for m in methods for r in m["parameters"] if "array" in r["kind"]]
        gradients = gradient_rows(taken, within, facts.gradient_reason)
        if name == SESSION:
            gradients += [{"argument": argument, **said} for argument, said in self.session_gradients.items()]
        # (its methods that take an X read what a fit found: but where the schema has scikit-learn's requires_fit False, a hasher, a Normalizer)
        fits = any(m["name"] in FIT_METHODS for m in e["methods"]) and (e.get("sklearn_tags") or {}).get("requires_fit") is not False
        forms = self.forms_of_class(path + "()")
        given = [told_row(value_row(p, ranges=self.ranges.get(name)), forms.get(p["name"])) for p in e["params"]]
        return facts, entry_of(path, facts, e["doc"], signature, given, [{"name": name, "kind": "estimator"}], methods=methods, gradients=gradients,
                               attributes=attributes, since=self.words.get(name, {}).get("since"), needs_fit=fits), None

    def session_call(self, method, rows, returns):
        """Writes the shapes that SESSION_TABLE states of a session's operation into the rows of its tensors and of its answers; {"tests":
        how many verify tests call it, "codes": its numbers in a captured program} (autograd/program_validate.mojo `SessionTests`). A tensor
        that the schema passes through to the admission as a number (its handle: gather's index) is called one."""
        codes, arrays, answers_of = self.session.get(method, ([], (), ()))
        for name, shape, _ in arrays:
            for r in rows:
                if r["name"] == name:
                    r.update(kind={"int": "tensor", "int|None": "tensor|None", "int|list": "tensor|tensors"}.get(r["kind"], r["kind"]))
                    r.update({"shape": shape, "rank": rank_of(shape)} if shape else {})
        for name, told in answers_of:
            for k, r in enumerate(returns):
                if r["name"] == name if name else k == 0:
                    r.update(told)
        return {"tests": self.session_tests.get(method, 0), **({"codes": codes} if codes else {})}

    def of_constructor(self, c, e):
        """A named constructor (BpeTokenizer.from_files) or a maker of another class (UNet makes a Sequential)."""
        path, lines = self.class_path(e, c["name"]), flat(PT.ctor_slot_lines(c) + PT.named_ctor_lines(c, e["name"], ""))
        example, recipes = self.example_of(path, c["name"], doc=c["doc"])
        # what it makes is an object of the class, with its rules; but where the table names it (a model of token ids)
        within, gradient = ([], []) if path in self.reasons else self.class_gradient(e)
        reason = self.gradient_reason(bool(within or gradient), capability_facts.reason_of_class(e), path,
                                      self.class_path(e, e.get("py_def") or e["name"]))
        capturable = capability_facts.class_capturable(e)
        stays, _, on, counts = self.class_transfers(e)
        facts = Facts(kind="estimator", devices=c["devices"] or e["devices"], modes=c["modes"] or e["modes"],
                      differentiable_in=within, composable="member" if {c["name"], e["name"]} & self.held else "no", stays_there=False,
                      crossings=[], example=example, recipes=recipes, verify=self.verify_of(("estimator", c["name"])), sparse=False,
                      batched=False, seeded=has_seed(c["params"]), capturable=capturable,
                      declared=capturable and capability_facts.node_declares(e["name"], True), gradient_reason=reason,
                      # (what it makes is an object of the class: the class's own answer; the constructor itself was not counted)
                      residency=capability_facts.class_residency(e, stays, on), resident_on=on, counts=counts, restrictions=gradient)
        signature = "%s(%s)" % (c["name"], written(def_line(lines, re.escape(c["ctor_name"])), slots_of(lines)))
        forms = self.forms_of_class(path + "()")
        given = [told_row(value_row(p, ranges=self.ranges.get(c["name"])), forms.get(p["name"])) for p in c["params"]]
        # (lane w1451: the table says of what it makes the form of its answers: "nn.FNO()", "->Sequential")
        made = told_row({"name": e["name"], "kind": "estimator"}, forms.get("->" + e["name"]))
        return facts, entry_of(path, facts, c["doc"], signature, given, [made], gradients=gradient_rows([], within, facts.gradient_reason),
                               since=self.words.get(c["name"], {}).get("since")), None


def class_block(lines, name):
    """The lines of `class <name>` in a rendered module, to the next line that is not the class's."""
    start = next((k for k, line in enumerate(lines) if re.match(r"class %s\(" % re.escape(name), line)), None)
    if start is None:
        raise CatalogError("the Python adapter's text has no class %s" % name)
    end = next((k for k in range(start + 1, len(lines)) if lines[k] and not lines[k].startswith(" ")), len(lines))
    return lines[start:end]


def takes_sparse(a):
    rule = a.get("sparse")
    return bool(a.get("sparse_dtype")) or (isinstance(rule, dict) and rule.get("rule", "refuse") != "refuse")


def has_seed(params):
    return any(p["name"] in gen_member_schema.SEED_PARAMS for p in params)


# ---- the entry

def row(**members):
    """A row of an entry's list: a member that its source does not state (a value's shape, an output's dtype) is left out."""
    return {k: v for k, v in members.items() if v is not None and v != ""}


#: the forms of a union parameter that hold no number: a range stated beside them is the number's
NO_NUMBER = ("none", "spelling", "estimator", "bool", "text")


def number_range(p):
    """The range of a schema parameter's number, in JSON Schema's words: {"minimum" or "exclusive_minimum", "maximum" or
    "exclusive_maximum"}, each where the core refuses a value past it. {} for none, and for a parameter of several number forms that
    state different ones, or beside an array, whose numbers the range may not hold for. An infinity is the word "inf"."""
    def stated(x):
        found = {}
        for key, name in (("min", "minimum"), ("max", "maximum")):
            bound = x.get(key)
            if isinstance(bound, dict) and "value" in bound:
                found[name if bound.get("inclusive") else "exclusive_" + name] = bound["value"]
        return found
    forms = [f for f in p.get("forms") or [] if isinstance(f, dict) and f.get("accept") not in NO_NUMBER]
    said = list(map(stated, forms if p.get("forms") else [p]))
    return said[0] if said and all(x == said[0] for x in said) else {}


def value_row(p, forced=(), item_of=None, ranges=None):
    """A named value: `kind` its kinds ("float|array|None"); `default` as JSON, "inf" or "nan" as that word, null for None; a
    required one has none; the range its number must lie in (`number_range`; `ranges`: by the parameter's name); `length` the count
    of numbers of a list that has a fixed one. A list of numbers that may be an array says its count, in any shape: the fixed one, or its own name
    with "_0". `item_of`: the one tuple argument of Python's that it is an item of."""
    required = bool(p.get("required")) or p["name"] in forced
    kind = p.get("value") or "value"
    if p.get("reading") == "tensor":  # (the schema's words for a session's tensor are those of the handle it travels as)
        kind = "|".join(dict.fromkeys({"int": "tensor", "list": "tensors"}.get(k, k) for k in kind.split("|")))
    out = row(name=p["name"], kind=kind, required=required)
    if not required:
        out["default"] = str(p["default_number"]) if p.get("has_default_number") else p.get("default")
    length = p.get("length")
    length = length if isinstance(length, int) and length > 0 else None
    out.update(row(doc=p.get("doc"), choices=list(p.get("choices") or []) or None, **(ranges or {}).get(p["name"], {}),
                   length=length, item_of=item_of))
    # (the core reads such an array by its count, a row or a column alike: core/member_schema.mojo `_matrix_refused`; of one whose axes it reads
    # too, "flat_matrix" or a word for its columns or its rank, the table has the shape)
    if (p.get("type") in ("numbers", "number_list", "int_list") and "array" in kind.split("|")
            and not ({"flat_matrix", "cols_word", "rank_word"} & (p.keys() | (p.get("pack") or {}).keys()))):
        out["shape"] = "[*%s]" % (length or p["name"] + "_0")
        out["rank"] = rank_of(out["shape"])
    return out


def shape_forms(shape):
    """The forms of a schema's shape, each its axes' symbols: "[n] or [n,k]" is [["n"], ["n", "k"]], "[...]" is [["..."]]."""
    return [[s.strip() for s in form.split(",") if s.strip()] for form in re.findall(r"\[([^\]]*)\]", shape or "")]


def shape_told(a):
    """The shape of an array as a caller is told it. The schema's own symbols say less where the core reads the rank at the call:
    "any_rank" is "[...]" (its "[n]" is the core's packing, and no length), and "fold_tail" folds the axes past the second into one."""
    if a.get("any_rank"):
        return "[...]"
    if a.get("fold_tail"):
        return "[%s,...]" % ",".join(shape_forms(a.get("shape"))[0][:2])
    return a.get("shape")


def rank_of(shape):
    """How many axes an array of a schema's shape has: a count, a list of counts, or "any"; None for a shape that is not stated."""
    forms = shape_forms(shape)
    if not forms:
        return None
    if any("..." in form or form[:1] and form[0].startswith("*") for form in forms):
        return "any"
    counts = list(dict.fromkeys(map(len, forms)))  # ("[1,d] or [d,1]" is a matrix either way)
    return counts[0] if len(counts) == 1 else counts


#: what a class's schema says of an array without a shape where no one shape can be said
SEVERAL = "one array or a list of them, each of its own shape"
MAPPED = "a mapping of names to arrays, each of its own shape"


def shape_of_rank(name, rank):
    """The shape of an array of which the schema states the count of axes alone (a count, or the least and the most): each axis a symbol of its
    own, "[value_0,value_1]", which binds no other array; None for any count."""
    least, most = (rank if isinstance(rank, (list, tuple)) else (rank, rank)) if rank not in (None, "any", "call") else (0, 8)
    if most - least > 3:
        return None
    word = re.sub(r"\W", "_", name)
    return " or ".join("[%s]" % ",".join("%s_%d" % (word, k) for k in range(count)) for count in range(least, most + 1))


def by_schema(r, spec):
    """The row of an array, or of an answer that can have axes, with what its schema row says in place of a shape: several arrays ("variadic"),
    a mapping ("named"), or a count of axes ("rank")."""
    if r.get("shape") or shape_stated(r):
        return r
    if spec.get("variadic") or spec.get("named"):
        return dict(r, undecided=MAPPED if spec.get("named") else SEVERAL)
    shape = shape_of_rank(r["name"], spec.get("rank"))
    return r if shape is None else dict(r, shape=shape, **({"rank": rank_of(shape)} if "required" in r else {}))


#: an axis that is a symbol alone: not a number ("2"), a formula ("n + 3") or a number of the call ("=horizon")
SYMBOL = re.compile(r"[A-Za-z_]\w*\Z")


def dimensions_of(rows):
    """THE AXES THAT MUST HAVE ONE LENGTH: {a symbol of the shapes: ["x.0", "y.0"]}, each an array's name and the axis, of every symbol
    that stands at two places. An axis behind "..." is counted from the end: "a.-1"; of "[*c]" and "[*m,d]" the count is "w.count" and the
    rows are "u.rows". (The items of a list of arrays may differ in length, so a list binds none.)"""
    places = {}
    for r in rows:
        if r.get("shape") and r["kind"] in ("array", "float|array", "tensor", "tensor|None"):
            form = max(shape_forms(r["shape"]), key=len, default=[])
            open_first = bool(form) and (form[0] == "..." or form[0].startswith("*"))
            for axis, symbol in enumerate(form):
                if axis == 0 and symbol.startswith("*") and SYMBOL.match(symbol[1:]):
                    places.setdefault(symbol[1:], []).append("%s.%s" % (r["name"], "count" if len(form) == 1 else "rows"))
                elif SYMBOL.match(symbol):
                    places.setdefault(symbol, []).append("%s.%d" % (r["name"], axis - len(form) if open_first else axis))
    return {symbol: held for symbol, held in places.items() if len(held) > 1}


#: why an argument of an operation that has a rule takes no gradient, when it holds real numbers: the rule serves others
UNSERVED = "unserved"
#: of a session's own operation: it reads the argument as a constant, or its answer is a step of it, so a backward ends there and is not refused
STOPS = "stops"


def argument_sort(r):
    """What a row of a parameter holds that a derivative could be asked in: "real"; "integer", an array of whole numbers; None for a
    text, an object and a setting that is a whole number or a word."""
    kinds = set(r["kind"].split("|"))
    if kinds & {"array", "arrays", "named arrays"}:
        dtypes = {d.upper() for d in (r.get("dtype") or "F32").split("|")}
        return "real" if dtypes & capability_facts.REAL_DTYPES else None if dtypes <= {"TEXT"} else "integer"
    return "real" if "float" in kinds else None


def gradient_rows(rows, within, reason, twice=()):
    """BY ARGUMENT, WHAT ITS DERIVATIVE IS: {"argument", "derivative": true, "order"} of one that a gradient reaches, order 2 where the
    derivative can itself be differentiated (`twice`), 1 where only the first is known to be; {"argument", "derivative": false,
    "reason"} of any other that holds real or whole numbers: "integer", the operation's own reason (its `gradient_reason`), or UNSERVED.
    `rows`: the parameters; a name of `within` that none of them has (an object's method's argument, "fit") comes last."""
    out = []
    for r in rows:
        sort = argument_sort(r)
        if r["name"] in within:
            out.append({"argument": r["name"], "derivative": True, "order": 2 if r["name"] in twice else 1})
        elif sort:
            out.append({"argument": r["name"], "derivative": False, "reason": "integer" if sort == "integer" else reason or UNSERVED})
    named = {r["argument"] for r in out}
    return out + [{"argument": name, "derivative": True, "order": 1} for name in within if name not in named]


def takes_words(arrays, params):
    """What the arguments of a call hold, of: program, integers, text, complex."""
    found = set()
    for a in arrays:
        dtypes = {d.upper() for d in a.get("dtypes") or ["F32"]}
        found |= {"complex"} if dtypes & {"C64", "C128"} else set()
        found |= {"text"} if "TEXT" in dtypes else set()
        found |= {"integers"} if dtypes <= capability_facts.INTEGER_DTYPES | {"LABELS"} else set()
    # (a program is taken in an optimize.UserObjective, which each parameter that takes one names)
    if any(p.get("reading") == "program" or ("estimator" in (p.get("value") or "") and "UserObjective" in (p.get("doc") or ""))
           for p in params):
        found.add("program")
    return frozenset(found)


def answers_words(outputs):
    """What an operation answers, of: number, array, integers, object, text."""
    found = set()
    for o in outputs:
        if o.get("kind") == "state" or o.get("kind_name"):
            found.add("object")
        elif capability_facts.answer_sort(o) == "text":
            found.add("text")
        elif o.get("kind") == "scalar":
            found.add("number")
        else:
            found |= {"array"} | ({"integers"} if capability_facts.answer_sort(o) == "integer" else set())
    return frozenset(found)


def method_answers(m):
    """What a method answers, as outputs; [] for its own object."""
    if m["outputs"] or m["output_form"] == "self":
        return m["outputs"] or []
    return [{"kind": "scalar" if m["output_form"] == "scalar" else "array", "dtype": m["output_dtype"], "positions": m["output_positions"]}]


def array_row(a, forced=(), item_of=None, told=None):
    """An array: `shape` in the schema's symbols ("[n,d]", "[...]" any), `rank` how many axes, `dtype` those taken without a cast, and
    `cast_from` those the library converts. One that is not required is left out or None. `told`: the shape CALL_TABLE states of it."""
    kind = ("array|arrays" if a.get("or_array") else "named arrays" if a.get("named") else "arrays") if a.get("list") else "array"
    shape = (told or {}).get("shape") or shape_told(a)
    number = a.get("or_number")  # (an array that also takes one number, an orbit's mu: a number's kind and default beside it)
    return row(name=a["name"], kind="float|array" if number else kind,
               required=not a.get("optional") or bool(a.get("none_positional")) or a["name"] in forced,
               default=a.get("number") if number else None, shape=shape, rank=rank_of(shape), shape_of=(told or {}).get("shape_of"),
               undecided=(told or {}).get("undecided"), must=(told or {}).get(TRUTH),
               dtype="|".join(a.get("dtypes") or []), cast_from="|".join(a.get("cast_from") or []), sparse=True if takes_sparse(a) else None,
               doc=a.get("doc"), item_of=item_of)


def told_row(r, told):
    """A row of a class's argument or answer with what CALL_TABLE states of its form, which goes before what its schema says."""
    if not told:
        return r
    formed = any(k in told for k in FORM_FACTS)  # (a truth alone leaves the schema's form)
    kept = {k: v for k, v in r.items() if not (formed and k in FORM_FACTS) and (k != "rank" or "shape" not in told)}
    return dict(kept, **told, **({"rank": rank_of(told["shape"])} if "shape" in told and "required" in r else {}))


def told_value(r, told):
    """`told_row` of a function's value that may be an array; a plain number has no form, whatever a line with stars says."""
    return told_row(r, told) if "array" in r["kind"].split("|") else r


def method_parameters(m, ranges=None):
    """What a method takes: its inputs (X, y, ..), its arrays, but those the object holds itself, and its values."""
    def rank(i):  # (a y of one output is given without its second axis)
        count = rank_of(i.get("shape"))
        return [1, 2] if count == 2 and i["name"] != "X" else count
    inputs = [row(name=i["name"], kind="array", required=not i["optional"], shape=i.get("shape"), rank=rank(i), dtype=i.get("dtype"),
                  sparse=True if i["name"] == "X" and takes_sparse(m) else None) for i in m["inputs"] if i["name"]]
    return inputs + [by_schema(array_row(a), a) for a in m["arrays"] if not a["held"]] + [value_row(p, ranges=ranges) for p in m["params"]]


def gradient_inputs(m):
    """What a rule of a method gives its gradient in: its input X, or, where it has none, the arrays of real numbers it must be given
    (a layer's x, a copula's points, the inputs of a program)."""
    inputs = [i["name"] for i in m["inputs"] if i["name"]]
    if "X" in inputs:
        return ["X"]
    return [n for n in inputs if n != "sample_weight"] + [
        a["name"] for a in m["arrays"] if not a["held"] and (not a["optional"] or a["variadic"]) and capability_facts.takes_real([a], [])]


def function_parameters(f, ranges=None, forms=None):
    """The values and arrays of the signature, in its order; what an adapter fills itself is none of them. `ranges`, `forms`: by name, what
    `Source.facts_of_call` says of them."""
    of = {a["name"]: a["python_tuple"]["param"] for a in list(f["arrays"]) + list(f["params"]) if isinstance(a.get("python_tuple"), dict)}
    of.update((n, name) for name, pair in (f.get("python_pair") or {}).items() for n in pair)
    arrays, params = {a["name"]: a for a in f["arrays"]}, {p["name"]: p for p in f["params"]}
    filled = {a["python_shards"]["counts"] for a in f["arrays"] if isinstance(a.get("python_shards"), dict)}
    if isinstance(f.get("python_kwargs_to"), dict):
        filled.add(f["python_kwargs_to"]["param"])
    forced, out = f.get("python_required") or (), []
    for s in f["signature"]:
        name = s["name"]
        if name in filled or arrays.get(name, {}).get("part_of"):
            continue
        if s["array"] and name in arrays:
            out.append(array_row(arrays[name], forced, of.get(name), (forms or {}).get(name)))
        elif name in params:
            out.append(told_value(value_row(params[name], forced, of.get(name), ranges), (forms or {}).get(name)))
    return out


def output_row(o, told=None):
    """An answer: `shape` in the parameters' symbols, each the length of the axis it names there; `rows` the length of its first axis
    where it is another ("m + 1": rfft's "n // 2 + 1"); `shape_of` the argument whose shape it has; `dtype_of` the one whose type. `told`:
    what CALL_TABLE states of its form, which then is all that is said of it (a session's tensor travels as an I64 handle: no type)."""
    told = told or {}
    kind = o.get("kind_name") or o.get("kind_word") or "array"
    return row(name=o["name"], kind=kind, shape=told.get("shape") or o.get("shape"), rows=None if told else o.get("bound"),
               shape_of=told.get("shape_of") or (None if told else o.get("shape_of")), rule=told.get("rule"), undecided=told.get("undecided"),
               dtype=None if kind == "tensor" else o.get("dtype"), dtype_of=o.get("dtype_follows"), sparse=True if o.get("sparse") else None,
               optional=True if o.get("conditional") or o.get("when") else None,  # (answered for some arguments only)
               doc=o.get("doc"))


def function_returns(f, forms=None):
    """Its answers; `forms` by "->" and the answer's name, and by "->*" for every answer that no line names (a law's estimates, whose names
    are the law's own parameters)."""
    forms = forms or {}
    return [output_row(o, forms.get("->" + o["name"]) or forms.get(EVERY_ANSWER)) for o in answers(f)]


def answers(f):
    """The outputs of a function that are its answer: not what the core cuts another by, nor what no language shows."""
    cuts = set(f.get("sizes_outputs") or ())
    return [o for o in f["outputs"]
            if o["name"] not in cuts and not (o.get("split_lengths") or o.get("layout_of") or o.get("python_hidden"))]


def method_returns(m):
    if m["outputs"]:
        rows = [(output_row(o), o) for o in m["outputs"]]
        # (a tensor of a session travels as its handle, whose own rank says nothing of it)
        return [by_schema(r, o) if has_axes(r) and r["kind"] not in ("tensor", "tensors") else r for r, o in rows]
    kind = {"self": "estimator", "scalar": "scalar"}.get(m["output_form"], "array")
    if not (m["output_form"] or m["output_shape"] or m["output_dtype"]):
        kind = "none"  # (close, reset, an optimizer's step: the schema states no answer of it)
    follows = kind == "array" and m.get("sparse_output") in ("csr", "same")  # (sparse where its X is)
    return [row(name="self" if kind == "estimator" else m["public"], kind=kind, shape=m["output_shape"], dtype=m["output_dtype"],
                sparse_of="X" if follows else None)]


def mapped(facts):
    """How a call of a function stands in a mapped Program (Program.vmap): "one_call" for all units, where its row declares it
    elementwise or batched; "once_a_unit", a call each; None for what no Program holds as a function's call."""
    if facts.composable != "node":
        return None
    return "one_call" if facts.batched or "elementwise" in facts.declares else "once_a_unit"


def entry_of(path, facts, doc, signature, parameters, returns, methods=None, attributes=None, gradients=(), since=None, session=None,
             needs_fit=False):
    """The answer of `describe`. (The index line's summary is the doc's first sentence: not said again.) `session`, of an object alone: the
    function a Session calls to make it, and what that answers. `needs_fit`, said of a class alone and where it is so: its methods that
    take an X are called of a fitted object."""
    entry = {"path": path, "kind": facts.kind, "doc": doc, "signature": signature, "parameters": parameters,
             "dimensions": dimensions_of(parameters), "returns": returns}
    if session is not None:
        entry["session"] = session
    if needs_fit:
        entry["needs_fit"] = True
    if methods is not None:
        entry["methods"] = methods
    if attributes is not None:
        entry["attributes"] = attributes
    entry.update(devices=list(facts.devices), modes=list(facts.modes), facets=facets_of(facts)[1],
                 differentiable_in=facts.differentiable_in, gradients=list(gradients), gradient_reason=facts.gradient_reason,
                 composable=facts.composable, vmap=mapped(facts),
                 restrictions=facts.restrictions, residency=facts.residency[0], residency_why=facts.residency[1] or None,
                 transfers=facts.transfers, resident_on=[capability_facts.VENDORS[v] for v in facts.resident_on], host_crossings=facts.crossings,
                 example=facts.example, recipes=facts.recipes, verify=facts.verify, since=since)
    return entry


# ---- the files

def tsv(*columns):
    return "\t".join(re.sub(r"\s+", " ", str(c)).strip() for c in columns) + "\n"


def one_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


#: the tables of `catalog.solvers` (src/catalog/solvers.mojo) and their columns
SOLVERS = {"solver_methods.tsv": ["path", "method", "needs", "takes", "best_for", "most", "why"],
           "solver_properties.tsv": ["name", "kind", "meaning"]}
SOLVER_KINDS = ("must", "structure", "wish")


def solver_problems(tables, known, methods):
    """What is wrong in the solvers' two tables ({a file: its rows, the header first}), a line each. `known`: the paths there are;
    `methods`: {a path: the words of its argument method=}."""
    out = []
    for name, columns in SOLVERS.items():
        out += ["%s: the columns are %s" % (name, " ".join(columns))] if tables[name][0] != columns else []
        out += ["%s: row %d has %d of the %d cells, or an empty one" % (name, k, len(r), len(columns))
                for k, r in enumerate(tables[name][1:], 1) if len(r) != len(columns) or not all(r)]
    if out:
        return out
    kinds = {r[0]: r[1] for r in tables["solver_properties.tsv"][1:]}
    out += ["solver_properties.tsv: %s: the kind is one of %s" % (n, ", ".join(SOLVER_KINDS)) for n, k in kinds.items() if k not in SOLVER_KINDS]
    for path, method, needs, takes, best, most, _ in tables["solver_methods.tsv"][1:]:
        who = "solver_methods.tsv: %s %s" % (path, method)
        out += ["%s: no operation has this path" % who] if path not in known else []
        out += ["%s: %s takes no such method" % (who, path)] if method != "-" and method not in methods.get(path, ()) else []
        out += ["%s: most is a count or -" % who] if most != "-" and not most.isdigit() else []
        for cell in (needs, takes, best):
            out += ["%s: no property is named %s" % (who, w) for w in cell.split(",") if w != "-" and w not in kinds]
        # (what it needs and every problem states as a `must` it has to take too, or nothing would ever fit it)
        out += ["%s: it needs %s and does not take it" % (who, w) for w in needs.split(",")
                if kinds.get(w) == "must" and w not in takes.split(",")]
    return out


def solver_files(source, known):
    """{the solvers' two tables, by their name in the catalog: their bytes}; {} for a tree that has neither."""
    home = source.repo / "src/core/schema"
    if not any((home / name).is_file() for name in SOLVERS):
        return {}
    files = {name: (home / name).read_bytes() for name in SOLVERS}
    tables = {name: [line.split("\t") for line in data.decode().split("\n") if line] for name, data in files.items()}
    methods = {f["path"]: set(p.get("choices") or ()) for f in source.functions for p in f["params"] if p["name"] == "method"}
    wrong = solver_problems(tables, known, methods)
    if wrong:
        raise CatalogError("; ".join(wrong))
    return files


def catalog_files(source):
    """({a file's path in the catalog: its bytes}, [what is worth saying])."""
    def made(operation):
        path, domain, make, given = operation
        facts, entry, unread = make(*given)
        if path in source.beside:
            entry["see_also"] = source.beside[path]
        if path.rsplit(".", 1)[-1] == PROGRAM_CLASS and source.evaluated:
            entry["program_operations"] = source.evaluated
        # (an object has a module and no path of its own; a class's words stand under its bare name)
        known_as = given[0].get("path") or (path if "same_name" in given[0] else given[0]["name"])
        stated = list(source.words.get(known_as, {}).get("keywords") or [])
        # (the functions a Session calls an object's makers and methods by are no operations of their own: the object's line has their paths,
        # so that a search, describe and validate find it by one: src/catalog/describe.mojo `row_known_as`)
        calls = [entry["session"]["operation"]] if "session" in entry else []
        stated += [p for p in dict.fromkeys(calls + [m["session"] for m in entry.get("methods", ()) if "session" in m])
                   if p in source.bodies]
        # (its rule says in no list which arguments it serves, and no verify test reads one's gradient: a gap of the source, counted)
        unlisted = not facts.differentiable_in and facts.gradient_reason is None
        return (path, facts.kind, domain, facets_of(facts)[0], one_json(entry).encode(), cut(sentence(entry["doc"])),
                keywords_of(path, entry["doc"], stated), unread, path if unlisted else None)
    operations = source.operations()
    shards, index, counts, lost, unlisted = {}, [], {"function": 0, "estimator": 0}, {}, []
    for path, kind, domain, facets, line, summary, words, unread, unnamed in fork_map.fork_map(made, operations):
        shard = shards.setdefault(domain, bytearray())
        index.append(tsv(path, kind, domain, facets, domain + ".jsonl", len(shard), len(line), summary, words))
        shard += line + b"\n"
        counts[kind] += 1
        for family, why in (unread or {}).items():
            lost.setdefault(family, []).append((path, why))
        unlisted += [unnamed] if unnamed else []
    notes = ["%s %s: the words of %d operations' gradients could not be read (the first, %s: %s)" % (UNREAD, family, len(of), *of[0])
             for family, of in sorted(lost.items())]
    if unlisted:
        notes.append("%d operations have a derivative rule and no argument named by it or by a verify test (differentiable unset): %s%s" % (
            len(unlisted), ", ".join(unlisted[:12]), ", ..." if len(unlisted) > 12 else ""))
    absent = sorted(set(source.beside) - {op[0] for op in operations})
    if absent:
        raise CatalogError("%s: no operation has the path %s" % (BESIDE_TABLE, ", ".join(absent)))
    known = {op[0] for op in operations} | {e["name"] for e in source.estimators}
    files = {"index.tsv": "".join(index).encode(),
             "facets.tsv": "".join(tsv(bit, name, meaning) for bit, name, meaning, _ in FACETS).encode()}
    files.update(("shards/%s.jsonl" % domain, bytes(data)) for domain, data in shards.items())
    recipes = [tsv("name", "title", "keywords", "path", "language", "operations")]
    for r in source.recipes:
        lost = [n for n in r["operations"] if n not in known and n.rsplit(".", 1)[0] not in known]
        notes += ["the recipe %s uses %s, no operation of the catalog" % (r["name"], ", ".join(lost))] if lost else []
        for p in r["files"]:
            path = "recipes/%s/%s" % (r["name"], p.name)
            files[path] = p.read_bytes()
            recipes.append(tsv(r["name"], r["title"], r["keywords"], path, LANGUAGE_OF[p.suffix], " ".join(r["operations"])))
    files["recipes.tsv"] = "".join(recipes).encode()
    files["shape_words.tsv"] = "".join(tsv(*line) for line in SHAPE_WORDS).encode()
    files.update(solver_files(source, known))
    version = source.manifest["package_version"]
    installed = {"format": FORMAT, "package": "mojolearn", "package_version": version, "development_build": ".dev" in version,
                 "schema_hash": source.manifest["schema_hash"], "abi_version": source.manifest["abi_version"],
                 "counts": {"operations": len(index), "functions": counts["function"], "estimators": counts["estimator"],
                            "domains": len(shards), "recipes": len(source.recipes)},
                 "generated_from_commit": source.commit, "documentation_version": version}
    files["installed.json"] = (json.dumps(installed, indent=1) + "\n").encode()
    return files, notes


# ---- what the entries state of their shapes, counted

def shape_stated(r):
    """Whether a row of an array says its shape, or why none can be said: "[...]", any shape at all, says neither."""
    return bool(r.get("rule") or r.get("shape_of") or r.get("undecided") or r.get("rows") or r.get(TRUTH)) or any(
        form != ["..."] for form in shape_forms(r.get("shape")))


#: the class words of an answer that has no axes: one number, or an object. Every other word is counted ("array", "data": an array the entry
#: sizes, "tensor", "tensors", and one that a later schema adds), for a list of the words with axes overlooked "data", most answers there are
NO_AXES = ("scalar", "int", "bool", "none", "self", "state", "estimator", "object")


def has_axes(r):
    """Whether a row of an answer can carry extents. (An object that is called by its class's name, "BpeTokenizer", has none.)"""
    return r["kind"] not in NO_AXES and not r["kind"][:1].isupper()


def facts_state(entry):
    """(what an operation states of its arrays' shapes: "complete", "partial", "unknown", or "none" of one that has no array; [the call and the
    array whose shape nothing states]). An argument of any shape is stated where a rule, or an answer of its shape, says how it is taken. (A
    fitted attribute is not counted: the schema states the shape of each, or "scalar".)"""
    arrays, silent = 0, []
    calls = [(entry, "")] + [(m, m["name"] + ".") for m in entry.get("methods") or ()]
    if entry.get("session"):  # (what a Session has of the function that makes an object: the object's own answer is the object)
        calls[0] = (dict(entry, returns=list(entry.get("returns") or ()) + list(entry["session"]["returns"])), "")
    for call, who in calls:
        answers_of = [r for r in call.get("returns") or () if has_axes(r)]
        ruled, followed = any(r.get("rule") for r in answers_of), {r.get("shape_of") for r in answers_of}
        rows = [(r["name"], shape_stated(r) or ruled or r["name"] in followed) for r in call.get("parameters") or ()
                if set(r["kind"].split("|")) & {"array", "arrays", "named arrays", "tensor", "tensors"}]
        # (a text that an operation answers, its status in words, has no axes)
        rows += [("->" + r["name"], shape_stated(r) or r.get("dtype") == "TEXT") for r in answers_of]
        arrays += len(rows)
        silent += [who + name for name, stated in rows if not stated]
    return "none" if not arrays else "complete" if not silent else "unknown" if len(silent) == arrays else "partial", silent


FACT_STATES = ("complete", "partial", "unknown", "none")


def facts_table(files):
    """(a line a domain, the largest first, and one of all: the counts of FACT_STATES; the table's text: path, state, the silent arrays)."""
    counts, lines = {}, []
    for name in sorted(files):
        if name.startswith("shards/"):
            for line in files[name].decode().split("\n")[:-1]:
                entry = json.loads(line)
                state, silent = facts_state(entry)
                held = counts.setdefault(name[len("shards/"):-len(".jsonl")], dict.fromkeys(FACT_STATES, 0))
                held[state] += 1
                if silent:
                    lines.append(tsv(entry["path"], state, " ".join(silent)))
    total = {state: sum(held[state] for held in counts.values()) for state in FACT_STATES}
    order = sorted(counts, key=lambda d: (-sum(counts[d].values()), d))
    said = ["%s: %s" % (d, ", ".join("%d %s" % (held[s], s) for s in FACT_STATES)) for d, held in [(d, counts[d]) for d in order] + [("all", total)]]
    return said, "".join(lines)


def packed_size(files):
    """About what a package gains by `files`: the sum of their compressed sizes, as a wheel holds them (a thread a core: zlib releases
    the interpreter's lock)."""
    with ThreadPoolExecutor() as pool:
        return sum(pool.map(lambda data: len(zlib.compress(data, 6)), files.values()))


def over_budget(files):
    """What of the catalog is past its budget (INDEX_BUDGET, PACKED_BUDGET), a line each."""
    sizes = (("the index", len(files["index.tsv"]), INDEX_BUDGET), ("the catalog, compressed,", packed_size(files), PACKED_BUDGET))
    return ["%s is %d bytes, over its budget of %d" % row for row in sizes if row[1] > row[2]]


def on_disk(root):
    """The files under `root` that are this generator's."""
    found = [root / name for name in OWN if (root / name).is_file()]
    found += [p for name in OWN_DIRS if (root / name).is_dir() for p in (root / name).rglob("*") if p.is_file()]
    return {p.relative_to(root).as_posix(): p for p in found}


def write(files, root):
    """Writes the catalog into `root`; a file of this generator's that it no longer writes is removed, another's never touched."""
    for name, path in on_disk(root).items():
        if name not in files:
            path.unlink()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def without_commit(data):
    """installed.json without the commit it was written at: another commit with the same sources is no difference."""
    try:
        return {k: v for k, v in json.loads(data).items() if k != "generated_from_commit"}
    except (ValueError, AttributeError):
        return data


def differences(files, root):
    """What of `root`'s catalog is not `files`, a line each."""
    held, out = on_disk(root), []
    for name in sorted(set(files) | set(held)):
        if name not in held:
            out.append("%s is missing" % name)
        elif name not in files:
            out.append("%s is no longer written" % name)
        else:
            read = without_commit if name == "installed.json" else bytes
            if read(held[name].read_bytes()) != read(files[name]):
                out.append("%s differs" % name)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path, metavar="DIR", help="write the catalog into DIR")
    what.add_argument("--check", type=Path, metavar="DIR", help="compare DIR's catalog with what would be written")
    what.add_argument("--facts", type=Path, metavar="FILE", help="count the operations that state their shapes, and write those that do not into FILE")
    ap.add_argument("--commit", help="the commit the sources are of (default: this checkout's HEAD)")
    args = ap.parse_args(argv)
    try:
        files, notes = catalog_files(Source(commit=args.commit))
    except CatalogError as why:
        print("gen_catalog: %s" % why)
        return 1
    for note in notes:
        print("gen_catalog: note: %s" % note)
    if any(note.startswith(UNREAD) for note in notes):
        print("gen_catalog: a family's words could not be read (tools/ops/rule_readers.py): nothing is written")
        return 1
    if args.facts:
        said, table = facts_table(files)
        args.facts.write_text(table)
        for line in said:
            print("gen_catalog: shapes stated: %s" % line)
        return 0
    if args.check:
        wrong = differences(files, args.check)
        for line in wrong:
            print("CATALOG %s" % line)
        print("gen_catalog: %d files of %s differ (python3 tools/ops/gen_catalog.py --out %s)" % (len(wrong), args.check, args.check)
              if wrong else "gen_catalog: %s is current" % args.check)
        return 1 if wrong else 0
    past = over_budget(files)
    for line in past:
        print("gen_catalog: %s: nothing is written (the budgets' note in this file)" % line)
    if past:
        return 1
    write(files, args.out)
    print("gen_catalog: %s: %d files, %d bytes (about %d compressed), the index %d" % (
        args.out, len(files), sum(map(len, files.values())), packed_size(files), len(files["index.tsv"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
