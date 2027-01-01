# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NATIVE COMMAND LINE'S TABLE, FROM THE MANIFEST: src/cli/commands_generated.mojo, the one generated file of the
executable `mojolearn` (src/cli/: a generic dispatcher over the C interface; it names no command).

ONE COMMAND TABLE, NOT TWO. Which commands exist, the core function each runs, its options and their flags are the
tables python_template.main_py writes into `python -m mojolearn` (SPECS, COMMANDS, SELECTORS, FLAGS, CV_OPTIONS). This
module reads those very assignments out of that rendered module (`python_tables`: the literals, by the Python parser),
so a command added there is a command here with no edit, and the two command lines cannot list different ones. What it
adds comes from the manifest: each option's documentation, the form of the answer, whether the function runs on the
CPU only, the coverage columns, the C interface version and the schema hash. The commands only the Python package has
(they inspect a Python installation) are read the same way from the module that runs them, python_capi/
mojolearn_diagnostics.py: OWN_COMMANDS and the help its parser gives each; the native program says who runs them.

THE ROWS (tab-separated; src/cli/cli_table.mojo reads them, its note repeats the columns):
  C  words  selector  nargs  action  target  form  field  host  say  summary
     words     what the user types ("env", "conformance export", "--cite")
     selector  the flag that picks this row among the rows of the same words ("" the default one); nargs how many
               values after it are this row's first positional ones
     action    function | coverage | estimator | python (not run here)
     target    the function's path; the coverage columns; Estimator.method; the line that runs a python command
     form      json (the answer is a JSON document) | text (printed as it is)
     field     the RESULT field that holds the answer
     host      1: the CPU library serves the command (every device the function lists is the CPU, or it is one of
               FILE_ANSWERS)
     say       a line printed after a command that ended with 0
  P  name  kind  place  flag  fallback  doc      (the options of the C row above, in their order)
     kind      int | bool | str | yesno (--name true, --no-name false) | pair (one flag, two values: the names joined
               by a comma)
     place     0 an option, 1 a required positional, 2 a positional that may be left out
     fallback  the command's own default, "" none (the core applies its own)

Called by tools/ops/gen_adapters.py like a language template (`--lang cli`). Serial by nature: one small file.
"""
import ast
import json
from pathlib import Path

from . import plan, python_template, rust_template

LANG = "cli"
OUT = "src/cli/commands_generated.mojo"
PROGRAM = "mojolearn"
#: the assignments of `python -m mojolearn` this reads
PYTHON_TABLES = ("SPECS", "COMMANDS", "SELECTORS", "FLAGS", "CV_OPTIONS")
#: the words of src/capi/mojolearn_core.h the dispatcher names: (its word, the header's #define)
HEADER_WORDS = (("CLI_VALUE_INT", "MOJOLEARN_VALUE_INT"), ("CLI_VALUE_BOOL", "MOJOLEARN_VALUE_BOOL"),
                ("CLI_VALUE_TEXT", "MOJOLEARN_VALUE_TEXT"), ("CLI_DTYPE_F64", "MOJOLEARN_DTYPE_F64"),
                ("CLI_DTYPE_I64", "MOJOLEARN_DTYPE_I64"), ("CLI_DTYPE_U8", "MOJOLEARN_DTYPE_U8"),
                ("CLI_DTYPE_TEXT", "MOJOLEARN_DTYPE_TEXT"), ("CLI_NOTICED", "MOJOLEARN_NOTICED"))
#: the functions that answer from the package's catalog files alone, whatever library is loaded: their command takes the
#: CPU library, so it neither looks for a GPU nor needs a GPU library unpacked (catalog.installed says which library is
#: loaded, so it is not one of them)
FILE_ANSWERS = ("catalog.search", "catalog.describe", "catalog.example", "catalog.portability", "catalog.solvers")
COORDINATOR = ("cross-vendor coordinator", "Coordinator", "run")
#: the module of the commands only the Python package has, beside the package so that it runs when the package cannot load
DIAGNOSTICS = Path(__file__).resolve().parents[3] / "python_capi" / "mojolearn_diagnostics.py"


class CliTableError(ValueError):
    pass


def python_tables(plans):
    """{name: value} of PYTHON_TABLES as python_template.main_py writes them; refused by name when one is gone."""
    found = {}
    for node in ast.parse(python_template.main_py(plans)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in PYTHON_TABLES:
            found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = [n for n in PYTHON_TABLES if n not in found]
    if missing:
        raise CliTableError("cli_template: python -m mojolearn assigns no %s (python_template.main_py): the native "
                            "command line reads its table there" % ", ".join(missing))
    return found


def one_line(text):
    return " ".join(str(text or "").split())


def first_sentence(text):
    text = one_line(text)
    end = text.find(". ")
    return text if end < 0 else text[:end + 1]


def row(*cells):
    cells = [str(c) for c in cells]
    for c in cells:
        if "\t" in c or "\n" in c:
            raise CliTableError("cli_template: a tab or a line break inside a cell: %r" % c)
    return "\t".join(cells)


def param_rows(path, spec, flags, docs):
    """The P rows of one function: SPECS' (name, kind, positional) with the flag `python -m mojolearn` gives it."""
    rows = []
    for name, kind, positional in spec:
        if name == "challenge_from_b":
            continue  # (--challenge-from A B fills both)
        kind = {"bool|None": "yesno"}.get(kind, kind)  # (`python -m mojolearn`: true, false or not given)
        if kind not in ("int", "bool", "str", "yesno"):
            raise CliTableError("cli_template: the option %s of %s has the kind %r, which the native command line does "
                                "not read (src/cli/cli_args.mojo)" % (name, path, kind))
        flag = flags.get(name, "--json-out" if name == "out" and path == "verification.lanes"
                         else "--" + name.replace("_", "-"))
        doc = one_line(docs.get(name))
        if name == "challenge_from_a":
            rows.append(row("P", "challenge_from_a,challenge_from_b", "pair", 0, flag, "", doc))
        elif positional:
            # `verify --show-paths [LANES]`: the one positional that may be left out
            rows.append(row("P", name, kind, 2 if path == "verification.show_paths" else 1, "", "", doc))
        else:
            rows.append(row("P", name, kind, 0, flag, "", doc))
    return rows


def function_rows(words, selector, nargs, path, tables, functions, say=""):
    f = functions[path]
    outputs = [o for o in f.get("outputs") or [] if o.get("name")]
    if len(outputs) != 1:
        raise CliTableError("cli_template: the command %r runs %s, which answers %d outputs: a command prints one"
                            % (words, path, len(outputs)))
    form = "json" if dict(f.get("text_outputs") or []).get(outputs[0]["name"]) == "json" else "text"
    host = int(path in FILE_ANSWERS or list(f.get("devices") or []) == ["cpu"])
    docs = {p["name"]: p.get("doc") for p in f.get("params") or []}
    return [row("C", words, selector, nargs, "function", path, form, outputs[0]["name"], host, say,
                first_sentence(f.get("doc")))] + param_rows(path, tables["SPECS"].get(path, []), tables["FLAGS"], docs)


def coverage_columns(verify):
    """The coverage columns (plan.build_plans "verify") in name order, as the target cell: name=text, name=flag (an
    int64 read as a bool) or name=code:<word 0>|<word 1>.. (the kind)."""
    kinds = [word for word, _code in sorted(verify["kinds"].items(), key=lambda kv: kv[1])]
    if [verify["kinds"][w] for w in kinds] != list(range(len(kinds))):
        raise CliTableError("cli_template: the manifest's verify kinds are not numbered from 0")
    cells = []
    for name, kind in sorted(verify["coverage"]):
        form = "code:" + "|".join(kinds) if name == "kind" else ("flag" if kind == "int64" else "text")
        cells.append("%s=%s" % (name, form))
    return ";".join(cells)


def coordinator_rows(tables, plans):
    words, estimator, method = COORDINATOR
    e = next((e for e in plans["estimators"] if e.get("name") == estimator), None)
    if e is None:
        return []
    params = {p["name"]: p for p in e.get("params") or []}
    rows = [row("C", words, "", 0, "estimator", "%s.%s" % (estimator, method), "text", "", 0,
                "AGREED on {rows:step} steps across {workers} workers", first_sentence(e.get("doc")))]
    named = [(flag, name) for flag, name in tables["CV_OPTIONS"].items()] + [("--chained", "chained")]
    for flag, name in named:
        p = params.get(name)
        if p is None:
            raise CliTableError("cli_template: the option %s names no parameter %s of %s" % (flag, name, estimator))
        kind = p.get("value", "").split("|")[0]
        kind = kind if kind in ("int", "bool") else "str"
        rows.append(row("P", name, kind, 0, flag, p.get("command_default", ""), one_line(p.get("doc"))))
    return rows


def python_only_rows():
    """The commands of DIAGNOSTICS (its OWN_COMMANDS), each with the help its parser states (`add_parser(word, help=)`)."""
    tree = ast.parse(DIAGNOSTICS.read_text())
    words = next((ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and [getattr(t, "id", "") for t in n.targets] == ["OWN_COMMANDS"]), None)
    if not words:
        raise CliTableError("cli_template: %s assigns no OWN_COMMANDS" % DIAGNOSTICS.name)
    helps = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_parser" and n.args:
            helps[ast.literal_eval(n.args[0])] = next((ast.literal_eval(k.value) for k in n.keywords if k.arg == "help"), "")
    rows = []
    for word in words:
        if not helps.get(word):
            raise CliTableError("cli_template: %s gives the command %s no help" % (DIAGNOSTICS.name, word))
        line = "python -m %s %s" % (DIAGNOSTICS.stem, word)
        rows.append(row("C", word, "", 0, "python", line, "text", "", 0, "",
                        "In the Python package only (%s): %s." % (line, one_line(helps[word]))))
    return rows


def rows_of(plans):
    """Every row, in the order the dispatcher reads them: the verify command's rows first, its coverage and selectors
    before its default (the first row whose flag is given wins, as in `python -m mojolearn`)."""
    tables = python_tables(plans)
    functions = {f["path"]: f for f in plans["functions"]}
    rows = []
    if "verification.lanes" in tables["SPECS"]:
        if plans["verify"]:
            rows.append(row("C", "verify", "--coverage", 0, "coverage", coverage_columns(plans["verify"]), "text", "", 0,
                            "", "Which estimators and functions the verify covers, and why not."))
        for flag, path, nargs in tables["SELECTORS"]:
            rows += function_rows("verify", flag, nargs, path, tables, functions)
        rows += function_rows("verify", "", 0, "verification.lanes", tables, functions,
                              "To cite this run: %s --cite" % PROGRAM)
    for words, path in tables["COMMANDS"].items():
        rows += function_rows(words, "", 0, path, tables, functions)
    if "cite" in functions:
        rows += function_rows("--cite", "", 0, "cite", tables, functions)
    return rows + coordinator_rows(tables, plans) + python_only_rows()


def header_words():
    """[(word, value, #define)] of HEADER_WORDS, by the one header reader (rust_template.parse_header)."""
    defines = {name: (form, value) for form, name, value, _doc in rust_template.parse_header(rust_template.CORE_H)[1]}
    out = []
    for word, define in HEADER_WORDS:
        form, value = defines.get(define, (None, None))
        if form != "int":
            raise CliTableError("cli_template: %s is no integer #define of src/capi/mojolearn_core.h" % define)
        out.append((word, value, define))
    return out


def commands_mojo(plans, manifest):
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang cli from capi/mojolearn_api.json and capi/mojolearn_core.h; do "
           "not edit.",
           '"""The command table of the native command line (src/cli/), read by cli/cli_table.mojo, whose note names the',
           "columns, and the words of the C interface it was made for. Imports nothing.",
           'Regenerate with python3 tools/ops/gen_adapters.py --lang cli."""',
           "",
           "comptime CLI_ABI_VERSION = %d" % manifest["abi_version"],
           "comptime CLI_SCHEMA_HASH = %d" % manifest["schema_hash"]]
    out += ["comptime %s = %d  # %s" % w for w in header_words()]
    out += ["", "", "def cli_rows() -> List[String]:",
            '    """The rows, tab-separated. Once per run of the program."""',
            "    var rows: List[String] = ["]
    # (a JSON string literal without \u escapes is a Mojo string literal: \t, \" and \\ only)
    out += ["        %s," % json.dumps(r, ensure_ascii=False) for r in rows_of(plans)]
    return "\n".join(out + ["    ]", "    return rows^", ""])


def render(manifest, conformance, function_conformance=None):
    plan.manifest_facts_check(manifest)
    return {OUT: commands_mojo(plan.build_plans(manifest, conformance, function_conformance), manifest)}
