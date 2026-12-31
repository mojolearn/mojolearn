# SPDX-License-Identifier: Apache-2.0
"""A LANGUAGE'S VIEW OF ONE PUBLIC OPERATION: the shared part (docs/plans/OPEN_WORK_0.9.2.md, "Language-neutral").

The catalog holds what is true of an operation in every language once. What differs by language (how it is imported,
made and called, what comes back, how a refusal reaches the caller, who frees what) is written as data to
catalog/languages/<language>/ by tools/ops/gen_catalog_languages.py, in two parts that repeat nothing:

    language.json      what holds for every operation of the language, once (WORDS)
    <domain>.jsonl     a line an operation: the forms spelled for it alone (`line`, LINE_FIELDS). Its parameters, defaults,
                       shapes and docs are the shared entry's; what is not said is the language's (`program`)

Each <language>_template.py (C: tools/ops/gen_core_header.py) has for it the words `VIEW` (WORDS) and two functions:

    view_entries(plans) -> [entry]     what this language's binding offers, by the template's own offer rules
    describe_view(entry) -> view       that operation's view (VIEW_FIELDS); None when the template's writer leaves the
                                       operation out of the binding (the generated file's LEFT line says why)

A view never spells a declaration a second time. `describe_view` runs the template's own writer of the operation (the
function that writes the binding's text) and reads the declaration out of what it wrote (`heads`), as mojo_template.py's
`identifiers` reads names off its def lines; where the binding is a runtime call with no declaration (R's and MATLAB's
methods), it reads the plan's positional order that the template hands the runtime (`call_arguments`). When a binding's
spelling changes, its view changes with it.

This module holds what the ten languages share: the entries, reading a declaration, the call a declaration allows, the
words of an answer, and putting a view together. It writes no language's syntax: each template hands its own words.
"""
import re

from adapter_templates import plan

#: WHAT HOLDS FOR EVERY OPERATION OF A LANGUAGE, all always present: a template's `VIEW`, written to language.json with the
#: LANGUAGES row's own (gen_catalog_languages.py). "%s" in the last four is the text they are about
WORDS = {
    "import": (str, "the line that makes a function usable, and an estimator whose own line names none ('' for none)"),
    "arrays": (dict, "{ARRAY_KINDS: what this language gives there}, of the kinds it has"),
    "settings": (str, "how an optional parameter is given, when a model is made and in a call, and how its name is spelled"),
    "answers": (str, "how one output and several come back"),
    "errors": (str, "how a refusal reaches the caller, and its stable identifier"),
    "lifetime": (str, "who frees a model, and how; what it keeps"),
    "function_lifetime": (str, "who frees what a function takes and answers"),
    "comment": (str, "a line comment"),
    "make": (str, "the statement a construction is, with the check that follows it where the language needs one"),
    "run": (str, "a call as a statement"),
    "keep": (str, "a call whose answer is kept"),
}
ARRAY_KINDS = ("dense", "sparse", "table", "text", "absent")
#: THE FIELDS OF A VIEW, all always present
VIEW_FIELDS = {
    "path": (str, "the operation's path in the catalog"),
    "kind": (str, "'estimator', 'function', or 'object': a class made by one call (interpolate.CubicSpline)"),
    "import": (str, "the line that makes the name below usable"),
    "construct": (str, "the statement that makes the model or the object; of a function, the one its call needs before it, "
                       "else ''"),
    "calls": (dict, "{a method's name, or 'call' for a function: the call with its required arguments}"),
    "run": (str, "the method an example runs first, '' for none"),
    "keep": (str, "the method whose answer an example keeps ('call' for a function), '' for none"),
    "renamed": (dict, "{the catalog's parameter name: its name here}, of those the language's rule (WORDS \"settings\") does "
                      "not give"),
    "limitations": (list, "what of this operation the language does not offer, and why"),
    "signatures": (dict, "{the calls' names, and 'construct': the whole declaration}: the language's page alone shows it"),
    "returns": (dict, "{the calls' names: what the call answers}: the language's page alone shows it"),
}
#: the fields of an operation's line, in its order; one that is empty, or that `program` finds without it, is not written
LINE_FIELDS = ("import", "construct", "calls", "run", "keep", "renamed", "limitations")
#: the methods an example fits with, and the ones it answers with (the first the class has)
FIT_METHODS = ("fit", "run")
ANSWER_METHODS = ("predict", "transform", "forecast", "fit_predict", "fit_transform", "split", "search", "sample",
                  "forward", "step")


# ---- the operations and their paths --------------------------------------------------------------------------------


def operation_path(e, classes):
    """The catalog path of an estimator plan, as tools/ops/gen_catalog.py writes it: its first public module and its public
    name (`cluster.KMeans`); a constructor of another class ("BpeTokenizer.from_files", UNet, which makes a Sequential) is in
    that class's module. `classes`: {name: plan} of them all."""
    of = classes.get(e["constructs"][0], e) if e["constructs"] else e
    return ".".join(list(of.get("modules") or [])[:1] + [e.get("python_def") or e["name"]])


def domain(path):
    """The file of a path's view: its first part, or `mojolearn` for the package's own names (gen_catalog.py's rule)."""
    return "mojolearn" if "." not in path or path[0].isupper() else path.split(".")[0]


def object_rows(functions):
    """plan.objects of a language's offered `functions` that are operations of their own: CubicSpline(x, y), a class made by
    one call, whose methods are calls of functions with what it holds (a function that answers its object is a function)."""
    return [o for o in plan.objects(functions) if not o["same_name"]]


def entries(plans, estimators, functions, left, bodies=None, objects=()):
    """[entry] of what a language offers, in the manifest's order (the estimators, the functions, then the `objects`:
    `object_rows`; an object's entry has "class", the row whose methods it has). `estimators` and
    `functions`: the template's offered plans by core name and by path; `left`: its [(name, None or part, reason)];
    `bodies`: the functions the language has as a class's method only (plan.method_bodies): no operation of their own. An
    entry: {"kind", "path", "plan", "left": [(part, reason)], "plans" (`plans`: `subset`)}."""
    classes = {e["name"]: e for e in plans["estimators"]}
    parts = {}
    for name, part, reason in left:
        if part is not None:
            parts.setdefault(name, []).append((str(part), str(reason)))
    out = []
    for e in plans["estimators"]:
        offered = estimators.get(e["name"])
        if offered is None:
            continue
        out.append({"kind": "estimator", "path": operation_path(e, classes), "plan": offered,
                    "left": parts.get(e["name"], []), "plans": plans})
    for f in plans["functions"]:
        offered = functions.get(f["path"])
        if offered is not None and f["path"] not in (bodies or ()):
            out.append({"kind": "function", "path": f["path"], "plan": offered, "left": parts.get(f["path"], []),
                        "plans": plans})
    kinds = {(o["module"], o["name"]): o for o in objects}
    out += [{"kind": "object", "path": "%s.%s" % (o["module"], o["name"]), "plan": o, "left": [], "plans": plans,
             "class": kinds.get((o["module"], o["makes"]), o)} for o in objects]
    return out


def subset(entry):
    """The plans of a named constructor's entry alone: its class and itself, no function. A template that writes the
    constructor inside its whole-file writer is run on these two, so that text too is the writer's own."""
    keep = {entry["plan"]["name"], entry["plan"]["constructs"][0]}
    return dict(entry["plans"], functions=[], constants=[],
                estimators=[e for e in entry["plans"]["estimators"] if e["name"] in keep])


def shown_methods(e, methods=None):
    """[(the method's name in the catalog, its plan)] of an offered estimator's public methods, a name used once: a second
    core method of one public name (Conv2d's forward_tensor beside forward) goes by its core name."""
    out, seen = [], set()
    for m in e["offered_methods"] if methods is None else methods:
        if m["hidden"] or m["calls_functions"] or m.get("python_idiom"):
            continue
        name = m["name"] if m["public_taken"] or m["public"] in seen else m["public"]
        if name not in seen:
            seen.add(name)
            out.append((name, m))
    return out


# ---- reading a declaration -----------------------------------------------------------------------------------------


def closing(text, at, quotes='"', angle=False):
    """The index in `text` of the bracket that closes the one opened just before `at` (strings between `quotes` skipped;
    `angle`: < and > are brackets too, the > of -> not), or -1."""
    opening, ending = "([{" + ("<" if angle else ""), ")]}" + (">" if angle else "")
    depth, quoted, k = 1, None, at
    while k < len(text):
        ch = text[k]
        if quoted:
            if ch == "\\":
                k += 1
            elif ch == quoted:
                quoted = None
        elif ch in quotes:
            quoted = ch
        elif ch in opening:
            depth += 1
        elif ch in ending and not (ch == ">" and text[k - 1] in "-="):
            depth -= 1
            if depth == 0:
                return k
        k += 1
    return -1


def split(text, quotes='"', angle=False, marks=","):
    """`text` cut at its top-level `marks` (none inside a bracket or a string), each piece stripped, empty ones out."""
    out, start, k, quoted = [], 0, 0, None
    while k < len(text):
        ch = text[k]
        if quoted:
            if ch == "\\":
                k += 1
            elif ch == quoted:
                quoted = None
        elif ch in quotes:
            quoted = ch
        elif ch in "([{" or (angle and ch == "<"):
            end = closing(text, k + 1, quotes, angle)
            if end < 0:
                break
            k = end
        elif ch in marks:
            out.append(text[start:k].strip())
            start = k + 1
        k += 1
    out.append(text[start:].strip())
    return [piece for piece in out if piece]


def heads(lines, pattern, quotes='"', angle=False):
    """THE DECLARATIONS a template wrote: for each match of `pattern` (a regular expression that ends at the "(" opening
    the argument list) in `lines`: {"match", "arguments": the text between that "(" and the ")" closing it, "after": the
    rest of that line}."""
    text = "\n".join(lines) if isinstance(lines, (list, tuple)) else lines
    out = []
    for hit in re.finditer(pattern, text, re.M):
        end = closing(text, hit.end(), quotes, angle)
        if end < 0:
            continue
        stop = text.find("\n", end)
        out.append({"match": hit, "arguments": " ".join(text[hit.end():end].split()),
                    "after": text[end + 1:stop if stop >= 0 else len(text)].strip()})
    return out


def block(text, opening, ending):
    """The part of a writer's `text` from the line that begins with `opening` to `ending` ("" when there is none)."""
    at = 0 if text.startswith(opening) else text.find("\n" + opening) + 1
    if at == 0 and not text.startswith(opening):
        return ""
    end = text.find(ending, at + len(opening))
    return text[at:end if end >= 0 else len(text)]


class NoDeclaration(Exception):
    """The template wrote no declaration where its view looks for one: the writer's form changed. The generation stops
    naming the operation; a view is never made up. (No ValueError: that is how some writers say they leave an operation
    out of the binding, for which `describe_view` answers None.)"""


def head(where, lines, pattern, quotes='"', angle=False):
    """The first of `heads`, or NoDeclaration naming `where`."""
    found = heads(lines, pattern, quotes, angle)
    if not found:
        raise NoDeclaration("%s: the template wrote no declaration of the form %s" % (where, pattern))
    return found[0]


def argument(piece, form):
    """One argument of a declaration: {"name", "type", "default" (its text, or None), "variadic"}. `form`: where the name
    is: "colon" (name: Type = default), "space" (name Type), "last" (Type name = default), "bare" (name = default)."""
    default = None
    if form in ("colon", "last", "bare"):
        # (the first = that is no part of ==, => or a bracketed type: Iterator<Item = T>, List[...])
        depth = 0
        for k, ch in enumerate(piece):
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>" and piece[k - 1:k] != "-":
                depth -= 1
            elif ch == "=" and depth == 0 and piece[k + 1:k + 2] not in ("=", ">"):
                piece, default = piece[:k].strip(), piece[k + 1:].strip()
                break
    variadic = "..." in piece or piece.startswith("*")
    kind = ""
    if form == "colon":
        name, _, kind = piece.partition(":")
        name = re.sub(r"^(?:var|mut|ref|imm|owned) ", "", name.strip())
    elif form == "space":
        name, _, kind = piece.partition(" ")
    elif form == "last":
        hit = re.match(r"^(.*?)([A-Za-z_]\w*)$", piece, re.S)
        kind, name = (hit.group(1), hit.group(2)) if hit and hit.group(1).strip() else (piece, "")
    else:
        name = piece
    return {"name": name.strip().lstrip("*").replace("...", ""), "type": kind.strip(), "default": default,
            "variadic": variadic}


def required_call(arguments, form, by_name="%s = %s", quotes='"', angle=False, skip=()):
    """The arguments text of the shortest call a declaration's `arguments` allow: the required ones, each by its own name,
    the keyword-only ones (after a bare "*" or a ";") by name with `by_name`. `skip`: names not given (the model itself)."""
    out = []
    keyword = False
    for part, text in enumerate(split(arguments, quotes, angle, ";")):
        keyword = keyword or part > 0 or arguments.lstrip().startswith(";")
        for piece in split(text, quotes, angle):
            if piece.startswith("*") or piece == "...":
                # (a bare "*", Python's *items or R's ...: every later argument goes by name; Python's items are given)
                keyword = True
                if form == "bare" and re.match(r"\*\w", piece):
                    out.append(piece)
                continue
            a = argument(piece, form)
            if a["variadic"] or a["default"] is not None or not a["name"] or a["name"] in skip:
                continue
            out.append(by_name % (a["name"], a["name"]) if keyword else a["name"])
    return ", ".join(out)


# ---- a call the runtime reads without a declaration ----------------------------------------------------------------


def function_needs(f):
    """The arguments a function's call must give, in the signature's order: the required ones, and those Python requires though
    the core has a default for them ("python_required": without solve_ivp's fun there is nothing to solve)."""
    return [name for name, form, _keyword_only in f["signature_takes"] if form in ("array", "required")]


def needed(m, name):
    """Whether the method plan's argument `name` (an input, an array of its block or a value) must be given."""
    if name in (m.get("python_required") or ()):
        return True
    for i in m["inputs"]:
        if i["name"] == name:
            return not i["optional"]
    for a in m["arrays"]:
        if a["name"] == name:
            return not (a["optional"] or a["held"] or a["held_by"])
    return any(p["name"] == name and p["required"] for p in m["params"])


def call_arguments(m, order):
    """(the required arguments given by position, the ones given by name) of a method plan whose runtime takes `order` by
    position: the required names that open the order, then every other required one."""
    names = [i["name"] for i in m["inputs"]] + [a["name"] for a in m["arrays"]] + [p["name"] for p in m["params"]]
    wanted = [n for n in dict.fromkeys(names) if n and needed(m, n)]
    given = []
    for n in order:
        if n not in wanted:
            break
        given.append(n)
    return given, [n for n in wanted if n not in given]


# ---- the words of an answer ----------------------------------------------------------------------------------------


def _output_words(name, dtype, shape):
    facts = " ".join(str(x) for x in (dtype, shape) if x)
    return "%s (%s)" % (name, facts) if facts else name


def answer_words(m, model="the model", several="its outputs by name: %s"):
    """What a method plan's call answers, for a language whose declaration states no type: `model` for a fit, the one
    output with its dtype and shape, or `several` of the outputs' names."""
    outputs = [o for o in m["outputs"] if o["name"]]
    if m["output_form"] == "self" and len(outputs) <= 1 and not m["result_object_attributes"]:
        return model
    if m["result_object_attributes"]:
        return several % ", ".join(m["result_object_attributes"])
    if len(outputs) > 1:
        return several % ", ".join(o["name"] for o in outputs)
    if m["output_form"] == "scalar":
        return "a number"
    one = outputs[0] if outputs else {"name": m["public"]}
    return _output_words(one["name"], one.get("dtype") or m["output_dtype"], one.get("shape") or m["output_shape"])


def function_answer_words(f, several="its outputs by name: %s"):
    """What a function plan's call answers, as `answer_words`."""
    outputs = [o for o in f["outputs"] if o["name"] not in f["sizes_outputs"]]
    if not outputs:
        return "nothing"
    if len(outputs) > 1:
        return several % ", ".join(o["name"] for o in outputs)
    return _output_words(outputs[0]["name"], outputs[0]["dtype"], outputs[0].get("shape"))


# ---- a view --------------------------------------------------------------------------------------------------------


def limitation(part, reason):
    """One limitation in words: the part of the operation, and the offer rule's reason without its marks."""
    text = " ".join(reason.split())
    text = re.sub(r"^(?:LEFT|Python|Julia|MATLAB|Lean|Rust|Go|R): ", "", re.sub(r"^LEFT: ", "", text))
    return "%s: %s" % (part, text)


def view(entry, imports, construct="", calls=None, signatures=None, returns=None, renamed=None, limitations=()):
    """A view from its pieces (VIEW_FIELDS)."""
    calls = calls or {}
    run = keep = None
    if entry["kind"] == "function":
        keep = "call" if "call" in calls else None
    elif entry["kind"] == "object":
        keep = "__call__" if "__call__" in calls else next(iter(calls), None)
    else:
        # (a fit answers the model; a `run` that answers its outputs, Coordinator's, is a call whose answer is kept)
        forms = {name: m["output_form"] for name, m in shown_methods(entry["plan"], entry["plan"]["methods"])}
        run = next((m for m in FIT_METHODS if m in calls and forms.get(m) == "self"), None)
        keep = next((m for m in ANSWER_METHODS + FIT_METHODS if m in calls and (
            m in ANSWER_METHODS or forms.get(m) != "self")), None)
    return {"path": entry["path"], "kind": entry["kind"], "import": imports, "construct": construct, "calls": calls,
            "run": run or "", "keep": keep or "", "renamed": renamed or {},
            "limitations": list(limitations) + [limitation(p, r) for p, r in entry["left"]],
            "signatures": signatures or {}, "returns": returns or {}}


def line(words, made):
    """THE LINE OF AN OPERATION in catalog/languages/<language>/<domain>.jsonl: what of its view `made` the language's words
    do not already say, and nothing that is empty."""
    said = {"import": words["import"], "keep": "call" if made["kind"] == "function" else ""}
    return {k: made[k] for k in LINE_FIELDS if made[k] and made[k] != said.get(k)}


def program(words, held):
    """THE EXAMPLE OF AN OPERATION: the smallest program text that uses it, for data the caller has, from its line `held` and
    the language's words alone: the import, the construction, the call `run`, the call `keep` ("call" where the line names
    none). '' for an operation with no call and no construction. (src/catalog/describe.mojo builds the same text.)"""
    calls = held.get("calls", {})
    # ("%s" is replaced once, as text, so that a reader in any language does the same)
    out = [words["make"].replace("%s", held["construct"], 1)] if held.get("construct") else []
    if "run" in held:
        out.append(words["run"].replace("%s", calls[held["run"]], 1))
    keep = held.get("keep", "call")
    if keep in calls:
        out.append(words["keep"].replace("%s", calls[keep], 1))
    imports = held.get("import", words["import"])
    return "\n".join(([imports] if imports else []) + out) if out else ""


def own_arguments(m):
    """(the required names, every name) of the arguments an object's method takes besides what the object holds."""
    return [a["name"] for a in m["own"] if a["required"]], [a["name"] for a in m["own"]]


def object_view(entry, imports, construct, signature, methods, statics=True):
    """The view of an object (`object_rows`): `methods` [(its name in the catalog, the call, the declaration, what it
    answers)]. `statics`: say where the class's own functions (PPoly.from_spline) are in a language that has them as
    functions."""
    apart = ["%s: a function of its own here, %s" % (s["name"], s["function"]["path"])
             for s in entry["class"]["kind"]["statics"] if s["function"]] if statics else []
    return view(entry, imports, construct, {name: call for name, call, _s, _r in methods},
                dict([("construct", signature)] + [(name, said) for name, _c, said, _r in methods]),
                {name: answer for name, _c, _s, answer in methods}, None, apart)


def object_answer_words(m, several="its outputs by name: %s"):
    """What an object's method answers, for a language whose declaration states no type."""
    return "a %s" % m["answers"] if m["answers"] else function_answer_words(m["function"], several)


def _field_problems(made, fields):
    """What of `made` is not `fields` ({name: (type, what it is)}), in words."""
    out = ["no field %s" % k for k in fields if k not in made]
    out += ["an unknown field %s" % k for k in made if k not in fields]
    return out + ["%s is a %s, not a %s" % (k, type(made[k]).__name__, form.__name__)
                  for k, (form, _doc) in fields.items() if k in made and not isinstance(made[k], form)]


def words_problems(words):
    """What is wrong with a template's `VIEW`, in words ([] for a whole one)."""
    out = _field_problems(words, WORDS)
    if out:
        return out
    out += ["%s holds no %%s" % k for k in ("comment", "make", "run", "keep") if words[k].count("%s") != 1]
    out += ["arrays has a kind %s" % k for k in words["arrays"] if k not in ARRAY_KINDS]
    return out + ["%s is empty" % k for k in WORDS if k != "import" and not words[k]]


def problems(made):
    """What is wrong with a view, in words ([] for a whole one): a missing or unknown field, one of another type, a call
    with no signature."""
    out = _field_problems(made, VIEW_FIELDS)
    if out:
        return out
    out += ["the call %s has no signature" % k for k in made["calls"] if not made["signatures"].get(k)]
    if made["kind"] != "function" and not made["construct"]:
        out.append("an %s with no construction" % made["kind"])
    if made["kind"] == "function" and not made["calls"] and not made["limitations"]:
        out.append("a function with neither a call nor the reason it has none")
    return out
