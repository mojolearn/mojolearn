# SPDX-License-Identifier: Apache-2.0
"""WHAT JUDGES EACH PUBLIC METHOD AND FUNCTION, read from the verify tests' own sources (the method-level mode of
tools/ops/check_verify_coverage.py, `--methods`; this module holds the reading, that file the command).

check_verify_coverage.py's name-level table says which verify tests EXECUTE a class or a function. A class is executed
when one of its methods is, so a class with ten methods and one test reads covered. This reading has one row per public
(class, method) and per public function of capi/mojolearn_api.json, and one word for it, the strongest that holds:

  judged     A verify test calls THIS method and states the value of THIS call's own answer: an "expect" entry with
             numbers, a text, a contained text, an eigenvector relation or a relation that a wrong answer breaks
             (tools/ops/verify_relations.py JUDGES), on the call the verify judges
             (core/verify_run.mojo: the lane's one call, or the first digested call of a multi-call test that makes no
             state; a function test's one call; an after call's own "expect"; a call of a multi-call test that has an
             "expect" of its own, beside a state it makes too). Its note must say where the number comes
             from, an outside source or the sum written out (`derived`, the generator's own rule). These do NOT
             count: a recorded digest, whatever its reference (it says the bits are the same as before, not that they are
             right); a number recorded from this library, or one with no source; a shape, a dtype, "finite", a range or a
             set (they pass on many wrong answers); a refusal's words (but T7 and T8).
  through    The method answers no value of its own, or its answer is held equal to a judged one, and the test that
             carries it is NAMED in the row (rules below). Nothing is exempt by its kind: with no such test the row
             falls to one of the three words that follow.
  digest     A test digests this call's answer and states no value for it.
  release    One of verify's own commands that starts verify tests, or a second column, from inside its call: no verify
             test can run the verify it is part of, and AGENTS.md ("Public verify and evidence tests", "All testing is in
             verify, at the C interface") gives these to the native checks the release requires. The row names the check
             (RELEASE_CHECKS), which calls it by its public name on real input and derives what it must answer, and why no
             verify test does (tools/ops/verify_coverage_exempt.tsv, the one list of them). Not owed; and one a verify
             test does judge keeps that word.
  executed   The method runs only inside a test of another endpoint, and it has an answer nothing states.
  none      No verify test calls it (a call the test expects refused does not count as a call).

THE RULES OF `through`, each with its reason:
  T1  A METHOD THAT ANSWERS NOTHING TO COMPARE (fit, partial_fit, load_state_dict, an optimizer's step, a Sequential's
      layer builders, close; a Session operation, whose answer is a tensor's number; a method answering a state) is
      judged by what the state it changed or made then answers: fitting is right when the fitted model predicts the
      stated values. Checked: the call runs BEFORE the judged call of the same test, and the two are joined by the states
      they touch (the state each is called on, the states and answers handed to it, the state it makes). Stated
      fitted attributes ("expect_attributes") are such a judged read too. A FUNCTION THAT A SESSION RUNS AS A NODE
      (Session.function: `gen_verify_table.session_node`) is judged so as well: whatever its schema answers, the node
      answers tensors' numbers, and the read of a tensor computed from them states the value. Checked: the node's OWN
      ANSWER reaches the judged call (`Run.answer_reaches`), given to it or to calls whose answers, files, changed states
      or gradients it uses. Every call of a session touches the session, so a shared state proves nothing here: a node
      whose answer is thrown away, or handed only to calls nothing states, is executed and no more.
  T2  A LAYER'S OR BLOCK'S forward is the same body its model runs. Checked: the judged call is a forward-like call of a
      DIFFERENT class (FORWARD_READS) in a test that builds this layer and hands it to that model.
  T3  A TWIN ("same_as"): the test's digest must equal, in the same run, the digest of a test that is judged. Checked:
      the other test is judged.
  T4  get_params / set_params / save and load are one body for every class (core/member_schema_run.mojo), not a method of
      each: they have ONE row each, "*.set_params" and so on, judged by any class's test that sets a parameter before
      its judged call, and never a row a class.
  T5  A CALL WHOSE EFFECT IS NOT ITS ANSWER: a file (WRITERS), a container it changes in place (CHANGES) or a handle it
      opens (HANDLES), judged by the judged call that reads that file, container or handle. Checked: a call AFTER it reads
      it, and that call is the judged one or joined to it; a file it only wrote, or one read before, judges nothing. The
      three tables are closed: what such a function answers beside its effect (the path it was given, a handle's number)
      states nothing of the effect. A test may also state the file's own text (tools/ops/verify_files.py). A method that
      saves, writes or exports to a file and answers nothing is judged by its reader the same way, and not by the state it
      shares with the judged call.
  T6  A GUARD (GUARDS, a closed table: linalg.require_identical): given nothing and answering nothing, its one effect on
      this build is that the run goes on past it to the judged call after it. Any other function given nothing (a reset, a
      close) has an effect a run that goes on does not show, and so has one that is given what it should refuse.
  T7  A CLOSER ("close"): judged by a later call on the same state that the test expects refused in words that say the
      state is closed.
  T8  A METHOD THAT REFUSES ALWAYS (ALWAYS_REFUSES, a closed table: an RMSE model's predict_proba): its one answer is its
      refusal, so a call the test expects refused in the table's words is its stated answer, and counts as judged. A
      refused call of any other method judges nothing: it says what the method does not do.
A method with an answer of its own (score, transform, fit_predict, fit_transform, predict_proba, train_step's loss) is
never judged through another, T5's tables apart: a stated predict says nothing of the score. A state's handle is no such
answer, whatever its schema calls it (`answers_value`).

WHAT THIS DOES NOT PROVE. T1 checks order and shared states, not that the judged number depends on the call: that is the
fault arm's work (tools/identity_lanes/coverage_sabotage.tsv). A call whose class the source does not settle (a state
picked out of a call's answers) is counted in the summary as `unresolved`, never guessed.

THE ROWS (TSV): kind (method, constructor, function, shared), name, family, status, then the test names behind it, at
most NAMES_KEPT and "(+n)": judged_by, through ("test (rule: judged call)"), digest_in, executed_in; and c_cases, the
C conformance member cases that state a value of this method's answer: a hand value a verify test can take over.

THE WORK. The case file and the manifest are read once; the tests are then split into chunks over every core
(ProcessPoolExecutor), each worker building its tests with the generator's own functions (gen_verify_table.py
`estimator_lanes`, `member_join`, `function_lanes`, `verify_function_lanes`), so what is a test, which case a function's
test is and which member cases join is never decided a second time here."""
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from verify_files import SCRATCH, file_named  # (tools/ops: what a test states of a file it wrote)
from verify_relations import judges  # (tools/ops: whether a relation states an answer)

NAMES_KEPT = 6
#: the table's columns
COLUMNS = ["kind", "name", "family", "status", "judged_by", "through", "release_check", "digest_in", "executed_in", "c_cases"]
#: strongest first
STATUSES = ("judged", "through", "release", "digest", "executed", "none")
#: "release": {a verify command: the native check that judges it}. Not verification.cross_check (audit w1076a): the commands'
#: check runs on the CPU library, where that command compares nothing; the verify tests identity.w1076a.cross-check-* judge
#: it inside each column's one verify
_COMMANDS_CHECK = "tests/native/verify_commands_public_check.mojo"
RELEASE_CHECKS = dict({"verification." + name: _COMMANDS_CHECK for name in (
    "recipe", "lanes", "tamper_test", "challenge", "check_fixture", "install_reference", "identity",
    "generation", "causal_lm", "graph", "distributed_program", "partitioned_program")},
    **{"conformance_export": _COMMANDS_CHECK, "verification.model": "tests/native/release_pretrained.mojo"})
#: the output kinds that hold no value to compare (T1): a state, a tensor's number, the object itself, nothing
_NO_VALUE_KINDS = {"none", "self", "state", "tensor", "tensors"}
#: T2: the calls that run every layer they hold
FORWARD_READS = {"forward", "predict", "predict_proba", "decision_function", "transform", "evaluate", "score",
                 "loss_and_grads", "train_step"}
#: the expectation keys that state a value ("eigenvectors_of" states the matrix and its eigenvalues)
_VALUE_KEYS = ("values", "text", "contains", "eigenvectors_of", "sha256_of", "sha256_of_file")
#: T4: the methods every estimator has and no manifest row lists
SHARED = ("get_params", "set_params", "save", "load")
#: the marks of an output that is a state's handle, whatever its kind: base.clone's estimator ("data"), check_cv's splitter,
#: lm_corpus.prepare's corpus ("scalar")
_HANDLE_MARKS = ("state_family", "handle_family", "handle_of")
#: T5: {function: (the argument that names the file it writes, what it adds to that name)}
WRITERS = {"datasets.dump_svmlight_file": ("f", ""), "adapters.h5ad.write_h5ad": ("filepath", ""),
           "adapters.medimage.write_nifti": ("path", ""), "adapters.medimage.write_mask": ("destination", ""),
           "adapters.medimage.write_dicom": ("directory", ""), "conformance_export": ("out", ""), "sparse.save_npz": ("file", ""),
           # (the document is written again with its nonce; the commitment is the file beside it)
           "verification.commitment": ("doc", ".commitment")}
#: T5: the methods that write the file they name, by the beginning of their name
_WRITING_METHOD = re.compile(r"^(save|write|export)")
#: T5: {function: the argument it changes in place}; the functions that answer a handle as a number's text
CHANGES = {"adapters.single_cell.run": "container"}
HANDLES = ("resident_open",)
#: T6: the functions whose one effect on this build is that they do not refuse
GUARDS = ("linalg.require_identical",)
#: T7: the methods that end a state's use
CLOSERS = ("close",)
#: T8: {(class, method): words of its one answer}. Both RMSE classes are RMSE models by name (gbdt/gbdt_member.mojo
#: `_proba_loss_refusal`); a CompoundKernel's hessian has no answer but its refusal, for its theta is the kernels' one
#: after another and a second derivative of it is each kernel's own (gaussian_process/gp_member.mojo `_spec_hessian`)
ALWAYS_REFUSES = {(cls, "predict_proba"): "this model was fitted with 'RMSE'"
                  for cls in ("OrderedRMSE", "ExperimentalTwoLevelFeatureFreq")}
ALWAYS_REFUSES[("CompoundKernel", "hessian")] = "has no hessian: ask each of its kernels"
#: T1, a node's answer, by the beginning of a method's name: the methods that change the state they run on although they may
#: answer something; those that write into the tensors they are given (a step its parameters); and a Session's that read
#: the gradients its backward left
_CHANGING_METHOD = re.compile(r"^(fit|partial_fit|train|load|set|step)")
_FILLS_GIVEN = re.compile(r"^(step|load)")
_GRADIENT_READ = re.compile(r"^(grad|step)")
#: a scratch file a test's text names (it may stand inside a JSON text)
_SCRATCH = re.compile(r"\{verify_dir\}/([^\s\"\\|,]+)")


def _generator():
    """gen_verify_table.py, by name from this directory (check_verify_coverage.py puts it on the path)."""
    import gen_verify_table
    return gen_verify_table


def answers_value(method):
    """Whether manifest method (or function) `method` answers a value a test can state (rule T1)."""
    outputs = method.get("outputs")
    if outputs is not None:  # ("outputs": [] is a method that answers nothing: Session.backward, close, a save)
        handles = [any(o.get(mark) for mark in _HANDLE_MARKS) for o in outputs]
        # (beside a handle, a "layout_of" output is the word that says which family the handle is of)
        return any(o.get("kind") not in _NO_VALUE_KINDS and not handle and not (any(handles) and o.get("layout_of"))
                   for o, handle in zip(outputs, handles))
    form = (method.get("output") or {}).get("form")
    return form not in (None, "self", "state", "none")


def answers_nothing(method):
    """Whether manifest method `method` answers nothing at all (Session.backward, a step) or the object itself (fit)."""
    outputs = method.get("outputs")
    if outputs is not None:
        return all(o.get("kind") in ("none", "self") for o in outputs)
    return (method.get("output") or {}).get("form") in (None, "self", "none")


def states_value(expect):
    """Whether an "expect" list (or its one entry) states a value, or a relation that stands for one (JUDGES)."""
    entries = [expect] if isinstance(expect, dict) else expect or []
    # (a file's text is no answer's: T5)
    entries = [x for x in entries if isinstance(x, dict) and not file_named(x.get("name"))]
    return any(isinstance(x, dict) and (judges(x) if "relation" in x else any(key in x for key in _VALUE_KEYS))
               for x in entries)


def files_stated(src):
    """The scratch files whose text a test states, in its own list or a call's (an after call's too)."""
    form = src.get("verify") if isinstance(src.get("verify"), dict) else {}
    lists = [src] + [c for of in (src, form) for word in ("calls", "after") for c in of.get(word) or []]
    entries = [x for one in lists for x in ([one.get("expect")] if isinstance(one.get("expect"), dict)
                                            else one.get("expect") or [])]
    return {x["name"][len(SCRATCH):] for x in entries if isinstance(x, dict) and file_named(x.get("name"))}


def derived(text):
    """Whether a test's note says where its number comes from: an outside source, or the sum written out, and not that
    it was recorded from this library (gen_verify_table.py `expectation_origin`, check_verify_test_words.py DERIVED:
    the generator's own rule for a new stated number)."""
    G = _generator()
    return G.expectation_origin(text) != "recorded" and bool(G.TW.DERIVED.search(text or ""))


def scratch_files(fragment):
    """The scratch files ("{verify_dir}/<name>") a source fragment's texts name, at any depth."""
    found, stack = set(), [fragment]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            found.update(_SCRATCH.findall(v))
        elif isinstance(v, (dict, list)):
            stack.extend(v.values() if isinstance(v, dict) else v)
    return found


def given_text(call, name):
    """The text a call gives argument `name` ("" when it gives none)."""
    for v in call.get("values") or []:
        if isinstance(v, dict) and v.get("key") == name and isinstance(v.get("text"), str):
            return v["text"]
    text = (call.get("keywords") or {}).get(name)
    return text if isinstance(text, str) else ""


class Classes:
    """The manifest's classes and functions, as the reading needs them."""

    def __init__(self, manifest, internal=()):
        self.by_class = {e["name"]: e for e in list(manifest.get("estimators") or []) + list(internal)}
        self.by_path = {f["path"]: f for f in manifest.get("functions") or []}

    @classmethod
    def of(cls, by_class, by_path):
        """The same over two tables a caller holds already (one lookup table for every test, none built a test)."""
        made = cls({})
        made.by_class, made.by_path = by_class, by_path
        return made

    def built(self, name):
        """The class a constructor's name makes: "BpeTokenizer.from_token_bytes" makes a BpeTokenizer."""
        e = self.by_class.get(name) or {}
        return e["constructs"] if e.get("constructs") and not e.get("methods") else name

    def method(self, cls, name):
        """The manifest's method `name` of class `cls`, or None."""
        for m in (self.by_class.get(cls) or {}).get("methods") or []:
            if m.get("name") == name:
                return m
        return None

    def states(self, answer):
        """The classes of the states a manifest method or function answers, in order (None: a class it does not name)."""
        return [o.get("kind_name") for o in (answer or {}).get("outputs") or [] if o.get("kind") == "state"]


class Run:
    """One verify test as the calls it makes, in order: events of {"kind", "cls", "name", "touch", "reads", "writes",
    "effect", "on", "guard", "tensors", "gives"}, `touch` the nodes (states and answers) the call is run on, is given, or
    makes; `gives` those it makes; `reads` the scratch files it names and does not write, `writes` those it does;
    `effect` the node a T5 function changes or opens; `on` the state a method runs on; `guard` whether it is one of GUARDS, given nothing (T6); `tensors` whether
    it is a function that a Session runs as a node (T1)."""

    def __init__(self, classes):
        self.classes = classes
        self.events = []
        self.refused = []   # the calls the test expects refused: {"at": the events before it, "on", "cls", "name", "words"}
        self.stated = []    # the events whose call states outputs of its own ("expect" on the call)
        self.compared = []  # the events whose answer the test digests or states
        self.named = {}     # "$name" -> node
        self.cls_of = {}    # node -> class name, or None where the source does not settle it
        self.unresolved = 0

    def nodes(self, x):
        """The nodes a source fragment names, at any depth: "ref" / "refs" / "saved" / "json_dict" / "text_of" /
        "makes"."""
        found, stack = set(), [x]
        while stack:
            v = stack.pop()
            if isinstance(v, list):
                stack.extend(v)
            if not isinstance(v, dict):
                continue
            for key, value in v.items():
                if key == "makes" and isinstance(value, list) and all(isinstance(k, int) for k in value):
                    found |= {("make", k) for k in value}
                elif key in ("ref", "refs", "saved", "json_dict", "text_of"):
                    for word in value if isinstance(value, list) else [value]:
                        node = self.node(word)
                        if node is not None:
                            found.add(node)
                        elif not isinstance(word, (str, int)):
                            stack.append(word)
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        return found

    def node(self, word):
        """The node of "lane", "make:<k>", "$name" or a make's index; None for any other word."""
        if isinstance(word, bool):
            return None
        if isinstance(word, int):
            return ("lane",) if word < 0 else ("make", word)
        if not isinstance(word, str):
            return None
        if word == "lane":
            return ("lane",)
        if word.startswith("make:") and word[5:].isdigit():
            return ("make", int(word[5:]))
        return self.named.get(word.lstrip("$"))

    def add(self, kind, cls, name, touch, source=None, on=None):
        """One event; `source` the call as the test gives it (the files its texts name)."""
        call = {key: v for key, v in source.items() if key not in ("expect", "note")} if isinstance(source, dict) else {}
        reads, writes = scratch_files(call), set()
        if kind == "function" and name in WRITERS:
            argument, added = WRITERS[name]
            writes = {path + added for path in scratch_files(given_text(call, argument))}
            reads -= writes
        elif kind in ("method", "shared") and _WRITING_METHOD.match(name):
            reads, writes = set(), reads
        self.events.append({"kind": kind, "cls": cls, "name": name, "touch": set(touch), "reads": reads, "writes": writes,
                            "effect": None, "on": on, "guard": False, "tensors": False, "gives": set()})
        return len(self.events) - 1

    def make(self, node, word, touch=(), source=None):
        """A construction: class or named constructor `word` makes the state `node`."""
        self.cls_of[node] = self.classes.built(word)
        return self.add("make", word, "", {node} | set(touch), source)

    def method(self, node, name, touch=(), made=None, source=None):
        """A call of method `name` on the state `node`; `made` the node of what it answers."""
        cls = self.cls_of.get(node)
        if name.startswith("attribute:"):
            return self.add("attribute", cls, name[len("attribute:"):], {node} | set(touch))
        if name.startswith("get_params:"):  # (lane w1076: one parameter read among the calls: the shared method's answer)
            return self.add("shared", "*", "get_params", {node} | set(touch) | ({made} if made else set()), source, node)
        if name in SHARED and self.classes.method(cls, name) is None:
            return self.add("shared", "*", name, {node} | set(touch) | ({made} if made else set()), source, node)
        m = self.classes.method(cls, name)
        if m is None:
            self.unresolved += 1
        elif made is not None:
            states = self.classes.states(m)
            self.cls_of[made] = states[0] if states else (cls if (m.get("output") or {}).get("form") == "self" else None)
        return self.add("method", cls, name, {node} | set(touch) | ({made} if made else set()), source, node)

    def function(self, path, touch=(), made=None, source=None):
        row = self.classes.by_path.get(path) or {}
        states = self.classes.states(row)
        if made is not None and states:
            self.cls_of[made] = states[0]
        elif made is not None and any(o.get("state_family") == "estimator_family" for o in row.get("outputs") or []):
            # (base.clone: a state of the class of the one it is given)
            of = [n for n in touch if self.cls_of.get(n)]
            if len(of) == 1:
                self.cls_of[made] = self.cls_of[of[0]]
        k = self.add("function", "", path, set(touch) | ({made} if made else set()), source)
        self.events[k]["gives"].update([made] if made else [])  # (an after call reads what the test's function answered)
        given = source if isinstance(source, dict) else {}
        self.events[k]["guard"] = path in GUARDS and source is not None and not touch and not any(
            given.get(w) for w in ("values", "arrays", "keywords"))
        if path in CHANGES:
            changed = [v for v in given.get("values") or [] if isinstance(v, dict) and v.get("key") == CHANGES[path]]
            self.events[k]["effect"] = next(iter(self.nodes(changed)), None)
        elif path in HANDLES:
            self.events[k]["effect"] = made
        return k

    def refuse(self, call, node):
        """A call the test expects refused: it runs nothing, so it is no event."""
        self.refused.append({"at": len(self.events), "on": node, "cls": self.cls_of.get(node),
                             "name": call.get("method") or "", "words": str(call["refusal"])})

    def makes(self, listed):
        """A test's "makes": each a construction, or the state a function or an earlier make's method answers."""
        for k, mk in enumerate(listed or []):
            node, touch = ("make", k), self.nodes({key: v for key, v in mk.items() if key != "fit_arrays"})
            via = mk.get("call_make")
            if isinstance(via, dict):
                self.method(("make", int(via.get("on", 0))), via.get("method", ""), touch, node, mk)
            elif mk.get("function"):
                self.function(mk["function"], touch, node, dict(mk, values=mk.get("construct")))
                self.cls_of[node] = mk.get("state") or self.cls_of.get(node)
            else:
                self.make(node, mk.get("estimator") or "", touch, mk)
            if mk.get("fit"):
                self.method(node, mk["fit"] if isinstance(mk["fit"], str) else "fit")

    def calls(self, listed, home=("lane",), tag="call"):
        """A test's calls; the event index of each (None: a call the test expects refused)."""
        at = []
        for k, call in enumerate(listed or []):
            made, on = (tag, k), call.get("on", -1)
            if call.get("refusal"):
                at.append(None)
                self.refuse(call, home if on == -1 else self.node(on))
                continue
            touch = self.nodes({key: v for key, v in call.items() if key not in ("also", "expect", "on")})
            if call.get("function"):
                at.append(self.function(call["function"], touch, made, call))
            elif call.get("make"):
                at.append(self.make(made, call["make"], touch, call))
                if call.get("fit"):
                    self.method(made, call["fit"])
            elif call.get("load"):
                at.append(self.make(made, call.get("class") or "", touch, call))
            else:
                node = home if on == -1 else self.node(on)
                if node is None:
                    self.unresolved += 1
                    node = made
                path = _generator().session_node(call) if self.cls_of.get(node) == "Session" else ""
                ran = self.add("function", "", path, ()) if path in self.classes.by_path else None
                at.append(self.method(node, call.get("method") or "", touch, made, call))
                if ran is not None:  # (one call, two rows: what the session's method touches and makes, its function does)
                    self.events[ran].update({key: self.events[at[-1]][key] for key in ("touch", "gives")}, tensors=True)
            self.events[at[-1]]["gives"].add(made)
            if call.get("digest") or call.get("expect"):
                self.compared.append(at[-1])
            if call.get("as"):
                self.named[call["as"].lstrip("$")] = made
            for name, pick in (call.get("also") or {}).items():
                node = (tag, k, name)
                self.named[name.lstrip("$")] = node
                self.events[at[-1]]["touch"].add(node)
                self.events[at[-1]]["gives"].add(node)
                if str(pick).startswith("made:"):
                    event = self.events[at[-1]]
                    answer = (self.classes.by_path.get(event["name"]) if event["kind"] == "function"
                              else self.classes.method(event["cls"], event["name"]))
                    states, j = self.classes.states(answer), int(str(pick)[5:])
                    self.cls_of[node] = states[j] if j < len(states) else None
        return at

    def answers(self, k):
        """Whether event `k` answers a value (T1)."""
        event = self.events[k]
        if event["tensors"]:
            return False
        if event["kind"] == "function":
            return answers_value(self.classes.by_path.get(event["name"]) or {})
        if event["kind"] == "method":
            return answers_value(self.classes.method(event["cls"], event["name"]) or {"output": {"form": "result"}})
        return event["kind"] == "shared" and event["name"] == "get_params"

    def file_read(self, j, inside):
        """Whether an event of `inside` after `j` reads a file `j` wrote (the file, or one in the directory it wrote)."""
        return any(path == wrote or path.startswith(wrote + "/") for i in inside if i > j
                   for path in self.events[i]["reads"] for wrote in self.events[j]["writes"])

    def answer_reaches(self, j, k):
        """T1, a node: whether call `k` uses what node `j` answers: it is the same call, or it is given the answer, or it uses
        what a call between them made of it: that call's own answer, the file it wrote, the state it changed, or the
        gradients it left in its session. A call that is given the answer and makes nothing `k` uses passes nothing on."""
        used, files, graded = set(self.events[j]["gives"]), set(), set()
        for i in range(j + 1, k + 1):
            event = self.events[i]
            if event["gives"] is self.events[j]["gives"]:  # (the session's own row of the node's call)
                if i == k:
                    return True
                continue
            session = event["on"] if event["cls"] == "Session" else None
            taken = event["touch"] - event["gives"] - {session}
            if not (taken & used or (session in graded and _GRADIENT_READ.match(event["name"]))
                    or any(path == wrote or path.startswith(wrote + "/") for path in event["reads"] for wrote in files)):
                continue
            if i == k:
                return True
            used |= event["gives"]
            files |= event["writes"]
            if event["kind"] != "method":
                continue
            silent = answers_nothing(self.classes.method(event["cls"], event["name"]) or {"output": {"form": "result"}})
            if session is not None and event["name"] == "backward":
                graded.add(session)
            elif silent and _FILLS_GIVEN.match(event["name"]):
                used |= taken  # (the tensors it is given, and the object it runs on where that is no session)
            elif session is None and (silent or _CHANGING_METHOD.match(event["name"])):
                used.add(event["on"])
        return False

    def effect_read(self, j, inside):
        """T5: whether an event of `inside` after `j` reads what `j` is for: its file, the container it changed or the
        handle it opened."""
        event = self.events[j]
        if event["effect"] is not None:
            return any(event["effect"] in self.events[i]["touch"] for i in inside if i > j)
        return event["kind"] == "function" and self.file_read(j, inside)

    def joined(self, k):
        """The events before `k` joined to it by the nodes they touch or a file one wrote and a later one reads, directly
        or through one another. A function of WRITERS is joined by its file only: a container it was given and wrote out is
        no worse for a file that is wrong."""
        group = set(self.events[k]["touch"])
        left, inside, grown = set(range(k)), set(), True
        while grown:
            grown = False
            for j in list(left):
                event = self.events[j]
                if (event["name"] not in WRITERS and event["touch"] & group) or self.file_read(j, inside | {k}):
                    group |= event["touch"]
                    left.discard(j)
                    inside.add(j)
                    grown = True
        return inside

    def guards(self, k):
        """T6: the functions before `k` that are given nothing and answer nothing."""
        return {j for j in range(k) if self.events[j]["guard"] and not self.answers(j)}


def estimator_run(classes, lane):
    """(run, digested event, attribute event) of an estimator test: its makes, its construction, set_params, its fit,
    its calls. The digested event is the one its "expect" judges; the attribute event the read of its stated
    fitted attributes, or None."""
    src = lane.get("src") or {}
    run = Run(classes)
    home = ("lane",)
    run.cls_of[home] = classes.built(src.get("estimator") or lane["name"])
    run.makes(src.get("makes"))
    held = run.nodes([src.get("refs"), src.get("construct"), src.get("grid")])
    for param, spec in sorted((src.get("refs_call") or {}).items()):
        # (a parameter given the state a call on an earlier make answers)
        node = ("refs_call", param)
        run.method(("make", int(spec["call_make"].get("on", 0))), spec["call_make"].get("method") or "", (), node)
        held.add(node)
    run.make(home, src.get("estimator") or lane["name"], held, {"values": src.get("construct")})
    fits = "" if src.get("before_fit") else src.get("fit_method", "fit")
    if src.get("fit_partial"):
        fits = "partial_fit"
    listed, digested = src.get("calls") or [], None

    def fit():
        at = None
        if src.get("set_params") and not src.get("set_params_after_fit"):
            run.method(home, "set_params")
        if fits:
            at = run.method(home, fits, run.nodes([src.get("fit_keywords"), src.get("fit_source")]))
        if src.get("partial_fits"):
            run.method(home, "partial_fit")
        if src.get("set_params") and src.get("set_params_after_fit"):
            run.method(home, "set_params")
        return at

    def first_digest(at):
        for k, call in enumerate(listed):
            if call.get("digest") and at[k] is not None:
                event = run.events[at[k]]
                answer = (classes.by_path.get(event["name"]) if event["kind"] == "function"
                          else classes.method(event["cls"], event["name"]))
                if event["kind"] == "make" or classes.states(answer):
                    continue  # (its digest is the made state's: no answer the "expect" could judge)
                return at[k]
        return None

    if src.get("calls_first"):
        at = run.calls(listed)
        digested = first_digest(at)
        fitted = fit()
    else:
        fitted = fit()
        at = run.calls(listed)
        digested = first_digest(at)
        # (lane w1031: the calls that state outputs of their own, digested or not: VERIFY_CALLS_KEYS "expect")
        run.stated = [k for k, call in zip(at, listed) if k is not None and states_value(call.get("expect"))]
    call = src.get("call")
    if call:
        digested = run.method(home, call.get("method") or "", run.nodes(call))
    if src.get("params"):
        run.method(home, "get_params")
    if digested is None:
        digested = fitted
    read = None
    if states_value(src.get("expect_attributes")):
        read = run.add("attribute", run.cls_of[home], "", {home})
    return run, digested, read


def function_run(classes, lane):
    """(run, digested event, [after events whose own "expect" states a value]) of a function test."""
    src, run = lane.get("src") or {}, Run(classes)
    path = lane.get("function") or lane["name"]
    main = ("lane",)  # (what an after call's "ref": "lane" names: the state the function answered)
    form = src.get("verify") if isinstance(src.get("verify"), dict) else src
    if isinstance(form.get("make"), dict):  # an estimator case: one make, fitted first when it has its arrays
        run.make(("make", 0), form["make"].get("estimator") or "")
        if form.get("prefit") is not None:
            run.method(("make", 0), "fit")
        return run, run.function(path, {("make", 0)}, main, form), []
    run.makes(form.get("makes"))
    run.calls(form.get("calls"))
    touch = run.nodes(form.get("values"))
    if str(form.get("digest", "")).startswith("make:"):
        touch.add(run.node(form["digest"]))
    digested = run.function(path, touch, main, {"values": form.get("values"), "arrays": form.get("arrays")})
    after = run.calls(form.get("after"), main, "after")
    known = derived(lane.get("expect_source") or src.get("note") or src.get("source") or "")
    stated = [at for at, call in zip(after, form.get("after") or [])
              if at is not None and known and states_value(call.get("expect"))]
    return run, digested, stated


def nodes_compared(classes, lane):
    """The functions that a test's Sessions run as nodes and whose own answers reach a call the test digests or states (T1's
    check, asked for the name level: gen_verify_table.py `lane_executes`)."""
    if lane["kind"]:
        run, digested, _stated = function_run(classes, lane)
        read = None
    else:
        run, digested, read = estimator_run(classes, lane)
    ends = sorted(set(run.compared) | {k for k in (digested, read) if k is not None})
    return {event["name"] for j, event in enumerate(run.events) if event["tensors"]
            and any(k > j and run.answer_reaches(j, k) for k in ends)}


def lane_words(classes, lane):
    """What one verify test says of each method: {"name", "same_as", "judged": whether its digested call is judged,
    "said": [(kind, class, name, status, rule)], "twin": the (kind, class, name) its digest is of, "unresolved"}."""
    G = _generator()
    out = {"name": lane["name"], "same_as": lane.get("same_as") or "", "judged": False, "said": [], "twin": None,
           "unresolved": 0}
    if G.lane_refuses(lane):
        return out
    src = lane.get("src") or {}
    kinds, _n, _origin, source, _tally = G.lane_expectations(lane)
    # (an eigenvector relation or one of JUDGES is a "property" of the statements; a range or a set states nothing here)
    stated = ("values" in kinds or states_value(src.get("expect"))) and derived(source)
    if lane["kind"]:
        run, digested, reads = function_run(classes, lane)
        # (an after call's entries stand among the test's statements: the function's own answer is judged by its own list)
        stated = stated and states_value(src.get("expect"))
    else:
        run, digested, read = estimator_run(classes, lane)
        reads = ([read] if read is not None else []) + run.stated if derived(src.get("note") or "") else []
        if run.stated or read is not None or G.own_expect(src):
            # (a call's own entries, the attributes' and a file's stand among the statements: the digested call's are the
            # test's "expect")
            stated = stated and states_value(src.get("expect"))
    out["unresolved"] = run.unresolved
    judged = list(reads)
    if digested is not None and stated:
        judged.append(digested)
        out["judged"] = True
    words = {}

    def say(k, status, rule=""):
        event = run.events[k]
        if event["kind"] == "attribute" or (event["kind"] == "make" and classes.built(event["cls"]) == event["cls"]):
            return  # (an attribute is no method; a plain construction is its class's, only a named constructor has a row)
        key = (event["kind"], event["cls"], event["name"])
        if key not in words or STATUSES.index(status) < STATUSES.index(words[key][0]):
            words[key] = (status, rule)

    for k in range(len(run.events)):
        say(k, "executed")
        if run.events[k]["kind"] == "shared" and run.events[k]["name"] == "get_params":
            say(k, "digest")  # (a test's parameter reads join its digest: core/verify_run.mojo `_params_digest`)
    if any(line.startswith("    lane.roundtrip = True") for line in lane["lines"]):
        for name in ("save", "load"):  # (the reloaded state's digest must equal the fitted state's in the same run)
            words[("shared", "*", name)] = ("through", "T4: the reloaded state's digest")
    if digested is not None:
        event = run.events[digested]
        out["twin"] = (event["kind"], event["cls"], event["name"])
        say(digested, "digest")
    for k in judged:
        event = run.events[k]
        read = "%s.%s" % (event["cls"], event["name"] or "attributes") if event["cls"] else event["name"]
        if run.answers(k):
            say(k, "judged")
        inside = run.joined(k)
        for j in inside | ({k} if not run.answers(k) else set()):
            if run.events[j]["tensors"] and not run.answer_reaches(j, k):
                continue  # (a node beside the judged call, not before it)
            if run.effect_read(j, inside | {k}):
                say(j, "through", "T5: " + read)
            elif not run.answers(j) and (not run.events[j]["writes"] or run.file_read(j, inside | {k})):
                # (audit w1035a: a save is no worse for a file nothing read, whatever state the judged call shares with it)
                say(j, "through", "T4: " + read if run.events[j]["kind"] == "shared" else "T1: " + read)
        for j in run.guards(k):
            say(j, "through", "T6: " + read)
        if event["name"] in FORWARD_READS:
            for j in inside:
                layer = run.events[j]["cls"]
                if run.events[j]["kind"] == "make" and layer != event["cls"] and classes.method(layer, "forward"):
                    words_key = ("method", layer, "forward")
                    if words_key not in words or words[words_key][0] not in ("judged", "through"):
                        words[words_key] = ("through", "T2: " + read)
    if derived(lane.get("expect_source") or src.get("note") or src.get("source") or ""):
        for path in files_stated(src):
            for j, event in enumerate(run.events):
                if any(path == wrote or path.startswith(wrote + "/") for wrote in event["writes"]) and (
                        event["kind"] == "function" or not run.answers(j)):
                    say(j, "through", "T5: the file's stated text")
    for refused in run.refused:
        asked = (refused["cls"], refused["name"])
        if asked in ALWAYS_REFUSES and ALWAYS_REFUSES[asked] in refused["words"]:
            words[("method",) + asked] = ("judged", "T8: its refusal, which is its one answer")
        if "closed" in refused["words"].lower():
            for j in range(refused["at"]):
                if run.events[j]["name"] in CLOSERS and run.events[j]["on"] == refused["on"] is not None:
                    say(j, "through", "T7: %s.%s is refused, closed" % asked)
    out["said"] = [key + word for key, word in words.items()]
    return out


# ---- the workers

_WORKER = {}


def _start(manifest_path, internal_path, fixtures):
    """A worker's tables, read once."""
    G = _generator()
    manifest = json.loads(Path(manifest_path).read_text())
    internal = json.loads(Path(internal_path).read_text()).get("estimators") or []
    G._FIXTURES.clear()
    G._FIXTURES.update(fixtures)
    _WORKER.update(manifest=manifest, classes=Classes(manifest, internal), fixtures=fixtures,
                   lane_manifest=dict(manifest, estimators=list(manifest.get("estimators") or []) + list(internal)))


def _chunk(work):
    """The words (`lane_words`) of one chunk of tests: ("estimators", entries, verify_lanes, member cases) or
    ("functions", entries, verify_lanes)."""
    G, gen = _generator(), _generator().member_schema()
    manifest, lane_manifest = _WORKER["manifest"], _WORKER["lane_manifest"]
    document = {"estimators": work[1], "verify_lanes": work[2], "fixtures": _WORKER["fixtures"]}
    if work[0] == "estimators":
        document["member_cases"] = work[3]
        lanes, _why = G.estimator_lanes(document, dict(gen.FIXTURES), dict(gen.FIT_FORMS), {})
        G.join_member_cases(lanes, document, lane_manifest)
    else:
        lanes = G.function_lanes({"functions": work[1]}, manifest, {})[0] if work[1] else []
        lanes += G.verify_function_lanes(document, lane_manifest, {})
    return [lane_words(_WORKER["classes"], lane) for lane in lanes]


def cores():
    """The cores this process may use."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def _parts(listed, n):
    """`listed` in at most `n` interleaved parts (neighbours cost alike), none empty."""
    return [part for part in (listed[k::n] for k in range(n)) if part]


def read_tests(conformance, functions, manifest_path, internal_path, jobs=0):
    """The words of every verify test, over `jobs` processes (0: every core)."""
    jobs = jobs or cores()
    split = max(1, jobs * 2)
    by_estimator = {}
    for case in conformance.get("member_cases") or []:
        if case.get("estimator"):
            by_estimator.setdefault(case["estimator"], []).append(case)
    lanes = conformance.get("verify_lanes") or []
    work = []
    for part in _parts([("e", e) for e in conformance.get("estimators") or []]
                       + [("v", v) for v in lanes if "function" not in v], split):
        entries, own = [e for w, e in part if w == "e"], [v for w, v in part if w == "v"]
        names = {(e.get("verify") or e).get("estimator") or e["name"] for e in entries}
        names |= {v["verify"].get("estimator") for v in own}
        work.append(("estimators", entries, own, [c for n in sorted(n for n in names if n) for c in by_estimator.get(n, [])]))
    for part in _parts([("e", f) for f in functions.get("functions") or []]
                       + [("v", v) for v in lanes if "function" in v], split):
        work.append(("functions", [f for w, f in part if w == "e"], [v for w, v in part if w == "v"]))
    start = (str(manifest_path), str(internal_path), conformance.get("fixtures") or {})
    if jobs == 1:
        _start(*start)
        parts = [_chunk(w) for w in work]
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(work) or 1), initializer=_start, initargs=start) as pool:
            parts = list(pool.map(_chunk, work))
    return [words for part in parts for words in part]


# ---- the table

def case_values(classes, member_cases):
    """{(class, method): [C conformance member cases that state a value of its answer]}."""
    out = {}
    for case in member_cases or []:
        if not case.get("estimator") and not case.get("calls"):
            continue
        cls_of = {"$self": classes.built(case.get("estimator") or "")}
        for call in case.get("calls") or []:
            if call.get("refusal"):
                continue
            if call.get("op") == "make" and call.get("as"):
                cls_of[call["as"]] = classes.built(call.get("name") or "")
            if call.get("op") == "method" and states_value(call.get("expect")):
                cls = cls_of.get(call.get("on") or "$self")
                if cls:
                    out.setdefault((cls, call.get("name")), []).append("%s.%s" % (case.get("lane"), case.get("name")))
    return out


def release_checks(exempt):
    """{function: "its native check: why no verify test does"} of the RELEASE_CHECKS that the exemptions ({name: (class,
    reason)}, check_verify_coverage.py `read_exempt`) list as part of the verify itself. One not listed there has no such
    reason and stays owed."""
    return {name: "%s: %s" % (check, exempt[name][1]) for name, check in RELEASE_CHECKS.items()
            if exempt.get(name, ("",))[0] == "verification-tool"}


def table_rows(manifest, tests, cases, released=None):
    """The rows (COLUMNS) of the manifest's methods, named constructors and functions, and of the shared methods.
    `released`: `release_checks`' answer."""
    names = {t["name"]: t for t in tests}
    said = {("function", "", path): {"release": [(text, "")]} for path, text in (released or {}).items()}
    for t in tests:
        twin = names.get(t["same_as"])
        for kind, cls, name, status, rule in t["said"]:
            if status == "digest" and t["twin"] == (kind, cls, name) and twin is not None and twin["judged"]:
                status, rule = "through", "T3: same_as " + twin["name"]
            said.setdefault((kind, cls, name), {}).setdefault(status, []).append((t["name"], rule))

    def row(kind, name, family, key, c_cases=()):
        found = said.get(key, {})
        status = next((s for s in STATUSES if found.get(s)), "none")

        def listed(items):
            words = ["%s (%s)" % (n, r) if r else n for n, r in items[:NAMES_KEPT]]
            return "; ".join(words) + (" (+%d)" % (len(items) - NAMES_KEPT) if len(items) > NAMES_KEPT else "")
        return dict(zip(COLUMNS, [kind, name, family, status] + [listed(found.get(s, [])) for s in STATUSES[:5]]
                        + [listed([(c, "") for c in c_cases])]))

    rows = []
    for e in manifest.get("estimators") or []:
        family = e.get("family") or "-"
        if e.get("constructs") and not e.get("methods"):
            rows.append(row("constructor", e["name"], family, ("make", e["name"], "")))
        for m in e.get("methods") or []:
            rows.append(row("method", "%s.%s" % (e["name"], m["name"]), family, ("method", e["name"], m["name"]),
                            cases.get((e["name"], m["name"]), ())))
    for f in manifest.get("functions") or []:
        family = "fn:" + ((f.get("module") or "").split(".")[0] or "mojolearn")
        rows.append(row("function", f["path"], family, ("function", "", f["path"])))
    for name in SHARED:
        rows.append(row("shared", "*." + name, "shared", ("shared", "*", name)))
    return rows


def table_text(rows):
    """The TSV: a comment line, the header, the rows."""
    lines = ["# written by tools/ops/check_verify_coverage.py --methods; the words: tools/ops/verify_method_coverage.py",
             "\t".join(COLUMNS)]
    lines += ["\t".join(row[c].replace("\t", " ").replace("\n", " ") for c in COLUMNS) for row in rows]
    return "\n".join(lines) + "\n"


def summary_lines(rows, tests):
    """One line a family (its methods and functions by status, the least judged first), then the totals."""
    families = {}
    for row in rows:
        counts = families.setdefault(row["family"], dict.fromkeys(STATUSES, 0))
        counts[row["status"]] += 1
    total = dict.fromkeys(STATUSES, 0)

    def owed(counts):
        return counts["digest"] + counts["executed"] + counts["none"]
    lines = []
    for family, counts in sorted(families.items(), key=lambda item: (-owed(item[1]), item[0])):
        for s in STATUSES:
            total[s] += counts[s]
        lines.append("%-22s %5d  owed %5d  %s" % (family, sum(counts.values()), owed(counts),
                                                  "  ".join("%s %d" % (s, counts[s]) for s in STATUSES)))
    lines.append("check_verify_coverage --methods: %d rows of %d verify tests: %s; owed %d; %d calls unresolved" % (
        len(rows), len(tests), ", ".join("%s %d" % (s, total[s]) for s in STATUSES), owed(total),
        sum(t["unresolved"] for t in tests)))
    return lines


def owed_names(rows):
    """{name: status} of the rows nothing judges, directly, through a named test or by a named release check."""
    return {row["name"]: row["status"] for row in rows if row["status"] not in ("judged", "through", "release")}


def ratchet_problems(owed, listed):
    """The findings against the committed list of names still owed: a name owed and not listed, a listed name no longer
    owed (or gone). The list only shrinks."""
    out = ["VERIFY_METHOD_UNJUDGED %s: %s, and tools/ops/verify_methods_owed.tsv does not list it: state its value in "
           "a verify test" % (name, status) for name, status in owed.items() if name not in listed]
    return out + ["VERIFY_METHOD_STALE %s: judged now, or no public name: remove it from tools/ops/"
                  "verify_methods_owed.tsv" % name for name in sorted(listed) if name not in owed]


def read_owed(path):
    """The names of a committed list (name, then a status that is only for the reader), or None when there is none."""
    path = Path(path)
    if not path.exists():
        return None
    return {line.split("\t")[0] for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")}


def owed_text(owed):
    """The committed list's text."""
    return ("# The public methods and functions no verify test judges yet, by check_verify_coverage.py --methods\n"
            "# --write-owed. The check refuses a name owed and not listed here, and a name listed and no longer owed.\n"
            + "".join("%s\t%s\n" % item for item in sorted(owed.items())))


def read_all(jobs=0):
    """(rows, tests) of this tree."""
    import check_verify_coverage  # (the reader of the exemptions, which imports this module for its own mode)
    G = _generator()
    conformance, functions = G.load_conformance()
    manifest = json.loads(G.MANIFEST.read_text())
    internal = json.loads(G.INTERNAL.read_text()).get("estimators") or []
    tests = read_tests(conformance, functions, G.MANIFEST, G.INTERNAL, jobs)
    released = release_checks(check_verify_coverage.read_exempt(check_verify_coverage.EXEMPT)[0])
    return table_rows(manifest, tests, case_values(Classes(manifest, internal), conformance.get("member_cases")),
                      released), tests
