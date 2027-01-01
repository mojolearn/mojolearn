# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE DERIVATIVE RULES OF ESTIMATORS' METHODS HAVE IN COMMON, ONCE (lane w1110e; AGENTS.md "Where a body lives", "No
duplicates"; autograd/rule_door.mojo THE RULE INTERFACE; docs/plans/SCIENTIFIC_COMPOSITION.md part (f), of lanes w887 to w1106h, whose
statements these are): `MemberFamily`, what one family says of the rules of ITS classes, and `member_rows_of`, which answers the
rule door's questions about a class's method from it, as autograd/rule_family.mojo answers those about a function. A family's rows
of classes (`<family>/rule_rows_<name>.mojo`) are one table of lines, one struct of this trait and one function. This module
imports no family: it is part of the kit a rule is written with.

THE GRADIENT OF A FITTED MAP with respect to its input X, one line of text a method, written as a program of session operations with
autograd/function_rule_kit.mojo. The fitted numbers a rule needs are the state's own attributes, read by estimator nodes of the
rule's forward program (autograd/member_node.mojo), so there is no second reader of a state and no copy of an estimator's
mathematics. G is the gradient of the answer Y, and THE FORMS EVERY FAMILY HAS are

  over      Y = (X - a) / s          dX = G / s
  times     Y = X s + a              dX = G s
  scaled    the matrix scaled by its own columns, a scaler's fit_transform (autograd/function_rule_scaled.mojo)
  project   Y = (X - m) C^T          dX = G C            (C has one row an answer's column; whitened: G / sqrt(v) first)
  expand    Y = X C + m              dX = G C^T          (whitened: times sqrt(v))
  linear    Y = h(Z), Z = X W^T + b  dX = (G * h'(Z)) W, h by its link:
      identity       h' = 1
      exp            h' = Y
      tweedie        exp, or the identity where the class's own rule for `link` and `power` says so
      logistic       two classes: dZ = (G1 - G0) Y0 Y1; more: dZ = Y (G - sum(G Y)) (sigmoid, softmax)
      log_logistic   two classes: dZ = G1 P0 - G0 P1; more: dZ = G - P sum(G), P = exp(Y)
      sigmoid        dZ = G Y (1 - Y), each output its own
  matrix    Y = h(Z), Z = X A + b, A asked of the fitted map itself (autograd/member_rule_kit.mojo `member_matrix`; the
            attribute column names the method that is Z): dX = dZ A^T. Links: identity; exp (dZ = G Y); softmax
            (dZ = Y (G - sum G Y)); log_softmax (dZ = G - softmax sum G); kept (a value that was missing takes none)
  same      Y = X + what does not depend on X: dX = G
  centres   Y_k = |x - c_k|: dX = x sum_k H_k - H C, H = G / Y; refused at Y = 0
  quadratic Y = f (x - m) P (x - m)^T + c, P symmetric, f the link: dX = 2 f G (x - m) P
  stated    the method's own formula, its derivative by autograd/function_rule_state.mojo (THE STATEMENTS below)
  fitted    a stated one that moves with what its state was fitted on alone, never with its X (lane w1249: a tree's answer)
  score     a number made of another method's answers: that method's line after the score's own derivative; distance the
            norm of a matrix less the fitted covariance (autograd/member_rules_score.mojo)
  fit       a FITTED ATTRIBUTE (coef_, intercept_), which moves with the tensors its state was fitted on alone
Any other form is the family's own: `owns` and `whole` (a form that takes an X of any shape and does everything itself: a layer, a
kernel object, a variogram, a spherical transform), `map_rule` (a map of a matrix X), `through_fit` (the fitted numbers move with the
fit's own tensors).

A LINE is: the methods | the form | the fitted attribute that is s, C or W | the construction parameters the rule reads |
the link, or the statement's word. The parameters: with_std and with_scaling (False: the scaler does not divide, dX = G), whiten,
clip with feature_range or the bounds -1 and 1, max_value (with zero_center on both sides, else above only) and clip_bounds (a
clipped value is constant: dX = 0 there and on the bound), link and power. A "#" marks what no parameter holds
(autograd/member_node.mojo `member_rule_values`): "#name" the length of a fitted attribute, which a program must state before it
runs; "#over limit name" 1 where every value of the fitted attribute is above the limit (autograd/member_rule_marks.mojo), a
condition on the state alone, so it is decided when the rule is bound and no recorded call computes it; "#args" stands where the
call names parameters of its own (`member_line_params`).

THE STATEMENTS (form `stated`): the frame of autograd/function_rule_state.mojo around a method whose answer is a formula of its own
arrays, of the arrays its state was fitted on and of the state's attributes. The line's last column is the statement's word. One is
every family's:
  chosen    a selector's fit_transform: the columns it kept, read from the answer: column k of X is answer j where they are equal
            bit for bit in every row (equal columns share). Which columns are kept is constant
the others are the family's (`state_reads`, `state`; `states_whole` and `stated_whole` for one with a frame of its own). WHICH
ARRAYS: the call's own by their names, and "@fit_X" for the rows a state was fitted on (`reads_fit`: the node's last input, autograd/
ops_api.mojo `_member_graph`); of a statement that takes any fit (`reads_any_fit`) "@fit_X", "@fit_y" and "@fit_w", those that are
there. The state itself is no array of the statement: its attributes are read by the forward program and kept, and again by the
guard's. WHAT A STATEMENT READS (`state_reads`), by its name:
  coef_              a fitted attribute
  (X)apply           the state's method apply on the call's X; (@fit_X)apply: on the rows of the fit; (X)kneighbors:1: its
                     visible output 1; (X,y+1)shap_values: on the call's X and its labels y one further on;
                     (@fit)drawn_rows: on the rows, the targets and, where there are some, the weights of the fit
  [rows_             a list attribute of items of one extent, dims [items, extent], as rows
  @output 1          visible output 1 of the call itself
  #name              before any of these: whole numbers, read as float values

NO RULE, so that a backward that needs one is refused by name before a gradient is written: every method that has no line (a map
that is piecewise constant or drawn at random has no derivative and never gets one: ensemble/rule_rows_reasons.mojo says which
mathematics); an X that is no matrix, but for a form that takes one; a setting given as a tensor (autograd/member_node.mojo) that no
rule reads.

A RULE'S NUMBER is `first()` plus its line; the families' numbers do not overlap (MEMBER_WIDTH each), for the single library asks
each family whether a number is its own.

CARE: a line is found by one pass over the family's table, once per node per session; the programs are built once per node, set of
shapes and set of parameters. A recorded call of a ruled method pays one attribute read per attribute its rule names (one call of the
library, of the attribute's size), for `matrix` one call of the estimator on d + 1 rows, and nothing when no gradient is asked.
State: none. Unsafe memory operations: none."""
from core.float_text import decimal_float64
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_constants_of, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_scaled import scaled_by_columns
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, stated_close
from autograd.member_rule_kit import (
    member_class_pull, member_items, member_keep, member_kept, member_link_of, member_link_pull, member_matrix, member_method,
    member_method_of_fit, member_method_one_on, member_method_output, member_over,
    member_read, member_refuse, member_setting_refuse,
)
from autograd.member_rules_score import member_distance_rule, member_score_inner, member_score_programs, member_score_x
from autograd.rule_door import RuleAsk, RuleMade, RULE_FIT_SETTINGS, RULE_FIT_X, RULE_FIT_XLW, RULE_FIT_XYW
from autograd.rule_door import RULE_FIT_XY_KEYED, RULE_FIT_XYW_KEYED, RULE_T_LINES, RULE_T_VALUES
from autograd.rule_door import RULE_OP_COMPOSED, RULE_OP_FIT_KEYS, RULE_OP_MEMBER
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_text import rule_cut, rule_row
from autograd.rule_door import RULE_FIT_INPUT, RULE_FIT_NAMED
from core.member_schema_types import SchemaValue

#: the first number of a class's rule, and how many numbers each family of classes has: a table holds fewer lines than that
comptime MEMBER_FIRST = 9000
comptime MEMBER_WIDTH = 100

#: before the name of a read in `state_reads`: not an attribute but the state's method of that name on X
comptime ANSWERS_OF_X: StaticString = "(X)"
#: the same of the rows the state was fitted on; a list attribute; an output of the call; whole numbers (lane w1249)
comptime ANSWERS_OF_FIT: StaticString = "(@fit_X)"
comptime ANSWERS_OF_ALL: StaticString = "(@fit)"  # (audit w1249a: of the fit's rows, targets and weights)
comptime ANSWERS_ONE_ON: StaticString = "(X,y+1)"
comptime _LISTED: StaticString = "["
comptime _OF_CALL: StaticString = "@output "
comptime _WHOLE: StaticString = "#"
#: the rows a state was fitted on, among a statement's arrays; its target or labels; its sample weights
comptime MEMBER_FIT_ROWS = "@fit_X"
comptime MEMBER_FIT_TARGET = "@fit_y"
comptime MEMBER_FIT_WEIGHTS = "@fit_w"
comptime _MOST_COMPARED = 67108864
#: before the name of a setting of the state that is a tensor, among a statement's arrays (`MemberFamily.reads_settings`)
comptime MEMBER_SETTING = "@set:"


trait MemberFamily:
    @staticmethod
    def first() -> Int:
        """The number of the family's first line: MEMBER_FIRST plus its place times MEMBER_WIDTH."""
        ...

    @staticmethod
    def lines() -> StaticString:
        """The family's table (module note, A LINE)."""
        ...

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds for the method `name` in place of the general sentence; "": the general one. Error path only."""
        return String("")

    @staticmethod
    def through() -> String:
        """Which rules go through a fit, for the general sentence; "": none of the family's."""
        return String("")

    @staticmethod
    def constants() -> StaticString:
        """THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (autograd/function_rule_kit.mojo `rule_constants_of`)."""
        return ""

    @staticmethod
    def reads_empty() -> StaticString:
        """The construction parameter whose empty list the family's rules read (autograd/rule_family.mojo `reads_empty`); "": none."""
        return ""

    @staticmethod
    def composed() -> StaticString:
        """The classes whose answers are made of their members' (autograd/member_compose.mojo THE LINE), a line a form; "": none."""
        return ""

    @staticmethod
    def fit_keys(name: String) raises -> List[String]:
        """The construction parameters a rule through the fit of `name`'s class reads, beside its line's."""
        return List[String]()

    @staticmethod
    def owns(form: String) -> Bool:
        """Whether `form` is one of the family's that does everything itself (`whole`)."""
        return False

    @staticmethod
    def whole(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
        """The programs of a method whose form the family `owns`; False: none for this call."""
        return False

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        """The programs of a form of the family's own on a matrix X (n, d) whose answer has one or two axes (c columns)."""
        return False

    @staticmethod
    def through_fit(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
        """The rule of the call's method through its state's fit; `x` < 0: the node is a fitted attribute. False: none."""
        return False

    @staticmethod
    def states_whole(word: String) -> Bool:
        """Whether statement `word` has a frame of its own (`stated_whole`)."""
        return False

    @staticmethod
    def stated_whole(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
        return False

    @staticmethod
    def reads_fit(word: String) -> Bool:
        """Whether statement `word` is one of the rows its state was fitted on ("@fit_X")."""
        return False

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        """Whether statement `word` takes whatever its state was fitted on, tensors or none: rows ("@fit_X"), rows and a target or
        labels ("@fit_y"), sample weights ("@fit_w"). It asks which of them are there (lane w1249)."""
        return False

    @staticmethod
    def reads_values(word: String) -> Bool:
        """Whether statement `word` reads a tensor given for a keyword of its method ({"@value": i}: kriging's xpoints) as an array of
        its own, by the keyword's name (lane w1249; autograd/rule_door.mojo RULE_T_VALUES)."""
        return False

    @staticmethod
    def output_of(word: String) -> Int:
        """The visible output of its method that statement `word` is (lane w1249: the distances after the rows' numbers); -1: any, and
        the statement reads which (`call.output`)."""
        return 0

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        """What statement `word` reads of the state (module note, WHAT A STATEMENT READS), and the extents; False: no rule for these
        arguments."""
        return True

    @staticmethod
    def reads_named_fit(word: String) -> Bool:
        """Whether statement `word` is one of a fit whose tensors are named one by one (autograd/rule_door.mojo RULE_FIT_NAMED): each
        is an array of the statement under the name "@fit:<argument>", and the fit's other values are its call's values
        "@fit=<argument>"."""
        return False

    @staticmethod
    def reads_settings(word: String) -> Bool:
        """Whether statement `word` moves with the settings its state was made with (an optimizer's rate): each that is a tensor is an
        array of the statement, MEMBER_SETTING and its name."""
        return False

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        """Statement `word`; -1: none for these arguments."""
        return -1


# ================================================================================================ the table
def _line[F: MemberFamily](name: String) raises -> List[String]:
    """The five columns of a method's line."""
    var row = String("")
    _ = rule_row(F.lines(), name, row)
    return rule_cut(row, ord("|"))


def member_line_params[F: MemberFamily](rule: Int, keys: List[String], values: List[SchemaValue]) raises -> List[String]:
    """The construction parameters rule `rule` reads, of a node whose own named values are `keys` and `values`: "#args" of a
    copula's line stays only where the call hands it parameters that take the place of the object's, which the rule then refuses.
    Once per node per session."""
    var rows = rule_cut(String(F.lines()), ord("\n"))
    var columns = rule_cut(rows[rule - F.first()], ord("|"))
    var kept = List[String]()
    if columns[3].byte_length() == 0:
        return kept^
    var named = False
    for k in range(len(keys)):  # small-loop(the node's named values)
        named = named or (keys[k] == "args" and len(values[k].numbers) > 0)
    var wanted = rule_cut(columns[3], ord(","))
    for k in range(len(wanted)):  # small-loop(a rule's parameters: one to four)
        if named or wanted[k] != "#args":
            kept.append(wanted[k].copy())
    return kept^


def _member_words[F: MemberFamily](name: String) raises -> String:
    """What the refusal of a backward through a method of one of the family's classes adds, "" for a method without a line and
    without words of its own (ensemble/rule_rows_reasons.mojo then says why). Error path only."""
    var view = name.as_bytes()
    if len(view) == 0 or Int(view[0]) < ord("A") or Int(view[0]) > ord("Z"):
        return String("")
    var own = F.words(name)
    if own.byte_length() > 0:
        return own^
    var row = String("")
    if rule_row(F.lines(), name, row) < 0:
        return String("")
    var words = String(". Its rule serves the gradient with respect to a matrix X, for the settings whose map it states. ")
    var through = F.through()
    if through.byte_length() == 0:
        return words + "No rule of its kind goes through a fit: fit it on detached tensors, and give its settings as numbers"
    return words + "Through the fit itself the rules are " + through


struct MemberRows[F: MemberFamily](RuleFamily):
    """A family of classes as autograd/rule_family.mojo asks a family: FIND, BUILD and WORDS of a method."""
    @staticmethod
    def find(name: String) raises -> Int:
        var row = String("")
        var line = rule_row(Self.F.lines(), name, row)
        return -1 if line < 0 else Self.F.first() + line

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= Self.F.first() and rule < Self.F.first() + MEMBER_WIDTH

    @staticmethod
    def traits(rule: Int) -> Int:
        # (lane w1249) by the line's last column, the statement's word; once per method's path per session
        try:
            var columns = rule_cut(rule_cut(String(Self.F.lines()), ord("\n"))[rule - Self.F.first()], ord("|"))
            if len(columns) == 5 and Self.F.reads_values(columns[4]):
                return RULE_T_VALUES | RULE_T_LINES
        except:
            pass
        return 0

    @staticmethod
    def words(name: String) raises -> String:
        return _member_words[Self.F](name)

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(Self.F.constants(), call)

    @staticmethod
    def reads_empty() -> StaticString:
        return Self.F.reads_empty()

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _member_programs[Self.F](call, r)


def member_rows_of[F: MemberFamily](operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the classes of family `F` to one question of the rule door. True: the question was this family's: beside a
    function's, RULE_OP_MEMBER of a node whose rule is one of its lines and RULE_OP_FIT_KEYS of a class whose fit has a rule (a
    node of no line, and a class without such a fit, read what the asker made: no parameter, no mark)."""
    if operation == RULE_OP_MEMBER:
        if not MemberRows[F].holds(ask.rule):
            return False
        made.ruled = True
        made.names = member_line_params[F](ask.rule, ask.keys, ask.values)
        return True
    if operation == RULE_OP_FIT_KEYS:
        made.names = F.fit_keys(ask.name)
        return len(made.names) > 0
    if operation == RULE_OP_COMPOSED:
        return rule_row(F.composed(), ask.name, made.text) >= 0
    return rule_rows_of[MemberRows[F]](operation, ask, made)


# ================================================================================================ the programs
def _member_programs[F: MemberFamily](call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of an estimator's method into `r`; False: no rule for this call (module note). The call's named values are the
    state's construction parameters (autograd/ops_api.mojo `_member_graph`)."""
    var columns = _line[F](call.name)
    if columns[1] == "stated" or columns[1] == "fitted":  # lane w1106: the method's own formula
        return _stated_rule[F](call, r, columns[4], call.array("@state"), call.whole("@fit", 0))
    if columns[1] != "score" and columns[1] != "distance":
        return _method_rule[F](call, r, columns)
    # lane w1106: a score, the rule of the method it is made of after its own derivative (autograd/member_rules_score.mojo)
    var x = member_score_x(call)
    var state = call.array("@state")
    if x < 0 or state < 0 or call.output != 0 or call.in_ids[x] or call.complex or call.in_shapes[x].ndim != 2:
        return False
    if call.named("@fit"):  # (a score through the fit: the predictions' own node, then metrics.r2_score, has that rule)
        return member_setting_refuse(call, r)
    if columns[1] == "distance":
        return member_distance_rule(call, r, x, state)
    var inner = member_score_inner(call, columns[2], columns[4], x, state)
    if inner.out_shape.ndim == 0:
        return False
    var needs: List[Bool] = [False, True]
    var build = RuleBuild(inner, needs)
    if not _method_rule[F](inner, build, _line[F](inner.name)):
        return False
    build.finish()
    return member_score_programs(call, r, columns[2], columns[4], x, state, inner, build)


def _method_rule[F: MemberFamily](call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
    """The programs of a method by its line's form (every one but a score and a statement)."""
    if F.owns(columns[1]):
        return F.whole(call, r, columns)
    var x = call.array("X")
    var state = call.array("@state")
    if columns[1] == "fit":
        # lane w1100: a FITTED ATTRIBUTE (coef_, intercept_) has no X: it is differentiable only through its state's fit,
        # in the tensors the state was fitted on
        if state < 0 or call.output != 0 or call.complex or not call.named("@fit"):
            return False
        # (settings given as tensors: a fit's rule may read one, the penalty's strength, where the state was fitted
        # since: "@fit" above RULE_FIT_SETTINGS, audit w1100a; any other is refused by its name, audit w1097a)
        if call.whole("@fit", 0) <= RULE_FIT_SETTINGS and member_setting_refuse(call, r):
            return True
        if F.through_fit(call, r, -1, state):
            return True
        return member_setting_refuse(call, r)
    if x < 0 or state < 0 or call.output != 0 or call.in_ids[x]:
        return False
    var plain = (call.in_shapes[x].ndim == 2 and call.out_shape.ndim >= 1 and call.out_shape.ndim <= 2
                 and not call.complex)
    if call.named("@fit"):  # (inputs more: the state was fitted on tensors that require a gradient)
        # (or made with settings that do: named in the refusal, audit w1097a; but for the one a fit's rule reads, the
        # penalty's strength of a state fitted since: "@fit" above RULE_FIT_SETTINGS, audit w1100a)
        if call.whole("@fit", 0) <= RULE_FIT_SETTINGS and member_setting_refuse(call, r):
            return True
        if plain and F.through_fit(call, r, x, state):
            return True
        return member_setting_refuse(call, r)
    if not plain:
        return False
    if len(call.in_shapes) != 2:  # (a second array: only a map that adds what does not depend on X, and X's part alone)
        for i in range(len(call.in_shapes)):  # small-loop(the call's inputs)
            if i != x and r.wants(i):
                return False
        if columns[1] != "same":
            return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var c = call.out_shape.d[1] if call.out_shape.ndim == 2 else 1
    ref form = columns[1]
    if form == "scaled":  # (a scaler fitted on the rows it scales: audit w1097a)
        return scaled_by_columns(call, r, x, columns[4], False)
    if form == "linear":
        return _linear(call, r, x, state, columns[2], columns[4], n, d)
    if form == "over" or form == "times":
        return call.out_shape.ndim == 2 and _scale(call, r, x, state, form == "over", columns[2], d)
    if form == "project" or form == "expand":
        return call.out_shape.ndim == 2 and _project(call, r, x, state, form == "project", columns[2], d, c)
    if form == "matrix":
        return _matrix(call, r, x, state, columns[2], columns[4], n, d, c)
    if form == "same":
        var g = r.gradient()
        r.give(x, g)
        return True
    if form == "centres":
        return _centres(call, r, x, state, columns[2], d, c)
    if form == "quadratic":
        return _quadratic(call, r, x, state, columns[2], columns[4], n, d)
    return F.map_rule(call, r, columns, x, state, n, d, c)


def _scale(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, over: Bool, attribute: String, d: Int) raises -> Bool:
    """A scaler, one factor a column, and its clip: a clipped answer lies on a bound, where the answer is constant."""
    var divides = call.truth("with_std", True) and call.truth("with_scaling", True)
    var low = Float32(-1)
    var high = Float32(1)
    var floored = True
    var clips = call.truth("clip", False)
    var bounds = call.at("feature_range")
    if bounds >= 0:
        if len(call.values[bounds].numbers) != 2:
            return False
        low = Float32(call.values[bounds].numbers[0])
        high = Float32(call.values[bounds].numbers[1])
    if call.at("max_value") >= 0:
        clips = True
        high = Float32(call.real("max_value", 0.0))
        low = -high
        floored = call.truth("zero_center", True)  # (Scanpy's: an uncentred answer is clipped above only)
    var factor = -1
    if divides:
        factor = member_keep(r, call, state, attribute, [d])
    var y = -1
    if clips:
        y = r.keep_answer()
    var g = r.gradient()
    if factor >= 0:
        g = r.backward.div(g, factor) if over else r.backward.mul(g, factor)
    if clips:
        var most = r.backward.number(y, high)
        var free = r.backward.compare(RULE_LT, y, most)
        if floored:
            var least = r.backward.number(y, low)
            var above = r.backward.compare(RULE_GT, y, least)
            free = r.backward.mul(above, free)
        g = r.backward.mul(g, free)
    r.give(x, g)
    return True


def _asks_over(call: RuleCall) -> Bool:
    """Whether the rule's line names a condition "#over limit name" on the state."""
    for k in range(len(call.keys)):  # small-loop(a rule's parameters: one to four)
        if call.keys[k].startswith("#over "):
            return True
    return False


def _project(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, project: Bool, attribute: String, d: Int, c: Int) raises -> Bool:
    """A projection on the rows of `attribute`, or the expansion back from them, whitened or not."""
    var rows = c if project else d
    var kept = member_keep(r, call, state, attribute, [rows, d if project else c])
    var spread = -1
    if call.truth("whiten", False):
        var variance = member_read(r.forward, call, state, "explained_variance_", [rows])
        var root = r.forward.sqrt(variance)
        spread = member_kept(r, root)
        # PCA leaves a component whose singular value is below 1e-10 unscaled, both ways (core/classical_host_predict.mojo
        # HOST_WHITEN_SKIP_ZERO): its factor is not the root of its variance there. IncrementalPCA divides by 0, and its
        # inverse multiplies by it, which is right, so its line names no condition. A fact of the state alone: decided here, not
        # at each call
        if _asks_over(call) and not member_over(call):
            member_refuse(r, String("a component whose variance is 0 is not whitened"))
    var g = r.gradient()
    if project:
        if spread >= 0:
            g = r.backward.div(g, spread)
        var pulled = r.backward.matmul(g, kept)
        r.give(x, pulled)
        return True
    var turned = r.backward.transpose(kept)
    var back = r.backward.matmul(g, turned)
    if spread >= 0:
        back = r.backward.mul(back, spread)
    r.give(x, back)
    return True


def _linear(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, link: String, n: Int,
            d: Int) raises -> Bool:
    """A linear model's answer through its link (the link's own part is autograd/member_rule_kit.mojo `member_link_of`
    and `member_link_pull`, which the rule through the model's fit reads too: lane w1100, one body)."""
    var form = member_link_of(call, link)
    if not form.served:
        return False
    var targets = form.targets
    var weights = member_keep(r, call, state, attribute, [targets, d])
    var y = -1
    if form.reads_answer():
        y = r.keep_answer()
    var g = r.gradient()
    var dz = member_link_pull(r.backward, call, form, g, y)
    var rows = r.backward.reshape(dz, [n, targets])
    var pulled = r.backward.matmul(rows, weights)
    r.give(x, pulled)
    return True


def _matrix(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, method: String, link: String, n: Int, d: Int,
            c: Int) raises -> Bool:
    var marker = call.at("missing_values")
    if marker >= 0 and call.values[marker].number == call.values[marker].number:
        return False  # (a number that stands for a missing one: the map is not affine at it)
    if call.at("binarize") >= 0:
        return False  # (the values are compared with a threshold first: piecewise constant)
    var smoothing = call.at("alpha")
    if smoothing >= 0:
        # (naive Bayes with nothing smoothed: a log probability is -inf and a count of 0 leaves it out, no affine map)
        ref given_alpha = call.values[smoothing]
        if len(given_alpha.numbers) == 0 and given_alpha.number == 0.0:
            return False
        for k in range(len(given_alpha.numbers)):  # small-loop(one smoothing a feature, once per binding)
            if given_alpha.numbers[k] == 0.0:
                return False
    if call.text("pooling_func", String("mean")) != "mean":
        return False  # (the largest, the smallest, the middle column of a group: which one is a choice)
    var name = method.copy() if method.byte_length() > 0 else String(call.name[byte=call.name.rfind(".") + 1:])
    var a = member_matrix(r.forward, call, state, name, d, c)
    var held = member_kept(r, a)
    var y = -1
    if link == "exp" or link == "softmax" or link == "log_softmax":
        y = r.keep_answer()
    var given = -1
    if link == "kept":
        given = r.keep_input(x)
    var g = r.gradient()
    var dz = g
    if link == "exp":
        dz = r.backward.mul(g, y)
    elif y >= 0:
        dz = member_class_pull(r.backward, g, y, link == "log_softmax")
    var rows = r.backward.reshape(dz, [n, c])
    var turned = r.backward.transpose(held)
    var back = r.backward.matmul(rows, turned)
    if given >= 0:
        var there = r.backward.compare(RULE_EQ, given, given)  # 0 for a NaN
        back = r.backward.mul(back, there)
    r.give(x, back)
    return True


def _centres(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, d: Int, c: Int) raises -> Bool:
    """The Euclidean distance to each centre, whose slope is (x - c) / |x - c|: none on a centre, refused in words there."""
    if call.out_shape.ndim != 2:
        return False
    var centres = member_keep(r, call, state, attribute, [c, d])
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    var h = r.backward.div(g, y)
    var total = r.backward.sum(h, [1])
    var away = r.backward.mul(given, total)
    var towards = r.backward.matmul(h, centres)
    var back = r.backward.sub(away, towards)
    r.give(x, back)
    r.refuse_answer(True, String("a row lies on a centre, where its distance has no derivative"))
    return True


def _quadratic(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, factor: String, n: Int,
               d: Int) raises -> Bool:
    if call.out_shape.ndim != 1:
        return False
    var middle = member_keep(r, call, state, attribute, [1, d])
    var precision = member_keep(r, call, state, String("get_precision"), [d, d])
    var given = r.keep_input(x)
    var g = r.gradient()
    var off = r.backward.sub(given, middle)
    var pulled = r.backward.matmul(off, precision)
    var column = r.backward.reshape(g, [n, 1])
    var weighted = r.backward.mul(pulled, column)
    var back = r.backward.scale(weighted, Float32(2.0 * decimal_float64(factor)))
    r.give(x, back)
    return True


# ================================================================================================ the statements
def member_fit_tensors(given: Int) -> Int:
    """How many of the fit's tensors follow the node's inputs, for what the state was fitted on (`reads_any_fit`): none; the rows; with
    the target or the labels; with the sample weights."""
    if given == 0:
        return 0
    if given == RULE_FIT_X:
        return 1
    return 3 if given == RULE_FIT_XYW or given == RULE_FIT_XLW or given == RULE_FIT_XYW_KEYED else 2


def _stated_rule[F: MemberFamily](call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
    """The programs of the method's statement `word` into `r`; False: no rule for this call. `given`: what the state was fitted on
    ("@fit": RULE_FIT_X for rows alone), 0 for a state that depends on no tensor."""
    if F.states_whole(word):  # lane w1106d: a forecast through its fit's optimum
        return F.stated_whole(call, r, word, state, given)
    var wanted = F.output_of(word)
    if state < 0 or (wanted >= 0 and call.output != wanted) or call.complex:
        return False
    var through = F.reads_fit(word)
    var any = F.reads_any_fit(word)
    var named = given == RULE_FIT_NAMED and F.reads_named_fit(word)
    if named:
        through = False
        any = False
    var keyed = given == RULE_FIT_XY_KEYED or given == RULE_FIT_XYW_KEYED
    if any and (given < 0 or (given > RULE_FIT_XLW and not keyed) or (given == 0 and call.named("@fit"))):
        return member_setting_refuse(call, r)
    if not any and not named and through != (given == RULE_FIT_X):
        return member_setting_refuse(call, r)
    # the call without its state, and with the rows of the fit by a name of their own
    var keys = List[String]()
    var inputs = List[Int]()
    for k in range(len(call.array_keys)):  # small-loop(the call's arrays)
        if call.array_inputs[k] != state:
            keys.append(call.array_keys[k].copy())
            inputs.append(call.array_inputs[k])
    if through:
        keys.append(String(MEMBER_FIT_ROWS))
        inputs.append(len(call.in_shapes) - 1)
    if any:
        var fitted: List[String] = [String(MEMBER_FIT_ROWS), String(MEMBER_FIT_TARGET), String(MEMBER_FIT_WEIGHTS)]
        var count = member_fit_tensors(given)
        for k in range(count):  # small-loop(the fit's tensors: at most three)
            keys.append(fitted[k].copy())
            inputs.append(len(call.in_shapes) - count + k)
    if named:
        _named_arrays(call, keys, inputs)
    if given == RULE_FIT_SETTINGS and F.reads_settings(word):
        _setting_arrays(call, keys, inputs)
    for k in range(len(inputs)):  # small-loop(as above)
        # (labels a selector was given are names: no part of the formula; those of a fit are read as numbers)
        if call.in_ids[inputs[k]] and keys[k] != "y" and keys[k] != MEMBER_FIT_TARGET and not keys[k].startswith(RULE_FIT_INPUT):
            return False
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, call.output,
                       False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    own.arguments = call.arguments.copy()  # lane w1249: a method's own keywords, as they were written (once per binding)
    var names = List[String]()
    var dims = List[List[Int]]()
    if word != "chosen" and not F.state_reads(call, word, names, dims):
        return False
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, own, r, side, state, names, dims)
        var y = _chosen(own, s) if word == "chosen" else F.state(own, s, word)
        if y < 0:
            return False
        try:
            stated_close(own, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def _named_arrays(call: RuleCall, mut keys: List[String], mut inputs: List[Int]):
    """The tensors the call's state was fitted on, as arrays of a statement: "@fit:<argument>" and the node's input (autograd/
    rule_door.mojo RULE_FIT_NAMED): they are the node's last inputs, in the order of their marks."""
    var names = List[String]()
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k].startswith(RULE_FIT_INPUT):
            names.append(call.keys[k].copy())
    var first = len(call.in_shapes) - len(names)
    for k in range(len(names)):  # small-loop(a fit's arrays)
        keys.append(names[k].copy())
        inputs.append(first + k)


def _setting_arrays(call: RuleCall, mut keys: List[String], mut inputs: List[Int]):
    """The settings the call's state was made with that are tensors, as arrays of a statement under their marks "@set:<name>"
    (autograd/ops_api.mojo `_member_settings_named`): the node's last inputs, each at the place its mark's number says."""
    var count = 0
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k].startswith(MEMBER_SETTING):
            count += 1
    for k in range(len(call.keys)):  # small-loop(as above)
        if call.keys[k].startswith(MEMBER_SETTING):
            keys.append(call.keys[k].copy())
            inputs.append(len(call.in_shapes) - count + Int(call.values[k].number))


def _opened(call: RuleCall, own: RuleCall, mut r: RuleBuild, side: Int, state: Int, names: List[String],
            dims: List[List[Int]]) raises -> RuleStatement:
    """`stated_open` (autograd/function_rule_state.mojo) with the state's attributes `names` for the function's other outputs."""
    var s = RuleStatement(own, side)
    for k in range(len(own.array_keys)):  # small-loop(the statement's arrays)
        s.needs.append(r.wants(own.array_inputs[k]))
    if side == 0:
        for k in range(len(own.array_keys)):  # small-loop(as above)
            s.given.append(r.keep_input(own.array_inputs[k]))
        s.answer = r.keep_answer()
        for k in range(len(names)):  # small-loop(the attributes: none or a few)
            var held = _read_of(r.forward, own, state, names[k], dims[k])
            s.others.append(member_kept(r, held))
        s.g = r.gradient()
        swap(s.p, r.backward)
        _fit_values(own, s)
        return s^
    for k in range(len(own.array_keys)):  # small-loop(as above)
        s.given.append(own.array_inputs[k])
    s.answer = r.n
    for k in range(len(names)):  # small-loop(as above)
        s.others.append(_read_of(r.guard, own, state, names[k], dims[k]))
    swap(s.p, r.guard)
    s.g = s.p.full(own.out_shape.dims(), Float32(1))
    _fit_values(own, s)
    return s^


def _fit_values(own: RuleCall, mut s: RuleStatement) raises:
    """The whole numbers a fit was given (labels, events), as their values: `stated_open` reads a function's the same way. None but
    for a statement of the whole fit."""
    for k in range(len(own.array_keys)):  # small-loop(the statement's arrays)
        if own.array_keys[k].startswith(RULE_FIT_INPUT) and own.in_ids[own.array_inputs[k]]:
            s.given[k] = s.p.values(s.given[k], True)


def _read_of(mut p: RuleProgram, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """One thing a statement reads (module note, WHAT A STATEMENT READS), into a program whose inputs are the node's: the forward's
    and the guard's. `call`: the statement's own, which names the arrays of the fit."""
    if name.startswith(_WHOLE):
        var words = _read_of(p, call, state, String(name[byte=1:]), dims)
        return p.values(words, True)
    if name.startswith(_OF_CALL):
        return p.output(len(call.in_shapes), Int(decimal_float64(String(name[byte=_OF_CALL.byte_length():]))), dims)
    if name.startswith(ANSWERS_ONE_ON):
        return member_method_one_on(p, call, state, call.array("X"), call.array("y"), String(name[byte=ANSWERS_ONE_ON.byte_length():]), dims)
    if name.startswith(ANSWERS_OF_ALL):
        return member_method_of_fit(p, call, state, call.array(MEMBER_FIT_ROWS), call.array(MEMBER_FIT_TARGET), call.array(MEMBER_FIT_WEIGHTS),
                                    String(name[byte=ANSWERS_OF_ALL.byte_length():]), dims)
    if name.startswith(_LISTED):
        var each = List[List[Int]]()
        for _ in range(dims[0]):  # small-loop(the items: a forest's trees)
            each.append([1, dims[1]])
        return p.join(member_items(p, call, state, String(name[byte=1:]), each), 0)
    var of_fit = name.startswith(ANSWERS_OF_FIT)
    if not of_fit and not name.startswith(ANSWERS_OF_X):
        return member_read(p, call, state, name, dims)
    var rows = call.array(MEMBER_FIT_ROWS) if of_fit else call.array("X")
    var method = String(name[byte=(ANSWERS_OF_FIT.byte_length() if of_fit else ANSWERS_OF_X.byte_length()):])
    var colon = method.find(":")
    if colon < 0:
        return member_method(p, call, state, rows, method, dims)
    var which = Int(decimal_float64(String(method[byte=colon + 1:])))
    return member_method_output(p, call, state, rows, String(method[byte=:colon]), which, dims)


def _chosen(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2 or call.out_shape.ndim != 2:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var c = call.out_shape.d[1]
    if call.out_shape.d[0] != n or c < 1 or n * d * c > _MOST_COMPARED:
        return -1
    var still = s.p.reshape(s.hold(x), [n, d, 1])
    var kept = s.p.reshape(s.hold(s.p.reshape(s.answer, [n, c])), [n, 1, c])
    var differ = s.p.sum(s.p.sub(s.p.full([n, d, c], Float32(1)), s.p.compare(RULE_EQ, still, kept)), [0])
    var apart = s.p.reshape(differ, [d, c])
    var same = s.hold(s.p.compare(RULE_EQ, apart, s.p.number(apart, Float32(0))))
    # (a column with a missing value equals none: 0 / 0, which the guard refuses)
    return s.p.div(s.p.matmul(x, same), s.p.sum(same, [0]))
