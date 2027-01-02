# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SOLVE INSIDE A STEP IS A NODE OF THE STEP RECORD (lane w1224, 2026-12-31; Andrew's item 7 of the optimizer's ten,
"optimize composed scientific solver gradients", joined to item 9; the design: ~/mojolearn-evidence/w1224/design.md,
after ~/mojolearn-evidence/w1200/solver_nodes.md).

THE ONE DECISION. A solver's node (integrate.solve_ivp and odeint, the finite-difference solvers of pde, sde.sdeint,
dae.solve_dae, dde.solve_dde, a linear solve through an operator, an optimize solve) has states INSIDE it: the S states
its steps passed through. Its backward walks them last to first, so each one is either RETAINED from the forward or
RECOMPUTED when its turn comes: the decision a fit's step makes of its activations
(autograd/program_step_record.mojo `StepRecord.fate`), at another size. This module is the one statement of it:

  what a family's backward holds of the interior    `SolverRow.holds` (SOLVER_HOLDS_*), one row a function
                                                    (`solver_row`): the table the planner reads
  the stride k: every k-th state kept               `solver_keep`: the caller's `checkpoint_every`, else the family's
                                                    declared default; `solver_root` is the count rule of a fit's own
                                                    checkpointed segments (autograd/program_optimize.mojo
                                                    `checkpoint_segments`, THE COST RULE): ONE function for both
  what is held and what is made again               `SolverStates`: the kept states, the window made again, their
                                                    peak, the steps taken a second time
  which gradients are asked                         SOLVER_ASKS_*: a family's backward does the work of the asked
                                                    gradients alone (THE GRADIENT ASKED, below)
  a node of a description                           `solver_node_of`: the row, the step count where it is a recorded
                                                    word, and the stride, from the node's own integer words

THE FAMILIES' ROWS (each written with the reading of the family's backward; the file is named beside it):
  SOLVER_HOLDS_STRIDE     the finite-difference solvers of pde whose coefficient's gradient is asked (pde/device/
                          pde_adjoint.mojo, pde/host/pde_adjoint_host.mojo: every k-th field kept on a first pass, the k
                          between made again by the solver's own step, word for word; the gradients are the same words for
                          every k); pde's flows, every backward of them, whose steps are not linear (flow/mode_steps.mojo: every k-th
                          state's Fourier coefficients, the root rule); sde.sdeint (sde/solve_body.mojo: every k-th state of a path kept with EVERY step's
                          tick, the k between made again by `sd_step` from the kept state and the ticks; the Brownian path
                          is a function of (seed, path, interval, time) and is asked again, never stored:
                          sde/brownian.mojo). The default where neither the caller nor the record says: pde the root rule
                          (a field is the whole grid: memory is what a long solve runs out of), sde every state (a state
                          is d words of one path, and a recompute is a second forward of the path: paid only by the
                          caller who asks, `checkpoint_every`).
  SOLVER_HOLDS_STEPS      a row every step, none made again, and why no stride exists: integrate.solve_ivp's discrete
                          adjoints (optimize/rules_solvers.mojo, rules_implicit_ivp.mojo WHY THERE IS NO CHECKPOINT COUNT:
                          the controller carries its last error norm and its Jacobian's age from step to step, so a solve
                          restarted at a kept state chooses other lengths); dae.solve_dae (dae/pull_body.mojo: BDF's
                          backward differences and their order are the state between two steps, and they are what a row
                          holds); dde.solve_dde (dde/pull_body.mojo: a later step reads an EARLIER step's row through the
                          delay, so every row is an operand of the steps after it); cde.cdeint (cde/pull_body.mojo: a kept
                          step holds its slopes, the controller's lengths are solve_ivp's own); mechanics.solve_hamiltonian
                          and hamiltonian_nn_solve (mechanics/solve_entry.mojo `mech_integrate_back`: one state a step, or
                          a substep; with adjoint='reversible' the steps are undone and the row is the next one's);
                          pde.shallow_water and
                          pde.spectral_burgers (pde/rules_field_steps.mojo: the rule writes the steps again as a program,
                          which keeps every value to its end).
  SOLVER_HOLDS_INTERVALS  nothing of the steps: the ANSWERED states alone, which are the node's own value, and each
                          interval between two of them is integrated again, backward (the continuous adjoint:
                          optimize/rules_adjoint_ivp.mojo THE MEMORY; solve_ivp with adjoint='continuous', 'BDF', 'LSODA',
                          and integrate.odeint, cde.cdeint with adjoint='continuous' (cde/adjoint_body.mojo)).
                          The unit that is recomputed is the caller's: t_eval.
  SOLVER_HOLDS_ANSWER     nothing of the solve: the answer and the inputs, and the backward is ONE more solve at the
                          answer (the implicit function rule: a linear solve through an operator and the eigenproblems,
                          spectral/rules_operator.mojo; an optimize solve, optimize/rules_optima.mojo, rules_finders.mojo;
                          dae.consistent_initial_conditions; pde's spectral solvers and its solvers whose coefficients are
                          numbers, where the answer is a linear map of the start and its transpose is the function run
                          again, pde/rules_linear_steps.mojo THE GRID).

THE GRADIENT ASKED DECIDES THE WORK (item 2 of the lane; `SOLVER_ASKED_ONLY`):
  no asked gradient passes through the node   no rule is bound and nothing is kept (the families' rules say it of
                                              themselves: "a call that asks no gradient never enters this module and
                                              keeps nothing"; a solve's kept output is asked by a recorded call whose
                                              input requires a gradient and by no other, optimize/rules_implicit_ivp.mojo
                                              WHERE THE STAGES COME FROM), and the record's `flows` is False there:
                                              `solver_node_of(.., flows=False)` answers keep SOLVER_KEEP_NOTHING.
  the initial state's alone                   the parameter sensitivities are not carried: pde's backward keeps NO state
                                              and makes none again (a step's transpose reads the coefficient and the
                                              adjoint, never the field: pde/pde_rates.mojo, every `*_pull_point` writes
                                              `dst` from `lam` and `k` alone; the field feeds the rates' gradient only);
                                              the continuous adjoint integrates [y | a] and not [y | a | q]
                                              (usermodel/lower.mojo, the form "costate").
  -D MOJOLEARN_GRAPH_SOLVER_ASKED_OFF=1 is the off switch: every solver's backward then carries the parameters' part
  whenever the call has parameters, as before this lane. ON BY DEFAULT, by reading (AGENTS.md "Fable judges the
  optimizer's switches"): it only removes work. pde: the gradient in u0 is the same words (the proof is the line above).
  The continuous adjoint: BITS CHANGE for the gradient in y0 of a call whose args take no gradient (the backward
  integration's error norm no longer sees q, so its steps are others; both are the derivative to the solver's
  tolerances, on every column alike).

CARE: a leaf: no import of a module of ours. `solver_keep` and `SolverStates` are asked once a backward call (a handful
of integer operations); `solver_row` and `solver_node_of` once a node when a record is made. Nothing here runs per step,
per state or per element. State: none. UNSAFE MEMORY OPERATIONS: none."""
from std.sys.compile import is_defined

#: a solver's backward does the work of the asked gradients alone (module note THE GRADIENT ASKED). ON by default; the
#: off switch is -D MOJOLEARN_GRAPH_SOLVER_ASKED_OFF=1 (docs/apple-fast/EXPERIMENTS.md)
comptime SOLVER_ASKED_ONLY = not is_defined["MOJOLEARN_GRAPH_SOLVER_ASKED_OFF"]()

#: the operation code of a public function's node (autograd/function_node_words.mojo OPS_FUNCTION: the same number;
#: stated here so that the planner reads a solver's node without compiling the node's words module)
comptime SOLVER_FUNCTION_CODE = 310

#: `SolverRow.holds` (module note THE FAMILIES' ROWS); SOLVER_NO_ROW: the function is no solver with an interior
comptime SOLVER_NO_ROW = -1
comptime SOLVER_HOLDS_ANSWER = 0
comptime SOLVER_HOLDS_INTERVALS = 1
comptime SOLVER_HOLDS_STEPS = 2
comptime SOLVER_HOLDS_STRIDE = 3

#: a striding family's stride where neither the caller nor the record says (`solver_keep`)
comptime SOLVER_DEFAULT_ALL = 0   # every state kept, none made again
comptime SOLVER_DEFAULT_ROOT = 1  # the root rule (`solver_root`) from SOLVER_LEAST states on

#: below this many states a second forward buys too little (k = 3 holds 5 of 9): every state is kept. The fit's own
#: threshold (autograd/program_optimize.mojo `checkpoint_segments`: "Below S = 9 ... no segment")
comptime SOLVER_LEAST = 9

#: `SolverNode.keep` beside a stride: nothing is retained (no gradient flows through the node); the family decides when
#: it runs, by `solver_keep` on the step count it then knows (the count is no recorded word: adaptive steps)
comptime SOLVER_KEEP_NOTHING = 0
comptime SOLVER_KEEP_AT_RUN = -1

#: which gradients a backward is asked for (bits; module note THE GRADIENT ASKED)
comptime SOLVER_ASKS_STATE = 1       # the initial state's (u0, v0, y0, the right-hand side of a linear solve)
comptime SOLVER_ASKS_PARAMETERS = 2  # the parameters' (a coefficient, a rate, args)


@always_inline
def solver_root(count: Int) -> Int:
    """The least k with k * k >= count, at least 1: of `count` states kept every k-th, count / k + k are held at once,
    least here. THE COUNT RULE of a fit's checkpointed segments and of a solver's kept states alike."""
    var k = 1
    while k * k < count:  # small-loop(the square root of a count, once a plan or a backward call)
        k += 1
    return k


@always_inline
def solver_keep(interior: Int, every: Int, unsaid: Int) -> Int:
    """THE STRIDE of a solve of `interior` steps: every k-th state is kept and the k - 1 between two kept ones are made
    again in the backward. `every` > 0 is the caller's word (`checkpoint_every`) and stands, cut to the step count (a
    stride past the last step keeps the start alone); else `unsaid`, the family's declared default (SOLVER_DEFAULT_*).
    1: every state is kept and none is made again."""
    var most = interior if interior > 1 else 1
    if every > 0:
        return every if every < most else most
    if unsaid == SOLVER_DEFAULT_ROOT and interior >= SOLVER_LEAST:
        return solver_root(interior)
    return 1


@always_inline
def solver_segments(interior: Int, keep: Int) -> Int:
    """The segments of `keep` steps that `interior` steps are walked in, one at least: the kept states, one a segment.
    Whole numbers alone (a device thread may ask it)."""
    var count = (interior + keep - 1) // keep
    return count if count > 1 else 1


@fieldwise_init
struct SolverStates(ImplicitlyCopyable, Movable):
    """WHAT ONE BACKWARD OF A STRIDING SOLVE HOLDS AND MAKES AGAIN: the one arithmetic the families' buffers are sized by
    and the planner states a step's peak with. Of the states u_0 .. u_S of `interior` = S steps, states 0, k, 2 k, .. are
    KEPT (one a segment of k steps), and while a segment is walked backward its own states are MADE AGAIN from its kept
    one. Counts of states; a family multiplies by its state's words."""
    #: the steps of the solve (S)
    var interior: Int
    #: the stride k (`solver_keep`), at least 1
    var keep: Int
    #: the kept fields a kept state is (the wave's leapfrog reads two states: each kept one with the one before it)
    var width: Int
    #: the states the window made again holds beside the segment's k (pde: the state before the segment, for the wave,
    #: and the one after its last step, for the implicit step's rates: 2)
    var lead: Int
    #: False: no gradient that reads a state is asked (module note THE GRADIENT ASKED): nothing is kept, nothing is made
    #: again, and the window is the one state the transposed steps are handed
    var walks: Bool

    @always_inline
    def segments(self) -> Int:
        """The segments of k steps the backward walks, the last first; one where nothing is walked."""
        if not self.walks:
            return 1
        return solver_segments(self.interior, self.keep)

    @always_inline
    def stride(self) -> Int:
        """The steps of one segment as the backward's loops count them: k, or every step of the solve at once where
        no state is walked (one segment, whose states are all the one window state)."""
        if not self.walks:
            return self.interior if self.interior > 1 else 1
        return self.keep

    @always_inline
    def kept(self) -> Int:
        """The kept states' fields."""
        return self.width * self.segments()

    @always_inline
    def window(self) -> Int:
        """The fields of the window a segment's states are made again in."""
        return (self.keep if self.walks else 1) + self.lead

    @always_inline
    def held(self) -> Int:
        """The peak: every field of states the backward holds at once."""
        return self.kept() + self.window()

    @always_inline
    def retained_all(self) -> Int:
        """What keeping every state would hold (k = 1): the number a stride's saving is measured against."""
        var steps = self.interior if self.interior > 1 else 1
        return self.width * steps + 1 + self.lead

    @always_inline
    def again(self) -> Int:
        """The steps of the forward the backward takes a second time between kept states: each segment's states but its
        first. 0 at k = 1 and where nothing is walked. (A family whose backward is a call of its own runs the forward to
        its kept states first: that pass is the family's, stated where it is made.)"""
        if not self.walks:
            return 0
        var made = self.interior - self.segments()
        return made if made > 0 else 0

    @always_inline
    def peak_words(self, state_words: Int) -> Int:
        """The peak in float32 words, a state being `state_words` of them."""
        return self.held() * state_words


@fieldwise_init
struct SolverRow(ImplicitlyCopyable, Movable):
    """What a solver function declares of its backward's states (module note THE FAMILIES' ROWS)."""
    #: SOLVER_HOLDS_*; SOLVER_NO_ROW: no solver
    var holds: Int
    #: SOLVER_DEFAULT_* (read where `holds` is SOLVER_HOLDS_STRIDE)
    var unsaid: Int
    #: `SolverStates.width`, `.lead` of the family
    var width: Int
    var lead: Int
    #: whether the node's argument "steps" is the step count (a recorded whole number); False: the count is the run's
    var counted: Bool


def solver_row(name: String) -> SolverRow:
    """The row of public function `name`; `holds` SOLVER_NO_ROW for a function that is no solver with an interior. Once a
    function node when a record is made. (integrate.solve_ivp's row is its discrete adjoints'; `solver_node_of` reads the
    node's own method and adjoint words for the continuous one. pde.heat, advection and wave: the row is the one of a
    call whose coefficient's gradient is asked; a call of numbers alone holds less, the answer, and the row then says
    more than is held, never less.)"""
    if name == "pde.heat" or name == "pde.advection":
        return SolverRow(SOLVER_HOLDS_STRIDE, SOLVER_DEFAULT_ROOT, 1, 2, True)
    if name == "pde.navier_stokes_2d" or name == "pde.navier_stokes_3d" or name == "pde.navier_stokes_walls" or name == "pde.reaction_diffusion" or (
        name == "pde.finite_volume" or name == "pde.lattice_boltzmann"):
        return SolverRow(SOLVER_HOLDS_STRIDE, SOLVER_DEFAULT_ROOT, 1, 0, True)
    if name == "pde.wave":
        return SolverRow(SOLVER_HOLDS_STRIDE, SOLVER_DEFAULT_ROOT, 2, 2, True)
    if name == "pde.shallow_water" or name == "pde.spectral_burgers":
        return SolverRow(SOLVER_HOLDS_STEPS, SOLVER_DEFAULT_ALL, 1, 0, True)
    if name == "pde.spectral_heat" or name == "pde.spectral_poisson" or name == "pde.darcy":
        return SolverRow(SOLVER_HOLDS_ANSWER, SOLVER_DEFAULT_ALL, 1, 0, False)
    if name == "sde.sdeint":
        return SolverRow(SOLVER_HOLDS_STRIDE, SOLVER_DEFAULT_ALL, 1, 0, False)
    if (name == "integrate.solve_ivp" or name == "dae.solve_dae" or name == "dde.solve_dde" or name == "cde.cdeint"
            or name == "mechanics.solve_hamiltonian" or name == "mechanics.hamiltonian_nn_solve"):
        # (lane w1446, lane S6a's task: the two of mechanics. Their discrete adjoint keeps one state a step, an implicit method of
        # order 4, 6 or 8 three, nine or twenty-seven, one a substep: mechanics/solve_entry.mojo `mech_integrate_back`. The count
        # is the run's either way)
        return SolverRow(SOLVER_HOLDS_STEPS, SOLVER_DEFAULT_ALL, 1, 0, False)
    if name == "integrate.odeint":
        return SolverRow(SOLVER_HOLDS_INTERVALS, SOLVER_DEFAULT_ALL, 1, 0, False)
    if name == "dae.consistent_initial_conditions" or name.startswith("optimize.") or name.startswith("sparse.linalg."):
        return SolverRow(SOLVER_HOLDS_ANSWER, SOLVER_DEFAULT_ALL, 1, 0, False)
    return SolverRow(SOLVER_NO_ROW, SOLVER_DEFAULT_ALL, 1, 0, False)


@fieldwise_init
struct SolverNode(ImplicitlyCopyable, Movable):
    """A solver's node as the step record states it (`solver_node_of`)."""
    #: SOLVER_HOLDS_*; SOLVER_NO_ROW: the node is no solver's
    var holds: Int
    #: the interior states the node's backward walks (its steps), where that is a recorded word; -1: the run's (adaptive
    #: steps, or a count given as a tensor); 0: none (SOLVER_HOLDS_ANSWER, SOLVER_HOLDS_INTERVALS)
    var interior: Int
    #: the stride: 1 every state kept, k > 1 every k-th; SOLVER_KEEP_NOTHING; SOLVER_KEEP_AT_RUN
    var keep: Int
    #: the family's `SolverStates.width` and `.lead`
    var width: Int
    var lead: Int

    def states(self) -> SolverStates:
        """The node's states as counts; of a node whose step count is the run's, of one step (ask `interior` first)."""
        var steps = self.interior if self.interior > 0 else 1
        var k = self.keep if self.keep > 0 else 1
        return SolverStates(steps, k, self.width, self.lead, self.keep != SOLVER_KEEP_NOTHING)


def _spaces(text: List[UInt8], from_at: Int) -> Int:
    """The first byte at or after `from_at` that is no JSON white space."""
    var at = from_at
    while at < len(text):  # small-loop(a few bytes of a node's arguments)
        var c = Int(text[at])
        if c != 32 and c != 9 and c != 10 and c != 13:
            break
        at += 1
    return at


def _member_at(text: List[UInt8], key: String) -> Int:
    """Where the value of member `key` of the JSON object `text` begins, -1 where the object has none. The object's OWN
    members alone: a key inside a nested object or list, or inside a string, is not it."""
    var want = key.as_bytes()
    var depth = 0
    var i = 0
    var n = len(text)
    while i < n:  # driver-loop: over the bytes of one node's arguments, once a record
        var c = Int(text[i])
        if c == 34:  # a string: to its closing quote, an escaped byte passed over
            var start = i + 1
            var j = start
            while j < n and Int(text[j]) != 34:  # driver-loop: over one string's bytes
                if Int(text[j]) == 92:
                    j += 1
                j += 1
            if depth == 1 and j - start == len(want):
                var same = True
                for e in range(len(want)):  # small-loop(a key's bytes)
                    if text[start + e] != want[e]:
                        same = False
                        break
                if same:
                    var after = _spaces(text, j + 1)
                    if after < n and Int(text[after]) == 58:  # (a value is followed by ',' or '}', never by ':')
                        return _spaces(text, after + 1)
            i = j + 1
            continue
        if c == 123 or c == 91:
            depth += 1
        elif c == 125 or c == 93:
            depth -= 1
        i += 1
    return -1


def _whole(text: List[UInt8], at: Int) -> Int:
    """The whole number >= 0 written at `at`, -1 for anything else (a tensor's mark, a float, null, a negative)."""
    if at < 0 or at >= len(text):
        return -1
    var value = 0
    var i = at
    while i < len(text):  # small-loop(a number's digits)
        var c = Int(text[i])
        if c < 48 or c > 57:
            break
        if value > 100000000:
            return -1
        value = value * 10 + (c - 48)
        i += 1
    if i == at:
        return -1
    var after = _spaces(text, i)
    if after < len(text) and Int(text[after]) != 44 and Int(text[after]) != 125:
        return -1
    return value


def _says(text: List[UInt8], at: Int, word: String) -> Bool:
    """Whether the value at `at` is the JSON string `word`."""
    var want = word.as_bytes()
    if at < 0 or at + len(want) + 2 > len(text) or Int(text[at]) != 34 or Int(text[at + 1 + len(want)]) != 34:
        return False
    for e in range(len(want)):  # small-loop(a word's bytes)
        if text[at + 1 + e] != want[e]:
            return False
    return True


def _given(text: List[UInt8], member: String) -> Bool:
    """Whether the member is there and not null (lane w1446, lane S11a's task: "linear": null is a member not given)."""
    var at = _member_at(text, member)
    return at >= 0 and at < len(text) and Int(text[at]) != 110  # (the n of null)


def _sparse(text: List[UInt8], at: Int) -> Bool:
    """Whether the value at `at` is a sparse matrix' object (an object with a member "@sparse"). `_member_at` reads an
    object's own members alone, so it is handed the value from its first byte on. Behind a dense pattern's object the
    search may run on into a later argument's: only a large state's arguments are sparse, so the answer is still right."""
    if at < 0 or at >= len(text) or Int(text[at]) != 123:  # (an opening brace)
        return False
    var own = List[UInt8](capacity=len(text) - at)
    for e in range(at, len(text)):  # driver-loop: over the bytes of the node's arguments, once a record
        own.append(text[e])
    return _member_at(own, "@sparse") >= 0


def solver_node_of(words: List[Int], first: Int, stop: Int, flows: Bool) -> SolverNode:
    """THE ONE PLACE THE PLANNER READS A SOLVER'S NODE: the node whose integer words are words[first : stop], the words of
    a function node (autograd/function_node_words.mojo `fn_words_of`: [format, 0, 0, the path's byte count, its bytes,
    the arguments' byte count, the bytes of their JSON object]). `flows`: a gradient may flow through the node's value
    (`StepRecord.flows`). `holds` SOLVER_NO_ROW for words that are no such node or name no solver. Once a function node
    when a record is made."""
    var none = SolverNode(SOLVER_NO_ROW, 0, SOLVER_KEEP_NOTHING, 1, 0)
    if stop - first < 5:
        return none
    var name_count = words[first + 3]
    if name_count < 1 or first + 4 + name_count >= stop:
        return none
    var name_bytes = List[UInt8](capacity=name_count)
    for e in range(name_count):  # small-loop(the function path's bytes)
        var byte = words[first + 4 + e]
        if byte < 32 or byte > 126:
            return none  # (a function's path is printable ASCII: any other word names no function, so no solver)
        name_bytes.append(UInt8(byte))
    # (every byte is ASCII by the test above, so the text is valid as it stands: the constructor that checks, and so
    # raises, is not called; nothing here can fail, and the function declares no `raises`)
    var name = String(StringSlice(unsafe_from_utf8=Span(name_bytes)))
    var row = solver_row(name)
    if row.holds == SOLVER_NO_ROW:
        return none
    var text_count = words[first + 4 + name_count]
    var text_from = first + 5 + name_count
    if text_count < 0 or text_from + text_count > stop:
        return none
    var text = List[UInt8](capacity=text_count)
    for e in range(text_count):  # driver-loop: over the bytes of the node's arguments, once a record
        text.append(UInt8(words[text_from + e]))
    var holds = row.holds
    if name == "integrate.solve_ivp":
        # the continuous adjoint keeps no step (optimize/rules_implicit_ivp.mojo `fn_implicit_solver_rule` decides the
        # same way: adjoint='continuous', or a method that has no discrete adjoint)
        var method = _member_at(text, "method")
        if (_says(text, _member_at(text, "adjoint"), "continuous") or _says(text, method, "BDF")
                or _says(text, method, "LSODA") or _given(text, "linear") or _given(text, "mass")
                or _given(text, "linear_solver") or _given(text, "fun_implicit") or _given(text, "preconditioner")
                or _given(text, "M") or _sparse(text, _member_at(text, "jac_sparsity"))):
            # (the last seven: one large state, whose rule is the continuous adjoint by any method: optimize/rules_stiff_ivp.mojo
            # `stiff_rule_asked` is the same decision on the parsed arguments. Lane w1446, lane S11a's task: a member written
            # as null is not given, and a sparse jac_sparsity, a preconditioner or M say a large state too)
            holds = SOLVER_HOLDS_INTERVALS
    elif name == "cde.cdeint":
        # (lane w1311's hunk; cde/adjoint_body.mojo: 'continuous', or torchcde's true)
        var said = _member_at(text, "adjoint")
        if _says(text, said, "continuous") or (said >= 0 and Int(text[said]) == 116):  # (the t of true)
            holds = SOLVER_HOLDS_INTERVALS
    elif name == "mechanics.solve_hamiltonian" or name == "mechanics.hamiltonian_nn_solve":
        # (lane w1446, lane S6a's task; mechanics/pull_body.mojo: the steps are undone, the answered states alone are read)
        if _says(text, _member_at(text, "adjoint"), "reversible"):
            holds = SOLVER_HOLDS_INTERVALS
    if not flows:
        return SolverNode(holds, 0, SOLVER_KEEP_NOTHING, row.width, row.lead)
    if holds == SOLVER_HOLDS_ANSWER or holds == SOLVER_HOLDS_INTERVALS:
        return SolverNode(holds, 0, 1, row.width, row.lead)
    var interior = _whole(text, _member_at(text, "steps")) if row.counted else -1
    if holds == SOLVER_HOLDS_STEPS:
        return SolverNode(holds, interior, 1, row.width, row.lead)
    var every = _whole(text, _member_at(text, "checkpoint_every"))
    if interior < 0:
        # (the step count is the run's: the caller's word stands; without one the family applies `solver_keep` when it
        # runs, which for a default of every state is 1 whatever the count)
        if every > 0:
            return SolverNode(holds, -1, every, row.width, row.lead)
        return SolverNode(holds, -1, 1 if row.unsaid == SOLVER_DEFAULT_ALL else SOLVER_KEEP_AT_RUN, row.width, row.lead)
    return SolverNode(holds, interior, solver_keep(interior, every, row.unsaid), row.width, row.lead)
