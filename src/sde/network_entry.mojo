# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.kinetics behind the C interface: the table "mojolearn.kinetics.functions.v1" (core/schema/functions/kinetics.json). The public module is
named after what a user looks for (chemical kinetics: the rate equations are no stochastic equation); the code stands in sde/ because the jump
process shares this unit's streams, saved programs and paths.

  1 network_structure   what the two matrices alone say: the stoichiometry, the conservation laws, the deficiency, the Jacobian's pattern
  2 network_program     the rate equations, the propensities or the Langevin noise as a saved program
  3 simulate_network    the jump process itself, by three methods, many paths at once

A network is its two whole-number matrices, a row a reaction and a column a species: what it takes and what it makes (sde/network.mojo).

THE REQUEST (NET_FN_ADDRESSES, _INTS, _FLOATS):
  addresses 0 reactants, 1 products (int32), 2 rates, 3 y0 (float32), 4 ts (float64), 5 rate_laws' text, 6 law_species (int32), 7 path's text
  ints      k array k's rank, 8 + 8 k .. its extents (k below 7), 64 + k its dtype word; 72 the propensities' handle, 73 the method, 74 whether tau
            is given, 75 n_paths, 76 whether it is given, 77 max_steps, 78 return_score, 79 random_state, 80 whether it is given, 81 full_output,
            82 what network_program writes, 83 rate_laws' bytes, 84 its values, 85 path's bytes, 86 the answers stay on the device
  floats    0 tau, 1 epsilon

The structure and the programs are made on the host: they are the model's description, and no number of a simulation passes there. The
simulation runs on the library's device (sde/network_run.mojo). Python-free; no state; each function of this file once per call."""
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.device_zero import enqueue_fill_addr
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_lent_text, f5_mint, f5_shape_text, f5_singles,
    f5_words32,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.session_context import sequence_ctx
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_shape
from optimize.program_work import program_work
from optimize.stepper_call import stepper_checked, stepper_wrong
from sde.network import Complexes, NET_MOST_COPIES, Network, jacobian_pattern, left_null, net_tables
from sde.network_program import network_record
from sde.network_run import NetCall, net_run
from sde.network_words import (
    LAW_HILL, LAW_MENTEN, NET_BAD_RATE, NET_BAD_START, NET_LAUNCH, NET_MOST_COUNT, NET_TOO_LONG, NET_TOO_MANY, NP_FIXED, NP_HEAD, NP_LAUNCH,
    NP_MOST, NP_NT, NP_P, NP_PATHS, NP_PLAN, NP_R, NP_RATES, NP_S, NP_SCORE, NP_SEED_HI, NP_SEED_LO, NP_SLOTS, NP_STRIDE, NP_WIDE, SSA_LEAP,
)
from sde.sde_entry import sd_reads, sd_seed_words
from usermodel.lower import um_plan_header
from usermodel.record_save import um_record_answer
from usermodel.words import UH_OUTN, UH_SLOTS

comptime NET_FN_ABI = "mojolearn.kinetics.functions.v1"
comptime NET_FN_STRUCTURE = 1
comptime NET_FN_PROGRAM = 2
comptime NET_FN_SIMULATE = 3
comptime NET_FN_OPERATION_COUNT = 4  # one past the highest code
comptime NET_FN_OPERATIONS = "1 network_structure -;2 network_program -;3 simulate_network -"
comptime NET_FN_ADDRESSES = 8
comptime NET_FN_INTS = 88
comptime NET_FN_FLOATS = 2

comptime _A_TAKEN = 0
comptime _A_MADE = 1
comptime _A_RATES = 2
comptime _A_Y0 = 3
comptime _A_TS = 4
comptime _T_LAWS = 5
comptime _A_READS = 6
comptime _T_PATH = 7
comptime _I_DTYPE = 64
comptime _I_PROPENSITIES = 72
comptime _I_METHOD = 73
comptime _I_TAU_GIVEN = 74
comptime _I_PATHS = 75
comptime _I_PATHS_GIVEN = 76
comptime _I_MOST = 77
comptime _I_SCORE = 78
comptime _I_SEED = 79
comptime _I_SEED_GIVEN = 80
comptime _I_FULL_OUTPUT = 81
comptime _I_WHAT = 82
comptime _I_LAWS_BYTES = 83
comptime _I_LAWS = 84
comptime _I_PATH_BYTES = 85
comptime _I_ANSWERS = 86

#: the largest product of a network's species and reactions
comptime _MOST_CELLS = 16777216
comptime _MOST_PATHS = 2147483647


def _refused(where: String, words: String) -> Error:
    return Error("ValueError: " + where + ": " + words)


def _matrix(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises -> List[Int]:
    """reactants or products on the host: whole numbers from 0 on."""
    var count = f5_count(opt_shape(q, k))
    var given = f5_lent[DType.int32](a[unsafe_offset=k], count)
    var values = List[Int](capacity=count)
    for e in range(count):  # admission: the model's matrix
        var v = Int(given[e])
        if v < 0 or v > NET_MOST_COPIES:
            raise _refused(where, name + " counts the copies of a species, from 0 to 1000, got " + String(v))
        values.append(v)
    return values^


def _network(a: F5IntPtr, q: F5IntPtr, where: String) raises -> Network:
    """The network of a call: its two matrices and, where given, its laws."""
    if a[unsafe_offset=_A_TAKEN] == 0 or a[unsafe_offset=_A_MADE] == 0:
        raise Error("TypeError: " + where + ": reactants and products are required")
    var shape = opt_shape(q, _A_TAKEN)
    var other = opt_shape(q, _A_MADE)
    if len(shape) != 2 or len(other) != 2 or shape[0] != other[0] or shape[1] != other[1]:
        raise _refused(where, "reactants and products must be two matrices of one shape, a row a reaction and a column a species, got shapes "
                       + f5_shape_text(shape) + " and " + f5_shape_text(other))
    if shape[0] < 1 or shape[1] < 1 or shape[0] * shape[1] > _MOST_CELLS:
        raise _refused(where, "a network has at least one reaction and one species, and at most 16777216 cells a matrix")
    var n = Network(shape[1], shape[0], _matrix(a, q, _A_TAKEN, "reactants", where), _matrix(a, q, _A_MADE, "products", where))
    if q[unsafe_offset=_I_LAWS] > 0:
        var joined = f5_lent_text(a[unsafe_offset=_T_LAWS], q[unsafe_offset=_I_LAWS_BYTES])
        var laws = List[String]()
        for part in joined.split("\x1f"):  # small-loop(a word a reaction)
            laws.append(String(part))
        if len(laws) != n.reactions:
            raise _refused(where, "rate_laws holds " + String(len(laws)) + " laws for " + String(n.reactions) + " reactions")
        for r in range(n.reactions):  # small-loop(the reactions)
            if laws[r] == "mass_action":
                continue
            if laws[r] != "michaelis_menten" and laws[r] != "hill":
                raise _refused(where, "rate_laws names '" + laws[r] + "': a law is 'mass_action', 'michaelis_menten' or 'hill'; give any other as a program")
            n.laws[r] = LAW_HILL if laws[r] == "hill" else LAW_MENTEN
            for i in range(n.species):  # small-loop(the species)
                if n.taken[r * n.species + i] > 0:
                    n.reads[r] = i
                    break
    if a[unsafe_offset=_A_READS] != 0:
        var given_shape = opt_shape(q, _A_READS)
        if len(given_shape) != 1 or given_shape[0] != n.reactions:
            raise _refused(where, "law_species holds the number of a species for each of the " + String(n.reactions) + " reactions, got shape "
                           + f5_shape_text(given_shape))
        var given = f5_lent[DType.int32](a[unsafe_offset=_A_READS], n.reactions)
        for r in range(n.reactions):  # small-loop(the reactions)
            var i = Int(given[r])
            if i < -1 or i >= n.species:
                raise _refused(where, "law_species names species " + String(i) + " of " + String(n.species) + ": a number from 0, or -1 for the first one taken")
            if i >= 0 and n.laws[r] != 0:  # (mass action reads what it takes)
                n.reads[r] = i
    for r in range(n.reactions):  # small-loop(the reactions)
        if n.laws[r] != 0 and n.reads[r] < 0:
            raise _refused(where, "reaction " + String(r) + " takes nothing: law_species must say which species its law reads")
    return n^


def _whole(name: String, v: Int) raises -> ResultArray:
    var field = f5_field(name, MEMBER_I32, List[Int](), False)
    f5_words32(f5_addr(field))[unsafe_offset=0] = Int32(v)
    return field^


def _table(name: String, values: List[Int], rows: Int, cols: Int) raises -> ResultArray:
    """A whole-number matrix, or (`cols` 0) a vector."""
    var words = List[Int32](capacity=len(values))
    for k in range(len(values)):  # PACK: the model's numbers
        words.append(Int32(values[k]))
    var shape: List[Int] = [rows]
    if cols > 0:
        shape.append(cols)
    var field = f5_field(name, MEMBER_I32, shape, False)
    f5_fill(field, words)
    return field^


def _structure(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """network_structure."""
    var where = String("mojolearn.kinetics.network_structure")
    var n = _network(a, q, where)
    var rank = 0
    var laws = left_null(n, rank, where)
    var sides = Complexes(n)
    var changes = List[Int](capacity=n.species * n.reactions)
    for i in range(n.species):  # small-loop(the species)
        for r in range(n.reactions):  # small-loop(the reactions)
            changes.append(n.change(r, i))
    var fields = List[ResultArray]()
    fields.append(_table("stoichiometry", changes, n.species, n.reactions))
    fields.append(_table("conservation_laws", laws, n.species - rank, n.species))
    fields.append(_whole("rank", rank))
    fields.append(_whole("n_complexes", sides.count))
    fields.append(_whole("n_linkage_classes", sides.classes))
    fields.append(_whole("deficiency", sides.count - sides.classes - rank))
    fields.append(_table("reverse", sides.reverse, n.reactions, 0))
    var pattern = f5_field("jac_sparsity", MEMBER_I32, [n.species, n.species], False)
    f5_fill(pattern, jacobian_pattern(n))
    fields.append(pattern^)
    f5_mint(fields^, result)


def _program(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """network_program."""
    var where = String("mojolearn.kinetics.network_program")
    var n = _network(a, q, where)
    var record = network_record(n, q[unsafe_offset=_I_WHAT])
    um_record_answer(f5_lent_text(a[unsafe_offset=_T_PATH], q[unsafe_offset=_I_PATH_BYTES]), record, result)


def _notices(call: NetCall, mut fields: List[ResultArray], where: String) raises:
    """The paths that did not reach the last time: refused where the call is wrong, told where the process is."""
    var long = 0
    var many = 0
    for path in range(len(call.ended)):  # PACK: the paths' ends
        var how = Int(call.ended[path])
        if how == NET_BAD_START:
            raise _refused(where, "y0 holds counts: whole numbers from 0 to 16777216")
        if how == NET_BAD_RATE:
            raise _refused(where, "a propensity is below 0 or not finite: the rates must be finite numbers from 0 on, and a program of propensities must "
                           + "answer such numbers at every count that is reached")
        long += 1 if how == NET_TOO_LONG else 0
        many += 1 if how == NET_TOO_MANY else 0
    var texts = List[String]()
    if long > 0:
        texts.append(where + ": " + String(long) + " paths needed more than max_steps reactions or leaps to reach the last time: their later times are NaN")
    if many > 0:
        texts.append(where + ": " + String(many) + " paths passed 16777216 copies of a species, the most a float32 counts: their later times are NaN")
    if len(texts) > 0:
        result_notices_append(fields, texts, List[Int](length=len(texts), fill=MEMBER_NOTICE_CATEGORY_USER))


def _simulate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """simulate_network."""
    var where = String("mojolearn.kinetics.simulate_network")
    var n = _network(a, q, where)
    var s = n.species
    if a[unsafe_offset=_A_RATES] == 0 or a[unsafe_offset=_A_Y0] == 0 or a[unsafe_offset=_A_TS] == 0:
        raise Error("TypeError: " + where + ": rates, y0 and ts are required")
    # the start and the paths
    var shape = opt_shape(q, _A_Y0)
    if (len(shape) != 1 and len(shape) != 2) or shape[len(shape) - 1] != s:
        raise _refused(where, "y0 must be the counts of the " + String(s) + " species, (species,), or a row of them a path, (paths, species), got shape "
                       + f5_shape_text(shape))
    var rows = len(shape) == 2
    var given = q[unsafe_offset=_I_PATHS_GIVEN] != 0
    var paths = shape[0] if rows else (q[unsafe_offset=_I_PATHS] if given else 1)
    if paths < 1 or paths > _MOST_PATHS or (rows and given and q[unsafe_offset=_I_PATHS] != paths):
        raise _refused(where, "n_paths must be from 1 to 2147483647, and with a row of y0 a path the number of its rows")
    # the times
    var ts_shape = opt_shape(q, _A_TS)
    if len(ts_shape) != 1 or ts_shape[0] < 2:
        raise _refused(where, "ts must hold two times or more, the first that of y0, got shape " + f5_shape_text(ts_shape))
    var nt = ts_shape[0]
    var ts = f5_floats(a[unsafe_offset=_A_TS])
    var method = q[unsafe_offset=_I_METHOD]
    var fixed = q[unsafe_offset=_I_TAU_GIVEN] != 0
    var tau = f[unsafe_offset=0]
    var epsilon = f[unsafe_offset=1]
    if fixed and method != SSA_LEAP:
        raise _refused(where, "tau is the length of a leap: it belongs to method='tau_leaping'")
    if fixed and not (Float32(tau) > Float32(0) and tau < 1e30):
        raise _refused(where, "tau must be a positive finite number, got " + String(tau))
    if not (epsilon > 0.0 and epsilon < 1.0):
        raise _refused(where, "epsilon must lie between 0 and 1, got " + String(epsilon))
    var scored = q[unsafe_offset=_I_SCORE] != 0
    if scored and method == SSA_LEAP:
        raise _refused(where, "return_score=True belongs to the exact methods, 'direct' and 'next_reaction': the lengths of the leaps depend on the "
                       + "rates, and a leap's likelihood has no such derivative")
    if q[unsafe_offset=_I_MOST] < 1:
        raise _refused(where, "max_steps must be at least 1, got " + String(q[unsafe_offset=_I_MOST]))
    var prm: List[Float32] = [Float32(epsilon), Float32(tau) if fixed else Float32(0)]
    for j in range(nt - 1):  # admission: the lengths between two times
        var length = Float32(ts[unsafe_offset=j + 1] - ts[unsafe_offset=j])
        if not (length > Float32(0) and length < Float32(3e38)):
            raise _refused(where, "the times of ts must be finite and increase strictly")
        prm.append(length)
    # the rates, and a caller's propensities
    var rates_shape = opt_shape(q, _A_RATES)
    var count = f5_count(rates_shape)
    var spec = List[Int](length=NP_HEAD, fill=0)
    var program = q[unsafe_offset=_I_PROPENSITIES] != 0
    var work = 20 * n.reactions
    if program:
        if q[unsafe_offset=_I_LAWS] > 0:
            raise _refused(where, "give rate_laws or a program of propensities, not both")
        var own = GivenProgram(q[unsafe_offset=_I_PROPENSITIES])
        if own.asks():
            raise Error("NotImplementedError: " + where + ": a program of propensities that calls functions of the library is not taken: it is evaluated "
                        + "at every reaction of every path; write it of mojolearn.ops' own operations")
        var plan = stepper_checked(own.take(where, stepper_wrong("propensities")), "propensities", s, count, where, False, "rates")
        if um_plan_header(plan, UH_OUTN) != n.reactions:
            raise _refused(where, "the program of propensities answers " + String(um_plan_header(plan, UH_OUTN)) + " values for " + String(n.reactions)
                           + " reactions")
        if sd_reads(plan, 0, 0):
            raise _refused(where, "the program of propensities reads t: between two reactions a propensity is held, so it must depend on the counts and the "
                           + "rates alone; sde.sdeint's jump_rate takes one that depends on time")
        n.whole = True
        spec[NP_SLOTS] = um_plan_header(plan, UH_SLOTS)
        spec[NP_PLAN] = len(prm)
        work += program_work(plan)
        prm.extend(plan^)
    else:
        var wide = 1 if n.by_mass() else 3
        var fits = count == n.reactions * wide and ((len(rates_shape) == 1 and wide == 1) or (len(rates_shape) == 2 and rates_shape[1] == wide))
        if not fits:
            raise _refused(where, "rates holds " + ("one constant a reaction, (" + String(n.reactions) + ",)" if wide == 1 else
                           "three numbers a reaction, (" + String(n.reactions) + ", 3): the constant of mass action, or the largest rate, K and the power n")
                           + ", got shape " + f5_shape_text(rates_shape))
        spec[NP_WIDE] = wide
    spec[NP_S] = s
    spec[NP_R] = n.reactions
    spec[NP_P] = count
    spec[NP_NT] = nt
    spec[NP_PATHS] = paths
    spec[NP_SCORE] = 1 if scored else 0
    spec[NP_FIXED] = 1 if fixed else 0
    spec[NP_MOST] = min(q[unsafe_offset=_I_MOST], 2147483647)
    spec[NP_LAUNCH] = NET_LAUNCH
    spec[NP_STRIDE] = s if rows else 0
    spec[NP_RATES] = len(prm)  # (last: where they lie on the device their place is behind the host's words)
    sd_seed_words(q[unsafe_offset=_I_SEED_GIVEN] != 0, q[unsafe_offset=_I_SEED], where, spec, NP_SEED_LO, NP_SEED_HI)
    net_tables(n, spec)
    var rates_there = count > 0 and on_device(q[unsafe_offset=_I_DTYPE + _A_RATES])
    if count > 0 and not rates_there:
        prm.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=_A_RATES]), length=count))
    var words = List[Int32](capacity=len(spec))
    for k in range(len(spec)):  # admission: the model's tables
        words.append(Int32(spec[k]))
    var call = NetCall(words^, prm^)
    call.rates = a[unsafe_offset=_A_RATES] if rates_there else 0
    call.y0 = a[unsafe_offset=_A_Y0]
    call.y0_there = on_device(q[unsafe_offset=_I_DTYPE + _A_Y0])
    # the answers
    var ys_shape: List[Int] = [nt]
    if rows or given:
        ys_shape.append(paths)
    var ratio_shape = ys_shape.copy()
    var score_shape = ys_shape.copy()
    ys_shape.append(s)
    score_shape.append(count)
    call.there = rates_there or call.y0_there or q[unsafe_offset=_I_ANSWERS] != 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        call.there = False
    var there = LentAnswers(call.there)
    var fields = List[ResultArray]()
    if call.there:
        call.ys = there.make(String("ys"), MEMBER_F32, ys_shape, 4 * f5_count(ys_shape), 0)
        if scored:
            var ratio = there.make(String("log_ratio"), MEMBER_F32, ratio_shape, 4 * f5_count(ratio_shape), 0)
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                enqueue_fill_addr[DType.float32](sequence_ctx(), ratio, f5_count(ratio_shape), Float32(0))
            call.scores = there.make(String("scores"), MEMBER_F32, score_shape, 4 * f5_count(score_shape), 0)
    else:
        fields.append(f5_field("ys", MEMBER_F32, ys_shape, False))
        call.ys = f5_addr(fields[0])
        if scored:
            fields.append(f5_field("log_ratio", MEMBER_F32, ratio_shape, True))
            fields.append(f5_field("scores", MEMBER_F32, score_shape, False))
            call.scores = f5_addr(fields[2])
    net_run(call, method, program, 1000 * work)
    there.give_into(fields)
    if q[unsafe_offset=_I_FULL_OUTPUT] != 0:
        var steps_shape = List[Int]()
        if rows or given:
            steps_shape.append(paths)
        var steps = f5_field("steps", MEMBER_I32, steps_shape, False)
        f5_fill(steps, call.taken)
        fields.append(steps^)
    _notices(call, fields, where)
    f5_mint(fields^, result)


def net_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.kinetics.functions.v1" (module note)."""
    try:
        if na != NET_FN_ADDRESSES or np != NET_FN_INTS or nf != NET_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn kinetics entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        if operation == NET_FN_STRUCTURE:
            _structure(a, q, result)
        elif operation == NET_FN_PROGRAM:
            _program(a, q, result)
        elif operation == NET_FN_SIMULATE:
            _simulate(a, q, f5_floats(ff), result)
        else:
            raise Error("RuntimeError: mojolearn kinetics entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
