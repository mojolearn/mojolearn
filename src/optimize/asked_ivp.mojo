# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF THE FAMILY TABLE'S OPERATION 6 IN ROUNDS (lane w1253, 2026-12-31; optimize/asked_stepper.mojo): solve_ivp, odeint,
the solver classes, ode and solve_dae (dae/table.mojo's operation) over programs that call the library. The operation is run with the states' tapes behind its float
block; each state that asked has its program replayed at the point in its tape's row; again, until none asks. Then the
operation's answers are the ones the single call gives, at the addresses it gives them.

WHERE EVERYTHING LIES. What a round reads and writes stays where the operation runs from the first round to the last: the
starts, the block with the tapes, the states at t_eval, the record, the workspaces, the ints. On a GPU library those the
caller does not hold there already are device words of this call's own, lent to the operation by their bits (words.mojo OW_LENT,
OW_STATE_INTS), up once and home once. So are the call's ints, which go up again only where the tapes grew (OW_PLAN_BIT: they went
up every round). A round brings home the states' ints, which the operation's launch loop reads anyway.

CARE: once a call of the operation, but for the rounds. State: none. UNSAFE MEMORY OPERATIONS: the addresses of the buffers
handed to the table, as every request's arrays are; each is named again after the last round."""
from max.gpu.host import DeviceBuffer
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from optimize.asked_step_cells import SR_LEN
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes
from optimize.device import _download, _opt_ctx, _up, _up_i32, opt_words32
from optimize.ivp_body import ivp_record_words
from optimize.words import (
    IV_ASKS, IV_ASK_POINT, IV_ASK_ROOM, IV_ASK_ROWS, IV_COUNT, IV_DENSE, IV_FLOATS, IV_LEN, IV_N, IV_NE, IV_NOTES, IV_NT, IV_PAIR,
    IV_RECORD, IV_RESUME, IV_RESUME_ROUND, IV_ROOM, IV_STEPS, OPT_LENT_WORDS, OPT_OP_IVP, OW_LENT, OW_PLAN_BIT,
    OW_PLAN_INTS, OW_STATE_INTS, opt_lent_at,
)


def asked_ivp(table: NativeDescriptorCall, addresses: List[Int], mut p: List[Int], c: List[Float32], asked: AskedSteps,
              words: Int, ints: Int) raises:
    """The operation in rounds (module note): `addresses`, `p` and `c` are the single call's; `words`, `ints`: one state's
    workspace and ints."""
    var given = p.copy()
    var replay = StepReplay(asked)
    try:
        _rounds(table, addresses, p, c, asked, words, ints, replay)
        replay.end()
    except problem:
        replay.close()
        raise problem^
    p = given^  # (the caller's request as it was)


def _rounds(table: NativeDescriptorCall, addresses: List[Int], mut p: List[Int], c: List[Float32], asked: AskedSteps,
            words: Int, ints: Int, replay: StepReplay) raises:
    var n = p[IV_N]
    var count = p[IV_COUNT]
    var resumes = p[IV_RESUME] != 0
    var tapes = StepTapes(c, count, p[IV_ASK_POINT], p[IV_ASK_ROOM])
    tapes.lay(asked)
    var at = addresses.copy()
    # the arrays of the operation that are the host's, by their address: what they hold, and whether they go up and come home
    var sizes: List[Int] = [
        count * n * (1 + p[IV_PAIR]), 0, count * p[IV_NT] * (n + p[IV_NOTES]),
        count * ivp_record_words(n, p[IV_NE], p[IV_RECORD] != 0, p[IV_STEPS], p[IV_ROOM], p[IV_DENSE]), count * words,
    ]
    var there = List[DeviceBuffer[DType.float32]]()
    var home = List[Int]()  # which of `at` each of `there` stands for
    var own_ints = List[DeviceBuffer[DType.int32]]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = _opt_ctx()
        if len(p) == IV_LEN:
            for _ in range(OPT_LENT_WORDS):  # small-loop(the operation's lent words: none is, so far)
                p.append(0)
        for k in range(5):  # small-loop(the operation's float arrays)
            if k == 1 or sizes[k] < 1 or opt_lent_at(p, IV_LEN, k):
                continue
            # (the starts go up; of the others what an earlier call left, and nothing before the first: the kernel begins them)
            if k == 0 or resumes:
                there.append(_up(ctx, addresses[k], sizes[k]))
            else:
                there.append(ctx.enqueue_create_buffer[DType.float32](sizes[k]))
            home.append(k)
            p[IV_LEN + OW_LENT] |= 1 << k
        # (lane w1261, the pattern regen105 named in optimize/asked_run.mojo: an address is read from `there` only after
        # its last growth)
        for j in range(len(home)):  # small-loop(the arrays that are the host's: four at most)
            at[home[j]] = Int(there[j].unsafe_ptr())
        p[IV_LEN + OW_LENT] |= 1 << 1  # the block, with the tapes
        if p[IV_LEN + OW_STATE_INTS] == 0:
            own_ints.append(ctx.enqueue_create_buffer[DType.int32](count * ints))
            if resumes:
                ctx.enqueue_copy(dst_buf=own_ints[0], src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addresses[5]))
                ctx.synchronize()  # (the caller's ints are written over by the first round)
            p[IV_LEN + OW_STATE_INTS] = Int(own_ints[0].unsafe_ptr())
    p[IV_ASKS] = tapes.first
    var spec = List[DeviceBuffer[DType.int32]]()  # the call's ints where the kernel reads them (one buffer), and the tapes' rows they say
    var said = -1
    while True:  # driver-loop: over the rounds (one an evaluation of the state that asks most)
        tapes.round(asked.where)
        at[1] = tapes.block.base()
        p[IV_FLOATS] = tapes.block.count
        p[IV_ASK_ROWS] = tapes.rows
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if said != tapes.rows:
                # (the first round, and one whose tapes grew. Of what changes from round to round the kernel reads the rows
                # alone: IV_RESUME and IV_FLOATS are the operation's, read on the host. The round before has waited, so no
                # launch reads the words these replace)
                var words32 = opt_words32(p)
                var now = _up_i32(_opt_ctx(), words32)
                _ = len(words32)
                spec.clear()
                spec.append(now^)
                p[IV_LEN + OW_PLAN_INTS] = Int(spec[0].unsafe_ptr())
                p[IV_LEN + OW_LENT] |= 1 << OW_PLAN_BIT
                said = tapes.rows
        _ = native_descriptor_call(table, OPT_OP_IVP, at, p, List[Float64]())
        p[IV_RESUME] = IV_RESUME_ROUND
        if not tapes.answered(addresses[5], ints, ints - SR_LEN, asked, replay):
            break
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var back = _opt_ctx()
        for k in range(len(home)):  # small-loop(the arrays that are the host's: all but the starts come home)
            if home[k] != 0:
                _download(back, there[k], sizes[home[k]], addresses[home[k]])
    _ = len(there)  # read and written through their addresses up to here
    _ = len(own_ints)
    _ = len(spec)
    _ = tapes^
