# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPTIMIZER'S RATE WORDS, READ AND WRITTEN BY ITS LEARNING-RATE SCHEDULE (lane w662, 2026-12-23; task O of
docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md: the schedules in PyTorch's form, `StepLR(optimizer, ...)`).

THE ONE THING A SCHEDULE NEEDS FROM ITS OPTIMIZER. torch's scheduler reads each `param_groups[i]["lr"]` once (its
`initial_lr`), writes each group's "lr" at every `step()`, and with `cycle_momentum` writes each group's "momentum"
(SGD) or "betas"[0] (Adam, AdamW). This module is that protocol and nothing else: the schedule member
(training/schedule_member.mojo) imports it and never the optimizer member, and the optimizer member
(training/optim_member.mojo `_rates`, query OPTIM_RATES_QUERY) answers it with ITS one setter of a group's rate
(`_group_lr_set`, which `opt.lr = x` calls too) and its one setter of a group's momentum word (`_group_momentum_set`).
This cuts the import cycle the two members had (the optimizer imported the schedule for its `lr_schedule` option, now
removed; the schedule could not import the optimizer back).

THE CALL. One member call of the optimizer's own entry (its state found by its C handle in the one process-wide state
table, as training/module_live_params.mojo calls a Sequential's): op PREDICT with MEMBER_FAMILY_QUERY, block
OPTIM_RATES_QUERY, the protocol's words below as the call's params. The rates travel in one kept float64 buffer of
RATES_PER_GROUP words per group: [lr, momentum, initial_lr] (momentum: the group's "momentum" or "betas"[0], 0 when
the optimizer has neither; initial_lr: torch's group "initial_lr", NaN until a schedule sets it).
  READ   the optimizer answers its group count (RATES_W_GROUPS), its momentum word's kind (RATES_W_MOMENTUM: 0 none,
         1 "momentum", 2 "betas"[0]) and each group's three words.
  WRITE  the optimizer takes each group's lr, its initial_lr (a NaN word leaves it), and its momentum word when
         RATES_W_MOMENTUM is 1 or 2.

LIFETIME. The schedule HOLDS its optimizer (core/schema/nn_schedule.json "optimizer": "fitted": "keep"): the
optimizer's state is not freed while the schedule lives (core/member_state_table.mojo `member_state_keep`; its
caller's free is deferred until the schedule's release). An optimizer its caller has freed is no longer a live
state: `member_state_find` refuses it, and every call here is then refused in words naming it (never a read of
freed or reused memory).

CARE. Nothing here runs inside a training step. A schedule's construction reads once; a standalone `scheduler.step()`
writes once (one member call, one pass over the groups). The words and the buffer are the caller's, kept across calls
(no allocation after the first). A leaf: imports only the floor (core/).

SECOND BINARY: none of its own; it keeps no state (the words and the buffer are the caller's `OptimRates`).
"""
from core.member_abi import (
    MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, MEMBER_BLOCK_FAMILY, member_call,
    member_call_of,
)
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_NN_OPTIM, MEMBER_FAMILY_NN_SCHEDULE

#: the optimizer member's query (training/optim_member.mojo Q_RATES; clear of its public queries 0 .. 51)
comptime OPTIM_RATES_QUERY = 60
comptime OPTIM_RATES_READ = 0
comptime OPTIM_RATES_WRITE = 1
#: the protocol's words (the call's params)
comptime RATES_W_OP = 0         # OPTIM_RATES_READ / OPTIM_RATES_WRITE
comptime RATES_W_GROUPS = 1     # READ: answered; WRITE: the groups written
comptime RATES_W_ADDRESS = 2    # the float64 buffer's address
comptime RATES_W_CAPACITY = 3   # its groups (a larger optimizer answers its count and writes nothing)
comptime RATES_W_MOMENTUM = 4   # READ: answered (0 none, 1 "momentum", 2 "betas"[0]); WRITE: 0 lr only, 1 / 2 both
comptime RATES_W_REFUSED = 5    # READ: answered 1 when the optimizer's kind cannot take a cycled momentum (its words)
comptime RATES_WORDS = 6
#: per group: [lr, momentum, initial_lr] (initial_lr: torch's `param_groups[i]["initial_lr"]`, NaN while no schedule set
#: it; the first schedule over the optimizer sets it and every later one reads it, as torch's `group.setdefault`)
comptime RATES_PER_GROUP = 3
comptime RATES_MOMENTUM_NONE = 0
comptime RATES_MOMENTUM_SGD = 1
comptime RATES_MOMENTUM_BETA1 = 2
#: the buffer's first size (groups); an optimizer with more answers its count and is asked again (once)
comptime _FIRST_GROUPS = 8


struct OptimRates(Movable, Defaultable):
    """A schedule's view of its optimizer's groups: the optimizer's C handle (0: none), the groups and their two words
    (`rates`: lr, momentum per group), the momentum word's kind, and the protocol's kept words."""
    var handle: Int
    var groups: Int
    var momentum: Int
    var refused: Bool
    var rates: List[Float64]
    var words: List[Float64]

    def __init__(out self):
        self.handle = 0
        self.groups = 0
        self.momentum = RATES_MOMENTUM_NONE
        self.refused = False
        self.rates = List[Float64](length=_FIRST_GROUPS * RATES_PER_GROUP, fill=0.0)
        self.words = List[Float64](length=RATES_WORDS, fill=0.0)

    def lr(self, g: Int) -> Float64:
        return self.rates[g * RATES_PER_GROUP]

    def set_lr(mut self, g: Int, x: Float64):
        self.rates[g * RATES_PER_GROUP] = x

    def momentum_of(self, g: Int) -> Float64:
        return self.rates[g * RATES_PER_GROUP + 1]

    def set_momentum(mut self, g: Int, x: Float64):
        self.rates[g * RATES_PER_GROUP + 1] = x

    def initial(self, g: Int) -> Float64:
        """The group's initial_lr as the optimizer keeps it (NaN: not set yet)."""
        return self.rates[g * RATES_PER_GROUP + 2]

    def set_initial(mut self, g: Int, x: Float64):
        self.rates[g * RATES_PER_GROUP + 2] = x


def optim_rates_live(handle: Int) -> Bool:
    """True when the optimizer `handle` is still a live state (False: its caller freed it; its free waits for the
    schedule's release, so nothing of it is read)."""
    try:
        _ = member_state_find(handle)
        return True
    except:
        return False


def _call(mut r: OptimRates, op: Int, momentum: Int, owner: String) raises:
    """One protocol call of the optimizer's own member (module note)."""
    if not optim_rates_live(r.handle):
        raise Error("ValueError: mojolearn." + owner + ": the optimizer this schedule steps has been freed")
    var entry = member_state_find(r.handle)
    if entry[].family != MEMBER_FAMILY_NN_OPTIM:
        raise Error("TypeError: mojolearn." + owner + ": optimizer must be an optimizer of mojolearn.optim")
    r.words[RATES_W_OP] = Float64(op)
    r.words[RATES_W_GROUPS] = Float64(r.groups)
    r.words[RATES_W_ADDRESS] = Float64(Int(r.rates.unsafe_ptr()))
    r.words[RATES_W_CAPACITY] = Float64(len(r.rates) // RATES_PER_GROUP)
    r.words[RATES_W_MOMENTUM] = Float64(momentum)
    r.words[RATES_W_REFUSED] = 0.0
    var call = member_call_of(entry[].plan, entry[].state)
    call.params = Int(r.words.unsafe_ptr())
    call.param_count = RATES_WORDS
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    call.block = OPTIM_RATES_QUERY
    _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, call)
    # the words and the rates are read and written through their addresses by the call above
    _ = len(r.words)
    _ = len(r.rates)


def optim_rates_read(mut r: OptimRates, owner: String) raises:
    """Every group's lr and momentum word of the optimizer `r.handle` into `r` (its group count, its momentum kind).
    Once per schedule construction, per load and per step of a schedule that reads the current rates
    (ReduceLROnPlateau); never inside a training step."""
    _call(r, OPTIM_RATES_READ, 0, owner)
    var groups = Int(r.words[RATES_W_GROUPS])
    if groups * RATES_PER_GROUP > len(r.rates):
        # a larger optimizer: the buffer sized to its count, asked again (once)
        r.rates = List[Float64](length=groups * RATES_PER_GROUP, fill=0.0)
        _call(r, OPTIM_RATES_READ, 0, owner)
        groups = Int(r.words[RATES_W_GROUPS])
    r.groups = groups
    r.momentum = Int(r.words[RATES_W_MOMENTUM])
    r.refused = r.words[RATES_W_REFUSED] != 0.0


def optim_rates_write(mut r: OptimRates, with_momentum: Bool, owner: String) raises:
    """Each of the `r.groups` groups' lr (and its momentum word when `with_momentum`) written into the optimizer
    through its one setter. One member call per schedule step."""
    _call(r, OPTIM_RATES_WRITE, r.momentum if with_momentum else RATES_MOMENTUM_NONE, owner)


#: a schedule's `base_lrs` export block (training/schedule_member.mojo SCHED_BLOCK_BASE_LRS: each group's initial_lr,
#: float64), read by a receiver that trains with a schedule's rates on its own loop (the recurrent estimators'
#: `lr_schedule`, sequence/sequence_schedule_schema.mojo) without importing the schedule member
comptime SCHEDULE_BLOCK_BASE_LRS = MEMBER_BLOCK_FAMILY + 11


def schedule_base_lr(handle: Int, owner: String) raises -> Float64:
    """The first group's initial_lr (torch's `scheduler.base_lrs[0]`) of the schedule state `handle`: one export call
    of the schedule's own member. Once per construction of a receiver."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_NN_SCHEDULE:
        raise Error("TypeError: " + owner + ": a learning-rate schedule of mojolearn.optim is required")
    var call = member_call_of(entry[].plan, entry[].state)
    call.block = SCHEDULE_BLOCK_BASE_LRS
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.data == 0 or call.dst.cols < 1:
        raise Error("RuntimeError: mojolearn core: " + owner + ": the schedule has no base rate")
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0]
