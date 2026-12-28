# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Complete portable state for native captured-program data parallelism.
# Files contain the canonical unpartitioned bytes, never device IDs or just
# hashes. Restoring repartitions those bytes onto the requested topology.
# Lane dist-train (2026-12-07): the record's builder is DistributedProgram.checkpoint (autograd/
# distributed_program.mojo, so a periodic checkpoint inside fit writes it without an import cycle); record version 2
# adds THE DATA POSITION (the next minibatch's first row and the epoch's carried loss fold). Version 1 files (written
# at epoch boundaries) still load: their position is the epoch's start.
from std.memory import unsafe_memcpy, bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.distributed_program import (
    DistributedProgram, DISTRIBUTED_RECORD_VERSION, DISTRIBUTED_RECORD_VERSION_2, DISTRIBUTED_HEADER_WORDS,
    DISTRIBUTED_HEADER_WORDS_2, DISTRIBUTED_RECORD_VERSION_3,
)
from autograd.program import OpsProgram, program_words, program_from_words
from autograd.optim import optimizer_slots
from training.checkpoint import Checkpoint, save_checkpoint, read_checkpoint_unchecked, CKPT_SECTION_DISTRIBUTED_PROGRAM


def distributed_checkpoint[E: Exec & Movable & Deinitable](mut d: DistributedProgram[E]) raises -> Checkpoint:
    d.ready()
    return d.checkpoint()


def save_distributed[E: Exec & Movable & Deinitable](mut d: DistributedProgram[E], path: String) raises -> Int:
    var ck = distributed_checkpoint(d)
    return save_checkpoint(path, ck).bytes


def distributed_header_words(ck: Checkpoint) raises -> Int:
    """The header's length of the record's version: 13 (version 1), 16 (versions 2 and 3, THE DATA POSITION).
    Lane driver-gaps: a version-2 record standing inside an epoch is refused in words (distributed_program.mojo
    DISTRIBUTED_RECORD_VERSION_3: its carried loss fold may be one joined process's shards only)."""
    if ck.section_kind != CKPT_SECTION_DISTRIBUTED_PROGRAM or len(ck.ext_ints) < DISTRIBUTED_HEADER_WORDS:
        raise Error("not a distributed captured-program checkpoint")
    if ck.ext_ints[0] == Int64(DISTRIBUTED_RECORD_VERSION):
        return DISTRIBUTED_HEADER_WORDS
    if ck.ext_ints[0] == Int64(DISTRIBUTED_RECORD_VERSION_3) and len(ck.ext_ints) >= DISTRIBUTED_HEADER_WORDS_2:
        return DISTRIBUTED_HEADER_WORDS_2
    if ck.ext_ints[0] == Int64(DISTRIBUTED_RECORD_VERSION_2) and len(ck.ext_ints) >= DISTRIBUTED_HEADER_WORDS_2:
        if ck.ext_ints[13] != 0:
            raise Error("ValueError: this distributed checkpoint (record version 2) was taken inside an epoch by a "
                        + "Mojolearn whose joined processes carried only their own shards' loss fold; this version "
                        + "carries the whole group's (record version 3). Resume from a checkpoint taken at an epoch "
                        + "boundary, or retrain the epoch")
        return DISTRIBUTED_HEADER_WORDS_2
    raise Error("ValueError: unknown distributed checkpoint record version " + String(ck.ext_ints[0])
                + " (this Mojolearn reads versions 1 to 3: save it again with the Mojolearn that wrote it, at an "
                + "epoch boundary)")


def distributed_graph(ck: Checkpoint) raises -> OpsProgram:
    var x = ck.ext_ints.copy()
    var H = distributed_header_words(ck)
    var K = Int(x[6])
    var ni = Int(x[7])
    var nf = Int(x[8])
    if K < 1 or ni < 1 or nf < 0 or len(x) != H + K + ni:
        raise Error("damaged distributed graph integer record")
    if len(ck.ext_floats) != 7 + nf + 3 * K or K != ck.j_count():
        raise Error("damaged distributed graph float record")
    if x[1] < 1 or x[2] < 0 or x[3] < 0 or ck.t != Int(x[3]):
        raise Error("damaged distributed training counters")
    if H == DISTRIBUTED_HEADER_WORDS_2 and x[13] < 0:
        raise Error("damaged distributed data position")
    if x[4] < 0 or x[4] > 0xffffffff or x[5] < 0 or x[5] > 0xffffffff:
        raise Error("damaged distributed random seed")
    if ck.seed != ((UInt64(x[5]) << 32) | UInt64(x[4])):
        raise Error("distributed checkpoint seed disagrees with descriptor")
    var gi = List[Int64]()
    var gf = List[Float32]()
    for k in range(ni):  # driver-loop: graph metadata
        gi.append(x[H + K + k])
    for k in range(nf):  # driver-loop: graph metadata
        gf.append(ck.ext_floats[7 + k])
    var p = program_from_words(gi, gf, "distributed checkpoint")
    # one output, or two (the loss sum and its denominator, lane rnn-parity-c: autograd/loss_fold.mojo)
    if len(p.params) != K or (len(p.outs) != 1 and len(p.outs) != 2) or p.n_in < 1:
        raise Error("distributed checkpoint graph does not match its parameter table")
    for j in range(K):  # driver-loop: tensor and trainability contracts
        if x[H + j] != 0 and x[H + j] != 1:
            raise Error("damaged distributed trainable flag")
        if ck.offsets[j + 1] - ck.offsets[j] != p.param_shapes[j].count() or ck.names[j] != String("p") + String(j):
            raise Error("distributed checkpoint tensor shape or name mismatch")
    return p^


def restore_distributed_state[E: Exec & Movable & Deinitable](mut d: DistributedProgram[E], ck: Checkpoint) raises:
    d.epoch = Int(ck.ext_ints[2])
    d.step = ck.t
    # THE DATA POSITION (record version 2; a version 1 file stands at its epoch's start)
    d.batch = 0
    d.carry_num = Float32(0)
    d.carry_den = Float32(0)
    if distributed_header_words(ck) == DISTRIBUTED_HEADER_WORDS_2:
        d.batch = Int(ck.ext_ints[13])
        d.carry_num = bitcast[DType.float32](UInt32(Int(ck.ext_ints[14]) & 0xFFFFFFFF))
        d.carry_den = bitcast[DType.float32](UInt32(Int(ck.ext_ints[15]) & 0xFFFFFFFF))
    var scalar_at = 7 + Int(ck.ext_ints[8])
    var slots = optimizer_slots(d.cfg)
    for rank in range(len(d.workers)):  # driver-loop: new physical ownership
        for j in range(len(d.program.params)):  # driver-loop: state shards
            if not d.trainable[j]:
                continue
            var n = d.workers[rank].width[j]
            var at = ck.offsets[j] + d.workers[rank].first[j]
            if n > 0 and slots[0]:
                d.workers[rank].executor.session.ex.upload(d.workers[rank].states[j].s1,
                    FP(unsafe_from_address=Int(ck.m_state.unsafe_ptr())).unsafe_offset(at), n)
            if n > 0 and slots[1]:
                d.workers[rank].executor.session.ex.upload(d.workers[rank].states[j].s2,
                    FP(unsafe_from_address=Int(ck.v_state.unsafe_ptr())).unsafe_offset(at), n)
            d.workers[rank].states[j].pw1 = ck.ext_floats[scalar_at + 3 * j]
            d.workers[rank].states[j].pw2 = ck.ext_floats[scalar_at + 3 * j + 1]
            d.workers[rank].states[j].mu_prod = ck.ext_floats[scalar_at + 3 * j + 2]
        d.workers[rank].executor.session.ex.sync()
