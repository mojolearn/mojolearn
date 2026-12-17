# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Shared stateless logits owner, extracted without changing numerical transport.
from std.sys.compile import is_defined
from core.neural_context import neural_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from training.byte_lm_binding_impl import ByteLMSession, _validate_slot_table, _read_f32, _read_ids
from training.byte_lm_config import ByteConfig
from training.byte_lm_logits import (
    byte_logits_validate, byte_logits_validate_params, byte_logits_from_params_into, BYTE_ANSWER_LOGITS,
    BYTE_ANSWER_NEXT,
)
comptime _NEURAL_CTX = "MojolearnNeuralByteLMContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeuralByteLMContextFastV3"
# TOMBSTONE: MOJOLEARN_BYTE_LM_KEEP_CONTEXT (opt-in arm, no A/B recorded in four weeks: the run-time switch since 2026-10-21, a build define since 2026-11-15) deleted 2026-11-19 by lane/fx-old-arms-triage; code recoverable at a7c89e7558.
# Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_KEEP_CONTEXT.patch; record in docs/TOMBSTONES.md.


def byte_lm_stateless_logits_native(addr: List[Int], batch: Int, length: Int, cfg: ByteConfig) raises -> Int:
    """The trainer dispatch's operation 7, the stateless forward over host parameters: addr = [params, ids, out] (the
    float32 logits), or (2026-12-17) [params, ids, out, lengths, answer] with `answer` BYTE_ANSWER_LOGITS (`out` the
    logits; `lengths`, when not 0, a ragged batch's int32 row lengths: the logits past them are +0.0) or
    BYTE_ANSWER_NEXT (`out` one int32 next byte a row, at its last real position): the pick and the mask run on the
    device and only the answer is downloaded (training/byte_lm_logits.mojo `_logits_answer`; were host loops over the
    downloaded logits in the member). Returns the values written."""
    if len(addr) != 3 and len(addr) != 5:
        raise Error("byte LM: expected 3 or 5 addresses")
    var answer = BYTE_ANSWER_LOGITS
    var lengths_address = 0
    if len(addr) == 5:
        lengths_address = addr[3]
        answer = addr[4]
        if answer != BYTE_ANSWER_LOGITS and answer != BYTE_ANSWER_NEXT:
            raise Error("byte LM: the answer is 0 (logits) or 1 (next bytes), got " + String(answer))
    var m = batch * length
    var cells_out = batch if answer == BYTE_ANSWER_NEXT else m * cfg.vocab_size
    var n = cfg.n_total()
    var slots: List[Int] = [addr[0], addr[1]]
    var cells: List[Int] = [n, m]
    if lengths_address != 0:
        slots.append(lengths_address)
        cells.append(batch)
    var n_inputs = len(slots)
    slots.append(addr[2])
    cells.append(cells_out)
    _validate_slot_table(slots, cells, n_inputs)
    var params = _read_f32(addr[0], n)
    var ids = _read_ids(addr[1], m)
    var lengths = _read_ids(lengths_address, batch) if lengths_address != 0 else List[Int32]()
    byte_logits_validate(ids, batch, length, cfg)
    byte_logits_validate_params(params, cfg)
    # lane/neural-net-experiment: the answer lands in the caller's array by
    # one device-to-host copy (`byte_logits_from_params_into`), no host
    # List, no second copy; the caller's array is alive for the whole call.
    var session = ByteLMSession()
    session.busy = True
    var written = 0
    try:
        session.ctx = neural_ctx[_NEURAL_CTX]()
        written = byte_logits_from_params_into(session.ctx.value(), params, ids, batch, length, cfg, answer, lengths,
                                               addr[2])
        session.ctx.value().synchronize()
        session.ctx = None
    except error:
        session.busy = False
        raise error
    session.busy = False
    session.usable = False
    if written != cells_out:
        raise Error("byte LM: the stateless forward wrote " + String(written) + " values, expected "
            + String(cells_out))
    return written
