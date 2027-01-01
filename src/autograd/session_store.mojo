# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NN_SESSION family's state store (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): the slot of one state
(Session, BatchSource, ImportedProgram, GraphIR, Program), the process-wide store (a named shared slot: one value per
process whichever image reads it) and its mint and lookup, moved UNCHANGED out of autograd/session_member.mojo (which
imports them back), so a layer that reads a session tensor (autograd/session_tensor_io.mojo: NnLayer, NnOptim,
NnGenerator, once per call) resolves the handle without compiling the session member. A LEAF: no tape, no executor."""
from core.member_store import MemberStore
from core.batch_source_spec import BatchSourceSpec  # lane untangle-nn: the spec's words only, not the reader
from autograd.program_array_position import ProgramArrayPosition
from autograd.program_export_words import ProgramExport  # rt4r2-rest: SessionSlot.exported (untangle-nn: the words only)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct SessionSlot(Copyable, Movable, Defaultable):
    var kind: Int
    # Session (kind 0): the session's id and OpsSession address (0: closed), its record flag, the scratch lists;
    # an ImportedProgram (kind 2) keeps in `ints` its outputs declared int32 (1 each; set once by import_model) and in
    # `hs` the ranks the model file declares, inputs then outputs, when one of them is below two
    # (autograd/autograd_program_run.mojo `imported_ranks`; empty otherwise)
    var sid: Int
    var addr: Int
    var record: Bool
    var hs: List[Int]
    var ints: List[Int]
    var fs: List[Float32]
    # Program / ImportedProgram (kinds 4, 2): the owning session's member handle and the program id (0: freed);
    # the last fit's curve, epochs run, branch counts and validation curve (the Python attributes)
    var owner: Int
    var pid: Int
    var loss_curve: List[Float64]
    var n_iter: Int
    var branch_true: Int
    var branch_false: Int
    var has_branches: Bool
    var validation_curve: List[Float64]
    var has_validation: Bool
    var fitted: Bool
    # lane driver-gaps: a Program loaded by Session.load_training from a checkpoint taken inside an epoch of a fit on
    # arrays: THE ARRAY POSITION its next fit continues at (not present: an epoch boundary)
    var array_at: ProgramArrayPosition
    # BatchSource (kind 1): its words, its opened figures and the opened source kept across fits (0: none)
    var spec: BatchSourceSpec
    var n_records: Int
    var n_batches: Int
    var n_features: Int
    var max_length: Int
    var target_width: Int
    var src: Int
    # Session (kind 0), lane nn1b: the [kind, member handle] pairs of the second and later NEW states one call made
    # (load_control's condition and otherwise), read by the core's mint right after the call through
    # `call.out_states` (WIRING W1); cleared per such call, capacity kept
    var more_states: List[Int64]
    # GraphIR (kind 3), lane nn1b: the reader handle it holds (autograd/import_reader.mojo `onnx_read`, lane NN2b2's
    # onnx.read opens it and the state adopts it: closed at free), its source path, its opset, and the attribute
    # blocks built ONCE at adoption from the reader's metadata (UTF-8 JSON texts, each NUL-ended: inputs, outputs,
    # nodes, initializers, source), the reader's buffer addresses and sizes (the bytes `data_bytes` copies out)
    var reader: Int
    var opset: Int
    var graph_texts: List[List[UInt8]]
    var buffers: List[Int]
    var buffer_sizes: List[Int]
    # the int64 / float64 words an attribute export answers a view of (opset_, n_records, n_batches, n_iter_):
    # written at the export, kept in the slot so the view outlives the call
    var export_words: List[Int64]
    # lane nn2b2: an ImportedProgram made by import_model owns the session it was imported into (closed at its free);
    # a GraphIR (kind 3) keeps the file read in `source` (its reader handle is `reader` above: integ2, one
    # mechanism); an ImportedProgram's inputs / outputs descriptors as JSON (`io`)
    var owns_owner: Bool
    var source: String
    var io: String
    # rt4r2-rest: the words a Program / ImportedProgram / DistributedProgram / PartitionedProgram export answers views
    # of (autograd/owned_program_member.mojo ProgramExport); an owned program's gather is cleared by each method call
    var exported: ProgramExport
    # lane w1341, A PROGRAM MAPPED WITHOUT axis_size (Program.vmap; autograd/program_vmap_open.mojo; both empty for every
    # other program): `pid` is then the program BEFORE the maps, `vmap_steps` the count of
    # maps and then each map in its order, [the count of units or 0: read from a run's arrays; an axis an input; an axis an
    # output], and `vmap_made` the programs made for the counts met so far, each [its id; a count a map]
    var vmap_steps: List[Int]
    var vmap_made: List[Int]

    def __init__(out self):
        self.kind = 0
        self.sid = 0
        self.addr = 0
        self.record = False
        self.hs = List[Int]()
        self.ints = List[Int]()
        self.fs = List[Float32]()
        self.owner = 0
        self.pid = 0
        self.loss_curve = List[Float64]()
        self.n_iter = 0
        self.branch_true = 0
        self.branch_false = 0
        self.has_branches = False
        self.validation_curve = List[Float64]()
        self.has_validation = False
        self.fitted = False
        self.array_at = ProgramArrayPosition()
        self.spec = BatchSourceSpec()
        self.n_records = 0
        self.n_batches = 0
        self.n_features = 0
        self.max_length = 0
        self.target_width = 0
        self.src = 0
        self.more_states = List[Int64]()
        self.reader = 0
        self.opset = 0
        self.graph_texts = List[List[UInt8]]()
        self.buffers = List[Int]()
        self.buffer_sizes = List[Int]()
        self.export_words = List[Int64]()
        self.owns_owner = False
        self.source = String("")
        self.io = String("")
        self.exported = ProgramExport()
        self.vmap_steps = List[Int]()
        self.vmap_made = List[Int]()


#: a released, foreign or made-up handle's refusal, in this family's own words (the store's `gone` parameter)
comptime _SESSION_GONE = "ValueError: this neural session state was released or never created"

# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as
# SessionMemberStore / _slot_address / _mint / _lookup (same lock, same handle words, the same refusal words through
# `gone`, the same family word). Callers (autograd/session_member.mojo, autograd/session_tensor_io.mojo) call
# `_STORE.mint` / `.lookup` / `.release`; a released state is now dropped after the store's unlock (was: under it).
# V4 / 4: the slot moved (generation / live from the slot to the store's cell; the store became
# MemberStoreTable[SessionSlot]); V3 rt4r2-rest: exported; name and version change together (lane concurrency). V5 / 5
# (lane w1065): `array_at` carries the scaler state of a training checkpoint. V6 / 6 (lane w1341): `vmap_steps`, `vmap_made`.
comptime _STORE = MemberStore[SessionSlot, "MojolearnNnSessionMemberStoreV6", 6, "neural session", _CHUNK, _INDEX_SPAN, _SESSION_GONE]
comptime _SlotPtr = MutPointer[SessionSlot, MutUntrackedOrigin]
