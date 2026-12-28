# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An optimizer as a Worker of the existing cross-vendor Coordinator (lane dist-optim, 2026-12-07): the gradient
all-reduce ACROSS PROCESSES through the one coordination mechanism, core/cross_vendor_native_run.mojo's protocol
(`mojolearn.cross-vendor.v1`), unchanged on the Coordinator's side.

The Coordinator (cross_vendor.Coordinator, core/cross_vendor_member.mojo kind 2) admits a group of workers that own
the logical shards 0..S-1 exactly once, then drives `steps` lockstep rounds: "step" to every worker; each replies
its shards' float32[n] gradients (non-chained); the Coordinator folds them in logical shard order with the base
entry of its column (`ordered_fold_step`: the first shard taken as it is); "apply" sends the total to every worker;
each commits and answers "completed" with its state digest; the digests must agree.

Here the worker is an optimizer (SGD / Adam / AdamW and the sequence optimizers of training/optim_member.mojo) and
its round is driven by the USER's `step_all_reduce(replica_grads)`: a shard is one replica, owned under its global
rank; the gradient a worker sends for replica r is g_r / W (training/optimizer_all_reduce.mojo ALL_REDUCE_SCALE, on
the optimizer's devices), so the Coordinator's fold is DDP's SUM of the quotients and the total every worker steps
with is the same bits as one process holding all W replicas (ALL_REDUCE_FOLD). Serial by nature: one network round
per step, in the Coordinator's fixed order; the arithmetic runs on the devices (the quotients) and in the
Coordinator's fold entry.

THE STATE CHAIN (lane dist-train, 2026-12-07; was a digest of the host parameters after every step). A worker
declares at hello the SHA-256 over its parameter tensors' float32 bytes in registry order, then the step count's
decimal text (`optimizer_state_digest`): the group starts from the same parameters. After every committed step it
declares state_t = SHA-256(state_{t-1} text, the received total's SHA-256 text, t's decimal text)
(`optimizer_worker_commit`): workers that agree on it started equal and stepped with the same totals, so, the step
being the same kernels on the same column (identical), they hold the same parameters and moments. Nothing is read
back from a device for it: the parameters may live on the device (params_to_device) or in a DistributedProgram's
workers (autograd/distributed_join.mojo), and per step only the total, already on the host from the network, is
hashed.
"""
from std.math import isfinite
from core.sha256 import Sha256, sha256_hex_addr
from core.transport_header import (
    TransportHeader, transport_header_find, transport_header_has, transport_header_int, transport_header_bool,
    transport_header_text,
)
from core.native_transport_run import transport_clock, transport_send_words, transport_hostname
from core.native_posix_transport_run import posix_close
from training.cross_vendor_native_run import (
    CROSS_PROTOCOL, CrossWorkerState, cross_worker_begin, cross_worker_end, cross_worker_receive,
    cross_header_put_floats, _cross_nap,
)
from training.cross_vendor_native_run import CROSS_PROTOCOL_V2, cross_header_floats  # lane driver-gaps
from training.cross_vendor_socket_run import cross_socket_open

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct OptimizerWorker(Movable):
    """One optimizer's membership of a Coordinator's group: the protocol state (the existing `CrossWorkerState`,
    its buffers allocated once at join by `cross_worker_begin`), whether a command is already read, the next round
    and the world size the quotients divide by."""
    var w: CrossWorkerState
    var joined: Bool
    var pending: Bool
    var round: Int
    var world: Int
    var state: String  # THE STATE CHAIN's current state (the hello digest at join)
    # audit-dist (2026-12-07): the received total's SHA-256 text when the exchange already checked it against the
    # Coordinator's (empty otherwise), so the commit does not hash the same n words a second time; and the reply's
    # zero loss words (one a shard), made once at join, not a List a step
    var total_hex: String
    var zero_losses: List[Float64]
    # lane driver-gaps (2026-12-08): the worker speaks CROSS_PROTOCOL_V2 (core/cross_vendor_native_run.mojo THE
    # DENOMINATOR PROTOCOL; set by the caller before the join: a joined DistributedProgram), and the round's every-
    # shard losses and denominators the apply frame relayed (logical shard order; read once a round)
    var v2: Bool
    var all_losses: List[Float64]
    var all_dens: List[Float64]

    def __init__(out self):
        self.w = CrossWorkerState()
        self.joined = False
        self.pending = False
        self.round = 0
        self.world = 0
        self.state = String("")
        self.total_hex = String("")
        self.zero_losses = List[Float64]()
        self.v2 = False
        self.all_losses = List[Float64]()
        self.all_dens = List[Float64]()


def optimizer_state_digest(addresses: List[Int], nbytes: List[Int], t: Int) -> String:
    """SHA-256 over the parameter tensors in registry order, then `t` as decimal text."""
    var hasher = Sha256()
    for j in range(len(addresses)):  # driver-loop: over the parameter tensors in registry order
        hasher.update(addresses[j], nbytes[j])
    hasher.update_text(String(t))
    return hasher.hexdigest()


def _send(w: CrossWorkerState, header: TransportHeader, payload: Int, payload_bytes: Int) raises:
    var frame = header.encode(payload_bytes)
    transport_send_words(w.fd, w.socket_timeout, Int(frame.unsafe_ptr()), len(frame), payload, payload_bytes)
    _ = len(frame)


def _command(w: CrossWorkerState) raises -> String:
    var head = Int(w.head.unsafe_ptr())
    if transport_header_has(head, w.head_bytes, "cmd"):
        return transport_header_text(head, w.head_bytes, "cmd")
    return String("None")


def _refused(w: CrossWorkerState) raises:
    var head = Int(w.head.unsafe_ptr())
    var reason = String("")
    if transport_header_has(head, w.head_bytes, "reason"):
        reason = transport_header_text(head, w.head_bytes, "reason")
    raise Error("CrossVendorMismatch: coordinator refused: " + reason)


def optimizer_worker_join(mut ow: OptimizerWorker, host: String, port: Int, name: String, shards: List[Int],
                          world: Int, vendor: String, connect_timeout: Float64, timeout: Float64, n: Int,
                          state: String) raises:
    """Connect (retried every 2 s until connect_timeout), declare the hello (the Worker's fields: protocol, name,
    vendor, shards, completed 0, state, n_total, chained False) and read the first command. Blocks until the
    Coordinator has admitted its whole group."""
    if ow.joined:
        raise Error("RuntimeError: mojolearn optimizer: already joined a Coordinator; leave() first")
    if len(shards) < 1:
        raise Error("ValueError: cross_vendor: workers require nonempty shard lists")
    for k in range(len(shards)):  # driver-loop: over this worker's replica ranks (admission, once)
        if shards[k] < 0 or shards[k] >= world:
            raise Error("ValueError: mojolearn optimizer: replica rank " + String(shards[k])
                + " is outside 0.." + String(world - 1) + " (world_size " + String(world) + ")")
        for i in range(k):  # small-loop(earlier ranks of this worker)
            if shards[i] == shards[k]:
                raise Error("ValueError: mojolearn optimizer: replica rank " + String(shards[k]) + " is given twice")
    if not (timeout > 0.0) or not isfinite(timeout) or not (connect_timeout >= 0.0) or not isfinite(connect_timeout):
        raise Error("ValueError: mojolearn optimizer: timeout must be > 0 and connect_timeout >= 0 (seconds)")
    ref w = ow.w
    w.name = name.copy() if name.byte_length() > 0 else transport_hostname()
    w.vendor = vendor.copy()
    w.shards = shards.copy()
    w.chained = False
    w.host = host.copy()
    w.port = port
    w.connect_timeout = connect_timeout
    w.timeout = timeout
    cross_worker_begin(w, n, 0, List[Int]())
    var deadline = transport_clock() + connect_timeout
    var fd = -1
    while True:  # driver-loop: over native connection retries within the configured deadline
        try:
            fd = cross_socket_open(host, port, 30.0, False)
            break
        except error:
            if String(error).startswith("InterruptedError:") or transport_clock() > deadline:
                cross_worker_end(w)
                raise error^
            _cross_nap(2.0)
    w.fd = fd
    w.socket_timeout = timeout
    try:
        var hello = TransportHeader()
        hello.put_text("protocol", String(CROSS_PROTOCOL_V2) if ow.v2 else String(CROSS_PROTOCOL))  # driver-gaps
        hello.put_text("name", w.name)
        hello.put_text("vendor", w.vendor)
        hello.put_words("shards", w.shards)
        hello.put_int("completed", 0)
        hello.put_text("state", state)
        hello.put_int("n_total", n)
        hello.put_bool("chained", False)
        _send(w, hello, 0, 0)
        cross_worker_receive(w)
    except error:
        posix_close(fd)
        cross_worker_end(w)
        raise error^
    ow.joined = True
    ow.pending = True
    ow.round = 0
    ow.world = world
    ow.state = state.copy()
    ow.total_hex = String("")
    ow.zero_losses = List[Float64](length=len(shards), fill=0.0)


def optimizer_worker_exchange(mut ow: OptimizerWorker, quotients: Int) raises -> Int:
    """One round up to the folded total: the "step" command (read now unless already read), the reply with this
    worker's shards' quotients (`quotients`: len(shards) x n float32, replica-major, from ALL_REDUCE_SCALE), then
    the "apply" frame. Returns the address of the total (float32[n], the received payload, checked against the
    Coordinator's SHA-256 when it names one). An optimizer reports a zero loss a shard (version 1)."""
    var none = List[Float64]()
    return optimizer_worker_round(ow, quotients, none, none)


def optimizer_worker_round(mut ow: OptimizerWorker, quotients: Int, losses: List[Float64],
                           dens: List[Float64]) raises -> Int:
    """`optimizer_worker_exchange`'s one body. Lane driver-gaps: a version-2 worker (`ow.v2`, a joined
    DistributedProgram) reports its shards' loss words `losses` and denominators `dens` (one a owned shard, in the
    owned order) and reads back every shard's (the apply frame's, into `ow.all_losses` / `ow.all_dens`, logical
    shard order): the group's whole loss fold. Empty `losses`: the zero words made at join."""
    ref w = ow.w
    var n = w.n
    if not ow.pending:
        cross_worker_receive(w)
    ow.pending = False
    var head = Int(w.head.unsafe_ptr())
    var command = _command(w)
    if command == "refuse":
        _refused(w)
    if command == "done":
        raise Error("RuntimeError: mojolearn optimizer: the Coordinator has driven all its steps; leave() ends "
            + "the membership")
    if command != "step":
        raise Error("CrossVendorMismatch: optimizer worker expected the step command, got " + command)
    var step = transport_header_int(head, w.head_bytes, "step")
    if step != ow.round:
        raise Error("CrossVendorMismatch: worker completed step differs from coordinator")
    if transport_header_has(head, w.head_bytes, "chained") and transport_header_bool(head, w.head_bytes, "chained"):
        raise Error("CrossVendorMismatch: coordinator and worker disagree on the protocol")
    var reply = TransportHeader()
    reply.put_int("step", step)
    reply.put_words("shards", w.shards)
    if len(losses) > 0:
        if len(losses) != len(w.shards):
            raise Error("RuntimeError: mojolearn core: a worker reports one loss word a shard it owns")
        cross_header_put_floats(reply, "losses", losses)
    else:
        # an optimizer has no loss of its own: every shard reports 0
        cross_header_put_floats(reply, "losses", ow.zero_losses)
    if ow.v2:
        # lane driver-gaps (version 2): one loss denominator a owned shard
        if len(dens) != len(w.shards):
            raise Error("RuntimeError: mojolearn core: a version-2 worker reports one denominator a shard it owns")
        cross_header_put_floats(reply, "dens", dens)
    _send(w, reply, quotients, len(w.shards) * n * 4)
    ow.total_hex = String("")
    cross_worker_receive(w)
    command = _command(w)
    if command == "refuse":
        _refused(w)
    if command != "apply":
        raise Error("CrossVendorMismatch: optimizer worker expected the apply command, got " + command)
    if w.payload_bytes != n * 4:
        raise Error("CrossVendorMismatch: summed gradient has the wrong size")
    var source = Int(w.payload.unsafe_ptr())
    var named = transport_header_find(head, w.head_bytes, "total_sha256")
    if named[0] >= 0 and Int(_U8P(unsafe_from_address=head)[unsafe_offset=named[0]]) != 110:
        var expected = String("")
        try:
            expected = transport_header_text(head, w.head_bytes, "total_sha256")
        except:
            raise Error("CrossVendorMismatch: total hash differs from the coordinator")
        var got = sha256_hex_addr(source, n * 4)
        if got != expected:
            raise Error("CrossVendorMismatch: total hash differs from the coordinator")
        ow.total_hex = got^
    if ow.v2:
        # lane driver-gaps: every shard's loss and denominator, as the Coordinator relayed them (one parse each a
        # round; the round is a network exchange, serial by nature)
        ow.all_losses = cross_header_floats(head, w.head_bytes, "losses")
        ow.all_dens = cross_header_floats(head, w.head_bytes, "dens")
        if len(ow.all_losses) != ow.world or len(ow.all_dens) != ow.world:
            raise Error("CrossVendorMismatch: the coordinator relayed " + String(len(ow.all_dens))
                        + " loss denominators for " + String(ow.world) + " logical shards (protocol "
                        + CROSS_PROTOCOL_V2 + ")")
    return source


def optimizer_worker_commit(mut ow: OptimizerWorker) raises:
    """After the optimizer stepped with the total (the received payload, still held): "completed" and the next
    state of THE STATE CHAIN. One SHA-256 over the total's n float32 words a step, no device read."""
    ow.round += 1
    var hasher = Sha256()
    hasher.update_text(ow.state)
    if ow.total_hex.byte_length() > 0:
        hasher.update_text(ow.total_hex)  # the exchange hashed this payload already (audit-dist)
    else:
        hasher.update_text(sha256_hex_addr(Int(ow.w.payload.unsafe_ptr()), ow.w.n * 4))
    ow.total_hex = String("")
    hasher.update_text(String(ow.round))
    ow.state = hasher.hexdigest()
    var reply = TransportHeader()
    reply.put_int("completed", ow.round)
    reply.put_text("state", ow.state)
    _send(ow.w, reply, 0, 0)


def optimizer_worker_close(mut ow: OptimizerWorker):
    """Drop the membership without reading further (FREE, or after a refusal)."""
    if ow.joined:
        posix_close(ow.w.fd)
        cross_worker_end(ow.w)
    ow.joined = False
    ow.pending = False


def optimizer_worker_leave(mut ow: OptimizerWorker) raises -> Int:
    """End the membership: read the Coordinator's next command, which must be "done" (its steps all driven).
    Returns the rounds committed."""
    if not ow.joined:
        raise Error("RuntimeError: mojolearn optimizer: leave() without join()")
    var rounds = ow.round
    try:
        if not ow.pending:
            cross_worker_receive(ow.w)
        ow.pending = False
        var command = _command(ow.w)
        if command == "refuse":
            _refused(ow.w)
        if command != "done":
            raise Error("CrossVendorMismatch: worker left before the coordinator's last step (it sent " + command + ")")
    except error:
        optimizer_worker_close(ow)
        raise error^
    optimizer_worker_close(ow)
    return rounds
