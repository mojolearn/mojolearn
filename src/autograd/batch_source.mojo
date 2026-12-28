# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BATCH SOURCE: streamed, variable-sized training batches read from sharded files on disk, in Mojo
(lane batch-source, Andrew 2026-11-25: "train any custom model on streamed, variable-sized batches").

What existed: `lm_corpus.TokenBatches` (core/lm_batch_run.mojo) serves FIXED-length rows of one mapped token
file to the byte LM trainer, and `Program.fit` batches arrays already in memory. Neither streams variable-length
records from disk, buckets them, pads each batch to its own length or keeps a resumable position. This module is
that source; `Program.fit(source=)` (autograd/program_runtime.mojo, the streamed instance of the fit loop) is its
consumer. Fits that pass arrays run the loop instance they ran before (the streamed one is a separate comptime
instance).

FORMAT (`mojolearn-batch-shards v1`). A directory holding `index.txt` and plain NumPy `.npy` files, so a shard is
written with `numpy.save` and nothing else:

    index.txt                 line 1: `mojolearn-batch-shards v1`; then one line `shard <stem>` per shard, in order
    <stem>.steps.npy          float32 (total_steps, F), C order: every record's steps, record after record
    <stem>.offsets.npy        int64 (n + 1,): record r is steps[offsets[r]:offsets[r + 1]] (length >= 1)
    <stem>.targets.npy        optional, float32 (n, W), C order: one target row per record

Every shard has the same F, the same W and the same set of files. The records are numbered over the shards in index
order. The index's first line is the format word: any other word is refused by name.

THE SEAL (lane fable-finalize, 2026-11-25). A shard line may end in ` sha256:<64 hex digits>`: the shard's CONTENT
DIGEST, the SHA-256 of the SHA-256 digests of its steps, offsets and targets files (the whole files, header
included; an absent targets file counts as 32 zero bytes). `batch_source_seal` (`BatchSource.seal(path)`) writes
those words: it is the last step of producing the shards, reads each file once (one host task a file) and
replaces index.txt whole. An index is sealed when every shard line carries a digest (a mix is refused). The digests
are part of the FINGERPRINT of a sealed source, so a saved position or a training checkpoint is bound to the bytes
the shards held when they were sealed, at no cost at open or at save (the corpus is never read again: the index
is). A resume (a training checkpoint, `load_state_dict`) needs a sealed source and refuses an unsealed one by
name: without the digest, other data with the same record lengths could not be told from the data that was trained.
Shards that are rewritten are sealed again; a stale digest (files changed under a sealed index) is the one case
this cannot see, and re-sealing is the remedy.

FIELDS a Program input (or the fit's target) reads, each batch with B rows and padded length L (the longest record
of THIS batch): "steps" (B, L, F) with zeros past each record's length; "lengths" (B, 1) float32; "mask" (B, L)
float32, 1 at a real step, 0 at padding; "targets" (B, W).

THE PLAN of an epoch e (host integers only, the same on every vendor and the host column): the record order is the
identity, or, with shuffle, a Fisher-Yates permutation drawn from splitmix64 keyed by (seed, e, 0); the order is cut
into windows of batch * bucket records; each window is sorted by length (stable: ties keep the order) and cut into
batches of `batch` records, so a batch holds records of similar length; with shuffle the batch order is then
permuted by a second stream keyed by (seed, e, 1). bucket = 1 is no bucketing. Every epoch has the same number of
batches (n_batches below). Parallel plan: the windows are sorted on host tasks (independent units, one per
window); the two Fisher-Yates walks are serial by nature (each swap reads the previous state) and are integer work
over the record ids, once an epoch.

THE READ of one batch: each record is one `pread` of its steps (and its target row) into its own row of the host
buffers, the padding zero-filled, on host tasks (one record a task: the reads are independent). PREFETCH: the fit
loop reads the NEXT batch into the host buffers right after it has queued the current batch's training, so on a
GPU the disk reads run while the device trains (the upload copies the host words into the executor's staging at
once, autograd/program_runtime.mojo). On the HOST executor the two do not overlap, and cannot without a new
mechanism: a host step runs on the calling thread and returns when it is done, so the read-ahead starts after it;
each of the two uses every core in turn (the read one task a record, the step its kernels' own tasks), and
core/host_parallel.mojo has parallel loops only, no task that outlives its call. Overlapping them needs a
background host task; with all cores already busy in the step it would win the reads' I/O wait and nothing else.

THE POSITION is (epoch, consumed): `consumed` batches of `epoch` have been trained (their optimizer step is
queued). The read-ahead batch is NOT consumed: a checkpoint records the consumed position, so a resume continues
with the batch that was read ahead but never trained. `held_*` below is the read-ahead; `epoch` / `consumed` the
consumed position.

THE OWNER (lane fr2-followups). The public `BatchSource` handle holds its opened source on a native owner
(providers/python/batch_source_pyapi_door.mojo `BatchSourceOwner`), built once and kept across `fit` calls: the
index, the record table, the epoch's plan, the shard descriptors, the host buffers and the read-ahead batch. So a
`fit(source=, steps=1)` loop costs O(batch) a step, not O(records) (re-reading the index and every offset table and
replanning the epoch per call), and the batch read ahead after one call's last step is the next call's first. A
position written to the handle from outside a fit (`load_state_dict`, `Session.load_training`) drops the owner; the
next fit rebuilds it once at that position. The streamed Sequential and recurrent-estimator fits keep theirs the
same way (lane w3i11-source-keep; the note "the streamed fits" below): each door image has its own owner type, and
the training image uses that owner's source in place through its address.

THE WAIT (device executor). An upload's host words are staged until the next sync (sequence/exec_device.mojo), so a
streamed fit that never waited would hold one staged batch per queued step if the disk is faster than the device.
The loop waits when the words staged since its last wait reach BATCH_SOURCE_STAGE_WORDS, not once per batch: a wait
costs the device one idle gap (the host's upload and enqueue of the next batch) whatever the batch size, and what
it bounds is host memory, so the bound is on memory. A batch at least that large waits every batch, as before. A source also has a FINGERPRINT (FNV-1a over the record count, F, W and every record's length),
so a position is never applied to other data.
"""
from std.ffi import c_int, external_call
from std.sys.info import CompilationTarget
from std.sys.compile import is_defined
from std.builtin.sort import sort
from sequence.ops import FP
from sequence.exec_trait import Exec
from autograd.rankn import ShapeN
from core.native_posix_transport_run import posix_errno
from training.byte_checkpoint_native_run import byte_file_write, ByteCheckpointWriteFailure
from core.host_parallel import host_parallelize
from core.sha256 import Sha256
from core.native_archive_span import ArchiveSpan
from core.native_archive_npy import NativeNpyLayout, ArchiveLiteralWarning, native_npy_layout_collect
# lane untangle-nn (2026-12-09): `BatchSourceSpec` moved UNCHANGED to core/batch_source_spec.mojo (the front's split
# form and the session store hold a spec without this reader); imported back here
from core.batch_source_spec import BatchSourceSpec

comptime BATCH_SOURCE_FORMAT = "mojolearn-batch-shards v1"
comptime BS_FIELD_STEPS = 1
comptime BS_FIELD_LENGTHS = 2
comptime BS_FIELD_MASK = 3
comptime BS_FIELD_TARGETS = 4
comptime _BS_HEADER_LIMIT = 65536
comptime _BS_INDEX_LIMIT = 16777216
#: The digest words of a sealed shard line: ` sha256:` then 64 lowercase hex digits (72 bytes).
comptime _BS_SEAL_WORD = " sha256:"
comptime _BS_SEAL_BYTES = 72
#: Bytes one sealing task reads and hashes at a time (its only buffer: memory a task = 1 MiB).
comptime _BS_SEAL_CHUNK = 1048576
comptime _Bytes = Pointer[UInt8, MutUntrackedOrigin]
#: Words of upload staging a streamed fit queues before it waits for the device (module note THE WAIT): 2^24
#: float32 words = 64 MB of host memory, whatever the batch shape.
comptime BATCH_SOURCE_STAGE_WORDS = 1 << 24

# Sabotage arms (tools/identity_lanes/coverage_sabotage.tsv coverage-autograd-batch_source_*; lane
# ops-batch-source-resume). Off in every build; an arm's patch switches one on. The plain name faults the device
# executor only, _HOST the host executor only (comptime E.IS_DEVICE at the one use, `batch_source_saved`).
#   READ_AHEAD: the position a fit hands back for a checkpoint is one batch past the consumed one (the position a
#   loop that counted its read-ahead as trained would record), so a resume skips a batch that was never trained.
comptime BATCH_SOURCE_SABOTAGE_READ_AHEAD = is_defined["MOJOLEARN_BATCH_SOURCE_SABOTAGE_READ_AHEAD"]()
comptime BATCH_SOURCE_SABOTAGE_READ_AHEAD_HOST = is_defined["MOJOLEARN_BATCH_SOURCE_SABOTAGE_READ_AHEAD_HOST"]()
# Lane stream-fits (2026-11-25): the same fault in the streamed Sequential and recurrent-estimator fits
# (`batch_source_fit_saved`), on one side each; lane ops-composed-cases (cases sequential-stream-resume and
# gru-stream-resume) must REFUSE under either.
comptime BATCH_SOURCE_SABOTAGE_FIT_READ_AHEAD = is_defined["MOJOLEARN_BATCH_SOURCE_SABOTAGE_FIT_READ_AHEAD"]()
comptime BATCH_SOURCE_SABOTAGE_FIT_READ_AHEAD_HOST = is_defined[
    "MOJOLEARN_BATCH_SOURCE_SABOTAGE_FIT_READ_AHEAD_HOST"
]()


def batch_source_field(name: String) raises -> Int:
    """The field code of a field name; anything else is refused by name."""
    if name == "steps":
        return BS_FIELD_STEPS
    if name == "lengths":
        return BS_FIELD_LENGTHS
    if name == "mask":
        return BS_FIELD_MASK
    if name == "targets":
        return BS_FIELD_TARGETS
    raise Error("ValueError: BatchSource: unknown field '" + name + "' (fields: steps, lengths, mask, targets)")


def batch_source_field_name(code: Int) -> String:
    if code == BS_FIELD_STEPS:
        return "steps"
    if code == BS_FIELD_LENGTHS:
        return "lengths"
    if code == BS_FIELD_MASK:
        return "mask"
    return "targets"


def batch_source_field_rank(code: Int) -> Int:
    """The rank of a field's batch array: steps (B, L, F) 3, every other field 2."""
    return 3 if code == BS_FIELD_STEPS else 2


comptime _IP = MutPointer[Int, MutUntrackedOrigin]


@always_inline
def _ip(address: Int) -> _IP:
    """An untracked view of an Int list's storage (host tasks write disjoint cells; the owner outlives the split)."""
    return _IP(unsafe_from_address=address)


@always_inline
def _mix(x: UInt64) -> UInt64:
    var z = x + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def _stream_key(seed: UInt64, epoch: Int, salt: Int) -> UInt64:
    return _mix(seed ^ _mix(UInt64(epoch) * UInt64(0x100000001B3) + UInt64(salt)))


def _fisher_yates(mut values: List[Int], key: UInt64):
    """Permute `values` in place with the splitmix64 stream from `key`. Serial by nature: each swap reads the
    state the previous one left."""
    var state = key
    var i = len(values) - 1
    while i > 0:  # driver-loop: over the permutation's swaps (host integers, once an epoch)
        state = _mix(state)
        var j = Int(state % UInt64(i + 1))
        var t = values[i]
        values[i] = values[j]
        values[j] = t
        i -= 1


def _open_read(path: String) raises -> Int:
    if path.byte_length() == 0 or path.find("\0") >= 0:
        raise Error("ValueError: BatchSource: a shard path is empty or contains NUL")
    var cwd = -100  # AT_FDCWD
    var flags = 0x80000  # O_RDONLY | O_CLOEXEC
    comptime if CompilationTarget.is_macos():
        cwd = -2
        flags = 0x1000000
    var fd = -1
    var cpath = path  # as_c_string_slice mutates: an owned copy, named again after the last open
    while fd < 0:  # driver-loop: an interrupted open is taken up again
        fd = Int(external_call["openat", c_int, num_fixed_args=3](
            c_int(cwd), cpath.as_c_string_span().ptr(), c_int(flags), c_int(0)))
        if fd < 0:
            var number = posix_errno()
            if number != 4:
                raise Error("FileNotFoundError: BatchSource: cannot open " + path + " (errno " + String(number) + ")")
    _ = cpath^
    return fd


def _pread(fd: Int, address: Int, count: Int, offset: Int) -> Int:
    """Read `count` bytes at file `offset` into `address`: the bytes read (fewer only at the end of the file),
    or -errno. Safe from several host tasks at once (pread has no shared file position)."""
    var done = 0
    while done < count:  # driver-loop: over partial reads of one range
        var got = external_call["pread", Int](Int32(fd), _Bytes(unsafe_from_address=address + done), count - done,
                                              offset + done)
        if got > 0:
            done += got
        elif got == 0:
            return done
        else:
            var number = posix_errno()
            if number != 4:
                return -number
    return done


def _file_size(fd: Int) -> Int:
    # The signature is the standard library's own (FileHandle.seek declares lseek as (Int, Int64, Int) -> Int64); one
    # library holds ONE declaration of a C symbol, and a second with other types fails at lowering, an hour into the
    # build ("existing function with conflicting signature", 2026-12-08, once safetensors_core's fh.seek shared the image).
    return Int(external_call["lseek", Int64](Int(fd), Int64(0), Int(2)))


def _close(fd: Int):
    if fd >= 0:
        _ = external_call["close", c_int](c_int(fd))


struct _Npy(Copyable, Movable):
    """One opened .npy file: its descriptor, dtype, shape and the payload's byte offset."""

    var fd: Int
    var dtype: String
    var shape: List[Int]
    var offset: Int

    def __init__(out self):
        self.fd = -1
        self.dtype = String("")
        self.shape = List[Int]()
        self.offset = 0


def _open_npy(path: String) raises -> _Npy:
    """Open `path` and admit its .npy header (core/native_archive_npy.mojo's parser, the one the archive reader
    uses); only C order is accepted."""
    var out = _Npy()
    out.fd = _open_read(path)
    try:
        var size = _file_size(out.fd)
        var head = List[UInt8](length=12, fill=0)
        if size < 12 or _pread(out.fd, Int(head.unsafe_ptr()), 12, 0) != 12:
            raise Error("ValueError: BatchSource: " + path + " is not an .npy file")
        var begin = 10 if head[6] == 1 else 12
        var header = Int(head[8]) | (Int(head[9]) << 8)
        if head[6] != 1:
            header = header | (Int(head[10]) << 16) | (Int(head[11]) << 24)
        if header < 0 or header > _BS_HEADER_LIMIT or begin + header > size:
            raise Error("ValueError: BatchSource: " + path + " has a bad .npy header")
        var raw = List[UInt8](length=begin + header, fill=0)
        if _pread(out.fd, Int(raw.unsafe_ptr()), begin + header, 0) != begin + header:
            raise Error("ValueError: BatchSource: " + path + " is truncated")
        # The span claims the file's size so the parser's payload check sees the whole file; it reads only the
        # header bytes held in `raw`.
        var warnings = List[ArchiveLiteralWarning]()
        var layout = native_npy_layout_collect(ArchiveSpan(Int(raw.unsafe_ptr()), size), 12, 0, warnings)
        _ = raw^  # the parser read through the raw address
        if layout.fortran:
            raise Error("ValueError: BatchSource: " + path + " is in Fortran order; save it in C order")
        out.dtype = layout.dtype
        out.shape = layout.shape.copy()
        out.offset = begin + header
    except error:
        _close(out.fd)
        raise error
    return out^


def _ascii(bytes: List[UInt8], start: Int, stop: Int) raises -> String:
    """Bytes [start, stop) as text; a byte above 127 is refused (index lines are ASCII)."""
    var out = String("")
    for k in range(start, stop):  # driver-loop: over one index line's bytes
        if bytes[k] > 127 or bytes[k] == 0:
            raise Error("ValueError: BatchSource: index.txt holds a byte that is not printable ASCII")
        out += chr(Int(bytes[k]))
    return out^


struct _Index(Movable):
    """index.txt: the shard stems in order and each shard's content digest (64 hex digits, or "" when the line
    carries none)."""

    var stems: List[String]
    var digests: List[String]

    def __init__(out self):
        self.stems = List[String]()
        self.digests = List[String]()

    def sealed(self) raises -> Bool:
        """True when every shard line carries a digest, False when none does; a mix is refused."""
        var with_digest = 0
        for k in range(len(self.digests)):  # driver-loop: over the index's shard lines
            if self.digests[k].byte_length() != 0:
                with_digest += 1
        if with_digest != 0 and with_digest != len(self.digests):
            raise Error("ValueError: BatchSource: index.txt seals some shards and not others; run "
                        + "BatchSource.seal(path) again after writing the shards")
        return with_digest != 0


def _is_hex(b: UInt8) -> Bool:
    return (b >= 48 and b <= 57) or (b >= 97 and b <= 102)


def _line_digest(bytes: List[UInt8], start: Int, stop: Int) -> Bool:
    """Does the line [start, stop) end in the seal words (` sha256:` and 64 lowercase hex digits), after at least
    one byte of stem?"""
    if stop - start < _BS_SEAL_BYTES + 1:
        return False
    var at = stop - _BS_SEAL_BYTES
    var word: List[UInt8] = [32, 115, 104, 97, 50, 53, 54, 58]  # the bytes of _BS_SEAL_WORD, " sha256:"
    for i in range(8):  # small-loop(8: the seal word's bytes)
        if bytes[at + i] != word[i]:
            return False
    for i in range(64):  # small-loop(64: the digest's hex digits)
        if not _is_hex(bytes[at + 8 + i]):
            return False
    return True


def _read_index(path: String) raises -> _Index:
    """The shard stems (and content digests, where sealed) of `<path>/index.txt`, after its format word."""
    var fd = _open_read(path + "/index.txt")
    var size = _file_size(fd)
    if size < 0 or size > _BS_INDEX_LIMIT:
        _close(fd)
        raise Error("ValueError: BatchSource: index.txt is too large")
    var bytes = List[UInt8](length=max(size, 1), fill=0)
    var got = _pread(fd, Int(bytes.unsafe_ptr()), size, 0)
    _close(fd)
    if got != size:
        raise Error("ValueError: BatchSource: cannot read index.txt")
    # each line as its byte range (a trailing CR dropped); the text is ASCII (stems that are not are refused)
    var starts = List[Int]()
    var stops = List[Int]()
    var start = 0
    for i in range(size + 1):  # driver-loop: over the index's bytes (a short text file)
        if i == size or bytes[i] == 10:
            var stop = i
            if stop > start and bytes[stop - 1] == 13:
                stop -= 1
            starts.append(start)
            stops.append(stop)
            start = i + 1
    if len(starts) == 0 or _ascii(bytes, starts[0], stops[0]) != BATCH_SOURCE_FORMAT:
        raise Error("ValueError: BatchSource: index.txt does not start with the format words '"
                    + BATCH_SOURCE_FORMAT + "'")
    var index = _Index()
    for i in range(1, len(starts)):  # driver-loop: over the index's shard lines
        if stops[i] == starts[i]:
            continue
        if stops[i] - starts[i] < 7 or _ascii(bytes, starts[i], starts[i] + 6) != "shard ":
            raise Error("ValueError: BatchSource: index.txt line " + String(i + 1) + " is not 'shard <stem>'")
        var stem_stop = stops[i]
        var digest = String("")
        if _line_digest(bytes, starts[i] + 6, stops[i]):
            stem_stop = stops[i] - _BS_SEAL_BYTES
            digest = _ascii(bytes, stops[i] - 64, stops[i])
        var stem = _ascii(bytes, starts[i] + 6, stem_stop)
        if stem.find("/") >= 0 or stem.find("\0") >= 0 or stem == "." or stem == "..":
            raise Error("ValueError: BatchSource: a shard stem names a file outside the directory")
        index.stems.append(stem)
        index.digests.append(digest)
    if len(index.stems) == 0:
        raise Error("ValueError: BatchSource: index.txt lists no shard")
    return index^


struct BatchSource(Movable):
    """An opened source: the shard descriptors, every record's (shard, first step, length), the current epoch's
    plan, the host buffers of the read-ahead batch and the consumed position. Opened by `batch_source_open`,
    released by `close` (the caller closes it on every path)."""

    var spec: BatchSourceSpec
    var width: Int
    var twidth: Int
    var max_len: Int
    var min_len: Int
    var n: Int
    var n_batches: Int
    var fingerprint: UInt64
    var sealed: Bool
    var steps_fd: List[Int]
    var steps_off: List[Int]
    var tgt_fd: List[Int]
    var tgt_off: List[Int]
    var rec_shard: List[Int]
    var rec_start: List[Int]
    var rec_len: List[Int]
    var rec_row: List[Int]
    var plan_epoch: Int
    var order: List[Int]
    var bounds: List[Int]
    var h_steps: List[Float32]
    var h_lens: List[Float32]
    var h_mask: List[Float32]
    var h_tgt: List[Float32]
    #: the read-ahead batch's record ids (float32, exact below 2^24), row by row (lane stream-fits-2: the streamed
    #: recurrent fits gather per-record sample weights and initial states with them)
    var h_ids: List[Float32]
    var held_epoch: Int
    var held_batch: Int
    var held_rows: Int
    var held_len: Int
    #: the `pad` the read-ahead batch was read with (a source kept across fits of models of other sequence lengths
    #: rereads a batch read at another length; lane w3i11-source-keep)
    var held_pad: Int
    var epoch: Int
    var consumed: Int
    #: the class admission of this opened source, done once an open, not once a fit call (lane w3i11-source-keep):
    #: 1 + the largest target of a passed scan (-1: none yet), and the per-class counts of the last counting pass
    #: with its key (classes * 2 + valid_steps; -1: none)
    var class_top: Int
    var class_counts: List[Int]
    var class_key: Int

    def __init__(out self, var spec: BatchSourceSpec):
        self.spec = spec^
        self.width = 0
        self.twidth = 0
        self.max_len = 0
        self.min_len = 0
        self.n = 0
        self.n_batches = 0
        self.fingerprint = 0
        self.sealed = False
        self.steps_fd = List[Int]()
        self.steps_off = List[Int]()
        self.tgt_fd = List[Int]()
        self.tgt_off = List[Int]()
        self.rec_shard = List[Int]()
        self.rec_start = List[Int]()
        self.rec_len = List[Int]()
        self.rec_row = List[Int]()
        self.plan_epoch = -1
        self.order = List[Int]()
        self.bounds = List[Int]()
        self.h_steps = List[Float32]()
        self.h_lens = List[Float32]()
        self.h_mask = List[Float32]()
        self.h_tgt = List[Float32]()
        self.h_ids = List[Float32]()
        self.held_epoch = -1
        self.held_batch = -1
        self.held_rows = 0
        self.held_len = 0
        self.held_pad = 0
        self.epoch = 0
        self.consumed = 0
        self.class_top = -1
        self.class_counts = List[Int]()
        self.class_key = -1

    def close(mut self):
        """Close every shard descriptor (idempotent)."""
        for k in range(len(self.steps_fd)):  # driver-loop: over shard descriptors
            _close(self.steps_fd[k])
            self.steps_fd[k] = -1
        for k in range(len(self.tgt_fd)):  # driver-loop: over shard descriptors
            _close(self.tgt_fd[k])
            self.tgt_fd[k] = -1

    def release_descriptors(self):
        """Close every shard descriptor without changing the source: the destructor of an owner that holds it
        (providers/python/batch_source_pyapi_door.mojo BatchSourceOwner). Use `close` everywhere else."""
        for k in range(len(self.steps_fd)):  # driver-loop: over shard descriptors
            _close(self.steps_fd[k])
        for k in range(len(self.tgt_fd)):  # driver-loop: over shard descriptors
            _close(self.tgt_fd[k])

    def window(self) -> Int:
        return self.spec.batch * self.spec.bucket

    def next_position(self, epoch: Int, batch: Int) -> Tuple[Int, Int]:
        """The batch after (epoch, batch)."""
        if batch + 1 < self.n_batches:
            return (epoch, batch + 1)
        return (epoch + 1, 0)

    def pending(self) -> Tuple[Int, Int]:
        """The next batch to train: the consumed position, normalised past an epoch's end."""
        if self.consumed >= self.n_batches:
            return (self.epoch + 1, 0)
        return (self.epoch, self.consumed)

    def holds(self, epoch: Int, batch: Int, pad: Int) -> Bool:
        """Whether the host buffers hold batch `batch` of `epoch` read with `pad` (the read-ahead a loop skips
        rereading)."""
        return self.held_epoch == epoch and self.held_batch == batch and self.held_pad == pad

    def seek(mut self, epoch: Int, consumed: Int) raises:
        """Move a kept source to the consumed position (epoch, consumed) in place: the resume position a training
        state carries (lane w3i11-source-keep; the open refused the same positions). The plan and the read-ahead
        are keyed by their epoch and batch, so nothing else changes."""
        if epoch < 0 or consumed < 0 or consumed > self.n_batches:
            raise Error("ValueError: BatchSource: the position (epoch " + String(epoch) + ", batch "
                        + String(consumed) + ") is outside the stream of "
                        + String(self.n_batches) + " batches an epoch")
        self.epoch = epoch
        self.consumed = consumed

    def plan(mut self, epoch: Int):
        """The record order and the batch bounds of `epoch` (module note THE PLAN). Kept for the epoch; a
        different epoch replans."""
        if self.plan_epoch == epoch:
            return
        var order = List[Int](capacity=self.n)
        for i in range(self.n):  # driver-loop: over record ids (host integers, once an epoch)
            order.append(i)
        if self.spec.shuffle:
            _fisher_yates(order, _stream_key(self.spec.seed, epoch, 0))
        var w = self.window()
        if self.spec.bucket > 1:
            var windows = (self.n + w - 1) // w
            var optr = _ip(Int(order.unsafe_ptr()))
            var lens = _ip(Int(self.rec_len.unsafe_ptr()))
            var n = self.n
            # key = length * w + position in the window: sorting the keys sorts by length, ties in window order
            def sort_window(k: Int) {imm optr, imm lens, imm n, imm w}:
                var lo = k * w
                var hi = min(n, lo + w)
                var keys = List[Int](capacity=hi - lo)
                for i in range(lo, hi):  # driver-loop: over one window's records
                    keys.append(lens[unsafe_offset=optr[unsafe_offset=i]] * w + (i - lo))
                sort(keys)
                var ids = List[Int](capacity=hi - lo)
                for i in range(hi - lo):  # driver-loop: over one window's records
                    ids.append(optr[unsafe_offset=lo + keys[i] % w])
                for i in range(hi - lo):  # driver-loop: over one window's records
                    optr[unsafe_offset=lo + i] = ids[i]
            host_parallelize(sort_window, windows, 64 * n)  # a record: its share of the window's sort, two copies
        # cut into batches: whole windows give `bucket` batches each, the last window ceil(rest / batch)
        var starts = List[Int]()
        var at = 0
        while at < self.n:  # driver-loop: over the epoch's batches (host integers)
            starts.append(at)
            var window_end = min(self.n, (at // w + 1) * w)
            at = min(at + self.spec.batch, window_end)
        var batches = len(starts)
        var pick = List[Int](capacity=batches)
        for b in range(batches):  # driver-loop: over the epoch's batches
            pick.append(b)
        if self.spec.shuffle:
            _fisher_yates(pick, _stream_key(self.spec.seed, epoch, 1))
        var planned = List[Int](capacity=self.n)
        var bounds = List[Int](capacity=batches + 1)
        bounds.append(0)
        for b in range(batches):  # driver-loop: over the epoch's batches in their drawn order
            var s = starts[pick[b]]
            var e = starts[pick[b] + 1] if pick[b] + 1 < batches else self.n
            for i in range(s, e):  # driver-loop: over one batch's record ids
                planned.append(order[i])
            bounds.append(len(planned))
        self.order = planned^
        self.bounds = bounds^
        self.plan_epoch = epoch

    def records(mut self, epoch: Int, batch: Int) -> List[Int]:
        """The record ids of batch `batch` of `epoch`, in row order."""
        self.plan(epoch)
        var out = List[Int]()
        for i in range(self.bounds[batch], self.bounds[batch + 1]):  # driver-loop: over one batch's rows
            out.append(self.order[i])
        return out^

    def read(mut self, epoch: Int, batch: Int, pad: Int = 0) raises:
        """Read batch `batch` of `epoch` into the host buffers (module note THE READ): one host task a record.
        `pad` (lane stream-fits): pad every row to at least `pad` steps (at most the longest record), so a model
        whose description fixes the sequence length (Sequential, the recurrent estimators) reads every batch at that
        length; 0 pads to the batch's own longest record, as Program.fit(source=) does."""
        if batch < 0 or batch >= self.n_batches:
            raise Error("ValueError: BatchSource: batch " + String(batch) + " is outside the epoch")
        if pad < 0 or pad > self.max_len:
            raise Error("ValueError: BatchSource: a batch is padded to at most the longest record ("
                        + String(self.max_len) + " steps), not " + String(pad))
        self.plan(epoch)
        # the host buffers are overwritten below: until this read succeeds they hold no batch (a source kept
        # across fit calls must not reuse a half-read batch after a failed read)
        self.held_epoch = -1
        self.held_batch = -1
        var lo = self.bounds[batch]
        var rows = self.bounds[batch + 1] - lo
        var length = pad
        for r in range(rows):  # driver-loop: over the batch's rows (its padded length)
            length = max(length, self.rec_len[self.order[lo + r]])
        var F = self.width
        var W = self.twidth
        var status = List[Int](length=rows, fill=0)
        var sp = _ip(Int(status.unsafe_ptr()))
        var ids = _ip(Int(self.order.unsafe_ptr())).unsafe_offset(lo)
        var shard = _ip(Int(self.rec_shard.unsafe_ptr()))
        var first = _ip(Int(self.rec_start.unsafe_ptr()))
        var lens = _ip(Int(self.rec_len.unsafe_ptr()))
        var rowin = _ip(Int(self.rec_row.unsafe_ptr()))
        var sfd = _ip(Int(self.steps_fd.unsafe_ptr()))
        var soff = _ip(Int(self.steps_off.unsafe_ptr()))
        var tfd = _ip(Int(self.tgt_fd.unsafe_ptr()))
        var toff = _ip(Int(self.tgt_off.unsafe_ptr()))
        var xs = FP(unsafe_from_address=Int(self.h_steps.unsafe_ptr()))
        var xl = FP(unsafe_from_address=Int(self.h_lens.unsafe_ptr()))
        var xm = FP(unsafe_from_address=Int(self.h_mask.unsafe_ptr()))
        var xt = FP(unsafe_from_address=Int(self.h_tgt.unsafe_ptr()))
        var xi = FP(unsafe_from_address=Int(self.h_ids.unsafe_ptr()))
        var has_t = W > 0
        def read_row(r: Int) {imm sp, imm ids, imm shard, imm first, imm lens, imm rowin, imm sfd, imm soff, imm tfd,
                               imm toff, imm xs, imm xl, imm xm, imm xt, imm xi, imm F, imm W, imm length, imm has_t}:
            var rec = ids[unsafe_offset=r]
            xi[unsafe_offset=r] = Float32(rec)
            var sh = shard[unsafe_offset=rec]
            var ln = lens[unsafe_offset=rec]
            var row = xs.unsafe_offset(r * length * F)
            var want = ln * F * 4
            var got = _pread(sfd[unsafe_offset=sh], Int(row), want, soff[unsafe_offset=sh] + first[unsafe_offset=rec] * F * 4)
            if got != want:
                sp[unsafe_offset=r] = got if got < 0 else -5
            for i in range(ln * F, length * F):  # driver-loop: over one row's padding words
                row[unsafe_offset=i] = Float32(0)
            xl[unsafe_offset=r] = Float32(ln)
            for t in range(length):  # driver-loop: over one row's steps (the mask)
                xm[unsafe_offset=r * length + t] = Float32(1) if t < ln else Float32(0)
            if has_t:
                var tw = W * 4
                var tg = _pread(tfd[unsafe_offset=sh], Int(xt.unsafe_offset(r * W)), tw, toff[unsafe_offset=sh] + rowin[unsafe_offset=rec] * tw)
                if tg != tw and sp[unsafe_offset=r] == 0:
                    sp[unsafe_offset=r] = tg if tg < 0 else -5
        # a row: one or two reads of a file (a system call and the copy out of its cache), its padding and its mask
        host_parallelize(read_row, rows, rows * (8192 + 2 * length * (F + 1)))
        for r in range(rows):  # driver-loop: over the batch's rows (their read status)
            if status[r] != 0:
                raise Error("OSError: BatchSource: reading record " + String(self.order[lo + r])
                            + " failed (" + (String("errno ") + String(-status[r]) if status[r] != -5 else String("short read")) + ")")
        self.held_epoch = epoch
        self.held_batch = batch
        self.held_rows = rows
        self.held_len = length
        self.held_pad = pad




def _fnv(h: UInt64, word: Int) -> UInt64:
    var x = h
    var v = UInt64(word)
    for k in range(8):  # small-loop(8: the bytes of one word)
        x = (x ^ ((v >> UInt64(8 * k)) & UInt64(255))) * UInt64(0x100000001B3)
    return x


def batch_source_open(var spec: BatchSourceSpec) raises -> BatchSource:
    """Open the shards of `spec.path`, admit every header and offset table, and return the source at the spec's
    consumed position. Refuses a bad format word, mismatched shards, a record of length 0, a fingerprint that
    differs from the one the handle was opened with (other data under the same path) and a position outside the
    stream. The descriptors stay open until `close`."""
    if spec.batch < 1:
        raise Error("ValueError: BatchSource: batch_size must be >= 1")
    if spec.bucket < 1:
        raise Error("ValueError: BatchSource: bucket_batches must be >= 1")
    var index = _read_index(spec.path)
    var sealed = index.sealed()
    var stems = index.stems.copy()
    var src = BatchSource(spec^)
    src.sealed = sealed
    try:
        var with_targets = False
        for k in range(len(stems)):  # driver-loop: over shards (open and admit, once a fit)
            var base = src.spec.path + "/" + stems[k]
            var steps = _open_npy(base + ".steps.npy")
            src.steps_fd.append(steps.fd)
            src.steps_off.append(steps.offset)
            var offsets = _open_npy(base + ".offsets.npy")
            if offsets.dtype != "<i8" or len(offsets.shape) != 1 or offsets.shape[0] < 2:
                _close(offsets.fd)
                raise Error("ValueError: BatchSource: " + base + ".offsets.npy must be int64 of shape (n + 1,)")
            var count = offsets.shape[0]
            var table = List[Int](length=count, fill=0)
            var got = _pread(offsets.fd, Int(table.unsafe_ptr()), count * 8, offsets.offset)
            _close(offsets.fd)
            if got != count * 8:
                raise Error("ValueError: BatchSource: " + base + ".offsets.npy is truncated")
            if steps.dtype != "<f4" or len(steps.shape) != 2:
                raise Error("ValueError: BatchSource: " + base + ".steps.npy must be float32 of shape (steps, F)")
            if k == 0:
                src.width = steps.shape[1]
            elif steps.shape[1] != src.width:
                raise Error("ValueError: BatchSource: shard " + stems[k] + " has another step width F")
            if src.width < 1 or table[0] != 0 or table[count - 1] != steps.shape[0]:
                raise Error("ValueError: BatchSource: " + base + ".offsets.npy does not cover its steps file")
            var tfd = -1
            var toff = 0
            if k == 0:
                with_targets = _exists(base + ".targets.npy")
            if with_targets:
                var tg = _open_npy(base + ".targets.npy")
                tfd = tg.fd
                toff = tg.offset
                if tg.dtype != "<f4" or len(tg.shape) != 2 or tg.shape[0] != count - 1:
                    _close(tfd)
                    raise Error("ValueError: BatchSource: " + base + ".targets.npy must be float32 of shape (n, W)")
                if k == 0:
                    src.twidth = tg.shape[1]
                elif tg.shape[1] != src.twidth:
                    _close(tfd)
                    raise Error("ValueError: BatchSource: shard " + stems[k] + " has another target width W")
            elif _exists(base + ".targets.npy"):
                raise Error("ValueError: BatchSource: shard " + stems[k] + " has targets and the first shard has none")
            src.tgt_fd.append(tfd)
            src.tgt_off.append(toff)
            for r in range(count - 1):  # driver-loop: over the shard's records (the offset table, once a fit)
                var length = table[r + 1] - table[r]
                if length < 1:
                    raise Error("ValueError: BatchSource: shard " + stems[k] + " record " + String(r)
                                + " has no step (offsets must increase)")
                src.rec_shard.append(k)
                src.rec_start.append(table[r])
                src.rec_len.append(length)
                src.rec_row.append(r)
                src.max_len = max(src.max_len, length)
                src.min_len = length if src.min_len == 0 else min(src.min_len, length)
        src.n = len(src.rec_len)
        var w = src.window()
        var whole = src.n // w
        var rest = src.n - whole * w
        src.n_batches = whole * src.spec.bucket + (rest + src.spec.batch - 1) // src.spec.batch
        var h = UInt64(0xCBF29CE484222325)
        h = _fnv(h, src.n)
        h = _fnv(h, src.width)
        h = _fnv(h, src.twidth)
        for i in range(src.n):  # driver-loop: over record lengths (the fingerprint, once an open)
            h = _fnv(h, src.rec_len[i])
        if sealed:
            # the content digests the index recorded when the shards were sealed (module note THE SEAL): the
            # fingerprint of a sealed source moves when any byte of a sealed file did, and nothing is read for it
            for k in range(len(index.digests)):  # driver-loop: over shards (their digest words)
                var hex = index.digests[k].as_bytes()
                for i in range(len(hex)):  # small-loop(64: one digest's hex digits)
                    h = _fnv(h, Int(hex[i]))
        src.fingerprint = h
        if src.spec.fingerprint != 0 and src.spec.fingerprint != h:
            raise Error("ValueError: BatchSource: the shards under " + src.spec.path
                        + " are not the data this source (or its saved position) was opened on (their record "
                        + "lengths or their sealed content digests differ)")
        for k in range(len(src.spec.inputs)):  # driver-loop: over the requested fields
            if src.spec.inputs[k] == BS_FIELD_TARGETS and src.twidth == 0:
                raise Error("ValueError: BatchSource: the field 'targets' needs <stem>.targets.npy files")
        if src.spec.target == BS_FIELD_TARGETS and src.twidth == 0:
            raise Error("ValueError: BatchSource: target='targets' needs <stem>.targets.npy files")
        if src.spec.epoch < 0 or src.spec.consumed < 0 or src.spec.consumed > src.n_batches:
            raise Error("ValueError: BatchSource: the position (epoch " + String(src.spec.epoch) + ", batch "
                        + String(src.spec.consumed) + ") is outside the stream of "
                        + String(src.n_batches) + " batches an epoch")
        src.epoch = src.spec.epoch
        src.consumed = src.spec.consumed
        var rows = min(src.spec.batch, src.n)
        src.h_steps = List[Float32](length=max(1, rows * src.max_len * src.width), fill=Float32(0))
        src.h_lens = List[Float32](length=max(1, rows), fill=Float32(0))
        src.h_mask = List[Float32](length=max(1, rows * src.max_len), fill=Float32(0))
        src.h_tgt = List[Float32](length=max(1, rows * src.twidth), fill=Float32(0))
        src.h_ids = List[Float32](length=max(1, rows), fill=Float32(0))
    except error:
        src.close()
        raise error
    return src^


def _exists(path: String) -> Bool:
    try:
        var fd = _open_read(path)
        _close(fd)
        return True
    except:
        return False


def batch_source_seal(path: String) raises -> Int:
    """Seal the shard directory `path` (module note THE SEAL): admit it as `batch_source_open` does, take the
    SHA-256 of every shard file, and replace index.txt whole with the same shard lines, each ending in its shard's
    content digest. Returns the number of shards. Sealing a sealed directory rewrites the digests from the files as
    they are now.

    Parallel plan: one host task a file (three a shard: steps, offsets, targets), each reading its file in 1 MiB
    ranges with pread into its own buffer and hashing them in order; the worker count is the host's
    (core/host_parallel.mojo), the memory a task 1 MiB. A file's own hash is serial by nature (one SHA-256 chain
    over its bytes in order)."""
    # admission: every header and offset table, as an open (the plan settings do not matter to it)
    var probe = BatchSourceSpec()
    probe.path = path
    var admitted = batch_source_open(probe^)
    # the bytes of the three kinds of file (what the hash below reads), but for their headers
    var steps = 0
    for i in range(admitted.n):  # driver-loop: over records (their lengths, once a seal)
        steps += admitted.rec_len[i]
    var sealed_bytes = 4 * steps * admitted.width + admitted.n * (8 + 4 * admitted.twidth)
    admitted.close()
    var index = _read_index(path)
    var shards = len(index.stems)
    var files = 3 * shards
    var fds = List[Int](length=files, fill=-1)
    var status = List[Int](length=files, fill=0)
    var hex = List[UInt8](length=64 * files, fill=UInt8(48))
    try:
        for k in range(shards):  # driver-loop: over shards (their files opened for the hash)
            var base = path + "/" + index.stems[k]
            fds[3 * k] = _open_read(base + ".steps.npy")
            fds[3 * k + 1] = _open_read(base + ".offsets.npy")
            if _exists(base + ".targets.npy"):
                fds[3 * k + 2] = _open_read(base + ".targets.npy")
        var fp = _ip(Int(fds.unsafe_ptr()))
        var sp = _ip(Int(status.unsafe_ptr()))
        var hp = _Bytes(unsafe_from_address=Int(hex.unsafe_ptr()))
        def hash_file(u: Int) {imm fp, imm sp, imm hp}:
            if fp[unsafe_offset=u] >= 0:
                var chunk = List[UInt8](length=_BS_SEAL_CHUNK, fill=UInt8(0))
                var hasher = Sha256()
                var at = 0
                var more = True
                while more:  # driver-loop: over one file's 1 MiB ranges, in order
                    var got = _pread(fp[unsafe_offset=u], Int(chunk.unsafe_ptr()), _BS_SEAL_CHUNK, at)
                    if got <= 0:
                        sp[unsafe_offset=u] = got
                        more = False
                    else:
                        hasher.update(Int(chunk.unsafe_ptr()), got)
                        at += got
                _ = chunk^  # the reads and the hash went through its address
                var digest_text = hasher.hexdigest()
                var digits = digest_text.as_bytes()
                for i in range(64):  # small-loop(64: the digest's hex digits)
                    hp[unsafe_offset=64 * u + i] = digits[i]
        host_parallelize(hash_file, files, 8 * sealed_bytes)  # SHA-256: about eight scalar operations a byte
    except error:
        for u in range(files):  # driver-loop: over opened shard files
            _close(fds[u])
        raise error
    for u in range(files):  # driver-loop: over opened shard files
        _close(fds[u])
    for u in range(files):  # driver-loop: over the files' read status
        if status[u] != 0:
            raise Error("OSError: BatchSource.seal: reading shard " + index.stems[u // 3] + " failed (errno "
                        + String(-status[u]) + ")")
    # the new index: the format word, then every shard line with its digest (the SHA-256 of its three files'
    # digests as 96 raw bytes; an absent targets file is 32 zero bytes)
    var text = String(BATCH_SOURCE_FORMAT) + "\n"
    for k in range(shards):  # driver-loop: over shards (their index lines)
        var raw = List[UInt8](length=96, fill=UInt8(0))
        for f in range(3):  # small-loop(3: a shard's files)
            if fds[3 * k + f] < 0:
                continue
            for i in range(32):  # small-loop(32: a digest's bytes)
                raw[32 * f + i] = UInt8(_hex_value(hex[64 * (3 * k + f) + 2 * i]) * 16
                                        + _hex_value(hex[64 * (3 * k + f) + 2 * i + 1]))
        var shard_hash = Sha256()
        shard_hash.update(Int(raw.unsafe_ptr()), 96)
        _ = raw^  # hashed through its address
        text += "shard " + index.stems[k] + _BS_SEAL_WORD + shard_hash.hexdigest() + "\n"
    var out_bytes = List[UInt8]()
    for b in text.as_bytes():  # driver-loop: over the index's bytes (a short text file)
        out_bytes.append(b)
    var failure = ByteCheckpointWriteFailure()
    byte_file_write(path + "/index.txt", Int(out_bytes.unsafe_ptr()), len(out_bytes), failure, 438)
    _ = out_bytes^  # written through its address
    _ = hex^
    _ = status^
    return shards


def _hex_value(b: UInt8) -> Int:
    return Int(b) - 48 if b <= 57 else Int(b) - 87


def batch_source_saved[IS_DEVICE: Bool](src: BatchSource) -> Tuple[Int, Int]:
    """The position a checkpoint records after a fit: the CONSUMED one (module note THE POSITION). The sabotage
    arms hand back the position one batch later instead (the read-ahead counted as trained), on one side each."""
    comptime if (BATCH_SOURCE_SABOTAGE_READ_AHEAD and IS_DEVICE) or (
            BATCH_SOURCE_SABOTAGE_READ_AHEAD_HOST and not IS_DEVICE):
        var next = src.pending()
        var ahead = src.next_position(next[0], next[1])  # SABOTAGE: past the batch that was never trained
        return ahead
    else:
        return (src.epoch, src.consumed)


def batch_source_shape(src: BatchSource, field: Int, rows: Int, length: Int) raises -> ShapeN:
    """The batch array shape of `field` for `rows` rows of padded length `length`."""
    if field == BS_FIELD_STEPS:
        return ShapeN.of([rows, length, src.width])
    if field == BS_FIELD_LENGTHS:
        return ShapeN.of([rows, 1])
    if field == BS_FIELD_MASK:
        return ShapeN.of([rows, length])
    return ShapeN.of([rows, src.twidth])


def batch_source_upload[E: Exec](mut ex: E, src: BatchSource, field: Int, dst: FP) raises -> ShapeN:
    """Upload the read-ahead batch's `field` into executor buffer `dst` (sized for the longest batch) and return
    its shape. The device stages the host words at once (sequence/exec_device.mojo upload), so the next read may
    overwrite the host buffers as soon as this returns."""
    var shape = batch_source_shape(src, field, src.held_rows, src.held_len)
    var address = Int(src.h_tgt.unsafe_ptr())
    if field == BS_FIELD_STEPS:
        address = Int(src.h_steps.unsafe_ptr())
    elif field == BS_FIELD_LENGTHS:
        address = Int(src.h_lens.unsafe_ptr())
    elif field == BS_FIELD_MASK:
        address = Int(src.h_mask.unsafe_ptr())
    ex.upload(dst, FP(unsafe_from_address=address), shape.count())
    return shape


def batch_source_upload_ids[E: Exec](mut ex: E, src: BatchSource, dst: FP) raises -> Int:
    """Upload the read-ahead batch's record ids (one float32 word a row, exact: records < 2^24) into executor
    buffer `dst` and return the word count (lane stream-fits-2: the streamed recurrent fits gather each row's
    sample weights and initial states from the per-record arrays by these ids)."""
    ex.upload(dst, FP(unsafe_from_address=Int(src.h_ids.unsafe_ptr())), src.held_rows)
    return src.held_rows


def batch_source_capacity(src: BatchSource, field: Int) -> Int:
    """Executor words a field's batch buffer needs: the longest batch's."""
    var rows = min(src.spec.batch, src.n)
    if field == BS_FIELD_STEPS:
        return max(1, rows * src.max_len * src.width)
    if field == BS_FIELD_LENGTHS:
        return max(1, rows)
    if field == BS_FIELD_MASK:
        return max(1, rows * src.max_len)
    return max(1, rows * src.twidth)


# ---------------------------------------------------------------- the streamed fits (lane stream-fits, 2026-11-25)
# `Sequential.fit(source=)` (autograd/model.mojo, the streamed instance of the fit loop) and the recurrent estimators'
# `fit(source=)` / `partial_fit(source=)` (sequence/recurrent.mojo rnn_fit_stream) read this source as
# Program.fit(source=) does, with three differences the fixed descriptions of those models ask for:
#   - every batch is padded to the model's sequence length (`read(..., pad)`; `holds` compares the pad too, so a
#     handle shared by models of other lengths rereads), so the description is parsed once;
#   - the door keeps the opened source on the handle's owner and hands the training image its ADDRESS
#     (`batch_source_fit_words`: the address and max_steps; `batch_source_fit_held` on the run side);
#   - the class targets of a classification loss are admitted once an OPEN (`batch_source_check_classes`, cached on
#     the source: `class_top`, `class_counts`), not once a call.
# THE KEPT SOURCE ACROSS IMAGES (lane w3i11-source-keep, 2026-11-26; was "WHY THE OPENED SOURCE IS NOT KEPT",
# lane fable-finalize). The door (bindings/sequential_execution_pack.mojo, bindings/xseq_neural_native_door.mojo)
# and the training loop (the provider image behind `xseq_neural_run_call` / the model file dispatch) are different
# binding images. Until now each fit call reopened the source in the training image (index, offset tables: O(
# records), and for a classifier one scan of the targets, PER call), because a kept source is a struct built in one
# image and grown, replanned and freed in another (`plan` and `read` reallocate its Lists) and that was not
# established. It is now: checks/cross_image_heap (cih_image.mojo built twice as two shared libraries, cih_driver
# .mojo moving a holder with this struct's member kinds between them) printed CROSS_IMAGE_HEAP PASS under the address
# sanitizer for two separately built images in both orders (w3-integrate-11 on cpc2, f95ae7205c; evidence /root/cih).
# So each door image keeps its own `BatchSourceOwner` type on the handle (providers/python/batch_source_pyapi_door
# .mojo BS_DOOR_*: a downcast works only in the image that registered the type), opens the source there once, and
# hands the training image the source's address as an integer word, never a Python object; the training image
# moves it in place (`seek` to a resume position, `read`, `plan`) and never opens or closes it. The door holds the
# owner object across the call. A position written from outside a fit (load_state_dict, Session.load_training, a
# reopen) still drops the owner, and an owner that does not stand at the handle's position (a fit that failed half
# way) is rebuilt once. The per-call reopen is gone (batch_source_fit_spec and the path bytes the doors passed).
# The position a fit leaves is written twice: the CONSUMED position back to the handle, and the position the
# training state saves (`batch_source_fit_saved`, the same words unless a sabotage arm moves them) with the source's
# binding words (`ProgramTrainingSource`) into the model's state, so a fresh process resumes on the same next batch.

# The recurrent estimators' streamed fit (sequence/recurrent.mojo rnn_fit_stream; lane stream-fits-2), here so the
# door (bindings/xseq_neural_native_door.mojo), the run entry (sequence/ops_impl.mojo) and the loop read one set:
#: the streamed form's flags word: class_weight='balanced', counted from the source's targets in the run image's one
#: admission read of them (batch_source_class_counts)
comptime RNN_STREAM_BALANCED = 1
#: the words a streamed fit's validation curve carries after its passes' losses and its two result words: the
#: monitor a partial_fit(source=) hands the next call (in and out): the best validation loss, the stall count, the
#: best pass and the passes completed before (float32 words, exact: the loss is a float32 word, the counts are below
#: 2^24). All 0: no pass monitored yet.
comptime RNN_STREAM_MONITOR_WORDS = 4
#: the int64 words a streamed recurrent fit writes for its caller: the consumed (epoch, batch) and the steps it ran
#: (fewer than asked when early stopping ended it)
comptime RNN_STREAM_POSITION_WORDS = 3


struct ProgramTrainingSource(Copyable, Movable):
    """The batch source part of a training checkpoint (present False: none): the position, the data fingerprint,
    the plan settings and the ordered input and target fields. (Moved here from autograd/program_training_checkpoint
    .mojo by lane stream-fits, so the Sequential and recurrent-estimator states bind a position with the same words
    and the same one comparison, `program_training_source_refuse`, without importing the Program checkpoint.)"""

    var present: Bool
    var epoch: Int
    var consumed: Int
    var fingerprint: UInt64
    var seed: UInt64
    var batch: Int
    var bucket: Int
    var shuffle: Bool
    var inputs: List[Int]
    var target: Int

    def __init__(out self):
        self.inputs = List[Int]()
        self.target = 0
        self.present = False
        self.epoch = 0
        self.consumed = 0
        self.fingerprint = 0
        self.seed = 0
        self.batch = 0
        self.bucket = 0
        self.shuffle = False


def _field_names(codes: List[Int]) -> String:
    var out = String("(")
    for k in range(len(codes)):  # small-loop(codes: a source's input fields)
        if k > 0:
            out += ", "
        out += batch_source_field_name(codes[k])
    return out + ")"


def _same_fields(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(codes: a source's input fields)
        if a[k] != b[k]:
            return False
    return True


def program_training_source_refuse(
    expect: ProgramTrainingSource, saved: ProgramTrainingSource, who: String,
) raises:
    """Refuse, by name, a batch source (`expect`: the handle's words) that is not the one a checkpoint or a saved
    position (`saved`) was taken with: other data, another plan, or another field mapping (autograd/program_training_
    checkpoint.mojo THE SOURCE BINDING). The one comparison of every resume door."""
    if expect.fingerprint != saved.fingerprint:
        raise Error("ValueError: " + who + ": the source's shards are not the data the checkpoint was saved with "
                    + "(their content digests or record lengths differ); resume on the shards that were trained")
    if (expect.seed != saved.seed or expect.batch != saved.batch or expect.bucket != saved.bucket
            or expect.shuffle != saved.shuffle):
        raise Error("ValueError: " + who + ": the source is not the one the checkpoint was saved with (another "
                    + "seed, batch_size, bucket_batches or shuffle), so its batches would differ")
    if not _same_fields(expect.inputs, saved.inputs):
        raise Error("ValueError: " + who + ": the source's inputs " + _field_names(expect.inputs)
                    + " are not the fields the checkpoint was trained on " + _field_names(saved.inputs))
    if expect.target != saved.target:
        var mine = batch_source_field_name(expect.target) if expect.target != 0 else String("none")
        var theirs = batch_source_field_name(saved.target) if saved.target != 0 else String("none")
        raise Error("ValueError: " + who + ": the source's target (" + mine + ") is not the checkpoint's ("
                    + theirs + ")")


def batch_source_part_of(spec: BatchSourceSpec) -> ProgramTrainingSource:
    """The words a resume binds, from a handle's spec: position, data fingerprint, plan settings and fields."""
    var out = ProgramTrainingSource()
    out.present = True
    out.epoch = spec.epoch
    out.consumed = spec.consumed
    out.fingerprint = spec.fingerprint
    out.seed = spec.seed
    out.batch = spec.batch
    out.bucket = spec.bucket
    out.shuffle = spec.shuffle
    out.inputs = spec.inputs.copy()
    out.target = spec.target
    return out^


#: the int64 words of a source part in a model's training state (Sequential FIT_STATE, the estimators'
#: `_stream_state_`): present, epoch, consumed, fingerprint (2 x 32 bits), seed (2 x 32 bits), batch, bucket,
#: shuffle, target, the input field codes packed 4 bits each (at most 8 fields) and their count
comptime SOURCE_PART_WORDS = 13
comptime _SOURCE_PART_MAX_FIELDS = 8


def source_part_store(part: ProgramTrainingSource, dst: Pointer[Int64, MutUntrackedOrigin]):
    """Write `part` as SOURCE_PART_WORDS int64 words at dst (all 0 when not present)."""
    for k in range(SOURCE_PART_WORDS):  # small-loop(13: the part's words)
        dst[unsafe_offset=k] = Int64(0)
    if not part.present:
        return
    var packed = 0
    var n = min(len(part.inputs), _SOURCE_PART_MAX_FIELDS)
    for k in range(n):  # small-loop(at most 8 input fields)
        packed = packed | ((part.inputs[k] & 15) << (4 * k))
    dst[unsafe_offset=0] = Int64(1)
    dst[unsafe_offset=1] = Int64(part.epoch)
    dst[unsafe_offset=2] = Int64(part.consumed)
    dst[unsafe_offset=3] = Int64(Int(part.fingerprint & UInt64(0xFFFFFFFF)))
    dst[unsafe_offset=4] = Int64(Int(part.fingerprint >> 32))
    dst[unsafe_offset=5] = Int64(Int(part.seed & UInt64(0xFFFFFFFF)))
    dst[unsafe_offset=6] = Int64(Int(part.seed >> 32))
    dst[unsafe_offset=7] = Int64(part.batch)
    dst[unsafe_offset=8] = Int64(part.bucket)
    dst[unsafe_offset=9] = Int64(1) if part.shuffle else Int64(0)
    dst[unsafe_offset=10] = Int64(part.target)
    dst[unsafe_offset=11] = Int64(packed)
    dst[unsafe_offset=12] = Int64(n)


def source_part_load(src: Pointer[Int64, MutUntrackedOrigin]) raises -> ProgramTrainingSource:
    """The part `source_part_store` wrote (present False when its first word is 0)."""
    var out = ProgramTrainingSource()
    if src[unsafe_offset=0] == Int64(0):
        return out^
    var n = Int(src[unsafe_offset=12])
    if src[unsafe_offset=0] != Int64(1) or n < 1 or n > _SOURCE_PART_MAX_FIELDS or src[unsafe_offset=1] < 0 or src[unsafe_offset=2] < 0 or src[unsafe_offset=7] < 1:
        raise Error("ValueError: the training state's batch source words are damaged")
    out.present = True
    out.epoch = Int(src[unsafe_offset=1])
    out.consumed = Int(src[unsafe_offset=2])
    out.fingerprint = (UInt64(Int(src[unsafe_offset=4])) << 32) | UInt64(Int(src[unsafe_offset=3]))
    out.seed = (UInt64(Int(src[unsafe_offset=6])) << 32) | UInt64(Int(src[unsafe_offset=5]))
    out.batch = Int(src[unsafe_offset=7])
    out.bucket = Int(src[unsafe_offset=8])
    out.shuffle = src[unsafe_offset=9] != Int64(0)
    out.target = Int(src[unsafe_offset=10])
    var packed = Int(src[unsafe_offset=11])
    for k in range(n):  # small-loop(at most 8 input fields)
        out.inputs.append((packed >> (4 * k)) & 15)
    return out^


#: a kept opened source, by address (the handle's owner holds it; bindings/batch_source_pyapi_door.mojo)
comptime BatchSourcePtr = Pointer[BatchSource, MutUntrackedOrigin]

#: the words a streamed fit's door hands the training image: the kept source's address and max_steps
comptime BATCH_SOURCE_FIT_WORDS = 2


def batch_source_fit_words(src: BatchSourcePtr, max_steps: Int) -> List[Int]:
    """The words a streamed fit's door hands the training image (the note "the streamed fits"): the address of the
    source the handle's owner keeps, and max_steps (0: no cap)."""
    var w: List[Int] = [Int(src), max_steps]
    return w^


def batch_source_fit_held(words: List[Int]) raises -> Tuple[BatchSourcePtr, Int]:
    """(the kept source, max_steps) of `batch_source_fit_words`' words; refuses damaged words. The door keeps the
    owner alive across the call; the training image uses the source in place and never closes it."""
    if len(words) != BATCH_SOURCE_FIT_WORDS or words[0] == 0 or words[1] < 0:
        raise Error("ValueError: a streamed fit's source words are damaged")
    return (BatchSourcePtr(unsafe_from_address=words[0]), words[1])


def batch_source_fit_saved[IS_DEVICE: Bool](src: BatchSource) -> ProgramTrainingSource:
    """The source part a streamed Sequential or recurrent-estimator fit saves in its training state: the CONSUMED
    position (module note THE POSITION) with the source's binding words. The sabotage arms hand back the position
    one batch later instead (the read-ahead counted as trained), on one side each."""
    var out = batch_source_part_of(src.spec)
    var at = src.pending()
    comptime if (BATCH_SOURCE_SABOTAGE_FIT_READ_AHEAD and IS_DEVICE) or (
            BATCH_SOURCE_SABOTAGE_FIT_READ_AHEAD_HOST and not IS_DEVICE):
        at = src.next_position(at[0], at[1])  # SABOTAGE: past the batch that was never trained
    out.epoch = at[0]
    out.consumed = at[1]
    out.fingerprint = src.fingerprint
    return out^


def batch_source_class_scan(mut src: BatchSource, classes: Int, who: String) raises -> Int:
    """Admit the class targets of a streamed classification fit, once an open of the source, and return the class
    count they imply (1 + the largest): every target word of every record must be a whole number >= 0, and below
    `classes` when `classes` > 0. One host task a shard (one pread of its targets file); the targets are a few words
    a record, small beside the steps. Refuses a source without targets. A source kept across fit calls answers
    from its first pass (`class_top`); only a refusal reads again, for the refusal's own text."""
    if src.class_top >= 0 and (classes <= 0 or src.class_top <= classes):
        return src.class_top
    var found = _class_pass(src, classes, False, False, who)[0]
    src.class_top = found
    return found


def batch_source_class_counts(mut src: BatchSource, classes: Int, valid_steps: Bool, who: String) raises -> List[
        Int]:
    """`batch_source_class_scan` with the class count fixed (`classes` > 0), returning how many targets of each
    class the source holds, in the SAME one read of the targets (lane stream-fits-2: class_weight='balanced' of a
    streamed fit, counted where the targets are admitted, never in a second read). `valid_steps` (output=
    "sequence": a record's target row holds one class a step, padded to the longest record) counts the first
    `length` words of each record only, as the array fit counts the valid steps. Kept across fit calls with the
    source (`class_counts`, keyed by `classes` and `valid_steps`)."""
    var key = classes * 2 + (1 if valid_steps else 0)
    if src.class_key == key and classes > 0:
        return src.class_counts.copy()
    var passed = _class_pass(src, classes, True, valid_steps, who)
    src.class_top = passed[0]
    src.class_counts = passed[1].copy()
    src.class_key = key
    return passed[1].copy()


def _class_pass(src: BatchSource, classes: Int, count: Bool, valid_steps: Bool, who: String) raises -> Tuple[
        Int, List[Int]]:
    """The one pass over a source's targets: admission (every word a class index, below `classes` when > 0), the
    implied class count, and with `count` the per-class counts (of each record's first `length` words with
    `valid_steps`). Parallel plan: one host task a shard, each with its own count row (shards x classes words);
    the rows are added on the host in shard order."""
    if src.twidth < 1:
        raise Error("ValueError: " + who + ": a classification fit reads class indices from the source's targets; "
                    + "it has none")
    if count and classes < 1:
        raise Error("ValueError: " + who + ": counting classes needs the class count")
    var shards = len(src.tgt_fd)
    var counts = List[Int](length=shards, fill=0)
    for i in range(src.n):  # driver-loop: over records (their shard, once a fit)
        counts[src.rec_shard[i]] += 1
    # each shard's first record id (records are numbered over the shards in index order)
    var firsts = List[Int](length=shards, fill=0)
    for k in range(1, shards):  # driver-loop: over shards (their first record)
        firsts[k] = firsts[k - 1] + counts[k - 1]
    var K = classes if count else 1
    var hist = List[Int](length=shards * K, fill=0)
    var bad = List[Int](length=shards, fill=0)
    var top = List[Int](length=shards, fill=0)
    var bp = _ip(Int(bad.unsafe_ptr()))
    var mp = _ip(Int(top.unsafe_ptr()))
    var cp = _ip(Int(counts.unsafe_ptr()))
    var fp = _ip(Int(firsts.unsafe_ptr()))
    var hp = _ip(Int(hist.unsafe_ptr()))
    var lp = _ip(Int(src.rec_len.unsafe_ptr()))
    var tfd = _ip(Int(src.tgt_fd.unsafe_ptr()))
    var toff = _ip(Int(src.tgt_off.unsafe_ptr()))
    var W = src.twidth
    var limit = Float32(classes) if classes > 0 else Float32(16777216)
    def scan_shard(k: Int) {imm bp, imm mp, imm cp, imm fp, imm hp, imm lp, imm tfd, imm toff, imm W, imm limit,
                            imm K, imm count, imm valid_steps}:
        var n = cp[unsafe_offset=k] * W
        var words = List[Float32](length=max(1, n), fill=Float32(0))
        var got = _pread(tfd[unsafe_offset=k], Int(words.unsafe_ptr()), n * 4, toff[unsafe_offset=k])
        if got != n * 4:
            bp[unsafe_offset=k] = 2
            return
        var most = 0
        for i in range(n):  # driver-loop: over one shard's class targets (admission)
            var v = words[i]
            if not (v >= Float32(0) and v < limit) or Float32(Int(v)) != v:
                bp[unsafe_offset=k] = 1
                return
            most = max(most, Int(v))
            if count:
                var r = i // W
                if not valid_steps or i - r * W < lp[unsafe_offset=fp[unsafe_offset=k] + r]:
                    hp[unsafe_offset=k * K + Int(v)] += 1
        mp[unsafe_offset=k] = most + 1
        _ = words^  # read through its address above
    host_parallelize(scan_shard, shards, 8192 * shards + 16 * src.n * W)  # a shard: its read; a target: its tests
    var found = 0
    for k in range(shards):  # driver-loop: over shards (their verdicts)
        if bad[k] == 2:
            raise Error("OSError: " + who + ": reading the targets of shard " + String(k) + " failed")
        if bad[k] == 1:
            if classes > 0:
                raise Error("ValueError: " + who + ": a target of shard " + String(k) + " is not a class index in "
                            + "[0, " + String(classes) + ")")
            raise Error("ValueError: " + who + ": a target of shard " + String(k) + " is not a class index (a "
                        + "whole number >= 0)")
        found = max(found, top[k])
    var total = List[Int](length=K if count else 0, fill=0)
    if count:
        for k in range(shards):  # driver-loop: over shards (their count rows, in order)
            for c in range(K):  # driver-loop: over classes
                total[c] += hist[k * K + c]
    _ = counts^
    _ = firsts^
    _ = hist^
    _ = bad^
    _ = top^
    return (found, total^)


def batch_source_check_classes(mut src: BatchSource, classes: Int, who: String) raises:
    """`batch_source_class_scan` with the class count fixed: every target word a class index in [0, classes)."""
    _ = batch_source_class_scan(src, classes, who)
