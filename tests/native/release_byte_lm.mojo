# SPDX-License-Identifier: Apache-2.0
"""THE 128-STEP BYTE LANGUAGE MODEL RUN THROUGH THE C FUNCTIONS (2026-12-15; suite module, no `main`: the release check
tests/native/release_byte_lm_check.mojo runs it). It replaces the byte-LM evidence tool (tools/ops/byte_lm_evidence.py
`run` and `compare`, deleted with this change) and asserts what it asserted, on the linked column's library, through
SmallByteLanguageModelTrainer made by name (mojo_api):

  INPUTS (the old tool's `inputs`): the pinned corpus src/training/corpus/tinyshakespeare/input.txt, its SHA-256 the
    manifest's and the manifest's planned_steps 128; step s (zero-based) trains on rows b = 0, 1 reading 33 bytes at
    ((2 s + b) x 32) mod (train_range end - 32); the held-acc logits read the 2 x 32 bytes at the first
    validation_batch_starts; the 34,944 initial parameters are ((i x 73 + 19) mod 257 - 128) / 2048, exact dyadic
    values; data_schedule is {"corpus": <sha256>, "n_vocab": 256, "steps": 128}; step_result 'full'
  THE TRAJECTORY: 128 train_steps; after each, completed_steps is the step, and the SHA-256 of the float32 parameters,
    AdamW's m and v, the exported pre-update gradient, the float64 loss and the held-acc logits (2 x 32 x 256), each of
    its size and finite; the binary checkpoint written after steps 64 and 128 (its file's SHA-256)
  THE CONTINUATION: a trainer restored from the step-64 binary checkpoint trains steps 65 .. 128 to the same digests, row
    for row, as the uninterrupted run (the old tool restored ANOTHER GPU vendor's step-64 file: every column's step-64
    file is the reference's byte for byte, checked below, so the continuation from any column's file is this one)
  THE COMPARATOR CONTROL: the row compare finds a deliberately altered gradient digest of step 1 (and nothing else)
  THE SAME BITS ON EVERY COLUMN: every digest equals the CPU column's recorded reference
    (tests/native/fixtures/release_references/byte_lm.tsv; tests/native/release_common.mojo THE RECORDED REFERENCE),
    which is the old compare's rule: every column's two trajectories equal the CPU column's

Serial by nature: a trajectory is a chain (each step consumes the AdamW state of the one before), and the continuation
needs the step-64 file. Light: a 34,944-parameter model, batch 2 x 32, 192 steps; a few MB of memory.
"""
from std.math import isfinite
from std.memory import bitcast
from checks.native_tests.testsuite_base import require
from native.parity_a_public import made, one_key, one_value
from native.parity_a_files import scratch_dir, drop_dir, read_bytes
from native.release_common import read_text, require_file, digest_bytes, Digests, compare_with_reference
from mojo_api.member import Member, NamedOutputs, named_text, named_array
from mojo_api.estimators_generated import SmallByteLanguageModelTrainer
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_I32, MEMBER_OP_TRANSFORM

comptime LM_CORPUS = "src/training/corpus/tinyshakespeare/input.txt"
comptime LM_MANIFEST = "src/training/corpus/tinyshakespeare/manifest.json"
comptime LM_STEPS = 128
comptime LM_HANDOFF = 64
comptime LM_SIZE = 34944
comptime LM_BATCH = 2
comptime LM_CONTEXT = 32
comptime LM_VOCAB = 256
#: the trainer's queries (core/schema/lm_byte.json SmallByteLanguageModelTrainer): train_step, logits
comptime LM_Q_TRAIN_STEP = 1
comptime LM_Q_LOGITS = 4
comptime LM_FIELDS = 6


def _json_after(text: String, key: String) raises -> String:
    """The text after `"key": ` in the manifest (its value, up to the end of the line)."""
    var at = text.find("\"" + key + "\":")
    require(at >= 0, String(LM_MANIFEST) + " has no " + key)
    var start = at + key.byte_length() + 3
    var end = text.find("\n", start)
    if end < 0:
        end = text.byte_length()
    return String(String(text[byte=start:end]).strip())


def _json_first_ints(text: String, key: String, count: Int) raises -> List[Int]:
    """The first `count` integers of the manifest's array `key`."""
    var at = text.find("\"" + key + "\": [")
    require(at >= 0, String(LM_MANIFEST) + " has no array " + key)
    var start = text.find("[", at) + 1
    var end = text.find("]", start)
    var body = String(text[byte=start:end])
    var parts = body.split(",")
    var acc = List[Int]()
    for i in range(len(parts)):  # small-loop(a manifest array: a few integers)
        var word = String(String(parts[i]).strip())
        if word.byte_length() > 0 and len(acc) < count:
            acc.append(Int(atol(word)))
    require(len(acc) == count, String(LM_MANIFEST) + ": " + key + " holds fewer than " + String(count) + " integers")
    return acc^


struct LmInputs(Movable):
    """The trajectory's inputs (module note INPUTS)."""
    var corpus: List[UInt8]
    var sha256: String
    var train_end: Int
    var held_start: Int

    def __init__(out self) raises:
        var manifest = read_text(String(LM_MANIFEST))
        require_file(String(LM_CORPUS))  # absent: refused in words (red, never skipped)
        var corpus = read_bytes(String(LM_CORPUS))
        var sha256 = digest_bytes(corpus)
        var pinned = _json_after(manifest, String("sha256")).replace("\"", "").replace(",", "")
        require(sha256 == pinned, String(LM_CORPUS) + " is not the pinned corpus: SHA-256 " + sha256
                + ", the manifest " + pinned)
        var steps = Int(atol(_json_after(manifest, String("planned_steps")).replace(",", "")))
        require(steps == LM_STEPS, String(LM_MANIFEST) + ": planned_steps is " + String(steps) + ", not "
                + String(LM_STEPS))
        var train_end = _json_first_ints(manifest, String("train_range"), 2)[1]
        var held_start = _json_first_ints(manifest, String("validation_batch_starts"), 1)[0]
        require(train_end > LM_CONTEXT + 1 and train_end <= len(corpus), "the manifest's train_range end is "
                + String(train_end))
        require(held_start + LM_BATCH * LM_CONTEXT <= len(corpus), "the held-acc rows pass the corpus' end")
        self.corpus = corpus^
        self.sha256 = sha256^
        self.train_end = train_end
        self.held_start = held_start

    def batch(self, step: Int) -> List[Int32]:
        """Step `step`'s ids, 2 x 33 (row b reads 33 bytes at ((2 step + b) x 32) mod (train_end - 32))."""
        var ids = List[Int32](capacity=LM_BATCH * (LM_CONTEXT + 1))
        for b in range(LM_BATCH):  # small-loop(two rows)
            var start = ((step * LM_BATCH + b) * LM_CONTEXT) % (self.train_end - LM_CONTEXT)
            for j in range(LM_CONTEXT + 1):  # small-loop(33 bytes)
                ids.append(Int32(self.corpus[start + j]))
        return ids^

    def held(self) -> List[Int32]:
        """The held-acc ids, 2 x 32."""
        var ids = List[Int32](capacity=LM_BATCH * LM_CONTEXT)
        for i in range(LM_BATCH * LM_CONTEXT):  # small-loop(64 bytes)
            ids.append(Int32(self.corpus[self.held_start + i]))
        return ids^

    def schedule(self) -> String:
        """The old tool's json.dumps({"corpus": sha, "n_vocab": 256, "steps": 128}), byte for byte."""
        return ("{\"corpus\": \"" + self.sha256 + "\", \"n_vocab\": " + String(LM_VOCAB) + ", \"steps\": "
                + String(LM_STEPS) + "}")


def _initial_parameters() -> List[Float64]:
    """((i x 73 + 19) mod 257 - 128) / 2048 for i < 34,944: exact in float32, independent of any random library."""
    var acc = List[Float64](capacity=LM_SIZE)
    for i in range(LM_SIZE):  # small-loop(the initial parameters, once)
        acc.append(Float64(Float32((i * 73 + 19) % 257 - 128) / Float32(2048.0)))
    return acc^


def _query(mut m: Member, query: Int, ids: List[Int32], rows: Int, cols: Int) raises -> NamedOutputs:
    var r = m.call_named(MEMBER_OP_TRANSFORM, query, MemberMatrix(Int(ids.unsafe_ptr()), rows, cols, MEMBER_I32),
                         MemberMatrix(), MemberMatrix(), List[String](), List[SchemaValue](), MemberMatrix(),
                         MemberMatrix())
    _ = len(ids)  # read through its address by the call
    return r^


def _f32_tensor(data: List[UInt8], words: Int, what: String) raises -> String:
    """SHA-256 of a float32 tensor's bytes, after its size and finiteness (the old tool's `tensor`)."""
    require(len(data) == 4 * words, what + " holds " + String(len(data) // 4) + " float32 values, not " + String(words))
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(words):  # small-loop(one tensor's values, once per step)
        require(isfinite(p[i]), what + " value " + String(i) + " is not finite")
    _ = len(data)
    return digest_bytes(data)


def _f64_digest(value: Float64, what: String) raises -> String:
    """SHA-256 of one float64's eight little-endian bytes (the old tool's tensor(loss, 1, "float64"))."""
    require(isfinite(value), what + " is not finite")
    var bits = bitcast[DType.uint64](value)
    var b = List[UInt8](capacity=8)
    for k in range(8):  # small-loop(eight bytes)
        b.append(((bits >> UInt64(8 * k)) & UInt64(0xFF)).cast[DType.uint8]())
    return digest_bytes(b)


def _trainer(inputs: LmInputs) raises -> SmallByteLanguageModelTrainer:
    var k: List[String] = ["parameters", "data_schedule", "step_result"]
    var v = List[SchemaValue]()
    v.append(named_array(_initial_parameters(), 0))
    v.append(named_text(inputs.schedule()))
    v.append(named_text("full"))
    return SmallByteLanguageModelTrainer(wrapped=made(String("SmallByteLanguageModelTrainer"), k, v))


def _trajectory(mut t: SmallByteLanguageModelTrainer, inputs: LmInputs, first: Int, file_prefix: String,
                mut rows: Digests) raises:
    """Steps first + 1 .. 128 (module note THE TRAJECTORY), each step's six digests into `rows` named
    `step<N>.<field>`, the checkpoint digests `step64.checkpoint` / `step128.checkpoint` (the files written at
    `<file_prefix>step<N>.bin`)."""
    var held = inputs.held()
    for i in range(first, LM_STEPS):  # small-loop(the trajectory: a chain, serial by nature)
        var step = i + 1
        var tag = String("step") + String(step)
        var ids = inputs.batch(i)
        var result = _query(t.member, LM_Q_TRAIN_STEP, ids, LM_BATCH, LM_CONTEXT + 1)
        require(t.step_() == step, "after batch " + String(i) + " completed_steps is " + String(t.step_()))
        var state = t.export_state()
        var gradient = t.export_gradients(named=Optional[Bool](False))
        var logits = _query(t.member, LM_Q_LOGITS, held, LM_BATCH, LM_CONTEXT)
        rows.put(tag + ".parameters", _f32_tensor(state.bytes_of(String("parameters")), LM_SIZE, tag + " parameters"))
        rows.put(tag + ".m", _f32_tensor(state.bytes_of(String("m")), LM_SIZE, tag + " m"))
        rows.put(tag + ".v", _f32_tensor(state.bytes_of(String("v")), LM_SIZE, tag + " v"))
        rows.put(tag + ".gradient", _f32_tensor(gradient.bytes_of(String("flat_gradients")), LM_SIZE,
                                                tag + " gradient"))
        var loss = result.f64(String("loss"))
        require(len(loss) == 1, tag + ": train_step answered " + String(len(loss)) + " losses")
        rows.put(tag + ".loss", _f64_digest(loss[0], tag + " loss"))
        rows.put(tag + ".logits", _f32_tensor(logits.bytes_of(String("logits")), LM_BATCH * LM_CONTEXT * LM_VOCAB,
                                              tag + " held-acc logits"))
        if step == LM_HANDOFF or step == LM_STEPS:
            var path = file_prefix + tag + ".bin"
            _ = t.export_checkpoint_binary(path=Optional[String](path))
            rows.put(tag + ".checkpoint", digest_bytes(read_bytes(path)))


def _first_difference(a: Digests, b: Digests) -> String:
    """The first row where two trajectories differ ("" none; a different length is "length")."""
    if len(a.names) != len(b.names):
        return String("length")
    for i in range(len(a.names)):  # small-loop(a trajectory's rows)
        if a.names[i] != b.names[i] or a.values[i] != b.values[i]:
            return a.names[i].copy()
    return String("")


def _tail(rows: Digests, first_step: Int) raises -> Digests:
    """The rows of steps first_step + 1 .. 128."""
    var acc = Digests()
    for i in range(len(rows.names)):  # small-loop(a trajectory's rows)
        var name = rows.names[i].copy()
        var dot = name.find(".")
        var step = Int(atol(String(name[byte=4:dot]))) if dot > 4 else 0
        if step > first_step:
            acc.put(name, rows.values[i])
    return acc^


def check_byte_lm() raises:
    """The whole run (module note): the trajectory, the continuation, the comparator control, the reference."""
    var inputs = LmInputs()
    var directory = scratch_dir(String("release-byte-lm"))
    try:
        var rows = Digests()
        var t = _trainer(inputs)
        _trajectory(t, inputs, 0, directory + "/", rows)
        require(len(rows.names) == LM_STEPS * LM_FIELDS + 2, "the trajectory holds " + String(len(rows.names))
                + " digests, not " + String(LM_STEPS * LM_FIELDS + 2))
        # THE CONTINUATION: from the step-64 file, steps 65 .. 128 again (its files named resume-step<N>.bin)
        var back = SmallByteLanguageModelTrainer.from_checkpoint_binary(
            one_key(String("path")), one_value(named_text(directory + "/step" + String(LM_HANDOFF) + ".bin")))
        require(back.step_() == LM_HANDOFF, "the step-64 checkpoint restored at step " + String(back.step_()))
        var resumed = Digests()
        _trajectory(back, inputs, LM_HANDOFF, directory + "/resume-", resumed)
        var expected = _tail(rows, LM_HANDOFF)
        var diff = _first_difference(expected, resumed)
        require(diff.byte_length() == 0, "the continuation from the step-64 checkpoint differs at " + diff)
        # THE COMPARATOR CONTROL: one altered gradient digest of step 1 is found, and only it
        var altered = Digests()
        for i in range(len(rows.names)):  # small-loop(a trajectory's rows)
            var value = rows.values[i].copy()
            if rows.names[i] == "step1.gradient":
                value = digest_bytes(List[UInt8](length=1, fill=UInt8(0x5A)))
            altered.put(rows.names[i], value)
        require(_first_difference(rows, altered) == "step1.gradient", "the gradient control escaped detection")
        # THE SAME BITS ON EVERY COLUMN
        compare_with_reference(String("byte_lm"), rows,
                               String("the 128-step byte LM (tests/native/release_byte_lm.mojo): per step the SHA-256 of "
                                      + "parameters, m, v, gradient, loss and held-acc logits; the step-64 and step-128 "
                                      + "binary checkpoints"))
    finally:
        drop_dir(directory)


def run_checks() raises:
    check_byte_lm()
