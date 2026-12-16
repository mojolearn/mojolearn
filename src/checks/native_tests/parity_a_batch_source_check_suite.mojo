# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BatchSource's admission refusals and THE SEAL's index line (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_batch_source_check.mojo runs it). From the old test test_batch_source_boundary
(python_capi/tests/test_parity_batch_source.py, archive/python-tests-disaster-20261209) rows the parity audit marked
MISSING: `test_bad_format_words_are_refused`, `test_bad_shard_line_and_unknown_field_are_refused`,
`test_empty_record_is_refused`, `test_seal_records_the_content_digest_in_the_index`. The resume rows are
checks/native_tests/batch_source.mojo unit 1's (seal, replacement, other seed / fields / target).

The entry is the core's (autograd/batch_source.mojo `batch_source_open`, `batch_source_field`, `batch_source_seal`),
the body every language's BatchSource and Program.fit(source=) call. Fixture: the format of the batch-source check
(one shard `part0` of three records of lengths 1, 3, 2, F = 2), written as .npy files under a per-process directory.

    0  an index of another version ("mojolearn-batch-shards v0") is refused: "index.txt does not start with the
       format words 'mojolearn-batch-shards v1'"
    1  a line that is not `shard <stem>` is refused naming its line ("index.txt line 2 is not 'shard <stem>'"); an
       unknown field name is refused by name ("unknown field 'bogus' (fields: steps, lengths, mask, targets)")
    2  a record of length 0 (offsets 0, 1, 1, 3) is refused: "shard part0 record 1 has no step"
    3  seal: returns the shard count, rewrites index.txt with the line "shard part0 sha256:<64 lowercase hex>" after
       the format words; sealing again gives the same bytes (idempotent: the digest is the file's content's)
"""
from std.ffi import c_int, external_call
from checks.native_tests.testsuite_cases import check_cases, require
from autograd.batch_source import BS_FIELD_STEPS, BS_FIELD_LENGTHS, batch_source_open, batch_source_field, batch_source_seal
from core.batch_source_spec import BatchSourceSpec
from training.byte_checkpoint_native_run import byte_file_write, ByteCheckpointWriteFailure

comptime PARITY_BATCH_SOURCE_CASES = 4
comptime _F = 2


def expect_words(problem: String, word: String, what: String) raises:
    """(parity_a_public's, kept here: that module links the whole core through the Mojo API.)"""
    if problem.byte_length() == 0:
        raise Error(what + ": admitted, expected a refusal carrying \"" + word + "\"")
    if problem.find(word) < 0:
        raise Error(what + ": refused in other words: \"" + problem + "\" (expected \"" + word + "\")")


def _dir(unit: Int) raises -> String:
    var pid = Int(external_call["getpid", c_int]())
    var path = String("/tmp/mojolearn-parity-a-bs-") + String(pid) + "-" + String(unit)
    _ = external_call["mkdir", c_int](path.as_c_string_slice().unsafe_ptr(), Int(448))
    return path


def _put(path: String, bytes: List[UInt8]) raises:
    var failure = ByteCheckpointWriteFailure()
    byte_file_write(path, Int(bytes.unsafe_ptr()), len(bytes), failure)
    _ = len(bytes)  # read through its address above (AGENTS.md part 6)


def _text_bytes(text: String) -> List[UInt8]:
    var bytes = List[UInt8]()
    for b in text.as_bytes():  # small-loop(a short text)
        bytes.append(b)
    return bytes^


def _npy(descr: String, shape: String, payload_address: Int, payload_bytes: Int) -> List[UInt8]:
    """A version 1.0 .npy file as numpy.save writes it (header padded to 64 bytes, ending in a newline)."""
    var text = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }"
    var length = text.byte_length() + 1
    while (10 + length) % 64 != 0:  # small-loop(header padding bytes)
        length += 1
    var bytes: List[UInt8] = [0x93, 78, 85, 77, 80, 89, 1, 0]
    bytes.append(UInt8(length & 255))
    bytes.append(UInt8(length >> 8))
    for b in text.as_bytes():  # small-loop(header bytes)
        bytes.append(b)
    while len(bytes) < 10 + length - 1:  # small-loop(header padding bytes)
        bytes.append(32)
    bytes.append(10)
    var src = UnsafePointer[UInt8, MutUntrackedOrigin](unsafe_from_address=payload_address)
    for k in range(payload_bytes):  # small-loop(a tiny payload)
        bytes.append(src[k])
    return bytes^


def _write_shard(root: String, offsets: List[Int], index: String) raises:
    """Shard part0 under `root` with the given offset table (steps words a fixed pattern), and index.txt."""
    var total = offsets[len(offsets) - 1]
    var steps = List[Float32]()
    for i in range(total * _F):  # small-loop(the shard's step words)
        steps.append(Float32((i * 37) % 17 - 8) / Float32(8))
    var stem = root + "/part0"
    _put(stem + ".steps.npy", _npy("<f4", "(" + String(total) + ", " + String(_F) + ")", Int(steps.unsafe_ptr()),
                                   total * _F * 4))
    _put(stem + ".offsets.npy", _npy("<i8", "(" + String(len(offsets)) + ",)", Int(offsets.unsafe_ptr()),
                                     len(offsets) * 8))
    _ = len(steps)  # read through their addresses above
    _ = len(offsets)
    _put(root + "/index.txt", _text_bytes(index))


def _spec(root: String) -> BatchSourceSpec:
    var spec = BatchSourceSpec()
    spec.path = root
    spec.batch = 1
    spec.inputs = [BS_FIELD_STEPS, BS_FIELD_LENGTHS]
    spec.seed = 5
    spec.bucket = 1
    return spec^


def _open_refusal(root: String) -> String:
    try:
        var src = batch_source_open(_spec(root))
        src.close()
    except problem:
        return String(problem)
    return String("")


def _read_text(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def _good_offsets() -> List[Int]:
    var offsets: List[Int] = [0, 1, 4, 6]
    return offsets^


def batch_source_case(unit: Int) raises:
    var root = _dir(unit)
    if unit == 0:
        _write_shard(root, _good_offsets(), String("mojolearn-batch-shards v0\nshard part0\n"))
        expect_words(_open_refusal(root), "index.txt does not start with the format words 'mojolearn-batch-shards v1'",
                     "an index of another version")
    elif unit == 1:
        _write_shard(root, _good_offsets(), String("mojolearn-batch-shards v1\nchunk part0\n"))
        expect_words(_open_refusal(root), "index.txt line 2 is not 'shard <stem>'", "a line that is not shard <stem>")
        var problem = String("")
        try:
            _ = batch_source_field(String("bogus"))
        except error:
            problem = String(error)
        expect_words(problem, "unknown field 'bogus' (fields: steps, lengths, mask, targets)", "field 'bogus'")
    elif unit == 2:
        var offsets: List[Int] = [0, 1, 1, 3]
        _write_shard(root, offsets, String("mojolearn-batch-shards v1\nshard part0\n"))
        expect_words(_open_refusal(root), "shard part0 record 1 has no step", "a record of length 0")
    else:
        _write_shard(root, _good_offsets(), String("mojolearn-batch-shards v1\nshard part0\n"))
        var shards = batch_source_seal(root)
        require(shards == 1, "seal returned " + String(shards) + " shards, not 1")
        var first = _read_text(root + "/index.txt")
        var prefix = String("mojolearn-batch-shards v1\nshard part0 sha256:")
        require(first.startswith(prefix), "the sealed index does not hold 'shard part0 sha256:' after the format words")
        var digest = String(first[byte=prefix.byte_length():])
        if digest.endswith("\n"):
            var trimmed = String(digest[byte=0:digest.byte_length() - 1])
            digest = trimmed^
        require(digest.byte_length() == 64, "the seal's digest is not 64 hex digits: '" + digest + "'")
        for b in digest.as_bytes():  # small-loop(64 digits)
            require((b >= 48 and b <= 57) or (b >= 97 and b <= 102), "the seal's digest is not lowercase hex")
        _ = batch_source_seal(root)
        require(_read_text(root + "/index.txt") == first, "sealing again changed index.txt")


def run_checks() raises:
    check_cases("parity_a batch_source", PARITY_BATCH_SOURCE_CASES, batch_source_case)
