# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native checkpoint and verification-sidecar writer. The complete save,
# including seeded inputs, model replay and consumed output digests, is one
# native operation. It uses the existing model-verification wire format.
# The Python door (program_save_pyapi.mojo) passes the names and the
# install's version and platform strings.
#
# lane custom-evidence (2026-12-07): the replay and the report are ONE body, `program_verify_report`, called by the
# save (the sidecar, seed 0, the seeded inputs) and by the verifier (core/model_verify_entry.mojo: a program file
# loaded into a session and run on the expected report's seed, or on the inputs of a file); the report text is
# core/model_verify_report.mojo `verify_report_text`, the one writer every sidecar uses.
from sequence.exec_trait import Exec
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED
from autograd.ops_api import OpsSession, ops_session
from autograd.program import PROGRAM_IN_IDS, same_shape, shape_text
from autograd.program_io import HostArray, ProgramInput
from autograd.program_entries import program_execute_prepare, program_execute_run
from autograd.model_checkpoint import ops_load_program, ops_save_program_sha256
from autograd.model_verify import verify_digest, verify_program_info, verify_fill
from core.model_verify_report import VerifyGiven, verify_report_text, verify_array_entry
from std.os import remove
from std.os.path import exists
from autograd.rankn import ShapeN
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_CPU
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL


def _shape_list(shape: ShapeN) -> List[Int]:
    var dims = List[Int]()
    for k in range(shape.ndim):  # small-loop(shape: tensor rank): result metadata
        dims.append(shape.d[k])
    return dims^


def _program_input(addr: Int, kind: Int, itemsize: Int, shape: List[Int], what: String) raises -> ProgramInput:
    """The program input of a host array of `shape` at `addr` (C order, `kind` / `itemsize` its element type: a
    seeded float32 or int32 array, or an array of a verify-model inputs file), described as the C-order array of its
    shape it stands for."""
    var nd = len(shape)
    if nd > 8:
        raise Error("ValueError: tensor rank must be at most 8")
    var count = 1
    for k in range(nd):  # small-loop(nd: input tensor rank): shape metadata, not array elements
        count *= shape[k]
    if count == 0:
        raise Error("ValueError: input must not be empty")
    var dims = List[Int]()
    if nd == 0:
        dims.append(1)
        dims.append(1)
    elif nd == 1:
        dims.append(shape[0])
        dims.append(1)
    else:
        for k in range(nd):  # small-loop(nd: input tensor rank): shape metadata, not array elements
            dims.append(shape[k])
    var sh = ShapeN.of(dims)
    var src = CastIn(addr, kind, itemsize, sh.rows(), sh.cols(), sh.cols() * itemsize, itemsize)
    src.check(what)
    return ProgramInput(src, sh, List[Float64](), List[Int64]())


def program_verify_report[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, file_name: String, kind: String, sha256: String, nbytes: Int, description_hash: String,
    input_names: List[String], output_names: List[String], version: String, platform: String,
    execution_device: String, seed: Int, given: VerifyGiven,
) raises -> String:
    """Run program `pid` of session `sid` once and return its verification report (the sidecar's text): on the
    seeded inputs of `seed` (`given` empty: input k is Philox stream k of `seed`, an id input int32 zeros, the valid
    id 0 of every table) or on `given`'s arrays, every input's and output's digest. `input_names` / `output_names`
    are used when there is one per input / output, else input<k> / output<k> (Python's `_names`)."""
    var s = ops_session[E, KIND](sid)
    var p = s[].program(pid)
    var seeded = given.count() == 0
    if not seeded:
        given.refuse_count(p.n_in)
    var arrays = List[HostArray]()
    var input_json = String("")
    var have_inputs = len(input_names) == p.n_in
    var have_outputs = len(output_names) == len(p.outs)
    for k in range(p.n_in):  # driver-loop: over verification input owners
        if k > 0:
            input_json += ","
        if seeded:
            var a = HostArray(p.in_shapes[k])
            if p.in_kinds[k] != 1:
                _ = verify_fill(Int(a.data.unsafe_ptr()), a.shape.count(), seed, k)
            # Zero initialization supplies the established valid id 0.
            var name = input_names[k].copy() if have_inputs else "input" + String(k)
            var digest = verify_digest(Int(a.data.unsafe_ptr()), a.shape.count() * 4)
            input_json += verify_array_entry(name, _shape_list(a.shape),
                                             "int32" if p.in_kinds[k] == 1 else "float32", 0, digest)
            arrays.append(a^)
        else:
            # a file's inputs keep the file's names (Python's `_load_inputs`: in the expected report's order when
            # the file holds the same names)
            input_json += verify_array_entry(given.names[k], given.shapes[k], given.dtypes[k], 0,
                                             verify_digest(given.addresses[k], given.nbytes[k]))
    var plan = program_execute_prepare[E, KIND](sid, pid, sid, False, False)
    var inputs = List[ProgramInput]()
    for k in range(plan.program.n_in):  # driver-loop: over verification input descriptors
        var ids = plan.program.in_kinds[k] == PROGRAM_IN_IDS
        var item: ProgramInput
        if seeded:
            item = _program_input(Int(arrays[k].data.unsafe_ptr()), CAST_KIND_SIGNED if ids else CAST_KIND_FLOAT, 4,
                                  _shape_list(arrays[k].shape), "numeric program input")
            # lane smoke-rest (smoke 17b5d89640: usermodel-bayes / usermodel-optimize / fn-seqmc-user, "input 0 must
            # keep its captured shape (2); got (2, 1)"): a seeded input IS made at its captured shape (above); the
            # array-input rule of `_program_input` (rank 1 read as one column) made a program captured over a rank-1
            # tensor refuse its own save. The descriptor's C-order bytes are the same; once per input per save
            item.shape = arrays[k].shape
        else:
            item = _program_input(given.addresses[k], given.kinds[k], given.itemsizes[k], given.shapes[k],
                                  "numeric program input")
        if not same_shape(item.shape, plan.program.in_shapes[k]):
            raise Error("ValueError: input " + String(k) + " must keep its captured shape "
                        + shape_text(plan.program.in_shapes[k]) + "; got " + shape_text(item.shape))
        inputs.append(item^)
    var r = program_execute_run[E, KIND](sid, plan, inputs^, False)
    _ = arrays^  # the seeded inputs are read by the uploads above
    var output_json = String("")
    for k in range(len(p.outs)):  # driver-loop: over verification output digests
        if k > 0:
            output_json += ","
        var name = output_names[k].copy() if have_outputs else "output" + String(k)
        output_json += verify_array_entry(name, _shape_list(r.outputs[k].shape), "", 0,
                                          verify_digest(Int(r.outputs[k].data.unsafe_ptr()),
                                                        r.outputs[k].shape.count() * 4))
    var vendor = String("cpu") if TARGET_COLUMN == COLUMN_CPU else String(COMPILED_VENDOR)
    var mode = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"
    return verify_report_text(version, mode, vendor, platform, execution_device, file_name, kind, sha256, nbytes,
                              description_hash, String("seeded") if seeded else String("file"), seed, String(""),
                              input_json, output_json)


def _report_copy_end[E: Exec & Movable & Deinitable](mut s: OpsSession[E], runs: Int, pid: Int, kept: Int):
    """The copy of the program that a save read back for its report (`runs`, when it is not `pid` itself), dropped: its
    parameters, the program, and the states its load made (those from `kept` on). Never raises: the file is written."""
    if runs == pid:
        return
    try:
        var copy = s.program(runs)
        s.program_free(runs)
        for k in range(len(copy.params)):  # driver-loop: over the copy's parameters
            s.free(copy.params[k])
    except:
        pass
    s.fnn.free_kept(kept)


def program_save_verified[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, file: String, input_names: List[String], output_names: List[String],
    version: String, platform: String, replay: Bool,
) raises:
    """Save program `pid` to `file` and write `file`.verify.json: seeded
    inputs, one replay, the inputs' and outputs' digests. `input_names` and
    `output_names` are empty to use input<k> and output<k>. With `replay`
    False only the program file is written, and a sidecar left by an earlier
    save of the same path is removed (it would describe other bytes)."""
    # The file's SHA-256 and byte count come from the bytes as they are
    # written, and kind / description hash from the program's own words, so
    # the file is not read back twice (row N167).
    var sha = ops_save_program_sha256[E, KIND](sid, pid, file)
    var sidecar = file + ".verify.json"
    if not replay:
        if exists(sidecar):
            remove(sidecar)
        return
    var model = verify_program_info(sha.ints, sha.floats)
    var basename = file.split("/")
    var report: String
    # lane w1098: a program that changes an estimator of the caller's own when it runs (a fit called on it) would leave
    # that estimator fitted on the report's made-up inputs. Its report runs the program the file holds, read back into
    # this session, whose estimator is a copy; what the load made is freed after. One test for every other program
    var runs = pid
    var s = ops_session[E, KIND](sid)
    var kept = len(s[].fnn.kept_states)
    try:
        if sha.changes:
            runs = ops_load_program[E, KIND](sid, file)
        report = program_verify_report[E, KIND](sid, runs, String(basename[len(basename) - 1]), model[0], sha.sha256,
                                                sha.nbytes, model[1], input_names, output_names, version, platform,
                                                String(""), 0, VerifyGiven())
        _report_copy_end(s[], runs, pid, kept)
    except error:
        _report_copy_end(s[], runs, pid, kept)
        # lane w933a (round r47, identity.w884.composition-sparse-program): the report runs the program on made-up
        # inputs, every integer one all zeros, and a function node may refuse them (zeros are no CSR offsets). The
        # refusal read as if a run on the caller's own arrays had failed. An older report describes other bytes
        if exists(sidecar):
            remove(sidecar)
        raise Error("ValueError: Program.save wrote " + String(basename[len(basename) - 1]) + " but not its "
                    + "verification report: the report runs the program on made-up inputs (seeded numbers, integers "
                    + "all 0), which this program refuses; save it with verify=False. The refusal: " + String(error))
    with open(sidecar, "w") as fh:
        fh.write(report)
