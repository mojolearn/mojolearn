# SPDX-License-Identifier: Apache-2.0
"""tools/pointer_lifetime_lint.py over short Mojo texts (lane w686a, 2026-12-22): each rule with the real case that cost a
box round (forest_member_run.mojo `_tree_arrays` before lane w686's keep-alive; scvi_member.mojo's read through a fresh
address; h5ad_write_check's `ref` into a read-back container), each with its fixed form, which must stay silent, and the
forms that keep the owner (a move, a borrowed argument, a loop naming, a closure called before the keep-alive). The texts
are judged in this process; the pool path runs once (test_analyze_all_uses_the_pool)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import pointer_lifetime_lint as lint  # noqa: E402

PATH = "src/ensemble/forest_fixture.mojo"


def found(text, path=PATH):
    """The findings as (path, line, rule, name), lines 1-based."""
    return [f[:4] for f in lint.analyze(path, text)]


# forest_member_run.mojo `_tree_arrays` as lane w643b left it: `syy` is named last where `syy_p` is taken (line 11),
# the fold (lines 13-14) and the impurity loop (line 23) read and write through `syy_p` after it. `w`, `sy` and `cw` are
# named inside the loop (lines 19, 22), which began after the address was taken: alive to the loop's end.
TREE_BEFORE = (
    "def _tree_arrays(slot: _SlotPtr, estimator: String) raises:\n"
    "    \"\"\"tree_ once per fit or import, at its first read.\"\"\"\n"
    "    var nodes = Int(slot[].offsets[1])\n"
    "    var k = 1\n"
    "    var w = List[Float64](length=max(nodes, 1), fill=0.0)\n"
    "    var sy = List[Float64](length=max(nodes, 1), fill=0.0)\n"
    "    var syy = List[Float64](length=max(nodes, 1), fill=0.0)\n"
    "    var cw = List[Float64](length=max(nodes * k, 1), fill=0.0)\n"
    "    var w_p = _F64P(unsafe_from_address=Int(w.unsafe_ptr()))\n"
    "    var sy_p = _F64P(unsafe_from_address=Int(sy.unsafe_ptr()))\n"
    "    var syy_p = _F64P(unsafe_from_address=Int(syy.unsafe_ptr()))\n"
    "    var cw_p = _F64P(unsafe_from_address=Int(cw.unsafe_ptr()))\n"
    "    _fold_tree_moments(_I32P(unsafe_from_address=Int(slot[].left.unsafe_ptr())),\n"
    "        _F64P(unsafe_from_address=Int(slot[].moments.unsafe_ptr())), nodes, k, w_p, sy_p, syy_p, cw_p)\n"
    "    var impurity = List[Float64](capacity=nodes)\n"
    "    var value = List[Float64](capacity=nodes)\n"
    "    for i in range(nodes):  # small-loop(the tree's nodes)\n"
    "        if slot[].classifier:\n"
    "            var p = cw[i * k] / w[i] if w[i] > 0.0 else 0.0\n"
    "            value.append(p)\n"
    "        else:\n"
    "            value.append(sy[i] / w[i] if w[i] > 0.0 else 0.0)\n"
    "        var imp = _node_impurity(i, k, w_p, sy_p, syy_p, cw_p)\n"
    "        impurity.append(imp)\n"
    "    slot[].tree_f64 = [value^, impurity^]\n"
)
# lane w686's fix: `syy` named again past the loop, outside it
TREE_AFTER = TREE_BEFORE.replace("    slot[].tree_f64 = [value^, impurity^]\n",
                                 "    _ = len(syy)  # named again past the last read through syy_p\n"
                                 "    slot[].tree_f64 = [value^, impurity^]\n")


def test_tree_arrays_before_the_fix_is_flagged_for_syy_only():
    assert found(TREE_BEFORE) == [(PATH, 11, "ptr-outlives-owner", "_tree_arrays.syy")]


def test_tree_arrays_after_the_fix_is_silent():
    assert TREE_AFTER != TREE_BEFORE
    assert found(TREE_AFTER) == []


# scvi_member.mojo before lane rt4r2-scvi: the load through the fresh address is the statement's last use of `out`
READ_BEFORE = (
    "def read(code: Int) raises -> Float64:\n"
    "    var out = List[Float32](length=1, fill=0.0)\n"
    "    run(code, Int(out.unsafe_ptr()))\n"
    "    var value = Float64(_F32P(unsafe_from_address=Int(out.unsafe_ptr()))[])\n"
    "    return value\n"
)
READ_AFTER = READ_BEFORE.replace("    return value\n", "    _ = len(out)\n    return value\n")


def test_a_read_through_a_fresh_address_is_flagged():
    # line 3 is fine (line 4 names `out` again); line 4's read is the last naming
    assert found(READ_BEFORE) == [(PATH, 4, "addr-in-call", "read.out")]
    assert found(READ_AFTER) == []


# a closure handed to host_parallelize reads `flags` through `fp`; the closure's call (line 11) is the last use
CLOSURE_BEFORE = (
    "def fill(n: Int) -> List[Int]:\n"
    "    var counts = List[Int](length=n, fill=0)\n"
    "    var at = Int(counts.unsafe_ptr())\n"
    "    var flags = List[Int](length=n, fill=0)\n"
    "    var fp = _IntP(unsafe_from_address=Int(flags.unsafe_ptr()))\n"
    "\n"
    "    def task(t: Int) {imm at, imm fp}:\n"
    "        _IntP(unsafe_from_address=at)[t] = t\n"
    "        fp[t] = 1\n"
    "\n"
    "    host_parallelize(task, n)\n"
    "    return counts^\n"
)
CLOSURE_AFTER = CLOSURE_BEFORE.replace("    return counts^\n", "    _ = len(flags)\n    return counts^\n")


def test_a_closure_called_after_the_owner_is_flagged():
    # `counts` is moved out (`counts^`) after the call: the storage lives on, no finding for it
    assert found(CLOSURE_BEFORE) == [(PATH, 5, "ptr-outlives-owner", "fill.flags")]
    assert found(CLOSURE_AFTER) == []


# h5ad_write_check.mojo test_convert_strings before lane w686a: `ordered` is a `ref` into `back`, and the read through
# the address is the last use of either
ALIAS_BEFORE = (
    "def check(path: String) raises:\n"
    "    var back = _read(path)\n"
    "    ref ordered = back.r.fields[_find(back.r.fields, \"o\")]\n"
    "    _require(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(ordered.data.unsafe_ptr()))[0] == 0,\n"
    "             \"not ordered\")\n"
    "    _drop(path)\n"
)
ALIAS_AFTER = ALIAS_BEFORE.replace("    _drop(path)\n", "    _ = len(back.keys)\n    _drop(path)\n")


def test_a_ref_alias_is_followed_to_its_owner():
    assert found(ALIAS_BEFORE) == [(PATH, 4, "addr-in-call", "check.back")]
    assert found(ALIAS_AFTER) == []


REALLOC = (
    "def grow(n: Int) -> Int:\n"
    "    var words = List[Int](length=n, fill=0)\n"
    "    var p = _IntP(unsafe_from_address=Int(words.unsafe_ptr()))\n"
    "    words.append(7)\n"
    "    p[0] = 1\n"
    "    _ = len(words)\n"
    "    return n\n"
)


def test_a_list_grown_while_its_address_is_held_is_flagged():
    # `words` is named past the write (line 6), so only the growth is reported
    assert found(REALLOC) == [(PATH, 3, "ptr-realloc", "grow.words")]


# the forms that keep the owner: a move into longer-lived storage, a whole borrowed argument of the call, an address
# of a name that is not a local of the function (an argument, a field)
KEPT = (
    "def keep(mut run: Run, n: Int, other: List[UInt8]) -> Int:\n"
    "    var b = List[UInt8](length=n, fill=0)\n"
    "    var at = Int(b.unsafe_ptr())\n"
    "    run.bytes.append(b^)\n"
    "    use(at)\n"
    "    var c = List[UInt8](length=n, fill=0)\n"
    "    consume(Int(c.unsafe_ptr()), c)\n"
    "    var h = hash(Int(other.unsafe_ptr()), 3)\n"
    "    var s = Int(run.bytes[0].unsafe_ptr())\n"
    "    return at + h + s\n"
)


def test_moves_borrows_and_non_locals_are_silent():
    assert found(KEPT) == []


def test_a_length_read_in_the_same_call_does_not_keep_the_owner():
    # `len(b)` is evaluated before the call: b is freed before murmur reads it (text_features_check's _hash names b
    # again on the next line for this reason)
    text = ("def _hash(text: String, seed: Int) -> UInt32:\n"
            "    var b = text_bytes(text)\n"
            "    var h = murmur3_x86_32(Int(b.unsafe_ptr()), len(b), UInt32(seed))\n"
            "    return h\n")
    assert found(text) == [(PATH, 3, "addr-in-call", "_hash.b")]
    kept = text.replace("    return h\n", "    _ = len(b)\n    return h\n")
    assert found(kept) == []


def test_an_address_helper_is_a_take():
    # core/fn_f5_shared.mojo `f5_addr(field)` answers Int(field.data.unsafe_ptr()): its holder is followed like one
    text = ("def pack(n: Int) raises:\n"
            "    var slack = f5_field(\"s\", 1, n, False)\n"
            "    var s_at = f5_addr(slack)\n"
            "    _ = len(slack.data)\n"
            "    run(s_at)\n")
    assert found(text) == [(PATH, 3, "ptr-outlives-owner", "pack.slack")]
    kept = text.replace("    _ = len(slack.data)\n    run(s_at)\n", "    run(s_at)\n    _ = len(slack.data)\n")
    assert found(kept) == []


def test_the_list_forms_are_takes():
    # survival/w64.mojo (lane w1005): a host list as a body's words, ids, floats or places, each a pointer without the
    # list's origin: held in a local, or handed to a call that is the list's last use
    for form in ("words_of", "ids_of", "floats_of", "places_of"):
        held = ("def total(n: Int) raises:\n"
                "    var sums = List[Float64](length=n, fill=0.0)\n"
                "    var sw = %s(sums)\n"
                "    _ = len(sums)\n"
                "    fold(sw)\n" % form)
        assert found(held) == [(PATH, 3, "ptr-outlives-owner", "total.sums")]
        kept = held.replace("    _ = len(sums)\n    fold(sw)\n", "    fold(sw)\n    _ = len(sums)\n")
        assert found(kept) == []
        called = ("def total(n: Int) raises:\n"
                  "    var sums = List[Float64](length=n, fill=0.0)\n"
                  "    fold(%s(sums), n)\n" % form)
        assert found(called) == [(PATH, 3, "addr-in-call", "total.sums")]
        assert found(called + "    _ = len(sums)\n") == []


# lane w697 (2026-12-23): the rule changes from the triage of the second full run. Each planted text that must stay
# silent has a twin that must still be flagged.

# A. a VALUE loaded through the owner's own pointer is not an address (the drained status word, a read-back count)
LOADS = (
    "def read_status(ctx: DeviceContext) raises -> Int:\n"
    "    var h = ctx.enqueue_create_host_buffer[DType.int32](2)\n"
    "    ctx.synchronize()\n"
    "    var v = Int(h.unsafe_ptr()[1])\n"
    "    var w = Int(h.unsafe_ptr().unsafe_load(0))\n"
    "    var b = Int(h.unsafe_ptr().bitcast[Int64]()[])\n"
    "    _ = h^\n"
    "    return v + w + b\n"
)


def test_a_loaded_value_is_not_an_address():
    assert found(LOADS) == []
    # the read through a FRESH address (`Int(out.unsafe_ptr())` handed to a pointer type) is still a take
    assert found(READ_BEFORE) == [(PATH, 4, "addr-in-call", "read.out")]


# B. a take through a pointer local (`slot[]`, a `ref` through it) reaches storage the function does not own
SLOT = (
    "def words_at() raises -> Int:\n"
    "    var slot = _SLOT.get_or_create_ptr()\n"
    "    var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))\n"
    "    ref entry = slot[].entries[0]\n"
    "    var first = Int(entry.data.unsafe_ptr())\n"
    "    return Int(Atomic.load(words)) + first\n"
)
# an owning wrapper's `[]` is the local's own value: still followed
OWNED = (
    "def first(n: Int) raises -> Int:\n"
    "    var held = ArcPointer(List[Int](length=n, fill=0))\n"
    "    var at = Int(held[].unsafe_ptr())\n"
    "    return _IntP(unsafe_from_address=at)[0]\n"
)


def test_a_take_through_a_pointer_local_is_not_the_locals():
    assert found(SLOT) == []
    assert found(OWNED) == [(PATH, 3, "ptr-outlives-owner", "first.held")]


# C. the address list's own keep-alive reads nothing through it
LISTED = (
    "def call_all(n: Int) raises:\n"
    "    var a = List[Float32](length=n, fill=0.0)\n"
    "    var ptrs: List[Int] = [Int(a.unsafe_ptr())]\n"
    "    run(ptrs)\n"
    "    _ = len(a)\n"
    "    _ = len(ptrs)\n"
)
LISTED_LATE = LISTED.replace("    run(ptrs)\n    _ = len(a)\n", "    _ = len(a)\n    run(ptrs)\n")


def test_a_holders_keep_alive_is_not_a_use():
    assert found(LISTED) == []
    assert LISTED_LATE != LISTED
    assert found(LISTED_LATE) == [(PATH, 3, "ptr-outlives-owner", "call_all.a")]


# D, F, H, I. values made from an address: a function's answer appended, a String copy, a scalar cast of a function's
# answer, a method's answer on a constructed value
VALUES = (
    "def scores(n: Int) raises -> List[Float64]:\n"
    "    var b = List[UInt8](length=n, fill=0)\n"
    "    var out = List[Float64]()\n"
    "    out.append(score_of(Int(b.unsafe_ptr()), n))\n"
    "    var span = Span(unsafe_ptr=_BP(unsafe_from_address=Int(b.unsafe_ptr())), length=n)\n"
    "    var copy = String(from_utf8=span)\n"
    "    var total = Float64(median_of(Int(b.unsafe_ptr()), n))\n"
    "    var status = Driver(n).fit(Request(Int(b.unsafe_ptr()), n))\n"
    "    _ = len(b)\n"
    "    out.append(total + Float64(status))\n"
    "    print(copy)\n"
    "    return out^\n"
)
# the address itself appended (as a float word) is still kept by `out`, which is used after b's last naming
VALUES_KEPT = VALUES.replace("    out.append(score_of(Int(b.unsafe_ptr()), n))\n",
                             "    out.append(Float64(Int(b.unsafe_ptr())))\n")


def test_values_made_from_an_address_hold_no_address():
    assert found(VALUES) == []
    assert VALUES_KEPT != VALUES
    assert found(VALUES_KEPT) == [(PATH, 4, "ptr-outlives-owner", "scores.b")]


# E. a holder's name past the block of its `var` is another variable (the other arm's own list)
SCOPED = (
    "def pick(n: Int, flag: Bool) raises:\n"
    "    var a = List[Float32](length=n, fill=0.0)\n"
    "    if flag:\n"
    "        var addresses: List[Int] = [Int(a.unsafe_ptr())]\n"
    "        run(addresses)\n"
    "        _ = len(a)\n"
    "    else:\n"
    "        var addresses: List[Int] = [0]\n"
    "        run(addresses)\n"
)
# a holder declared at the function's level is followed past the branch that took the address
UNSCOPED = (
    "def pick2(n: Int, flag: Bool) raises:\n"
    "    var a = List[Float32](length=n, fill=0.0)\n"
    "    var at = 0\n"
    "    if flag:\n"
    "        at = Int(a.unsafe_ptr())\n"
    "        _ = len(a)\n"
    "    run(at)\n"
)


def test_a_name_past_its_blocks_end_is_another_variable():
    assert found(SCOPED) == []
    assert found(UNSCOPED) == [(PATH, 5, "ptr-outlives-owner", "pick2.a")]


# G. a holder that keeps the address in ONE field (`call.params = Int(..)`) is not in use where only another field of
# it is read (`return call.state`); the whole value or that field still is
FIELD = (
    "def new_state(n: Int) raises -> Int:\n"
    "    var words = List[Float64](length=n, fill=0.0)\n"
    "    var call = MemberCall(route)\n"
    "    call.params = Int(words.unsafe_ptr())\n"
    "    call.param_count = n\n"
    "    _ = member_call(member, NEW, call)\n"
    "    _ = len(words)\n"
    "    return call.state\n"
)
# the whole call handed on after words' last naming: still flagged
FIELD_LATE = FIELD.replace("    return call.state\n", "    _ = member_call(member, FREE, call)\n    return call.state\n")


def test_another_fields_read_is_not_a_use():
    assert found(FIELD) == []
    assert FIELD_LATE != FIELD
    assert found(FIELD_LATE) == [(PATH, 4, "ptr-outlives-owner", "new_state.words")]


# the rule `queued-buffer`: x_neighbors op_lp_knn_product before lane w697 (a device buffer handed to a launch through
# the file's `_p` helper, last named in the launching statement, before the synchronize)
QUEUED = (
    "def _p(mut b: DeviceBuffer[DType.float32]) -> FP:\n"
    "    return b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()\n"
    "\n"
    "\n"
    "def product(ctx: DeviceContext, n: Int) raises:\n"
    "    var dv = ctx.enqueue_create_buffer[DType.float32](n)\n"
    "    ctx.enqueue_function[kernel](_p(dv), grid_dim=1, block_dim=1)\n"
    "    ctx.synchronize()\n"
)
QUEUED_KEPT = QUEUED + "    _ = dv^\n"


def test_a_buffer_freed_under_a_queued_launch_is_flagged():
    assert "queued-buffer" in lint.RULES  # part of the default run (lane w697b)
    assert found(QUEUED) == [(PATH, 7, "queued-buffer", "product.dv")]
    assert found(QUEUED_KEPT) == []


# lane w697b: the parametric helper, the helper imported from another file, and the helper that answers an Int
def test_the_pointer_helpers_other_spellings():
    generic = QUEUED.replace("def _p(mut b: DeviceBuffer[DType.float32]) -> FP:",
                             "def _p[dt: DType](mut b: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:")
    assert generic != QUEUED
    assert found(generic) == [(PATH, 7, "queued-buffer", "product.dv")]
    body = QUEUED[QUEUED.index("def product"):]
    assert found(body) == []  # `_p` is nobody's helper here
    imported = "from x_decomp.device import (\n    _down, _p,\n)\n" + body
    assert found(imported) == [(PATH, 6, "queued-buffer", "product.dv")]
    assert found(imported + "    _ = dv^\n") == []
    # query_x_held.mojo `_buf_addr`: an address compared, no launch
    address = QUEUED.replace("-> FP:", "-> Int:")
    assert address != QUEUED
    assert found(address) == []


# lane w697b: the buffer handed to a FUNCTION that only queues (LAUNCH_HELPERS): decomposition/estimator.mojo
# `inverse_transform_scores_dev` before the lane (`components_t` last named in gemm_nt's argument list)
HELPER = (
    "def inverse(ctx: DeviceContext, mut out: DeviceBuffer[DType.float32], mut scores: DeviceBuffer[DType.float32],\n"
    "            n: Int, d: Int, k: Int) raises:\n"
    "    var components_t = ctx.enqueue_create_buffer[DType.float32](d * k)\n"
    "    var width = d\n"
    "    gemm_nt(\n"
    "        ctx, out, scores, components_t, n, width, k,\n"
    "    )\n"
    "    ctx.synchronize()\n"
)
HELPER_FLAGGED = [(PATH, 5, "queued-buffer", "inverse.components_t")]


def test_a_buffer_handed_to_a_helper_that_only_queues_is_flagged():
    # `width` is a local too, but no buffer; `out` and `scores` are the caller's
    assert found(HELPER) == HELPER_FLAGGED
    assert found(HELPER + "    _ = components_t^\n") == []
    # the keep-alive before the drain is the same defect
    early = HELPER.replace("    ctx.synchronize()\n", "    _ = components_t^\n    ctx.synchronize()\n")
    assert found(early) == HELPER_FLAGGED
    # parameters, and the buffer as a keyword's value
    assert found(HELPER.replace("gemm_nt(\n", "launch_approximate[False, List[Int](1)](\n")) == HELPER_FLAGGED
    assert found(HELPER.replace(" components_t, n,", " b=components_t, n=n,")) == HELPER_FLAGGED
    # a function outside the table (one that waits before it returns), and no drain in the function
    assert found(HELPER.replace("gemm_nt(", "pca_transform(")) == []
    assert found(HELPER.replace("    ctx.synchronize()\n", "")) == []


def test_a_buffer_named_in_the_drains_loop_lives_to_its_end():
    # gbdt gls_borders_device.mojo: the scratches are made once, each turn launches and waits
    text = ("def turns(ctx: DeviceContext, n: Int) raises:\n"
            "    var scratch = ctx.enqueue_create_buffer[DType.uint32](n)\n"
            "    for c in range(n):\n"
            "        launch_segmented_radix_sort(ctx, n, scratch)\n"
            "        ctx.synchronize()\n")
    assert found(text) == []
    outside = text.replace("        ctx.synchronize()\n", "    ctx.synchronize()\n")
    assert found(outside) == [(PATH, 4, "queued-buffer", "turns.scratch")]


# lane w697c: the DIRECT form, a buffer last named by the statement that queues work over it (glm/estimator.mojo
# `ols_fit_host`'s download, ensemble/forest_auxiliary_device.mojo's launch, before the lane)
DIRECT = (
    "def answer(ctx: DeviceContext, n: Int) raises:\n"
    "    var d_in = ctx.enqueue_create_buffer[DType.float32](n)\n"
    "    var d_out = ctx.enqueue_create_buffer[DType.float32](n)\n"
    "    ctx.enqueue_function[kernel](d_in.unsafe_ptr(), d_out.unsafe_ptr(), grid_dim=1, block_dim=1)\n"
    "    ctx.enqueue_copy(dst_ptr=answer_ptr, src_buf=d_out)\n"
    "    ctx.synchronize()\n"
)
DIRECT_KEPT = DIRECT + "    _ = d_in^\n    _ = d_out^\n"


def test_a_buffer_last_named_by_the_queueing_statement_is_flagged():
    assert found(DIRECT) == [(PATH, 4, "queued-buffer", "answer.d_in"), (PATH, 4, "queued-buffer", "answer.d_out"),
                             (PATH, 5, "queued-buffer", "answer.d_out")]
    assert found(DIRECT_KEPT) == []
    # a view made in place, a buffer's own method, an element of a ring
    view = DIRECT.replace("src_buf=d_out)", "src_buf=d_out.create_sub_buffer[DType.float32](0, n))")
    assert found(view) == found(DIRECT)
    method = DIRECT.replace("ctx.enqueue_copy(dst_ptr=answer_ptr, src_buf=d_out)", "d_out.enqueue_copy_to(answer)")
    assert found(method) == found(DIRECT)
    # moved into a holder, last named in another function's call (it may wait), no wait in the function
    assert found(DIRECT_KEPT.replace("    _ = d_in^\n    _ = d_out^\n", "    held.append(d_in^)\n    use(d_out)\n")) == []
    assert found(DIRECT.replace("    ctx.synchronize()\n", "    download(ctx, d_in, d_out)\n    ctx.synchronize()\n")) == []
    assert found(DIRECT.replace("    ctx.synchronize()\n", "")) == []
    # the check programs are judged like every file (lane w697e)
    check = "src/x/checks/answer_check.mojo"
    assert found(DIRECT, check) == [(check,) + f[1:] for f in found(DIRECT)]
    # one statement that names several buffers past the wait keeps them all
    assert found(DIRECT + "    _ = len(d_in) + len(d_out)\n") == []


def test_the_direct_form_follows_loops_and_the_host_side():
    # gbdt train.mojo `_build_cindex_from_floats`: a ring of buffers, one drain after the loop
    ring = ("def fill(ctx: DeviceContext, n: Int) raises:\n"
            "    var hosts = List[HostBuffer[DType.float32]]()\n"
            "    for f in range(n):\n"
            "        ctx.enqueue_copy(dst_buf=target, src_ptr=hosts[f % 8].unsafe_ptr())\n"
            "    ctx.synchronize()\n")
    assert found(ring) == [(PATH, 4, "queued-buffer", "fill.hosts")]
    assert found(ring + "    _ = hosts^\n") == []
    # the wait inside the loop covers every turn: the ring lives to the loop's end
    assert found(ring.replace("    ctx.synchronize()\n", "        ctx.synchronize()\n")) == []


def released(*files):
    """The release-no-wait findings of [(path, text)] judged together, as (path, line, name)."""
    return [(f[0], f[1], f[3]) for f in lint.release_findings([lint.summarize(p, t) for p, t in files])]


# arima eval_batch.mojo before lane w697d: the workspace is the function's own, two launches read it, nothing waits
EVAL = ("def evaluate(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], n: Int) raises:\n"
        "    var work = ctx.enqueue_create_buffer[DType.float32](n)\n"
        "    ctx.enqueue_function[part_kernel](work.unsafe_ptr(), Int32(n), grid_dim=1, block_dim=1)\n"
        "    ctx.enqueue_function[fold_kernel](\n"
        "        y.unsafe_ptr(), work.unsafe_ptr(), Int32(n), grid_dim=1, block_dim=1,\n"
        "    )\n"
        "    _ = work^\n")


def test_a_buffer_released_with_its_launch_queued_is_flagged():
    assert released((PATH, EVAL)) == [(PATH, 4, "evaluate.work")]
    # the naming after the launch is not what is missing: without it the buffer dies earlier still
    assert released((PATH, EVAL.replace("    _ = work^\n", ""))) == [(PATH, 4, "evaluate.work")]
    # the caller's scratch (repair a), a wait the function has
    assert released((PATH, EVAL.replace("n: Int)", "n: Int, mut work: DeviceBuffer[DType.float32])")
                     .replace("    var work = ctx.enqueue_create_buffer[DType.float32](n)\n", "")
                     .replace("    _ = work^\n", ""))) == []
    assert released((PATH, EVAL.replace("    _ = work^\n", "    ctx.synchronize()\n    _ = work^\n"))) == []
    # a check program is judged too (lane w697e)
    assert released(("src/x/checks/answer_check.mojo", EVAL)) == [("src/x/checks/answer_check.mojo", 4, "evaluate.work")]


def test_a_wait_before_the_launch_does_not_count():
    # cluster kmeans.mojo `_assign_to_candidates`: the wait drained the round before, not these launches
    early = EVAL.replace("(n)\n", "(n)\n    ctx.synchronize()\n", 1)
    assert released((PATH, early)) == [(PATH, 5, "evaluate.work")]


def test_a_buffer_another_owner_takes_is_silent():
    for end in ("    return work^\n", "    return Tail(work^, n)\n", "    held.append(work^)\n", "    slot = work^\n",
                "    return (work^, n)\n", "    kept.append(work)\n", "    pool_give[NAME](work^)\n"):
        assert released((PATH, EVAL.replace("    _ = work^\n", end))) == [], end
    # the value of a call it is an argument of is not the buffer
    assert released((PATH, EVAL.replace("    _ = work^\n", "    return length_of(work)\n"))) != []


def test_views_and_pointers_reach_their_buffer():
    view = EVAL.replace("work.unsafe_ptr()", "p").replace("(n)\n", "(n)\n    var p = work.unsafe_ptr()\n", 1)
    assert released((PATH, view)) == [(PATH, 5, "evaluate.work")]
    # a view of an argument releases nothing
    assert released((PATH, EVAL.replace("ctx.enqueue_create_buffer[DType.float32](n)",
                                        "y.create_sub_buffer[DType.float32](0, n)"))) == []


LAUNCHER = ("def launch(ctx: DeviceContext, mut a: DeviceBuffer[DType.float32], n: Int) raises:\n"
            "    ctx.enqueue_function[k](a.unsafe_ptr(), Int32(n), grid_dim=1, block_dim=1)\n")
READER = ("def fetch(ctx: DeviceContext, a: DeviceBuffer[DType.float32]) raises -> Float32:\n"
          "    var h = List[Float32](length=1, fill=Float32(0))\n"
          "    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=a)\n"
          "    ctx.synchronize()\n"
          "    return h[0]\n")
CALLER = ("from x.launcher import launch\n"
          "from x.door import fetch\n"
          "def total(ctx: DeviceContext, n: Int) raises -> Float32:\n"
          "    var part = ctx.enqueue_create_buffer[DType.float32](n)\n"
          "    launch(ctx, part, n)\n"
          "    return fetch(ctx, part)\n")


def test_a_callee_is_followed_across_files():
    files = [("src/x/launcher.mojo", LAUNCHER), ("src/x/reader.mojo", READER),
             ("src/x/door.mojo", "from x.reader import fetch\n"), ("src/x/caller.mojo", CALLER)]
    assert released(*files) == []  # `fetch` waits, through the module that hands its name on
    quiet = CALLER.replace("    return fetch(ctx, part)\n", "    return Float32(0)\n")
    assert released(*files[:3], ("src/x/caller.mojo", quiet)) == [("src/x/caller.mojo", 5, "total.part")]
    # a reader of the same name that does not wait: the imported definition decides, not the name
    lazy = READER.replace("    ctx.synchronize()\n", "")
    assert released(files[0], ("src/x/reader.mojo", lazy), files[2], ("src/other/reader.mojo", READER), files[3]) == [
        ("src/x/caller.mojo", 6, "total.part")]
    # a callee that waits first and queues last leaves its caller's buffer in queued work
    late = LAUNCHER.replace("raises:\n", "raises:\n    ctx.synchronize()\n")
    assert released(("src/x/launcher.mojo", late), *files[1:3], ("src/x/caller.mojo", quiet)) == [
        ("src/x/caller.mojo", 5, "total.part")]


def test_an_unknown_function_handed_the_context_may_wait():
    # `task` is a parameter of the function: no body to read
    text = EVAL.replace("n: Int)", "n: Int, task: Task)").replace("    _ = work^\n", "    task(ctx, y)\n    _ = work^\n")
    assert released((PATH, text)) == []


def test_a_loop_left_after_its_wait_covers_the_launch_below_it():
    # x_decomp's Jacobi: wait, test, break, then the next round's launches
    text = ("def solve(ctx: DeviceContext, mut a: DeviceBuffer[DType.float32]) raises:\n"
            "    var cs = ctx.enqueue_create_buffer[DType.float32](4)\n"
            "    for sweep in range(9):\n"
            "        ctx.synchronize()\n"
            "        if done:\n"
            "            break\n"
            "        ctx.enqueue_function[k](a.unsafe_ptr(), cs.unsafe_ptr(), grid_dim=1, block_dim=1)\n"
            "    _ = cs^\n")
    assert released((PATH, text)) == []
    # a counted loop's last pass is waited for by nothing
    plain = text.replace("        if done:\n            break\n", "")
    assert released((PATH, plain)) == [(PATH, 5, "solve.cs")]


def test_a_while_with_a_condition_is_left_after_its_launch():
    # glm qn_solvers.mojo `min_lbfgs` before lane w697e: the last iteration's direction is queued, then the test at the
    # top of the loop ends it and the workspace is released
    top = ("def solve(ctx: DeviceContext, mut a: DeviceBuffer[DType.float32], n: Int) raises:\n"
           "    var hist = ctx.enqueue_create_buffer[DType.float32](4)\n"
           "    var k = 1\n"
           "    while k <= n:\n"
           "        ctx.synchronize()\n"
           "        ctx.enqueue_function[d](a.unsafe_ptr(), hist.unsafe_ptr(), grid_dim=1, block_dim=1)\n"
           "        k += 1\n"
           "    _ = len(hist)\n")
    assert released((PATH, top)) == [(PATH, 6, "solve.hist")]
    # the test between the wait and the launch
    middle = top.replace("while k <= n:", "while True:").replace(
        "        ctx.synchronize()\n", "        ctx.synchronize()\n        if k >= n:\n            break\n")
    assert released((PATH, middle)) == []


# the read-back every family has: a List append after the wait (lane w697e: most of the first run's 128 findings)
APPENDING = ("def fetch(ctx: DeviceContext, a: DeviceBuffer[DType.float32]) raises -> List[Float32]:\n"
             "    var h = ctx.enqueue_create_host_buffer[DType.float32](4)\n"
             "    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=a)\n"
             "    ctx.synchronize()\n"
             "    var rows = List[Float32]()\n"
             "    for i in range(4):\n"
             "        rows.append(h.unsafe_ptr().unsafe_load(i))\n"
             "    return rows^\n")
# ensemble/randomforest.mojo `OobForestStore.append`: a method of that name that launches, handed the context first
STORE = ("struct Store(Movable):\n"
         "    def append[dt: DType](mut self, ctx: DeviceContext, mut t: DeviceBuffer[DType.float32]) raises:\n"
         "        ctx.enqueue_function[k](t.unsafe_ptr(), grid_dim=1, block_dim=1)\n")


def test_a_list_append_after_a_wait_is_no_launch():
    caller = CALLER.replace("raises -> Float32:", "raises -> List[Float32]:")
    files = [("src/x/launcher.mojo", LAUNCHER), ("src/x/door.mojo", APPENDING), ("src/x/store.mojo", STORE),
             ("src/x/caller.mojo", caller)]
    assert released(*files) == []
    # the store's own append is still a launch
    text = ("def keep(ctx: DeviceContext, mut store: Store) raises:\n"
            "    var t = ctx.enqueue_create_buffer[DType.float32](4)\n"
            "    store.append[DType.float32](ctx, t)\n")
    assert released(("src/x/store.mojo", STORE), (PATH, text)) == [(PATH, 3, "keep.t")]


def test_a_stage_pipeline_waits_before_it_returns():
    # core/staged_download.mojo `_download_f32_into`: wait, copy out, break, launch the next chunk
    pipeline = ("def fetch(ctx: DeviceContext, a: DeviceBuffer[DType.float32]) raises -> Float32:\n"
                "    var k = 0\n"
                "    while k < 4:\n"
                "        ctx.synchronize()\n"
                "        if k + 1 >= 4:\n"
                "            break\n"
                "        ctx.enqueue_copy(dst_ptr=stage, src_buf=a)\n"
                "        k += 1\n"
                "    return Float32(0)\n")
    files = [("src/x/launcher.mojo", LAUNCHER), ("src/x/door.mojo", pipeline), ("src/x/caller.mojo", CALLER)]
    assert released(*files) == []
    lazy = pipeline.replace("        ctx.synchronize()\n", "")
    assert released(files[0], ("src/x/door.mojo", lazy), files[2]) == [("src/x/caller.mojo", 6, "total.part")]


MAKERS = ("def new_words(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.uint64]:\n"
          "    return ctx.enqueue_create_buffer[DType.uint64](n)\n"
          "struct Scratch(Movable):\n"
          "    var part: DeviceBuffer[DType.uint64]\n"
          "    def __init__(out self, ctx: DeviceContext, n: Int) raises:\n"
          "        self.part = ctx.enqueue_create_buffer[DType.uint64](n)\n"
          "struct Runner(Movable):\n"
          "    var ctx: DeviceContext\n"
          "    var part: DeviceBuffer[DType.uint64]\n"
          "    def __init__(out self, ctx: DeviceContext, n: Int) raises:\n"
          "        self.ctx = ctx\n"
          "        self.part = ctx.enqueue_create_buffer[DType.uint64](n)\n"
          "def view_of(b: DeviceBuffer[DType.uint64], n: Int) raises -> DeviceBuffer[DType.uint64]:\n"
          "    return b.create_sub_buffer[DType.uint64](0, n)\n")


def test_what_a_callee_creates_is_followed():
    # survival's `surv_new_w(ctx, n)` and `Scratch(ctx, ..)`: no `_up`, `upload` or `enqueue_create_buffer` in sight
    def judged(made, reach):
        text = ("from x.makers import new_words, Scratch, Runner, view_of\n"
                "def f(ctx: DeviceContext, b: DeviceBuffer[DType.uint64], n: Int) raises:\n"
                f"    var w = {made}\n"
                f"    ctx.enqueue_function[k]({reach}.unsafe_ptr(), grid_dim=1, block_dim=1)\n"
                "    _ = w^\n")
        return released(("src/x/makers.mojo", MAKERS), (PATH, text))
    assert judged("new_words(ctx, n)", "w") == [(PATH, 4, "f.w")]
    assert judged("Scratch(ctx, n)", "w.part") == [(PATH, 4, "f.w")]
    assert judged("Runner(ctx, n)", "w.part") == []  # an executor: it keeps its context and drains itself
    assert judged("view_of(b, n)", "w") == []


# x_cnn/device.mojo `ws`: the slot's buffer stays behind the pointer, the answer is a view of it
SLOTS = ("def view(ctx: DeviceContext, p: FP, n: Int) raises -> DeviceBuffer[DType.float32]:\n"
         "    return DeviceBuffer[DType.float32](ctx, p, n, owning=False)\n"
         "def ws(ctx: DeviceContext, slot: Int, n: Int) raises -> DeviceBuffer[DType.float32]:\n"
         "    var s = _slots()\n"
         "    while len(s[].ws) <= slot:\n"
         "        s[].ws.append(ctx.enqueue_create_buffer[DType.float32](1))\n"
         "    if len(s[].ws[slot]) < n:\n"
         "        ctx.synchronize()\n"
         "        s[].ws[slot] = ctx.enqueue_create_buffer[DType.float32](n)\n"
         "    return view(ctx, s[].ws[slot].unsafe_ptr(), n)\n")


def test_a_view_of_a_process_lifetime_slot_is_not_the_callers():
    text = ("from x.slots import ws\n"
            "def f(ctx: DeviceContext, n: Int) raises:\n"
            "    var w = ws(ctx, 3, n)\n"
            "    ctx.enqueue_function[k](w.unsafe_ptr(), grid_dim=1, block_dim=1)\n"
            "    _ = w^\n")
    assert released(("src/x/slots.mojo", SLOTS), (PATH, text)) == []
    # a callee that hands one of the buffers it creates to the caller is still followed
    owned = SLOTS.replace("        s[].ws[slot] = ctx.", "        return ctx.")
    assert released(("src/x/slots.mojo", owned), (PATH, text)) == [(PATH, 4, "f.w")]


def test_a_sessions_handle_is_no_buffer():
    # checks/native_tests/nn_pg.mojo `_upload(s, values)`: an Int the session resolves
    text = ("def _upload(mut s: Session, values: List[Float32], grad: Bool = False) raises -> Int:\n"
            "    return s.upload(values, grad)\n"
            "def _step(mut s: Session, p: Int) raises:\n"
            "    s.ctx.enqueue_function[k](p, grid_dim=1, block_dim=1)\n"
            "def f(mut s: Session, values: List[Float32]) raises:\n"
            "    var p = _upload(s, values, True)\n"
            "    _step(s, p)\n")
    assert released((PATH, text)) == []
    assert released((PATH, text.replace("-> Int:", "-> DeviceBuffer[DType.float32]:"))) == [(PATH, 7, "f.p")]


def test_a_buffer_in_a_local_list_or_struct_is_followed():
    for keep in ("    var held = List[DeviceBuffer[DType.float32]]()\n    held.append(work^)\n    _ = held^\n",
                 "    var s = Shard(work^, n)\n    _ = s^\n", "    var other = work^\n    _ = other^\n"):
        assert released((PATH, EVAL.replace("    _ = work^\n", keep))) == [(PATH, 4, "evaluate.work")], keep
        assert released((PATH, EVAL.replace("    _ = work^\n", "    ctx.synchronize()\n" + keep))) == []
    # a local list that leaves the function takes its buffers along
    out = "    var held = List[DeviceBuffer[DType.float32]]()\n    held.append(work^)\n    return held^\n"
    assert released((PATH, EVAL.replace("    _ = work^\n", out))) == []


def test_names_that_only_start_like_an_upload():
    # nlme/nmtran.mojo `_upper(tok)` (a String), ensemble builder.mojo `self.leaf_args.upload(ctx, args)` (a pointer)
    for made in ("_upper(tok)", "self.leaf_args.upload(ctx, args)"):
        assert released((PATH, EVAL.replace("ctx.enqueue_create_buffer[DType.float32](n)", made))) == [], made
    for made in ("_up_f32(ctx, a, n)", "_upload(ctx, a)", "upload_f32(ctx, a)", "_up64(ctx, a, n)"):
        assert released((PATH, EVAL.replace("ctx.enqueue_create_buffer[DType.float32](n)", made))) == [
            (PATH, 4, "evaluate.work")], made


def test_the_launch_helpers_exist_in_the_tree():
    # a renamed or removed helper leaves the table with it
    defs = set()
    for p in lint.names.tracked(ROOT):
        defs.update(re.findall(r"^[ \t]*def[ \t]+(\w+)", (ROOT / p).read_text(errors="replace"), re.M))
    assert sorted(lint.LAUNCH_HELPERS - defs) == []
    assert sorted(set(lint.POINTER_HELPERS) - defs) == []


def test_the_allow_list_is_judged_with_the_name_lints_reader():
    findings = lint.analyze(PATH, TREE_BEFORE)
    allow, bad = lint.names.read_allow("ensemble/forest_fixture.mojo:ptr-outlives-owner:_tree_arrays.syy  # fixture\n")
    unlisted, stale = lint.names.judge(findings, allow)
    assert bad == [] and unlisted == [] and stale == []
    allow, bad = lint.names.read_allow("ensemble/forest_fixture.mojo:ptr-outlives-owner:_tree_arrays.syy  # fixture\n"
                                       "ensemble/forest_fixture.mojo:addr-in-call:_tree_arrays.w  # matches nothing\n"
                                       "ensemble/forest_fixture.mojo:addr-in-call:_tree_arrays.cw\n")
    unlisted, stale = lint.names.judge(findings, allow)
    assert unlisted == [] and stale == [("ensemble/forest_fixture.mojo", "addr-in-call", "_tree_arrays.w")]
    assert bad == ["ensemble/forest_fixture.mojo:addr-in-call:_tree_arrays.cw"]


def test_analyze_all_uses_the_pool(tmp_path):
    for rel, text in (("src/ensemble/forest_fixture.mojo", TREE_BEFORE), ("src/x/fixed.mojo", TREE_AFTER)):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    out = lint.analyze_all(tmp_path, ["src/ensemble/forest_fixture.mojo", "src/x/fixed.mojo"], workers=2)
    assert [f[:4] for f in out] == [(PATH, 11, "ptr-outlives-owner", "_tree_arrays.syy")]


def test_analyze_all_joins_the_files_for_release_no_wait(tmp_path):
    quiet = CALLER.replace("    return fetch(ctx, part)\n", "    return Float32(0)\n")
    texts = {"src/x/launcher.mojo": LAUNCHER, "src/x/caller.mojo": quiet, "src/x/eval.mojo": EVAL}
    for rel, text in texts.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    # only the caller is judged; the others are read for the calls it makes
    out = lint.analyze_all(tmp_path, ["src/x/caller.mojo"], workers=2, context=sorted(texts))
    assert [f[:4] for f in out] == [("src/x/caller.mojo", 5, "release-no-wait", "total.part")]


def test_the_new_spellings_of_the_pointer_forms_are_read_as_the_old():
    old = ("def f(n: Int):\n"
           "    var word = List[Float64](length=n, fill=0)\n"
           "    var at = Int(UnsafePointer(to=word))\n"
           "    var cells = List[Float64](length=n, fill=0)\n"
           "    var p = _F64P(unsafe_from_address=Int(cells.unsafe_ptr())).bitcast[UInt64]()\n"
           "    g(at, p)\n")
    new = old.replace("UnsafePointer(", "Pointer(").replace(".bitcast[", ".unsafe_bitcast[")
    assert sorted(found(old)) == [(PATH, 3, "ptr-outlives-owner", "f.word"), (PATH, 5, "ptr-outlives-owner", "f.cells")]
    assert found(new) == found(old)
