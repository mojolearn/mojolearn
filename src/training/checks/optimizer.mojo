# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device optimizer step of `mojolearn.identical.optimizer.fp32.v1`.

**THIS BANNER WAS FALSE AND IS CORRECTED. COMPILED, RUN AND GATED ON ONE
DEVICE.** Until 2026-08-31 this header read "NOTHING IN THIS FILE HAS EVER BEEN
COMPILED OR EXECUTED", and added that no compiler had seen it, no GPU had run
it, that it had been to no vendor, that its agreement with the oracle had not
been checked once, and that `training/checks/optimizer_check.mojo` did not
exist. **`optimizer_check.mojo` was written at `ecd1a436` and both gates ran at
`b90f52ab`**, which falsified all of it. The run measured a real defect here:
with clipping OFF, a NaN planted in a PARAMETER reached `param.out`, because
the only device-side refusal lived in `identical_clip_grad_norm`, which does
not run at all when clipping is off, and covered `grad` alone. `param`, `grad`,
`m` and `v` are all inputs and `m` / `v` are CARRIED STATE, so a non-finite
entering `v` is permanent. DEVIATION 1496 added the refusal as the first
statement of `identical_optimizer_step`, calling the ORACLE'S OWN function
rather than restating it. The contract is
`training/IDENTICAL_OPTIMIZER_CONTRACT.md`; the answer is
`training/checks/optimizer_oracle.mojo::optimizer_step_oracle`, bit for
bit. Contract section 16 lists what is owed. **IT HAS STILL BEEN TO ONE
VENDOR AND NOT THREE.**

ONE SOURCE, THREE VENDORS, AND NO INLINE VENDOR TEST
-----------------------------------------------------
There is no `if apple` in this file and there may never be one
(`always-gpu-agnostic`). The only vendor-shaped number an optimizer step
has is a block size, which is a SCHEDULING row and free in both modes
because no float crosses a thread boundary in the update (see below).
`OPT_TPB` is a literal here and **that is an owed defect, not a design** --
`column_max_block_size(COLUMN_SPEC_BASELINE)` is 128, so a literal 256
would be REFUSED on the portable-floor column rather than resolved down to
it. The fix is a `kernel_matrix.mojo` row and that file is outside this
lane's write set (contract 16.6).

THE SEPARATION THIS FILE MAKES STRUCTURAL
------------------------------------------
The NUMERICAL PLAN is the op sequence of contract 7.2 and 7.3, the seam
table of section 6, and the clip's partition and fold. The EXECUTION PLAN
is grid and block geometry. Here the separation is three structural facts
rather than three promises.

1. **THE UPDATE IS ELEMENTWISE AND NO FLOAT CROSSES A THREAD BOUNDARY.**
   One thread owns one element, reads that element's `param`, `grad`, `m`
   and `v`, and writes that element's results. There is no shared memory,
   no cross-thread combination, no atomic and no reduction. So there is
   nothing for a block size to reorder, and launch invariance is a
   property of the KERNEL'S SHAPE rather than of a check that happens to
   pass.
2. **EVERY SCALAR THE UPDATE NEEDS IS COMPUTED ONCE ON THE HOST** by
   `optimizer_oracle.step_scalars` -- the oracle's own function, not a
   second copy -- and passed in as `Float32` kernel arguments. A kernel
   cannot compute `beta1^t`, cannot see `t`, and has no path to a `pow`.
   Contract 7.1.
3. **EVERY REDUCTION IS DELEGATED TO `identical_gemm`.** The clip's sums
   of squares are v1 GEMM calls at `m = n = 1`, `k = N`, `OP_NT`
   (contract 3.2). This file contains no fold, no `pinned_block_sum`, and
   no partition of its own. The one place it would have needed all three
   is the one place it asks a closed, three-vendor-measured artifact
   instead.

A CONSEQUENCE OF 1 AND 2 WORTH STATING. Once clipping is done, the Adam
update is ONE launch over the entire flattened model, and its bits do not
depend on the tensor boundaries at all. `param_id` order matters to the
CLIP (contract 3.3) and to nothing else. SGD's momentum path is launched
per tensor only because the "buffer initialized" flag is per tensor
(contract 7.3b), and a per-element flag would let the first element of a
tensor take the copy arm while the second takes the recurrence arm on the
same step.

WHAT `NUMERIC_FAST` DOES HERE
------------------------------
Everything, with the pins compiled away. `identical_mul_add` becomes
`a*b + c`, `identical_mul` becomes a plain product, `ftz` becomes the
identity, `identical_sqrt` becomes the stdlib's device path (approximate
on NVIDIA, DEVIATION 258) and `identical_div` becomes `/`. The op
sequence, the launch structure, the delegation and the clip's partition
are UNCHANGED, so FAST is a correct optimizer, it is the same code on the
same path rather than dead code or a second kernel, and it makes no
identity claim.

`[[mojo-buffer-freed-at-last-use]]`: a `DeviceBuffer` is dead at its
`.unsafe_ptr()`, so every launcher below either takes buffers the CALLER
owns and keeps alive past the caller's own `synchronize()`, or holds its
own scratch past a `ctx.synchronize()` with an explicit `_ =` use. The
sub-buffer views in `identical_clip_grad_norm` are the delicate case and
carry their own note.

DEVIATIONS 1170 through 1186. Section 12 of the contract is the sabotage
set. The arms that live in a KERNEL are here; the ones that live in a
GATE (`OPT_SAB_MICROBATCH_SERIAL`, `OPT_SAB_RESUME_REINIT`, and the
fixture-shape requirements behind `OPT_SAB_CLIP_PARAM_ORDER`'s `J >= 3`)
are named here and implemented nowhere.

OWED, AND NONE OF IT IS IN THIS LANE'S WRITE SET
------------------------------------------------
The full list is contract section 16. The five that bear on THIS file.

1. `training/checks/optimizer_check.mojo`. **No gate exists**, so
   device-equals-oracle has never been checked, launch invariance has
   never been checked.
2. A `kernel_matrix.mojo` row for `OPT_TPB`. It is a literal 256 and
   `column_max_block_size(COLUMN_SPEC_BASELINE)` is 128.
3. ~~A DEVICE-SIDE non-finite refusal pass. `identical_clip_grad_norm`
   refuses only the scalar `clip.total_norm`; the oracle refuses all four
   buffers. The device path is weaker than the contract and says so at
   the function.~~ PAID in two parts: DEVIATION 1496 added
   `opt_refuse_device_inputs` (all four buffers, the oracle's order, by
   download), and DEVIATION 2514 step 3 made it four device scans
   (`core/device_scan.mojo`) with the oracle's own message
   (`opt_nonfinite_message`), so nothing is downloaded and the message
   equality is a clause of `optimizer_check` (f).
4. A BATCHED clip launcher. This one synchronizes once per tensor to keep
   `create_sub_buffer` views alive past their `.unsafe_ptr()`, which is
   `J` waits per step and an unpriced cost (`IDENTITY IS NOT FREE`).
5. An asynchronous form of `identical_optimizer_step`. The host readback
   inside the clip forces a mid-step wait, so one does not exist yet.
"""

from max.gpu import block_dim, block_idx, thread_idx
from std.atomic import Atomic
from std.memory import bitcast
from std.os import getenv
from std.sys.compile import is_defined
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
# DEVIATION 2630: the step phase timers and counters (core/step_phase.mojo;
# compiled only under -D MOJOLEARN_STEP_PHASE_TIMERS=1).
from core.step_phase import (
    step_count_d2h,
    step_count_host_alloc,
    step_count_launch,
    step_count_sync,
)

from gemm.neural_dispatch import (
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NT
from core.device_scan import (
    NONFINITE_NONE,
    SCAN_TPB,
    _scan_blocks,
    device_classify_nonfinite,
    nonfinite_partial_kernel,
)
from training.neural_ab_profiles import NN57_NORM_PROFILE, nn_reduce_pointer_into, nn_reduce_scratch_floats
from checks.numerics import (
    ftz,
    identical_div,
    identical_mul,
    identical_mul_add,
    identical_pow,
    identical_rsqrt,
    identical_sqrt,
)
from core.nan_canon import nan_canon_value_f32  # lane w703d: a parameter that became NaN is stored as the one NaN word
from sequence.opt_torch_body import torch_adam_element, torch_sgd_element  # lane w995: the one element body
# lane nr-small D4/D12 (IDENTICAL): the gated refusal scan, the SGD
# one-launch table and the batched clip in the step.
from training.opt_gate import (
    OPT_CLIP_BATCHED,
    OPT_GATE_CELL,
    OPT_SGD_ONE_LAUNCH,
    opt_gate_begin,
    opt_gate_cells_ptr,
    opt_gate_finish,
    opt_gate_wanted,
    opt_sgd_table_upload,
)
from training.checks.optimizer_contract import (
    OPT_ADAMW,
    OPT_SGD,
    OptimizerConfig,
    StepScalars,
    clip_eps,
    opt_nonfinite_message,
    pow_int_f32,
    refuse_nonfinite_scalar,
    step_scalars,
)


# ===========================================================================
# THE FAULT ARMS (contract section 12)
# ===========================================================================
# Patches, one a seam (training/checks/sabotage/optimizer_*.patch), listed
# with training/checks/optimizer_check.mojo in
# tools/identity_lanes/neural.checks. **EVERY ONE OF THEM HAS A FIXTURE
# PROPERTY WITHOUT WHICH IT IS INERT**; optimizer_check.mojo's
# `arm_expectation` states it, with the case that sees the arm and the case
# that must not. An arm of the Adam or the SGD element writes the element's
# statements out in the kernel, because the shipped kernels and the host
# oracle run the one body of sequence/opt_torch_body.mojo and a fault in it
# would move both sides. (The SCALARS_PER_ELEMENT define, a reach probe that
# by construction moved no bit, is deleted: a patch of it could not fail.)

#: Record `adam.denom`, `adam.q` and `sgd.dir` into caller-supplied
#: buffers. OFF by default so the shipped step performs no store it does
#: not need; the CARD build defines it. The pointers are in every kernel
#: signature either way, so the two builds are one kernel with one
#: signature and not two kernels.
comptime OPT_RECORD_INTERMEDIATES = is_defined["MOJOLEARN_OPT_RECORD"]()


# ===========================================================================
# THE EXECUTION PLAN (contract 1184)
# ===========================================================================

#: Threads per block for every elementwise kernel here. A SCHEDULING row.
#: It is free in both modes BECAUSE no float crosses a thread boundary in
#: any kernel below -- change it and a different thread does a different
#: element, and not one addition changes what it is added to.
#:
#: **IT IS A LITERAL AND THAT IS AN OWED DEFECT** (contract 16.6).
#: `column_max_block_size(COLUMN_SPEC_BASELINE)` is 128 -- the intersection
#: of Vulkan's required `maxComputeWorkGroupInvocations` and WebGPU's
#: default -- so a literal 256 is REFUSED on the portable-floor column
#: rather than resolved down to it. The right shape is a
#: `kernel_matrix.mojo` row resolved by `column`, and that file is outside
#: this lane's write set.
comptime OPT_TPB = 256


def _grid_for(n: Int) -> Int:
    """Blocks needed to cover `n` elements at `OPT_TPB`. Never 0, because
    a zero grid is a launch some backends reject and others silently
    accept."""
    if n <= 0:
        return 1
    return (n + OPT_TPB - 1) // OPT_TPB


# ===========================================================================
# THE HOST SCALARS (contract 7.1)
# ===========================================================================


def device_step_scalars(cfg: OptimizerConfig, t: Int) raises -> StepScalars:
    """`optimizer_oracle.step_scalars`: **THE ORACLE'S OWN FUNCTION.** Not a
    copy of it. A second spelling of the scalars is a second arithmetic
    wearing the same name, and it is exactly the drift `identical_mul`'s
    docstring complains about with `pinned_mul`'s three copies. The two
    `beta^t` fault arms are patches of this function, so they move the
    device's scalars and not the oracle's.

    `[[mojo-string-float-roundtrip]]`: nothing here prints.
    """
    return step_scalars(cfg, t)


# ===========================================================================
# THE ELEMENTWISE UPDATE KERNELS (contract 7.2 and 7.3)
# ===========================================================================


def adam_update_kernel(
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    m_state: MutPointer[Float32, MutAnyOrigin],
    v_state: MutPointer[Float32, MutAnyOrigin],
    denom_out: MutPointer[Float32, MutAnyOrigin],
    q_out: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    is_adamw_in: Int32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    c1: Float32,
    c2: Float32,
    step_size: Float32,
    rt_bc2: Float32,
    decay_mul: Float32,
    lr: Float32,
    bc1: Float32,
    bc2: Float32,
):
    """Contract 7.2, one thread per element: `_adam_update_body` (the
    seams O1 through O14 and their docstring). The body moved into an
    inlined helper (lane nr-small D4) so `adam_update_gated_kernel` runs
    the SAME arithmetic behind the device gate; this kernel's signature
    and bits are unchanged."""
    _adam_update_body(
        param, grad, m_state, v_state, denom_out, q_out, n_in, is_adamw_in,
        beta1, beta2, eps, weight_decay, c1, c2, step_size, rt_bc2,
        decay_mul, lr, bc1, bc2,
    )


def adam_update_gated_kernel(
    gate: MutPointer[Int32, MutAnyOrigin],
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    m_state: MutPointer[Float32, MutAnyOrigin],
    v_state: MutPointer[Float32, MutAnyOrigin],
    denom_out: MutPointer[Float32, MutAnyOrigin],
    q_out: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    is_adamw_in: Int32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    c1: Float32,
    c2: Float32,
    step_size: Float32,
    rt_bc2: Float32,
    decay_mul: Float32,
    lr: Float32,
    bc1: Float32,
    bc2: Float32,
):
    """MOJOLEARN_IDN_OPT_GATE_SCAN: `adam_update_kernel` behind the device
    gate (`training/opt_gate.mojo`). Every thread reads the gate cell
    first and writes nothing when the step is refused."""
    if gate.unsafe_load(OPT_GATE_CELL) != Int32(0):
        return
    _adam_update_body(
        param, grad, m_state, v_state, denom_out, q_out, n_in, is_adamw_in,
        beta1, beta2, eps, weight_decay, c1, c2, step_size, rt_bc2,
        decay_mul, lr, bc1, bc2,
    )


@always_inline
def _adam_update_body(
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    m_state: MutPointer[Float32, MutAnyOrigin],
    v_state: MutPointer[Float32, MutAnyOrigin],
    denom_out: MutPointer[Float32, MutAnyOrigin],
    q_out: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    is_adamw_in: Int32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    c1: Float32,
    c2: Float32,
    step_size: Float32,
    rt_bc2: Float32,
    decay_mul: Float32,
    lr: Float32,
    bc1: Float32,
    bc2: Float32,
):
    """Contract 7.2, seams O1 through O14, one thread per element.

    Every argument after `n_in` is a HOST scalar (contract 7.1). This
    kernel cannot see `t`, cannot compute `beta1^t` and has no path to a
    `pow`. `lr`, `bc1` and `bc2` are read only by the explicit m_hat /
    v_hat fault patch (training/checks/sabotage/optimizer_mhat_form.patch);
    this body uses `step_size` and `rt_bc2`.

    THE ELEMENTWISE PROPERTY IS THE WHOLE LAUNCH-INVARIANCE ARGUMENT.
    This kernel reads element `i` and writes element `i`. No shared
    memory, no `barrier`, no atomic, no cross-lane primitive, no
    reduction. So `block_dim` and `grid_dim` decide WHICH thread does
    element `i` and cannot decide what element `i` is. Contract 11(b) is
    then a property of the shape of this function, and the gate verifies
    what the construction promises rather than being the only thing
    holding the claim up.
    """
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return

    var is_adamw = is_adamw_in != Int32(0)
    # lane w995: THE ONE ELEMENT BODY (sequence/opt_torch_body.mojo torch_adam_step at one element: seams O1
    # .. O14, in their order; the compiled fit's
    # op_opt, the host oracle and the host's lane schedule run the same function). Inlined: the loads, the
    # statements and the stores this thread made before, no call and no branch more. `lr`, `bc1` and `bc2`
    # are not read here (the explicit m_hat / v_hat fault arm's only).
    var e = torch_adam_element[False](
        param.unsafe_load(i), grad.unsafe_load(i), m_state.unsafe_load(i), v_state.unsafe_load(i), is_adamw,
        weight_decay, decay_mul, beta1, c1, beta2, c2, rt_bc2, eps, step_size)
    # (lane w703d) the store's own select: a NaN leaves as the one NaN word, so no pass follows the update
    param.unsafe_store(i, nan_canon_value_f32(e[0]))
    m_state.unsafe_store(i, e[1])
    v_state.unsafe_store(i, e[2])
    comptime if OPT_RECORD_INTERMEDIATES:
        denom_out.unsafe_store(i, e[3])
        q_out.unsafe_store(i, e[4])


@always_inline
def _adam_oop_cell(param_value: Float32,grad_value: Float32,m_value: Float32,v_value: Float32,is_adamw_in: Int32,beta1: Float32,beta2: Float32,eps: Float32,weight_decay: Float32,c1: Float32,c2: Float32,step_size: Float32,rt_bc2: Float32,decay_mul: Float32) -> Tuple[Float32,Float32,Float32]:
    """The clean out-of-place update: sequence/opt_torch_body.mojo's one element body (lane w995; this was a
    second spelling of seams O1 .. O14, statement for statement the body's, so the words are the ones it gave)."""
    var e = torch_adam_element[False](
        param_value, grad_value, m_value, v_value, is_adamw_in != Int32(0), weight_decay, decay_mul, beta1, c1,
        beta2, c2, rt_bc2, eps, step_size)
    return (e[0], e[1], e[2])


def adam_update_oop_kernel(
    p_out: MutPointer[Float32, MutAnyOrigin],
    m_out: MutPointer[Float32, MutAnyOrigin],
    v_out: MutPointer[Float32, MutAnyOrigin],
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    m_state: MutPointer[Float32, MutAnyOrigin],
    v_state: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    is_adamw_in: Int32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    c1: Float32,
    c2: Float32,
    step_size: Float32,
    rt_bc2: Float32,
    decay_mul: Float32,
):
    """DEVIATION 2647: launched by `training/byte_lm.mojo` under
    `-D MOJOLEARN_STEP_GLUE_TRIAL=1`, and since DEVIATION 2649 also on a
    shipped build whose column default carries `noshadow`, which is the
    NVIDIA default and no other column's. It was compiled into every build
    before that deviation too (byte_lm.mojo imports it unconditionally);
    what changed is that a shipped NVIDIA build now REACHES it.

    `adam_update_kernel`'s CLEAN path, seam for seam, reading element `i`
    of `param`, `grad`, `m_state`, `v_state` and writing element `i` of
    `p_out`, `m_out`, `v_out`, three OTHER buffers, so the step can keep the
    pre-update state where the shadow copy used to put it. The shipped
    kernel loads all four operands before its first store, so the values
    read here are the values it reads. Read the two side by side: every line
    below names the seam it restates, and nothing else is spelled.

    NOT CARRIED, on purpose: the recorded intermediates
    (the byte LM glue path refuses `OPT_RECORD_INTERMEDIATES` at compile
    time). The `lr`, `bc1` and `bc2` arguments exist in the shipped
    signature only for the explicit m_hat / v_hat fault arm and are not
    taken here.

    THIS FILE'S OWN WARNING APPLIES: a random fixture cannot separate a
    fused O14 from an unfused one. The transcription is checked by reading,
    by `training/checks/step_glue_check.mojo` on planted values, and by the
    H100 leg's per-step witnesses; not by a fixture alone.

    One thread per element, no shared memory, no barrier, no reduction:
    launch geometry decides which thread does element `i`, never what it
    is, exactly as for the shipped kernel."""
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return

    var updated = _adam_oop_cell(param.unsafe_load(i),grad.unsafe_load(i),m_state.unsafe_load(i),v_state.unsafe_load(i),is_adamw_in,beta1,beta2,eps,weight_decay,c1,c2,step_size,rt_bc2,decay_mul)
    p_out.unsafe_store(i,updated[0])
    m_out.unsafe_store(i,updated[1])
    v_out.unsafe_store(i,updated[2])


def adam_update_oop_status_kernel(
    status: MutPointer[Int32, MutAnyOrigin],
    p_out: MutPointer[Float32, MutAnyOrigin],
    m_out: MutPointer[Float32, MutAnyOrigin],
    v_out: MutPointer[Float32, MutAnyOrigin],
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    m_state: MutPointer[Float32, MutAnyOrigin],
    v_state: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    is_adamw_in: Int32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    c1: Float32,
    c2: Float32,
    step_size: Float32,
    rt_bc2: Float32,
    decay_mul: Float32,
):
    """I10 update emits integer status while newly computed words are live.
    Four minima retain parameter/m/v first-index order and negative-v state.
    Only actual offenders issue atomics; finite steps write no status traffic.
    Caller initializes all four slots to n and gates commit after readback.
    Existing gradient/pre-update admission remains mandatory."""
    var n=Int(n_in)
    var i=Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x)
    if i>=n:
        return
    var updated = _adam_oop_cell(param.unsafe_load(i),grad.unsafe_load(i),m_state.unsafe_load(i),v_state.unsafe_load(i),is_adamw_in,beta1,beta2,eps,weight_decay,c1,c2,step_size,rt_bc2,decay_mul)
    p_out.unsafe_store(i,updated[0])
    m_out.unsafe_store(i,updated[1])
    v_out.unsafe_store(i,updated[2])
    comptime for field in range(3):
        if (bitcast[DType.uint32](updated[field]) & UInt32(0x7f800000))==UInt32(0x7f800000):
            _ = Atomic[Int32].min(status.unsafe_offset(field),Int32(i))
    if updated[2]<Float32(0):
        _ = Atomic[Int32].min(status.unsafe_offset(3),Int32(i))

def sgd_update_kernel(
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    buf: MutPointer[Float32, MutAnyOrigin],
    dir_out: MutPointer[Float32, MutAnyOrigin],
    begin_in: Int32,
    count_in: Int32,
    buf_initialized_in: Int32,
    nesterov_in: Int32,
    momentum: Float32,
    c_damp: Float32,
    weight_decay: Float32,
    neg_lr: Float32,
):
    """Contract 7.3, seams S1 through S5, one thread per element.

    **LAUNCHED PER TENSOR**, because `buf_initialized` is a PER-TENSOR
    flag (contract 7.3b) and passing it as a scalar is what makes that
    structural. A per-element flag would let the first element of a tensor
    take the copy arm while the second takes the recurrence arm on the
    same step, which is not a spelling of anything.

    `begin_in` is the tensor's offset into the flat buffers, so the
    launcher never has to build a sub-buffer view for this path and
    `[[mojo-buffer-freed-at-last-use]]` has one fewer place to bite.
    """
    var count = Int(count_in)
    var local = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if local >= count:
        return
    var i = Int(begin_in) + local

    _sgd_update_element(
        param, grad, buf, dir_out, i, buf_initialized_in, nesterov_in,
        momentum, c_damp, weight_decay, neg_lr,
    )


def sgd_update_gated_kernel(
    gate: MutPointer[Int32, MutAnyOrigin],
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    buf: MutPointer[Float32, MutAnyOrigin],
    dir_out: MutPointer[Float32, MutAnyOrigin],
    begin_in: Int32,
    count_in: Int32,
    buf_initialized_in: Int32,
    nesterov_in: Int32,
    momentum: Float32,
    c_damp: Float32,
    weight_decay: Float32,
    neg_lr: Float32,
):
    """MOJOLEARN_IDN_OPT_GATE_SCAN: `sgd_update_kernel` behind the device
    gate. Nothing is written when the step is refused."""
    if gate.unsafe_load(OPT_GATE_CELL) != Int32(0):
        return
    var count = Int(count_in)
    var local = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if local >= count:
        return
    var i = Int(begin_in) + local
    _sgd_update_element(
        param, grad, buf, dir_out, i, buf_initialized_in, nesterov_in,
        momentum, c_damp, weight_decay, neg_lr,
    )


def sgd_update_multi_kernel[GATED: Bool](
    gate: MutPointer[Int32, MutAnyOrigin],
    table: MutPointer[Int32, MutAnyOrigin],
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    buf: MutPointer[Float32, MutAnyOrigin],
    dir_out: MutPointer[Float32, MutAnyOrigin],
    j_count_in: Int32,
    n_in: Int32,
    nesterov_in: Int32,
    momentum: Float32,
    c_damp: Float32,
    weight_decay: Float32,
    neg_lr: Float32,
):
    """MOJOLEARN_IDN_OPT_SGD_ONE_LAUNCH: `sgd_update_kernel` as ONE launch
    over the flat model. `table[0..J]` holds the tensor offsets
    (ascending, `table[J] == n`) and `table[J+1..2J]` the per-tensor
    momentum flags; a thread finds its tensor `j` (the largest `j` with
    `table[j] <= i`, so empty tensors are skipped) by a binary search and
    takes flag `j`, so the flag stays a per-TENSOR value (contract 7.3b).
    Same per-element body, same bits. Under `GATED` the device gate is
    read first; otherwise `gate` is never read."""
    comptime if GATED:
        if gate.unsafe_load(OPT_GATE_CELL) != Int32(0):
            return
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    var j_count = Int(j_count_in)
    var lo = 0
    var hi = j_count
    while hi - lo > 1:
        var mid = (lo + hi) // 2
        if Int(table.unsafe_load(mid)) <= i:
            lo = mid
        else:
            hi = mid
    var buf_initialized_in = table.unsafe_load(j_count + 1 + lo)
    _sgd_update_element(
        param, grad, buf, dir_out, i, buf_initialized_in, nesterov_in,
        momentum, c_damp, weight_decay, neg_lr,
    )


@always_inline
def _sgd_update_element(
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    buf: MutPointer[Float32, MutAnyOrigin],
    dir_out: MutPointer[Float32, MutAnyOrigin],
    i: Int,
    buf_initialized_in: Int32,
    nesterov_in: Int32,
    momentum: Float32,
    c_damp: Float32,
    weight_decay: Float32,
    neg_lr: Float32,
):
    """Contract 7.3, seams S1 through S5, for element `i` (the body of
    `sgd_update_kernel`, moved into an inlined helper by lane nr-small so
    the gated and one-launch kernels run the same arithmetic)."""
    # lane w995: THE ONE ELEMENT BODY (sequence/opt_torch_body.mojo torch_sgd_element: seams S1 .. S5; the
    # compiled fit's op_opt and the host oracle
    # run the same function). Inlined: the three loads, the statements and the stores this thread made before.
    var e = torch_sgd_element[False](
        param.unsafe_load(i), grad.unsafe_load(i), buf.unsafe_load(i), buf_initialized_in != Int32(0), momentum,
        c_damp, weight_decay, nesterov_in != Int32(0), neg_lr)
    if momentum != Float32(0.0):
        buf.unsafe_store(i, e[1])
    param.unsafe_store(i, nan_canon_value_f32(e[0]))  # S5 (the select: as Adam's)
    comptime if OPT_RECORD_INTERMEDIATES:
        dir_out.unsafe_store(i, e[2])


# ===========================================================================
# THE CLIP PASS (contract section 3)
# ===========================================================================


def sqrt_vec_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """Seam C3. `norm_j = ftz(identical_sqrt(ftz(sumsq_j)))`, `J` elements.

    `identical_sqrt` and not `std.math.sqrt`. This is not defensive --
    `std.math.sqrt` lowers to an APPROXIMATE PTX sqrt on NVIDIA (DEVIATION
    258, 180,714 of 2^20 patterns off by one ulp with 176,577 on normals),
    and an unrouted `sqrt` was the single NVIDIA miss in an otherwise
    closed lane (DEVIATION 550)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i, ftz(identical_sqrt(ftz(src.unsafe_load(i)))))


def clip_finish_kernel(
    out2: MutPointer[Float32, MutAnyOrigin],
    total_sumsq: MutPointer[Float32, MutAnyOrigin],
    max_norm: Float32,
):
    """Seams C5, C6 and C7 in one single-threaded kernel, writing
    `[total_norm, coef]`.

    It is a kernel rather than host arithmetic so that `clip.total_norm`
    and `clip.coef` are DEVICE-COMPUTED stages -- a card whose scalars
    were computed on the host would agree across vendors for a reason that
    has nothing to do with the claim.

    The clamp here is contract 8c's ONE compare-select in the whole
    profile. Its operand is a square root and is therefore non-negative,
    and the launcher refuses a non-finite `total_norm` on the host before
    anything downstream reads `coef`."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    var tn = ftz(identical_sqrt(ftz(total_sumsq.unsafe_load(0))))
    var denom = ftz(tn + clip_eps())
    var coef = ftz(identical_div(max_norm, denom))
    # lane w642 (N4): torch's clamp(coef, max=1): the same select for every finite coefficient (coef == 1 stays 1),
    # and a NaN coefficient (a NaN total norm, served with error_if_nonfinite=False) stays NaN as torch's clamp keeps it
    if coef > Float32(1.0):
        coef = Float32(1.0)
    out2.unsafe_store(0, tn)
    out2.unsafe_store(1, coef)


def clip_scale_kernel(
    grad: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    coef: Float32,
):
    """Seam C8, contract 3.4c. **UNCONDITIONAL**, every element, including
    when `coef` is exactly 1.0.

    Why the obvious optimization is forbidden. `identical_mul(1.0, x)` is
    `fma(1.0, x, -0.0)`, which returns `x` exactly for every finite `x`
    including both signed zeros -- so for a NORMAL gradient the multiply
    and a skip agree. They do NOT agree for a SUBNORMAL gradient, because
    the multiply's operand and result flushes turn it into a signed zero
    and a skip leaves the original pattern in the buffer.

    And the honest half. **That difference is CARD VISIBLE and DOWNSTREAM
    INERT**: `adam_update_kernel`'s O1 flushes the gradient on load, so by
    the time the value reaches `m` and `v` the two spellings have
    converged. This clause protects the `clip.grad` stage and any other
    consumer of the gradient buffer -- a logger, a second optimizer, a
    gradient-statistics pass -- and it does not protect `param.out`. A
    gate for optimizer_clip_skip_at_one.patch that compares `param.out` will report
    the sabotage inert and the report will be true and useless."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    grad.unsafe_store(i, ftz(identical_mul(coef, ftz(grad.unsafe_load(i)))))


def identical_clip_coefficient(
    ctx: DeviceContext,
    mut sumsq: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    mut total_cell: DeviceBuffer[DType.float32],
    mut out2: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    j_count: Int,
    max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Float32:
    """Original cross-tensor norm and coefficient, after tensor sumsq values. `refuse_nonfinite` False (lane w642:
    clip_grad_norm_'s error_if_nonfinite=False, torch's default) returns the coefficient of a non-finite norm (0 for
    an infinite one, NaN for NaN) instead of refusing it; one Bool read per clip."""
    # C3, then C4.
    step_count_launch()
    ctx.enqueue_function[sqrt_vec_kernel](
        norms.unsafe_ptr(),
        sumsq.unsafe_ptr(),
        Int32(j_count),
        grid_dim=(_grid_for(j_count), 1, 1),
        block_dim=(OPT_TPB, 1, 1),
    )
    step_count_sync()
    ctx.synchronize()
    var na = norms.create_sub_buffer[DType.float32](0, j_count)
    var nb = norms.create_sub_buffer[DType.float32](0, j_count)
    var tv = total_cell.create_sub_buffer[DType.float32](0, 1)
    comptime if NN57_NORM_PROFILE:
        nn_reduce_pointer_into[128, True](ctx, tv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), na.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), j_count)
    else:
        identical_gemm_into(ctx, tv, na, nb, ws, 1, 1, j_count, OP_NT)
    step_count_sync()
    ctx.synchronize()
    _ = na
    _ = nb
    _ = tv

    step_count_launch()
    ctx.enqueue_function[clip_finish_kernel](
        out2.unsafe_ptr(),
        total_cell.unsafe_ptr(),
        max_norm,
        grid_dim=(1, 1, 1),
        block_dim=(1, 1, 1),
    )
    step_count_sync()
    ctx.synchronize()

    step_count_host_alloc()
    var h = ctx.enqueue_create_host_buffer[DType.float32](2)
    step_count_d2h()
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=out2)
    step_count_sync()
    ctx.synchronize()
    var total_norm = h.unsafe_ptr().unsafe_load(0)
    var coef = h.unsafe_ptr().unsafe_load(1)
    _ = h^

    # Contract 8a, on the one scalar this path can afford to inspect.
    if refuse_nonfinite:
        refuse_nonfinite_scalar(String("clip.total_norm"), total_norm)

    return coef


def identical_clip_grad_norm(
    ctx: DeviceContext,
    mut grad: DeviceBuffer[DType.float32],
    mut sumsq: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    mut total_cell: DeviceBuffer[DType.float32],
    mut out2: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    offsets: List[Int],
    max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Float32:
    """DEVIATIONS 1178, 1179, 1180. The whole clip pass on device, contract
    section 3. Returns the clamped coefficient. (`refuse_nonfinite`: lane w642,
    `identical_clip_coefficient`.)

    `offsets` has length `J + 1`; `offsets[j] .. offsets[j+1]` is tensor
    `j`'s slice of the flat `grad` buffer, and **`j` IS the `param_id`.**
    Its ascending order is the cross-tensor summation order (contract
    3.3), and it comes from the CALLER'S registry rather than from
    anything this function can see -- which is the point, because a
    registry that is stable across runs is the only thing that makes the
    order reproducible.

    Buffer sizes the caller must provide.
        `sumsq`        J
        `norms`        J
        `total_cell`   1
        `out2`         2
        `ws`           `identical_optimizer_workspace_floats(offsets)`,
                       which is the max over the per-tensor GEMMs and the
                       cross-tensor one

    THE REDUCTION IS DELEGATED AND THAT IS THE CLAUSE. Each `sumsq_j` is
    `identical_gemm_into(..., 1, 1, N_j, OP_NT)` with the gradient as both
    operands. Not a fold written here. It inherits the v1 leaf partition,
    the v1 balanced tree, the odd-tail carry, the no-padding clause, and a
    three-vendor MEASUREMENT (leg 11, commit 144aa5b, Apple M4 against
    H100 against MI325X). See `clip_tensor_sumsq_oracle`'s docstring.

    `[[mojo-buffer-freed-at-last-use]]` IS THE DELICATE PART HERE.
    `create_sub_buffer` produces a view whose LAST USE is the
    `.unsafe_ptr()` inside `identical_gemm_into`, so a view created in a
    loop iteration could be freed before the kernels it was handed to have
    run. This function therefore SYNCHRONIZES ONCE PER TENSOR and keeps
    each view alive with an explicit `_ =` after the wait. **That is `J`
    synchronizations per step and it is a real cost this lane has not
    priced** (`IDENTITY IS NOT FREE`). The fix is a batched launcher that
    holds every view in a list across one wait, and it is owed rather than
    guessed at here.

    THE REFUSAL IS PARTIAL AND SAYING SO IS THE POINT. Contract 8a refuses
    a non-finite value in ANY gradient, parameter or state. This function
    refuses only the SCALAR `clip.total_norm`, because that is one float
    to copy back and a whole-buffer scan is a device pass this lane has
    not written. A non-finite gradient element does reach `total_norm` as
    a non-finite value through the sum of squares, so the scalar refusal
    catches the case that matters for CLIPPING -- but it does NOT catch a
    non-finite PARAMETER or a non-finite `m` or `v`, and it does not run
    at all when clipping is off. `optimizer_step_oracle` refuses all four
    buffers. **The device path is therefore weaker than the contract and
    the gap is a device-side refusal pass, owed.**
    """
    var j_count = len(offsets) - 1
    if j_count <= 0:
        return Float32(0.0)

    for j in range(j_count):
        var begin = offsets[j]
        var count = offsets[j + 1] - begin
        # Where the norm LANDS is `param_id` order.
        var slot = j

        # Two views of the same range so that the two
        # `mut` operands are distinct locals; the GEMM only reads
        # them.
        var ga = grad.create_sub_buffer[DType.float32](begin, count)
        var gb = grad.create_sub_buffer[DType.float32](begin, count)
        var cv = sumsq.create_sub_buffer[DType.float32](slot, 1)
        comptime if NN57_NORM_PROFILE:
            nn_reduce_pointer_into[128, True](ctx, cv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ga.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), count)
        else:
            identical_gemm_into(ctx, cv, ga, gb, ws, 1, 1, count, OP_NT)
        step_count_sync()
        ctx.synchronize()
        # The keep-alives. Without these three the views are dead at
        # the `.unsafe_ptr()` inside the call above.
        _ = ga
        _ = gb
        _ = cv

    var coef = identical_clip_coefficient(ctx, sumsq, norms, total_cell, out2,
                                           ws, j_count, max_norm, refuse_nonfinite)

    step_count_launch()
    ctx.enqueue_function[clip_scale_kernel](
        grad.unsafe_ptr(),
        Int32(offsets[j_count]),
        coef,
        grid_dim=(_grid_for(offsets[j_count]), 1, 1),
        block_dim=(OPT_TPB, 1, 1),
    )
    step_count_sync()
    ctx.synchronize()
    return coef


def identical_clip_grad_norm_batched(
    ctx: DeviceContext,
    mut grad: DeviceBuffer[DType.float32],
    mut sumsq: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    mut total_cell: DeviceBuffer[DType.float32],
    mut out2: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    offsets: List[Int],
    max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Float32:
    """`identical_clip_grad_norm` with its owed batched launcher (lane
    gap-train-utils, 2026-10-02): the SAME per-tensor
    `identical_gemm_into(..., 1, 1, N_j, OP_NT)` calls in `param_id` order
    on the same views and workspace, then the same coefficient and scale,
    with the J per-tensor waits removed. The views are held in one list
    across the coefficient's first wait (the reason the original waits per
    tensor), and the one in-order queue already orders each GEMM's use of
    `ws` after the previous one's. The same launches in the same order: the
    same bits."""
    var j_count = len(offsets) - 1
    if j_count <= 0:
        return Float32(0.0)
    var keep = List[DeviceBuffer[DType.float32]]()
    for j in range(j_count):
        var begin = offsets[j]
        var count = offsets[j + 1] - begin
        var ga = grad.create_sub_buffer[DType.float32](begin, count)
        var gb = grad.create_sub_buffer[DType.float32](begin, count)
        var cv = sumsq.create_sub_buffer[DType.float32](j, 1)
        comptime if NN57_NORM_PROFILE:
            nn_reduce_pointer_into[128, True](ctx, cv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ga.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), count)
        else:
            identical_gemm_into(ctx, cv, ga, gb, ws, 1, 1, count, OP_NT)
        keep.append(ga^)
        keep.append(gb^)
        keep.append(cv^)
    var coef = identical_clip_coefficient(ctx, sumsq, norms, total_cell, out2,
                                           ws, j_count, max_norm, refuse_nonfinite)
    # (the coefficient waited before it read its two floats back)
    _ = keep^

    step_count_launch()
    ctx.enqueue_function[clip_scale_kernel](
        grad.unsafe_ptr(),
        Int32(offsets[j_count]),
        coef,
        grid_dim=(_grid_for(offsets[j_count]), 1, 1),
        block_dim=(OPT_TPB, 1, 1),
    )
    return coef


# ===========================================================================
# THE HOST-VISIBLE ENTRY POINT
# ===========================================================================


def identical_optimizer_workspace_floats(offsets: List[Int]) -> Int:
    """The `ws` size `identical_clip_grad_norm` needs at this parameter
    shape -- the max over the per-tensor GEMMs and the cross-tensor one.

    **Sizing a workspace for one shape and letting the dispatcher pick
    another plan is an out-of-bounds write a small shape will not show
    you.** That cost the gemm lane a run --- a 1-float workspace passed to a
    SPLITK dispatch at 64 x 4 still produced the right answer because the
    allocation had slack, and only at 64 x 64 did whole regions come back
    `+0.0`. Use this function, never a guess."""
    var j_count = len(offsets) - 1
    var w = 1
    if j_count <= 0:
        return w
    for j in range(j_count):
        var count = offsets[j + 1] - offsets[j]
        var wj = identical_gemm_workspace_max_floats(1, 1, count)
        comptime if NN57_NORM_PROFILE:
            wj = max(wj, 2 * nn_reduce_scratch_floats[128](count))
        if wj > w:
            w = wj
    var wt = identical_gemm_workspace_max_floats(1, 1, j_count)
    comptime if NN57_NORM_PROFILE:
        wt = max(wt, 2 * nn_reduce_scratch_floats[128](j_count))
    if wt > w:
        w = wt
    return w


def _step_timing_on() -> Bool:
    """DEVIATION 2499: the trainer's step-phase timers, behind the SAME
    switch as the transformer block timers (`MOJOLEARN_TRANSFORMER_TIMING=1`,
    `modeling_llama.timing_on`). Spelled here rather than imported so the
    optimizer lane does not depend on the transformer lane. Off, one getenv."""
    return String(getenv("MOJOLEARN_TRANSFORMER_TIMING")) != ""


def _step_timing_tick(
    ctx: DeviceContext, on: Bool, mut t: Int, name: String
) raises:
    """Same line shape as `modeling_llama.timing_tick`: wait, print the
    milliseconds since `t`, advance `t`. Off, nothing runs."""
    if not on:
        return
    ctx.synchronize()
    var now = Int(perf_counter_ns())
    print(
        "timing " + name + " " + String(Float64(now - t) / 1000000.0) + " ms"
    )
    t = now


def _scan_launch(
    ctx: DeviceContext, mut part: DeviceBuffer[DType.int32], k: Int, blocks: Int,
    mut buf: DeviceBuffer[DType.float32], n: Int,
) raises:
    step_count_launch()
    ctx.enqueue_function[nonfinite_partial_kernel](
        part.unsafe_ptr().unsafe_offset(k * blocks),
        buf.unsafe_ptr(),
        Int32(n),
        grid_dim=(blocks, 1, 1),
        block_dim=(SCAN_TPB, 1, 1),
    )


def _opt_refuse_device_fused(
    ctx: DeviceContext,
    mut param: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut m_state: DeviceBuffer[DType.float32],
    mut v_state: DeviceBuffer[DType.float32],
    n: Int,
    is_sgd: Bool,
) raises:
    """The three or four scans of `opt_refuse_device_inputs` as ONE wait
    (lane gap-train-utils, 2026-10-02): the same `nonfinite_partial_kernel`
    launches at the same shape, each into its own slice of one partials
    buffer, ONE readback, and the host fold buffer by buffer in the
    oracle's order. The first buffer with a hit and its smallest index are
    what the four separate scans found, so the same refusal and the same
    message; on clean inputs nothing moves. The only form since
    2026-11-24 (the separate scans, the env arm MOJOLEARN_OPT_SCAN_FUSED=0,
    lost with MOJOLEARN_OPT_SCAN_FUSED_OFF: mlp-train-step 1.25 slower)."""
    var blocks = _scan_blocks(n)
    var count = 3 if is_sgd else 4
    var part = ctx.enqueue_create_buffer[DType.int32](4 * blocks)
    _scan_launch(ctx, part, 0, blocks, param, n)
    _scan_launch(ctx, part, 1, blocks, grad, n)
    _scan_launch(ctx, part, 2, blocks, m_state, n)
    if not is_sgd:
        _scan_launch(ctx, part, 3, blocks, v_state, n)
    step_count_host_alloc()
    var host = ctx.enqueue_create_host_buffer[DType.int32](4 * blocks)
    step_count_d2h()
    ctx.enqueue_copy(
        dst_ptr=host.unsafe_ptr(), src_buf=part.create_sub_buffer[DType.int32](0, count * blocks)
    )
    step_count_sync()
    ctx.synchronize()
    var hit_k = -1
    var hit_i = -1
    for k in range(count):
        var best = NONFINITE_NONE
        for i in range(blocks):
            var v = host.unsafe_ptr().unsafe_load(k * blocks + i)
            if v < best:
                best = v
        if best != NONFINITE_NONE:
            hit_k = k
            hit_i = Int(best)
            break
    _ = host^
    _ = part^
    if hit_k < 0:
        return
    var is_nan: Bool
    var name: String
    if hit_k == 0:
        is_nan = device_classify_nonfinite(ctx, param, hit_i)
        name = String("param")
    elif hit_k == 1:
        is_nan = device_classify_nonfinite(ctx, grad, hit_i)
        name = String("grad")
    elif hit_k == 2:
        is_nan = device_classify_nonfinite(ctx, m_state, hit_i)
        name = String("momentum_buffer") if is_sgd else String("exp_avg")
    else:
        is_nan = device_classify_nonfinite(ctx, v_state, hit_i)
        name = String("exp_avg_sq")
    raise Error(opt_nonfinite_message(name, hit_i, is_nan))


def opt_refuse_device_inputs(
    ctx: DeviceContext,
    mut param: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut m_state: DeviceBuffer[DType.float32],
    mut v_state: DeviceBuffer[DType.float32],
    offsets: List[Int],
    cfg: OptimizerConfig,
) raises:
    """Contract 8a ON THE DEVICE ENTRY POINT, which is where it was missing.
    DEVIATION 1496; the scans moved to the device at DEVIATION 2514 step 3.

    **THE GAP THIS CLOSES WAS MEASURED, NOT SUSPECTED.**
    `optimizer_check.mojo` clause (f), first execution 2026-08-25: with
    clipping OFF, a NaN planted in a PARAMETER reached `param.out`.
    `identical_optimizer_step` had no refusal of its own, and
    `identical_clip_grad_norm` -- the only refusal anywhere on the device
    side -- **does not run at all when clipping is off**. So contract 8a's
    "REFUSED BY NAME before any recorded stage" was a property of
    `optimizer_step_oracle` and not of the profile.

    **FOUR BUFFERS, NOT ONE, AND THAT IS THE POINT.** The loss lane's gap was
    one input; here `param`, `grad`, `m` and `v` are all inputs to a step,
    and `m`/`v` are CARRIED STATE. A non-finite that enters `v` is permanent
    -- every later step divides by `sqrt(v)` -- so an unrefused `v` poisons a
    run rather than a step. The clipping-on path caught `grad` alone, which
    is one of four.

    **FOUR DEVICE SCANS, IN THE ORACLE'S ORDER, WITH THE ORACLE'S MESSAGE.**
    `param`, `grad`, then `exp_avg` and `exp_avg_sq` (AdamW) or
    `momentum_buffer` (SGD): the order `optimizer_step_oracle` refuses in,
    so the two sides name the SAME buffer first on an input that is bad in
    more than one place. The scans are `nonfinite_partial_kernel` launches
    into one partials buffer with ONE readback (`_opt_refuse_device_fused`;
    an integer minimum over block partials, so the index is THE SMALLEST on
    every vendor), the one offending element is read back (4 B) to say NaN
    or infinity, and the
    refusal is the oracle's own `opt_nonfinite_message`, which is also what
    the host `refuse_nonfinite` raises through. optimizer_check clause (f)
    asserts the device message EQUALS the host message on the same planted
    List, so "same name, same first index, same message" is a gate and not
    a promise (design section 7, G4).

    **WHAT CROSSES THE BUS: NOTHING BUT THE HIT.** The four pinned mirrors,
    four D2H copies and four List copies DEVIATION 1496 paid (4n floats,
    2.59 GB and 3,122 ms per step at the LM target shape, measured
    2026-09-10) are gone; the scans read 4n floats of HBM, about 1 ms there.
    The scans always run (the `-D MOJOLEARN_OPT_TRUST_INPUTS` downgrade was
    deleted 2026-11-15).

    **INPUTS, NOT INTERMEDIATES**, the stated gap every lane here carries.
    """
    # TOMBSTONE: MOJOLEARN_OPT_TRUST_INPUTS (opt-in "no refusal" downgrade, no A/B recorded) deleted 2026-11-15 by
    # lane/expdel2-31-neural; code recoverable at 943c1ff5fe.
    # Restore: git apply experiments/removed/MOJOLEARN_OPT_TRUST_INPUTS.patch
    var n = offsets[len(offsets) - 1] if len(offsets) > 0 else 0
    if n <= 0:
        return
    # TOMBSTONE: the MOJOLEARN_OPT_SCAN_FUSED=0 environment arm (four separate scans and waits, `_opt_refuse_device_buffer`;
    # the run-time twin of MOJOLEARN_OPT_SCAN_FUSED_OFF, which lost A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S,
    # mlp-train-step 1.25 slower) deleted 2026-11-24 by lane/ab-outcome-3 (o3-nseq); code recoverable at f740725f9c.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_OPT_SCAN_FUSED_ENV.ab-outcome-3.patch
    # The fused scan folds the buffers in the oracle's order, so the two sides name the SAME buffer first on an input
    # that is bad in more than one place.
    _opt_refuse_device_fused(ctx, param, grad, m_state, v_state, n, cfg.kind == OPT_SGD)


def opt_refuse_scan_bytes(offsets: List[Int], cfg: OptimizerConfig) -> Int:
    """The bytes `opt_refuse_device_inputs` READS ON THE DEVICE per step
    (four scans of n floats under AdamW, three under SGD), for the
    `step.opt_refuse_scan_bytes` timing line."""
    var n = offsets[len(offsets) - 1] if len(offsets) > 0 else 0
    if n <= 0:
        return 0
    var scans = 3 if cfg.kind == OPT_SGD else 4
    return scans * n * 4


def identical_optimizer_step(
    ctx: DeviceContext,
    mut param: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut m_state: DeviceBuffer[DType.float32],
    mut v_state: DeviceBuffer[DType.float32],
    mut denom_out: DeviceBuffer[DType.float32],
    mut q_out: DeviceBuffer[DType.float32],
    mut sumsq: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    mut total_cell: DeviceBuffer[DType.float32],
    mut out2: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    mut buf_initialized: List[Bool],
    offsets: List[Int],
    cfg: OptimizerConfig,
    t: Int,
) raises:
    """**THE HOST-VISIBLE ENTRY POINT.** One step of profile
    `mojolearn.identical.optimizer.fp32.v1`, and the answer is
    `optimizer_step_oracle`, bit for bit, on Apple, NVIDIA and AMD, at
    every legal launch geometry.

    **THAT AGREEMENT HAS NEVER BEEN CHECKED.** No gate exists.

    THE FOUR PHASES, and their order is part of the contract.

    1. **Clip** (section 3), over the WHOLE model, before anything
       elementwise. Its coefficient is a function of every gradient there
       is, which is why it cannot be an elementwise decision -- and why,
       with clipping ON, one parameter's update is NOT independent of the
       rest of the model. That is the reference's semantics and not a
       defect (contract 3.5), and contract 11(c)'s parameter-count
       invariance gate must therefore run with `max_norm <= 0`.
    2. **Host scalars** (7.1), ONCE, through the ORACLE's own
       `step_scalars`. Not a second copy of it.
    3. **The elementwise update** (7.2 or 7.3).
    4. **The momentum flags** flip once per tensor, AFTER that tensor's
       kernel, never per element (contract 7.3b).

    Phase 1 comes first and phase 3 reads the CLIPPED gradient. A caller
    that wants no clipping passes `max_norm <= 0` and the gradient buffer
    is untouched.

    Adam is ONE LAUNCH over the whole flattened model. Nothing in
    `adam_update_kernel` reads a tensor boundary, so `param_id` order
    matters to the clip and to nothing else. SGD is one launch per tensor
    and only because of the per-tensor flag.

    **THIS FUNCTION SYNCHRONIZES BEFORE IT RETURNS.** Every buffer is the
    CALLER'S and the caller must keep them alive past its own wait; the
    host readback inside `identical_clip_grad_norm` already forces a wait
    mid-step, so an asynchronous form of this entry does not exist yet and
    would need the refusal moved off the critical path.

    `denom_out` and `q_out` are written only when the build defines
    `MOJOLEARN_OPT_RECORD`. A caller that does not record may pass any
    one-element buffer; the pointers are in the signature either way so
    that the recording and non-recording builds are ONE kernel with ONE
    signature.
    """
    # DEVIATION 1496: contract 8a, on the DEVICE path. Measured missing
    # by optimizer_check clause (f) -- with clipping OFF a NaN planted
    # in a PARAMETER reached param.out, because the only device-side
    # refusal lives in identical_clip_grad_norm and does not run.
    # FIRST statement in the body: "before any recorded stage".
    # DEVIATION 2499: timed as `step.opt_refuse_scan` (was
    # `step.opt_refuse_download` until DEVIATION 2514 step 3 moved the four
    # scans onto the device; the phase still ends on the host after the
    # last scan's partials are folded, with the device queue empty at the
    # tick) with the bytes the scans READ ON THE DEVICE (0 downloaded), and
    # the rest of the step as `step.optimizer` (this entry waits before it
    # returns, so that tick's wait is a no-op).
    # TOMBSTONE: MOJOLEARN_AFN_OPT_FUSE_SCAN (DROPPED-noise, rab19 adam within +-2%) deleted 2026-10-09 on
    # lane/owed-deletions-D2; code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_AFN_OPT_FUSE_SCAN.patch
    var ton = _step_timing_on()
    var tk = Int(perf_counter_ns())
    # MOJOLEARN_IDN_OPT_GATE_SCAN (lane nr-small D4, training/opt_gate.mojo):
    # one scan launch and one fold launch write a DEVICE gate; the update
    # kernels read it and write nothing on a refused step; the cells come
    # back behind the update under the step's one wait and the refusal is
    # raised for THIS step, before phase 4. With clipping on the gate is
    # read first (the clip reads and rescales `grad` and refuses its own
    # scalar), which is the one wait the old scan paid.
    var gate_on = opt_gate_wanted(offsets)
    var gate_pending = False
    var gate_dev = List[DeviceBuffer[DType.int32]]()
    var gate_host = List[HostBuffer[DType.int32]]()
    var is_sgd_step = cfg.kind == OPT_SGD
    if gate_on:
        opt_gate_begin(
            ctx, gate_dev, gate_host, param, grad, m_state, v_state,
            offsets[len(offsets) - 1], is_sgd_step,
        )
        if cfg.max_norm > Float32(0.0):
            opt_gate_finish(
                ctx, gate_dev, gate_host, param, grad, m_state, v_state,
                is_sgd_step,
            )
        else:
            gate_pending = True
    else:
        opt_refuse_device_inputs(
            ctx, param, grad, m_state, v_state, offsets, cfg
        )
    _step_timing_tick(ctx, ton, tk, "step.opt_refuse_scan")
    if ton:
        # Two four-token lines (`timing <name> <value> bytes`, the shape
        # `tools/lm_step_memory_probe.py::parse_timing_lines` sums): the
        # bytes the scans READ ON THE DEVICE, and the bytes DOWNLOADED,
        # which is now 0 (the hit's one element on a refusal aside).
        print(
            "timing step.opt_refuse_scan_bytes "
            + String(opt_refuse_scan_bytes(offsets, cfg))
            + " bytes"
        )
        print("timing step.opt_refuse_scan_download_bytes 0 bytes")

    var j_count = len(offsets) - 1
    if j_count <= 0:
        return
    var n_total = offsets[j_count]
    if n_total <= 0:
        return

    # PHASE 1. MOJOLEARN_IDN_OPT_CLIP_BATCHED (lane nr-small D12): the
    # batched launcher, the same GEMMs in the same order without the J
    # per-tensor waits; the update below is ordered after its scale launch
    # by the one in-order queue.
    if cfg.max_norm > Float32(0.0):
        comptime if OPT_CLIP_BATCHED:
            _ = identical_clip_grad_norm_batched(
                ctx,
                grad,
                sumsq,
                norms,
                total_cell,
                out2,
                ws,
                offsets,
                cfg.max_norm,
            )
        else:
            _ = identical_clip_grad_norm(
                ctx,
                grad,
                sumsq,
                norms,
                total_cell,
                out2,
                ws,
                offsets,
                cfg.max_norm,
            )

    # PHASE 2. The oracle's own function. Contract 7.1's ban on recomputing
    # these inside a kernel is a DESIGN rule.
    var sc = device_step_scalars(cfg, t)

    # PHASE 3.
    if cfg.kind == OPT_SGD:
        var sgd_dev = List[DeviceBuffer[DType.int32]]()
        var sgd_host = List[HostBuffer[DType.int32]]()
        var nest_all = Int32(1) if cfg.nesterov else Int32(0)
        comptime if OPT_SGD_ONE_LAUNCH:
            # MOJOLEARN_IDN_OPT_SGD_ONE_LAUNCH (lane nr-small D12): one
            # launch over the flat model, the per-tensor flags in a table.
            var table = opt_sgd_table_upload(
                ctx, sgd_dev, sgd_host, offsets, buf_initialized
            )
            step_count_launch()
            if gate_on:
                comptime k_g = sgd_update_multi_kernel[True]
                ctx.enqueue_function[k_g](
                    opt_gate_cells_ptr(gate_dev),
                    table,
                    param.unsafe_ptr(),
                    grad.unsafe_ptr(),
                    m_state.unsafe_ptr(),
                    denom_out.unsafe_ptr(),
                    Int32(j_count),
                    Int32(n_total),
                    nest_all,
                    cfg.momentum,
                    sc.c_damp,
                    cfg.weight_decay,
                    sc.neg_lr,
                    grid_dim=(_grid_for(n_total), 1, 1),
                    block_dim=(OPT_TPB, 1, 1),
                )
            else:
                comptime k_p = sgd_update_multi_kernel[False]
                ctx.enqueue_function[k_p](
                    table,
                    table,
                    param.unsafe_ptr(),
                    grad.unsafe_ptr(),
                    m_state.unsafe_ptr(),
                    denom_out.unsafe_ptr(),
                    Int32(j_count),
                    Int32(n_total),
                    nest_all,
                    cfg.momentum,
                    sc.c_damp,
                    cfg.weight_decay,
                    sc.neg_lr,
                    grid_dim=(_grid_for(n_total), 1, 1),
                    block_dim=(OPT_TPB, 1, 1),
                )
        else:
            for j in range(j_count):
                var begin = offsets[j]
                var count = offsets[j + 1] - begin
                if count <= 0:
                    continue
                var init_flag = Int32(0)
                if buf_initialized[j]:
                    init_flag = Int32(1)
                var nest = Int32(0)
                if cfg.nesterov:
                    nest = Int32(1)
                step_count_launch()
                if gate_on:
                    ctx.enqueue_function[sgd_update_gated_kernel](
                        opt_gate_cells_ptr(gate_dev),
                        param.unsafe_ptr(),
                        grad.unsafe_ptr(),
                        m_state.unsafe_ptr(),
                        denom_out.unsafe_ptr(),
                        Int32(begin),
                        Int32(count),
                        init_flag,
                        nest,
                        cfg.momentum,
                        sc.c_damp,
                        cfg.weight_decay,
                        sc.neg_lr,
                        grid_dim=(_grid_for(count), 1, 1),
                        block_dim=(OPT_TPB, 1, 1),
                    )
                else:
                    ctx.enqueue_function[sgd_update_kernel](
                        param.unsafe_ptr(),
                        grad.unsafe_ptr(),
                        m_state.unsafe_ptr(),
                        denom_out.unsafe_ptr(),
                        Int32(begin),
                        Int32(count),
                        init_flag,
                        nest,
                        cfg.momentum,
                        sc.c_damp,
                        cfg.weight_decay,
                        sc.neg_lr,
                        grid_dim=(_grid_for(count), 1, 1),
                        block_dim=(OPT_TPB, 1, 1),
                    )
        if gate_pending:
            # the one wait, then the refusal for THIS step (before phase 4)
            opt_gate_finish(
                ctx, gate_dev, gate_host, param, grad, m_state, v_state,
                True,
            )
        else:
            step_count_sync()
            ctx.synchronize()
        _ = sgd_dev^
        _ = sgd_host^
        # PHASE 4. Per TENSOR, after the launches, never per element.
        if cfg.momentum != Float32(0.0):
            for j in range(j_count):
                buf_initialized[j] = True
    else:
        var is_adamw = Int32(0)
        if cfg.kind == OPT_ADAMW:
            is_adamw = Int32(1)
        step_count_launch()
        if gate_on:
            ctx.enqueue_function[adam_update_gated_kernel](
                opt_gate_cells_ptr(gate_dev),
                param.unsafe_ptr(),
                grad.unsafe_ptr(),
                m_state.unsafe_ptr(),
                v_state.unsafe_ptr(),
                denom_out.unsafe_ptr(),
                q_out.unsafe_ptr(),
                Int32(n_total),
                is_adamw,
                cfg.beta1,
                cfg.beta2,
                cfg.eps,
                cfg.weight_decay,
                sc.c1,
                sc.c2,
                sc.step_size,
                sc.rt_bc2,
                sc.decay_mul,
                cfg.lr,
                sc.bc1,
                sc.bc2,
                grid_dim=(_grid_for(n_total), 1, 1),
                block_dim=(OPT_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[adam_update_kernel](
                param.unsafe_ptr(),
                grad.unsafe_ptr(),
                m_state.unsafe_ptr(),
                v_state.unsafe_ptr(),
                denom_out.unsafe_ptr(),
                q_out.unsafe_ptr(),
                Int32(n_total),
                is_adamw,
                cfg.beta1,
                cfg.beta2,
                cfg.eps,
                cfg.weight_decay,
                sc.c1,
                sc.c2,
                sc.step_size,
                sc.rt_bc2,
                sc.decay_mul,
                cfg.lr,
                sc.bc1,
                sc.bc2,
                grid_dim=(_grid_for(n_total), 1, 1),
                block_dim=(OPT_TPB, 1, 1),
            )
        if gate_pending:
            # the one wait, then the refusal for THIS step
            opt_gate_finish(
                ctx, gate_dev, gate_host, param, grad, m_state, v_state,
                False,
            )
        else:
            step_count_sync()
            ctx.synchronize()
    _step_timing_tick(ctx, ton, tk, "step.optimizer")

    # `[[mojo-buffer-freed-at-last-use]]`: keep every caller buffer alive
    # past the wait above, so that a caller who drops its own handle
    # immediately after this returns cannot free memory a queued kernel
    # still points at.
    _ = param
    _ = grad
    _ = m_state
    _ = v_state
    _ = denom_out
    _ = q_out
    _ = sumsq
    _ = norms
    _ = total_cell
    _ = out2
    _ = ws
    _ = gate_dev^
    _ = gate_host^
